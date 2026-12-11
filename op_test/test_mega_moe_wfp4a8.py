#!/usr/bin/env python3
"""Correctness and decode latency test for HCU gfx938 MegaMoE WFP4A8 (channelwise).

Tests DeepSeek V4.1 (H=5120, IH=2304, E=384, topk=6) under EP4 and EP8:
  - Packs random FP4 E2M1 weights [E_local, N, K/2] uint8 via
    transform_weights_for_mega_moe(..., mode="wfp4a8")
  - Runs mega_moe_preprocess(..., mode="wfp4a8") + wfp4a8_mega_moe(...)
  - Compares against an exact PyTorch FP4-E2M1-dequant + FP8-activation
    channelwise MoE reference (with BF16 SwiGLU clamp=10.0)
  - Reports max_abs, max_rel, cosine similarity, and decode latency (us)

Usage (inside container from deepgemm root):
    PYTHONPATH=. python3 op_test/test_mega_moe_wfp4a8.py --ranks 4 --tokens 1,4,16,32,64
    PYTHONPATH=. python3 op_test/test_mega_moe_wfp4a8.py --ranks 8 --tokens 1,4,16,32,64
"""

from __future__ import annotations

import argparse
import os
import sys
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F

if __package__:
    from .mega_tune.reference_wfp4a8 import reference_wfp4a8_moe_ep
else:
    from mega_tune.reference_wfp4a8 import reference_wfp4a8_moe_ep


def worker(rank: int, world_size: int, args):
    import deepgemm.mega as megamoe

    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(args.port)
    torch.cuda.set_device(rank)
    dist.init_process_group(backend="nccl", rank=rank, world_size=world_size)

    H = args.hidden
    IH = args.intermediate_hidden
    E = args.num_experts
    topk = args.topk
    epr = E // world_size
    max_tokens = max(args.tokens)
    cap = max(64, max_tokens)

    # Allocate symmetric buffer for WFP4A8 decode.
    sym_buf = megamoe.get_symm_buffer_for_mega_moe(
        group=dist.group.WORLD,
        num_experts=E,
        num_max_tokens_per_rank=cap,
        num_topk=topk,
        hidden=H,
        intermediate_hidden=IH,
        mode="wfp4a8",
    )

    # Build deterministic random FP4 E2M1 weights + channelwise scales per rank.
    gen = torch.Generator(device="cuda").manual_seed(20261127 + rank)
    w1_u8 = torch.randint(0, 256, (epr, 2 * IH, H // 2), generator=gen, device="cuda", dtype=torch.uint8)
    w2_u8 = torch.randint(0, 256, (epr, H, IH // 2), generator=gen, device="cuda", dtype=torch.uint8)
    w1_sf = torch.empty((epr, 2 * IH), device="cuda", dtype=torch.float32).uniform_(0.005, 0.02, generator=gen)
    w2_sf = torch.empty((epr, H), device="cuda", dtype=torch.float32).uniform_(0.005, 0.02, generator=gen)

    (w1_packed, w1_sf_p), (w2_packed, w2_sf_p) = megamoe.transform_weights_for_mega_moe(
        (w1_u8, w1_sf), (w2_u8, w2_sf), mode="wfp4a8"
    )

    all_passed = True
    for T in args.tokens:
        g_tok = torch.Generator(device="cuda").manual_seed(10000 + T * 17 + rank)
        x_bf16 = (torch.randn((T, H), generator=g_tok, device="cuda", dtype=torch.float32) * 0.2).to(torch.bfloat16)
        logits = torch.randn((T, E), generator=g_tok, device="cuda", dtype=torch.float32)
        scores, topk_idx = torch.topk(logits, topk, dim=-1)
        topk_weights = torch.softmax(scores, dim=-1).to(torch.float32)
        topk_idx = topk_idx.to(torch.int64)

        y = torch.empty((T, H), device="cuda", dtype=torch.bfloat16)
        if args.drop_routes:
            # Prime the combine buffer with nonzero data, then skip routes
            # without changing their weights to exercise stale-slot handling.
            megamoe.mega_moe_preprocess(x_bf16, topk_idx, topk_weights, sym_buf, T, mode="wfp4a8")
            megamoe.wfp4a8_mega_moe(
                y, (w1_packed, w1_sf_p), (w2_packed, w2_sf_p), sym_buf,
                activation_clamp=args.clamp, fast_math=args.fast_math,
            )
            topk_idx[::3, -1] = -1
            if T > 1:
                topk_idx[-1].fill_(-1)

        ref = reference_wfp4a8_moe_ep(
            x_bf16, topk_idx, topk_weights,
            w1_u8, w1_sf, w2_u8, w2_sf,
            rank, world_size, E, args.clamp,
        )

        megamoe.mega_moe_preprocess(x_bf16, topk_idx, topk_weights, sym_buf, T, mode="wfp4a8")
        megamoe.wfp4a8_mega_moe(
            y, (w1_packed, w1_sf_p), (w2_packed, w2_sf_p), sym_buf,
            activation_clamp=args.clamp, fast_math=args.fast_math,
        )
        torch.cuda.synchronize()
        dist.barrier()

        has_nonfinite = (not torch.isfinite(y).all().item()) or (not torch.isfinite(ref).all().item())
        diff = (y.float() - ref.float()).abs()
        max_abs = diff.max().item()
        ref_amax = ref.float().abs().max().item()
        rel_amax = max_abs / max(ref_amax, 1e-6)
        cos = F.cosine_similarity(y.float().reshape(1, -1), ref.float().reshape(1, -1)).item()
        ok = (not has_nonfinite) and (cos > 0.999) and (rel_amax < 0.05)

        # Benchmark decode latency (preprocess + fused kernel).
        for _ in range(args.warmup):
            megamoe.mega_moe_preprocess(x_bf16, topk_idx, topk_weights, sym_buf, T, mode="wfp4a8")
            megamoe.wfp4a8_mega_moe(
                y, (w1_packed, w1_sf_p), (w2_packed, w2_sf_p), sym_buf,
                activation_clamp=args.clamp, fast_math=args.fast_math,
            )
        torch.cuda.synchronize()
        dist.barrier()

        times_us = []
        for _ in range(args.iters):
            dist.barrier()
            ev_s = torch.cuda.Event(enable_timing=True)
            ev_e = torch.cuda.Event(enable_timing=True)
            ev_s.record()
            megamoe.mega_moe_preprocess(x_bf16, topk_idx, topk_weights, sym_buf, T, mode="wfp4a8")
            megamoe.wfp4a8_mega_moe(
                y, (w1_packed, w1_sf_p), (w2_packed, w2_sf_p), sym_buf,
                activation_clamp=args.clamp, fast_math=args.fast_math,
            )
            ev_e.record()
            torch.cuda.synchronize()
            times_us.append(ev_s.elapsed_time(ev_e) * 1000.0)
        times_us.sort()
        med_us = times_us[len(times_us) // 2]

        ok_t = torch.tensor([1 if ok else 0], device="cuda", dtype=torch.int32)
        dist.all_reduce(ok_t, op=dist.ReduceOp.MIN)
        passed = bool(ok_t.item() == 1)
        all_passed = all_passed and passed

        if rank == 0:
            status = "PASS" if passed else "FAIL"
            print(
                f"[WFP4A8 EP{world_size} T={T:3d}] {status} | "
                f"max_abs={max_abs:.5f} rel_amax={rel_amax:.5f} cos={cos:.6f} | "
                f"median={med_us:.1f} us",
                flush=True,
            )

    sym_buf.destroy()
    dist.barrier()
    dist.destroy_process_group()
    if not all_passed:
        sys.exit(1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ranks", type=int, default=4, choices=[2, 4, 8])
    parser.add_argument("--tokens", type=str, default="1,4,16,32,64")
    parser.add_argument("--hidden", type=int, default=5120)
    parser.add_argument("--intermediate-hidden", type=int, default=2304)
    parser.add_argument("--num-experts", type=int, default=384)
    parser.add_argument("--topk", type=int, default=6)
    parser.add_argument("--clamp", type=float, default=10.0)
    parser.add_argument("--fast-math", action="store_true", default=True)
    parser.add_argument("--drop-routes", action="store_true")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--port", type=int, default=29641)
    args = parser.parse_args()
    args.tokens = [int(x) for x in args.tokens.split(",") if x.strip()]

    mp.spawn(worker, args=(args.ranks, args), nprocs=args.ranks, join=True)


if __name__ == "__main__":
    main()
