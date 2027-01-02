# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: MIT

"""Test script for HCU gfx938 MegaMoE W4A8 (V4.1, BM=64 fused).

Scope of this port: BM=64 fused, two instantiated shapes:
  * 5120/2304, topk=6, 48 experts/rank (existing 8-rank config);
  * 6144/2048, topk=8, 16 experts/rank (16-rank target).
BM=16/32 split (decode) and the V4 (7168/3072) shape are not built.

Pipeline (standalone W4A8 entry points):

  megamoe.transform_w4a8_weights_for_mega_moe((w_u4, sf), (w_u4, sf))
  megamoe.get_symm_buffer_for_w4a8_mega_moe(group, E, T_max, topk, H, IH)
  megamoe.w4a8_mega_moe_preprocess(x, idx, w, sym, T)
  megamoe.w4a8_mega_moe(y, l1, l2, sym)

Data generation deliberately mirrors mega-moe's
tests/test_mega_moe_w4a8_ep.py so the same seed produces the same inputs on
both builds -- that is what makes the bit-exact comparison possible.

Env:
  DG_TEST_DUMP=<dir>   save this rank's y (and the inputs) for bit-exact
                       comparison against another build with the same seed.
  BENCH_WARMUP / BENCH_ITERS   default 2 / 8.
  DG_INPUT_TOKENS      override per-rank token count (default: argv).
"""

import os
import sys

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

import deepgemm.mega as megamoe

BENCH_WARMUP = int(os.environ.get("BENCH_WARMUP", "2"))
BENCH_ITERS = int(os.environ.get("BENCH_ITERS", "8"))


def bench_gpu(fn, *args, warmup=BENCH_WARMUP, iters=BENCH_ITERS, barrier_fn=None, **kwargs):
    for _ in range(warmup):
        out = fn(*args, **kwargs)
    torch.cuda.synchronize()

    starts = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    for i in range(iters):
        if barrier_fn is not None:
            barrier_fn()
        starts[i].record()
        out = fn(*args, **kwargs)
        ends[i].record()
    torch.cuda.synchronize()
    times = sorted(s.elapsed_time(e) for s, e in zip(starts, ends))
    return {
        "median": times[iters // 2],
        "p95": times[min(iters - 1, int(iters * 0.95))],
        "min": times[0],
        "mean": sum(times) / iters,
    }, out


def run_fused(x_local, topk_idx, topk_weights, l1_weights, l2_weights, y, sym_buffer):
    num_tokens = x_local.shape[0]
    megamoe.w4a8_mega_moe_preprocess(
        x_local, topk_idx, topk_weights, sym_buffer, num_tokens
    )
    megamoe.w4a8_mega_moe(
        y, l1_weights, l2_weights, sym_buffer,
    )
    return y


def test(rank_idx, num_ranks, num_experts, num_topk, tokens, hidden, intermediate_hidden):
    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = os.environ.get("MASTER_PORT", "29500")
    dist.init_process_group("nccl", rank=rank_idx, world_size=num_ranks)
    torch.cuda.set_device(rank_idx)
    group = dist.group.WORLD

    tokens_local = os.environ.get("DG_INPUT_TOKENS")
    tokens_local = int(tokens_local) if tokens_local else tokens // num_ranks
    num_local_experts = num_experts // num_ranks
    device = torch.cuda.current_device()
    print(
        f"[rank {rank_idx}] W4A8 EP tokens_local={tokens_local} experts={num_experts} "
        f"local_e={num_local_experts} H={hidden} IH={intermediate_hidden} topk={num_topk}",
        flush=True,
    )

    # --- inputs: same generation order/RNG as mega-moe's W4A8 EP test ---
    # rank+1 is the fixed seed for a given rank count; keep it so two builds
    # (mega-moe and deepgemm) see bit-identical inputs.
    torch.manual_seed(rank_idx + 1)
    torch.cuda.manual_seed(rank_idx + 1)

    x_local = torch.rand(tokens_local, hidden, device=device, dtype=torch.bfloat16)
    score = torch.softmax(
        torch.rand(tokens_local, num_experts, device=device, dtype=torch.float32), dim=-1
    )
    topk_weights, topk_ids = torch.topk(score, num_topk)
    topk_ids = topk_ids.to(torch.int64).contiguous()
    topk_weights = topk_weights.to(torch.float32).contiguous()
    del score
    torch.cuda.empty_cache()

    # --- weights: random u4 + independent per-channel scales (same as mega-moe) ---
    print(f"[rank {rank_idx}] >>> generating u4 weights", flush=True)
    w13_u4 = torch.randint(
        0, 15, (num_local_experts, 2 * intermediate_hidden, hidden),
        device=device, dtype=torch.int8,
    )
    w2_u4 = torch.randint(
        0, 15, (num_local_experts, hidden, intermediate_hidden),
        device=device, dtype=torch.int8,
    )
    w13_scale = torch.rand(
        num_local_experts, 2 * intermediate_hidden, device=device, dtype=torch.float32
    ).mul_(0.02).add_(0.001)
    w2_scale = torch.rand(
        num_local_experts, hidden, device=device, dtype=torch.float32
    ).mul_(0.02).add_(0.001)

    l1_weights, l2_weights = megamoe.transform_w4a8_weights_for_mega_moe(
        (w13_u4, w13_scale), (w2_u4, w2_scale)
    )
    del w13_u4, w2_u4, w13_scale, w2_scale
    torch.cuda.empty_cache()
    print(
        f"[rank {rank_idx}] <<< packed L1={tuple(l1_weights[0].shape)} "
        f"L2={tuple(l2_weights[0].shape)}", flush=True,
    )

    # T_max = tokens_local: the pool sizing only needs the capacity, and the
    # W4A8 local buffer is ~5.5 GB at T_max=4096.
    sym_buffer = megamoe.get_symm_buffer_for_w4a8_mega_moe(
        group, num_experts, tokens_local, num_topk, hidden, intermediate_hidden,
    )
    print(f"[rank {rank_idx}] SymmBuffer ready, mode={sym_buffer.mode}", flush=True)

    y = torch.zeros(tokens_local, hidden, device=device, dtype=torch.bfloat16)
    fused_args = (x_local, topk_ids, topk_weights, l1_weights, l2_weights, y, sym_buffer)

    t_fused, out = bench_gpu(
        run_fused, *fused_args, barrier_fn=dist.barrier
    )
    y = out
    torch.cuda.synchronize()

    finite = bool(torch.isfinite(y.float()).all().item()) if y.numel() else True
    y_min = y.min().item() if y.numel() else 0.0
    y_max = y.max().item() if y.numel() else 0.0
    y_absmean = y.float().abs().mean().item() if y.numel() else 0.0
    print(f"---------------- fused_mega_moe_w4a8 total: {t_fused}ms, rank_idx:{rank_idx}")
    print(
        f"[rank {rank_idx}] y min={y_min:.6f} max={y_max:.6f} absmean={y_absmean:.6f} "
        f"finite={finite}", flush=True,
    )

    dump_dir = os.environ.get("DG_TEST_DUMP", "").strip()
    if dump_dir:
        os.makedirs(dump_dir, exist_ok=True)
        torch.save(
            {
                "rank": rank_idx,
                "y": y.detach().cpu(),
                "x": x_local.detach().cpu(),
                "topk_idx": topk_ids.detach().cpu(),
                "topk_weights": topk_weights.detach().cpu(),
                "tokens_local": tokens_local,
            },
            os.path.join(dump_dir, f"w4a8_rank{rank_idx}.pt"),
        )
        print(f"[rank {rank_idx}] dumped -> {dump_dir}", flush=True)

    passed = finite
    print(f"test rank {rank_idx} {'PASS' if passed else 'FAIL'}", flush=True)
    if not passed:
        print(f"[rank {rank_idx}] CHECK_FAILED (non-fatal): non-finite output")

    sym_buffer.destroy()
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    num_ranks = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    local_tokens = int(sys.argv[2]) if len(sys.argv) > 2 else 512
    num_experts = num_ranks * int(os.environ.get("DG_LOCAL_EXPERTS", "48"))
    num_topk = int(os.environ.get("DG_NUM_TOPK", "6"))
    hidden = int(os.environ.get("DG_HIDDEN", "5120"))
    intermediate_hidden = int(os.environ.get("DG_INTERMEDIATE_HIDDEN", "2304"))
    assert (hidden, intermediate_hidden) in ((5120, 2304), (6144, 2048)), \
        "W4A8 supports 5120/2304 (topk=6) and 6144/2048 (topk=8)"
    assert (hidden, intermediate_hidden, num_topk) in (
        (5120, 2304, 6), (6144, 2048, 8)), \
        "W4A8 shape/topk pairs are (5120, 2304, 6) and (6144, 2048, 8)"
    mp.spawn(
        test,
        args=(num_ranks, num_experts, num_topk, num_ranks * local_tokens,
              hidden, intermediate_hidden),
        nprocs=num_ranks,
        join=True,
    )
