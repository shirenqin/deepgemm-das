# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: MIT

"""Communication regression without DeepEP or a second fused-kernel oracle.

Sparse W4 weights select input feature 0 in both linears. All SwiGLU
channels are identical, so INT8 requantization reconstructs that scalar.
An independent torch formula predicts every output channel using distinct
expert/channel scales. Dense random-weight coverage lives in the EP test.

Example (16 gfx938 GPUs):
  PYTHONPATH=$PWD python3 op_test/test_mega_moe_w4a8_comm_sync.py \
    --ranks 16 --tokens 512 --iterations 32 --mixed-ndisp
"""

import argparse
import json
import os
import random
import time
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F

import deepgemm.mega as mega
from deepgemm.mega import _C


def scales(experts, hidden):
    gate = 1.0 + (experts % 31).float() / 32.0
    up = 0.5 + (experts // 31).float() / 16.0
    down = (0.5 + experts.float().unsqueeze(-1) / 512.0
            + (torch.arange(hidden, device=experts.device) % 16).float() / 64.0)
    return gate, up, down


def make_payload(rank, nr, epr, hidden, topk, capacity, iteration, routing,
                 token_count=None, activation_clamp=10.0, activation_scale=1.0,
                 signed_input=False):
    mode = ("balanced", "hot", "empty_dest", "uneven")[iteration % 4]
    if routing != "cycle":
        mode = routing
    n = capacity
    if mode == "uneven":
        n = 0 if rank == nr - 1 else max(1, capacity - (rank % 3) * 17)
    if token_count is not None:
        n = token_count
    device = torch.cuda.current_device()
    x = torch.zeros((n, hidden), dtype=torch.bfloat16, device=device)
    x[:, 0] = ((torch.arange(n, device=device) + rank * 7 + iteration * 3) % 64
               + 64).float() / 128.0
    if signed_input:
        x[1::2, 0].neg_()
    x[:, -1] = 1.0  # Per-token quantization scale is exactly 1/127.
    route = torch.arange(n * topk, device=device).view(n, topk)
    if mode == "random":
        ids = torch.rand((n, nr * epr), device=device).topk(topk, dim=1).indices
    elif mode == "hot":
        ids = route % topk  # R*T rows/expert; T=512,R=16 crosses 4096.
    else:
        expert_limit = (nr - 1) * epr if mode == "empty_dest" else nr * epr
        ids = (route + rank * capacity * topk + iteration * 13) % expert_limit
    ids = ids.to(torch.int64).contiguous()
    weights = (torch.arange(1, topk + 1, device=device, dtype=torch.float32)
               + (iteration % 3))
    weights = (weights / weights.sum()).expand(n, topk).contiguous()
    expected = torch.zeros((n, hidden), dtype=torch.float32, device=device)
    x0 = torch.round(x[:, 0].float() * 127.0) / 127.0
    for k in range(topk):
        gate, up, down = scales(ids[:, k], hidden)
        gate = (x0 * (gate * activation_scale)).to(torch.bfloat16).float()
        up = (x0 * (up * activation_scale)).to(torch.bfloat16).float()
        gate = gate.clamp(max=activation_clamp)
        up = up.clamp(-activation_clamp, activation_clamp)
        act = F.silu(gate) * up
        # Each expert output is BF16 before top-k FP32 accumulation.
        expert_out = (act.unsqueeze(-1) * down).to(torch.bfloat16).float()
        expected += weights[:, k:k + 1] * expert_out
    return mode, x, ids, weights, expected.to(torch.bfloat16)


def assert_workspace_clean(sym, nr, epr):
    align = lambda x, a: (x + a - 1) // a * a
    header = align(align(align(nr * 8, 16) + nr * 8, 16) + 4, 16)
    ne = nr * epr
    count_begin = header + 24  # Historical reservation retained by this fix.
    count_bytes = (2 * ne + epr) * 8
    assert torch.count_nonzero(sym.buffer[count_begin:count_begin + count_bytes]).item() == 0
    arrival_begin = count_begin + count_bytes
    pool_blocks = sym.l1_acts.shape[0] // 8  # W4A8 minimum candidate block M.
    arrival_end = arrival_begin + pool_blocks * 4
    assert torch.count_nonzero(sym.buffer[arrival_begin:arrival_end]).item() == 0
    mask_begin = arrival_begin + align(pool_blocks, 2) * 4
    assert torch.count_nonzero(sym.buffer[mask_begin:mask_begin + pool_blocks * 8]).item() == 0
    counters = sym.buffer[header:header + 12].view(torch.int32)
    assert bool(((counters & 0xffff) == 0).all().item())


def worker(rank, args):
    torch.set_num_threads(1)
    torch.cuda.set_device(rank)
    torch.manual_seed(args.seed + rank)
    delay_rng = random.Random(args.seed + rank * 100003)
    dist.init_process_group("nccl", rank=rank, world_size=args.ranks,
                            timeout=timedelta(seconds=180))
    hidden, ih, topk, epr = ((5120, 2304, 6, 48) if args.shape == "v41"
                              else (6144, 2048, 8, 16))
    ndisp = (32, 48, 64)[rank % 3] if args.mixed_ndisp else args.ndisp
    os.environ["W4A8_NDISP"] = str(ndisp)
    os.environ["W4A8_SPIN_TRAP"] = str(args.spin_trap)
    os.environ["W4A8_HOST_SYNC"] = "0"
    if args.prepull == "off":
        os.environ["W4A8_L1_PREPULL_EXPERTS"] = "0"
        os.environ["W4A8_L1_PULL_SMS"] = "0"
    elif args.prepull == "on":
        os.environ["W4A8_L1_PREPULL_EXPERTS"] = "2"
        os.environ["W4A8_L1_PULL_SMS"] = "16"
    else:
        os.environ.pop("W4A8_L1_PREPULL_EXPERTS", None)
        os.environ.pop("W4A8_L1_PULL_SMS", None)
    experts = torch.arange(rank * epr, (rank + 1) * epr, device="cuda")
    gate, up, down = scales(experts, hidden)
    gate = gate * args.activation_scale
    up = up * args.activation_scale
    w1 = torch.zeros((epr, 2 * ih, hidden), device="cuda", dtype=torch.int8)
    w2 = torch.zeros((epr, hidden, ih), device="cuda", dtype=torch.int8)
    w1[:, :, 0] = 1
    w2[:, :, 0] = 1
    sf1 = torch.cat((gate[:, None].expand(-1, ih), up[:, None].expand(-1, ih)), 1).contiguous()
    l1, l2 = mega.transform_w4a8_weights_for_mega_moe((w1, sf1), (w2, down))
    del w1, w2
    sym = mega.get_symm_buffer_for_w4a8_mega_moe(
        dist.group.WORLD, nr_experts := args.ranks * epr, args.tokens,
        topk, hidden, ih)
    # Invalid limits must fail before any rank enters the device protocol.
    empty_y = torch.empty((0, hidden), dtype=torch.bfloat16, device="cuda")
    try:
        mega.w4a8_mega_moe(empty_y, l1, l2, sym, activation_clamp=-1.0)
    except RuntimeError as exc:
        assert "activation_clamp must be >= 0" in str(exc)
    else:
        raise AssertionError("negative activation_clamp was accepted")
    if rank == 0:
        print(f"[sync-test] extension={_C.__file__} ranks={args.ranks} shape={args.shape} "
              f"iterations={args.iterations} mixed_ndisp={args.mixed_ndisp} "
              f"prepull={args.prepull} spin_trap={args.spin_trap}", flush=True)
    worst = 0.0
    activation_clamp = 10.0 if args.activation_clamp is None else args.activation_clamp
    # Omitting the keyword exercises the public default, rather than testing
    # only calls that explicitly supply 10.
    activation_kwargs = ({} if args.activation_clamp is None else
                         {"activation_clamp": args.activation_clamp})
    if rank == 0:
        print(f"[sync-test] clamp={activation_clamp} activation_scale={args.activation_scale} "
              f"signed_input={args.signed_input} fast_math={args.fast_math}", flush=True)
    for first in range(0, args.iterations, args.batch):
        batch = [make_payload(rank, args.ranks, epr, hidden, topk, args.tokens, i, args.routing,
                              args.token_counts[rank] if args.token_counts else None,
                              activation_clamp, args.activation_scale, args.signed_input)
                 for i in range(first, min(first + args.batch, args.iterations))]
        outputs = [torch.full_like(p[-1], float("nan")) for p in batch]
        torch.cuda.synchronize()
        dist.barrier()
        if rank == 0:
            print(f"[sync-test] start batch {first} count={len(batch)}", flush=True)
        # No host/GPU synchronization or rank collectives between launches.
        for (_, x, ids, weights, _), y in zip(batch, outputs):
            if args.launch_skew_ms:
                time.sleep(delay_rng.random() * args.launch_skew_ms / 1000.0)
            mega.w4a8_mega_moe_preprocess(x, ids, weights, sym, x.shape[0])
            mega.w4a8_mega_moe(y, l1, l2, sym,
                               fast_math=args.fast_math == "on", **activation_kwargs)
        torch.cuda.synchronize()
        ok = True
        for index, ((mode, _, _, _, expected), y) in enumerate(zip(batch, outputs), first):
            error = (y.float() - expected.float()).abs()
            worst = max(worst, error.max().item() if error.numel() else 0.0)
            close = bool(torch.isclose(y, expected, atol=2e-3, rtol=1e-2).all().item())
            if not close:
                print(f"[sync-test] FAIL rank={rank} iteration={index} mode={mode} "
                      f"max_abs={error.max().item()}", flush=True)
            ok = ok and close
        try:
            assert_workspace_clean(sym, args.ranks, epr)
        except AssertionError:
            print(f"[sync-test] FAIL rank={rank}: workspace not clean", flush=True)
            ok = False
        flag = torch.tensor([int(ok)], device="cuda", dtype=torch.int32)
        dist.all_reduce(flag, op=dist.ReduceOp.MIN)
        assert flag.item() == 1, "communication regression failed"
        if rank == 0:
            print(f"[sync-test] batch {first}..{first + len(batch) - 1} PASS", flush=True)
    maximum = torch.tensor([worst], device="cuda")
    dist.all_reduce(maximum, op=dist.ReduceOp.MAX)
    if rank == 0:
        result = dict(vars(args), status="PASS", max_abs=maximum.item(),
                      extension=_C.__file__, experts=nr_experts)
        print(f"[sync-test] PASS max_abs={maximum.item():.8f}", flush=True)
        if args.report:
            Path(args.report).write_text(json.dumps(result, indent=2) + "\n")
    sym.destroy()
    dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ranks", type=int, default=16)
    parser.add_argument("--shape", choices=("v41", "v42"), default="v42")
    parser.add_argument("--tokens", type=int, default=512)
    parser.add_argument("--iterations", type=int, default=32)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--ndisp", type=int, choices=(32, 48, 64), default=48)
    parser.add_argument("--mixed-ndisp", action="store_true")
    parser.add_argument("--spin-trap", type=int, choices=(0, 1), default=1)
    parser.add_argument("--prepull", choices=("auto", "off", "on"), default="auto")
    parser.add_argument("--routing", choices=("cycle", "random", "balanced", "hot", "empty_dest", "uneven"), default="cycle")
    parser.add_argument("--token-counts", help="comma-separated input counts; each <= --tokens capacity")
    parser.add_argument("--launch-skew-ms", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--activation-clamp", type=float,
                        help="SwiGLU clamp; omit to test the public default (10)")
    parser.add_argument("--activation-scale", type=float, default=1.0,
                        help="multiply gate/up weight scales to exercise clipping")
    parser.add_argument("--signed-input", action="store_true")
    parser.add_argument("--fast-math", choices=("on", "off"), default="on")
    parser.add_argument("--report", default=os.environ.get("W4A8_CASE_REPORT"))
    args = parser.parse_args()
    if args.ranks < 2 or min(args.tokens, args.iterations, args.batch) <= 0:
        parser.error("ranks >= 2 and positive tokens/iterations/batch required")
    if args.launch_skew_ms < 0:
        parser.error("launch skew must be nonnegative")
    if args.activation_clamp is not None and not args.activation_clamp >= 0:
        parser.error("activation clamp must be >= 0")
    if not args.activation_scale > 0:
        parser.error("activation scale must be positive")
    if args.token_counts:
        try:
            args.token_counts = [int(n) for n in args.token_counts.split(",")]
        except ValueError:
            parser.error("token counts must be integers")
        if len(args.token_counts) != args.ranks or not all(0 <= n <= args.tokens for n in args.token_counts):
            parser.error("one token count per rank required, in [0, --tokens]")
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", "29631")
    mp.spawn(worker, args=(args,), nprocs=args.ranks, join=True)
