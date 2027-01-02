# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: MIT

"""End-to-end W4A8 MegaMoE correctness and performance tests for gfx936/gfx938.

Check INT8 preprocessing, dispatch, both INT4 x INT8 projections, SwiGLU,
groupwise/per-token INT8 quantization and combine against a distributed PyTorch reference.
The CI modes default to EP4 and all token counts.

    python3 op_test/ci_test/test_mega_moe_w4a8.py --acc
    python3 op_test/ci_test/test_mega_moe_w4a8.py --per
    python3 op_test/ci_test/test_mega_moe_w4a8.py --per --num-ranks 4 --tokens 512

Standalone runs default to EP4 and 512 tokens, without writing a CSV.

    python3 op_test/ci_test/test_mega_moe_w4a8.py 4 512
    python3 op_test/ci_test/test_mega_moe_w4a8.py 4 512 --bench-only
"""

import argparse
import csv
import math
import os
import warnings
from pathlib import Path

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F

import deepgemm.mega as megamoe

TOKENS = (1, 8, 16, 32, 64, 96, 128, 256, 512, 1024, 2048)
# Per-device MMAC peak in TFLOP/s (TOP/s for INT8).
PEAK_PERFORMANCE = {
    ("gfx938", "FP16", 72): 383.3856,
    ("gfx938", "FP8", 72): 766.7712,
    ("gfx938", "FP8", 64): 681.5744,
    ("gfx938", "INT8", 80): 851.968,
    ("gfx938", "INT8", 72): 766.7712,
    ("gfx938", "INT8", 64): 681.5744,
}
MMAC_DTYPE = "INT8"


def dequant_int4_codes(codes: torch.Tensor) -> torch.Tensor:
    return torch.where(codes < 8, codes, codes - 16).float()


def quant_dequant_int8_rows(
    x: torch.Tensor,
    group_size: int = 0,
    min_amax: float = 1e-4,
) -> torch.Tensor:
    if group_size > 0 and x.shape[1] % group_size == 0:
        grouped = x.reshape(x.shape[0], x.shape[1] // group_size, group_size)
    else:
        grouped = x.unsqueeze(1)
    amax = grouped.abs().amax(dim=-1, keepdim=True).clamp(min=min_amax)
    scale = amax / 127.0
    q = (grouped / scale).clamp(-127.0, 127.0).round()
    return (q * scale).reshape_as(x)


def swiglu_ref(g: torch.Tensor, u: torch.Tensor, clamp: float) -> torch.Tensor:
    return F.silu(g.clamp(max=clamp)) * u.clamp(min=-clamp, max=clamp)


@torch.no_grad()
def reference_w4a8_ep(
    x_local: torch.Tensor,          # [T_local, H] bf16
    topk_idx: torch.Tensor,         # [T_local, topk] int64
    topk_weights: torch.Tensor,     # [T_local, topk] fp32
    w13_codes: torch.Tensor,        # [E_local, 2*IH, H] int8 (0..15)
    w13_scale: torch.Tensor,        # [E_local, 2*IH] fp32
    w2_codes: torch.Tensor,         # [E_local, H, IH] int8 (0..15)
    w2_scale: torch.Tensor,         # [E_local, H] fp32
    rank_idx: int,
    num_ranks: int,
    num_local_experts: int,
    activation_clamp: float,
    l1_group_size: int = 0,
) -> torch.Tensor:
    """Exact rank-distributed PyTorch reference for W4A8 MegaMoE."""
    device = x_local.device
    t_local, hidden = x_local.shape

    x_dq_local = quant_dequant_int8_rows(x_local.float(), min_amax=1e-4)

    x_list = [torch.empty_like(x_dq_local) for _ in range(num_ranks)]
    idx_list = [torch.empty_like(topk_idx) for _ in range(num_ranks)]
    w_list = [torch.empty_like(topk_weights) for _ in range(num_ranks)]
    dist.all_gather(x_list, x_dq_local)
    dist.all_gather(idx_list, topk_idx)
    dist.all_gather(w_list, topk_weights)

    x_all = torch.cat(x_list, dim=0)
    idx_all = torch.cat(idx_list, dim=0)
    w_all = torch.cat(w_list, dim=0)
    total_tokens = x_all.shape[0]

    y_partial = torch.zeros((total_tokens, hidden), device=device, dtype=torch.float32)
    e_start = rank_idx * num_local_experts

    for le in range(num_local_experts):
        ge = e_start + le
        mask = (idx_all == ge)
        if not mask.any():
            continue
        tok_pos, k_pos = torch.nonzero(mask, as_tuple=True)
        a_in = x_all[tok_pos]

        w1_dq = dequant_int4_codes(w13_codes[le]) * w13_scale[le].unsqueeze(-1)
        g_out, u_out = (a_in @ w1_dq.T).chunk(2, dim=-1)
        g_out, u_out = g_out.bfloat16().float(), u_out.bfloat16().float()
        s = swiglu_ref(g_out, u_out, activation_clamp)

        s_dq = quant_dequant_int8_rows(s, group_size=l1_group_size, min_amax=1e-6)

        w2_dq = dequant_int4_codes(w2_codes[le]) * w2_scale[le].unsqueeze(-1)
        l2_out = (s_dq @ w2_dq.T).to(torch.bfloat16).float()

        rw = w_all[tok_pos, k_pos].unsqueeze(-1)
        y_partial.index_add_(0, tok_pos, l2_out * rw)

    dist.all_reduce(y_partial, op=dist.ReduceOp.SUM)
    y_rank = y_partial[rank_idx * t_local : (rank_idx + 1) * t_local]
    return y_rank.to(torch.bfloat16)


def bench_gpu(fn, warmup=2, iters=8, barrier_fn=None):
    for _ in range(warmup):
        out = fn()
    torch.cuda.synchronize()
    starts = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    for i in range(iters):
        if barrier_fn is not None:
            barrier_fn()
        starts[i].record()
        out = fn()
        ends[i].record()
    torch.cuda.synchronize()
    times = sorted(s.elapsed_time(e) for s, e in zip(starts, ends))
    return {
        "median": times[iters // 2],
        "min": times[0],
        "mean": sum(times) / iters,
    }, out


def worker(rank_idx, args, results=None):
    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = str(args.port)
    dist.init_process_group("nccl", rank=rank_idx, world_size=args.num_ranks)
    torch.cuda.set_device(rank_idx)
    try:
        tokens = [args.tokens] if isinstance(args.tokens, int) else args.tokens
        timings = [run_case(rank_idx, args, t) for t in tokens]
        if rank_idx == 0 and results is not None:
            props = torch.cuda.get_device_properties(rank_idx)
            results.put((props.gcnArchName.split(":")[0], props.multi_processor_count, timings))
    finally:
        dist.destroy_process_group()


def _detect_w4a8_path(sym_buffer, hidden: int, ih: int):
    """Return (path_label, l1_quant_group_size) for the active W4A8 runtime path."""
    if getattr(sym_buffer, "_w4a8_mls", None) is not None:
        return "W4A8_MLS", 256
    if getattr(sym_buffer, "_w4a8_hang_fix", None) is not None:
        v42 = (hidden, ih) == (6144, 2048)
        default_ng = 1 if v42 else 3
        ng = int(os.environ.get("W4A8_L1_NGROUP", str(default_ng)) or default_ng)
        return "W4A8_HANG_FIX", 256 * ng
    return "W4A8", 256


def run_case(rank_idx, args, t_local):
    group = dist.group.WORLD
    device = torch.cuda.current_device()

    num_experts = args.num_ranks * args.local_experts
    hidden = args.hidden
    ih = args.intermediate_hidden
    topk = args.topk
    mode = "w4a8"

    torch.manual_seed(1000 + rank_idx)
    torch.cuda.manual_seed(1000 + rank_idx)

    x_local = (torch.randn(t_local, hidden, device=device, dtype=torch.bfloat16) * 0.5).contiguous()
    score = torch.softmax(
        torch.randn(t_local, num_experts, device=device, dtype=torch.float32), dim=-1
    )
    topk_weights, topk_ids = torch.topk(score, topk)
    topk_ids = topk_ids.to(torch.int64).contiguous()
    topk_weights = topk_weights.to(torch.float32).contiguous()
    del score

    w13_codes = torch.randint(
        0, 16, (args.local_experts, 2 * ih, hidden), device=device, dtype=torch.int8
    )
    w2_codes = torch.randint(
        0, 16, (args.local_experts, hidden, ih), device=device, dtype=torch.int8
    )
    w13_scale = torch.rand(
        args.local_experts, 2 * ih, device=device, dtype=torch.float32
    ).add_(0.5).mul_(0.25 / (hidden ** 0.5))
    w2_scale = torch.rand(
        args.local_experts, hidden, device=device, dtype=torch.float32
    ).add_(0.5).mul_(0.25 / (ih ** 0.5))

    sym_buffer = megamoe.get_symm_buffer_for_w4a8_mega_moe(
        group, num_experts, t_local, topk, hidden, ih,
        combine_dtype=args.combine_dtype,
    )
    path, l1_group_size = _detect_w4a8_path(sym_buffer, hidden, ih)

    y_ref = None
    if not args.bench_only:
        y_ref = reference_w4a8_ep(
            x_local, topk_ids, topk_weights,
            w13_codes, w13_scale, w2_codes, w2_scale,
            rank_idx, args.num_ranks, args.local_experts,
            args.clamp, l1_group_size=l1_group_size,
        )

    l1_weights, l2_weights = megamoe.transform_w4a8_weights_for_mega_moe(
        (w13_codes, w13_scale), (w2_codes, w2_scale)
    )
    del w13_codes, w2_codes, w13_scale, w2_scale
    torch.cuda.empty_cache()

    y = torch.zeros(t_local, hidden, device=device, dtype=torch.bfloat16)

    def run_once():
        megamoe.w4a8_mega_moe_preprocess(
            x_local, topk_ids, topk_weights, sym_buffer, t_local
        )
        megamoe.w4a8_mega_moe(
            y, l1_weights, l2_weights, sym_buffer,
            activation_clamp=args.clamp, fast_math=args.fast_math,
            combine_dtype=args.combine_dtype,
        )
        return y

    stats, out = bench_gpu(
        run_once, warmup=args.warmup, iters=args.iters, barrier_fn=dist.barrier
    )
    torch.cuda.synchronize()

    finite = bool(torch.isfinite(out.float()).all().item())
    # Per-rank effective GEMM FLOPs: tokens * topk * (2*H*2*IH + 2*IH*H) = 6 * T * topk * H * IH
    flops = 6.0 * t_local * topk * hidden * ih
    tflops = flops / (stats["median"] * 1e-3) / 1e12

    if y_ref is not None:
        a = out.float()
        b = y_ref.float()
        diff = (a - b).abs()
        rel_l2 = diff.norm().item() / max(b.norm().item(), 1e-6)
        max_abs = diff.max().item()
        mean_abs = diff.mean().item()
        violations = int((~torch.isclose(a, b, atol=0.1, rtol=0.2)).sum().item())
        ok = finite and violations == 0 and rel_l2 <= 0.06
        if rank_idx == 0 or not ok:
            print(
                f"[rank {rank_idx}] {path} T={t_local} "
                f"med={stats['median']:.3f}ms min={stats['min']:.3f}ms ({tflops:.1f} TF/s) | "
                f"rel_l2={rel_l2:.5f} max_abs={max_abs:.5f} mean_abs={mean_abs:.5f} "
                f"violations={violations} finite={finite} -> {'PASS' if ok else 'FAIL'}",
                flush=True,
            )
        assert ok, (
            f"Rank {rank_idx} T={t_local} {path} accuracy check failed: "
            f"violations={violations}, rel_l2={rel_l2:.6g}, finite={finite}"
        )
    else:
        if rank_idx == 0:
            print("------------------------------------------------------")
            print(f"test cases: rank: {rank_idx} mode: {path} tokens: {t_local} "
                  f"hidden: {hidden} intermediate_hidden: {ih} topk: {topk}")
            print(f"latency: {stats['median'] * 1000:.2f} us, {tflops:.2f} TFlops")
            print(f"min latency: {stats['min'] * 1000:.2f} us, "
                  f"mean latency: {stats['mean'] * 1000:.2f} us")
            print("------------------------------------------------------", flush=True)
        assert finite, f"Rank {rank_idx} T={t_local} produced non-finite output!"

    sym_buffer.destroy()
    dist.barrier()
    return dict(tokens=t_local, tflops=tflops, **stats)


def add_case_arguments(p):
    p.add_argument("--combine-dtype", choices=("int8", "fp8", "bf16"),
                   help="W4A8 MLS prefill peer writeback format (default: fp8)")
    p.add_argument("--local-experts", type=int, default=48)
    p.add_argument("--hidden", type=int, default=5120)
    p.add_argument("--intermediate-hidden", type=int, default=2304)
    p.add_argument("--topk", type=int, default=6)
    p.add_argument("--clamp", type=float, default=10.0)
    p.add_argument("--fast-math", action="store_true", default=True)
    p.add_argument("--no-fast-math", dest="fast_math", action="store_false")
    p.add_argument("--warmup", type=int, default=2)
    p.add_argument("--iters", type=int, default=8)
    p.add_argument("--port", type=int, default=29564)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--acc", action="store_true",
                      help="check every rank against the distributed PyTorch reference")
    mode.add_argument("--per", action="store_true",
                      help="benchmark and write test_mega_moe_w4a8.csv beside this script")
    mode.add_argument("--bench-only", action="store_true", help="standalone benchmark without CSV output")
    parser.add_argument("ranks", type=int, nargs="?", help="standalone EP size (default: 4)")
    parser.add_argument("count", type=int, nargs="?", help="standalone tokens per rank (default: 512)")
    parser.add_argument("--num-ranks", type=int, help="EP size (default: 4)")
    parser.add_argument("--tokens", type=int, help="run a single token count per rank")
    parser.add_argument("--peak-tflops", type=float, help="override the single-device INT8 peak")
    add_case_arguments(parser)
    args = parser.parse_args()
    if args.ranks is not None:
        if args.num_ranks is not None or args.tokens is not None:
            parser.error("use either positional ranks/count or --num-ranks and --tokens")
        args.num_ranks, args.tokens = args.ranks, args.count
    if args.num_ranks is None:
        args.num_ranks = 4
    if args.tokens is None:
        args.tokens = TOKENS if args.acc or args.per else 512
    args.bench_only = args.per or args.bench_only
    if not __debug__:
        parser.error("CI requires assertions. Disable Python optimization (-O or PYTHONOPTIMIZE).")
    if args.num_ranks <= 0 or (isinstance(args.tokens, int) and args.tokens <= 0):
        parser.error("--num-ranks and --tokens must be positive")
    if args.warmup < 0 or args.iters <= 0:
        parser.error("--warmup must be non-negative and --iters must be positive")
    if args.peak_tflops is not None and not (math.isfinite(args.peak_tflops) and args.peak_tflops > 0):
        parser.error("--peak-tflops must be finite and positive")
    return args


def write_performance(args, arch, num_cus, timings):
    key = (arch, MMAC_DTYPE, num_cus)
    peak = args.peak_tflops if args.peak_tflops is not None else PEAK_PERFORMANCE.get(key)
    if peak is None:
        warnings.warn(f"Unknown MMAC peak for {key}. MFU is N/A. Set --peak-tflops to supply it.")

    rows = []
    for stats in timings:
        rows.append({
            "arch": arch,
            "mmac_dtype": MMAC_DTYPE,
            "num_cus": num_cus,
            "peak_tflops": peak if peak is not None else "N/A",
            "num_ranks": args.num_ranks,
            "tokens_per_rank": stats["tokens"],
            "num_experts": args.num_ranks * args.local_experts,
            "local_experts": args.local_experts,
            "hidden": args.hidden,
            "intermediate_hidden": args.intermediate_hidden,
            "topk": args.topk,
            "MegaMoE latency(us)": stats["median"] * 1000,
            "MegaMoE min latency(us)": stats["min"] * 1000,
            "MegaMoE mean latency(us)": stats["mean"] * 1000,
            "MegaMoE TFlops": stats["tflops"],
            "MegaMoE MFU(%)": 100 * stats["tflops"] / peak if peak is not None else "N/A",
        })
    path = Path(__file__).resolve().with_suffix(".csv")
    with path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(
            {key: f"{value:.2f}" if isinstance(value, float) else value
             for key, value in row.items()} for row in rows
        )
    print(f"saved {path}", flush=True)


def main():
    args = parse_args()
    if torch.cuda.device_count() < args.num_ranks:
        raise RuntimeError(
            f"MegaMoE W4A8 requires {args.num_ranks} visible devices, found {torch.cuda.device_count()}"
        )
    results = mp.get_context("spawn").SimpleQueue() if args.per else None
    mp.spawn(worker, args=(args, results), nprocs=args.num_ranks, join=True)
    # Only publish results after every rank has passed its checks and exited.
    if results is not None:
        write_performance(args, *results.get())


if __name__ == "__main__":
    main()
