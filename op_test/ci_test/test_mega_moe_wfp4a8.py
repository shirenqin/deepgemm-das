# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: MIT

"""End-to-end WFP4A8 MegaMoE correctness and performance tests for gfx938.

Check FP8 preprocessing, dispatch, both FP4 x FP8 projections, SwiGLU,
groupwise FP8 quantization and combine against a distributed PyTorch reference.
By default, all modes use one EP rank per device visible to PyTorch.
The CI modes run all token counts by default.

    python3 op_test/ci_test/test_mega_moe_wfp4a8.py --acc
    python3 op_test/ci_test/test_mega_moe_wfp4a8.py --acc-runtime --num-ranks 4
    python3 op_test/ci_test/test_mega_moe_wfp4a8.py --acc --num-ranks 8 --tokens 4096 --combine-dtype int8
    python3 op_test/ci_test/test_mega_moe_wfp4a8.py --per
    python3 op_test/ci_test/test_mega_moe_wfp4a8.py --per --num-ranks 4 --tokens 512

Standalone runs default to 512 tokens per rank, without writing a CSV.

    python3 op_test/ci_test/test_mega_moe_wfp4a8.py 4 512 --ngroup 3
    python3 op_test/ci_test/test_mega_moe_wfp4a8.py --bench-only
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

import deepgemm.mega as megamoe

TOKENS = (1, 8, 16, 32, 64, 96, 128, 256, 512, 1024, 2048, 4096, 8192)
# Per-device MMAC peak in TFLOP/s (TOP/s for INT8).
PEAK_PERFORMANCE = {
    ("gfx938", "FP16", 72): 383.3856,
    ("gfx938", "FP8", 72): 766.7712,
    ("gfx938", "FP8", 64): 681.5744,
    ("gfx938", "INT8", 80): 851.968,
}
# Both FP8 x FP8 and FP8 x BF8 use the FP8 peak for this benchmark.
MMAC_DTYPE = "FP8"


E2M1_LUT = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
]


def dequant_fp4_codes(codes: torch.Tensor) -> torch.Tensor:
    lut = torch.tensor(E2M1_LUT, device=codes.device, dtype=torch.float32)
    return lut[(codes.to(torch.int64) & 0xF)]


def quant_dequant_fp8_rows(x: torch.Tensor, min_amax: float = 1e-4) -> torch.Tensor:
    amax = x.abs().amax(dim=-1, keepdim=True).clamp(min=min_amax)
    scale = amax / 448.0
    q = (x / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return q.float() * scale


def swiglu_ref(g: torch.Tensor, u: torch.Tensor, clamp: float) -> torch.Tensor:
    g = g.clamp(max=clamp)
    u = u.clamp(min=-clamp, max=clamp)
    return (g * torch.sigmoid(g)) * u


@torch.no_grad()
def reference_wfp4a8_ep(
    x_local: torch.Tensor,          # [T_local, H] bf16
    topk_idx: torch.Tensor,         # [T_local, topk] int64
    topk_weights: torch.Tensor,     # [T_local, topk] fp32
    w13_codes: torch.Tensor,        # [E_local, 2*IH, H] uint8/int8 (0..15)
    w13_scale: torch.Tensor,        # [E_local, 2*IH] fp32
    w2_codes: torch.Tensor,         # [E_local, H, IH] uint8/int8 (0..15)
    w2_scale: torch.Tensor,         # [E_local, H] fp32
    rank_idx: int,
    num_ranks: int,
    num_local_experts: int,
    activation_clamp: float,
    l1_ngroup: int,
) -> torch.Tensor:
    """Exact rank-distributed PyTorch reference for WFP4A8 MegaMoE."""
    device = x_local.device
    t_local, hidden = x_local.shape
    ih = w2_codes.shape[2]
    num_topk = topk_idx.shape[1]
    group_cols = 256 * l1_ngroup

    # 1. Input preprocess (bf16 -> fp8 per-token -> dequant to fp32)
    x_dq_local = quant_dequant_fp8_rows(x_local.float(), min_amax=1e-4)

    # All-gather x_dq, topk_idx, topk_weights across ranks
    x_list = [torch.empty_like(x_dq_local) for _ in range(num_ranks)]
    idx_list = [torch.empty_like(topk_idx) for _ in range(num_ranks)]
    w_list = [torch.empty_like(topk_weights) for _ in range(num_ranks)]
    dist.all_gather(x_list, x_dq_local)
    dist.all_gather(idx_list, topk_idx)
    dist.all_gather(w_list, topk_weights)

    x_all = torch.cat(x_list, dim=0)        # [R*T, H]
    idx_all = torch.cat(idx_list, dim=0)    # [R*T, topk]
    w_all = torch.cat(w_list, dim=0)        # [R*T, topk]
    total_tokens = x_all.shape[0]

    # Local expert computation -> accumulate weighted contributions into [R*T, H]
    y_partial = torch.zeros((total_tokens, hidden), device=device, dtype=torch.float32)
    e_start = rank_idx * num_local_experts

    for le in range(num_local_experts):
        ge = e_start + le
        mask = (idx_all == ge)
        if not mask.any():
            continue
        tok_pos, k_pos = torch.nonzero(mask, as_tuple=True)
        a_in = x_all[tok_pos]  # [M, H]

        # Dequantize L1 gate/up weights: [2*IH, H]
        w1_dq = dequant_fp4_codes(w13_codes[le]) * w13_scale[le].unsqueeze(-1)
        g_out = a_in @ w1_dq[:ih].T
        u_out = a_in @ w1_dq[ih:].T
        s = swiglu_ref(g_out, u_out, activation_clamp)  # [M, IH]

        # Groupwise FP8 E4M3 quantization matching L1 epilogue
        m_cnt = s.shape[0]
        s_grp = s.view(m_cnt, ih // group_cols, group_cols)
        s_dq = quant_dequant_fp8_rows(s_grp, min_amax=1e-10).view(m_cnt, ih)

        # Dequantize L2 weight: [H, IH]
        w2_dq = dequant_fp4_codes(w2_codes[le]) * w2_scale[le].unsqueeze(-1)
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
    if args.ngroup > 0:
        os.environ["W4A8_L1_NGROUP"] = str(args.ngroup)
    dist.init_process_group("nccl", rank=rank_idx, world_size=args.num_ranks)
    torch.cuda.set_device(rank_idx)
    try:
        if getattr(args, "acc_runtime", False):
            # Check the native boundary before allocating a buffer. The same
            # validation protects direct callers and SymmBuffer construction.
            for shape, message in (
                ((3, 48, 64, 1, 512, 256), "EP"),
                ((1, 129, 64, 1, 512, 256), "experts per rank"),
                ((2, 16, 64, 9, 512, 256), "TopK"),
                ((1, 32, 64, 0, 512, 256), "TopK"),
                ((1, 64, 64, 33, 512, 256), "TopK"),
                ((4, 64, 64, 257, 512, 256), "TopK"),
                ((1, 32, 64, 1, 768, 256), "divisible by 512"),
                ((1, 32, 64, 1, 512, 384), "divisible by 256"),
                ((1, 32, 64, 1, 512, 3328), "3072"),
                ((1, 32, 1 << 22, 1, 512, 256), "capacity"),
            ):
                try:
                    megamoe._C.wfp4a8_prefill_config(*shape)
                except RuntimeError as exc:
                    assert message in str(exc), (shape, exc)
                else:
                    raise AssertionError(f"Invalid Prefill shape accepted: {shape}")

            # A half-wave Pull, an odd number of L2 panels, and both ends
            # of the scheduler's TopK and local expert ranges.
            for t, h, ih, k, epr, dtype in (
                (17, 512, 256, 1, 3, None),
                (65, 1536, 512, 12, 16, "fp8"),
                (3, 1024, 256, 32, 32, "int8"),
                (63, 512, 3072, 3, 4, "bf16"),
                (4, 512, 256, 31, 128, None),
                # A known H/IH/TopK with an unregistered expert partition must
                # accept generic FP8 rather than a fixed-shape BF16 fallback.
                (17, 5120, 2304, 6, 8, "fp8"),
            ):
                case = argparse.Namespace(**vars(args))
                case.hidden, case.intermediate_hidden, case.topk = h, ih, k
                case.local_experts = epr
                case.combine_dtype, case.capacity = dtype, t + 1
                run_case(rank_idx, case, t)
            return
        # Keep each case's tensors and symmetric buffer local to that case.
        tokens = [args.tokens] if isinstance(args.tokens, int) else args.tokens
        timings = [run_case(rank_idx, args, t) for t in tokens]
        if rank_idx == 0 and results is not None:
            props = torch.cuda.get_device_properties(rank_idx)
            results.put((props.gcnArchName.split(":")[0], props.multi_processor_count, timings))
    finally:
        dist.destroy_process_group()


def run_case(rank_idx, args, t_local):
    group = dist.group.WORLD
    device = torch.cuda.current_device()

    num_experts = args.num_ranks * args.local_experts
    hidden = args.hidden
    ih = args.intermediate_hidden
    topk = args.topk
    mode = "wfp4a8"
    l1_ngroup = int(os.environ.get("W4A8_L1_NGROUP") or 1)

    torch.manual_seed(1000 + rank_idx)
    torch.cuda.manual_seed(1000 + rank_idx)

    # Signed Gaussian inputs (tests negative values, clamps, and sign bits)
    x_local = (torch.randn(t_local, hidden, device=device, dtype=torch.bfloat16) * 0.5).contiguous()
    score = torch.softmax(
        torch.randn(t_local, num_experts, device=device, dtype=torch.float32), dim=-1
    )
    topk_weights, topk_ids = torch.topk(score, topk)
    topk_ids = topk_ids.to(torch.int64).contiguous()
    topk_weights = topk_weights.to(torch.float32).contiguous()
    del score
    if getattr(args, "acc_runtime", False):
        # Mask one slot with a nonzero weight. The other expert IDs stay unique.
        topk_ids[0, 0] = -1

    # All 16 FP4 E2M1 codes (0..15).
    w13_codes = torch.randint(
        0, 16, (args.local_experts, 2 * ih, hidden), device=device, dtype=torch.int8
    )
    w2_codes = torch.randint(
        0, 16, (args.local_experts, hidden, ih), device=device, dtype=torch.int8
    )
    w13_scale = (torch.rand(args.local_experts, 2 * ih, device=device, dtype=torch.float32) * 0.02 + 0.002)
    w2_scale = (torch.rand(args.local_experts, hidden, device=device, dtype=torch.float32) * 0.02 + 0.002)

    y_ref = None
    if not args.bench_only:
        y_ref = reference_wfp4a8_ep(
            x_local, topk_ids, topk_weights,
            w13_codes, w13_scale, w2_codes, w2_scale,
            rank_idx, args.num_ranks, args.local_experts,
            args.clamp, l1_ngroup,
        )

    # Use the original FP4 codes above. The kernel consumes Packed8 and the
    # matching reordered L1 scales, so keep the returned pairs intact.
    l1_weights, l2_weights = megamoe.transform_wfp4a8_weights_for_mega_moe(
        (w13_codes, w13_scale), (w2_codes, w2_scale), tile256=True
    )
    del w13_codes, w2_codes, w13_scale, w2_scale
    torch.cuda.empty_cache()

    sym_buffer = megamoe.get_symm_buffer_for_wfp4a8_mega_moe(
        group, num_experts, getattr(args, "capacity", None) or t_local, topk, hidden, ih,
        combine_dtype=getattr(args, "combine_dtype", None),
        wfp4a8_decode=False if getattr(args, "acc_runtime", False) or args.combine_dtype else None,
    )
    y = torch.zeros(t_local, hidden, device=device, dtype=torch.bfloat16)

    def run_once():
        megamoe.wfp4a8_mega_moe_preprocess(
            x_local, topk_ids, topk_weights, sym_buffer, t_local
        )
        megamoe.wfp4a8_mega_moe(
            y, l1_weights, l2_weights, sym_buffer,
            activation_clamp=args.clamp, fast_math=args.fast_math,
        )
        return y

    stats, out = bench_gpu(
        run_once, warmup=args.warmup, iters=args.iters, barrier_fn=dist.barrier
    )
    torch.cuda.synchronize()

    if getattr(args, "acc_runtime", False):
        assert torch.equal(sym_buffer.topk_idx[:t_local], topk_ids)
        assert torch.equal(sym_buffer.topk_weights[:t_local], topk_weights)
    finite = bool(torch.isfinite(out.float()).all().item())
    # Per-rank effective GEMM FLOPs: tokens * topk * (2*H*2*IH + 2*IH*H) = 6 * T * topk * H * IH
    flops = 6.0 * t_local * topk * hidden * ih
    tflops = flops / (stats["median"] * 1e-3) / 1e12

    if y_ref is not None:
        a = out.float()
        b = y_ref.float()
        cos = torch.nn.functional.cosine_similarity(a.flatten(), b.flatten(), dim=0).item()
        rel_l2 = (a - b).norm().item() / max(b.norm().item(), 1e-12)
        max_abs = (a - b).abs().max().item()
        mean_abs = (a - b).abs().mean().item()
        ok = finite and cos >= 0.999 and rel_l2 <= 0.03
        if rank_idx == 0 or not ok:
            print(
                f"[rank {rank_idx}] {mode.upper()} NG={l1_ngroup} T={t_local} "
                f"med={stats['median']:.3f}ms min={stats['min']:.3f}ms ({tflops:.1f} TF/s) | "
                f"cos={cos:.6f} rel_l2={rel_l2:.5f} max_abs={max_abs:.5f} mean_abs={mean_abs:.5f} "
                f"finite={finite} -> {'PASS' if ok else 'FAIL'}",
                flush=True,
            )
        assert ok, f"Rank {rank_idx} T={t_local} accuracy check failed: cos={cos}, rel_l2={rel_l2}, finite={finite}"
    else:
        if rank_idx == 0:
            print(
                f"[rank {rank_idx}] {mode.upper()} NG={l1_ngroup} T={t_local} "
                f"med={stats['median']:.3f}ms min={stats['min']:.3f}ms ({tflops:.1f} TF/s) | "
                f"finite={finite} y_absmean={out.float().abs().mean().item():.6f}",
                flush=True,
            )
        assert finite, f"Rank {rank_idx} T={t_local} produced non-finite output!"

    sym_buffer.destroy()
    dist.barrier()
    return dict(tokens=t_local, tflops=tflops, **stats)


def add_case_arguments(p):
    p.add_argument("--local-experts", type=int, default=48)
    p.add_argument("--hidden", type=int, default=5120)
    p.add_argument("--intermediate-hidden", type=int, default=2304)
    p.add_argument("--topk", type=int, default=6)
    p.add_argument("--ngroup", type=int, default=1)
    p.add_argument("--combine-dtype", choices=("fp8", "int8", "bf16"),
                   help="Prefill peer writeback format (default: automatic)")
    p.add_argument("--clamp", type=float, default=10.0)
    p.add_argument("--fast-math", action="store_true", default=True)
    p.add_argument("--no-fast-math", dest="fast_math", action="store_false")
    p.add_argument("--warmup", type=int, default=2)
    p.add_argument("--iters", type=int, default=8)
    p.add_argument("--port", type=int, default=29561)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--acc", action="store_true",
                      help="check every rank against the distributed PyTorch reference")
    mode.add_argument("--acc-runtime", action="store_true",
                      help="check generic fused Prefill shapes and rejection of unsupported dimensions")
    mode.add_argument("--per", action="store_true",
                      help="benchmark and write test_mega_moe_wfp4a8.csv in the current directory")
    mode.add_argument("--bench-only", action="store_true", help="standalone benchmark without CSV output")
    parser.add_argument("ranks", type=int, nargs="?", help="standalone EP size (default: all visible devices)")
    parser.add_argument("count", type=int, nargs="?", help="standalone tokens per rank (default: 512)")
    parser.add_argument("--mode", choices=("wfp4a8",), default="wfp4a8", help=argparse.SUPPRESS)
    parser.add_argument("--num-ranks", type=int, help="EP size (default: all visible devices)")
    parser.add_argument("--tokens", type=int, help="run a single token count per rank")
    parser.add_argument("--peak-tflops", type=float, help="override the single-device FP8 peak")
    parser.add_argument("--capacity", type=int, help="allocate a fixed per-rank capacity independently of --tokens")
    add_case_arguments(parser)
    args = parser.parse_args()
    if args.ranks is not None:
        if args.num_ranks is not None or args.tokens is not None:
            parser.error("use either positional ranks/count or --num-ranks and --tokens")
        args.num_ranks, args.tokens = args.ranks, args.count
    device_count = torch.cuda.device_count()
    if device_count == 0:
        parser.error("no devices visible to PyTorch")
    if args.num_ranks is None:
        args.num_ranks = device_count
    elif args.num_ranks > device_count:
        parser.error(f"requested {args.num_ranks} ranks but only {device_count} devices are visible to PyTorch")
    if args.tokens is None:
        args.tokens = TOKENS if args.acc or args.per else 512
        if isinstance(args.tokens, tuple) and args.combine_dtype in ("fp8", "int8"):
            args.tokens = (256, 512, 1024, 2048, 4096, 8192)
    if args.capacity is not None:
        largest = args.tokens if isinstance(args.tokens, int) else max(args.tokens)
        if args.capacity <= 0 or (args.capacity + 63) // 64 * 64 < largest:
            parser.error("--capacity must cover all requested token counts")
    args.bench_only = args.per or args.bench_only
    if args.acc_runtime and (args.ngroup != 1 or not args.fast_math):
        parser.error("--acc-runtime uses G256 and fast math")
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

    # Use rank 0's unrounded event times and per-rank model FLOPs, as in the original test.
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
            "MegaMoE TFLOPS": stats["tflops"],
            "MegaMoE MFU(%)": 100 * stats["tflops"] / peak if peak is not None else "N/A",
        })
    path = Path.cwd() / "test_mega_moe_wfp4a8.csv"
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
    results = mp.get_context("spawn").SimpleQueue() if args.per else None
    mp.spawn(worker, args=(args, results), nprocs=args.num_ranks, join=True)
    # Only publish results after every rank has passed its checks and exited.
    if results is not None:
        write_performance(args, *results.get())


if __name__ == "__main__":
    main()
