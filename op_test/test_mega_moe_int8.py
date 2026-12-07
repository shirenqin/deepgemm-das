"""Exercise MegaMoE with signed INT8 activations and weights.

Build a wheel with DG_MEGA_BUILD_INT8=1. The positional token count is per
rank, for example ``python op_test/test_mega_moe_int8.py 8 512``. The default
check compares every output row against DeepEP dispatch/combine, DeepGEMM
INT8 grouped GEMMs, and LightOp SwiGLU/quantization. Set DG_HOT_MULT=2 to
exercise a rank receiving twice the balanced average. Use DG_SKIP_REF=1
or --bench-only for timing without comparison.
"""

import argparse
import os

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

if __package__:
    from . import megamoe_test_report as report
else:
    import megamoe_test_report as report


QMAX = 127.0
ACTIVATION_CLAMP = 10.0
DEEPEP_EXPERT_ALIGNMENT = 256
DEEPEP_DISPATCH_CONFIG = dict(
    num_sms=48,
    num_max_nvl_chunked_send_tokens=6,
    num_max_nvl_chunked_recv_tokens=256,
    num_max_rdma_chunked_send_tokens=6,
    num_max_rdma_chunked_recv_tokens=128,
)
DEEPEP_COMBINE_CONFIG = dict(DEEPEP_DISPATCH_CONFIG, num_max_nvl_chunked_send_tokens=4)


def quantize_int8(values):
    values = values.float()
    amax = values.abs().amax(dim=-1, keepdim=True).clamp_min(1e-6)
    quantized = (values * (QMAX * amax.reciprocal())).round().clamp(-QMAX, QMAX)
    return quantized.to(torch.int8), amax * (1.0 / QMAX)


def make_weights(num_experts, width, depth, device):
    weights = torch.empty((num_experts, width, depth), dtype=torch.int8, device=device)
    scales = torch.empty((num_experts, width), dtype=torch.float32, device=device)
    # Quantize one expert at a time to limit temporary BF16 and FP32 storage.
    for expert in range(num_experts):
        source = torch.randn((width, depth), device=device).mul_(depth ** -0.5)
        quantized, scale = quantize_int8(source.to(torch.bfloat16))
        weights[expert].copy_(quantized)
        scales[expert].copy_(scale.squeeze(-1))
    return weights, scales


def make_routes(rank, args, device, drop_mask=None):
    tokens, topk, experts = args.tokens, args.topk, args.experts
    if args.hot_mult:
        per_rank = experts // args.ranks
        hot_start = args.hot_rank * per_rank
        hot = torch.rand((tokens, per_rank), device=device).topk(topk).indices + hot_start
        cold = torch.rand((tokens, experts - per_rank), device=device).topk(topk).indices
        cold += (cold >= hot_start) * per_rank
        # Use a fixed quota across all senders, including for small batches.
        if drop_mask is None:
            slots = tokens * topk
            ordinals = torch.arange(slots, device=device)
        else:
            active = ~drop_mask.flatten()
            slots = int(active.sum().item())
            ordinals = active.cumsum(dim=0) - 1
        total = slots * args.ranks
        quota = round(slots * args.hot_mult)
        ordinals += rank * slots
        is_hot = ((ordinals + 1) * quota // total != ordinals * quota // total)
        ids = torch.where(is_hot.view(tokens, topk), hot, cold)
    else:
        ids = torch.rand((tokens, experts), device=device).topk(topk).indices
    weights = torch.randn((tokens, topk), device=device).softmax(dim=-1)
    return ids.contiguous(), weights.contiguous()


def verify_route_counts(ids, rank, args):
    per_rank = args.experts // args.ranks
    counts = torch.bincount((ids[ids >= 0] // per_rank), minlength=args.ranks)
    dist.all_reduce(counts)
    total = int(counts.sum().item())
    if args.hot_mult:
        average = total / args.ranks
        multiple = int(counts[args.hot_rank].item()) / average
        if rank == 0:
            print(f"[HOT_RECV_VERIFY] rows_per_rank={counts.tolist()} avg={average:.2f} "
                  f"hot_rank={args.hot_rank} MULT={multiple:.4f}x (target {args.hot_mult:g}x)", flush=True)
        # A quota has at most half a slot of rounding error.
        if abs(multiple - args.hot_mult) > 1 / average:
            raise AssertionError(f"hot rank received {multiple:.4f}x, expected {args.hot_mult:g}x")
    elif rank == 0:
        print(f"[RECV_COUNTS] rows_per_rank={counts.tolist()} total={total}", flush=True)
    return int(counts[rank].item())


def run_ref_ll_framework(x, ids, route_weights, l1, l2, args, buffer):
    from deepgemm import m_grouped_i8_gemm_nt_masked
    from lightop.fuse_silu_mul_quant import fuse_silu_mul_clamp_quant_ep

    dispatched, recv_count, handle, _, _ = buffer.low_latency_dispatch(
        x, ids, route_weights, args.ll_cap, args.experts,
        quant_type=1, quant_group_size=0, fp8_round_scale=False,
    )
    recv_x, recv_scale = dispatched
    expert_rows = recv_x.shape[:2]
    expected_m = min(expert_rows[1], args.tokens * args.ranks * args.topk // args.experts + 1)
    gateup = torch.empty((*expert_rows, 2 * args.intermediate), dtype=x.dtype, device=x.device)
    m_grouped_i8_gemm_nt_masked(
        (recv_x, recv_scale.contiguous()), l1, gateup, recv_count, expected_m,
    )
    # LightOp uses recv_count for every expert, including skewed experts whose
    # counts exceed the GEMM tile-selection hint expected_m.
    down_in = fuse_silu_mul_clamp_quant_ep(gateup, ACTIVATION_CLAMP, mask_m=recv_count)
    down_out = torch.empty((*expert_rows, args.hidden), dtype=x.dtype, device=x.device)
    m_grouped_i8_gemm_nt_masked(down_in, l2, down_out, recv_count, expected_m)
    combined, _, _ = buffer.low_latency_combine(down_out, ids, route_weights, handle)
    return combined


def run_ref_ht_framework(x, ids, route_weights, l1, l2, args, buffer):
    from deep_ep import Config
    from deepgemm import m_grouped_i8_gemm_nt_contiguous
    from lightop.fuse_silu_mul_quant import fuse_silu_mul_clamp_quant
    from lightop.moe import ep_gather, ep_scatter
    from lightop.quant import per_token_quant_int8

    xq, scale = per_token_quant_int8(x)
    rank_counts, rdma_counts, expert_counts, token_in_rank, event = buffer.get_dispatch_layout(ids, args.experts)
    recv_x, recv_ids, recv_weights, recv_counts, *_, handle, _event = buffer.dispatch(
        x=(xq, scale.reshape(-1, 1)), topk_idx=ids, topk_weights=route_weights,
        num_tokens_per_rank=rank_counts, num_tokens_per_rdma_rank=rdma_counts,
        num_tokens_per_expert=expert_counts, is_token_in_rank=token_in_rank,
        expert_alignment=DEEPEP_EXPERT_ALIGNMENT, previous_event=event,
        config=Config(**DEEPEP_DISPATCH_CONFIG),
    )
    recv_x, recv_scale = recv_x
    recv_ids = recv_ids.to(torch.int64).contiguous()
    rows = sum(recv_counts)
    num_recv = recv_x.shape[0]
    gather_out = torch.zeros((num_recv, args.hidden), dtype=x.dtype, device=x.device)
    if rows:
        counts = torch.tensor(recv_counts, dtype=torch.int32, device=x.device)
        grouped_x = torch.empty((rows, args.hidden), dtype=torch.int8, device=x.device)
        grouped_scale = torch.empty((rows, 1), dtype=torch.float32, device=x.device)
        m_indices = torch.full((rows,), -1, dtype=torch.int32, device=x.device)
        output_index = torch.full(recv_ids.shape, -1, dtype=torch.int32, device=x.device)
        ep_scatter(
            recv_x.contiguous(), recv_scale.reshape(-1, 1).contiguous(), recv_ids, None, counts,
            grouped_x, grouped_scale, m_indices, output_index,
            args.experts // args.ranks, DEEPEP_EXPERT_ALIGNMENT,
        )
        gateup = torch.empty((rows, 2 * args.intermediate), dtype=x.dtype, device=x.device)
        m_grouped_i8_gemm_nt_contiguous((grouped_x, grouped_scale), l1, gateup, m_indices)
        down_in = fuse_silu_mul_clamp_quant(gateup, ACTIVATION_CLAMP)
        down_out = torch.empty((rows, args.hidden), dtype=x.dtype, device=x.device)
        m_grouped_i8_gemm_nt_contiguous(down_in, l2, down_out, m_indices)
        ep_gather(down_out, recv_ids, recv_weights.float().contiguous(), output_index, None, gather_out)

    return buffer.combine(gather_out, handle=handle, config=Config(**DEEPEP_COMBINE_CONFIG))[0]


def benchmark_reference(x, ids, route_weights, l1, l2, args, rank):
    from deep_ep import Buffer
    from deepgemm import marlin_i8_contiguous_weight, marlin_i8_masked_weight

    local_experts = args.experts // args.ranks
    if args.ref_mode == "normal":
        pack = marlin_i8_contiguous_weight
        run_reference = run_ref_ht_framework
        ref_source = "normal(framework)"
        options = dict(num_nvl_bytes=args.deepep_buffer_bytes,
                       low_latency_mode=False, num_qps_per_rank=args.deepep_qps)
    else:
        pack = marlin_i8_masked_weight
        run_reference = run_ref_ll_framework
        ref_source = "low_latency(framework)"
        os.environ.setdefault("DEEPEP_ENABLE_LL_LAYERED_OPT", "1")
        os.environ.setdefault("ROCSHMEM_DISABLE_HDP_FLUSH", "1")
        rdma_bytes = Buffer.get_low_latency_rdma_size_hint(args.ll_cap, args.hidden, args.ranks, args.experts)
        options = dict(num_rdma_bytes=rdma_bytes, low_latency_mode=True, num_qps_per_rank=local_experts)

    # The standalone GEMMs consume pair32 with separate gate/up halves.
    ref_l1, ref_l2 = (pack(l1[0]), l1[1]), (pack(l2[0]), l2[1])
    buffer = Buffer(dist.group.WORLD, explicitly_destroy=True, **options)
    try:
        timings, result = report.bench_gpu(
            run_reference, x, ids, route_weights, ref_l1, ref_l2, args, buffer,
            warmup=args.warmup, iters=args.iters, barrier_fn=args.barrier,
            use_graph=args.ref_graph,
        )
        report.print_reference_time(timings, rank, normal=args.ref_mode == "normal")
        return timings, result, ref_source
    finally:
        buffer.destroy()


def compare(reference, difference):
    reference = reference.float()
    row_peak = reference.abs().amax(dim=-1, keepdim=True)
    # Unified uses groupwise L2 scales. Phased and the framework use per-token
    # scales. Bound quantization noise and catch errors isolated to one row.
    limit = 2.5e-4 + 0.06 * row_peak + 0.02 * reference.abs()
    failed = int((~torch.isfinite(difference) | (difference > limit)).sum().item())
    rel_l2 = (difference.norm() / reference.norm().clamp_min(1e-6)).item()
    max_row_rel_l2 = (difference.norm(dim=-1) / reference.norm(dim=-1).clamp_min(1e-6)).max().item()
    return failed, difference.max().item(), rel_l2, max_row_rel_l2


def run(rank, args):
    import deepgemm.mega as megamoe

    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", rank=rank, world_size=args.ranks)
    try:
        print(f"[rank {rank}] dtype=INT8", flush=True)
        torch.manual_seed(args.seed + rank)
        device = torch.device("cuda", rank)
        x = torch.randn((args.tokens, args.hidden), dtype=torch.bfloat16, device=device)
        if args.tokens > 2:
            x[0].zero_()
        drop_mask = None
        if args.drop_routes:
            drop_mask = torch.zeros((args.tokens, args.topk), device=device, dtype=torch.bool)
            drop_mask[::3, -1] = True
            if args.tokens > 1:
                drop_mask[-1].fill_(True)
        ids, route_weights = make_routes(rank, args, device, drop_mask)
        local_experts = args.experts // args.ranks
        l1 = make_weights(local_experts, 2 * args.intermediate, args.hidden, device)
        l2 = make_weights(local_experts, args.hidden, args.intermediate, device)
        buffer = megamoe.get_symm_buffer_for_mega_moe(
            dist.group.WORLD, args.experts, args.tokens, args.topk, args.hidden, args.intermediate,
        )
        packed_l1, packed_l2 = megamoe.transform_weights_for_mega_moe(l1, l2)
        for packed, raw in ((packed_l1, l1), (packed_l2, l2)):
            experts, n, k = raw[0].shape
            expected = ((experts, k // 64, n // 32, 2, 4, 16, 16) if buffer.decode
                        else (experts, k // 64, n // 16, 4, 16, 16))
            if packed[0].shape != expected:
                raise AssertionError(f"INT8 MegaMoE expected packed shape {expected}, got {packed[0].shape}")
        y = torch.full_like(x, float("nan"))

        def launch():
            megamoe.mega_moe_preprocess(x, ids, route_weights, buffer, args.tokens, is_int8=True)
            megamoe.fp8_mega_moe(
                y, packed_l1, packed_l2, buffer, activation_clamp=ACTIVATION_CLAMP, is_int8=True,
            )
            return y

        if drop_mask is not None:
            launch()
            # Keep nonzero routing weights on skipped slots. The first launch
            # leaves data in the same combine buffer for the second to ignore.
            ids.masked_fill_(drop_mask, -1)
        num_recv_tokens = verify_route_counts(ids, rank, args)

        golden = None
        t_ref = None
        ref_source = "skipped"
        if not args.bench_only:
            if rank == 0:
                print(f"[REF-FW] INT8 mode={args.ref_mode} ll_cap={args.ll_cap}", flush=True)
            t_ref, golden, ref_source = benchmark_reference(x, ids, route_weights, l1, l2, args, rank)
            dist.barrier()
        del l1, l2

        t_mega, _ = report.bench_gpu(
            launch, warmup=args.warmup, iters=args.iters, barrier_fn=args.barrier, use_graph=args.graph,
        )
        t_kernel = report.print_fused_kineto(launch, rank, args.iters, args.barrier) if args.kineto else None
        print(f"---------------- fused_mega_moe total (including GPU execution): {t_mega}ms, rank_idx:{rank}")
        if t_ref is not None:
            report.print_speedup(t_ref, t_mega, ref_source, rank)
        report.print_gemm_throughput(num_recv_tokens, args.hidden, args.intermediate, t_mega, rank,
                                     t_ref=t_ref, t_kernel=t_kernel)

        prefix = f"[INT8 rank={rank}/{args.ranks}]"
        fused_finite = bool(torch.isfinite(y).all().item())
        valid = fused_finite
        if drop_mask is not None:
            dropped_rows = drop_mask.all(dim=-1)
            valid = valid and bool((y[dropped_rows] == 0).all().item())
            if golden is not None:
                valid = valid and bool((golden[dropped_rows] == 0).all().item())
        if args.bench_only:
            report.print_comparison_header(golden, y, rank, ref_source)
            print(f"  (SKIP_REF --fused completed; finite={fused_finite}; "
                  f"{'PASS' if valid else 'FAIL'})")
            print(f"{prefix} {'BENCH-ONLY' if valid else 'FAIL (invalid output)'}", flush=True)
        else:
            sample_count = min(args.tokens, args.check_tokens or args.tokens)
            if sample_count == args.tokens:
                indices = slice(None)
            elif sample_count == 1:
                index = args.tokens // 2 if args.tokens > 2 else 0
                indices = torch.tensor([index], device=device)
            else:
                indices = torch.linspace(0, args.tokens - 1, sample_count, device=device).round().long()
            reference, output = golden[indices], y[indices]
            report.print_comparison_header(reference, output, rank, ref_source)
            difference, finite = report.print_output_stats(
                reference, output, None if isinstance(indices, slice) else indices,
            )
            failures, max_abs, rel_l2, max_row_rel_l2 = compare(reference, difference)
            print(f"  check: max_abs={max_abs:.6f} tol=0.00025+0.06*row_amax+0.02*|ref| "
                  f"| tol_fail={failures} | finite={finite} | rel_l2={rel_l2:.6g} "
                  f"| max_row_rel_l2={max_row_rel_l2:.6g}")
            valid = valid and finite and failures == 0 and rel_l2 <= 0.035 and max_row_rel_l2 <= 0.05
            print(f"{prefix} {'PASS' if valid else 'FAIL'} checked={sample_count}/{args.tokens} "
                  f"ref={args.ref_mode} bad={failures}/{sample_count * args.hidden} "
                  f"max_abs={max_abs:.6g} rel_l2={rel_l2:.6g} max_row_rel_l2={max_row_rel_l2:.6g}", flush=True)
        print(f"test rank {rank} async mode False {'PASS' if valid else 'FAIL'}", flush=True)

        status = torch.tensor(int(not valid), dtype=torch.int32, device=device)
        dist.all_reduce(status, op=dist.ReduceOp.MAX)
        buffer.destroy()
        if status.item():
            raise AssertionError("MegaMoE INT8 verification failed on at least one rank")
    finally:
        dist.destroy_process_group()


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("ranks", nargs="?", type=int, default=8)
    parser.add_argument("tokens", nargs="?", type=int, default=512, help="tokens per rank")
    parser.add_argument("--check-tokens", type=int, default=0, help="rows compared per rank, 0 checks all rows")
    parser.add_argument("--drop-routes", action="store_true", help="exercise skipped expert slots after filling the combine buffer")
    parser.add_argument("--bench-only", action="store_true",
                        default=os.getenv("DG_SKIP_REF", os.getenv("SKIP_REF", "0")) == "1")
    parser.add_argument("--print-recv-counts", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.ranks < 1 or args.tokens < 1 or args.check_tokens < 0:
        parser.error("ranks and tokens must be positive and --check-tokens must be nonnegative")
    try:
        shape = os.getenv("DG_TEST_SHAPE", "").strip()
        args.hidden, args.intermediate, args.topk, args.experts = (
            tuple(map(int, shape.split(","))) if shape else report.V41_EPLB_SHAPE
        )
        args.seed = int(os.getenv("DG_SEED", "1234"))
        args.hot_mult = float(os.getenv("DG_HOT_MULT", "0"))
        args.hot_rank = int(os.getenv("DG_HOT_RECV_RANK", "0"))
        args.warmup = report.BENCH_WARMUP
        args.iters = report.BENCH_ITERS
        args.ll_cap = int(os.getenv("DG_DEEPEP_LL_CAP", "128"))
        args.deepep_buffer_bytes = int(float(os.getenv("DG_DEEPEP_BUFFER_BYTES", "2.0e9")))
        args.deepep_qps = int(os.getenv("DG_DEEPEP_QPS", "48"))
    except ValueError as error:
        parser.error(f"invalid DG_TEST_SHAPE or numeric environment setting: {error}")
    args.graph = os.getenv("BENCH_FUSED_CUDAGRAPH", "1") == "1"
    args.kineto = os.getenv("BENCH_KINETO", "1") == "1"
    args.barrier = dist.barrier if os.getenv("BENCH_ITER_BARRIER", "1") == "1" else None
    if (min(args.hidden, args.intermediate, args.topk, args.experts) < 1
            or args.experts % args.ranks or args.topk > args.experts):
        parser.error("DG_TEST_SHAPE must be hidden,intermediate,topk,experts with experts divisible by ranks")
    if not 0 <= args.hot_mult <= args.ranks or not 0 <= args.hot_rank < args.ranks:
        parser.error("DG_HOT_MULT must be in [0,ranks] and DG_HOT_RECV_RANK must identify a rank")
    if args.hot_mult and (args.ranks < 2 or args.topk > args.experts // args.ranks):
        parser.error("skew routing requires multiple ranks and at least topk experts per rank")
    if args.drop_routes and args.topk < 2:
        parser.error("--drop-routes needs at least two expert slots per token")
    if args.iters < 1 or args.warmup < 0:
        parser.error("BENCH_ITERS must be positive and BENCH_WARMUP must be nonnegative")
    if not args.bench_only:
        args.ref_mode = os.getenv("DG_REF_MODE", "framework").strip().lower()
        if args.ref_mode == "framework":
            args.ref_mode = "normal" if args.tokens > args.ll_cap else "ll"
        if args.ref_mode not in ("ll", "normal"):
            parser.error("DG_REF_MODE must be framework, ll or normal")
        if args.ref_mode == "ll" and args.tokens > args.ll_cap:
            parser.error(f"tokens per rank {args.tokens} exceed DeepEP LL capacity {args.ll_cap}")
        args.ref_graph = (os.getenv("BENCH_REF_CUDAGRAPH_LL", "1") == "1" if args.ref_mode == "ll"
                          else os.getenv("BENCH_REF_CUDAGRAPH_NORMAL", "0") == "1")
    return args


if __name__ == "__main__":
    options = parse_args()
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", "29500")
    mp.spawn(run, args=(options,), nprocs=options.ranks, join=True)
