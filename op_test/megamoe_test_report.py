"""Common timing and output diagnostics for MegaMoE unit tests."""

import os

import torch


V41_EPLB_SHAPE = (5120, 2304, 6, 416)
BENCH_WARMUP = int(os.environ.get("BENCH_WARMUP", "5"))
BENCH_ITERS = int(os.environ.get("BENCH_ITERS", "20"))
# Returned outputs can outlive the benchmark and still use its graph pool.
_BENCH_GRAPHS = []


def bench_gpu(fn, *args, warmup=BENCH_WARMUP, iters=BENCH_ITERS,
              barrier_fn=None, use_graph=False, **kwargs):
    for _ in range(warmup):
        out = fn(*args, **kwargs)
    torch.cuda.synchronize()

    graph = None
    if use_graph:
        try:
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                out = fn(*args, **kwargs)
            torch.cuda.synchronize()
            _BENCH_GRAPHS.append(graph)
        except Exception as e:
            print(f"bench_gpu: CUDA graph capture failed ({e}); "
                  f"falling back to eager", flush=True)
            graph = None
            torch.cuda.synchronize()

    starts = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]

    for i in range(iters):
        if barrier_fn is not None:
            barrier_fn()
        starts[i].record()
        if graph is not None:
            graph.replay()
        else:
            out = fn(*args, **kwargs)
        ends[i].record()

    torch.cuda.synchronize()
    times = [s.elapsed_time(e) for s, e in zip(starts, ends)]
    times.sort()
    return {
        "median": times[iters // 2],
        "p95": times[int(iters * 0.95)],
        "min": times[0],
        "mean": sum(times) / iters,
    }, out


# ============================================================================
# bench_kineto: same methodology as NV deep_gemm.testing.bench_kineto --
#   profiler-measured per-kernel GPU time, L2 flushed before every iteration,
#   torch.cuda._sleep + optional rank barrier to absorb launch overhead.
# ============================================================================
def bench_kineto(fn, kernel_names, num_tests: int = 30,
                 barrier=None, flush_l2: bool = True):
    assert isinstance(kernel_names, (str, tuple))
    is_tuple = isinstance(kernel_names, tuple)

    # By default, flush L2 with an excessive 8 GB memset (same as NV)
    flush_l2_size = int(8e9 // 4)

    # Warmup once (autotuning kernels may print on first call)
    fn()

    schedule = torch.profiler.schedule(wait=0, warmup=1, active=1, repeat=1)
    with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CUDA],
            schedule=schedule, acc_events=True) as profiler:
        for _ in range(2):
            for _ in range(num_tests):
                if flush_l2:
                    torch.empty(flush_l2_size, dtype=torch.int, device='cuda').zero_()
                if barrier is not None:
                    # Large sleep kernel + barrier to eliminate unbalanced CPU
                    # launch overhead (same as NV)
                    if hasattr(torch.cuda, "_sleep"):
                        torch.cuda._sleep(int(2e7))  # ~10ms
                    barrier()
                fn()
            torch.cuda.synchronize()
            profiler.step()

    # Parse the profiling table
    prof_lines = profiler.key_averages().table(
        sort_by='cuda_time_total', max_name_column_width=100).split('\n')
    kernel_names = (kernel_names,) if isinstance(kernel_names, str) else kernel_names

    units = {'ms': 1e3, 'us': 1e6}
    kernel_times = []
    for name in kernel_names:
        total_time = 0
        total_num = 0
        for line in prof_lines:
            if name in line:
                time_str = line.split()[-2]
                num_str = line.split()[-1]
                for unit, scale in units.items():
                    if unit in time_str:
                        total_time += float(time_str.replace(unit, '')) / scale * int(num_str)
                        total_num += int(num_str)
                        break
        kernel_times.append(total_time / total_num if total_num > 0 else 0)

    return tuple(kernel_times) if is_tuple else kernel_times[0]


def print_fused_kineto(launch, rank_idx, iters, barrier):
    try:
        t_kernel, t_pre = bench_kineto(
            launch,
            ('mega_moe_fp8_kernel', 'mega_moe_preprocess'),
            num_tests=iters,
            barrier=barrier,
        )
        print(f"---------------- fused_mega_moe kineto: mega_kernel={t_kernel*1e3:.3f}ms "
              f"preprocess={t_pre*1e3:.3f}ms sum={(t_kernel+t_pre)*1e3:.3f}ms, rank_idx:{rank_idx}")
        return t_kernel
    except Exception as e:
        print(f"[rank {rank_idx}] bench_kineto unavailable ({e}); skipping", flush=True)
        return None


def print_reference_time(t_ref, rank_idx, *, normal):
    if normal:
        print(f"---------------- DeepEP Normal + GEMM + SILU + GEMM ref total: {t_ref}ms, rank_idx:{rank_idx}")
    else:
        print(f"---------------- DeepEP + GEMM + SILU + GEMM ref total (including GPU execution): {t_ref}ms, rank_idx:{rank_idx}")


def print_speedup(t_ref, t_mega, ref_source, rank_idx):
    for metric in ("median", "min"):
        ref, fused = t_ref[metric], t_mega[metric]
        speedup = ref / fused if fused > 0 else 0.0
        print(f"---------------- speedup (ref_{metric}={ref_source} / fused_{metric}): "
              f"{ref:.3f} / {fused:.3f} = {speedup:.2f}x, rank_idx:{rank_idx}")


def print_gemm_throughput(num_recv_tokens, hidden, intermediate_hidden, t_mega, rank_idx,
                          *, t_ref=None, t_kernel=None):
    t_mega_median = t_mega["median"]
    # NV-style effective GEMM throughput:
    #   num_recv_tokens = gathered topk entries owned by this rank's experts
    #   FLOPs           = 2 * num_recv_tokens * H * I * 3   (gate + up + down)
    #   TFLOPS          = FLOPs / fused wall median (default)
    gemm_flops = 2.0 * num_recv_tokens * hidden * intermediate_hidden * 3.0

    def _nv_tflops(ms):
        return gemm_flops / (ms * 1e-3) / 1e12 if ms > 0 else 0.0

    print(f"---------------- NV-style GEMM flops: {gemm_flops / 1e12:.4f} TFLOP/rank "
          f"(num_recv_tokens={num_recv_tokens}, H={hidden}, I={intermediate_hidden})")
    print(f"---------------- NV-style fused TFLOPS (wall_median={t_mega_median:.3f} ms): "
          f"{_nv_tflops(t_mega_median):.2f}, rank_idx:{rank_idx}")
    if t_kernel is not None and t_kernel > 0:
        print(f"---------------- NV-style fused TFLOPS (kineto_mega_kernel={t_kernel * 1e3:.3f} ms): "
              f"{_nv_tflops(t_kernel * 1e3):.2f}, rank_idx:{rank_idx}")
    if t_ref is not None:
        t_ref_median = t_ref["median"]
        print(f"---------------- same-FLOPs ref TFLOPS (wall_median={t_ref_median:.3f} ms): "
              f"{_nv_tflops(t_ref_median):.2f}, rank_idx:{rank_idx}")


def print_comparison_header(combine_ref, y, rank_idx, ref_source):
    print(f"\n{'='*70}")
    print(f"[rank {rank_idx}] === DETAILED COMPARISON: combine_ref ({ref_source}) vs y (fused) ===")
    print(f"{'='*70}")
    print(f"  combine_ref shape={None if combine_ref is None else combine_ref.shape} "
          f"dtype={None if combine_ref is None else combine_ref.dtype}")
    print(f"  y  shape={y.shape} dtype={y.dtype}")


def print_output_stats(combine_ref, y, row_indices=None):
    # Basic stats
    ref_min, ref_max = combine_ref.min().item(), combine_ref.max().item()
    fus_min, fus_max = y.min().item(), y.max().item()
    ref_mean, fus_mean = combine_ref.float().mean().item(), y.float().mean().item()
    print(f"  combine_ref: min={ref_min:.6f} max={ref_max:.6f} mean={ref_mean:.6f}")
    print(f"  y : min={fus_min:.6f} max={fus_max:.6f} mean={fus_mean:.6f}")

    # Element-wise diff
    abs_diff = (combine_ref.float() - y.float()).abs()
    rel_diff = abs_diff / (combine_ref.float().abs() + 1e-6)
    print(f"  abs_diff:   max={abs_diff.max().item():.6f} mean={abs_diff.mean().item():.6f} median={abs_diff.median().item():.6f}")
    print(f"  rel_diff:   max={rel_diff.max().item():.6f} mean={rel_diff.mean().item():.6f} median={rel_diff.median().item():.6f}")

    # How many elements pass various tolerances
    for atol in [1e-3, 1e-2, 1e-1, 0.5, 1.0]:
        n_pass = (abs_diff <= atol).sum().item()
        n_total = abs_diff.numel()
        print(f"  atol={atol:.0e}: {n_pass}/{n_total} pass ({100.0*n_pass/n_total:.2f}%)")

    # Per-row max abs diff
    per_row_max = abs_diff.max(dim=1).values
    per_row_mean = abs_diff.mean(dim=1)
    print(f"\n  Per-row max abs_diff: max={per_row_max.max().item():.6f} mean={per_row_max.mean().item():.6f}")
    worst_rows = per_row_max.argsort(descending=True)
    print(f"  Top-10 worst rows (by max abs_diff):")
    for idx in range(min(10, worst_rows.shape[0])):
        r = worst_rows[idx].item()
        row_id = r if row_indices is None else row_indices[r].item()
        print(f"    row {row_id:4d}: max_abs_diff={per_row_max[r].item():.6f} "
              f"mean_abs_diff={per_row_mean[r].item():.6f} "
              f"ref[min={combine_ref[r].min().item():.4f} max={combine_ref[r].max().item():.4f}] "
              f"fus[min={y[r].min().item():.4f} max={y[r].max().item():.4f}]")

    # Show first few elements of worst row
    worst_row = worst_rows[0].item()
    n_show = min(16, combine_ref.shape[1])
    row_id = worst_row if row_indices is None else row_indices[worst_row].item()
    print(f"\n  Worst row {row_id} --first {n_show} elements:")
    print(f"    ref: {combine_ref[worst_row, :n_show].tolist()}")
    print(f"    fus: {y[worst_row, :n_show].tolist()}")
    print(f"    dif: {(combine_ref[worst_row, :n_show].float() - y[worst_row, :n_show].float()).tolist()}")

    # Check for zero rows in fused output (potential missed tokens)
    zero_rows_fus = (y.abs().sum(dim=1) == 0).sum().item()
    zero_rows_ref = (combine_ref.abs().sum(dim=1) == 0).sum().item()
    print(f"\n  Zero rows: ref={zero_rows_ref} fus={zero_rows_fus}")

    # Check for NaN/Inf
    nan_fus = torch.isnan(y).sum().item()
    inf_fus = torch.isinf(y).sum().item()
    nan_ref = torch.isnan(combine_ref).sum().item()
    inf_ref = torch.isinf(combine_ref).sum().item()
    print(f"  NaN: ref={nan_ref} fus={nan_fus}  |  Inf: ref={inf_ref} fus={inf_fus}")

    # Ratio comparison (fused / ref) to detect scale issues
    ratio = y.float() / (combine_ref.float() + 1e-6)
    valid_ratio = ratio[combine_ref.float().abs() > 1e-3]
    if valid_ratio.numel() > 0:
        print(f"  ratio (fus/ref where |ref|>1e-3): min={valid_ratio.min().item():.4f} "
              f"max={valid_ratio.max().item():.4f} mean={valid_ratio.mean().item():.4f}")
    print(f"{'='*70}\n")
    return abs_diff, nan_fus == 0 and inf_fus == 0 and nan_ref == 0 and inf_ref == 0
