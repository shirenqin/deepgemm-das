# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: MIT

"""WFP4A8 communication and buffer-reuse regression on gfx938.

Each round submits five different inputs without intervening synchronization.
With --graph, the same capture handles three full-size inputs, interleaved
with eager launches for the uneven and empty batches.
At grid=1 the default is D=1 and full Pull. Adding --mixed-ndisp exercises
multiple dispatch shards and E=1/P=1 with a single resident CTA.
Use --expect-waves to check the last full-size launch without forcing its wave count.

    python3 op_test/test_mega_moe_wfp4a8_comm_sync.py --capacity 256 --expect-waves 4 --graph
    python3 op_test/test_mega_moe_wfp4a8_comm_sync.py --capacity 512 --expect-waves 8 --graph
    python3 op_test/test_mega_moe_wfp4a8_comm_sync.py --num-ranks 8
    python3 op_test/test_mega_moe_wfp4a8_comm_sync.py --num-ranks 2 --grid 1
    python3 op_test/test_mega_moe_wfp4a8_comm_sync.py --grid 1 --mixed-ndisp --graph
    python3 op_test/test_mega_moe_wfp4a8_comm_sync.py --grid 240 --waves 8 --mixed-ndisp
"""

import argparse
import math
import os
import time


H, IH, TOPK, LOCAL_EXPERTS = 5120, 2304, 6, 48
CLAMP = 10.0
CASES = ("balanced", "hot", "zero_src", "all_zero", "empty_dst")


def configure(rank, args):
    # Keep the unmodified launcher policy separate from explicit stress grids.
    for key in ("W4A8_NDISP", "W4A8_GRID", "W4A8_WFP4A8_W8",
                "W4A8_L1_PREPULL_EXPERTS", "W4A8_L1_PULL_SMS"):
        os.environ.pop(key, None)
    os.environ.update(W4A8_L1_NGROUP="1", W4A8_HOST_SYNC="0", W4A8_BLOCK_TIMER="0")
    if args.waves:
        os.environ["W4A8_WFP4A8_W8"] = "1" if args.waves == 8 else "0"
    if args.mixed_ndisp:
        os.environ["W4A8_NDISP"] = str((8, 24, 16)[rank % 3])
    if args.grid:
        os.environ["W4A8_GRID"] = str(args.grid)
        if args.grid == 1 and not args.mixed_ndisp:
            os.environ.update(W4A8_NDISP="1", W4A8_L1_PREPULL_EXPERTS="0", W4A8_L1_PULL_SMS="0")
        else:
            os.environ["W4A8_L1_PREPULL_EXPERTS"] = "1" if args.grid == 1 else "2"
            os.environ["W4A8_L1_PULL_SMS"] = str(min(16, args.grid))


def payload(rank, args, case, w1, w2):
    import torch
    import torch.nn.functional as F
    if __package__:
        from .ci_test.test_mega_moe_wfp4a8 import reference_wfp4a8_ep
    else:
        from ci_test.test_mega_moe_wfp4a8 import reference_wfp4a8_ep

    rows = args.capacity
    if case == "zero_src":
        rows = 0 if rank == args.ranks - 1 else max(1, rows - 17 * (rank + 1))
    elif case == "all_zero":
        rows = 0
    device = w1[0].device
    x = torch.randn(rows, H, dtype=torch.bfloat16, device=device) * 0.5
    ids = torch.arange(rows * TOPK, device=device).view(rows, TOPK)
    if case == "zero_src":
        # The rank with no source rows must process every other rank's tokens.
        ids = ids % LOCAL_EXPERTS + (args.ranks - 1) * LOCAL_EXPERTS
    elif case == "hot":
        ids = ids % TOPK
    else:
        destinations = args.ranks - int(case == "empty_dst")
        ids = (ids + rank * 13) % (destinations * LOCAL_EXPERTS)
    weights = torch.randn(rows, TOPK, device=device).softmax(dim=-1)

    # Pad only the distributed reference, whose all_gather needs equal shapes.
    # The device protocol must also run when every rank has zero work.
    if case == "all_zero":
        expected = torch.empty_like(x)
    else:
        pad = (0, 0, 0, args.capacity - rows)
        expected = reference_wfp4a8_ep(
            F.pad(x, pad), F.pad(ids, pad, value=-1), F.pad(weights, pad),
            *w1, *w2, rank, args.ranks, LOCAL_EXPERTS, CLAMP, 1,
        )[:rows].clone()
    return (x, ids, weights), expected


def check(y, ref):
    import torch

    if y.shape != ref.shape:
        return f"shape={y.shape} expected={ref.shape}"
    if y.numel() == 0:
        return
    a, b = y.float().flatten(), ref.float().flatten()
    if not (torch.isfinite(a).all() & torch.isfinite(b).all()).item():
        return "non-finite output or reference"
    norm = b.norm().item()
    if norm == 0:
        if a.abs().max().item() > 1e-6:
            return "nonzero output for zero reference"
        return
    cos = torch.nn.functional.cosine_similarity(a, b, dim=0).item()
    rel_l2 = (a - b).norm().item() / norm
    if not (cos >= 0.999 and rel_l2 <= 0.03):
        return f"cos={cos:.6f} rel_l2={rel_l2:.6f}"


def check_retirement(sym, args, launches, rows):
    import torch

    def align(x, unit):
        return (x + unit - 1) // unit * unit

    # Wfp4a8Mailbox follows two aligned pointer tables and a 16-byte token field.
    header = 2 * align(args.ranks * 8, 16) + 16
    retired, epoch = sym.buffer[header:header + 16].view(torch.int64).tolist()
    if retired != launches or epoch != launches:
        return f"retired={retired} epoch={epoch} expected={launches}"

    # Check the actual grid and wave count even if the launcher fell back.
    # W4A8LocalControl reserves one counter and mask for every eight pool rows.
    blocks = sym.l1_acts.size(0) // 8
    progress = align(align(blocks * 4, 128) + blocks * 8, 128) + 16
    end = progress + 10 * 4
    control = sym.local_buffer[-align(end, 256):]
    words = control[progress:end].view(torch.int32).tolist()
    grid, combine_next, exited = words[0], words[8], words[9]
    if grid <= 0 or grid != exited or (args.grid and args.grid != grid):
        return f"admitted={grid} exited={exited} requested_grid={args.grid}"
    # Each wave claims one out-of-range ticket before exiting Combine.
    expected_waves = args.expect_waves or args.waves
    if expected_waves and combine_next != rows + grid * expected_waves:
        return f"combine_next={combine_next} expected={rows + grid * expected_waves}"


def run(rank, args, sym, l1, l2, cases):
    import torch
    import torch.distributed as dist
    import deepgemm.mega as mega

    def launch(inputs, y):
        mega.wfp4a8_mega_moe_preprocess(*inputs, sym, y.shape[0])
        mega.wfp4a8_mega_moe(y, l1, l2, sym, activation_clamp=CLAMP, fast_math=True)

    # An odd cycle length puts each input on opposite slot parities across rounds.
    # Keep every output alive and poison it before use to expose missed writes.
    batch = []
    for name in CASES * args.rounds:
        (x, _, _), _ = cases[name]
        batch.append((name, torch.full_like(x, float("nan"))))
    if args.graph:
        inputs, _ = cases["empty_dst"]
        static = [t.clone() for t in inputs]
        warmup = torch.full_like(static[0], float("nan"))
        result = torch.empty_like(warmup)
        launch(static, warmup)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            launch(static, result)

    torch.cuda.synchronize()
    dist.barrier()
    for i, (name, y) in enumerate(batch):
        if args.launch_skew_ms and rank == i % args.ranks:
            time.sleep(args.launch_skew_ms / 1000)
        inputs, _ = cases[name]
        if args.graph and name in ("balanced", "hot", "empty_dst"):
            for dst, src in zip(static, inputs):
                dst.copy_(src)
            result.fill_(float("nan"))
            graph.replay()
            y.copy_(result)
        else:
            launch(inputs, y)
    torch.cuda.synchronize()

    if args.graph:
        batch.insert(0, ("empty_dst", warmup))
    # An empty output alone cannot prove that a zero-work launch advanced.
    error = check_retirement(sym, args, len(batch), batch[-1][1].size(0))
    passed = error is None
    if not passed:
        print(f"[rank {rank}] FAIL {error}", flush=True)
    for i, (name, y) in enumerate(batch, start=-int(args.graph)):
        error = check(y, cases[name][1])
        if error:
            print(f"[rank {rank}] FAIL iteration={i} case={name} {error}", flush=True)
            passed = False
    flag = torch.tensor([int(passed)], device="cuda")
    dist.all_reduce(flag, op=dist.ReduceOp.MIN)
    if not flag.item():
        raise AssertionError("WFP4A8 communication regression failed")


def worker(rank, args):
    configure(rank, args)
    import torch
    import torch.distributed as dist
    import deepgemm.mega as mega
    from deepgemm.mega import _C

    torch.cuda.set_device(rank)
    if getattr(_C, "WFP4A8_SCHEDULER_VERSION", None) != 2:
        raise RuntimeError(f"rebuild the WFP4A8 extension for the device epoch test: {_C.__file__}")
    torch.manual_seed(args.seed + rank)
    dist.init_process_group("nccl", rank=rank, world_size=args.ranks)
    try:
        print(f"[rank {rank}] extension={_C.__file__}", flush=True)

        def weight(rows, cols):
            codes = torch.randint(0, 16, (LOCAL_EXPERTS, rows, cols), device="cuda", dtype=torch.int8)
            scale = torch.rand(LOCAL_EXPERTS, rows, device="cuda") * 0.02 + 0.002
            return codes, scale

        w1, w2 = weight(2 * IH, H), weight(H, IH)
        cases = {name: payload(rank, args, name, w1, w2) for name in CASES}
        l1, l2 = mega.transform_wfp4a8_weights_for_mega_moe(w1, w2)
        del w1, w2
        # A launch-time scale copy would force a stream synchronization.
        l1, l2 = ((w, sf.contiguous()) for w, sf in (l1, l2))
        torch.cuda.empty_cache()
        sym = mega.get_symm_buffer_for_wfp4a8_mega_moe(
            dist.group.WORLD, args.ranks * LOCAL_EXPERTS, args.capacity, TOPK, H, IH
        )
        try:
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                run(rank, args, sym, l1, l2, cases)
        finally:
            sym.destroy()
    finally:
        dist.destroy_process_group()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--num-ranks", "--ranks", dest="ranks", type=int, choices=(2, 4, 8), default=4)
    parser.add_argument("--capacity", type=int, default=512)
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--launch-skew-ms", type=float, default=1.0)
    parser.add_argument("--grid", type=int, help="stress grid override (1..240), default uses automatic dispatch")
    parser.add_argument("--mixed-ndisp", action="store_true", help="rotate D=8/24/16 by rank, even at grid=1")
    waves = parser.add_mutually_exclusive_group()
    waves.add_argument("--waves", type=int, choices=(4, 8), help="force W4 or W8 for BF8 EP4/8")
    waves.add_argument("--expect-waves", type=int, choices=(4, 8),
                       help="check the automatic wave count of the last full-size launch")
    parser.add_argument("--graph", action="store_true", help="interleave graph replay with eager launches")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--port", type=int, default=29632)
    args = parser.parse_args()
    if args.capacity <= 0 or args.rounds <= 0 or not 0 <= args.launch_skew_ms < math.inf:
        parser.error("capacity and rounds must be positive, launch skew must be finite and nonnegative")
    if args.grid is not None and not 1 <= args.grid <= 240:
        parser.error("grid must be in [1, 240]")
    if args.waves == 8 and args.ranks == 2:
        parser.error("W8 needs EP4 or EP8")

    import torch.multiprocessing as mp

    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(args.port))
    print(f"[sync-test] {args} cases={CASES}", flush=True)
    mp.spawn(worker, args=(args,), nprocs=args.ranks, join=True)
    checked = len(CASES) * args.rounds + int(args.graph)
    print(f"[sync-test] PASS {checked} outputs/rank", flush=True)


if __name__ == "__main__":
    main()
