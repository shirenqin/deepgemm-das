# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""Official DeepGEMM MQA cases adapted to the Hygon backend.

Upstream: https://github.com/deepseek-ai/DeepGEMM/blob/main/tests/test_attention.py
The prefill matrix, causal/CP windows, two references, calc_diff thresholds and
20 bitwise consistency checks follow upstream's test_mqa_logits (2026-11-30).
This backend supports D=128 and FP32 logits. H=32/64 are the upstream SM90 head
counts; BF16, INT8, dense output and BF16-Q/FP4-K are backend adaptations.
Packed FP4 Q, MXFP8 and NVIDIA schedule_meta are outside this backend's API.

Additional tests explicitly cover window/storage offsets, tails, output guards,
nonfinite values and graph replay; these are backend regressions, not upstream
cases. No LightOP shape preset is included.

Run:
    python -m pytest -q op_test/test_mqa_logits.py
    python op_test/test_mqa_logits.py --no-benchmark
    python op_test/test_mqa_logits.py --csv test_mqa_logits.csv
Set MQA_TEST_REPORT to a JSONL path to record per-case numerical errors.
"""

import argparse
from contextlib import contextmanager
import csv
from functools import partial
import itertools
import json
import os
from pathlib import Path
import statistics
import sys

import pytest
import torch


FORMATS = ("bf16", "int8", "fp8", "bf16_fp4")
OFFICIAL_CASES = list(itertools.product((2048, 8192), (8192, 65536), (32, 64), (False, True)))
OFFSET_CASES = ((1, 65, 32, 1), (17, 257, 8, 3), (33, 513, 64, 17), (65, 4097, 16, 127))
BENCHMARK_SHAPES = ((2048, 8192, 32), (2048, 8192, 64), (2048, 65536, 64), (8192, 65536, 64))
BENCHMARK_WINDOWS = ("causal", "cp")


@pytest.fixture(autouse=True)
def supported_device(request):
    if not torch.version.hip or not torch.cuda.is_available():
        pytest.skip("requires HIP PyTorch and a GPU")
    arch = torch.cuda.get_device_properties(torch.cuda.current_device()).gcnArchName.split(":")[0]
    if arch not in ("gfx936", "gfx938"):
        pytest.skip("requires gfx936/gfx938")
    params = getattr(getattr(request.node, "callspec", None), "params", {})
    if params.get("fmt") == "fp8" and arch != "gfx938":
        pytest.skip("FP8 MQA is implemented only on gfx938")
    if params.get("fmt") == "bf16_fp4" and params.get("layout") == "dense":
        pytest.skip("BF16/FP4 exposes compact output only")


@contextmanager
def reference_precision():
    previous = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32 = previous


def generate_ks_ke_tests(m, n, disable_cp):
    """The upstream causal and two-chunk context-parallel window generators."""
    ks = torch.zeros(m, dtype=torch.int32, device="cuda")
    if disable_cp:
        return ks, torch.arange(m, dtype=torch.int32, device="cuda") + (n - m)
    assert n % m == 0 and m % 2 == 0
    chunk_size, cp_size = m // 2, n // m
    cp_id = cp_size // 3
    offsets = torch.arange(chunk_size, dtype=torch.int32, device="cuda")
    ke = torch.empty_like(ks)
    ke[:chunk_size] = cp_id * chunk_size + offsets
    ke[chunk_size:] = (cp_size * 2 - 1 - cp_id) * chunk_size + offsets
    return ks, ke


def ref_mqa_logits(q, kv, weights, ks, ke):
    """Upstream FP32 windowed einsum/ReLU/head reduction, with bounded scratch."""
    m, h, _ = q.shape
    n = kv.shape[0]
    q, kv = q.float(), kv.float()
    w = weights.transpose(0, 1).contiguous()
    chunk = max(1, (256 * 1024**2) // max(1, m * h * 4))
    logits = torch.empty((m, n), dtype=torch.float32, device=q.device)
    with reference_precision():
        for n0 in range(0, n, chunk):
            n1 = min(n0 + chunk, n)
            scores = torch.einsum("mhd,nd->hmn", q, kv[n0:n1])
            values = torch.einsum("hmn,hm->mn", scores.relu(), w)
            cols = torch.arange(n0, n1, device=q.device)
            valid = (cols[None, :] >= ks[:, None]) & (cols[None, :] < ke[:, None])
            logits[:, n0:n1] = values.masked_fill(~valid, -torch.inf)
    return logits


def quantize_fp4(k):
    """Upstream E2M1 nearest-even quantization, per-32 power-of-two UE8M0 SF."""
    blocks = k.float().view(k.shape[0], 4, 32)
    sf = torch.exp2(torch.ceil(torch.log2(blocks.abs().amax(-1).clamp_min(1e-4) / 6.0)))
    scaled = blocks / sf[..., None]
    code = torch.zeros_like(scaled, dtype=torch.uint8)
    for boundary, round_up in zip((.25, .75, 1.25, 1.75, 2.5, 3.5, 5.),
                                  (False, True, False, True, False, True, False)):
        code += (scaled.abs() >= boundary if round_up else scaled.abs() > boundary).to(torch.uint8)
    code |= (((scaled < 0) & (code != 0)).to(torch.uint8) << 3)
    code = code.view(k.shape[0], 128)
    packed = (code[:, 0::2] | (code[:, 1::2] << 4)).contiguous().view(torch.int8)
    scale_bytes = (torch.log2(sf).to(torch.int32) + 127).to(torch.uint8)
    packed_sf = scale_bytes.contiguous().view(torch.int32).flatten()
    table = torch.tensor([0., .5, 1., 1.5, 2., 3., 4., 6.,
                          -0., -.5, -1., -1.5, -2., -3., -4., -6.], device=k.device)
    simulated = (table[code.long()].view_as(blocks) * sf[..., None]).view_as(k).bfloat16()
    return packed, packed_sf, simulated


def make_inputs(m, n, h, fmt):
    torch.manual_seed(20261130 + m + n + h)
    q = torch.randn(m, h, 128, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(n, 128, device="cuda", dtype=torch.bfloat16)
    weights = torch.randn(m, h, device="cuda", dtype=torch.float32)
    if fmt == "bf16":
        return (q, k, weights, None), (q, k, weights), (q, k, weights)
    if fmt == "bf16_fp4":
        packed, sf, simulated_k = quantize_fp4(k)
        return (q, packed, weights, sf), (q, k, weights), (q, simulated_k, weights)
    if fmt == "fp8":
        # Upstream's FP8 Q has no scale; KV uses one FP32 scale per key token.
        q_data = q.to(torch.float8_e4m3fn)
        sf = k.float().abs().amax(-1).clamp_min(1e-4) / 448.0
        k_data = (k.float() / sf[:, None]).to(torch.float8_e4m3fn)
        simulated_k = (k_data.float() * sf[:, None]).bfloat16()
        return (q_data, k_data, weights, sf), (q, k, weights), (q_data.bfloat16(), simulated_k, weights)
    # INT8 extends the same official matrix. Q scales are folded into weights.
    qs = q.float().abs().amax(-1).clamp_min(1e-4) / 127.0
    ks = k.float().abs().amax(-1).clamp_min(1e-4) / 127.0
    q_data = (q.float() / qs[..., None]).round().clamp(-128, 127).to(torch.int8)
    k_data = (k.float() / ks[:, None]).round().clamp(-128, 127).to(torch.int8)
    simulated_q = q_data.float() * qs[..., None]
    simulated_k = k_data.float() * ks[:, None]
    return (q_data, k_data, weights * qs, ks), (q, k, weights), (simulated_q, simulated_k, weights)


def call_mqa(inputs, ks, ke, layout, width, out=None):
    from deepgemm import mqa_logits
    q, k, w, sf = inputs
    if layout == "compact":
        return mqa_logits(q=(q, None), kv=(k, sf), weights=w,
                          cu_seq_len_k_start=ks, cu_seq_len_k_end=ke,
                          max_seqlen_k=width, schedule_meta=None)
    return mqa_logits(q, k, w, ks, ke, kv_scale=sf, clean_logit=True, D_out=out)


def numerical_errors(actual, expected, ks, ke, layout):
    """Official 1-2<x,y>/(||x||^2+||y||^2), reduced in FP64 by row chunks.

    Chunking changes scratch allocation, not the error definition. Compact
    column j is compared with the reference at ks[row]+j; undefined padding is
    masked before arithmetic and never participates in the numerical check.
    """
    width = actual.shape[1]
    columns = torch.arange(width, device=actual.device)
    numerator = torch.zeros((), dtype=torch.float64, device=actual.device)
    denominator = torch.zeros_like(numerator)
    error_sq = torch.zeros_like(numerator)
    reference_sq = torch.zeros_like(numerator)
    maximum = torch.zeros_like(numerator)
    reference_maximum = torch.zeros_like(numerator)
    count = torch.zeros((), dtype=torch.int64, device=actual.device)
    finite = torch.ones((), dtype=torch.bool, device=actual.device)
    zero_starts = not bool(ks.any())
    for begin in range(0, actual.shape[0], 32):
        rows = slice(begin, begin + 32)
        if layout == "compact":
            valid = columns[None, :] < (ke[rows] - ks[rows])[:, None]
            if zero_starts:
                reference = expected[rows, :width]
            else:
                index = columns[None, :] + ks[rows, None]
                reference = expected[rows].gather(1, index.long().clamp(0, expected.shape[1] - 1))
        else:
            valid = (columns[None, :] >= ks[rows, None]) & (columns[None, :] < ke[rows, None])
            reference = expected[rows]
            assert torch.equal(torch.isneginf(actual[rows]), ~valid), "dense -inf mask differs"
        x = actual[rows].masked_fill(~valid, 0).double()
        y = reference.masked_fill(~valid, 0).double()
        finite &= torch.isfinite(x).all() & torch.isfinite(y).all()
        numerator += 2 * (x * y).sum()
        denominator += (x.square() + y.square()).sum()
        error_sq += (x - y).square().sum()
        reference_sq += y.square().sum()
        maximum = torch.maximum(maximum, (x - y).abs().max())
        reference_maximum = torch.maximum(reference_maximum, y.abs().max())
        count += valid.sum()
    assert finite.item(), "nonfinite score in a finite reference case"
    denom, error, ref_sq, total = denominator.item(), error_sq.item(), reference_sq.item(), count.item()
    return dict(diff=0.0 if denom == 0 else max(0.0, 1 - numerator.item() / denom),
                max_abs=maximum.item(), reference_max_abs=reference_maximum.item(),
                relative_l2=(error / max(ref_sq, 1e-300)) ** .5,
                rmse=(error / max(total, 1)) ** .5, valid_elements=total)


def report_case(kind, fmt, layout, shape, **values):
    report = dict(kind=kind, fmt=fmt, layout=layout, shape=list(shape), **values)
    target = os.environ.get("MQA_TEST_REPORT")
    if target:
        with Path(target).open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(report, sort_keys=True) + "\n")


def assert_consistent(inputs, ks, ke, layout, width, actual):
    columns = torch.arange(actual.shape[1], device=actual.device)[None, :]
    valid = columns < (ke - ks)[:, None] if layout == "compact" else (columns >= ks[:, None]) & (columns < ke[:, None])
    baseline = actual.masked_fill(~valid, 0).contiguous().view(torch.uint8)
    for _ in range(20):
        repeated = call_mqa(inputs, ks, ke, layout, width).masked_fill(~valid, 0)
        assert torch.equal(repeated.contiguous().view(torch.uint8), baseline), "bitwise self-consistency failed"


@pytest.mark.parametrize("fmt", FORMATS)
@pytest.mark.parametrize("layout", ("compact", "dense"))
@pytest.mark.parametrize("m,n,h,disable_cp", OFFICIAL_CASES)
def test_official_mqa_logits(fmt, layout, m, n, h, disable_cp):
    inputs, original, simulated = make_inputs(m, n, h, fmt)
    ks, ke = generate_ks_ke_tests(m, n, disable_cp)
    width = int((ke - ks).max().item())
    actual = call_mqa(inputs, ks, ke, layout, width)
    assert actual.shape == (m, width if layout == "compact" else n)
    assert actual.dtype == torch.float32
    if layout == "compact":
        assert actual.stride() == (((width + 255) // 256) * 256, 1)
    reference = ref_mqa_logits(*original, ks, ke)
    errors = numerical_errors(actual, reference, ks, ke, layout)
    del reference
    reference = ref_mqa_logits(*simulated, ks, ke)
    simulated_errors = numerical_errors(actual, reference, ks, ke, layout)
    del reference
    report_case("official", fmt, layout, (m, n, h), cp=not disable_cp,
                original=errors, simulated=simulated_errors, consistency_repeats=20)
    # Upstream tolerances for FP8/MXFP4; BF16/INT8 use the FP8 thresholds.
    diff_tol, simulated_tol = (.02, 3e-5) if fmt == "bf16_fp4" else (1e-3, 5e-6)
    assert errors["diff"] < diff_tol, errors
    assert simulated_errors["diff"] < simulated_tol, simulated_errors
    assert_consistent(inputs, ks, ke, layout, width, actual)


def offset_copy(value, byte_offset):
    assert byte_offset % value.element_size() == 0
    offset = byte_offset // value.element_size()
    storage = torch.empty(value.numel() + offset, device=value.device, dtype=value.dtype)
    view = storage[offset:].view_as(value)
    view.copy_(value)
    return view


@pytest.mark.parametrize("fmt", FORMATS)
@pytest.mark.parametrize("layout", ("compact", "dense"))
@pytest.mark.parametrize("m,n,h,start", OFFSET_CASES)
def test_window_and_storage_offsets(fmt, layout, m, n, h, start):
    inputs, _, simulated = make_inputs(m, n, h, fmt)
    q, k, weights, sf = inputs
    alignment = 16 if fmt == "bf16" else 4
    q, k = offset_copy(q, alignment), offset_copy(k, alignment)
    if fmt == "bf16_fp4":
        weights = offset_copy(weights, 4)
    else:
        padded = torch.empty((m, h + 7), device="cuda")
        padded[:, 1:h + 1].copy_(weights)
        weights = padded[:, 1:h + 1]
    sf = None if sf is None else offset_copy(sf, 4)
    rows = torch.arange(m, dtype=torch.int32, device="cuda")
    ks = (start + rows % 7).clamp(max=n)
    ke = (n - rows % 11).maximum(ks)
    if m > 1:
        ke[1] = ks[1]
    ks, ke = offset_copy(ks, 4), offset_copy(ke, 8)
    width = int((ke - ks).max().item())
    guarded = torch.full((m + 2, n + 11), 1234., device="cuda") if layout == "dense" else None
    out = guarded[1:m + 1, 1:n + 1] if guarded is not None else None
    actual = call_mqa((q, k, weights, sf), ks, ke, layout, width, out)
    expected = ref_mqa_logits(*simulated, ks, ke)
    errors = numerical_errors(actual, expected, ks, ke, layout)
    report_case("offset", fmt, layout, (m, n, h), start=start,
                q_byte_offset=q.storage_offset() * q.element_size(),
                k_byte_offset=k.storage_offset() * k.element_size(), simulated=errors)
    assert errors["diff"] < (3e-5 if fmt == "bf16_fp4" else 5e-6), errors
    if guarded is not None:
        assert (guarded[0] == 1234).all() and (guarded[-1] == 1234).all()
        assert (guarded[:, 0] == 1234).all() and (guarded[:, n + 1:] == 1234).all()


@pytest.mark.parametrize("fmt", FORMATS)
def test_graph_replay_reads_updated_windows(fmt):
    inputs, _, simulated = make_inputs(17, 513, 8, fmt)
    ks = torch.zeros(17, dtype=torch.int32, device="cuda")
    ke = torch.full_like(ks, 257)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            call_mqa(inputs, ks, ke, "compact", 257)
    stream.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        actual = call_mqa(inputs, ks, ke, "compact", 257)
    for shift in (1, 3, 127):
        ks.fill_(shift)
        ke.copy_(ks + torch.arange(17, dtype=torch.int32, device="cuda") * 7)
        graph.replay()
        expected = ref_mqa_logits(*simulated, ks, ke)
        errors = numerical_errors(actual, expected, ks, ke, "compact")
        report_case("graph_offset", fmt, "compact", (17, 513, 8), start=shift, simulated=errors)
        assert errors["diff"] < (3e-5 if fmt == "bf16_fp4" else 5e-6), errors


@pytest.mark.parametrize("fmt", FORMATS)
@pytest.mark.parametrize("negative_nan", (False, True))
def test_nonfinite_semantics(fmt, negative_nan):
    inputs, _, _ = make_inputs(2, 65, 8, fmt)
    q, k, weights, sf = inputs
    q.fill_(1)
    weights.fill_(1)
    if fmt == "bf16_fp4":
        k.fill_(0x22)
        sf.fill_(0x7f7f7f7f)
        simulated_k = torch.ones(65, 128, device="cuda", dtype=torch.bfloat16)
    else:
        k.fill_(1)
        if sf is not None:
            sf.fill_(1)
        simulated_k = k.float()
    nan = float("nan") if not negative_nan else -float("nan")
    if fmt == "int8":
        weights[0, 0] = nan
    else:
        q[0, 0, 0] = nan
    ks = torch.tensor([1, 3], dtype=torch.int32, device="cuda")
    ke = torch.tensor([64, 65], dtype=torch.int32, device="cuda")
    actual = call_mqa(inputs, ks, ke, "compact", 64)
    expected = ref_mqa_logits(q.float(), simulated_k, weights, ks, ke)
    for row in range(2):
        length = int(ke[row] - ks[row])
        torch.testing.assert_close(actual[row, :length], expected[row, ks[row]:ke[row]],
                                   equal_nan=True, rtol=0, atol=0)
    report_case("nonfinite", fmt, "compact", (2, 65, 8), negative_nan=negative_nan)


@pytest.mark.parametrize("clean_logits", (False, True))
def test_tuple_rejects_clean_logits(clean_logits):
    """The compact tuple API has no cleanup flag, matching the upstream signature."""
    from deepgemm import mqa_logits
    inputs, _, _ = make_inputs(1, 65, 8, "bf16")
    q, k, weights, _ = inputs
    ks = torch.zeros(1, device="cuda", dtype=torch.int32)
    ke = torch.full_like(ks, 65)
    with pytest.raises(TypeError, match="unexpected keyword argument 'clean_logits'"):
        mqa_logits(q=(q, None), kv=(k, None), weights=weights,
                   cu_seq_len_k_start=ks, cu_seq_len_k_end=ke,
                   max_seqlen_k=65, clean_logits=clean_logits)


@pytest.mark.parametrize("clean_logit", (False, True))
def test_dense_legacy_clean_logit_and_output_buffer(clean_logit):
    """Legacy positional dense calls keep their cleanup flag and caller-owned output."""
    from deepgemm import mqa_logits
    m, n, h = 33, 257, 8
    inputs, _, simulated = make_inputs(m, n, h, "bf16")
    q, k, weights, _ = inputs
    rows = torch.arange(m, device="cuda", dtype=torch.int32)
    ks, ke = 1 + rows % 7, n - rows % 11
    ke[0] = ks[0]
    guarded = torch.full((m + 2, n + 9), 1234., device="cuda")
    out = guarded[1:m + 1, 1:n + 1]
    actual = mqa_logits(q, k, weights, ks, ke, None, clean_logit, out)
    assert actual.data_ptr() == out.data_ptr() and actual.stride() == out.stride()
    expected = ref_mqa_logits(*simulated, ks, ke)
    columns = torch.arange(n, device="cuda")[None, :]
    valid = (columns >= ks[:, None]) & (columns < ke[:, None])
    torch.testing.assert_close(actual[valid], expected[valid], rtol=2e-5, atol=1e-4)
    if clean_logit:
        assert torch.isneginf(actual[~valid]).all()
    assert (guarded[0] == 1234).all() and (guarded[-1] == 1234).all()
    assert (guarded[:, 0] == 1234).all() and (guarded[:, n + 1:] == 1234).all()


def _positive_int(value):
    result = int(value)
    if result <= 0:
        raise argparse.ArgumentTypeError("must be positive")
    return result


def _benchmark_call(call, expected_output, ks, ke, layout, timing, warmup, rounds, iterations):
    for _ in range(warmup):
        result = call()
    torch.cuda.synchronize()
    start_event, end_event = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    start_event.record()
    result = call()
    end_event.record()
    end_event.synchronize()
    probe_us = start_event.elapsed_time(end_event) * 1000.0
    nodes = 1 if (probe_us >= 200.0 or expected_output.numel() >= 4 * 1024 * 1024) else 10

    graph = None
    if timing in ("graph", "both"):
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                result = call()
        stream.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            for _ in range(nodes):
                result = call()
        graph.replay()
        torch.cuda.synchronize()
        columns = torch.arange(expected_output.shape[1], device=expected_output.device)[None, :]
        valid = (columns < (ke - ks)[:, None] if layout == "compact"
                 else (columns >= ks[:, None]) & (columns < ke[:, None]))
        torch.testing.assert_close(result[valid], expected_output[valid], atol=1e-4, rtol=1e-4)
        if layout == "dense":
            assert torch.equal(torch.isneginf(result), ~valid), "Graph dense mask differs"

    samples = {kind: [] for kind in ("eager", "graph") if timing in (kind, "both")}
    try:
        for sample in range(rounds):
            order = tuple(samples) if sample % 2 == 0 else tuple(reversed(samples))
            for kind in order:
                start_event.record()
                if kind == "eager":
                    for _ in range(iterations):
                        result = call()
                    count = iterations
                else:
                    for _ in range(iterations):
                        graph.replay()
                    count = iterations * nodes
                end_event.record()
                end_event.synchronize()
                us = start_event.elapsed_time(end_event) * 1000.0 / count
                assert us > 0, "nonpositive event timing"
                samples[kind].append(us)
    finally:
        if graph is not None:
            graph.reset()
    values = dict(graph_nodes=nodes)
    for kind, times in samples.items():
        name = "eager_event" if kind == "eager" else "graph"
        values[name + "_us"] = statistics.median(times)
        values[name + "_samples_us"] = times
    return values


def _run_cli_matrix(options, parser):
    shapes = options.shape or BENCHMARK_SHAPES
    windows = BENCHMARK_WINDOWS if options.window == "all" else (options.window,)
    for m, n, h in shapes:
        if m > 2**31 - 1 or n > 2**31 - 1 or h not in (1, 2, 4, 8, 16, 32, 64, 128):
            parser.error("M/N must fit int32; H must be a power of two in [1,128]")
        if "causal" in windows and n < m:
            parser.error("causal window requires N >= M")
        if "cp" in windows and (n % m != 0 or m % 2 != 0):
            parser.error("cp window requires N % M == 0 and even M")
    if not torch.version.hip or not torch.cuda.is_available():
        parser.error("a HIP PyTorch build and gfx936/gfx938 device are required")
    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    arch = props.gcnArchName.split(":")[0]
    if arch not in ("gfx936", "gfx938"):
        parser.error("unsupported architecture: " + arch)
    if options.dtype == "fp8" and arch != "gfx938":
        parser.error("FP8 MQA requires gfx938")
    if options.dtype == "bf16_fp4" and options.output == "dense":
        parser.error("BF16/FP4 MQA exposes compact output only")

    dtypes = FORMATS if options.dtype == "all" else (options.dtype,)
    if arch == "gfx936" and "fp8" in dtypes:
        print("SKIP fp8: requires gfx938", flush=True)
        dtypes = tuple(fmt for fmt in dtypes if fmt != "fp8")
    layouts = ("compact", "dense") if options.output == "both" else (options.output,)

    from deepgemm import op
    environment = dict(arch=arch, device=props.name, torch_version=torch.__version__,
                       hip_version=torch.version.hip, native_module=getattr(op, "__file__", "unknown"))
    print("MQA environment: " + json.dumps(environment), flush=True)

    rows = []
    torch.set_num_threads(1)
    with torch.no_grad():
        for fmt, shape, window in itertools.product(dtypes, shapes, windows):
            m, n, h = shape
            inputs, _, simulated = make_inputs(m, n, h, fmt)
            ks, ke = generate_ks_ke_tests(m, n, disable_cp=(window == "causal"))
            width = int((ke - ks).max().item())
            for layout in layouts:
                if fmt == "bf16_fp4" and layout == "dense":
                    continue
                call = partial(call_mqa, inputs, ks, ke, layout, width)
                actual = call()
                context = f"{fmt} {layout} M={m} N={n} H={h} window={window}"
                try:
                    reference = ref_mqa_logits(*simulated, ks, ke)
                    metrics = numerical_errors(actual, reference, ks, ke, layout)
                    del reference
                    simulated_tol = 3e-5 if fmt == "bf16_fp4" else 5e-6
                    assert metrics["diff"] < simulated_tol, metrics
                    times = {} if options.no_benchmark else _benchmark_call(
                        call, actual, ks, ke, layout, options.timing,
                        options.warmup, options.rounds, options.iterations,
                    )
                except Exception as error:
                    raise RuntimeError("MQA case failed: " + context) from error
                valid_values = metrics["valid_elements"]
                norm_err = metrics["max_abs"] / max(metrics["reference_max_abs"], 1e-12)
                row = dict(
                    environment,
                    dtype=fmt,
                    output=layout,
                    M=m,
                    N=n,
                    H=h,
                    D=128,
                    window=window,
                    clean_logit=(layout == "dense"),
                    output_width=actual.shape[1],
                    output_stride=actual.stride(0),
                    warmup=options.warmup,
                    rounds=options.rounds,
                    iterations=options.iterations,
                    valid_values=valid_values,
                    max_abs_error=metrics["max_abs"],
                    normalized_max_error=norm_err,
                    relative_l2=metrics["relative_l2"],
                    rmse=metrics["rmse"],
                    diff=metrics["diff"],
                    **times,
                )
                for metric in ("eager_event", "graph"):
                    if metric + "_us" in times:
                        row[metric + "_useful_tflops"] = 2 * 128 * h * valid_values / times[metric + "_us"] / 1e6
                rows.append(row)
                print(
                    f"PASS {context} valid={valid_values} max_abs={metrics['max_abs']:.3e} "
                    f"normalized={norm_err:.3e} diff={metrics['diff']:.3e}",
                    flush=True,
                )
                for metric in ("eager_event", "graph"):
                    if metric + "_us" in times:
                        samples_rounded = [round(value, 4) for value in times[metric + "_samples_us"]]
                        print(
                            f"  {metric}={times[metric + '_us']:.3f} us, "
                            f"useful={row[metric + '_useful_tflops']:.3f} TFLOPS, "
                            f"samples(us)={samples_rounded}",
                            flush=True,
                        )
                del call, actual
            del inputs, simulated, ks, ke
            torch.cuda.empty_cache()

    if options.csv:
        if options.csv.parent != Path("."):
            options.csv.parent.mkdir(parents=True, exist_ok=True)
        with options.csv.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            for row in rows:
                writer.writerow({
                    key: json.dumps(value) if isinstance(value, list) else value
                    for key, value in row.items()
                })
        print("CSV: " + str(options.csv.resolve()), flush=True)
    suffix = " (correctness only)" if options.no_benchmark else ""
    print(f"MQA matrix passed: {len(rows)} cases{suffix}", flush=True)
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--dtype", choices=("all", *FORMATS), default=None)
    parser.add_argument("--output", choices=("both", "compact", "dense"), default=None)
    parser.add_argument("--shape", nargs=3, action="append", type=_positive_int,
                        metavar=("M", "N", "H"), help="repeatable; overrides benchmark shapes; D=128")
    parser.add_argument("--window", choices=("all", *BENCHMARK_WINDOWS), default=None)
    parser.add_argument("--timing", choices=("eager", "graph", "both"), default=None)
    parser.add_argument("--warmup", type=_positive_int, default=None)
    parser.add_argument("--rounds", type=_positive_int, default=None)
    parser.add_argument("--iterations", type=_positive_int, default=None)
    parser.add_argument("--no-benchmark", action="store_true",
                        help="run correctness suite (pytest by default, or matrix without timing if --csv/matrix flags are given)")
    parser.add_argument("--csv", type=Path, default=None,
                        help="run correctness/timing matrix and export per-case metrics to CSV")
    options, remaining = parser.parse_known_args(sys.argv[1:] if argv is None else argv)

    matrix_requested = any(
        value is not None for value in (
            options.csv, options.dtype, options.output, options.shape,
            options.window, options.timing, options.warmup, options.rounds, options.iterations,
        )
    )
    if not matrix_requested:
        return pytest.main([__file__, *remaining])
    if remaining:
        parser.error("unrecognized arguments: " + " ".join(remaining))

    if options.dtype is None:
        options.dtype = "all"
    if options.output is None:
        options.output = "both"
    if options.window is None:
        options.window = "causal"
    if options.timing is None:
        options.timing = "both"
    if options.warmup is None:
        options.warmup = 10
    if options.rounds is None:
        options.rounds = 5
    if options.iterations is None:
        options.iterations = 20
    return _run_cli_matrix(options, parser)


if __name__ == "__main__":
    raise SystemExit(main())
