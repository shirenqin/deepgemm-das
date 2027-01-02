#!/usr/bin/env python3
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: MIT

"""W4A8 MegaMoE e2e: SGLang-aligned DeepEP + DeepGEMM HIPC golden.

Golden matches the HCU W4A8 HIPC branches in sglang-das/layers/moe/ep_moe:
  * Prefill: LightOp INT8 quant -> Normal layout/dispatch (alignment 256)
    -> exact CPU expert counts -> LightOp scatter -> contiguous HIPC L1
    -> fused clamp/SiLU/mul/INT8 quant -> contiguous HIPC L2
    -> LightOp weighted gather -> Normal combine. Uses eager by default.
  * Decode: fixed LL capacity 128, INT8 per-token dispatch, framework
    expected_m=(tokens_local*ranks*topk+num_experts)//num_experts
    -> masked HIPC L1 -> fused masked clamp/SiLU/mul/INT8 quant
    -> masked HIPC L2 -> LL combine, recv_hook=False/zero_copy=False.
    Uses CUDA Graph by default; capture failure is fatal.
  * Both prepare raw weight scales /16 once outside the measured forward.
    DG_W4A8_CLAMP=10 by default; inf selects the unclamped fused operation.

MegaMoE includes mega_moe_preprocess + fp8_mega_moe(mode="w4a8"). Its
execution mode follows the golden unless BENCH_FUSED_CUDAGRAPH is explicit.
The input RNG order, CLI/token sweep, warmup/iteration sampling, out-of-window
barriers, CSV fields, supported shapes, correctness checks and dumps
use the existing test driver. This measures the MoE operator chain, not the
full serving runtime. CHECK_RST=0 skips golden and checks only finite output.

Run from the DeepGEMM root (token counts are per rank):
    PYTHONPATH=. HIP_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
      python3 op_test/test_mega_moe_w4a8_ep.py 8 specific 4096 --combine-dtype int8
    PYTHONPATH=. HIP_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
      python3 op_test/test_mega_moe_w4a8_ep.py 8 specific 128

W4A8_PROFILE=1 exports golden and MegaMoE CPU/GPU traces separately from
measurement into W4A8_PROFILE_DIR. The merged trace places the two captured
sections one second apart for readability; that separator is not a bubble.

Env:
    CHECK_RST                   1/true（默认）跑 golden 并校验；0 只计时
    W4A8_TOKEN_MODE             full | decode | prefill | default | specific
    W4A8_LOCAL_TOKENS           specific 模式的 per-rank token，逗号分隔
    W4A8_NUM_RANKS              CLI 未传 ranks 时的默认值 (4)
    W4A8_ACTIVE_RANKS           First N ranks supply inputs (LL only). All ranks serve experts.
    W4A8_SYMM_CAPACITY          Shared MegaMoE buffer capacity, independent of actual T
    DG_MEGA_NNODES              节点数 (1；双机 2×16 设 2)
    DG_MEGA_NODE_RANK           本机节点编号 (0..DG_MEGA_NNODES-1)
    DG_MEGA_PEER_MEMORY         ipc (默认) | rpc (跨机超节点必需)
    DG_TEST_SHAPE               可选 "H,IH,topk,num_experts"（与 W8A8 脚本对齐，优先于下方四项）
    W4A8_H / W4A8_IH            5120 / 2304 或 6144 / 2048（MLS 支持任意 256 对齐）
    DG_LOCAL_EXPERTS            每 rank expert 数 (48；EP16=24，EP32=12，V4.2=16)
    DG_NUM_TOPK                 topk (6；DSpark=3，V4.2=8)
    DG_DEEPEP_BUFFER_BYTES      DeepEP normal NVL buffer（默认 2e9；EP32 自动升至 4e9）
    DG_TEST_HOT_RANKS           热点目的 rank 列表，逗号分隔；保持原合并权重分布
    DG_TEST_HOT_RATIO           热点接收量目标倍数 (1.75)，校验实测在 1.5..2.0
    DG_TEST_SEED_OFFSET         每轮随机种子偏移 (0)
    DG_W4A8_CLAMP               SwiGLU 输入截断阈值 (10；inf 关闭)
    DG_W4A8_FAST_MATH           1（默认）快速 exp/rcp；0 使用 expf/除法
    W4A8_FAIL_FAST              1 时首个失败 case 后停止当前 token sweep
    NORMAL_MODE_TOKEN_THRESHOLD golden 切 normal 的阈值 (默认 LL_CAP+1 = 129)
    BENCH_WARMUP / BENCH_ITERS  5 / 20（也接受 W4A8_ 前缀）
    BENCH_ITER_BARRIER / BENCH_*_CUDAGRAPH / BENCH_KINETO / CORRECTNESS_ITERS
    W4A8_GOLDEN_ACT             lightop（SGLang 对齐 golden）
    W4A8_GOLDEN_REF             lightop（量化及 EP scatter/gather）
    BENCH_REF_CUDAGRAPH_LL      1（默认），decode golden 用 CUDA Graph
    BENCH_REF_CUDAGRAPH_NORMAL  0（默认），prefill golden 用 eager
    BENCH_FUSED_CUDAGRAPH       默认随当前 golden；显式 0/1 可覆盖
    W4A8_PROFILE / W4A8_PROFILE_DIR / W4A8_PROFILE_RANKS / W4A8_PROFILE_ITERS
    DG_TEST_ATOL / DG_TEST_RTOL 0.1 / 0.2
    DG_TEST_DUMP                保存每 rank 的 y/输入，供 --compare 对拍
    W4A8_CSV_DIR                CSV 输出目录 (default: op_test/results)
    DG_HANG_WATCHDOG_S          watchdog snapshot interval in seconds; unset disables sampling
    DG_WATCHDOG_DIR             watchdog output directory
    MASTER_ADDR / MASTER_PORT   多机 rendezvous 地址/起始端口（多轮 sweep 时端口自动 +case_i）
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
from w4a8_hang_watchdog import hang_watchdog
import time
from contextlib import nullcontext
from datetime import datetime

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F

# xprof takes over HSA and `rocminfo` can return empty output; deepgemm.utils
# probes arch/CU with rocminfo at import time. Supply a minimal fallback only
# when that probe produced nothing, without touching other subprocess calls.
import subprocess as _subprocess

_rocminfo_run = _subprocess.run


def _rocminfo_fallback(cmd, *args, **kwargs):
    res = _rocminfo_run(cmd, *args, **kwargs)
    if (isinstance(cmd, (list, tuple)) and cmd
            and os.path.basename(str(cmd[0])) == "rocminfo"
            and not (getattr(res, "stdout", "") or "").strip()):
        class _R:
            returncode = 0
            stderr = ""
            stdout = "  Name: gfx936\n  Compute Unit:            80\n"
        return _R()
    return res


_subprocess.run = _rocminfo_fallback

import deep_ep
from deepgemm import (
    m_grouped_w4a8_gemm_nt_contiguous_hipc,
    m_grouped_w4a8_gemm_nt_masked_hipc,
    pack_w4a8_moe_hipc_weight,
)
from deepgemm.group_gemm_weight_pack import pack_w4a8_weight_k_contiguous
import deepgemm.mega as megamoe

_TEST_DIR = os.path.dirname(os.path.abspath(__file__))

INT8_QMAX = 127.0
ATOL = float(os.environ.get("DG_TEST_ATOL", "1e-1"))
RTOL = float(os.environ.get("DG_TEST_RTOL", "2e-1"))
DEEP_EP_QUANT_INT8 = 1

# --- W8A8 framework-aligned DeepEP config (test_mega_moe_fp8.py) ---
DG_DEEPEP_LL_CAP = int(os.environ.get("DG_DEEPEP_LL_CAP", "128"))
FRAMEWORK_DEEPEP_QPS = int(os.environ.get("DG_DEEPEP_QPS", "48"))
FRAMEWORK_DEEPEP_DISPATCH_CONFIG = dict(
    num_sms=48,
    num_max_nvl_chunked_send_tokens=6,
    num_max_nvl_chunked_recv_tokens=256,
    num_max_rdma_chunked_send_tokens=6,
    num_max_rdma_chunked_recv_tokens=128,
)
FRAMEWORK_DEEPEP_COMBINE_CONFIG = dict(
    num_sms=48,
    num_max_nvl_chunked_send_tokens=4,
    num_max_nvl_chunked_recv_tokens=256,
    num_max_rdma_chunked_send_tokens=6,
    num_max_rdma_chunked_recv_tokens=128,
)
NORMAL_MODE_TOKEN_THRESHOLD = int(
    os.environ.get("NORMAL_MODE_TOKEN_THRESHOLD", str(DG_DEEPEP_LL_CAP + 1))
)
CHECK_RST = os.environ.get("CHECK_RST", "true").strip().lower() in (
    "1", "true", "yes", "on",
)
_DEEPEP_BUFFER_BYTES_ENV = os.environ.get("DG_DEEPEP_BUFFER_BYTES", "").strip()
DEEPEP_BUFFER_BYTES = (
    int(float(_DEEPEP_BUFFER_BYTES_ENV)) if _DEEPEP_BUFFER_BYTES_ENV else int(2.0e9)
)
DEEPEP_CONFIG = (24, 8, 256)  # legacy positional fallback
DEEPEP_EXPERT_ALIGNMENT = 256
ACTIVATION_CLAMP = float(os.environ.get("DG_W4A8_CLAMP", "10"))
if not ACTIVATION_CLAMP >= 0:
    raise ValueError("DG_W4A8_CLAMP must be >= 0")
FAST_MATH = os.environ.get("DG_W4A8_FAST_MATH", "1") == "1"
CONTIGUOUS_M_ALIGN = 256

# --- W8A8-aligned timing controls ---
BENCH_WARMUP = int(os.environ.get(
    "BENCH_WARMUP", os.environ.get("W4A8_BENCH_WARMUP", "5")))
BENCH_ITERS = int(os.environ.get(
    "BENCH_ITERS", os.environ.get("W4A8_BENCH_ITERS", "20")))
BENCH_ITER_BARRIER = os.environ.get("BENCH_ITER_BARRIER", "1") == "1"
# Match SGLang: eager Normal prefill, CUDA Graph LL decode.
BENCH_REF_CUDAGRAPH_LL = os.environ.get("BENCH_REF_CUDAGRAPH_LL", "1") == "1"
BENCH_REF_CUDAGRAPH_NORMAL = os.environ.get("BENCH_REF_CUDAGRAPH_NORMAL", "0") == "1"
# An explicit override still applies to either phase; otherwise match the
# selected golden's execution mode for this token configuration.
BENCH_FUSED_CUDAGRAPH = (
    os.environ["BENCH_FUSED_CUDAGRAPH"] == "1"
    if "BENCH_FUSED_CUDAGRAPH" in os.environ else None
)
BENCH_KINETO = os.environ.get("BENCH_KINETO", "0") == "1"
CORRECTNESS_ITERS = int(os.environ.get("CORRECTNESS_ITERS", "1"))
_BENCH_GRAPHS = []

# --- SGLang HCU W4A8 golden: fused LightOp activation/quantization ---
GOLDEN_ACT_BACKEND = os.environ.get("W4A8_GOLDEN_ACT", "lightop").strip().lower()
try:
    import lightop as _lightop
    _LIGHTOP_OK = all(hasattr(_lightop, name) for name in (
        "fuse_silu_mul_quant_ep", "fuse_silu_mul_clamp_quant_ep",
        "fuse_silu_mul_quant", "fuse_silu_mul_clamp_quant",
    ))
except Exception:
    _lightop, _LIGHTOP_OK = None, False

# SGLang uses LightOp input quantization and EP scatter/gather.
GOLDEN_REF_BACKEND = os.environ.get("W4A8_GOLDEN_REF", "lightop").strip().lower()
try:
    from lightop import moe as _LIGHTOP_MOE
    _LIGHTOP_MOE_OK = (hasattr(_LIGHTOP_MOE, "ep_scatter")
                       and hasattr(_LIGHTOP_MOE, "ep_gather"))
except Exception:
    _LIGHTOP_MOE, _LIGHTOP_MOE_OK = None, False
try:
    from lightop.quant import per_token_quant_int8 as _LIGHTOP_PER_TOKEN_INT8
    _LIGHTOP_QUANT_OK = True
except Exception:
    _LIGHTOP_PER_TOKEN_INT8, _LIGHTOP_QUANT_OK = None, False

# --- torch.profiler trace (golden + MegaMoE in one Chrome trace) ---
W4A8_PROFILE = os.environ.get("W4A8_PROFILE", "0") == "1"
W4A8_PROFILE_DIR = os.environ.get(
    "W4A8_PROFILE_DIR", os.path.join(_TEST_DIR, "traces"))
W4A8_PROFILE_RANKS = {
    int(v) for v in os.environ.get("W4A8_PROFILE_RANKS", "0").split(",") if v.strip()
}
_PROFILE_STAGES: dict = {}

DUMP_DIR = os.environ.get("DG_TEST_DUMP", "").strip()
CSV_DIR = os.environ.get("W4A8_CSV_DIR", os.path.join(_TEST_DIR, "results"))

# --- balanced-routing / production-tensor dump for UT + xprof ---
# W4A8_BALANCED_TOPK=1 replaces the random softmax topk with a deterministic
# round-robin over global experts: with R ranks, T tokens/rank and topk K,
# every global expert receives exactly R*T*K/(R*epr) = T*K/epr routing items
# and every rank receives the same number of dispatched rows. For the 8x4096
# V4.1 case that is exactly 512 rows per local expert (UT load E=48, M=512).
BALANCED_TOPK = os.environ.get("W4A8_BALANCED_TOPK", "0") == "1"
ZERO_TOKEN_RANK = int(os.environ.get("DG_TEST_ZERO_TOKEN_RANK", "-1"))
HOT_RANKS = tuple(int(r) for r in os.environ.get("DG_TEST_HOT_RANKS", "").split(",") if r.strip())
HOT_RATIO = float(os.environ.get("DG_TEST_HOT_RATIO", "1.75"))
SEED_OFFSET = int(os.environ.get("DG_TEST_SEED_OFFSET", "0"))
UT_DUMP_DIR = os.environ.get("W4A8_DUMP_UT", "").strip()
UT_DUMP_DONE: set = set()  # one dump per process (first forward only)
_UT_FUSED: dict = {}       # rank0 stores fused-layout weights for the dump

# --- D-10 stage-cut UT -----------------------------------------------------
# W4A8_UT_STAGE selects the kernel cut (0 = production). W4A8_STAGE_TIMING=1
# adds an 8-rank barrier immediately before the fused launch plus per-rank
# CUDA events around that launch; off by default, so the production timing
# path is untouched. The event pair is recorded after the barrier, so the
# per-rank kernel time excludes cross-rank launch alignment waiting.
UT_STAGE = int(os.environ.get("W4A8_UT_STAGE", "0") or "0")
STAGE_TIMING = os.environ.get("W4A8_STAGE_TIMING", "0") == "1"
_STAGE_EVENT_POOL: list = []
_STAGE_KERNEL_SPANS: list = []


def _stage_event_pair(idx: int):
    """Pre-created event pair: only record() happens inside the timed fn."""
    while len(_STAGE_EVENT_POOL) <= idx:
        _STAGE_EVENT_POOL.append((torch.cuda.Event(enable_timing=True),
                                  torch.cuda.Event(enable_timing=True)))
    return _STAGE_EVENT_POOL[idx]


def _maybe_dump_ut(rank, tensors: dict, meta: dict) -> None:
    """Save rank0's real production tensors once, for UT / single-card perf."""
    if not UT_DUMP_DIR or rank != 0 or "contig" in UT_DUMP_DONE:
        return
    UT_DUMP_DONE.add("contig")
    os.makedirs(UT_DUMP_DIR, exist_ok=True)
    path = os.path.join(UT_DUMP_DIR, "rank0.pt")
    torch.save({"meta": meta, **{k: v.detach().cpu() for k, v in tensors.items()}},
               path)
    print(f"[rank 0] production tensors dumped -> {path} "
          f"({os.path.getsize(path) / 1024 ** 3:.2f} GiB)", flush=True)

TOKEN_MODE_ALIASES = {
    "full": "full", "all": "full", "sweep": "full", "pow2": "full",
    "decode": "decode", "prefill": "prefill", "pref": "prefill",
    "default": "default", "specific": "specific",
}


# ---------------------------------------------------------------------------
# Aligned helpers (same shapes / scale conventions as the mega-moe test)
# ---------------------------------------------------------------------------
def _as_hipc_a_scale(scale: torch.Tensor) -> torch.Tensor:
    """DeepGEMM HIPC A-scale is [E, M, 1]."""
    if scale.dim() == 3:
        if scale.size(-1) != 1:
            raise RuntimeError(f"expect [E,M,1] A scale, got {tuple(scale.shape)}")
        return scale.contiguous()
    if scale.dim() == 2:
        return scale.unsqueeze(-1).contiguous()
    raise RuntimeError(f"unexpected A scale shape {tuple(scale.shape)}")


def _as_hipc_w_scale(scale: torch.Tensor) -> torch.Tensor:
    if scale.dim() == 2:
        return scale.unsqueeze(-1).contiguous()
    if scale.dim() == 3 and scale.size(-1) == 1:
        return scale.contiguous()
    raise RuntimeError(f"unexpected W scale shape {tuple(scale.shape)}")


def _as_hipc_w_scale_div16(scale: torch.Tensor) -> torch.Tensor:
    """HIPC store does not divide by 16; the fused kernel does it internally."""
    return _as_hipc_w_scale(scale / 16)


def pack_w4a8_hipc_n32(weight_u4: torch.Tensor) -> torch.Tensor:
    """u4 [E,N,K] -> HIPC N32 packed [E,N,K/2] int8 (clone before in-place pack)."""
    packed_k = pack_w4a8_weight_k_contiguous(weight_u4)
    return pack_w4a8_moe_hipc_weight(packed_k.clone())


def quant_bf16_to_int8(x_bf16: torch.Tensor):
    """Per-token INT8, matching fused mega_moe_preprocess_int8."""
    amax = x_bf16.abs().float().amax(dim=1, keepdim=True).clamp(min=1.0e-4)
    scale = amax / INT8_QMAX
    quant = (x_bf16.float() / scale).round().clamp(-INT8_QMAX, INT8_QMAX).to(torch.int8)
    return quant, scale.squeeze(1).contiguous()


def _use_lightop_golden_act() -> bool:
    return GOLDEN_ACT_BACKEND == "lightop" and _LIGHTOP_OK


def silu_and_mul_quant_int8_masked(gateup: torch.Tensor, masked_m: torch.Tensor,
                                  expected_m: int):
    """SGLang fused masked clamp/SiLU/mul/INT8 quantization."""
    if not _use_lightop_golden_act():
        raise RuntimeError("SGLang-aligned W4A8 golden requires fused LightOp activation")
    if math.isfinite(ACTIVATION_CLAMP):
        return _lightop.fuse_silu_mul_clamp_quant_ep(
            input=gateup, limit=ACTIVATION_CLAMP,
            mask_m=masked_m, expect_m=expected_m,
        )
    return _lightop.fuse_silu_mul_quant_ep(
        gateup, tokens_per_expert=masked_m, expect_m=expected_m,
    )


def silu_and_mul_quant_int8_contiguous(gateup: torch.Tensor, m_indices: torch.Tensor):
    """SGLang fused contiguous clamp/SiLU/mul/INT8 quantization."""
    if not _use_lightop_golden_act():
        raise RuntimeError("SGLang-aligned W4A8 golden requires fused LightOp activation")
    if math.isfinite(ACTIVATION_CLAMP):
        return _lightop.fuse_silu_mul_clamp_quant(gateup, float(ACTIVATION_CLAMP))
    return _lightop.fuse_silu_mul_quant(gateup)


def _to_local_expert_ids(recv_topk_idx: torch.Tensor, num_local_experts: int,
                         rank: int) -> torch.Tensor:
    """Global -> local expert ids, exactly as the mega-moe reference test."""
    idx = recv_topk_idx.to(torch.int32)
    return torch.where(
        idx >= num_local_experts, idx - rank * num_local_experts, idx
    ).contiguous()


def scatter_w4a8_contiguous(recv_x: torch.Tensor, recv_x_scale: torch.Tensor,
                            local_topk_idx: torch.Tensor, num_local_experts: int,
                            m_align: int = CONTIGUOUS_M_ALIGN):
    """Group DeepEP-normal rows by expert, each expert aligned to `m_align`.

    torch twin of triton_kernels.scatter_w4a8_contiguous. Row order inside an
    expert differs from the Triton atomic_add version, but `output_index`
    carries the mapping so the gather is unaffected.
    """
    device = recv_x.device
    num_recv, hidden = recv_x.shape
    if local_topk_idx.dim() == 1:
        local_topk_idx = local_topk_idx.view(-1, 1)
    topk = local_topk_idx.shape[1]
    flat = local_topk_idx.reshape(-1).to(torch.int64)
    valid = (flat >= 0) & (flat < num_local_experts)
    scale_1d = recv_x_scale.reshape(-1)

    # Device-only prefix + copy: no .item()/.tolist() on the hot path, same as
    # W8A8 ep_scatter_channelwise and test_w4a8_ht_align.py.
    sentinel = torch.full_like(flat, num_local_experts)
    counts = torch.bincount(
        torch.where(valid, flat, sentinel), minlength=num_local_experts + 1,
    )[:num_local_experts]
    aligned = ((counts + m_align - 1) // m_align) * m_align
    starts = torch.cumsum(aligned, 0) - aligned

    n_slots = int(local_topk_idx.numel())
    grouped_m = n_slots + num_local_experts * (m_align - 1)
    grouped_m = ((grouped_m + m_align - 1) // m_align) * m_align
    grouped_x = torch.zeros((grouped_m, hidden), device=device, dtype=recv_x.dtype)
    grouped_scale = torch.zeros((grouped_m, 1), device=device, dtype=torch.float32)
    m_indices = torch.full((grouped_m,), -1, device=device, dtype=torch.int32)
    output_index = torch.full(local_topk_idx.shape, -1, device=device, dtype=torch.int32)

    tok, slot = torch.where(valid.view(num_recv, topk))
    n_valid = int(tok.numel())
    if n_valid == 0:
        return grouped_x, grouped_scale, m_indices, output_index, counts
    experts = flat[valid]
    keys = experts * (n_slots + 1) + tok * topk + slot
    perm = torch.argsort(keys)
    experts_s, tok_s, slot_s = experts[perm], tok[perm], slot[perm]
    arange = torch.arange(n_valid, device=device)
    is_start = torch.ones(n_valid, dtype=torch.bool, device=device)
    is_start[1:] = experts_s[1:] != experts_s[:-1]
    expert_first = torch.zeros(num_local_experts, device=device, dtype=torch.int64)
    expert_first[experts_s[is_start]] = arange[is_start]
    dest = starts.to(torch.int64)[experts_s] + (arange - expert_first[experts_s])

    grouped_x[dest] = recv_x.index_select(0, tok_s)
    grouped_scale[dest] = scale_1d.index_select(0, tok_s).view(-1, 1)
    m_indices[dest] = experts_s.to(torch.int32)
    output_index.reshape(-1)[tok_s * topk + slot_s] = dest.to(torch.int32)
    return grouped_x, grouped_scale, m_indices, output_index, counts


def ep_gather_channelwise(l2_out: torch.Tensor, recv_topk_idx: torch.Tensor,
                          recv_topk_weights: torch.Tensor,
                          output_index: torch.Tensor,
                          apply_topk_weights: bool = True) -> torch.Tensor:
    """torch twin of triton_kernels.ep_gather_channelwise (fp32 accumulate)."""
    num_recv, hidden = recv_topk_idx.shape[0], l2_out.shape[1]
    acc = torch.zeros((num_recv, hidden), device=l2_out.device, dtype=torch.float32)
    topk = recv_topk_idx.shape[1]
    for k in range(topk):
        idx = output_index[:, k].to(torch.int64)
        ok = (idx >= 0) & (recv_topk_idx[:, k] >= 0)
        src = idx.clamp(min=0)
        vals = l2_out.index_select(0, src).float()
        if apply_topk_weights:
            w = recv_topk_weights[:, k].float().view(-1, 1)
        else:
            w = 1.0
        acc += vals * (w * ok.float().view(-1, 1))
    return acc.to(torch.bfloat16)


# ---------------------------------------------------------------------------
# Golden paths
# ---------------------------------------------------------------------------
def _deepep_config(**kwargs):
    """W8A8 framework Config, with the legacy 3-positional fallback."""
    try:
        return deep_ep.Config(**kwargs)
    except (TypeError, ValueError):
        return deep_ep.Config(*DEEPEP_CONFIG)


_GOLDEN_NORMAL_DISPATCH_CONFIG = _deepep_config(**FRAMEWORK_DEEPEP_DISPATCH_CONFIG)
_GOLDEN_NORMAL_COMBINE_CONFIG = _deepep_config(**FRAMEWORK_DEEPEP_COMBINE_CONFIG)


def forward_moe_masked_w4a8(dispatch_output, w13_packed, w13_scale,
                            w2_packed, w2_scale, masked_m, expected_m):
    """SGLang masked HIPC core; weight scales are prepared raw/16."""
    inputs, scales = dispatch_output
    if inputs.dtype != torch.int8 or scales.dtype != torch.float32:
        raise RuntimeError("SGLang W4A8 LL requires INT8 inputs and FP32 scales")
    if scales.shape != inputs.shape[:-1] + (1,) or masked_m.dtype != torch.int32:
        raise RuntimeError("Unexpected LL scales/masked_m metadata")
    expected_m = min(inputs.shape[1], expected_m)
    gateup = torch.empty((*inputs.shape[:2], w13_scale.shape[1]),
                         dtype=torch.bfloat16, device=inputs.device)
    m_grouped_w4a8_gemm_nt_masked_hipc(
        (inputs, scales), (w13_packed, w13_scale), gateup, masked_m, expected_m,
    )
    down_int8, down_scale = silu_and_mul_quant_int8_masked(gateup, masked_m, expected_m)
    del gateup
    padded_intermediate = ((w13_scale.shape[1] // 2 + 127) // 128) * 128
    if down_int8.shape[-1] != padded_intermediate:
        down_int8 = F.pad(down_int8, (0, padded_intermediate - down_int8.shape[-1]))
    down_out = torch.empty((*inputs.shape[:2], w2_scale.shape[1]),
                           dtype=torch.bfloat16, device=inputs.device)
    m_grouped_w4a8_gemm_nt_masked_hipc(
        (down_int8, down_scale), (w2_packed, w2_scale), down_out, masked_m, expected_m,
    )
    return down_out


def low_latency_per_rank_w4a8(num_ranks, num_experts, tokens_local, input_local,
                              topk_ids, topk_weights, w13_packed, w13_scale,
                              w2_packed, w2_scale, async_mode, buffer, rank=0):
    """SGLang LL dispatch + masked HIPC MoE + LL combine."""
    if not 0 < tokens_local <= DG_DEEPEP_LL_CAP:
        raise ValueError(f"tokens={tokens_local} exceeds LL capacity={DG_DEEPEP_LL_CAP}")
    topk_ids = topk_ids.to(torch.int64)
    expected_m = (tokens_local * num_ranks * topk_ids.shape[1] + num_experts) // num_experts
    dispatch_out, recv_count, handle, event, _ = buffer.low_latency_dispatch(
        input_local, topk_ids, topk_weights, DG_DEEPEP_LL_CAP, num_experts,
        quant_type=DEEP_EP_QUANT_INT8, fp8_round_scale=False,
        async_finish=async_mode, return_recv_hook=False,
    )
    if async_mode:
        event.current_stream_wait()
    moe_out = forward_moe_masked_w4a8(
        dispatch_out, w13_packed, w13_scale, w2_packed, w2_scale,
        recv_count, expected_m,
    )
    combined_ref, event, _ = buffer.low_latency_combine(
        moe_out, topk_ids, topk_weights, handle,
        zero_copy=False, async_finish=async_mode, return_recv_hook=False,
    )
    if async_mode:
        event.current_stream_wait()
    return combined_ref


def forward_moe_contiguous_w4a8(recv_x_int8, recv_x_scale, recv_topk_idx,
                                recv_topk_weights, w13_packed, w13_scale,
                                w2_packed, w2_scale, rank, counts_hint=None):
    """SGLang 256-aligned scatter, HIPC L1/L2, fused activation and gather."""
    if GOLDEN_REF_BACKEND != "lightop" or not _LIGHTOP_MOE_OK:
        raise RuntimeError("SGLang-aligned W4A8 golden requires LightOp EP scatter/gather")
    if recv_x_int8.dtype != torch.int8 or recv_x_scale.dtype != torch.float32:
        raise RuntimeError("SGLang W4A8 Normal requires INT8 activations and FP32 scales")
    if recv_x_scale.shape != recv_x_int8.shape[:-1] + (1,):
        raise RuntimeError("Unexpected SGLang Normal activation scales")
    num_local_experts = w13_scale.shape[0]
    if not isinstance(counts_hint, (list, tuple)) or len(counts_hint) != num_local_experts:
        raise RuntimeError("SGLang Normal expects CPU counts for every local expert")
    if any(count % 256 for count in counts_hint):
        raise RuntimeError("SGLang Normal requires 256-aligned expert counts")
    grouped_rows = sum(counts_hint)
    if grouped_rows == 0:
        return torch.zeros_like(recv_x_int8, dtype=torch.bfloat16)
    num_recv, hidden = recv_x_int8.shape
    device = recv_x_int8.device
    grouped_x = torch.empty((grouped_rows, hidden), dtype=torch.int8, device=device)
    grouped_scale = torch.empty((grouped_rows, 1), dtype=torch.float32, device=device)
    counts = torch.tensor(counts_hint, dtype=torch.int32, pin_memory=True, device="cpu").to(
        device=device, non_blocking=True,
    )
    output_index = torch.full(recv_topk_idx.shape, -1, dtype=torch.int32, device=device)
    m_indices = torch.full((grouped_rows,), -1, dtype=torch.int32, device=device)
    _LIGHTOP_MOE.ep_scatter(
        recv_x_int8, recv_x_scale, recv_topk_idx, None, counts,
        grouped_x, grouped_scale, m_indices, output_index, num_local_experts, 256,
    )
    dump_ut = UT_DUMP_DIR and rank == 0 and "contig" not in UT_DUMP_DONE
    n1, n2 = w13_scale.shape[1], w2_scale.shape[1]
    l1_out = torch.empty((grouped_rows, n1), dtype=torch.bfloat16, device=device)
    m_grouped_w4a8_gemm_nt_contiguous_hipc(
        (grouped_x, grouped_scale), (w13_packed, w13_scale), l1_out, m_indices,
    )
    if not dump_ut:
        del grouped_x, grouped_scale
    down_int8, down_scale = silu_and_mul_quant_int8_contiguous(l1_out, m_indices)
    if not dump_ut:
        del l1_out
    padded_intermediate = ((n1 // 2 + 127) // 128) * 128
    if down_int8.shape[-1] != padded_intermediate:
        down_int8 = F.pad(down_int8, (0, padded_intermediate - down_int8.shape[-1]))
    l2_out = torch.empty((grouped_rows, n2), dtype=torch.bfloat16, device=device)
    m_grouped_w4a8_gemm_nt_contiguous_hipc(
        (down_int8, down_scale), (w2_packed, w2_scale), l2_out, m_indices,
    )
    if not dump_ut:
        del down_int8, down_scale

    # One-shot assertion + production-tensor dump (first warmup call only).
    if UT_DUMP_DIR and rank == 0 and "contig" not in UT_DUMP_DONE:
        c = counts.cpu().tolist()
        print(f"[rank 0] per-expert rows: min={min(c)} max={max(c)} "
              f"unique={sorted(set(c))[:8]} grouped_M={grouped_rows}", flush=True)
        if BALANCED_TOPK and min(c) != max(c):
            raise RuntimeError(f"balanced topk violated: {min(c)}..{max(c)}")
        _maybe_dump_ut(rank, {
            "a_int8": grouped_x, "a_scale": grouped_scale,
            "m_indices": m_indices, "masked_m": counts.to(torch.int32),
            "gold_l1_w": w13_packed, "gold_l1_sf": w13_scale,
            "gold_l2_w": w2_packed, "gold_l2_sf": w2_scale,
            "fused_l1_w": _UT_FUSED["l1_w"], "fused_l1_sf": _UT_FUSED["l1_sf"],
            "fused_l2_w": _UT_FUSED["l2_w"], "fused_l2_sf": _UT_FUSED["l2_sf"],
            "l1_out": l1_out, "l2_a_int8": down_int8,
            "l2_a_scale": down_scale, "l2_out": l2_out,
        }, {
            "E": num_local_experts, "M": max(c), "N1": n1, "K1": hidden,
            "N2": n2, "K2": w2_packed.size(2) * 2,
            "hidden": hidden, "ih": n1 // 2, "grouped_M": grouped_rows,
            "m_align": CONTIGUOUS_M_ALIGN, "balanced": BALANCED_TOPK,
            "num_ranks": dist.get_world_size() if dist.is_initialized() else 1,
            "tokens_local": int(recv_x_int8.shape[0]),
            "topk": int(recv_topk_idx.shape[1]),
        })
    out = torch.empty_like(recv_x_int8, dtype=torch.bfloat16)
    _LIGHTOP_MOE.ep_gather(
        l2_out, recv_topk_idx, recv_topk_weights, output_index, None, out,
    )
    return out


def normal_per_rank_w4a8(num_ranks, num_experts, tokens_local, input_local,
                         topk_ids, topk_weights, w13_packed, w13_scale,
                         w2_packed, w2_scale, async_mode, buffer, rank=0,
                         layout_cache=None):
    """SGLang Normal INT8 dispatch, contiguous HIPC core and combine."""
    if GOLDEN_REF_BACKEND != "lightop" or not _LIGHTOP_QUANT_OK:
        raise RuntimeError("SGLang-aligned W4A8 golden requires LightOp INT8 quantization")
    payload = _LIGHTOP_PER_TOKEN_INT8(input_local)
    previous_event = buffer.capture() if async_mode else None
    rank_counts, rdma_counts, expert_counts, token_in_rank, previous_event = buffer.get_dispatch_layout(
        topk_ids, num_experts, previous_event=previous_event,
        async_finish=async_mode, allocate_on_comm_stream=async_mode,
    )
    result = buffer.dispatch(
        payload, topk_idx=topk_ids, topk_weights=topk_weights,
        num_tokens_per_rank=rank_counts, num_tokens_per_rdma_rank=rdma_counts,
        is_token_in_rank=token_in_rank, num_tokens_per_expert=expert_counts,
        previous_event=previous_event, async_finish=async_mode,
        allocate_on_comm_stream=async_mode, expert_alignment=256,
        config=_GOLDEN_NORMAL_DISPATCH_CONFIG,
    )
    if len(result) == 6:
        recv_payload, ids, weights, counts, handle, event = result
    elif len(result) == 7:
        recv_payload, ids, weights, counts, _, handle, event = result
    else:
        raise RuntimeError(f"Unexpected DeepEP dispatch return arity: {len(result)}")
    if async_mode:
        event.current_stream_wait()
    moe_out = forward_moe_contiguous_w4a8(
        *recv_payload, ids, weights, w13_packed, w13_scale, w2_packed, w2_scale,
        rank, counts_hint=counts,
    )
    previous_event = buffer.capture() if async_mode else None
    combined_ref, _, event = buffer.combine(
        moe_out, handle, async_finish=async_mode, previous_event=previous_event,
        allocate_on_comm_stream=async_mode, config=_GOLDEN_NORMAL_COMBINE_CONFIG,
    )
    if async_mode:
        event.current_stream_wait()
    return combined_ref


# ---------------------------------------------------------------------------
# Fused path (deepgemm.mega w4a8)
# ---------------------------------------------------------------------------
_FUSED_TRACE_IDX = 0


def fused_mega_moe_w4a8_per_rank(input_local, topk_ids, topk_weights,
                                 l1_weights, l2_weights, combined_x, sym_buf):
    global _FUSED_TRACE_IDX
    _FUSED_TRACE_IDX += 1
    trace = os.environ.get("DG_FUSED_TRACE", "0") == "1"
    trace_tag = f"call={_FUSED_TRACE_IDX}"
    if trace:
        print(f"[rank {dist.get_rank()}] fused trace {trace_tag}: preprocess enter",
              flush=True)
    num_tokens = input_local.shape[0]
    megamoe.w4a8_mega_moe_preprocess(
        input_local, topk_ids, topk_weights, sym_buf, num_tokens,
    )
    if trace:
        print(f"[rank {dist.get_rank()}] fused trace {trace_tag}: preprocess done",
              flush=True)
    if STAGE_TIMING:
        # D-10: make all 8 ranks fire the fused kernel together. A late rank
        # otherwise forces the others to wait inside rank_barrier(1..3).
        torch.cuda.synchronize()
        dist.barrier()
        ev0, ev1 = _stage_event_pair(len(_STAGE_KERNEL_SPANS))
        ev0.record()
    if trace:
        print(f"[rank {dist.get_rank()}] fused trace {trace_tag}: kernel enter",
              flush=True)
    megamoe.w4a8_mega_moe(
        combined_x, l1_weights, l2_weights, sym_buf,
        activation_clamp=ACTIVATION_CLAMP, fast_math=FAST_MATH,
    )
    if trace:
        print(f"[rank {dist.get_rank()}] fused trace {trace_tag}: kernel done",
              flush=True)
    if STAGE_TIMING:
        ev1.record()
        _STAGE_KERNEL_SPANS.append((ev0, ev1))
    return combined_x


def _profile_rank() -> int:
    return dist.get_rank() if dist.is_initialized() else 0


def _capture_stage_trace(tag, fn, args, kwargs):
    """Capture one stage (GOLDEN / MEGAMOE_FUSED) with torch.profiler.

    Every rank must run the same number of fn() calls: the golden stage uses
    DeepEP collectives, so profiling only rank0 would deadlock against the
    other ranks waiting at the next barrier. Only the selected ranks export.
    Runs outside the timed loop so the profiler never perturbs bench_gpu.
    """
    rank = _profile_rank()
    capture = rank in W4A8_PROFILE_RANKS
    repeats = int(os.environ.get("W4A8_PROFILE_ITERS", "2"))
    if capture:
        os.makedirs(W4A8_PROFILE_DIR, exist_ok=True)
    dist.barrier()  # align all ranks before the collective fn() calls
    fn(*args, **kwargs)
    torch.cuda.synchronize()
    dist.barrier()
    ctx = (torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU,
                    torch.profiler.ProfilerActivity.CUDA],
        record_shapes=True) if capture else nullcontext())
    with ctx as prof:
        with torch.profiler.record_function(tag):
            for _ in range(repeats):
                fn(*args, **kwargs)
        torch.cuda.synchronize()
    dist.barrier()
    if not capture:
        return
    tmp = os.path.join(W4A8_PROFILE_DIR, f".stage_{tag}_rank{rank}.json")
    prof.export_chrome_trace(tmp)
    with open(tmp, encoding="utf-8") as f:
        events = json.load(f).get("traceEvents", [])
    os.remove(tmp)
    _PROFILE_STAGES[tag] = events
    table = prof.key_averages().table(
        sort_by="cuda_time_total", row_limit=20, max_name_column_width=90)
    print(f"[rank {rank}] [profile {tag}] events={len(events)} top kernels:\n{table}",
          flush=True)


def _write_merged_trace():
    """One Chrome trace containing both stages (Perfetto / chrome://tracing)."""
    rank = _profile_rank()
    if rank not in W4A8_PROFILE_RANKS or not _PROFILE_STAGES:
        return
    merged, prev_end = [], None
    for tag in ("GOLDEN", "MEGAMOE_FUSED"):
        events = _PROFILE_STAGES.get(tag)
        if not events:
            continue
        ts_values = [e["ts"] for e in events if "ts" in e]
        if not ts_values:
            continue
        # Chrome/Perfetto `ts` is an absolute microsecond clock. Compute a
        # relative shift so stage 2 starts 1 s after stage 1 ends; adding the
        # absolute end as an offset would push stage 2 days into the future.
        shift = 0 if prev_end is None else prev_end + 1_000_000 - min(ts_values)
        for e in events:
            if "ts" in e:
                e = dict(e)
                e["ts"] = e["ts"] + shift
            merged.append(e)
        prev_end = max(e["ts"] + e.get("dur", 0)
                       for e in events if "ts" in e) + shift
    os.makedirs(W4A8_PROFILE_DIR, exist_ok=True)
    path = os.path.join(W4A8_PROFILE_DIR,
                        f"w4a8_rank{rank}_golden_vs_megamoe.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"traceEvents": merged, "displayTimeUnit": "ms"}, f)
    print(f"[rank {rank}] [profile] merged trace -> {path} "
          f"({os.path.getsize(path) / 1024 ** 2:.2f} MiB, {len(merged)} events)",
          flush=True)


def bench_gpu(fn, *args, warmup=BENCH_WARMUP, iters=BENCH_ITERS,
              barrier_fn=None, use_graph=False, profile_tag=None, **kwargs):
    """W8A8-aligned timing: warmup/iters, per-iter dist.barrier, CUDA graph."""
    for _ in range(warmup):
        out = fn(*args, **kwargs)
    torch.cuda.synchronize()

    graph = None
    if use_graph:
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = fn(*args, **kwargs)
        torch.cuda.synchronize()
        _BENCH_GRAPHS.append(graph)
    if dist.is_initialized() and dist.get_rank() == 0:
        print(f"[bench-mode] {fn.__name__}: {'cuda_graph' if graph is not None else 'eager'}",
              flush=True)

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
    times = sorted(s.elapsed_time(e) for s, e in zip(starts, ends))
    stats = {
        "median": times[iters // 2],
        "p95": times[min(iters - 1, int(iters * 0.95))],
        "min": times[0],
        "mean": sum(times) / iters,
    }
    if W4A8_PROFILE and profile_tag:
        # graph replay would hide the individual kernels in the trace.
        _capture_stage_trace(profile_tag, fn, args, kwargs)
    return stats, out


def bench_kineto(fn, kernel_names, num_tests=None, barrier=None, flush_l2=True):
    """W8A8-aligned pure-kernel timing: profiler CUDA events + 8GB L2 flush."""
    n = num_tests or BENCH_ITERS
    assert isinstance(kernel_names, (str, tuple))
    is_tuple = isinstance(kernel_names, tuple)
    names = (kernel_names,) if isinstance(kernel_names, str) else kernel_names
    flush_size = int(8e9 // 4)
    fn()
    schedule = torch.profiler.schedule(wait=0, warmup=1, active=1, repeat=1)
    with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CUDA],
            schedule=schedule, acc_events=True) as profiler:
        for _ in range(2):
            for _ in range(n):
                if flush_l2:
                    torch.empty(flush_size, dtype=torch.int, device="cuda").zero_()
                if barrier is not None:
                    if hasattr(torch.cuda, "_sleep"):
                        torch.cuda._sleep(int(2e7))
                    barrier()
                fn()
            torch.cuda.synchronize()
            profiler.step()
    lines = profiler.key_averages().table(
        sort_by="cuda_time_total", max_name_column_width=100).split("\n")
    units = {"ms": 1e3, "us": 1e6}
    out = []
    for name in names:
        total, count = 0.0, 0
        for line in lines:
            if name in line:
                parts = line.split()
                t_str, n_str = parts[-2], parts[-1]
                for unit, scale in units.items():
                    if unit in t_str:
                        total += float(t_str.replace(unit, "")) / scale * int(n_str)
                        count += int(n_str)
                        break
        out.append(total / count if count else 0.0)
    return tuple(out) if is_tuple else out[0]


def _dump_compare(rank, combine_ref, combined_x):
    """Aligned with the mega-moe test's _dump_compare: stats + allclose."""
    if combined_x.numel() == 0:
        assert combine_ref.shape == combined_x.shape
        print(f"[rank {rank}] no local output rows, participated in EP", flush=True)
        return True, 0.0
    ref_f, fus_f = combine_ref.float(), combined_x.float()
    abs_diff = (ref_f - fus_f).abs()
    rel_diff = abs_diff / (ref_f.abs() + 1e-6)
    print(f"\n{'=' * 70}")
    print(f"[rank {rank}] === compare: combine_ref (DeepEP+HIPC) vs y (fused W4A8) ===")
    print(f"  ref: min={ref_f.min().item():.6f} max={ref_f.max().item():.6f} "
          f"mean={ref_f.mean().item():.6f}")
    print(f"  fus: min={fus_f.min().item():.6f} max={fus_f.max().item():.6f} "
          f"mean={fus_f.mean().item():.6f}")
    print(f"  abs_diff: max={abs_diff.max().item():.6f} mean={abs_diff.mean().item():.6f}")
    print(f"  rel_diff: max={rel_diff.max().item():.6f} mean={rel_diff.mean().item():.6f}")
    for atol in (1e-3, 1e-2, 1e-1, 0.5, 1.0):
        n_pass = int((abs_diff <= atol).sum().item())
        print(f"  atol={atol:.0e}: {n_pass}/{abs_diff.numel()} "
              f"({100.0 * n_pass / abs_diff.numel():.2f}%)")
    print(f"  NaN: ref={int(torch.isnan(ref_f).sum())} fus={int(torch.isnan(fus_f).sum())} "
          f"| Inf: ref={int(torch.isinf(ref_f).sum())} fus={int(torch.isinf(fus_f).sum())}")
    print(f"  zero rows: ref={int((ref_f.abs().sum(1) == 0).sum())} "
          f"fus={int((fus_f.abs().sum(1) == 0).sum())}")
    close = torch.isclose(ref_f, fus_f, atol=ATOL, rtol=RTOL)
    print(f"  mismatch_el={int((~close).sum())}/{close.numel()}")
    passed = bool(close.all().item())
    print(f"  allclose(atol={ATOL}, rtol={RTOL}) = {passed}")
    print(f"{'=' * 70}\n")
    return passed, float(abs_diff.max().item())


def _emit_case_result(row: dict) -> None:
    """Rank-0 writes one case JSON for the parent sweep (aligned with reference)."""
    path = os.environ.get("W4A8_RESULT_FILE")
    if not path:
        return
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(row, f)
    os.replace(tmp, path)


# ---------------------------------------------------------------------------
# Per-rank driver
# ---------------------------------------------------------------------------
def ep_per_rank(local_rank, num_ranks, num_experts, top_k, tokens, hidden_size,
                intermediate_size, async_mode, rank_offset=0, combine_dtype=None):
    local_device = local_rank
    rank = rank_offset + local_rank
    os.environ.setdefault("MASTER_ADDR", "localhost")
    os.environ.setdefault("MASTER_PORT", "29511")
    torch.cuda.set_device(local_device)
    dist.init_process_group("nccl", rank=rank, world_size=num_ranks)
    group = dist.group.WORLD

    tokens_active = tokens // num_ranks
    active_ranks = int(os.environ.get("W4A8_ACTIVE_RANKS", num_ranks))
    capacity = int(os.environ.get("W4A8_SYMM_CAPACITY", tokens_active))
    if not 1 <= active_ranks <= num_ranks or capacity < tokens_active:
        raise ValueError("Invalid W4A8_ACTIVE_RANKS or W4A8_SYMM_CAPACITY")
    if active_ranks < num_ranks and tokens_active >= NORMAL_MODE_TOKEN_THRESHOLD:
        raise ValueError("Partial input ranks are supported for LL decode only")
    tokens_local = tokens_active if rank < active_ranks else 0
    num_local_experts = num_experts // num_ranks
    device = torch.cuda.current_device()
    if STAGE_TIMING:
        # A mixed-stage launch would still satisfy rank_barrier but measure
        # different work on different ranks; refuse it instead.
        _stage_t = torch.tensor([UT_STAGE], device=device, dtype=torch.int32)
        _stage_all = [torch.zeros_like(_stage_t) for _ in range(num_ranks)]
        dist.all_gather(_stage_all, _stage_t)
        assert all(int(x.item()) == UT_STAGE for x in _stage_all), (
            f"rank {rank}: W4A8_UT_STAGE mismatch across ranks: "
            f"{[int(x.item()) for x in _stage_all]}")
    peer_mem = (
        os.environ.get("DG_MEGA_PEER_MEMORY")
        or os.environ.get("MEGAMOE_HCU_PEER_MEMORY")
        or "ipc"
    )
    print(f"[rank {rank}] W4A8 EP local_dev={local_device} peer_mem={peer_mem} "
          f"tokens_local={tokens_local} experts={num_experts} capacity={capacity} "
          f"local_e={num_local_experts} H={hidden_size} IH={intermediate_size} "
          f"topk={top_k} check={int(CHECK_RST)} clamp={ACTIVATION_CLAMP} "
          f"fast_math={FAST_MATH} golden_act="
          f"{'lightop' if _use_lightop_golden_act() else 'torch'}", flush=True)

    # --- aligned input generation (same RNG order as mega-moe reference) ---
    torch.manual_seed(rank + 1 + SEED_OFFSET)
    torch.cuda.manual_seed(rank + 1 + SEED_OFFSET)
    x_bf16 = torch.rand(tokens_local, hidden_size, device=device, dtype=torch.bfloat16)
    score_logits = torch.rand(
        tokens_local, num_experts, device=device, dtype=torch.float32)
    routing_logits = None
    if HOT_RANKS:
        if (len(set(HOT_RANKS)) != len(HOT_RANKS)
                or not all(0 <= r < num_ranks for r in HOT_RANKS)
                or len(HOT_RANKS) >= num_ranks
                or ZERO_TOKEN_RANK >= 0 or BALANCED_TOPK
                or not 1.5 <= HOT_RATIO <= 2.0):
            raise ValueError("invalid DG_TEST_HOT_RANKS / DG_TEST_HOT_RATIO configuration")
        # Gumbel top-k samples experts without replacement. A log-weight
        # bias gives selected destination ranks approximately HOT_RATIO times
        # the ordinary rank load; adding a bias to uniform scores would
        # instead send almost every routing item to the hot ranks.
        routing_logits = -torch.log(-torch.log(score_logits.clamp(1e-6, 1.0 - 1e-6)))
        for hot_rank in HOT_RANKS:
            begin = hot_rank * num_local_experts
            routing_logits[:, begin:begin + num_local_experts] += math.log(HOT_RATIO)
    if ZERO_TOKEN_RANK >= 0:
        if ZERO_TOKEN_RANK >= num_ranks:
            raise RuntimeError(
                f"DG_TEST_ZERO_TOKEN_RANK={ZERO_TOKEN_RANK} >= num_ranks={num_ranks}")
        begin = ZERO_TOKEN_RANK * num_local_experts
        end = begin + num_local_experts
        score_logits[:, begin:end] = -torch.inf
        if rank == 0:
            print(f"[test] zero-token rank={ZERO_TOKEN_RANK}, "
                  f"global experts=[{begin}, {end})", flush=True)
    score = torch.softmax(score_logits, dim=-1)
    topk_weights, topk_ids = torch.topk(score, top_k)
    if routing_logits is not None:
        # Change only routing/load. Using Gumbel scores as combine weights
        # would also amplify output magnitudes and test a different numeric
        # distribution than the ordinary dense regression.
        topk_ids = torch.topk(routing_logits, top_k).indices
    del routing_logits
    if BALANCED_TOPK:
        # Keep the RNG calls above so x/weights are bit-identical to the
        # random-routing run; only the routing table is replaced.
        route = (rank * tokens_local * top_k
                 + torch.arange(tokens_local * top_k, device=device,
                                dtype=torch.int64))
        topk_ids = (route.view(tokens_local, top_k) % num_experts).contiguous()
        topk_weights = torch.full(
            (tokens_local, top_k), 1.0 / top_k, device=device,
            dtype=torch.float32,
        )
        expected_per_expert = active_ranks * tokens_active * top_k // num_experts
        print(f"[rank {rank}] balanced topk: {expected_per_expert} items/expert, "
              f"{expected_per_expert * num_local_experts} rows/rank", flush=True)
    topk_ids = topk_ids.to(torch.int64).contiguous()
    topk_weights = topk_weights.to(torch.float32).contiguous()

    if HOT_RANKS or ZERO_TOKEN_RANK >= 0 or os.environ.get("DG_TEST_PRINT_EXPERT_LOAD", "0") == "1":
        expert_tokens = torch.bincount(
            topk_ids.reshape(-1), minlength=num_experts,
        ).to(torch.int64)
        dist.all_reduce(expert_tokens, op=dist.ReduceOp.SUM)
        assert expert_tokens.sum().item() == active_ranks * tokens_active * top_k
        per_rank_expert = expert_tokens.view(num_ranks, num_local_experts)
        if HOT_RANKS:
            loads = per_rank_expert.sum(dim=1).cpu().tolist()
            ordinary = [loads[r] for r in range(num_ranks)
                        if r not in HOT_RANKS and r != ZERO_TOKEN_RANK]
            ordinary_mean = sum(ordinary) / len(ordinary)
            ratios = {r: loads[r] / ordinary_mean for r in HOT_RANKS}
            if rank == 0:
                print(f"[hot-load] target={HOT_RATIO} ordinary_mean={ordinary_mean:.3f} "
                      f"measured_ratios={ratios}", flush=True)
            if not all(1.5 <= ratio <= 2.0 for ratio in ratios.values()):
                raise AssertionError(f"hot destination load outside [1.5, 2.0]: {ratios}")
        if rank == 0:
            print("[expert-load] tokens per destination rank / local expert:",
                  flush=True)
            for r in range(num_ranks):
                row = per_rank_expert[r].cpu().tolist()
                print(f"[expert-load] rank={r:2d} sum={sum(row):5d} experts={row}",
                      flush=True)
        if ZERO_TOKEN_RANK >= 0:
            zero_sum = int(per_rank_expert[ZERO_TOKEN_RANK].sum().item())
            if zero_sum != 0:
                raise RuntimeError(
                    f"DG_TEST_ZERO_TOKEN_RANK={ZERO_TOKEN_RANK} got "
                    f"{zero_sum} tokens, expected 0")
            if rank == 0:
                print(f"[expert-load] confirmed zero-token rank="
                      f"{ZERO_TOKEN_RANK}, sum=0", flush=True)

    del score
    torch.cuda.empty_cache()

    w13_u4 = torch.randint(
        0, 15, (num_local_experts, 2 * intermediate_size, hidden_size),
        device=device, dtype=torch.int8,
    )
    w2_u4 = torch.randint(
        0, 15, (num_local_experts, hidden_size, intermediate_size),
        device=device, dtype=torch.int8,
    )
    w13_scale = torch.rand(num_local_experts, 2 * intermediate_size,
                           device=device, dtype=torch.float32).mul_(0.02).add_(0.001)
    w2_scale = torch.rand(num_local_experts, hidden_size,
                          device=device, dtype=torch.float32).mul_(0.02).add_(0.001)

    # --- fused weights: tile256 gate/up + HIPC N32 pack (deepgemm.mega) ---
    l1_fused, l2_fused = megamoe.transform_w4a8_weights_for_mega_moe(
        (w13_u4, w13_scale), (w2_u4, w2_scale),
    )

    # --- golden weights: plain gate/up layout, HIPC scale /16 prepared later ---
    w13_packed = pack_w4a8_hipc_n32(w13_u4)
    w2_packed = pack_w4a8_hipc_n32(w2_u4)
    del w13_u4, w2_u4
    torch.cuda.empty_cache()
    if UT_DUMP_DIR and rank == 0:
        _UT_FUSED.update(l1_w=l1_fused[0], l1_sf=l1_fused[1],
                         l2_w=l2_fused[0], l2_sf=l2_fused[1])
    print(f"[rank {rank}] packed golden L1={tuple(w13_packed.shape)} "
          f"L2={tuple(w2_packed.shape)} fused L1={tuple(l1_fused[0].shape)}",
          flush=True)

    warmup, iters = BENCH_WARMUP, BENCH_ITERS
    # Diagnostic knobs: bisect golden vs fused iteration counts independently.
    golden_warmup = int(os.environ.get("GOLDEN_WARMUP", str(warmup)))
    golden_iters = int(os.environ.get("GOLDEN_ITERS", str(iters)))
    fused_warmup = int(os.environ.get("FUSED_WARMUP", str(warmup)))
    fused_iters = int(os.environ.get("FUSED_ITERS", str(iters)))
    barrier_fn = dist.barrier if BENCH_ITER_BARRIER else None
    t_ref, combine_ref, gold_tag = None, None, "none"
    fused_use_graph = (
        BENCH_FUSED_CUDAGRAPH if BENCH_FUSED_CUDAGRAPH is not None
        else (BENCH_REF_CUDAGRAPH_NORMAL if tokens_local >= NORMAL_MODE_TOKEN_THRESHOLD
              else BENCH_REF_CUDAGRAPH_LL)
    )

    # Diagnostic: allocate the fused SymmBuffer before the DeepEP golden, so
    # the fused path does not reuse memory freed by buffer.destroy().
    sym_buf_pre = None
    if os.environ.get("DG_PREALLOC_SYMM", "0") == "1":
        sym_buf_pre = megamoe.get_symm_buffer_for_w4a8_mega_moe(
            group, num_experts, capacity, top_k, hidden_size,
            intermediate_size, combine_dtype=combine_dtype,
        )
        print(f"[rank {rank}] preallocated SymmBuffer before golden", flush=True)

    # --- 1. Golden (CHECK_RST=0 -> timing only, like the reference test) ---
    if CHECK_RST:
        if tokens_local >= NORMAL_MODE_TOKEN_THRESHOLD:
            gold_tag = "normal+contiguous"
            nvl_bytes = (
                DEEPEP_BUFFER_BYTES
                if _DEEPEP_BUFFER_BYTES_ENV
                else (int(4.0e9) if num_ranks >= 32 else DEEPEP_BUFFER_BYTES)
            )
            buffer = deep_ep.Buffer(
                group, num_nvl_bytes=nvl_bytes, num_rdma_bytes=0,
                low_latency_mode=False,
                num_qps_per_rank=FRAMEWORK_DEEPEP_QPS,
                explicitly_destroy=True,
            )
            golden_args = (
                num_ranks, num_experts, tokens_local, x_bf16,
                topk_ids, topk_weights, w13_packed,
                _as_hipc_w_scale_div16(w13_scale), w2_packed,
                _as_hipc_w_scale_div16(w2_scale),
                async_mode, buffer, rank, {},
            )
            t_ref, combine_ref = bench_gpu(
                normal_per_rank_w4a8, *golden_args,
                warmup=golden_warmup, iters=golden_iters, barrier_fn=barrier_fn,
                use_graph=BENCH_REF_CUDAGRAPH_NORMAL, profile_tag="GOLDEN",
            )
        else:
            gold_tag = "ll+masked"
            hint = deep_ep.Buffer.get_low_latency_rdma_size_hint
            layout = (DG_DEEPEP_LL_CAP, hidden_size, num_ranks, num_experts)
            # The default-topk hint also covers clean_low_latency_buffer.
            num_rdma_bytes = max(
                hint(*layout, num_topk=top_k), hint(*layout),
            )
            print(f"[rank {rank}] DeepEP LL rdma={num_rdma_bytes / 1024 ** 3:.4f} GB "
                  f"(cap={DG_DEEPEP_LL_CAP})", flush=True)
            buffer = deep_ep.Buffer(
                group, num_rdma_bytes=num_rdma_bytes, low_latency_mode=True,
                num_qps_per_rank=num_local_experts, explicitly_destroy=True,
            )
            # DeepEP LL requires positive T. A masked row sends no routes and
            # lets empty sources compute remote experts in the reference only.
            ref_x, ref_ids, ref_w = x_bf16, topk_ids, topk_weights
            if tokens_local == 0:
                ref_x = x_bf16.new_zeros((1, hidden_size))
                ref_ids = topk_ids.new_full((1, top_k), -1)
                ref_w = topk_weights.new_zeros((1, top_k))
            golden_args = (
                num_ranks, num_experts, ref_x.size(0), ref_x,
                ref_ids, ref_w, w13_packed,
                _as_hipc_w_scale_div16(w13_scale), w2_packed,
                _as_hipc_w_scale_div16(w2_scale), async_mode, buffer, rank,
            )
            buffer.clean_low_latency_buffer(DG_DEEPEP_LL_CAP, hidden_size, num_experts)
            torch.cuda.synchronize()
            dist.barrier()
            t_ref, combine_ref = bench_gpu(
                low_latency_per_rank_w4a8, *golden_args,
                warmup=golden_warmup, iters=golden_iters, barrier_fn=barrier_fn,
                use_graph=BENCH_REF_CUDAGRAPH_LL, profile_tag="GOLDEN",
            )
            combine_ref = combine_ref[:tokens_local]
        buffer.destroy()
        torch.cuda.empty_cache()
        dist.barrier()
        if os.environ.get("DG_GOLDEN_SETTLE", "0") == "1":
            torch.cuda.synchronize()
            time.sleep(float(os.environ.get("DG_GOLDEN_SETTLE_SLEEP", "2")))
            dist.barrier()
            print(f"[rank {rank}] golden settle done", flush=True)
        print(f"[rank {rank}] golden {gold_tag} {t_ref} ms", flush=True)
    else:
        print(f"[rank {rank}] CHECK_RST=0: skip DeepEP+HIPC golden, fused timing only",
              flush=True)

    # --- 2. Fused W4A8 ---
    sym_buf = sym_buf_pre
    if sym_buf is None:
        sym_buf = megamoe.get_symm_buffer_for_w4a8_mega_moe(
            group, num_experts, capacity, top_k, hidden_size,
            intermediate_size, combine_dtype=combine_dtype,
        )
    with hang_watchdog(sym_buf, rank, num_ranks, num_experts,
                       sym_buf.num_max_tokens_per_rank, top_k):
        y = torch.zeros(tokens_local, hidden_size, device=device, dtype=torch.bfloat16)
        fused_args = (x_bf16, topk_ids, topk_weights, l1_fused, l2_fused, y, sym_buf)
        print(f"[rank {rank}] fused enter", flush=True)
        t_mega, y = bench_gpu(
            fused_mega_moe_w4a8_per_rank, *fused_args,
            warmup=fused_warmup, iters=fused_iters, barrier_fn=barrier_fn,
            use_graph=fused_use_graph, profile_tag="MEGAMOE_FUSED",
        )
        print(f"[rank {rank}] fused return", flush=True)
        torch.cuda.synchronize()
        dist.barrier()
        fused_ms = float(t_mega["median"])
        print(f"[rank {rank}] fused W4A8 {t_mega} ms", flush=True)

        if STAGE_TIMING:
            torch.cuda.synchronize()
            _spans = [s.elapsed_time(e) for s, e in _STAGE_KERNEL_SPANS]
            _tail = (_spans[-BENCH_ITERS:]
                     if len(_spans) >= BENCH_ITERS else _spans)
            _med = sorted(_tail)[len(_tail) // 2] if _tail else float("nan")
            _t = torch.tensor([_med], device=device, dtype=torch.float64)
            _all = [torch.zeros_like(_t) for _ in range(num_ranks)]
            dist.all_gather(_all, _t)
            _vals = [float(x.item()) for x in _all]
            print(f"[STAGE] rank={rank} stage={UT_STAGE} fused_ms={fused_ms:.3f} "
                  f"kernel_ms_med={_med:.3f} "
                  f"all_ranks={[round(v, 3) for v in _vals]} "
                  f"spread={max(_vals) - min(_vals):.3f}", flush=True)

        if BENCH_KINETO:
            try:
                t_kernel, t_pre = bench_kineto(
                    lambda: fused_mega_moe_w4a8_per_rank(*fused_args),
                    ("mega_moe_w4a8_kernel", "mega_moe_preprocess_int8"),
                    num_tests=iters,
                    barrier=dist.barrier if BENCH_ITER_BARRIER else None,
                )
                print(f"[rank {rank}] kineto: mega_kernel={t_kernel * 1e3:.3f}ms "
                      f"preprocess={t_pre * 1e3:.3f}ms", flush=True)
            except Exception as exc:
                print(f"[rank {rank}] bench_kineto unavailable ({exc})", flush=True)

        # --- 3. Compare / summary ---
        finite = bool(torch.isfinite(y.float()).all().item()) if y.numel() else True
        if CHECK_RST:
            passed, max_abs = _dump_compare(rank, combine_ref, y)
            passed = passed and finite
            flag = torch.tensor([1 if passed else 0], device=device, dtype=torch.int32)
            dist.all_reduce(flag, op=dist.ReduceOp.MIN)
            all_pass = int(flag.item()) == 1
            golden_ms = float(t_ref["median"])
            speedup = golden_ms / fused_ms if fused_ms > 0 else 0.0
        else:
            passed, max_abs = True, 0.0
            golden_ms, speedup = None, None
            bounds = (f"min={y.min().item():.6f} max={y.max().item():.6f}"
                      if y.numel() else "empty")
            print(f"[rank {rank}] y {bounds} finite={finite}", flush=True)
            flag = torch.tensor([1 if finite else 0], device=device, dtype=torch.int32)
            dist.all_reduce(flag, op=dist.ReduceOp.MIN)
            all_pass = int(flag.item()) == 1

        # W8A8-aligned extra correctness iterations with the same inputs.
        for ci in range(max(0, CORRECTNESS_ITERS - 1)):
            y_ci = fused_mega_moe_w4a8_per_rank(*fused_args)
            torch.cuda.synchronize()
            ci_ok = bool(torch.isfinite(y_ci.float()).all().item())
            if combine_ref is not None:
                ci_ok = ci_ok and bool(torch.isclose(
                    combine_ref.float(), y_ci.float(), atol=ATOL, rtol=RTOL,
                ).all().item())
            print(f"[rank {rank}] correctness iter {ci + 2}/{CORRECTNESS_ITERS}: "
                  f"{'PASS' if ci_ok else 'FAIL'}", flush=True)
            all_pass = all_pass and ci_ok

        _write_merged_trace()

        if DUMP_DIR:
            os.makedirs(DUMP_DIR, exist_ok=True)
            torch.save(
                {"rank": rank, "y": y.detach().cpu(), "x": x_bf16.detach().cpu(),
                 "topk_idx": topk_ids.detach().cpu(),
                 "topk_weights": topk_weights.detach().cpu(),
                 "tokens_local": tokens_local},
                os.path.join(DUMP_DIR, f"w4a8_rank{rank}.pt"),
            )
            print(f"[rank {rank}] dumped -> {DUMP_DIR}", flush=True)

        if local_device == 0:
            tag = "[RESULT]" if rank == 0 else f"[RESULT rank={rank}]"
            print(
                f"{tag} local_tokens={tokens_local} gold={gold_tag} "
                f"pass={int(all_pass)} check={int(CHECK_RST)} "
                f"golden_ms={'' if golden_ms is None else round(golden_ms, 3)} "
                f"fused_ms={fused_ms:.3f} "
                f"speedup={'' if speedup is None else round(speedup, 2)} "
                f"max_abs={max_abs:.6f}",
                flush=True,
            )
            _emit_case_result({
                "local_tokens": tokens_local, "gold": gold_tag,
                "activation_clamp": ACTIVATION_CLAMP, "fast_math": FAST_MATH,
                "golden_activation": "lightop" if _use_lightop_golden_act() else "torch",
                "pass": int(all_pass), "check": int(CHECK_RST),
                "golden_ms": "" if golden_ms is None else golden_ms,
                "fused_ms": fused_ms,
                "speedup": "" if speedup is None else speedup,
                "max_abs": max_abs,
                "error": "" if all_pass else "allclose mismatch / non-finite",
            })

    sym_buf.destroy()
    dist.barrier()
    dist.destroy_process_group()
    assert all_pass, (
        f"rank {rank}: W4A8 MegaMoE mismatch vs DeepEP+HIPC golden "
        f"(atol={ATOL}, rtol={RTOL})"
    )
    print(f"test rank {rank} PASS", flush=True)


# ---------------------------------------------------------------------------
# CLI / token modes / CSV (aligned with the mega-moe reference test)
# ---------------------------------------------------------------------------
def _resolve_multinode_plan(num_ranks: int):
    """Resolve multi-node supernode launch parameters (aligned with test_mega_moe_fp8.py)."""
    nnodes = int(os.environ.get("DG_MEGA_NNODES", "1"))
    node_rank = int(os.environ.get("DG_MEGA_NODE_RANK", "0"))
    if nnodes < 1:
        raise SystemExit(f"DG_MEGA_NNODES must be >= 1, got {nnodes}")
    if not (0 <= node_rank < nnodes):
        raise SystemExit(
            f"DG_MEGA_NODE_RANK={node_rank} must be in [0, {nnodes})"
        )
    if num_ranks % nnodes != 0:
        raise SystemExit(
            f"num_ranks={num_ranks} must be divisible by DG_MEGA_NNODES={nnodes}"
        )
    local_nproc = num_ranks // nnodes
    rank_offset = node_rank * local_nproc
    return nnodes, node_rank, local_nproc, rank_offset


def _resolve_shape_config(num_ranks: int):
    """Resolve (H, IH, top_k, num_experts) from DG_TEST_SHAPE or W4A8_*/DG_* envs."""
    shape_env = os.environ.get("DG_TEST_SHAPE", "").strip()
    if shape_env:
        parts = [int(v.strip()) for v in shape_env.split(",")]
        if len(parts) != 4:
            raise SystemExit(
                f"DG_TEST_SHAPE must be 'hidden,ih,topk,num_experts', got {shape_env!r}"
            )
        hidden_size, intermediate_size, top_k, num_experts = parts
        if num_experts <= 0 or num_experts % num_ranks != 0:
            raise SystemExit(
                f"DG_TEST_SHAPE num_experts={num_experts} must be positive and "
                f"divisible by num_ranks={num_ranks}"
            )
    else:
        hidden_size = int(os.environ.get("W4A8_H", "5120"))
        intermediate_size = int(os.environ.get("W4A8_IH", "2304"))
        local_experts = int(os.environ.get("DG_LOCAL_EXPERTS", "48"))
        top_k = int(os.environ.get("DG_NUM_TOPK", "6"))
        num_experts = num_ranks * local_experts
    if not (hidden_size >= 256 and hidden_size % 256 == 0
            and intermediate_size >= 256 and intermediate_size % 256 == 0
            and 1 <= top_k <= 32):
        raise SystemExit(
            f"W4A8 MegaMoE requires 256-aligned H/IH >= 256 and 1 <= topk <= 32, "
            f"got H={hidden_size}, IH={intermediate_size}, topk={top_k}"
        )
    return hidden_size, intermediate_size, top_k, num_experts


def test_w4a8_low_latency_ep(num_ranks: int, local_tokens: int = 64, combine_dtype=None):
    _, _, local_nproc, rank_offset = _resolve_multinode_plan(num_ranks)
    hidden_size, intermediate_size, top_k, num_experts = _resolve_shape_config(num_ranks)
    mp.spawn(
        ep_per_rank,
        args=(num_ranks, num_experts, top_k, num_ranks * local_tokens,
              hidden_size, intermediate_size, True, rank_offset, combine_dtype),
        nprocs=local_nproc, join=True,
    )


def _parse_token_list(text: str):
    out = []
    for part in str(text).split(","):
        part = part.strip()
        if not part:
            continue
        val = int(part)
        if val <= 0:
            raise SystemExit(f"token count must be > 0, got {val}")
        out.append(val)
    return out


def tokens_for_mode(mode: str, specific_tokens=None):
    if mode == "full":
        return [1 << n for n in range(0, 14)]
    if mode == "decode":
        return [1 << n for n in range(0, 10)]
    if mode == "prefill":
        return [1 << n for n in range(10, 14)]
    if mode == "default":
        return [64]
    if mode == "specific":
        if not specific_tokens:
            raise SystemExit("specific mode requires tokens (CLI or W4A8_LOCAL_TOKENS)")
        return list(specific_tokens)
    raise SystemExit(f"unknown token mode: {mode}")


def parse_run_plan():
    parser = argparse.ArgumentParser(description="W4A8 MegaMoE EP test")
    parser.add_argument("ranks", nargs="?", type=int, default=os.environ.get("W4A8_NUM_RANKS", "4"))
    parser.add_argument("mode_or_tokens", nargs="?", default="")
    parser.add_argument("tokens", nargs="?", default="")
    parser.add_argument("--combine-dtype", choices=("int8", "fp8", "bf16"),
                        help="W4A8 MLS prefill peer writeback format (default: fp8)")
    args = parser.parse_args()
    arg2 = args.mode_or_tokens
    env_mode = os.environ.get("W4A8_TOKEN_MODE", "").strip().lower()
    env_tokens = _parse_token_list(os.environ.get("W4A8_LOCAL_TOKENS", ""))
    if arg2:
        key = arg2.lower()
        if key in TOKEN_MODE_ALIASES:
            mode = TOKEN_MODE_ALIASES[key]
            specific = _parse_token_list(args.tokens) if args.tokens else env_tokens
        else:
            mode = "specific"
            specific = _parse_token_list(arg2)
            specific.extend(_parse_token_list(args.tokens))
    elif env_mode:
        if env_mode not in TOKEN_MODE_ALIASES:
            raise SystemExit(f"unknown W4A8_TOKEN_MODE={env_mode}")
        mode, specific = TOKEN_MODE_ALIASES[env_mode], env_tokens
    else:
        mode, specific = "default", [64]
    return args.ranks, mode, tokens_for_mode(mode, specific), args.combine_dtype


def _geomean(vals):
    pos = [v for v in vals if v > 0]
    return math.exp(sum(math.log(v) for v in pos) / len(pos)) if pos else 0.0


def run_token_mode(num_ranks: int, mode: str, cases, combine_dtype=None) -> str:
    nnodes, node_rank, local_nproc, rank_offset = _resolve_multinode_plan(num_ranks)
    hidden_size, intermediate_size, top_k, num_experts = _resolve_shape_config(num_ranks)
    os.makedirs(CSV_DIR, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    node_suffix = f"_node{node_rank}" if nnodes > 1 else ""
    csv_path = os.path.join(CSV_DIR, f"{mode}_{ts}{node_suffix}.csv")
    result_path = os.path.join(CSV_DIR, f".{mode}_{ts}{node_suffix}_case.json")
    fieldnames = ["kind", "mode", "local_tokens", "gold", "status",
                  "golden_ms", "fused_ms", "speedup", "max_abs", "error"]
    rows = []
    port_base = int(
        os.environ.get("W4A8_PORT_BASE")
        or os.environ.get("MASTER_PORT")
        or "29520"
    )
    print(f"W4A8 EP (deepgemm) ranks={num_ranks} (nnodes={nnodes} node_rank={node_rank} "
          f"local_nproc={local_nproc} rank_offset={rank_offset}) "
          f"shape=({hidden_size},{intermediate_size},k={top_k},E={num_experts},"
          f"epr={num_experts // num_ranks}) mode={mode} tokens={cases} "
          f"check={int(CHECK_RST)} master={os.environ.get('MASTER_ADDR', 'localhost')}:{port_base} "
          f"csv={csv_path} "
          f"HIP_VISIBLE_DEVICES={os.environ.get('HIP_VISIBLE_DEVICES', '<unset>')}",
          flush=True)
    for case_i, local_tokens in enumerate(cases):
        os.environ["MASTER_PORT"] = str(port_base + case_i)
        if os.path.exists(result_path):
            os.remove(result_path)
        os.environ["W4A8_RESULT_FILE"] = result_path
        print(f"\n######## mode={mode} local_tokens={local_tokens} ########", flush=True)
        status, err = "PASS", ""
        try:
            test_w4a8_low_latency_ep(num_ranks, local_tokens, combine_dtype)
        except Exception as exc:
            status = "FAIL"
            err = f"{type(exc).__name__}: {exc}".replace("\n", " ")[:2000]
            print(f"[mode {mode}] tokens={local_tokens} FAIL {err}", flush=True)
        row = dict(kind="case", mode=mode, local_tokens=local_tokens, gold="",
                   status=status, golden_ms="", fused_ms="", speedup="",
                   max_abs="", error=err)
        if os.path.exists(result_path):
            with open(result_path, encoding="utf-8") as f:
                saved = json.load(f)
            for k in ("gold", "golden_ms", "fused_ms", "speedup", "max_abs"):
                row[k] = saved.get(k, "")
            if int(saved.get("pass", 0)) != 1:
                row["status"] = "FAIL"
                row["error"] = row["error"] or saved.get("error", "allclose mismatch")
            elif int(saved.get("check", 1)) == 0:
                row["status"] = "SKIP"
                row["error"] = "CHECK_RST=0, timing only"
        elif status == "PASS":
            row["status"] = "FAIL"
            row["error"] = "missing RESULT json"
        rows.append(row)
        if row["status"] == "FAIL" and os.environ.get("W4A8_FAIL_FAST", "0") == "1":
            break
    if os.path.exists(result_path):
        os.remove(result_path)

    n_cases = len(rows)
    n_pass = sum(r["status"] == "PASS" for r in rows)
    n_skip = sum(r["status"] == "SKIP" for r in rows)
    n_ok = n_pass + n_skip
    speedups = []
    for r in rows:
        if r["status"] == "PASS":
            try:
                speedups.append(float(r["speedup"]))
            except (TypeError, ValueError):
                pass
    geo_sp = _geomean(speedups)
    mean_sp = sum(speedups) / len(speedups) if speedups else 0.0
    rows.append(dict(kind="summary", mode=mode, local_tokens="", gold="",
                     status=f"{n_ok}/{n_cases} OK", golden_ms="", fused_ms="",
                     speedup=geo_sp, max_abs="",
                     error=f"geomean_speedup={geo_sp:.4f} mean_speedup={mean_sp:.4f}"))
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"\n======== W4A8 {mode} summary ========", flush=True)
    for r in rows:
        if r["kind"] == "case":
            print(f"  tokens={r['local_tokens']:>6} gold={str(r['gold']):<18} "
                  f"status={r['status']:<6} fused_ms={r['fused_ms']} "
                  f"max_abs={r['max_abs']} {r['error']}", flush=True)
    print(f"cases {n_ok}/{n_cases} OK (check_skipped={n_skip}) "
          f"geomean_speedup={geo_sp:.2f}x", flush=True)
    print(f"csv saved: {csv_path}", flush=True)
    if n_ok != n_cases:
        raise SystemExit(1)
    return csv_path


if __name__ == "__main__":
    run_token_mode(*parse_run_plan())
    print("W4A8 EP test PASS", flush=True)
