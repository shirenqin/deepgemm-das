# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: MIT

"""Python interface for HCU MegaMoE (W8A8 FP8/INT8 + compatibility dispatch).

W8A8 (FP8/INT8) lives in this module. W4A8 and WFP4A8 have standalone entry
points in ``deepgemm.mega.w4a8`` and ``deepgemm.mega.wfp4a8``, while the
legacy unified functions in this module (``SymmBuffer``,
``get_symm_buffer_for_mega_moe``, ``transform_weights_for_mega_moe``,
``mega_moe_preprocess``, ``fp8_mega_moe``) remain fully backward-compatible
and forward ``mode="w4a8"`` / ``mode="wfp4a8"`` to those modules.
"""

import atexit as _atexit
import math
import os
from typing import Any, Optional, Tuple

import torch
import torch.distributed as dist

from ._common import (
    _C,
    _DEFAULT_LAUNCH_CONFIG,
    _MEGA_EXT_AVAILABLE,
    _MEGA_SUPPORTED_ARCHS,
    _PEER_MEMORY_ENV,
    _PEER_MEMORY_ENV_COMPAT,
    _PEER_MEMORY_FABRIC,
    _PEER_MEMORY_IPC,
    SymmBuffer,
    _align,
    _gather_tokens_all_ranks,
    _is_hip_backend,
    _mega_arch_supported,
    _pack_4bit_hipc_weights as _transform_w4a8_weights_for_mega_moe,
    _peer_memory_mode,
    _require_fabric_support,
    _require_mega_support,
    _validated_transport,
    tile256_gate_up,
)
from .w4a8 import (
    W4A8SymmBuffer,
    get_symm_buffer_for_w4a8_mega_moe,
    set_megamoe_w4a8_mls_max_tokens,
    transform_w4a8_weights_for_mega_moe,
    w4a8_gfx936_build_enabled,
    w4a8_gfx936_enabled_for_config,
    w4a8_hang_fix_enabled_for_config,
    w4a8_mega_moe,
    w4a8_mega_moe_preprocess,
    w4a8_mls_build_enabled,
    w4a8_mls_enabled_for_config,
)
from .wfp4a8 import (
    WFP4A8SymmBuffer,
    get_symm_buffer_for_wfp4a8_mega_moe,
    transform_wfp4a8_weights_for_mega_moe,
    wfp4a8_mega_moe,
    wfp4a8_mega_moe_preprocess,
)


# DG_MEGA_CFG_ALLGATHER=1: before each fused launch, all-gather the actual
# per-rank token counts so the kernel's per-expert density heuristic uses
# the true cross-rank total instead of the capacity upper bound.  Costs
# ~0.25-0.3 ms per call; opt-in, off by default.
_MEGA_CFG_ALLGATHER = os.environ.get("DG_MEGA_CFG_ALLGATHER", "0") == "1"


# ---------------------------------------------------------------------------
# Decode (phased) backend selection (W8A8).
# ---------------------------------------------------------------------------
# Compiled decode shapes: (num_topk, hidden, intermediate_hidden).  Exact
# (experts_per_rank, num_ranks) topologies use specialized decode kernels;
# every other compatible topology takes the generic <0,0> decode instance with
# runtime topology.  This mirrors LAUNCH_MEGA_MOE_DECODE in mega_moe.cu.
_DECODE_PHASED_SHAPES = frozenset({
    (8, 4096, 1536),   # step5 decode
    (6, 5120, 2304),   # V4.1 topk6 decode
    (3, 5120, 2304),   # dspark-mark topk3 decode
})
# Keep in sync with kMaxExpertsPerRank in csrc/megamoe/kernels/params.h.
# The decode kernel folds up to ceil(experts_per_rank / 64) experts per lane.
_DECODE_MAX_EXPERTS_PER_RANK = 256
_DECODE_PHASED_DEFAULT_THRESHOLD = 256
_DECODE_PHASED_DEFAULT_MAX_CAP = 256
_DECODE_PHASED_WARNED = set()
_WEIGHT_INTERLEAVE = os.getenv(
    "MEGAMOE_W8A8_WEIGHT_INTERLEAVE", os.getenv("MEGAMOE_W8A8_DECODE_INTERLEAVE", "0")
) == "1"
_DECODE_GROUPED = os.getenv("MEGAMOE_W8A8_DECODE_GROUPED", "1") != "0"
_DECODE_COMPACT_CARRIER = os.getenv("MEGAMOE_W8A8_DECODE_COMPACT_CARRIER") == "1"


def set_megamoe_w8a8_decode_opt_max_tokens(num_max_tokens_per_rank: Optional[int]) -> None:
    """Compatibility hook for loaders that supply capacity before packing.

    Automatic dispatch shares raw pair32 and uses the buffer capacity at
    launch. An allocation hint does not change weight encoding or dispatch.
    """


def decode_phased_threshold() -> int:
    """Inclusive per-rank buffer capacity limit for automatic phased decode."""
    try:
        threshold = int(os.environ.get(
            "MEGAMOE_W8A8_DECODE_OPT_THRESHOLD",
            str(_DECODE_PHASED_DEFAULT_THRESHOLD),
        ))
    except ValueError:
        return _DECODE_PHASED_DEFAULT_THRESHOLD
    return threshold if threshold >= 0 else _DECODE_PHASED_DEFAULT_THRESHOLD


def decode_phased_build_enabled(
    num_max_tokens_per_rank: Optional[int] = None,
    *,
    use_decode_phased: bool = False,
) -> bool:
    """Whether a buffer can reserve phased workspace in this build.

    Both automatic and forced phased operation require the full workspace.
    The capacity argument remains for compatibility with existing callers.
    """
    if not _C.get_mega_moe_hip_build_config().get("decode_phased", True):
        return False
    return use_decode_phased or os.getenv("MEGAMOE_W8A8_DECODE_OPT_ENABLE", "") in ("", "1")


def decode_phased_max_cap() -> int:
    try:
        return int(os.environ.get(
            "DG_MEGA_DECODE_MAX_CAP", str(_DECODE_PHASED_DEFAULT_MAX_CAP)))
    except ValueError:
        return _DECODE_PHASED_DEFAULT_MAX_CAP


def decode_enabled_for_config(
    num_experts: int,
    num_max_tokens_per_rank: int,
    num_topk: int,
    hidden: int,
    intermediate_hidden: int,
    num_ranks: int,
    *,
    use_decode_phased: bool = False,
) -> bool:
    """Whether this shape and topology can use a phased-capable buffer."""
    if not decode_phased_build_enabled(num_max_tokens_per_rank, use_decode_phased=use_decode_phased):
        return False
    if num_ranks <= 0 or num_experts % num_ranks != 0:
        return False
    experts_per_rank = num_experts // num_ranks
    # Ranks stay within one 64-lane warp.  Experts may exceed 64: the kernel
    # folds ceil(experts_per_rank/64) experts per lane, up to kMaxExpertsPerRank.
    if not (0 < num_ranks <= 64 and
            0 < experts_per_rank <= _DECODE_MAX_EXPERTS_PER_RANK):
        return False
    key = (int(num_topk), int(hidden), int(intermediate_hidden))
    return key in _DECODE_PHASED_SHAPES


def _warn_decode_capacity(num_max_tokens_per_rank: int) -> None:
    """Warn once when the capacity is above the advisory decode bound."""
    max_cap = decode_phased_max_cap()
    if num_max_tokens_per_rank <= max_cap:
        return
    key = int(num_max_tokens_per_rank)
    if key in _DECODE_PHASED_WARNED:
        return
    _DECODE_PHASED_WARNED.add(key)
    print(
        f"[megamoe][WARNING] MEGAMOE_W8A8_DECODE_OPT_ENABLE is enabled but "
        f"num_max_tokens_per_rank={num_max_tokens_per_rank} exceeds "
        f"DG_MEGA_DECODE_MAX_CAP={max_cap}: the decode phased kernel is tuned "
        f"for small token counts, so throughput may be lower than the unified "
        f"path at this capacity (set MEGAMOE_W8A8_DECODE_OPT_ENABLE=0 to use the "
        f"unified LL/HT flow or raise "
        f"DG_MEGA_DECODE_MAX_CAP to silence this warning).",
        flush=True,
    )


def _weight_shape_is_decode_capable(l1_weights, l2_weights) -> bool:
    """Shape-only verdict for the weight packer (it cannot see topk/ranks/cap).

    Derives (experts_per_rank, hidden, intermediate_hidden) from the weight
    tensors and checks the decode shape family.  Any topology in the family is
    acceptable because the launcher falls back to the generic <0,0> decode
    kernel when it does not match a specialized <experts_per_rank, ranks>.
    """
    if l1_weights.dim() != 3 or l2_weights.dim() != 3:
        return False
    experts, channels, hidden = l1_weights.shape
    if not 0 < experts <= _DECODE_MAX_EXPERTS_PER_RANK:
        return False
    return any(
        (channels, hidden) == (2 * ih, h) and l2_weights.shape == (experts, h, ih)
        for _, h, ih in _DECODE_PHASED_SHAPES
    )


# ---------------------------------------------------------------------------
# W8A8 SymmBuffer
# ---------------------------------------------------------------------------
class W8A8SymmBuffer(SymmBuffer):
    """Symmetric buffer for W8A8 (FP8/INT8) MegaMoE."""

    def __init__(
        self,
        group: dist.ProcessGroup,
        num_experts: int,
        num_max_tokens_per_rank: int,
        num_topk: int,
        hidden: int,
        intermediate_hidden: int,
        use_fp8_dispatch: bool = True,
        activation: str = "swiglu",
        cuda_graph_max_tokens_per_rank: Optional[int] = None,
        peer_memory_mode: Optional[str] = None,
        combine_dtype: Optional[str] = None,
    ):
        peer_memory_mode = _validated_transport("w8a8", peer_memory_mode)
        if combine_dtype is not None:
            raise ValueError("combine_dtype is only supported for W4A8 MLS or W4A8 gfx936 prefill")

        phased_capable = decode_enabled_for_config(
            num_experts=num_experts,
            num_max_tokens_per_rank=num_max_tokens_per_rank,
            num_topk=num_topk,
            hidden=hidden,
            intermediate_hidden=intermediate_hidden,
            num_ranks=group.size(),
            use_decode_phased=True,
        )
        is_decode = phased_capable and decode_phased_build_enabled()
        self._phased_layout = None
        self._phased_local = None
        if phased_capable and is_decode and os.getenv("MEGAMOE_W8A8_DECODE_OPT_ENABLE") == "1":
            _warn_decode_capacity(num_max_tokens_per_rank)

        self._init_common_attrs(
            mode="w8a8",
            quant_mode="fp8",
            group=group,
            num_experts=num_experts,
            num_max_tokens_per_rank=num_max_tokens_per_rank,
            num_topk=num_topk,
            hidden=hidden,
            intermediate_hidden=intermediate_hidden,
            cuda_graph_max_tokens_per_rank=cuda_graph_max_tokens_per_rank,
            decode=is_decode,
            combine_dtype=None,
        )

        layout_args = (
            group.size(),
            num_experts,
            num_max_tokens_per_rank,
            num_topk,
            hidden,
            intermediate_hidden,
            use_fp8_dispatch,
            activation,
        )
        ipc_bytes, local_bytes, slice_fn = _C.get_symm_buffer_size_for_mega_moe(*layout_args, self.decode)
        if phased_capable and not self.decode:
            # An explicit override can arrive after a unified-only buffer
            # was created. Peer mappings cannot grow, so reserve packet
            # slots now and defer the private non-ring pool until needed.
            ipc_bytes, size, views = _C.get_symm_buffer_size_for_mega_moe(*layout_args, True)
            self._phased_layout = (size, views)

        self._allocate_peer_memory(
            ipc_bytes=ipc_bytes,
            local_bytes=local_bytes,
            slice_fn=slice_fn,
            peer_memory_mode=peer_memory_mode,
        )
        self.l1_topk_weights = None
        self.l1_output = None
        self.l2_output = None

    @classmethod
    def _from_legacy_args(cls, bound: dict) -> "W8A8SymmBuffer":
        return cls(
            bound["group"],
            bound["num_experts"],
            bound["num_max_tokens_per_rank"],
            bound["num_topk"],
            bound["hidden"],
            bound["intermediate_hidden"],
            use_fp8_dispatch=bound.get("use_fp8_dispatch", True),
            activation=bound.get("activation", "swiglu"),
            cuda_graph_max_tokens_per_rank=bound.get("cuda_graph_max_tokens_per_rank"),
            peer_memory_mode=bound.get("peer_memory_mode"),
            combine_dtype=bound.get("combine_dtype"),
        )

    def clean_unified_buffer(self) -> None:
        """Optionally reset local queue metadata on a shared W8A8 buffer."""
        if self.mode != "w8a8" or not self.decode or self.local_buffer is None:
            raise RuntimeError("clean_unified_buffer requires a live shared W8A8 buffer")
        _C._clean_unified_buffer(
            self.local_buffer,
            self.group.size(),
            self.num_experts,
            self.num_max_tokens_per_rank,
            self.num_topk,
        )

    def _phased_override_buffer(self, rows: int) -> torch.Tensor:
        """Handle a per-call override on a buffer built with global decode off."""
        if self._phased_layout is None:
            raise ValueError("use_decode_phased=True requires a phased-capable W8A8 build and shape")
        if self._phased_local is None:
            size, views = self._phased_layout
            local = self.local_buffer.new_zeros((size,))
            self._phased_local = local, views(self.buffer, local)[3]
        local, topk_weights = self._phased_local
        # x, scales and indices live in the same IPC storage. Only topk
        # weights reside at a layout-dependent offset in the local pool.
        topk_weights[:rows].copy_(self.topk_weights[:rows])
        return local

    def destroy(self):
        super().destroy()
        self._phased_local = None


def get_symm_buffer_for_mega_moe(
    group: dist.ProcessGroup,
    num_experts: int,
    num_max_tokens_per_rank: int,
    num_topk: int,
    hidden: int,
    intermediate_hidden: int,
    use_fp8_dispatch: bool = True,
    activation: str = "swiglu",
    peer_memory_mode: Optional[str] = None,
    quant_mode: Optional[str] = None,
    combine_dtype: Optional[str] = None,
    **kwargs,
) -> SymmBuffer:
    """Allocate a SymmBuffer for MegaMoE (backward-compatible unified factory).

    For new callers targeting W4A8 or WFP4A8, prefer the dedicated factories
    ``get_symm_buffer_for_w4a8_mega_moe`` and
    ``get_symm_buffer_for_wfp4a8_mega_moe``.
    """
    if quant_mode is not None:
        if quant_mode not in ("w4a8", "wfp4a8", "fp8", "w8a8"):
            raise ValueError(f"unsupported quant_mode={quant_mode!r}")
        mapped = quant_mode if quant_mode in ("w4a8", "wfp4a8") else "w8a8"
        if "mode" in kwargs and kwargs["mode"] != mapped:
            raise ValueError(
                f"quant_mode={quant_mode!r} conflicts with mode={kwargs['mode']!r}"
            )
        kwargs["mode"] = mapped
    mode = kwargs.pop("mode", "w8a8")
    allowed_extra = {"cuda_graph_max_tokens_per_rank", "wfp4a8_decode", "_w4a8_hang_fix_slot"}
    unexpected = [k for k in kwargs if k not in allowed_extra]
    if unexpected:
        raise TypeError(
            f"get_symm_buffer_for_mega_moe() got an unexpected keyword argument {unexpected[0]!r}"
        )
    if mode == "w4a8":
        if kwargs.get("_w4a8_hang_fix_slot", False):
            aligned_max_tokens = ((int(num_max_tokens_per_rank) + 63) // 64) * 64
            return W4A8SymmBuffer(
                group,
                num_experts,
                aligned_max_tokens,
                num_topk,
                hidden,
                intermediate_hidden,
                cuda_graph_max_tokens_per_rank=kwargs.get("cuda_graph_max_tokens_per_rank"),
                peer_memory_mode=peer_memory_mode,
                combine_dtype=combine_dtype,
                _w4a8_hang_fix_slot=True,
            )
        return get_symm_buffer_for_w4a8_mega_moe(
            group,
            num_experts,
            num_max_tokens_per_rank,
            num_topk,
            hidden,
            intermediate_hidden,
            cuda_graph_max_tokens_per_rank=kwargs.get("cuda_graph_max_tokens_per_rank"),
            peer_memory_mode=peer_memory_mode,
            combine_dtype=combine_dtype,
        )
    if mode == "wfp4a8":
        return get_symm_buffer_for_wfp4a8_mega_moe(
            group,
            num_experts,
            num_max_tokens_per_rank,
            num_topk,
            hidden,
            intermediate_hidden,
            cuda_graph_max_tokens_per_rank=kwargs.get("cuda_graph_max_tokens_per_rank"),
            peer_memory_mode=peer_memory_mode,
            wfp4a8_decode=kwargs.get("wfp4a8_decode"),
            combine_dtype=combine_dtype,
        )
    if mode != "w8a8":
        raise ValueError(f"mode must be 'w8a8', 'w4a8', or 'wfp4a8', got {mode!r}")
    return W8A8SymmBuffer(
        group,
        num_experts,
        num_max_tokens_per_rank,
        num_topk,
        hidden,
        intermediate_hidden,
        use_fp8_dispatch=use_fp8_dispatch,
        activation=activation,
        cuda_graph_max_tokens_per_rank=kwargs.get("cuda_graph_max_tokens_per_rank"),
        peer_memory_mode=peer_memory_mode,
        combine_dtype=combine_dtype,
    )


# ---------------------------------------------------------------------------
# W8A8 weight quantization & packing
# ---------------------------------------------------------------------------
def transform_fp8_weights_for_mega_moe(
    l1_weights: torch.Tensor,  # [num_experts_per_rank, 2*ih, hidden] BF16
    l2_weights: torch.Tensor,  # [num_experts_per_rank, hidden, ih] BF16
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Channel-wise FP8 quantization for MegaMoE weights."""
    def quantize_channelwise(w: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        amax = w.abs().amax(dim=-1, keepdim=True).clamp(min=1e-10)
        scale = amax / 448.0
        w_fp8 = (w / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        return w_fp8, scale.squeeze(-1).contiguous()

    l1_weights = interleave_gate_up_weights(l1_weights)
    l1_w_fp8, l1_w_sf = quantize_channelwise(l1_weights)
    l2_w_fp8, l2_w_sf = quantize_channelwise(l2_weights)
    return l1_w_fp8, l1_w_sf, l2_w_fp8, l2_w_sf


def transform_int8_weights_for_mega_moe(
    l1_weights: torch.Tensor,  # [num_experts_per_rank, 2*ih, hidden] BF16
    l2_weights: torch.Tensor,  # [num_experts_per_rank, hidden, ih] BF16
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Channel-wise INT8 quantization for MegaMoE weights (W8A8-INT8)."""
    def quantize_channelwise(w: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        amax = w.abs().amax(dim=-1, keepdim=True).clamp(min=1e-10)
        scale = amax / 127.0
        w_int8 = torch.round(w / scale).clamp(-127.0, 127.0).to(torch.int8)
        return w_int8, scale.squeeze(-1).contiguous()

    l1_w_int8, l1_w_sf = quantize_channelwise(l1_weights)
    l2_w_int8, l2_w_sf = quantize_channelwise(l2_weights)
    return l1_w_int8, l1_w_sf, l2_w_int8, l2_w_sf


def interleave_gate_up_weights(
    l1_weights: torch.Tensor,  # [E, 2*ih, K]
    *,
    granularity: int = 8,
) -> torch.Tensor:
    """Interleave gate/up rows in the N (output) dimension."""
    E, N, K = l1_weights.shape
    assert N % 2 == 0, f"N must be even, got {N}"
    ih = N // 2
    assert ih % granularity == 0, f"intermediate_hidden must be divisible by {granularity}, got {ih}"
    gate = l1_weights[:, :ih, :].reshape(E, ih // granularity, granularity, K)
    up = l1_weights[:, ih:, :].reshape(E, ih // granularity, granularity, K)
    interleaved = torch.stack([gate, up], dim=2).reshape(E, N, K)
    return interleaved.contiguous()


def interleave_gate_up_scales(
    l1_scales: torch.Tensor,  # [E, 2*ih] FP32
    *,
    granularity: int = 8,
) -> torch.Tensor:
    """Interleave gate/up per-channel scales."""
    return interleave_gate_up_weights(l1_scales.unsqueeze(-1), granularity=granularity).squeeze(-1)


def transform_weights_for_mega_moe(
    l1_weights,
    l2_weights,
    mode: str = "w8a8",
    tile256: bool = True,
    *,
    l1_gate_up_same_lane: Optional[bool] = None,
    wfp4a8_prefill_cache: bool = False,
) -> Tuple:
    """Transform quantized weights into the MegaMoE kernel layout.

    For new callers targeting W4A8 or WFP4A8, prefer
    ``transform_w4a8_weights_for_mega_moe`` and
    ``transform_wfp4a8_weights_for_mega_moe``.
    """
    if mode == "w4a8":
        if l1_gate_up_same_lane:
            raise ValueError("same-lane gate/up is only supported for unified FP8 weights")
        return transform_w4a8_weights_for_mega_moe(l1_weights, l2_weights, tile256=tile256)
    if mode == "wfp4a8":
        if l1_gate_up_same_lane:
            raise ValueError("same-lane gate/up is only supported for unified FP8 weights")
        return transform_wfp4a8_weights_for_mega_moe(
            l1_weights, l2_weights, tile256=tile256,
            wfp4a8_prefill_cache=wfp4a8_prefill_cache,
        )
    if mode != "w8a8":
        raise ValueError(f"mode must be 'w8a8', 'w4a8', or 'wfp4a8', got {mode!r}")

    l1_sf = l2_sf = None
    if isinstance(l1_weights, tuple):
        l1_weights, l1_sf = l1_weights
    if isinstance(l2_weights, tuple):
        l2_weights, l2_sf = l2_weights

    is_int8 = l1_weights.dtype == torch.int8
    fp8_weights = l1_weights.dtype == torch.float8_e4m3fn and l2_weights.dtype == torch.float8_e4m3fn
    # INT8 pair32 and compressed FP8 layouts require phased on every call.
    force_decode = os.getenv("MEGAMOE_W8A8_DECODE_OPT_ENABLE") == "1"
    pair32_shape = _weight_shape_is_decode_capable(l1_weights, l2_weights)
    decode_pack = pair32_shape and force_decode and decode_phased_build_enabled()
    use_pair32 = (fp8_weights and pair32_shape) or (is_int8 and decode_pack)
    can_pack_same_lane = getattr(_C, "_can_pack_fp8_unified_same_lane", None)
    if fp8_weights and not decode_pack and can_pack_same_lane is not None:
        compiled_same_lane = can_pack_same_lane(l1_weights.size(1), l1_weights.size(2))
        if l1_gate_up_same_lane is not None and l1_gate_up_same_lane != compiled_same_lane:
            raise ValueError(
                f"FP8 unified L1 uses l1_gate_up_same_lane={compiled_same_lane} for this shape. "
                "Omit l1_gate_up_same_lane to use the compiled layout."
            )
        l1_gate_up_same_lane = compiled_same_lane
    elif l1_gate_up_same_lane is None:
        l1_gate_up_same_lane = False

    if l1_gate_up_same_lane:
        if not fp8_weights:
            raise ValueError("same-lane gate/up requires FP8 weights")
        if l1_weights.size(1) % 256 != 0 or l1_weights.size(2) % 64 != 0:
            raise ValueError("same-lane gate/up requires L1 compatible with 256-column LL tiles and K64 packing")

    if use_pair32:
        from deepgemm.group_gemm_weight_pack import pack_fp8_weight_pair32, pack_i8_weight_pair32
        if l1_sf is not None:
            l1_sf = l1_sf.contiguous()
        if l2_sf is not None:
            l2_sf = l2_sf.contiguous()
        encode = fp8_weights and decode_pack
        grouped = _try_grouped_decode(l1_weights, l2_weights) if encode else None
        if grouped is not None:
            compact = _DECODE_COMPACT_CARRIER and all(w.size(3) == 8 for w in grouped)
            for w in grouped:
                shape = (*w.shape[:-1], 12 if compact else 16)
                w.untyped_storage()._deepgemm_decode_payload = (w.numel(), shape)
            if l1_sf is None and l2_sf is None:
                return grouped
            return (grouped[0], l1_sf), (grouped[1], l2_sf)

        compact = _DECODE_COMPACT_CARRIER and encode
        interleave = fp8_weights and _WEIGHT_INTERLEAVE
        direct = fp8_weights and not compact and _can_pack_v41_raw(l1_weights, l2_weights)
        if direct:
            l1_packed = _C._pack_v41_pair32(l1_weights, interleave)
            l2_packed = _C._pack_v41_pair32(l2_weights, interleave)
        else:
            pack = pack_i8_weight_pair32 if is_int8 else pack_fp8_weight_pair32
            l1_packed = pack(l1_weights)
            l2_packed = pack(l2_weights)
            interleave = interleave and _can_interleave_decode(l1_packed, l2_packed)
        if compact:
            compact_l1, compact_l2 = _compact_pair32(l1_packed, l2_packed, interleave)
            if compact_l1 is not l1_packed:
                _store_compact_decode_payload(l1_packed, compact_l1)
                _store_compact_decode_payload(l2_packed, compact_l2)
                interleave = False
        if interleave:
            if not direct:
                l1_packed = _C._pack_interleaved_decode(l1_packed, False)
                l2_packed = _C._pack_interleaved_decode(l2_packed, False)
            for packed in (l1_packed, l2_packed):
                packed.untyped_storage()._deepgemm_decode_payload = (packed.numel(), tuple(packed.shape))
        if l1_sf is None and l2_sf is None:
            return l1_packed, l2_packed
        return (l1_packed, l1_sf), (l2_packed, l2_sf)

    # Legacy unified layouts use W6 and physically interleave gate/up.
    from deepgemm.m_group_gemm import pack_int8_weight_w6_ll as marlin_pack

    granularity = 16 if l1_gate_up_same_lane else 8
    l1_w6 = marlin_pack(interleave_gate_up_weights(l1_weights, granularity=granularity))
    if l1_gate_up_same_lane:
        l1_w6 = l1_w6.unsqueeze(-1)
    if l1_sf is not None:
        l1_sf = interleave_gate_up_scales(l1_sf, granularity=granularity)
    l2_w6 = marlin_pack(l2_weights.contiguous().clone())

    if l1_sf is None and l2_sf is None:
        return l1_w6, l2_w6
    return (l1_w6, l1_sf), (l2_w6, l2_sf)


def _can_pack_v41_raw(l1: torch.Tensor, l2: torch.Tensor) -> bool:
    return (
        hasattr(_C, "_pack_v41_pair32")
        and l1.shape[1:] == (4608, 5120) and l2.shape[1:] == (5120, 2304)
        and 0 < l1.size(0) == l2.size(0) <= _DECODE_MAX_EXPERTS_PER_RANK
        and all(w.is_cuda and w.is_contiguous() and w.data_ptr() % 16 == 0 for w in (l1, l2))
    )


def _try_grouped_decode(l1: torch.Tensor, l2: torch.Tensor):
    pack = getattr(_C, "_pack_grouped_decode", None)
    if not (_WEIGHT_INTERLEAVE and _DECODE_GROUPED and pack is not None
            and l1.device == l2.device and l1.dim() == l2.dim() and l1.dim() in (3, 7)
            and 0 < l1.size(0) == l2.size(0) <= _DECODE_MAX_EXPERTS_PER_RANK
            and all(w.dtype == torch.float8_e4m3fn and w.is_cuda and w.is_contiguous()
                    and w.data_ptr() % 16 == 0 for w in (l1, l2))):
        return None
    if l1.dim() == 3:
        if not _can_pack_v41_raw(l1, l2):
            return None
    elif not (_can_interleave_decode(l1, l2) and l1.size(3) == 2):
        return None

    def encode_pair(**options):
        first = pack(l1, **options)
        if first is None:
            return None
        second = pack(l2, **options)
        return None if second is None else (first, second)

    pair = encode_pair()
    if pair is None:
        pair = encode_pair(legacy=True)
    return pair


def _can_interleave_decode(l1: torch.Tensor, l2: torch.Tensor) -> bool:
    return (
        hasattr(_C, "_pack_interleaved_decode")
        and l1.dim() == l2.dim() == 7
        and l1.shape[0] == l2.shape[0] and 0 < l1.shape[0] <= _DECODE_MAX_EXPERTS_PER_RANK
        and l1.shape[1:3] == (80, 144) and l2.shape[1:3] == (36, 160)
        and l1.shape[3:] == l2.shape[3:]
        and l1.shape[3:] in ((2, 4, 16, 16), (4, 2, 16, 16))
    )


def _store_compact_decode_payload(carrier: torch.Tensor, packed: torch.Tensor) -> None:
    storage = carrier.untyped_storage()
    payload = carrier.view(-1)[:packed.numel()].view(packed.shape).detach()
    payload.view(torch.uint8).copy_(packed.view(torch.uint8))
    storage._deepgemm_decode_payload = (carrier.numel(), tuple(packed.shape))
    carrier._deepgemm_decode_payload_view = payload


def _decode_payload(weight: torch.Tensor) -> torch.Tensor:
    payload = getattr(weight, "_deepgemm_decode_payload_view", None)
    if payload is not None:
        return payload
    layout = getattr(weight.untyped_storage(), "_deepgemm_decode_payload", None)
    if layout is None:
        return weight
    original_numel, shape = layout
    if (weight.dtype != torch.float8_e4m3fn or not weight.is_contiguous() or weight.storage_offset() != 0):
        raise ValueError("Decode storage requires a contiguous FP8 alias at offset zero")
    if tuple(weight.shape) == shape:
        return weight
    if weight.numel() != original_numel:
        raise ValueError("Decode storage requires the full weight alias")
    payload = weight.view(-1)[:math.prod(shape)].view(shape).detach()
    weight._deepgemm_decode_payload_view = payload
    return payload


def compact_fp8_decode_weights(
    l1: torch.Tensor, l2: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Losslessly shrink a pair of FP8 phased-decode weights at model load."""
    original = l1, l2
    if _DECODE_COMPACT_CARRIER or _WEIGHT_INTERLEAVE:
        l1, l2 = _decode_payload(l1), _decode_payload(l2)
        compact_l1 = l1.ndim == 7 and l1.shape[-1] == 12
        compact_l2 = l2.ndim == 7 and l2.shape[-1] == 12
        if compact_l1 or compact_l2:
            if not (compact_l1 and compact_l2 and l1.shape[3:5] == l2.shape[3:5]):
                raise ValueError("Compact decode weights require matching L1 and L2 payloads")
            return l1, l2

    grouped_shapes = ((8, 1, 16, 16), (1, 8, 16, 16), (8, 2, 8, 16), (1, 16, 8, 16))
    grouped = tuple(w.dim() == 7 and w.shape[3:] in grouped_shapes
                    for w in (l1, l2))
    if any(grouped) and (not all(grouped) or l1.size(5) != l2.size(5)):
        raise ValueError("Grouped decode weights require matching L1 and L2 payloads")
    pair = (l1, l2) if all(grouped) else None
    if pair is None and l1.dim() == 7:
        pair = _try_grouped_decode(l1, l2)
    if pair is not None:
        if any(w.size(3) != 8 for w in pair):
            return original

        def shrink(w):
            return w.view(-1)[:w.numel() // 4 * 3].view(*w.shape[:-1], 12).clone()

        return shrink(pair[0]), shrink(pair[1])

    interleave = _can_interleave_decode(l1, l2) and (_WEIGHT_INTERLEAVE or l1.size(3) == 4)
    result = _compact_pair32(l1, l2, interleave)
    return original if result[0] is l1 else result


def _compact_pair32(l1: torch.Tensor, l2: torch.Tensor, interleave: bool):
    original = l1, l2
    pack = getattr(_C, "_pack_decode_palette", None)
    if pack is None or any(
        weight.dtype != torch.float8_e4m3fn
        or not weight.is_cuda
        or not weight.is_contiguous()
        or weight.dim() != 7
        or (not interleave and weight.shape[-4:] != (2, 4, 16, 16))
        or weight.numel() == 0
        for weight in (l1, l2)
    ):
        return original

    compact_l1 = _C._pack_interleaved_decode(l1, True) if interleave else pack(l1)
    if compact_l1.size(-1) == 16:
        return original
    compact_l2 = _C._pack_interleaved_decode(l2, True) if interleave else pack(l2)
    if compact_l2.size(-1) == 16:
        return original
    return compact_l1, compact_l2


# DG_MEGA_TOPK_STATS=<dir>: per-call topk send histogram capture.
_MEGA_TOPK_STATS_DIR = os.environ.get("DG_MEGA_TOPK_STATS", "")
_topk_stats_rows = []
_topk_stats_seq = 0
_TOPK_STATS_RANK = [0]


def _flush_topk_stats(sym_buffer: SymmBuffer) -> None:
    global _topk_stats_seq
    if not _topk_stats_rows:
        return
    os.makedirs(_MEGA_TOPK_STATS_DIR, exist_ok=True)
    path = os.path.join(
        _MEGA_TOPK_STATS_DIR,
        f"topk_rank{sym_buffer.group.rank()}_{_topk_stats_seq}.pt",
    )
    torch.save(
        [(n, ne, c.cpu().to(torch.int32)) for n, ne, c in _topk_stats_rows],
        path,
    )
    _topk_stats_rows.clear()
    _topk_stats_seq += 1


def _flush_topk_stats_at_exit() -> None:
    if _topk_stats_rows:
        os.makedirs(_MEGA_TOPK_STATS_DIR, exist_ok=True)
        path = os.path.join(
            _MEGA_TOPK_STATS_DIR,
            f"topk_rank{_TOPK_STATS_RANK[0]}_{_topk_stats_seq}.pt",
        )
        torch.save(
            [(n, ne, c.cpu().to(torch.int32)) for n, ne, c in _topk_stats_rows],
            path,
        )


if _MEGA_TOPK_STATS_DIR:
    _atexit.register(_flush_topk_stats_at_exit)


# Backward-compatible private helpers kept as thin wrappers over w4a8 / wfp4a8.
def _w4a8_mega_moe(
    y: torch.Tensor,
    l1_weights,
    l2_weights,
    sym_buffer: SymmBuffer,
    activation_clamp: float,
    fast_math: bool,
    is_int8: bool,
    l1_weights_sf: Optional[torch.Tensor],
    l2_weights_sf: Optional[torch.Tensor],
    num_experts: Optional[int],
    num_topk: Optional[int],
    combine_dtype: Optional[str] = None,
):
    if is_int8:
        raise ValueError(
            "mode='w4a8' consumes packed u4 weights; do not also pass is_int8=True"
        )
    w4a8_mega_moe(
        y,
        l1_weights,
        l2_weights,
        sym_buffer,
        activation_clamp=activation_clamp,
        fast_math=fast_math,
        l1_weights_sf=l1_weights_sf,
        l2_weights_sf=l2_weights_sf,
        num_experts=num_experts,
        num_topk=num_topk,
        combine_dtype=combine_dtype,
    )


def _wfp4a8_mega_moe(
    y: torch.Tensor,
    l1_weights,
    l2_weights,
    sym_buffer: SymmBuffer,
    activation_clamp: float,
    fast_math: bool,
    is_int8: bool,
    l1_weights_sf: Optional[torch.Tensor],
    l2_weights_sf: Optional[torch.Tensor],
    num_experts: Optional[int],
    num_topk: Optional[int],
    tokens_all_ranks: int = -1,
    tactic: Optional[Any] = None,
    x_bf16: Optional[torch.Tensor] = None,
    topk_idx: Optional[torch.Tensor] = None,
    topk_weights: Optional[torch.Tensor] = None,
):
    if is_int8:
        raise ValueError(
            "mode='wfp4a8' uses FP8 E4M3 activations with FP4 weights; do not pass is_int8=True"
        )
    wfp4a8_mega_moe(
        y,
        l1_weights,
        l2_weights,
        sym_buffer,
        activation_clamp=activation_clamp,
        fast_math=fast_math,
        l1_weights_sf=l1_weights_sf,
        l2_weights_sf=l2_weights_sf,
        num_experts=num_experts,
        num_topk=num_topk,
        tokens_all_ranks=tokens_all_ranks,
        tactic=tactic,
        x_bf16=x_bf16,
        topk_idx=topk_idx,
        topk_weights=topk_weights,
    )


def fp8_mega_moe(
    y: torch.Tensor,                    # [num_tokens, hidden] BF16 output
    l1_weights,                         # (packed, sf) tuple or bare packed tensor
    l2_weights,                         # (packed, sf) tuple or bare packed tensor
    sym_buffer: SymmBuffer,
    activation_clamp: float = 10.0,
    fast_math: bool = True,
    is_int8: bool = False,
    l1_weights_sf: Optional[torch.Tensor] = None,
    l2_weights_sf: Optional[torch.Tensor] = None,
    num_experts: Optional[int] = None,
    num_topk: Optional[int] = None,
    tokens_all_ranks: int = -1,
    mode: str = "w8a8",
    clamp_after_silu: bool = False,
    use_decode_phased: bool = False,
    *,
    tactic: Optional[Any] = None,
    combine_dtype: Optional[str] = None,
    x_bf16: Optional[torch.Tensor] = None,
    topk_idx: Optional[torch.Tensor] = None,
    topk_weights: Optional[torch.Tensor] = None,
):
    """Launch fused FP8/INT8 MegaMoE (with backward-compatible mode dispatch).

    For new callers targeting W4A8 or WFP4A8, prefer ``w4a8_mega_moe`` and
    ``wfp4a8_mega_moe``.
    """
    if use_decode_phased and mode != "w8a8":
        raise ValueError("use_decode_phased=True requires W8A8 pair32 weights")
    if clamp_after_silu and mode != "w8a8":
        raise ValueError("clamp_after_silu requires W8A8 FP8 pair32 decode")
    if combine_dtype is not None and mode != "w4a8":
        raise ValueError(
            "combine_dtype is only supported for W4A8 MLS prefill (mode='w4a8'), "
            f"got mode={mode!r}"
        )
    if (x_bf16 is not None or topk_idx is not None or topk_weights is not None) and mode != "wfp4a8":
        raise ValueError(
            "x_bf16/topk_idx/topk_weights fused preprocess is only supported for WFP4A8 decode "
            f"(mode='wfp4a8'), got mode={mode!r}"
        )
    if mode == "w4a8":
        _w4a8_mega_moe(
            y, l1_weights, l2_weights, sym_buffer,
            activation_clamp, fast_math,
            is_int8, l1_weights_sf, l2_weights_sf, num_experts, num_topk,
            combine_dtype=combine_dtype,
        )
        return
    if mode == "wfp4a8":
        _wfp4a8_mega_moe(
            y, l1_weights, l2_weights, sym_buffer,
            activation_clamp, fast_math,
            is_int8, l1_weights_sf, l2_weights_sf, num_experts, num_topk,
            tokens_all_ranks=tokens_all_ranks, tactic=tactic,
            x_bf16=x_bf16, topk_idx=topk_idx, topk_weights=topk_weights,
        )
        return
    if mode != "w8a8":
        raise ValueError(f"mode must be 'w8a8', 'w4a8', or 'wfp4a8', got {mode!r}")

    if isinstance(l1_weights, tuple):
        l1_weights, l1_weights_sf = l1_weights
    if isinstance(l2_weights, tuple):
        l2_weights, l2_weights_sf = l2_weights
    if _DECODE_COMPACT_CARRIER or _WEIGHT_INTERLEAVE:
        l1_weights = _decode_payload(l1_weights)
        l2_weights = _decode_payload(l2_weights)
    if num_experts is None:
        num_experts = sym_buffer.num_experts
    if num_topk is None:
        num_topk = sym_buffer.num_topk
    assert l1_weights_sf is not None and l2_weights_sf is not None, \
        "weight scales required: pass (w, sf) tuples or *_sf kwargs"
    decode_buffer = bool(getattr(sym_buffer, "decode", False))
    pair32_weights = l1_weights.dim() == l2_weights.dim() == 7
    local_buffer = sym_buffer.local_buffer
    if use_decode_phased:
        if not pair32_weights:
            raise ValueError("use_decode_phased=True requires pair32 weights")
        if not decode_buffer:
            local_buffer = sym_buffer._phased_override_buffer(y.size(0))
            decode_buffer = True
    elif not pair32_weights and decode_buffer and os.getenv("MEGAMOE_W8A8_DECODE_OPT_ENABLE") == "1":
        print("[megamoe] decode SymmBuffer with W6 weights uses unified LL/HT. "
              "Use transform_weights_for_mega_moe for pair32.", flush=True)
    if not use_decode_phased and tokens_all_ranks < 0 and _MEGA_CFG_ALLGATHER:
        tokens_all_ranks = _gather_tokens_all_ranks(
            sym_buffer, y.size(0))
    if _MEGA_TOPK_STATS_DIR:
        _TOPK_STATS_RANK[0] = sym_buffer.group.rank()
        idx = sym_buffer.topk_idx[: y.size(0)].reshape(-1)
        counts = torch.bincount(idx[idx >= 0], minlength=num_experts)
        _topk_stats_rows.append((y.size(0), num_experts, counts))
        if len(_topk_stats_rows) >= 512:
            _flush_topk_stats(sym_buffer)
    _C.fp8_mega_moe(
        y,
        l1_weights,
        l2_weights,
        l1_weights_sf,
        l2_weights_sf,
        sym_buffer.buffer,
        local_buffer,
        sym_buffer.handle.buffer_ptrs,
        sym_buffer.handle.signal_ptrs,
        sym_buffer.group.rank(),
        sym_buffer.num_max_tokens_per_rank,
        num_experts,
        num_topk,
        activation_clamp,
        fast_math,
        is_int8,
        tokens_all_ranks,
        decode_buffer,
        clamp_after_silu,
        use_decode_phased,
    )


def mega_moe_preprocess(
    x_bf16: torch.Tensor,
    topk_idx: torch.Tensor,
    topk_weights: torch.Tensor,
    sym_buffer: SymmBuffer,
    num_tokens: int,
    is_int8: bool = False,
    mode: str = "w8a8",
):
    """Fused bf16 -> FP8/INT8 channelwise quantization + topk copy into sym buffer.

    For new callers targeting W4A8 or WFP4A8, prefer ``w4a8_mega_moe_preprocess``
    and ``wfp4a8_mega_moe_preprocess``.
    """
    if mode == "w4a8":
        w4a8_mega_moe_preprocess(x_bf16, topk_idx, topk_weights, sym_buffer, num_tokens)
        return
    if mode == "wfp4a8":
        wfp4a8_mega_moe_preprocess(x_bf16, topk_idx, topk_weights, sym_buffer, num_tokens)
        return
    if mode != "w8a8":
        raise ValueError(f"mode must be 'w8a8', 'w4a8', or 'wfp4a8', got {mode!r}")

    rows = int(num_tokens)
    _C.mega_moe_preprocess(
        x_bf16,
        topk_idx,
        topk_weights,
        sym_buffer.x,
        sym_buffer.x_sf,
        sym_buffer.topk_idx,
        sym_buffer.topk_weights,
        rows,
        is_int8,
    )
