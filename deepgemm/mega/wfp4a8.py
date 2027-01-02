# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: MIT

"""Standalone Python interface for HCU gfx938 WFP4A8 (FP4 weights, FP8 activations) MegaMoE.

Provides the complete WFP4A8 lifecycle independent of W8A8/W4A8:
  - WFP4A8SymmBuffer / get_symm_buffer_for_wfp4a8_mega_moe
  - transform_wfp4a8_weights_for_mega_moe
  - wfp4a8_mega_moe_preprocess
  - wfp4a8_mega_moe
"""

import os
from typing import Any, Optional, Tuple

import torch
import torch.distributed as dist

from . import _wfp4a8_prefill as prefill
from ._common import (
    _C,
    _DEFAULT_LAUNCH_CONFIG,
    SymmBuffer,
    _get_native,
    _pack_4bit_hipc_weights,
    _validated_transport,
)
from .tune import (
    MegaMoeDispatcher,
    MoeTactic,
    detect_device_arch_and_cus,
    resolve_init_contract,
    stamp_weight_layout,
    verify_weight_layout,
)
from .tune.policy import (
    WFP4A8_DECODE_MAX_TOKENS,
    WFP4A8_DECODE_SCALE_MODE,
    WFP4A8_DECODE_WEIGHT_LAYOUT,
)


def _wfp4a8_decode_hw_supported(shape) -> bool:
    ranks, experts, capacity, topk, hidden, ih = shape
    native = _get_native(_C)
    return (
        hasattr(native, "wfp4a8_decode_mega_moe")
        and 1 <= topk <= 32
        and 256 <= hidden <= 16384 and hidden % 256 == 0
        and 256 <= ih <= 8192 and ih % 256 == 0
        and 1 <= ranks <= 8 and experts % ranks == 0
        and 1 <= experts // ranks <= 128
        and 0 < capacity <= WFP4A8_DECODE_MAX_TOKENS
    )


def _wfp4a8_has_prefill_env_override() -> bool:
    if os.environ.get("DG_EXPERIMENT_WFP4A8_PACKED8") == "0":
        return True
    return any(
        os.environ.get(k, "").strip() != ""
        for k in (*prefill.LAUNCH_OVERRIDES, "W4A8_WFP4A8_W8", "W4A8_L1_NGROUP")
    )


def _wfp4a8_local_config(shape, transport, decode, rank, combine_dtype=None):
    """Resolve the local phase, candidate input layout and compiled tactics.

    Phase resolution order:
      - Explicit ``wfp4a8_decode=True`` / ``DG_MEGA_WFP4A8_DECODE=1`` -> force Decode.
      - Explicit ``wfp4a8_decode=False`` / ``DG_MEGA_WFP4A8_DECODE=0`` -> force Prefill.
      - ``wfp4a8_decode=None`` with ``DG_MEGA_WFP4A8_DECODE`` unset or ``auto`` ->
        consult ``init_policy_CU<cu>.json`` / ``init_policy.json`` (auto-selecting
        Decode vs Prefill by tuned capacity crossover without hardcoded thresholds).
    """
    ranks, experts, capacity, topk, hidden, ih = shape
    env = os.environ.get("DG_MEGA_WFP4A8_DECODE", "").strip().lower()
    if env not in ("", "0", "1", "auto"):
        raise ValueError(f"DG_MEGA_WFP4A8_DECODE must be 0, 1, or auto, got {env!r}")
    if decode is True or (decode is None and env == "1"):
        phase_pref: Optional[bool] = True
    elif decode is False or (decode is None and env == "0"):
        phase_pref = False
    else:
        phase_pref = None  # auto via Tier-1 init_policy

    if phase_pref is True:
        if os.environ.get("DG_EXPERIMENT_WFP4A8_PACKED8") == "0":
            raise ValueError("WFP4A8 decode requires BF8 Packed8 weights; unset DG_EXPERIMENT_WFP4A8_PACKED8=0")
        if not _wfp4a8_decode_hw_supported(shape):
            raise ValueError(
                "WFP4A8 decode explicitly requested but unsupported for "
                f"(ranks={ranks}, experts={experts}, topk={topk}, "
                f"hidden={hidden}, ih={ih}, cap={capacity})."
            )

    # When phase is automatic, let explicit DG_MEGA_TACTIC guide Decode vs Prefill.
    if phase_pref is None:
        raw_tactic = os.environ.get("DG_MEGA_TACTIC", "").strip()
        if "wfp4a8_prefill" in raw_tactic:
            phase_pref = False
        elif "wfp4a8_decode" in raw_tactic:
            phase_pref = True

    arch, cus = detect_device_arch_and_cus()
    if phase_pref is True and not (arch == "gfx938" and cus in (64, 72)):
        raise ValueError(
            f"WFP4A8 decode explicitly requested, but device arch={arch!r} num_cus={cus} "
            "is not supported (requires gfx938 with 64 or 72 CUs)."
        )
    use_decode = False
    config = prefill.PrefillConfig()
    can_try_decode = (
        arch == "gfx938" and cus in (64, 72)
        and (
            phase_pref is True
            or (phase_pref is None and _wfp4a8_decode_hw_supported(shape) and not _wfp4a8_has_prefill_env_override())
        )
    )
    if can_try_decode:
        contract = resolve_init_contract(
            quant_mode="wfp4a8", transport=transport, arch=arch, num_cus=cus,
            num_topk=topk, hidden=hidden, intermediate_hidden=ih,
            num_max_tokens_per_rank=capacity, decode=phase_pref,
        )
        use_decode = (contract.weight_layout, contract.buffer_layout, contract.scale_mode) == (
            WFP4A8_DECODE_WEIGHT_LAYOUT, "decode_phased", WFP4A8_DECODE_SCALE_MODE,
        )
    native = _get_native(_C)
    if not use_decode:
        config = prefill.resolve_config(native, shape, combine_dtype)
        if not config.tunable:
            return False, config, None
        contract = resolve_init_contract(
            quant_mode="wfp4a8", transport=transport, num_max_tokens_per_rank=capacity, decode=False,
        )

    metas = native.list_mega_moe_kernels(
        "fp8_e4m3", "fp4_e2m1_packed", contract.weight_layout, contract.buffer_layout,
        topk, hidden, ih, experts // ranks, ranks, cus,
    )
    dispatcher = MegaMoeDispatcher(
        arch=arch, num_cus=cus, contract=contract, num_experts=experts,
        num_ranks=ranks, num_topk=topk, hidden=hidden, intermediate_hidden=ih,
        num_max_tokens_per_rank=capacity, pool_tokens=0, ring_pool_tokens=0,
        kernel_metas=metas, build_launch_config=native.build_mega_moe_launch_config,
        rank_idx=rank, input_bucket=config.bucket, input_layout=config.layout, return_format=combine_dtype or "fp8",
    )
    return use_decode, config, dispatcher


def _init_wfp4a8_buffer(group, shape, transport, decode, combine_dtype=None):
    # Both phases participate before exchanging handles. Propagate invalid local
    # requests so no peer enters buffer allocation alone.
    error = None
    dispatcher = sizes = None
    native = _get_native(_C)
    try:
        transport = _validated_transport("wfp4a8", transport, local_c=_C)
        is_decode, config, dispatcher = _wfp4a8_local_config(
            shape, transport, decode, group.rank(), combine_dtype,
        )
        if is_decode and combine_dtype is not None:
            raise ValueError("WFP4A8 combine_dtype requires Prefill. Use wfp4a8_decode=False.")
        # Sizing also validates local launch overrides such as W4A8_GRID.
        get_size = (
            native.get_symm_buffer_size_for_wfp4a8_decode if is_decode
            else native.get_symm_buffer_size_for_wfp4a8_mega_moe
        )
        sizes = get_size(*shape)
        forced = dispatcher is not None and dispatcher.has_env_override
        # Generic and specialized kernels share K8 input but use different
        # synchronization protocols and default return formats.
        signature = (shape, transport, is_decode, config.layout, config.specialized, combine_dtype)
    except Exception as exc:
        # Exchange only the message, never a native exception or local handles.
        error = (isinstance(exc, ValueError), str(exc))
        signature, forced = None, False

    peers = [None] * group.size()
    dist.all_gather_object(peers, (signature, forced, error), group)
    for rank, (_, _, failure) in enumerate(peers):
        if failure:
            raise (ValueError if failure[0] else RuntimeError)(f"WFP4A8 rank {rank}: {failure[1]}")
    if any(sig != signature for sig, _, _ in peers):
        raise ValueError("WFP4A8 buffer shapes, transport, phase, input layout, specialization "
                         "and combine_dtype must match across ranks")
    # Pinned tactics require preprocessing and fast_math on every rank.
    # Ranks may select different compatible kernels and tune D/E/P independently.
    if not is_decode and any(pinned != forced for _, pinned, _ in peers):
        raise ValueError("Set DG_MEGA_TACTIC on all WFP4A8 Prefill ranks or on none")
    return transport, is_decode, config, dispatcher, sizes


# ---------------------------------------------------------------------------
# WFP4A8 SymmBuffer
# ---------------------------------------------------------------------------
class WFP4A8SymmBuffer(SymmBuffer):
    """Symmetric buffer dedicated to WFP4A8 MegaMoE (Decode and Prefill)."""

    def __init__(
        self,
        group: dist.ProcessGroup,
        num_experts: int,
        num_max_tokens_per_rank: int,
        num_topk: int,
        hidden: int,
        intermediate_hidden: int,
        cuda_graph_max_tokens_per_rank: Optional[int] = None,
        peer_memory_mode: Optional[str] = None,
        wfp4a8_decode: Optional[bool] = None,
        combine_dtype: Optional[str] = None,
    ):
        native = _get_native(_C)
        shape = (
            group.size(),
            num_experts,
            num_max_tokens_per_rank,
            num_topk,
            hidden,
            intermediate_hidden,
        )
        peer_memory_mode, is_decode, config, dispatcher, buffer_sizes = _init_wfp4a8_buffer(
            group, shape, peer_memory_mode, wfp4a8_decode, combine_dtype,
        )

        self._init_common_attrs(
            mode="wfp4a8",
            quant_mode="wfp4a8",
            group=group,
            num_experts=num_experts,
            num_max_tokens_per_rank=num_max_tokens_per_rank,
            num_topk=num_topk,
            hidden=hidden,
            intermediate_hidden=intermediate_hidden,
            cuda_graph_max_tokens_per_rank=cuda_graph_max_tokens_per_rank,
            decode=is_decode,
            combine_dtype=combine_dtype,
        )
        self.wfp4a8_decode = is_decode
        self.dispatcher: Optional[MegaMoeDispatcher] = dispatcher
        self._wfp4a8_layout = config.layout
        self._wfp4a8_specialized = config.specialized
        self._wfp4a8_bucket = config.bucket
        self._wfp4a8_rows = None  # Manual linear input until the first preprocess.

        ipc_bytes, local_bytes, slice_fn = buffer_sizes
        slices = self._allocate_peer_memory(
            ipc_bytes=ipc_bytes,
            local_bytes=local_bytes,
            slice_fn=slice_fn,
            peer_memory_mode=peer_memory_mode,
            native=native,
        )
        if not self.wfp4a8_decode:
            (
                self.l1_topk_weights,
                self.l1_output,
                self.l2_output,
            ) = slices[8:11]
        else:
            self.l1_topk_weights = None
            self.l1_output = None
            self.l2_output = None

    @classmethod
    def _from_legacy_args(cls, bound: dict) -> "WFP4A8SymmBuffer":
        return cls(
            bound["group"],
            bound["num_experts"],
            bound["num_max_tokens_per_rank"],
            bound["num_topk"],
            bound["hidden"],
            bound["intermediate_hidden"],
            cuda_graph_max_tokens_per_rank=bound.get("cuda_graph_max_tokens_per_rank"),
            peer_memory_mode=bound.get("peer_memory_mode"),
            wfp4a8_decode=bound.get("wfp4a8_decode"),
            combine_dtype=bound.get("combine_dtype"),
        )


def get_symm_buffer_for_wfp4a8_mega_moe(
    group: dist.ProcessGroup,
    num_experts: int,
    num_max_tokens_per_rank: int,
    num_topk: int,
    hidden: int,
    intermediate_hidden: int,
    cuda_graph_max_tokens_per_rank: Optional[int] = None,
    peer_memory_mode: Optional[str] = None,
    wfp4a8_decode: Optional[bool] = None,
    combine_dtype: Optional[str] = None,
) -> WFP4A8SymmBuffer:
    """Allocate a WFP4A8SymmBuffer for WFP4A8 MegaMoE.

    Capacity is rounded up to 64. Uses the offline policy at the aligned
    capacity unless ``wfp4a8_decode`` explicitly selects Decode or Prefill.
    """
    aligned_max_tokens = ((int(num_max_tokens_per_rank) + 63) // 64) * 64
    return WFP4A8SymmBuffer(
        group,
        num_experts,
        aligned_max_tokens,
        num_topk,
        hidden,
        intermediate_hidden,
        cuda_graph_max_tokens_per_rank=cuda_graph_max_tokens_per_rank,
        peer_memory_mode=peer_memory_mode,
        wfp4a8_decode=wfp4a8_decode,
        combine_dtype=combine_dtype,
    )


# ---------------------------------------------------------------------------
# WFP4A8 weight packing
# ---------------------------------------------------------------------------
def transform_wfp4a8_weights_for_mega_moe(
    l1_weights,
    l2_weights,
    tile256: bool = True,
    *,
    wfp4a8_prefill_cache: bool = False,
) -> Tuple:
    """Transform quantized FP4 weights into the WFP4A8 MegaMoE kernel layout.

    Packs the original FP4 codes and per-channel FP32 scales into HIPC N32 +
    TILE256 + BF8 Packed8 layout (shared between WFP4A8 Decode and Prefill).
    When ``wfp4a8_prefill_cache=True``, stores a two-plane tensor whose plane 1
    contains pre-expanded BF8 fragments for compatible Prefill kernels.
    """
    packed = _pack_4bit_hipc_weights(l1_weights, l2_weights, tile256)
    if not tile256 or os.environ.get("DG_EXPERIMENT_WFP4A8_PACKED8") == "0":
        if wfp4a8_prefill_cache:
            raise ValueError("WFP4A8 weight cache requires Packed8 with tile256=True")
        return packed

    l1_packed, l2_packed = (entry[0] if isinstance(entry, tuple) else entry for entry in packed)
    bf8_shape_ok = (
        l1_packed.dim() == 3
        and l2_packed.dim() == 3
        and l1_packed.shape[1] % 2 == 0
        and l2_packed.shape[1] == l1_packed.shape[2] * 2
        and l2_packed.shape[2] * 2 == l1_packed.shape[1] // 2
        # Keep Decode's H256 alignment. Generic Prefill also accepts
        # H512-aligned widths beyond the Decode upper limit.
        and l2_packed.shape[1] >= 256 and l2_packed.shape[1] % 256 == 0
        and (l2_packed.shape[1] <= 16384 or l2_packed.shape[1] % 512 == 0)
        and 256 <= (l1_packed.shape[1] // 2) <= 8192
        and (l1_packed.shape[1] // 2) % 256 == 0
    )
    if (
        not bf8_shape_ok
        or not l1_packed.is_cuda
        or l2_packed.device != l1_packed.device
    ):
        if wfp4a8_prefill_cache:
            raise ValueError("WFP4A8 Prefill cache requires compatible Packed8 weights on the same HCU")
        return packed
    props = torch.cuda.get_device_properties(l1_packed.device)
    if getattr(props, "gcnArchName", "").split(":", 1)[0] != "gfx938":
        if wfp4a8_prefill_cache:
            raise ValueError("WFP4A8 Prefill cache requires gfx938")
        return packed

    def pack8(entry, *, gate_up):
        weight = entry[0] if isinstance(entry, tuple) else entry
        for chunk in weight.view(torch.uint8):
            # Each original dword stores k0..3 in its high nibbles
            # and k4..7 in its low nibbles.
            paired = chunk.view(-1, 4)
            first = ((paired & 0x70) >> 3) | (paired & 0x80)
            first = first.masked_fill(first == 0x80, 0)
            second = (
                ((paired & 0x01) << 6)
                | ((paired & 0x02) << 4)
                | ((paired & 0x04) << 2)
                | ((paired & 0x08) >> 3)
            )
            second = second.masked_fill(second == 0x01, 0)
            # Reversing the second dword also reverses its bytes.
            paired.copy_(first | second.flip(-1))
        weight = weight.unsqueeze(-1).unsqueeze(-1)
        if wfp4a8_prefill_cache:
            weight = prefill.cache_weight(weight, gate_up=gate_up)
        stamp_weight_layout(weight, WFP4A8_DECODE_WEIGHT_LAYOUT)
        if not isinstance(entry, tuple):
            return weight
        scale = entry[1]
        return weight, scale.contiguous() if scale is not None else None

    return pack8(packed[0], gate_up=True), pack8(packed[1], gate_up=False)


# ---------------------------------------------------------------------------
# WFP4A8 preprocess and launch
# ---------------------------------------------------------------------------
def wfp4a8_mega_moe_preprocess(
    x_bf16: torch.Tensor,
    topk_idx: torch.Tensor,
    topk_weights: torch.Tensor,
    sym_buffer: SymmBuffer,
    num_tokens: int,
) -> None:
    """Fused bf16 -> FP8 E4M3 quantization + topk copy into a WFP4A8 buffer."""
    native = _get_native(_C)
    if getattr(sym_buffer, "mode", "w8a8") != "wfp4a8":
        raise RuntimeError(
            "wfp4a8_mega_moe_preprocess needs a WFP4A8SymmBuffer (or SymmBuffer "
            "created with mode='wfp4a8')."
        )
    if getattr(sym_buffer, "wfp4a8_decode", False):
        native.mega_moe_preprocess(
            x_bf16,
            topk_idx,
            topk_weights,
            sym_buffer.x,
            sym_buffer.x_sf,
            sym_buffer.topk_idx,
            sym_buffer.topk_weights,
            int(num_tokens),
            False,
        )
        return
    prefill.preprocess(native, sym_buffer, x_bf16, topk_idx, topk_weights, num_tokens)


def wfp4a8_mega_moe(
    y: torch.Tensor,
    l1_weights,
    l2_weights,
    sym_buffer: SymmBuffer,
    activation_clamp: float = 10.0,
    fast_math: bool = True,
    l1_weights_sf: Optional[torch.Tensor] = None,
    l2_weights_sf: Optional[torch.Tensor] = None,
    num_experts: Optional[int] = None,
    num_topk: Optional[int] = None,
    tokens_all_ranks: int = -1,
    tactic: Optional[Any] = None,
    *,
    x_bf16: Optional[torch.Tensor] = None,
    topk_idx: Optional[torch.Tensor] = None,
    topk_weights: Optional[torch.Tensor] = None,
) -> None:
    """Launch WFP4A8 MegaMoE (FP4 E2M1 weights, FP8 E4M3 activations).

    Consumes HIPC N32 + TILE256 + BF8 Packed8 weights from
    ``transform_wfp4a8_weights_for_mega_moe`` and raw per-output-channel FP32
    scales (unified between Prefill and Decode).

    Passing ``x_bf16``, ``topk_idx``, and ``topk_weights`` enables fused
    preprocess on WFP4A8 Decode.
    """
    native = _get_native(_C)
    is_decode = bool(getattr(sym_buffer, "wfp4a8_decode", False))
    if not is_decode and not hasattr(native, "wfp4a8_mega_moe"):
        raise RuntimeError(
            "WFP4A8 MegaMoE is not in this build. Rebuild without "
            "DG_MEGA_BUILD_WFP4A8=0."
        )
    if is_decode and not hasattr(native, "wfp4a8_decode_mega_moe"):
        raise RuntimeError(
            "WFP4A8 Decode MegaMoE is not in this build. Rebuild without "
            "DG_MEGA_BUILD_WFP4A8=0."
        )
    if getattr(sym_buffer, "mode", "w8a8") != "wfp4a8":
        raise RuntimeError(
            "WFP4A8 launch needs a WFP4A8SymmBuffer (or SymmBuffer created with mode='wfp4a8')."
        )

    if isinstance(l1_weights, tuple):
        l1_weights, l1_weights_sf = l1_weights
    if isinstance(l2_weights, tuple):
        l2_weights, l2_weights_sf = l2_weights
    if num_experts is None:
        num_experts = sym_buffer.num_experts
    if num_topk is None:
        num_topk = sym_buffer.num_topk
    if l1_weights_sf is None or l2_weights_sf is None:
        raise ValueError(
            "weight scales required: pass (w, sf) tuples or *_sf kwargs"
        )
    if (
        getattr(l1_weights, "_megamoe_experimental_repacked", False)
        or getattr(l2_weights, "_megamoe_experimental_repacked", False)
    ):
        raise ValueError("Old experimental packed8 weights must be repacked from the original FP4 codes")

    dispatcher = getattr(sym_buffer, "dispatcher", None)
    if is_decode:
        verify_weight_layout(l1_weights, WFP4A8_DECODE_WEIGHT_LAYOUT, "l1_weights")
        verify_weight_layout(l2_weights, WFP4A8_DECODE_WEIGHT_LAYOUT, "l2_weights")
        if l1_weights.dim() == 6 or l2_weights.dim() == 6:
            l1_weights, l2_weights = prefill.decode_planes(l1_weights, l2_weights)
        use_dispatcher = True
    else:
        if (num_experts, num_topk, y.size(1)) != (sym_buffer.num_experts, sym_buffer.num_topk, sym_buffer.hidden):
            raise ValueError("WFP4A8 Prefill experts, TopK and hidden size must match the SymmBuffer")
        use_dispatcher = prefill.validate_forward(sym_buffer, l1_weights, l2_weights, fast_math, y.size(0), tactic)

    if isinstance(tactic, str):
        if dispatcher is None:
            raise RuntimeError("Explicit string tactic requires sym_buffer.dispatcher")
        tactic = dispatcher.make_tactic(tactic, source="explicit")
    elif tactic is not None and not isinstance(tactic, MoeTactic):
        raise TypeError(f"Unsupported tactic type: {type(tactic).__name__}")
    elif tactic is None and dispatcher is not None and use_dispatcher:
        if is_decode:
            tactic = dispatcher.select(int(y.size(0)), int(tokens_all_ranks))
        else:
            tactic = dispatcher.select(int(y.size(0)), int(tokens_all_ranks), prefill_cache=l1_weights.dim() == 6)

    kernel_handle = -1 if tactic is None else tactic.kernel_handle
    launch_config = _DEFAULT_LAUNCH_CONFIG if _DEFAULT_LAUNCH_CONFIG is not None else native.MegaMoeLaunchConfig()
    if tactic is not None and tactic.launch_config is not None:
        launch_config = tactic.launch_config
    args = (
        y, l1_weights, l2_weights, l1_weights_sf, l2_weights_sf,
        sym_buffer.buffer, sym_buffer.local_buffer,
        sym_buffer.handle.buffer_ptrs, sym_buffer.handle.signal_ptrs,
        sym_buffer.group.rank(), sym_buffer.num_max_tokens_per_rank,
        num_experts, num_topk, activation_clamp, fast_math,
    )
    if is_decode:
        native.wfp4a8_decode_mega_moe(
            *args, kernel_handle, launch_config, x_bf16, topk_idx, topk_weights,
        )
    else:
        if x_bf16 is not None or topk_idx is not None or topk_weights is not None:
            raise ValueError(
                "x_bf16/topk_idx/topk_weights fused preprocess is only supported for WFP4A8 decode"
            )
        prefill.launch(native, sym_buffer, args, kernel_handle, launch_config)


__all__ = [
    "WFP4A8SymmBuffer",
    "get_symm_buffer_for_wfp4a8_mega_moe",
    "transform_wfp4a8_weights_for_mega_moe",
    "wfp4a8_mega_moe_preprocess",
    "wfp4a8_mega_moe",
]
