"""Python interface for HCU gfx938 MegaMoE (FP8 W8A8).

This module provides:
  - SymmBuffer: symmetric buffer management (HIP IPC or HIP fabric)
  - get_symm_buffer_for_mega_moe: allocate + exchange peer handles
  - transform_fp8_weights_for_mega_moe: channel-wise FP8 quantization + permute
  - fp8_mega_moe: fused MegaMoE launch

The implementation follows the SM90 MegaMoE single-kernel flow, with:
  - V1 GEMM (gemm_channelwise_stage) for MFMA computation
  - V1 silu_and_mul_quant_channelwise for SwiGLU + per-token quantization
  - DeepEP warp_reduce for 64-lane reductions
"""

import os
import torch
import torch.distributed as dist
from types import SimpleNamespace
from typing import Optional, Tuple

from .tune import (
    MegaMoeDispatcher,
    MoeTactic,
    detect_device_arch_and_cus,
    resolve_init_contract,
    stamp_weight_layout,
    verify_weight_layout,
)
from .tune.policy import (
    WFP4A8_DECODE_SCALE_MODE, WFP4A8_DECODE_WEIGHT_LAYOUT,
    W4A8_DECODE_SCALE_MODE, W4A8_DECODE_WEIGHT_LAYOUT, W4A8_DECODE_BUFFER_LAYOUT,
)

try:
    import deepgemm.mega._C as _C
    _MEGA_EXT_AVAILABLE = True
except ImportError:
    _C = None
    _MEGA_EXT_AVAILABLE = False


# W4A8 BM64 shares one compiled kernel across runtime grid/dispatch counts.
# The host defaults to 3 x device CU and checks scratch capacity and residency.
_MEGA_SUPPORTED_ARCHS = ("gfx938", "gfx936")


def _mega_arch_supported() -> bool:
    if not _is_hip_backend() or not torch.cuda.is_available():
        return False
    arch = getattr(
        torch.cuda.get_device_properties(torch.cuda.current_device()),
        "gcnArchName", "") or ""
    return arch.split(":")[0].strip() in _MEGA_SUPPORTED_ARCHS


def _require_mega_support() -> None:
    if not _MEGA_EXT_AVAILABLE or not _mega_arch_supported():
        raise RuntimeError(
            "deepgemm.mega (MegaMoE) is not supported on this platform: "
            "the fused kernels are only built for HCU gfx938 / gfx936."
        )


# DG_MEGA_CFG_ALLGATHER=1: before each fused launch, all-gather the actual
# per-rank token counts so the kernel's per-expert density heuristic uses
# the true cross-rank total instead of the capacity upper bound.  Costs
# ~0.25-0.3 ms per call; opt-in, off by default.
_MEGA_CFG_ALLGATHER = os.environ.get("DG_MEGA_CFG_ALLGATHER", "0") == "1"


def _gather_tokens_all_ranks(sym_buffer: "SymmBuffer", num_tokens: int) -> int:
    """All-gather actual token counts across ranks; returns the global sum."""
    local = torch.tensor([num_tokens], dtype=torch.int64, device="cuda")
    out = torch.zeros(sym_buffer.group.size(), dtype=torch.int64,
                      device=local.device)
    dist.all_gather_into_tensor(out, local, group=sym_buffer.group)
    return int(out.sum().item())


def _is_hip_backend() -> bool:
    return torch.version.hip is not None


def _align(x: int, alignment: int) -> int:
    return (x + alignment - 1) // alignment * alignment


# ---------------------------------------------------------------------------
# Peer-memory transport for the symmetric buffers.
#
# HIP IPC handles only reach GPUs of the same node. On an HCU supernode the
# ranks are spread over several hosts, so the buffers must instead be exported
# through DTK HIP fabric handles (hipHsaExtRpcMemoryCreate / AttachDevice).
# Transport is an explicit, orthogonal choice: the EP/rank count never
# switches the mode, so existing single-node runs keep the exact IPC path.
# ---------------------------------------------------------------------------
_PEER_MEMORY_IPC = "ipc"
_PEER_MEMORY_FABRIC = "fabric"
_PEER_MEMORY_ENV = "DG_MEGA_PEER_MEMORY"
# Accept the HCU-named alias used by supernode launch scripts.
_PEER_MEMORY_ENV_COMPAT = "MEGAMOE_HCU_PEER_MEMORY"


def _peer_memory_mode(override: Optional[str] = None) -> str:
    value = override
    if value is None:
        value = os.environ.get(_PEER_MEMORY_ENV) or os.environ.get(_PEER_MEMORY_ENV_COMPAT)
    if value is None or value.strip().lower() in ("", "0", "false", "off", "no", "ipc"):
        return _PEER_MEMORY_IPC
    if value.strip().lower() in ("1", "true", "on", "yes", "rpc", "fabric", "mnvl"):
        return _PEER_MEMORY_FABRIC
    raise ValueError(
        f"{_PEER_MEMORY_ENV} must be unset/ipc or one of "
        "rpc/fabric/mnvl/1/true/on/yes"
    )


def _require_fabric_support() -> None:
    """Fail loudly if the installed extension predates HIP fabric support."""
    if not hasattr(_C, "allocate_hip_fabric_buffer"):
        raise RuntimeError(
            f"{_PEER_MEMORY_ENV}=rpc requires a MegaMoE extension with HIP "
            "fabric peer-memory support. Rebuild and reinstall the wheel; "
            "the installed _C extension has no fabric buffer bindings."
        )


# ---------------------------------------------------------------------------
# Decode (phased) backend selection.
#
# The public API (SymmBuffer / get_symm_buffer_for_mega_moe /
# transform_weights_for_mega_moe / fp8_mega_moe) is unchanged: nobody passes a
# backend flag.  Everything is decided from the environment plus the model
# shape, and the buffer, the weight packing and the C++ launcher all read the
# SAME predicate so they can never disagree.
#
#   MEGAMOE_W8A8_DECODE_OPT_ENABLE=1    force the decode phased kernel where compiled
#                              (also selects the pair32 weight pack)
#   MEGAMOE_W8A8_DECODE_OPT_ENABLE=0    force the original unified LL/HT flow (w6 pack)
#   MEGAMOE_W8A8_DECODE_OPT_ENABLE unset
#                              auto: enable when num_max_tokens_per_rank is
#                              <= MEGAMOE_W8A8_DECODE_OPT_THRESHOLD (default 256),
#                              then apply the usual shape/topology checks
#   MEGAMOE_W8A8_DECODE_OPT_THRESHOLD
#                              auto-enable capacity threshold (default 256)
#   DG_MEGA_DECODE_MAX_CAP     advisory warning bound (default 256).  Larger
#                              capacities only print a warning -- they do NOT
#                              silently switch backends, because the weights
#                              were already packed for the selected one.
#   DG_MEGA_DECODE_VARIANT     "phased" reproduces the Step5 baseline schedule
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
# Capacity hint for APIs that run before a SymmBuffer exists (notably the
# weight packer).  SymmBuffer also refreshes it, so late callers stay in sync.
_DECODE_PHASED_MAX_TOKENS_HINT: Optional[int] = None


def set_megamoe_w8a8_decode_opt_max_tokens(num_max_tokens_per_rank: Optional[int]) -> None:
    """Record the per-rank capacity for the env-unset auto-enable decision.

    This does not change any kernel/weight decision by itself; it only gives
    ``transform_weights_for_mega_moe`` (which has no capacity argument) the
    same number that the SymmBuffer/launcher will use.
    """
    global _DECODE_PHASED_MAX_TOKENS_HINT
    _DECODE_PHASED_MAX_TOKENS_HINT = (
        None if num_max_tokens_per_rank is None
        else max(0, int(num_max_tokens_per_rank))
    )


def decode_phased_threshold() -> int:
    """Capacity at/below which an unset MEGAMOE_W8A8_DECODE_OPT_ENABLE auto-enables."""
    try:
        threshold = int(os.environ.get(
            "MEGAMOE_W8A8_DECODE_OPT_THRESHOLD",
            str(_DECODE_PHASED_DEFAULT_THRESHOLD),
        ))
    except ValueError:
        return _DECODE_PHASED_DEFAULT_THRESHOLD
    return max(0, threshold)


def decode_phased_build_enabled(
    num_max_tokens_per_rank: Optional[int] = None,
) -> bool:
    """Resolve the decode backend's initial ON/OFF state.

    - ``MEGAMOE_W8A8_DECODE_OPT_ENABLE=1`` -> ON regardless of capacity.
    - ``MEGAMOE_W8A8_DECODE_OPT_ENABLE=0`` -> OFF regardless of capacity.
    - unset/empty -> ON when ``num_max_tokens_per_rank`` is at/below the
      threshold (default 256), otherwise OFF.

    ``num_max_tokens_per_rank=None`` uses the process-wide hint recorded by
    ``set_megamoe_w8a8_decode_opt_max_tokens`` / ``SymmBuffer``.  If no hint has been set
    yet (for example weight packing happens before model runtime setup), the
    documented default capacity 256 is used.
    """
    if not _C.get_mega_moe_hip_build_config().get("decode_phased", True):
        return False
    value = os.environ.get("MEGAMOE_W8A8_DECODE_OPT_ENABLE")
    if value is not None and value.strip() != "":
        return value.strip() == "1"
    if num_max_tokens_per_rank is None:
        num_max_tokens_per_rank = _DECODE_PHASED_MAX_TOKENS_HINT
    if num_max_tokens_per_rank is None:
        num_max_tokens_per_rank = _DECODE_PHASED_DEFAULT_THRESHOLD
    return int(num_max_tokens_per_rank) <= decode_phased_threshold()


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
) -> bool:
    """Single source of truth for "does this config use the decode backend?".

    Mirrors the runtime predicate in mega_moe.cu (`use_decode_phased`); keep
    both in sync.  The initial ON/OFF state comes from the env/capacity
    threshold, then the shape/topology checks below decide whether a compiled
    decode instance is actually available.
    """
    if not decode_phased_build_enabled(num_max_tokens_per_rank):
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
        f"unified LL/HT flow, lower MEGAMOE_W8A8_DECODE_OPT_THRESHOLD, or raise "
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
    if l1_weights.dim() < 3 or l2_weights.dim() < 3:
        return False
    experts_per_rank = int(l1_weights.size(0))
    if experts_per_rank <= 0 or experts_per_rank > _DECODE_MAX_EXPERTS_PER_RANK:
        return False
    hidden = int(l1_weights.numel()) // experts_per_rank // (2 * int(l2_weights.size(-1)))
    intermediate_hidden = int(l2_weights.size(-1))
    return (hidden, intermediate_hidden) in {
        (h, ih) for (_topk, h, ih) in _DECODE_PHASED_SHAPES
    }


_W4A8_DECODE_LAYOUT = W4A8_DECODE_WEIGHT_LAYOUT
_W4A8_DECODE_SCALE = W4A8_DECODE_SCALE_MODE


def _w4a8_decode_selected(decode=None, weight_layout=None):
    if weight_layout not in (None, _W4A8_DECODE_LAYOUT, "hipc_n32_tile256", "hipc_n32_plain"):
        raise ValueError(f"unsupported W4A8 weight_layout={weight_layout!r}")
    selected = (os.environ.get("DG_MEGA_W4A8_DECODE", "0") == "1"
                if decode is None else bool(decode))
    if weight_layout == _W4A8_DECODE_LAYOUT:
        if decode is False:
            raise ValueError("INT4 FAST3 packing requires decode=True")
        selected = True
    elif weight_layout is not None and selected:
        raise ValueError("W4A8 decode requires int4_pair32_gupair_fast3 weights")
    return selected


def _resolve_w4a8_init_contract(
    decode=None, weight_layout=None, num_max_tokens_per_rank=0,
    num_topk=0, hidden=0, intermediate_hidden=0, transport="ipc",
):
    from .tune import InitContract

    selected = _w4a8_decode_selected(decode, weight_layout)
    if weight_layout is not None:
        if selected:
            return resolve_init_contract(
                "w4a8", transport=transport, decode=True,
                num_max_tokens_per_rank=num_max_tokens_per_rank,
            )
        return InitContract("w4a8", weight_layout, "w4a8_local_tile", transport)
    arch, num_cus = detect_device_arch_and_cus() if num_max_tokens_per_rank > 0 else ("", 0)
    return resolve_init_contract(
        "w4a8", transport=transport, arch=arch, num_cus=num_cus,
        num_topk=num_topk, hidden=hidden, intermediate_hidden=intermediate_hidden,
        num_max_tokens_per_rank=num_max_tokens_per_rank,
        decode=True if selected else decode,
    )


class SymmBuffer:
    """Symmetric buffer for MegaMoE (HIP IPC or HIP fabric peer memory).

    Allocates a shared buffer across ranks, exchanges handles via
    dist.all_gather_object, and installs peer pointers. The buffer layout
    follows SM90 SM90Workspace + buffer slices (with per-token SF).

    HIP IPC is the default; DG_MEGA_PEER_MEMORY=rpc selects HIP fabric
    handles for supernode runs. Both transports use uncached device memory.

    W4A8_HANG_FIX=1, set on all ranks before construction, selects a separate
    experimental BM64 entry for H5120/IH2304/topk6 EP4 (48), EP8 (48, 52, or 56),
    or EP16 (24 experts/rank), and H6144/IH2048/topk8 EP16 (16 or 17 experts/rank).
    It uses two complete workspaces and eager execution on one stream; graph
    capture is unsupported. Unset/0 keeps the existing production entry.

    For W4A8 decode, pass decode=True or
    weight_layout="int4_pair32_gupair_fast3" (or DG_MEGA_W4A8_DECODE=1).
    A matching init policy can also select decode at capacity <=256.
    Otherwise the existing BM64 workspace and packing remain the default.
    """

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
        mode: str = "w8a8",
        _w4a8_hang_fix_slot: bool = False,
        decode: Optional[bool] = None,
        weight_layout: Optional[str] = None,
    ):
        self._w4a8_hang_fix = None
        _require_mega_support()
        if not _is_hip_backend():
            raise RuntimeError("deepgemm.mega is the HIP/HCU MegaMoE package")
        peer_memory_mode = _peer_memory_mode(peer_memory_mode)
        if peer_memory_mode == _PEER_MEMORY_FABRIC:
            _require_fabric_support()
        use_fabric = peer_memory_mode == _PEER_MEMORY_FABRIC
        if mode not in ("w8a8", "w4a8", "wfp4a8"):
            raise ValueError(f"unsupported MegaMoE mode={mode!r}")
        self.w4a8_decode = False
        if mode == "w4a8":
            contract = _resolve_w4a8_init_contract(
                decode, weight_layout, num_max_tokens_per_rank, num_topk,
                hidden, intermediate_hidden, peer_memory_mode,
            )
            self.weight_layout = contract.weight_layout
            self.w4a8_decode = contract.buffer_layout == W4A8_DECODE_BUFFER_LAYOUT
            if self.w4a8_decode:
                num_max_tokens_per_rank = ((int(num_max_tokens_per_rank) + 3) // 4) * 4
            else:
                num_max_tokens_per_rank = ((int(num_max_tokens_per_rank) + 63) // 64) * 64
            if not hasattr(_C, "get_symm_buffer_size_for_w4a8_mega_moe"):
                raise RuntimeError(
                    "W4A8 MegaMoE is not in this build. Rebuild without "
                    "DG_MEGA_BUILD_W4A8=0."
                )
            supported = (hidden, intermediate_hidden) in ((5120, 2304), (6144, 2048))
            if not supported:
                raise ValueError(
                    "W4A8 MegaMoE supports (hidden=5120, intermediate_hidden=2304) "
                    "and (hidden=6144, intermediate_hidden=2048), got "
                    f"{hidden}/{intermediate_hidden}"
                )

            if self.w4a8_decode:
                if os.environ.get("W4A8_HANG_FIX", "0") != "0":
                    raise ValueError("W4A8 decode cannot use W4A8_HANG_FIX workspaces")
                if not hasattr(_C, "w4a8_decode"):
                    raise RuntimeError("W4A8 decode is unavailable; rebuild with DG_MEGA_BUILD_W4A8=1")
                arch, num_cus = detect_device_arch_and_cus()
                if arch not in ("gfx936", "gfx938") or num_cus not in (64, 72, 80):
                    raise ValueError(f"W4A8 decode requires gfx936/gfx938 CU64/72/80, got {arch}/{num_cus}")
                nr = group.size()
                if ((num_topk, hidden, intermediate_hidden) not in (
                            (6, 5120, 2304), (3, 5120, 2304), (8, 6144, 2048))
                        or not 1 <= nr <= 8 or num_experts <= 0 or num_experts % nr
                        or not 1 <= num_experts // nr <= 128
                        or not 0 < num_max_tokens_per_rank < 1024):
                    raise ValueError("W4A8 decode requires (TK,H,IH)=(6/3,5120,2304) or (8,6144,2048), "
                                     "1..8 ranks, 1..128 experts/rank, capacity in [1,1023]")
                metas = _C.list_mega_moe_kernels(
                    "int8", "uint4_packed", contract.weight_layout, contract.buffer_layout,
                    num_topk, hidden, intermediate_hidden, num_experts // nr, nr, num_cus)
                if not metas:
                    raise RuntimeError("No W4A8 decode tiles in this build (check the AOT whitelist)")
                self.weight_layout = contract.weight_layout
                self.dispatcher = MegaMoeDispatcher(
                    arch=arch, num_cus=num_cus, contract=contract, num_experts=num_experts,
                    num_ranks=nr, num_topk=num_topk, hidden=hidden,
                    intermediate_hidden=intermediate_hidden, num_max_tokens_per_rank=num_max_tokens_per_rank,
                    pool_tokens=0, ring_pool_tokens=0, kernel_metas=metas,
                    build_launch_config=_C.build_mega_moe_launch_config, rank_idx=group.rank())

        elif mode == "wfp4a8":
            if not hasattr(_C, "wfp4a8_mega_moe"):
                raise RuntimeError("WFP4A8 decode is unavailable in this MegaMoE build")
            arch, num_cus = detect_device_arch_and_cus()
            if arch != "gfx938" or num_cus not in (64, 72):
                raise ValueError(f"WFP4A8 decode requires gfx938 with 64 or 72 CUs, got {arch}/{num_cus}")
            if (num_topk, hidden, intermediate_hidden) != (6, 5120, 2304):
                raise ValueError("WFP4A8 decode supports (TopK, H, IH) = (6, 5120, 2304)")
            num_ranks = group.size()
            if not 1 <= num_ranks <= 8 or num_experts % num_ranks:
                raise ValueError("WFP4A8 decode requires 1 to 8 ranks and evenly partitioned experts")
            experts_per_rank = num_experts // num_ranks
            if not 1 <= experts_per_rank <= 128 or num_max_tokens_per_rank <= 0:
                raise ValueError("WFP4A8 decode requires 1 to 128 experts per rank and positive capacity")
            contract = resolve_init_contract(
                quant_mode=mode, transport=peer_memory_mode, arch=arch, num_cus=num_cus,
                num_topk=num_topk, hidden=hidden, intermediate_hidden=intermediate_hidden,
                num_max_tokens_per_rank=num_max_tokens_per_rank,
            )
            if (contract.weight_layout, contract.buffer_layout, contract.scale_mode) != (
                WFP4A8_DECODE_WEIGHT_LAYOUT, "decode_phased", WFP4A8_DECODE_SCALE_MODE,
            ):
                raise ValueError(f"Unsupported WFP4A8 initialization contract: {contract}")
            kernel_metas = _C.list_mega_moe_kernels(
                "fp8_e4m3", "fp4_e2m1_packed", contract.weight_layout, contract.buffer_layout,
                num_topk, hidden, intermediate_hidden, experts_per_rank, num_ranks, num_cus,
            )
            self.dispatcher = MegaMoeDispatcher(
                arch=arch, num_cus=num_cus, contract=contract, num_experts=num_experts,
                num_ranks=num_ranks, num_topk=num_topk, hidden=hidden,
                intermediate_hidden=intermediate_hidden, num_max_tokens_per_rank=num_max_tokens_per_rank,
                pool_tokens=0, ring_pool_tokens=0, kernel_metas=kernel_metas,
                build_launch_config=_C.build_mega_moe_launch_config, rank_idx=group.rank(),
            )

        self.mode = mode
        self.quant_mode = "fp8" if mode == "w8a8" else mode
        self.group = group
        self.num_experts = num_experts
        self.num_max_tokens_per_rank = num_max_tokens_per_rank
        self.num_topk = num_topk
        self.hidden = hidden
        self.intermediate_hidden = intermediate_hidden
        # Keep the weight packer (which has no capacity argument) aligned with
        # this buffer before it makes its own pair32/w6 decision.
        if mode != "wfp4a8":
            set_megamoe_w8a8_decode_opt_max_tokens(num_max_tokens_per_rank)
        self.cuda_graph_max_tokens_per_rank = int(
            cuda_graph_max_tokens_per_rank
            if cuda_graph_max_tokens_per_rank is not None
            else num_max_tokens_per_rank
        )

        # Decode backend flag: env + capacity threshold (no API parameter).
        # decode=True appends the decode-only fields (route table + BF16 L1
        # activation handoff + single-scale L2 SF) at the tail of the local
        # buffer; decode=False allocates exactly what the unified LL/HT flow
        # needs.  DG_MEGA_DECODE_MAX_CAP is only an advisory warning bound; it
        # does not switch backends after the weights have been packed.
        self.decode = self.w4a8_decode if mode == "w4a8" else mode == "wfp4a8" or decode_enabled_for_config(
            num_experts=num_experts,
            num_max_tokens_per_rank=num_max_tokens_per_rank,
            num_topk=num_topk,
            hidden=hidden,
            intermediate_hidden=intermediate_hidden,
            num_ranks=group.size(),
        )
        if self.decode and mode == "w8a8":
            _warn_decode_capacity(num_max_tokens_per_rank)

        # 1. Compute buffer sizes
        #    ipc_bytes: uncached for P2P regions
        #    local_bytes: regular hipMalloc (with L2 cache) for GEMM staging
        if self.w4a8_decode:
            ipc_bytes, local_bytes, slice_fn = _C.get_symm_buffer_size_for_w4a8_decode(
                group.size(), num_experts, num_max_tokens_per_rank, num_topk, hidden, intermediate_hidden)
        elif mode == "w4a8":
            ipc_bytes, local_bytes, slice_fn = \
                _C.get_symm_buffer_size_for_w4a8_mega_moe(
                    group.size(),
                    num_experts,
                    num_max_tokens_per_rank,
                    num_topk,
                    hidden,
                    intermediate_hidden,
                )
        else:
            ipc_bytes, local_bytes, slice_fn = _C.get_symm_buffer_size_for_mega_moe(
                group.size(),
                num_experts,
                num_max_tokens_per_rank,
                num_topk,
                hidden,
                intermediate_hidden,
                use_fp8_dispatch,
                activation,
                self.decode,
                **({"force_full_pool": True} if mode == "wfp4a8" else {}),
            )

        print(f"[rank {group.rank()}] SymmBuffer {peer_memory_mode}: "
              f"{ipc_bytes / 1024 / 1024:.2f} MB "
              f"({ipc_bytes} bytes), Local: {local_bytes / 1024 / 1024:.2f} MB "
              f"({local_bytes} bytes), num_ranks={group.size()} num_experts={num_experts} "
              f"num_max_tokens={num_max_tokens_per_rank} num_topk={num_topk} "
              f"hidden={hidden} intermediate_hidden={intermediate_hidden} "
              f"decode={int(self.decode)}", flush=True)

        # 2. Allocate the symmetric buffer. Fabric/RPC handles travel through
        #    the same all_gather_object as IPC handles; only the C++ code that
        #    creates/attaches them differs.
        if use_fabric:
            self.buffer, buffer_ptr, local_handle = (
                _C.allocate_hip_fabric_buffer(ipc_bytes)
            )
            open_handles = _C.open_hip_fabric_handles
        else:
            self.buffer, buffer_ptr, local_handle = _C.allocate_hip_ipc_buffer(ipc_bytes)
            open_handles = _C.open_hip_ipc_handles

        # 2b. Allocate local buffer (regular hipMalloc, with L2 cache — for GEMM)
        self.local_buffer, local_buffer_ptr = _C.allocate_hip_local_buffer(local_bytes)

        # 3. All-gather handles across ALL ranks, including the other nodes
        handles = [None] * group.size()
        dist.all_gather_object(handles, local_handle, group)
        buffer_ptrs = open_handles(handles, group.rank())
        buffer_ptrs[group.rank()] = buffer_ptr

        # 4. Signal buffer for the rank barrier: it must be remote-writable too,
        #    so it follows the same transport as the data buffer.
        #    Need 4 independent barrier slots (dispatch pre-pull, epilogue
        #    pre-combine, post-cleanup, spare) × num_ranks int slots
        signal_num_bytes = _align(max(group.size(), 4) * 4 * 4, 128)
        if use_fabric:
            signal_ptr, signal_handle = (
                _C.allocate_hip_fabric_signal_buffer(signal_num_bytes)
            )
        else:
            signal_ptr, signal_handle = (
                _C.allocate_hip_ipc_signal_buffer(signal_num_bytes)
            )
        signal_handles = [None] * group.size()
        dist.all_gather_object(signal_handles, signal_handle, group)
        signal_ptrs = open_handles(signal_handles, group.rank())
        signal_ptrs[group.rank()] = signal_ptr

        # 5. Install peer pointers
        self.handle = SimpleNamespace(
            buffer_ptrs=buffer_ptrs,
            buffer_ptr=buffer_ptr,
            local_buffer_ptr=local_buffer_ptr,
            signal_ptrs=signal_ptrs,
            signal_buffer_ptr=signal_ptr,
            peer_memory_mode=peer_memory_mode,
        )

        self.buffer.zero_()
        self.local_buffer.zero_()
        self._pdl_preproc_flag = (
            _C.get_w4a8_decode_pdl_preproc_flag(
                self.local_buffer, group.size(), num_experts,
                num_max_tokens_per_rank, num_topk, hidden, intermediate_hidden,
            )
            if self.w4a8_decode and hasattr(_C, "get_w4a8_decode_pdl_preproc_flag")
            else None
        )
        _C.set_mega_moe_peer_ptrs(self.buffer, buffer_ptrs, signal_ptrs)
        torch.cuda.synchronize()
        # self.group.barrier()
        dist.barrier(group=self.group)

        # 6. Slice input buffers (from both IPC and local buffers)
        slices = slice_fn(self.buffer, self.local_buffer)
        (
            self.x,
            self.x_sf,
            self.topk_idx,
            self.topk_weights,
            self.l1_acts,
            self.l1_acts_sf,
            self.l2_acts,
            self.l2_acts_sf,
        ) = slices[:8]
        # W4A8 additionally exposes the L1 topk-weight scratch and the two
        # non-P2P staging areas its layout carries (BF16 L1 output for the
        # BM<64 split path, and the per-token L2 output anchor).
        if mode == "w4a8" and not self.w4a8_decode:
            (self.l1_topk_weights,
             self.l1_output,
             self.l2_output) = slices[8:11]
        else:
            self.l1_topk_weights = None
            self.l1_output = None
            self.l2_output = None

        # Capture the opt-in once per buffer; never switch workspace lifetime
        # in the middle of a run. Internal slots use the unchanged allocator.
        if mode == "w4a8" and not self.w4a8_decode and not _w4a8_hang_fix_slot:
            hang_fix = os.environ.get("W4A8_HANG_FIX", "0")
            if hang_fix not in ("0", "1"):
                raise ValueError("W4A8_HANG_FIX must be 0 or 1")
            if hang_fix == "1":
                from ._w4a8_hang_fix import W4A8HangFix
                self._w4a8_hang_fix = W4A8HangFix(self, _C)

    def destroy(self):
        hang_fix = getattr(self, "_w4a8_hang_fix", None)
        if hang_fix is not None:
            hang_fix.destroy()
            self._w4a8_hang_fix = None
        if self.handle is not None:
            torch.cuda.synchronize()
            close_handles = (
                _C.close_hip_fabric_handles
                if getattr(self.handle, "peer_memory_mode", _PEER_MEMORY_IPC)
                == _PEER_MEMORY_FABRIC
                else _C.close_hip_ipc_handles
            )
            remote_ptrs = [
                ptr if rank != self.group.rank() else 0
                for rank, ptr in enumerate(self.handle.buffer_ptrs)
            ]
            remote_signal_ptrs = [
                ptr if rank != self.group.rank() else 0
                for rank, ptr in enumerate(self.handle.signal_ptrs)
            ]
            close_handles(remote_ptrs)
            close_handles(remote_signal_ptrs)
            # Both transports allocate the local buffer with
            # hipExtMallocWithFlags and wrap it with torch::from_blob, so the
            # tensor does NOT own the memory: free it explicitly with hipFree.
            _C.free_hip_ipc_buffer(self.handle.buffer_ptr)
            _C.free_hip_ipc_signal_buffer(self.handle.signal_buffer_ptr)
            # Free local GEMM buffer (allocated via hipMalloc, with L2 cache)
            _C.free_hip_local_buffer(self.handle.local_buffer_ptr)
        self.handle = None
        self.buffer = None
        self.local_buffer = None
        self.group = None

    def __del__(self):
        try:
            self.destroy()
        except Exception:
            pass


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
    **kwargs,
) -> SymmBuffer:
    """Allocate a SymmBuffer for MegaMoE.

    peer_memory_mode: None (read DG_MEGA_PEER_MEMORY), "ipc" for same-node
    HIP IPC, or "rpc"/"fabric" for supernode HIP fabric buffers.

    ``quant_mode`` is the framework-facing alias of the native ``mode``
    argument.  W4A8 capacity is rounded up to 64 so the symmetric layout and
    the pooled-row upper bound stay aligned with the 64-row expert segments.
    """
    if quant_mode is not None:
        if quant_mode not in ("w4a8", "fp8", "w8a8", "wfp4a8"):
            raise ValueError(f"unsupported quant_mode={quant_mode!r}")
        mapped = "w8a8" if quant_mode == "fp8" else quant_mode
        if "mode" in kwargs and kwargs["mode"] != mapped:
            raise ValueError(
                f"quant_mode={quant_mode!r} conflicts with mode={kwargs['mode']!r}"
            )
        kwargs["mode"] = mapped
    return SymmBuffer(
        group,
        num_experts,
        num_max_tokens_per_rank,
        num_topk,
        hidden,
        intermediate_hidden,
        use_fp8_dispatch=use_fp8_dispatch,
        activation=activation,
        peer_memory_mode=peer_memory_mode,
        **kwargs,
    )


def transform_fp8_weights_for_mega_moe(
    l1_weights: torch.Tensor,  # [num_experts_per_rank, 2*ih, hidden] BF16
    l2_weights: torch.Tensor,  # [num_experts_per_rank, hidden, ih] BF16
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Channel-wise FP8 quantization for MegaMoE weights.

    Returns:
      l1_w_fp8:  [num_experts_per_rank, 2*ih, hidden] FP8 E4M3 (gate-up interleaved)
      l1_w_sf:   [num_experts_per_rank, 2*ih] FP32 (per-channel scale, interleaved)
      l2_w_fp8:  [num_experts_per_rank, hidden, ih] FP8 E4M3
      l2_w_sf:   [num_experts_per_rank, hidden] FP32 (per-channel scale)
    """
    def quantize_channelwise(w: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # w: [E, N, K] BF16
        # Per-channel scale: amax over K, one scale per (E, N)
        amax = w.abs().amax(dim=-1, keepdim=True).clamp(min=1e-10)  # [E, N, 1]
        scale = amax / 448.0  # [E, N, 1]
        w_fp8 = (w / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        return w_fp8, scale.squeeze(-1).contiguous()

    # Interleave gate/up in N dimension with granularity 8 before quantization.
    # This enables per-tile SwiGLU in the L1 GEMM epilogue: each BLOCK_N tile
    # contains equal gate/up columns, so SwiGLU can be computed immediately
    # after the L1 GEMM without waiting for all N-blocks.
    l1_weights = interleave_gate_up_weights(l1_weights)

    l1_w_fp8, l1_w_sf = quantize_channelwise(l1_weights)
    l2_w_fp8, l2_w_sf = quantize_channelwise(l2_weights)
    return l1_w_fp8, l1_w_sf, l2_w_fp8, l2_w_sf


def transform_int8_weights_for_mega_moe(
    l1_weights: torch.Tensor,  # [num_experts_per_rank, 2*ih, hidden] BF16
    l2_weights: torch.Tensor,  # [num_experts_per_rank, hidden, ih] BF16
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Channel-wise INT8 quantization for MegaMoE weights (W8A8-INT8).

    Uses symmetric per-channel quantization with scale = amax / 127.0,
    matching DeepEP's _quantize_low_latency_layered quant_type=1 convention.

    Returns:
      l1_w_int8: [num_experts_per_rank, 2*ih, hidden] INT8
      l1_w_sf:   [num_experts_per_rank, 2*ih] FP32 (per-channel scale)
      l2_w_int8: [num_experts_per_rank, hidden, ih] INT8
      l2_w_sf:   [num_experts_per_rank, hidden] FP32 (per-channel scale)
    """
    def quantize_channelwise(w: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # w: [E, N, K] BF16
        # Per-channel scale: amax over K, one scale per (E, N)
        amax = w.abs().amax(dim=-1, keepdim=True).clamp(min=1e-10)  # [E, N, 1]
        scale = amax / 127.0  # [E, N, 1]
        w_int8 = torch.round(w / scale).clamp(-127.0, 127.0).to(torch.int8)
        return w_int8, scale.squeeze(-1).contiguous()

    l1_w_int8, l1_w_sf = quantize_channelwise(l1_weights)
    l2_w_int8, l2_w_sf = quantize_channelwise(l2_weights)
    return l1_w_int8, l1_w_sf, l2_w_int8, l2_w_sf


def interleave_gate_up_weights(
    l1_weights: torch.Tensor,  # [E, 2*ih, K] BF16
) -> torch.Tensor:
    """Interleave gate/up rows with granularity 8 in the N (output) dimension.

    Input layout (separated halves):
      rows [0, ih)       = gate weights
      rows [ih, 2*ih)    = up weights

    Output layout (interleaved, granularity 8):
      rows [0, 8)        = gate[0:8]
      rows [8, 16)       = up[0:8]
      rows [16, 24)      = gate[8:16]
      rows [24, 32)      = up[8:16]
      ...

    This matches NV SM100's granularity-8 interleaving, enabling per-tile
    SwiGLU fusion in the L1 GEMM epilogue.
    """
    E, N, K = l1_weights.shape
    assert N % 2 == 0, f"N must be even, got {N}"
    ih = N // 2
    assert ih % 8 == 0, f"intermediate_hidden must be divisible by 8, got {ih}"
    gate = l1_weights[:, :ih, :]  # [E, ih, K]
    up = l1_weights[:, ih:, :]    # [E, ih, K]
    # Reshape to groups of 8, stack gate/up, then interleave
    gate = gate.reshape(E, ih // 8, 8, K)
    up = up.reshape(E, ih // 8, 8, K)
    # Stack: [E, ih//8, 2, 8, K] → [E, ih//8, 16, K] → [E, 2*ih, K]
    interleaved = torch.stack([gate, up], dim=2)  # [E, ih//8, 2, 8, K]
    interleaved = interleaved.reshape(E, 2 * ih, K)
    return interleaved.contiguous()


def interleave_gate_up_scales(
    l1_scales: torch.Tensor,  # [E, 2*ih] FP32
) -> torch.Tensor:
    """Interleave gate/up per-channel scales with granularity 8.

    Must match the weight interleaving from interleave_gate_up_weights.
    """
    return interleave_gate_up_weights(l1_scales.unsqueeze(-1)).squeeze(-1)


def tile256_gate_up(x: torch.Tensor) -> torch.Tensor:
    """Rearrange separated gate|up into per-tile [gate 256 | up 256].

    Axis 1 of the input is [0, IH) gate and [IH, N) up. Each 512-wide tile of
    the result is gate then the paired up columns. All W4A8 BM paths support
    this layout; L2 down weights do not use it.

    Works for 2D [E, N] (e.g. per-channel scales) and 3D [E, N, K].
    """
    e, n = x.shape[:2]
    if n % 512 != 0:
        raise ValueError(f"N={n} must be a multiple of 512")
    ih = n // 2
    if ih % 256 != 0:
        raise ValueError(f"IH={ih} must be a multiple of 256")
    tiles = n // 512
    tail = x.shape[2:]
    gate = x[:, :ih].reshape(e, tiles, 256, *tail)
    up = x[:, ih:].reshape(e, tiles, 256, *tail)
    return torch.cat([gate, up], dim=2).reshape(e, n, *tail).contiguous()


def _transform_w4a8_weights_for_mega_moe(
    l1_weights,
    l2_weights,
    tile256: bool,
) -> Tuple:
    """W4A8 twin of transform_weights_for_mega_moe.

    Input is the quantized u4 weight ``[E, N, K]`` (int8/uint8, one 4-bit value
    per byte, 0..15) plus its per-channel scale, i.e. the same
    ``(weight, scale)`` contract as the W8A8 entry. Output is the HIPC N32
    packed ``[E, N, K/2]`` int8 tensor the kernel indexes directly.

    ``tile256`` (V4.1 default True) reorders L1 gate/up into per-512-column
    [gate 256 | up 256] tiles and applies the same reorder to the L1 scale.
    BM16/32/64 launches share this layout by default. ``tile256=False`` pairs
    with W4A8_BM=16/32 and W4A8_L1_LAYOUT=plain (or a plain reference kernel).
    L2 never needs the reorder.
    """
    from deepgemm.group_gemm_weight_pack import (
        pack_w4a8_moe_hipc_weight,
        pack_w4a8_weight_k_contiguous,
    )

    l1_sf = l2_sf = None
    if isinstance(l1_weights, tuple):
        l1_weights, l1_sf = l1_weights
    if isinstance(l2_weights, tuple):
        l2_weights, l2_sf = l2_weights

    def _pack(w: torch.Tensor) -> torch.Tensor:
        if w.dtype not in (torch.int8, torch.uint8):
            raise TypeError(
                "W4A8 weights must be quantized u4 as int8/uint8, got "
                f"{w.dtype}. Quantize before calling transform_weights_for_mega_moe."
            )
        if w.dim() != 3:
            raise ValueError(f"W4A8 weight must be [E, N, K], got {tuple(w.shape)}")
        packed_k = pack_w4a8_weight_k_contiguous(w.contiguous())
        # The HIPC N32 shuffle rewrites storage in place.
        return pack_w4a8_moe_hipc_weight(packed_k.clone())

    if tile256:
        if l1_sf is not None:
            l1_sf = tile256_gate_up(l1_sf)
        l1_weights = tile256_gate_up(l1_weights)
    l1_packed = _pack(l1_weights)
    l2_packed = _pack(l2_weights)
    layout = "hipc_n32_tile256" if tile256 else "hipc_n32_plain"
    stamp_weight_layout(l1_packed, layout)
    stamp_weight_layout(l2_packed, layout)

    if l1_sf is None and l2_sf is None:
        return l1_packed, l2_packed
    return (l1_packed, l1_sf), (l2_packed, l2_sf)


def _transform_wfp4a8_weights_for_mega_moe(
    l1_weights,
    l2_weights,
) -> Tuple:
    """Pack [E, N, K/2] uint8 FP4 E2M1 weights into 7D GUPAIR + FAST5 + lit=1 layout.

    - L1 weights: paired [Gate16, Up16] per n32 block + FAST5 byte encoding.
    - L1 scales: reordered to [E, IH/16, 2, 16] (flattened to [E, 2*IH]) and scaled by 64.0f.
    - L2 weights: 8-contiguous-col pair per n32 block + FAST5 byte encoding.
    - L2 scales: scaled by 64.0f (compensates exact 2^-6 FAST5 FP8 exponent shift).
    """
    from deepgemm.group_gemm_weight_pack import pack_fp4_weight_pair32

    l1_sf = l2_sf = None
    if isinstance(l1_weights, tuple):
        l1_weights, l1_sf = l1_weights
    if isinstance(l2_weights, tuple):
        l2_weights, l2_sf = l2_weights

    l1_packed = pack_fp4_weight_pair32(l1_weights, gate_up_pair=True)
    l2_packed = pack_fp4_weight_pair32(l2_weights, gate_up_pair=False)
    stamp_weight_layout(l1_packed, WFP4A8_DECODE_WEIGHT_LAYOUT)
    stamp_weight_layout(l2_packed, WFP4A8_DECODE_WEIGHT_LAYOUT)
    if l1_sf is None and l2_sf is None:
        return l1_packed, l2_packed
    if l1_sf is not None:
        e, two_ih = l1_sf.shape
        ih = two_ih // 2
        l1_sf = (
            l1_sf.contiguous()
            .view(e, 2, ih // 16, 16)
            .permute(0, 2, 1, 3)
            .contiguous()
            .view(e, two_ih)
            * 64.0
        )
    if l2_sf is not None:
        l2_sf = (l2_sf.contiguous() * 64.0)
    return (l1_packed, l1_sf), (l2_packed, l2_sf)


def _transform_w4a8_decode_weights(l1_weights, l2_weights, signed_nibble):
    """Pack original [E,N,K] nibbles and channel scales; returned scales are /16.

    signed_nibble=False matches the legacy W4A8 u4-8 input convention.
    signed_nibble=True accepts two's-complement s4 nibbles (0..15).
    """
    from deepgemm.group_gemm_weight_pack import pack_int4_weight_pair32
    packed = []
    for value, gate_up in ((l1_weights, True), (l2_weights, False)):
        if not isinstance(value, tuple) or len(value) != 2:
            raise ValueError("W4A8 decode packing requires (nibbles, channel_scale) tuples")
        weight, scale = value
        if weight.dtype not in (torch.uint8, torch.int8):
            raise TypeError("W4A8 decode weights must contain INT4 nibbles as uint8/int8")
        w, sf = pack_int4_weight_pair32(weight.to(torch.uint8), scale,
                                        gate_up_pair=gate_up, signed_nibble=signed_nibble)
        stamp_weight_layout(w, _W4A8_DECODE_LAYOUT)
        packed.append((w, sf.reshape(sf.size(0), -1)))
    return tuple(packed)


def transform_weights_for_mega_moe(
    l1_weights,
    l2_weights,
    mode: str = "w8a8",
    tile256: bool = True,
    weight_layout: Optional[str] = None,
    decode: Optional[bool] = None,
    signed_nibble: bool = False,
    num_max_tokens_per_rank: int = 0,
    num_topk: int = 0,
    peer_memory_mode: Optional[str] = None,
) -> Tuple:
    """Transform quantized weights into the MegaMoE kernel layout.

    W4A8 decode=True / weight_layout="int4_pair32_gupair_fast3" packs original
    [E,N,K] nibble/scale tuples and returns paired FP32 scales already divided
    by 16. signed_nibble=False accepts u4-8; True accepts signed s4 nibbles.
    For automatic W4A8 init policy lookup, supply the same capacity, topk
    and transport used for the buffer. Without a capacity hint, the legacy
    layout remains the default unless decode or FAST3 is explicitly selected.

    Signature and return convention are unchanged.  Which BYTE LAYOUT is
    produced is decided by the same env/capacity+shape predicate as the
    SymmBuffer, so the caller stays unaware:

      decode selected (explicit MEGAMOE_W8A8_DECODE_OPT_ENABLE=1, or auto when the
        recorded capacity is <= threshold) and this model shape has a compiled
        decode instance -> 7D pair32 [E, K/64, N/32, 2, 4, 16, 16] with the
        gate/up halves SEPARATED (what the decode phased tile consumes).
      otherwise          -> Marlin w6 [E, K/64, N/16, 4, 16, 16] with gate/up
        interleaved at granularity 8 (what the unified LL/HT kernels consume).

    The capacity hint comes from ``set_megamoe_w8a8_decode_opt_max_tokens`` (or a
    SymmBuffer that was created first). Without a hint, FP8 assumes a capacity
    of 256, and INT8 retains W6 unless decode is explicitly enabled.

    Args:
      l1_weights: [E, 2*ih, K] FP8/INT8, bare or ``(weight, scale)`` tuple.
      l2_weights: [E, hidden, ih] FP8/INT8, bare or ``(weight, scale)`` tuple.

    ``mode="w4a8"`` switches to the W4A8 pack (u4 -> HIPC N32, no Marlin w6)
    and returns the same ``((w, sf), (w, sf))`` shape.

    Returns:
      ``((l1_w, l1_sf), (l2_w, l2_sf))`` for tuple inputs, or
      ``(l1_w, l2_w)`` for bare-tensor inputs.
    """
    if mode == "w4a8":
        w1 = l1_weights[0] if isinstance(l1_weights, tuple) else l1_weights
        contract = _resolve_w4a8_init_contract(
            decode, weight_layout, num_max_tokens_per_rank, num_topk,
            int(w1.size(2)), int(w1.size(1)) // 2, _peer_memory_mode(peer_memory_mode),
        )
        if contract.weight_layout == _W4A8_DECODE_LAYOUT:
            return _transform_w4a8_decode_weights(l1_weights, l2_weights, signed_nibble)
        if weight_layout is not None or num_max_tokens_per_rank > 0 or os.environ.get("W4A8_L1_LAYOUT"):
            tile256 = contract.weight_layout == "hipc_n32_tile256"
        return _transform_w4a8_weights_for_mega_moe(l1_weights, l2_weights, tile256)
    if mode == "wfp4a8":
        return _transform_wfp4a8_weights_for_mega_moe(l1_weights, l2_weights)
    if mode != "w8a8":
        raise ValueError(f"unsupported MegaMoE mode={mode!r}")

    l1_sf = l2_sf = None
    if isinstance(l1_weights, tuple):
        l1_weights, l1_sf = l1_weights
    if isinstance(l2_weights, tuple):
        l2_weights, l2_sf = l2_weights

    is_int8 = l1_weights.dtype == torch.int8
    has_capacity = not is_int8 or _DECODE_PHASED_MAX_TOKENS_HINT is not None
    force_decode = os.environ.get("MEGAMOE_W8A8_DECODE_OPT_ENABLE", "").strip() == "1"
    use_decode_pack = (
        (has_capacity or force_decode)
        and decode_phased_build_enabled()
        and _weight_shape_is_decode_capable(l1_weights, l2_weights)
    )

    if use_decode_pack:
        # The decode tile consumes separated gate/up halves, so the weights and
        # their per-channel scales are packed as-is (NO granularity-8
        # interleave -- that is a w6-only convention).
        from deepgemm.group_gemm_weight_pack import pack_fp8_weight_pair32, pack_i8_weight_pair32
        pack = pack_i8_weight_pair32 if is_int8 else pack_fp8_weight_pair32
        l1_packed = pack(l1_weights.contiguous().clone())
        l2_packed = pack(l2_weights.contiguous().clone())
        if l1_sf is None and l2_sf is None:
            return l1_packed, l2_packed
        return (l1_packed, l1_sf), (l2_packed, l2_sf)

    # Both FP8 and INT8 unified kernels consume w6. The generic contiguous
    # GEMM packers produce pair32 for the phased decode layout.
    from deepgemm.m_group_gemm import pack_int8_weight_w6_ll as marlin_pack

    # L1: interleave gate/up (granularity 8) so each BLOCK_N tile holds
    # equal gate/up columns -> per-tile SwiGLU in the L1 epilogue.
    l1_w6 = marlin_pack(interleave_gate_up_weights(l1_weights).contiguous().clone())
    if l1_sf is not None:
        l1_sf = interleave_gate_up_scales(l1_sf)
    l2_w6 = marlin_pack(l2_weights.contiguous().clone())

    if l1_sf is None and l2_sf is None:
        return l1_w6, l2_w6
    return (l1_w6, l1_sf), (l2_w6, l2_sf)


# DG_MEGA_TOPK_STATS=<dir>: per-call topk send histogram capture.
# Each fp8_mega_moe call appends (num_tokens, num_experts, bincount) rows;
# flushed every 512 calls to <dir>/topk_rank<r>_<seq>.pt. Summing the same
# call index across rank files yields the true per-expert recv counts.
_MEGA_TOPK_STATS_DIR = os.environ.get("DG_MEGA_TOPK_STATS", "")
_topk_stats_rows = []
_topk_stats_seq = 0


def _flush_topk_stats(sym_buffer: "SymmBuffer") -> None:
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


import atexit as _atexit

_TOPK_STATS_RANK = [0]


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


_W4A8_SF_DIV16_CACHE: dict = {}
_W4A8_SF_DIV16_KEYS: list = []


def _w4a8_sf_div16(sf: torch.Tensor) -> torch.Tensor:
    """``sf / 16`` built once per weight tensor.

    The W4A8 kernel stores with DIV_ACC16=false, so it consumes /16 scales. The
    host used to rebuild those two tensors (2 elementwise kernels + 2
    allocations) on every launch; the weights only change at init, so cache them
    here instead. Keyed on the storage pointer + version counter so an in-place
    update of the caller's tensor still refreshes the copy. The cache holds a
    few entries (l1 and l2 scales are requested alternately, so a single slot
    would thrash and never hit).
    """
    ver = -1 if sf.is_inference() else sf._version
    key = (sf.data_ptr(), ver, tuple(sf.shape), sf.dtype)
    cached = _W4A8_SF_DIV16_CACHE.get(key)
    if cached is not None:
        if os.environ.get("DG_SF_DIV16_LOG") == "1":
            print(f"[sf_div16] HIT  ptr={key[0]:#x} ver={key[1]}", flush=True)
        return cached
    div = (sf / 16.0).contiguous()
    _W4A8_SF_DIV16_CACHE[key] = div
    _W4A8_SF_DIV16_KEYS.append(key)
    while len(_W4A8_SF_DIV16_KEYS) > 4:
        _W4A8_SF_DIV16_CACHE.pop(_W4A8_SF_DIV16_KEYS.pop(0), None)
    if os.environ.get("DG_SF_DIV16_LOG") == "1":
        print(f"[sf_div16] MISS ptr={key[0]:#x} ver={key[1]}", flush=True)
    return div


def _w4a8_sf_div16_pair(l1_sf: torch.Tensor, l2_sf: torch.Tensor):
    """(l1/16, l2/16) for the launcher, or (None, None) to make it divide.

    DG_SF_DIV16_OFF=1 keeps the old behaviour (host divides on every launch) so
    the two paths can be A/B'd without rebuilding.
    """
    if os.environ.get("DG_SF_DIV16_OFF") == "1":
        return None, None
    return _w4a8_sf_div16(l1_sf), _w4a8_sf_div16(l2_sf)


def _w4a8_mega_moe(
    y: torch.Tensor,
    l1_weights,
    l2_weights,
    sym_buffer: "SymmBuffer",
    activation_clamp: float,
    fast_math: bool,
    is_int8: bool,
    l1_weights_sf: Optional[torch.Tensor],
    l2_weights_sf: Optional[torch.Tensor],
    num_experts: Optional[int],
    num_topk: Optional[int],
    tactic: Optional[MoeTactic] = None,
    kernel_handle: Optional[int] = None,
    launch_config=None,
    decode: Optional[bool] = None,
    tokens_all_ranks: int = -1,
):
    """W4A8 arm of fp8_mega_moe with a small-token BM heuristic.

    The host defaults to grid = 3 x device CU (up to 240 CTAs), overridable
    with W4A8_GRID. W4A8_NDISP sets the runtime dispatch CTA count (default 48).
    E/P split is also runtime; L1 quant groups remain specialized, L2 tail is
    48, and spin diagnostics are disabled.

    H=5120/IH=2304/topk=6 with 8 ranks and 384 experts selects BM16 for
    actual local T<=96 (including zero); otherwise BM64. Buffer capacity
    does not affect this choice. W4A8_BM=16/32/64 overrides the heuristic;
    16/32 support this H/IH/topk with grid=64/dispatch=2 and per-token scales.
    Grid, NGROUP and pre-pull overrides apply only to BM64. W4A8_L1_LAYOUT
    defaults to tile256 (all BMs); plain is also supported for BM16/32 and
    requires weights AND scales from transform_weights_for_mega_moe(tile256=False).
    The selector must match the supplied packing; launch does not repack.
    """
    if not hasattr(_C, "w4a8_mega_moe"):
        raise RuntimeError(
            "W4A8 MegaMoE is not in this build. Rebuild without "
            "DG_MEGA_BUILD_W4A8=0."
        )
    if getattr(sym_buffer, "mode", "w8a8") != "w4a8":
        raise RuntimeError(
            "W4A8 launch needs a SymmBuffer created with mode='w4a8' "
            "(its local layout carries the per-CTA L2 tile and L1 park areas)."
        )
    if is_int8:
        raise ValueError(
            "mode='w4a8' consumes packed u4 weights; do not also pass is_int8=True"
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
    selected = bool(getattr(sym_buffer, "w4a8_decode", False))
    if decode is not None and bool(decode) != selected:
        raise ValueError("W4A8 decode selection must match the SymmBuffer allocation")
    if selected:
        if (num_experts, num_topk) != (sym_buffer.num_experts, sym_buffer.num_topk):
            raise ValueError("W4A8 decode topology must match the SymmBuffer")
        verify_weight_layout(l1_weights, _W4A8_DECODE_LAYOUT, "l1_weights")
        verify_weight_layout(l2_weights, _W4A8_DECODE_LAYOUT, "l2_weights")
        dispatcher = sym_buffer.dispatcher
        if dispatcher.has_env_override:
            if tactic is not None and kernel_handle is not None:
                raise ValueError("Pass either tactic or kernel_handle/launch_config")
            tactic = dispatcher.select(int(y.size(0)), tokens_all_ranks)
            kernel_handle, launch_config = None, None
        if kernel_handle is not None:
            if tactic is not None:
                raise ValueError("Pass either tactic or kernel_handle/launch_config")
            launch_args = (int(kernel_handle), launch_config or _C.build_mega_moe_launch_config("w4a8", {}))
        else:
            if launch_config is not None:
                raise ValueError("launch_config requires kernel_handle")
            if tactic is None:
                tactic = dispatcher.select(int(y.size(0)), tokens_all_ranks)
            launch_args = ((tactic.kernel_handle, tactic.launch_config) if tactic.kernel_handle >= 0 else ())
        _C.w4a8_decode(
            y, l1_weights, l2_weights, l1_weights_sf, l2_weights_sf,
            sym_buffer.buffer, sym_buffer.local_buffer,
            sym_buffer.handle.buffer_ptrs, sym_buffer.handle.signal_ptrs,
            sym_buffer.group.rank(), sym_buffer.num_max_tokens_per_rank,
            num_experts, num_topk, activation_clamp, fast_math, *launch_args)
        return
    if tactic is not None or kernel_handle is not None or launch_config is not None:
        raise ValueError("W4A8 kernel_handle/tactic selection requires a decode SymmBuffer")
    if l1_weights.dim() != 3 or l2_weights.dim() != 3:
        raise ValueError(
            "W4A8 weights must be the [E, N, K/2] HIPC N32 tensors returned by "
            "transform_weights_for_mega_moe(mode='w4a8')"
        )

    hang_fix = getattr(sym_buffer, "_w4a8_hang_fix", None)
    if hang_fix is not None:
        if num_experts != sym_buffer.num_experts or num_topk != sym_buffer.num_topk:
            raise ValueError("W4A8_HANG_FIX launch must match the buffer expert/topk configuration")
        hang_fix.launch(y, l1_weights, l2_weights,
                        _w4a8_sf_div16(l1_weights_sf), _w4a8_sf_div16(l2_weights_sf),
                        activation_clamp, fast_math)
        return

    _C.w4a8_mega_moe(
        y,
        l1_weights,
        l2_weights,
        l1_weights_sf,
        l2_weights_sf,
        sym_buffer.buffer,
        sym_buffer.local_buffer,
        sym_buffer.handle.buffer_ptrs,
        sym_buffer.handle.signal_ptrs,
        sym_buffer.group.rank(),
        sym_buffer.num_max_tokens_per_rank,
        num_experts,
        num_topk,
        activation_clamp,
        fast_math,
        *_w4a8_sf_div16_pair(l1_weights_sf, l2_weights_sf),
    )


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
    tactic: Optional[MoeTactic] = None,
):
    """Launch channelwise WFP4A8 decode using a registered kernel."""
    if getattr(sym_buffer, "mode", None) != "wfp4a8":
        raise ValueError("WFP4A8 launch requires a WFP4A8 SymmBuffer")
    if isinstance(l1_weights, tuple):
        l1_weights, l1_weights_sf = l1_weights
    if isinstance(l2_weights, tuple):
        l2_weights, l2_weights_sf = l2_weights
    if l1_weights_sf is None or l2_weights_sf is None:
        raise ValueError("weight scales required: pass (w, sf) tuples or *_sf kwargs")
    if num_experts is None:
        num_experts = sym_buffer.num_experts
    if num_topk is None:
        num_topk = sym_buffer.num_topk
    if (num_experts, num_topk) != (sym_buffer.num_experts, sym_buffer.num_topk):
        raise ValueError("WFP4A8 launch topology must match the SymmBuffer")

    dispatcher = sym_buffer.dispatcher
    verify_weight_layout(l1_weights, dispatcher.contract.weight_layout, "l1_weights")
    verify_weight_layout(l2_weights, dispatcher.contract.weight_layout, "l2_weights")
    if dispatcher.has_env_override or tactic is None:
        tactic = dispatcher.select(int(y.size(0)))
    launch_args = (
        (tactic.kernel_handle, tactic.launch_config) if tactic.kernel_handle >= 0 else ()
    )
    _C.wfp4a8_mega_moe(
        y, l1_weights, l2_weights, l1_weights_sf, l2_weights_sf,
        sym_buffer.buffer, sym_buffer.local_buffer,
        sym_buffer.handle.buffer_ptrs, sym_buffer.handle.signal_ptrs,
        sym_buffer.group.rank(), sym_buffer.num_max_tokens_per_rank,
        num_experts, num_topk, activation_clamp, fast_math, *launch_args,
    )


def fp8_mega_moe(
    y: torch.Tensor,                    # [num_tokens, hidden] BF16 output
    l1_weights,                         # (w6, sf) tuple or bare w6 tensor
    l2_weights,                         # (w6, sf) tuple or bare w6 tensor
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
    tactic: Optional[MoeTactic] = None,
    kernel_handle: Optional[int] = None,
    launch_config=None,
    decode: Optional[bool] = None,
):
    """Launch fused FP8/INT8 MegaMoE (unified LL/HT entry).

    A W4A8 SymmBuffer created with decode=True selects registered FAST3 decode
    tiles. Pass tactic=buffer.dispatcher.make_tactic(kernel_id), or a resolved
    kernel_handle plus launch_config, to select a Step 1D tile explicitly.
    The decode argument, when supplied here, must match the buffer selection.

    NV-style single entry for all token counts: the C++ launcher picks
    the GEMM family and block-M from the expected tokens per expert --
    expected >= DG_MEGA_HT_EXPECTED (default 24, equivalent to the old
    DG_MEGA_HT_THRESHOLD=192 capacity gate on the 8-rank shape) selects
    the HT family (BM64/BM128), below selects LL (BM16/32).  Selection
    is receiver-local: ranks may pick different families/tiles under
    imbalanced loads.  Both families consume the same Marlin w6 weight
    layout [E, K/64, N/16, 4, 16, 16] produced by
    ``transform_weights_for_mega_moe`` (a flat 3D view of the same
    storage is also accepted).

    Config-selection token source (for expected tokens/expert):
      - tokens_all_ranks >= 0: exact cross-rank token total (explicit).
      - DG_MEGA_CFG_ALLGATHER=1: gathered automatically inside this call.
      - default: this rank's actual num_tokens (same as NV).
      - DG_MEGA_CFG_ACTUAL=0: num_max_tokens_per_rank (capacity upper bound).

    Args:
      y:               output [num_tokens, hidden] BF16
      l1_weights:      gate/up projection -- (w6, sf) tuple from
                       transform_weights_for_mega_moe, or a bare w6
                       [E, K/64, N/16, 4, 16, 16] tensor (then pass
                       l1_weights_sf explicitly)
      l2_weights:      down projection -- same convention as l1_weights
      sym_buffer:      SymmBuffer (HIP IPC symmetric buffer); num_experts
                       and num_topk are taken from it unless overridden
      activation_clamp: SwiGLU input clamp (default 10.0; inf = no clamp).
                       Gate is upper-clamped; up is clamped symmetrically.
      fast_math:       use fast math (expf, fast_rcp)
      is_int8:         if True, use W8A8-INT8 (int8 MMA + int8 quant);
                       if False, use W8A8-FP8 (fp8 MMA + fp8 quant)
      l1_weights_sf:   per-channel scale [E_per_rank, 2*ih] FP32
                       (only needed with bare-tensor weights)
      l2_weights_sf:   per-channel scale [E_per_rank, hidden] FP32
      num_experts:     total experts across all ranks
                       (default: sym_buffer.num_experts)
      num_topk:        top-k value (default: sym_buffer.num_topk)
      mode:            "w8a8" (default) or "w4a8". The W4A8 path consumes the
                       HIPC N32 packed weights from
                       ``transform_weights_for_mega_moe(mode="w4a8")`` and
                       requires a SymmBuffer built with ``mode="w4a8"``.
                       The W4A8 BM=64 fused kernel uses the same BF16 gate/up
                       rounding, input clamp and ``fast_math`` selection as
                       the W8A8 SwiGLU helper.
    """
    if mode == "w4a8":
        _w4a8_mega_moe(
            y, l1_weights, l2_weights, sym_buffer,
            activation_clamp, fast_math,
            is_int8, l1_weights_sf, l2_weights_sf, num_experts, num_topk,
            tactic, kernel_handle, launch_config, decode, tokens_all_ranks,
        )
        return
    if mode == "wfp4a8":
        if is_int8:
            raise ValueError("WFP4A8 uses FP8 activations")
        wfp4a8_mega_moe(
            y, l1_weights, l2_weights, sym_buffer, activation_clamp, fast_math,
            l1_weights_sf, l2_weights_sf, num_experts, num_topk,
        )
        return
    if mode != "w8a8":
        raise ValueError(f"unsupported MegaMoE mode={mode!r}")

    if isinstance(l1_weights, tuple):
        l1_weights, l1_weights_sf = l1_weights
    if isinstance(l2_weights, tuple):
        l2_weights, l2_weights_sf = l2_weights
    if num_experts is None:
        num_experts = sym_buffer.num_experts
    if num_topk is None:
        num_topk = sym_buffer.num_topk
    assert l1_weights_sf is not None and l2_weights_sf is not None, \
        "weight scales required: pass (w, sf) tuples or *_sf kwargs"
    # The decode backend consumes the 7D pair32 packing (selected by the same
    # capacity/env+shape predicate inside transform_weights_for_mega_moe), the
    # unified flow the Marlin w6 packing.  A mismatch means the buffer and the
    # weight pack saw different env/capacity/shape state -- catch it here
    # instead of launching on garbage.
    decode_buffer = bool(getattr(sym_buffer, "decode", False))
    pair32_weights = (l1_weights.dim() == 7 and l2_weights.dim() == 7)
    if pair32_weights and not decode_buffer:
        raise RuntimeError(
            "pair32 (7D) MegaMoE weights were packed for the decode phased "
            "kernel, but this SymmBuffer has no decode tail. Make sure "
            "MEGAMOE_W8A8_DECODE_OPT_ENABLE / MEGAMOE_W8A8_DECODE_OPT_THRESHOLD, "
            "num_max_tokens_per_rank and the model shape / topk / expert count "
            "match between SymmBuffer creation and weight packing, or re-pack "
            "with MEGAMOE_W8A8_DECODE_OPT_ENABLE=0 for the unified LL/HT path.")
    if (not pair32_weights) and decode_buffer:
        print("[megamoe] decode SymmBuffer with w6 (6D) weights: falling back "
              "to the unified LL path.  If the weights were packed before the "
              "SymmBuffer existed, call set_megamoe_w8a8_decode_opt_max_tokens() with "
              "the same capacity beforehand (or create the SymmBuffer first).",
              flush=True)
    if tokens_all_ranks < 0 and _MEGA_CFG_ALLGATHER:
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
        sym_buffer.local_buffer,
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
    )


def mega_moe_preprocess(
    x_bf16: torch.Tensor,
    topk_idx: torch.Tensor,
    topk_weights: torch.Tensor,
    sym_buffer: "SymmBuffer",
    num_tokens: int,
    is_int8: bool = False,
    mode: str = "w8a8",
):
    """Fused bf16 -> FP8/INT8 channelwise quantization + topk copy into sym buffer.

    Replaces the separate PyTorch quantization + copy_ calls with a single
    HIP kernel (mega_moe_preprocess_kernel) that:
      1. Computes per-row amax and scale (amax / 448.0 for FP8, amax / 127.0 for INT8)
      2. Quantizes bf16 input to FP8 e4m3fn or signed INT8
      3. Copies topk_idx and topk_weights into sym buffer
      4. Writes quantized data, scale, topk into sym_buffer directly

    Args:
      x_bf16:       input [num_tokens, hidden] BF16
      topk_idx:     [num_tokens, topk] int64 or int32
      topk_weights: [num_tokens, topk] float32 or bfloat16
      sym_buffer:   SymmBuffer (HIP IPC symmetric buffer)
      num_tokens:   number of tokens to process
      is_int8:      if True, quantize to signed INT8 (W8A8-INT8);
                    if False, quantize to FP8 E4M3 (W8A8-FP8)
      mode:         "w8a8" (default) or "w4a8". The W4A8 path uses its own
                    kernel: scale = max(amax, 1e-4) / 127 with nearbyintf
                    rounding, which differs from the W8A8 is_int8 constants
                    (1e-6 / rintf) -- do not substitute one for the other.
    """
    if mode == "w4a8":
        if not hasattr(_C, "mega_moe_preprocess_int8"):
            raise RuntimeError(
                "W4A8 MegaMoE is not in this build. Rebuild without "
                "DG_MEGA_BUILD_W4A8=0."
            )
        if getattr(sym_buffer, "mode", "w8a8") != "w4a8":
            raise RuntimeError(
                "mega_moe_preprocess(mode='w4a8') needs a SymmBuffer created "
                "with mode='w4a8'; writing INT8 activations into the W8A8 "
                "buffer would silently feed FP8-scaled data to the kernel."
            )
        hang_fix = getattr(sym_buffer, "_w4a8_hang_fix", None)
        if hang_fix is not None:
            # Prepare waits for peer retirement before preprocessing overwrites
            # this slot's inputs. Launch consumes the same selected slot.
            sym_buffer = hang_fix.begin()
        pdl_flag = None
        if (
            getattr(sym_buffer, "_pdl_preproc_flag", None) is not None
            and hasattr(_C, "w4a8_hygon_pdl_preproc_active")
            and _C.w4a8_hygon_pdl_preproc_active(int(num_tokens))
        ):
            pdl_flag = sym_buffer._pdl_preproc_flag
        _C.mega_moe_preprocess_int8(
            x_bf16,
            topk_idx,
            topk_weights,
            sym_buffer.x,
            sym_buffer.x_sf,
            sym_buffer.topk_idx,
            sym_buffer.topk_weights,
            int(num_tokens),
            pdl_flag,
        )
        return
    if mode not in ("w8a8", "wfp4a8"):
        raise ValueError(f"unsupported MegaMoE preprocess mode={mode!r}")
    if mode == "wfp4a8" and (is_int8 or sym_buffer.mode != "wfp4a8"):
        raise ValueError("WFP4A8 preprocessing requires FP8 activations and a WFP4A8 SymmBuffer")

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
