# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: MIT

"""Shared infrastructure for MegaMoE precision modules (W8A8, W4A8, WFP4A8).

Provides:
  - Native extension handle (_C) and platform/architecture checks
  - Peer-memory transport validation (HIP IPC vs HIP fabric)
  - SymmBuffer communication base class with backward-compatible mode dispatch
  - Shared 4-bit HIPC N32 weight packing helpers (tile256_gate_up, _pack_4bit_hipc_weights)
"""

import os
import sys
from types import SimpleNamespace
from typing import Optional, Tuple

import torch
import torch.distributed as dist

try:
    import deepgemm.mega._C as _C
    _MEGA_EXT_AVAILABLE = True
except ImportError:
    _C = None
    _MEGA_EXT_AVAILABLE = False

_ORIG_C = _C


def _get_native(local_c=_ORIG_C):
    """Resolve the active native _C module, honoring monkeypatches on any alias."""
    if local_c is not _ORIG_C:
        return local_c
    if _C is not _ORIG_C:
        return _C
    mega_moe_mod = sys.modules.get("deepgemm.mega.mega_moe")
    if mega_moe_mod is not None:
        mod_c = getattr(mega_moe_mod, "_C", _ORIG_C)
        if mod_c is not _ORIG_C:
            return mod_c
    return _C


def _ext_available(local_c=_ORIG_C) -> bool:
    return _get_native(local_c) is not None


_DEFAULT_LAUNCH_CONFIG = (
    _C.MegaMoeLaunchConfig() if (_MEGA_EXT_AVAILABLE and hasattr(_C, "MegaMoeLaunchConfig")) else None
)

# W4A8 BM64 shares one compiled kernel across runtime grid/dispatch counts.
# The host defaults to 3 x device CU and checks scratch capacity and residency.
_MEGA_SUPPORTED_ARCHS = ("gfx938", "gfx936")


def _is_hip_backend() -> bool:
    return torch.version.hip is not None


def _align(x: int, alignment: int) -> int:
    return (x + alignment - 1) // alignment * alignment


def _mega_arch_supported(supported_archs=_MEGA_SUPPORTED_ARCHS) -> bool:
    if not _is_hip_backend() or not torch.cuda.is_available():
        return False
    arch = getattr(
        torch.cuda.get_device_properties(torch.cuda.current_device()),
        "gcnArchName", "") or ""
    return arch.split(":")[0].strip() in supported_archs


def _require_mega_support(mode: str, local_c=_ORIG_C) -> None:
    archs = ("gfx938",) if mode == "wfp4a8" else _MEGA_SUPPORTED_ARCHS
    if not _ext_available(local_c) or not _mega_arch_supported(archs):
        raise RuntimeError(
            f"deepgemm.mega (MegaMoE) mode={mode!r} is not supported on this platform. "
            f"The fused kernels for this mode require HCU {' / '.join(archs)}."
        )


def _gather_tokens_all_ranks(sym_buffer: "SymmBuffer", num_tokens: int) -> int:
    """All-gather actual token counts across ranks; returns the global sum."""
    local = torch.tensor([num_tokens], dtype=torch.int64, device="cuda")
    out = torch.zeros(sym_buffer.group.size(), dtype=torch.int64,
                      device=local.device)
    dist.all_gather_into_tensor(out, local, group=sym_buffer.group)
    return int(out.sum().item())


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


def _require_fabric_support(local_c=_ORIG_C) -> None:
    """Fail loudly if the installed extension predates HIP fabric support."""
    native = _get_native(local_c)
    if not hasattr(native, "allocate_hip_fabric_buffer"):
        raise RuntimeError(
            f"{_PEER_MEMORY_ENV}=rpc requires a MegaMoE extension with HIP "
            "fabric peer-memory support. Rebuild and reinstall the wheel; "
            "the installed _C extension has no fabric buffer bindings."
        )


def _validated_transport(mode: str, override: Optional[str], local_c=_ORIG_C) -> str:
    _require_mega_support(mode, local_c=local_c)
    if not _is_hip_backend():
        raise RuntimeError("deepgemm.mega is the HIP/HCU MegaMoE package")
    transport = _peer_memory_mode(override)
    if transport == _PEER_MEMORY_FABRIC:
        _require_fabric_support(local_c=local_c)
    return transport


# ---------------------------------------------------------------------------
# Shared 4-bit weight layout helpers (used by both W4A8 and WFP4A8).
# ---------------------------------------------------------------------------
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


def _pack_4bit_hipc_weights(
    l1_weights,
    l2_weights,
    tile256: bool,
    *,
    weight_label: str = "W4A8",
    entry_name: str = "transform_weights_for_mega_moe",
) -> Tuple:
    """Pack quantized 4-bit weights ``[E, N, K]`` (int8/uint8) into HIPC N32 layout.

    Shared base packer for both W4A8 and WFP4A8. Input is a quantized 4-bit
    weight ``[E, N, K]`` (one 4-bit value per byte) plus optional per-channel
    scale, i.e. bare tensors or ``(weight, scale)`` tuples. Output is the HIPC
    N32 packed ``[E, N, K/2]`` int8 tensor.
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
                f"{weight_label} weights must be quantized u4 as int8/uint8, got "
                f"{w.dtype}. Quantize before calling {entry_name}."
            )
        if w.dim() != 3:
            raise ValueError(f"{weight_label} weight must be [E, N, K], got {tuple(w.shape)}")
        packed_k = pack_w4a8_weight_k_contiguous(w.contiguous())
        # The HIPC N32 shuffle rewrites storage in place.
        return pack_w4a8_moe_hipc_weight(packed_k.clone())

    if tile256:
        if l1_sf is not None:
            l1_sf = tile256_gate_up(l1_sf)
        l1_weights = tile256_gate_up(l1_weights)
    l1_packed = _pack(l1_weights)
    l2_packed = _pack(l2_weights)

    if l1_sf is None and l2_sf is None:
        return l1_packed, l2_packed
    return (l1_packed, l1_sf), (l2_packed, l2_sf)


# ---------------------------------------------------------------------------
# SymmBuffer communication base class + backward-compatible mode dispatch.
# ---------------------------------------------------------------------------
_LEGACY_SYMM_BUFFER_PARAMS = (
    "group",
    "num_experts",
    "num_max_tokens_per_rank",
    "num_topk",
    "hidden",
    "intermediate_hidden",
    "use_fp8_dispatch",
    "activation",
    "cuda_graph_max_tokens_per_rank",
    "peer_memory_mode",
    "mode",
    "wfp4a8_decode",
    "_w4a8_hang_fix_slot",
    "combine_dtype",
)


_LEGACY_SYMM_BUFFER_REQUIRED = (
    "group",
    "num_experts",
    "num_max_tokens_per_rank",
    "num_topk",
    "hidden",
    "intermediate_hidden",
)
_LEGACY_SYMM_BUFFER_PARAM_SET = frozenset(_LEGACY_SYMM_BUFFER_PARAMS)


def _bind_legacy_symm_buffer_args(args, kwargs) -> dict:
    if len(args) > len(_LEGACY_SYMM_BUFFER_PARAMS):
        raise TypeError(
            f"SymmBuffer() takes at most {len(_LEGACY_SYMM_BUFFER_PARAMS)} "
            f"positional arguments ({len(args)} given)"
        )
    bound = dict(zip(_LEGACY_SYMM_BUFFER_PARAMS, args))
    for k, v in kwargs.items():
        if k not in _LEGACY_SYMM_BUFFER_PARAM_SET:
            raise TypeError(f"SymmBuffer() got an unexpected keyword argument {k!r}")
        if k in bound:
            raise TypeError(f"SymmBuffer() got multiple values for argument {k!r}")
        bound[k] = v
    missing = [name for name in _LEGACY_SYMM_BUFFER_REQUIRED if name not in bound]
    if missing:
        names = ", ".join(repr(name) for name in missing)
        raise TypeError(
            f"SymmBuffer() missing {len(missing)} required positional argument(s): {names}"
        )
    return bound


class _SymmBufferMeta(type):
    """Dispatch direct SymmBuffer(..., mode=...) calls to precision subclasses."""

    def __call__(cls, *args, **kwargs):
        if cls is SymmBuffer:
            bound = _bind_legacy_symm_buffer_args(args, kwargs)
            mode = bound.get("mode", "w8a8")
            if mode == "w4a8":
                from .w4a8 import W4A8SymmBuffer
                return W4A8SymmBuffer._from_legacy_args(bound)
            if mode == "wfp4a8":
                from .wfp4a8 import WFP4A8SymmBuffer
                return WFP4A8SymmBuffer._from_legacy_args(bound)
            if mode == "w8a8":
                from .mega_moe import W8A8SymmBuffer
                return W8A8SymmBuffer._from_legacy_args(bound)
            raise ValueError(f"mode must be 'w8a8', 'w4a8', or 'wfp4a8', got {mode!r}")
        return super().__call__(*args, **kwargs)


class SymmBuffer(metaclass=_SymmBufferMeta):
    """Base symmetric buffer for MegaMoE (HIP IPC or HIP fabric peer memory).

    Allocates a shared buffer across ranks, exchanges handles via
    dist.all_gather_object, and installs peer pointers. Precision-specific
    subclasses (W8A8SymmBuffer, W4A8SymmBuffer, WFP4A8SymmBuffer) inherit from
    this base class so ``isinstance(buf, SymmBuffer)`` holds for every precision.

    Calling ``SymmBuffer(..., mode=...)`` directly remains supported for
    backward compatibility and returns an instance of the corresponding
    precision subclass.
    """

    def _init_common_attrs(
        self,
        *,
        mode: str,
        quant_mode: str,
        group: dist.ProcessGroup,
        num_experts: int,
        num_max_tokens_per_rank: int,
        num_topk: int,
        hidden: int,
        intermediate_hidden: int,
        cuda_graph_max_tokens_per_rank: Optional[int],
        decode: bool,
        combine_dtype: Optional[str],
    ) -> None:
        self.handle = None
        self.buffer = None
        self.local_buffer = None
        self.mode = mode
        # Framework-side W4A8/WFP4A8 entry points read ``quant_mode`` on the buffer.
        self.quant_mode = quant_mode
        self.group = group
        self.num_experts = num_experts
        self.num_max_tokens_per_rank = num_max_tokens_per_rank
        self.num_topk = num_topk
        self.hidden = hidden
        self.intermediate_hidden = intermediate_hidden
        self.cuda_graph_max_tokens_per_rank = int(
            cuda_graph_max_tokens_per_rank
            if cuda_graph_max_tokens_per_rank is not None
            else num_max_tokens_per_rank
        )
        self.decode = decode
        self.combine_dtype = combine_dtype
        # Legacy SymmBuffer compatibility attributes initialized on every mode.
        self.wfp4a8_decode = False
        self.dispatcher = None
        self._phased_layout = None
        self._phased_local = None
        self._w4a8_hang_fix = None
        self._w4a8_mls = None
        self._w4a8_gfx936 = None
        self.l1_topk_weights = None
        self.l1_output = None
        self.l2_output = None

    def _allocate_peer_memory(
        self,
        *,
        ipc_bytes: int,
        local_bytes: int,
        slice_fn,
        peer_memory_mode: str,
        native=None,
    ):
        """Allocate IPC/fabric + local + signal buffers, exchange handles, and slice."""
        native = _get_native() if native is None else native
        group = self.group
        use_fabric = peer_memory_mode == _PEER_MEMORY_FABRIC

        print(
            f"[rank {group.rank()}] SymmBuffer {peer_memory_mode}: "
            f"{ipc_bytes / 1024 / 1024:.2f} MB "
            f"({ipc_bytes} bytes), Local: {local_bytes / 1024 / 1024:.2f} MB "
            f"({local_bytes} bytes), num_ranks={group.size()} num_experts={self.num_experts} "
            f"num_max_tokens={self.num_max_tokens_per_rank} num_topk={self.num_topk} "
            f"hidden={self.hidden} intermediate_hidden={self.intermediate_hidden} "
            f"decode={int(self.decode)}",
            flush=True,
        )

        # 2. Allocate the symmetric buffer. Fabric/RPC handles travel through
        #    the same all_gather_object as IPC handles; only the C++ code that
        #    creates/attaches them differs.
        if use_fabric:
            self.buffer, buffer_ptr, local_handle = native.allocate_hip_fabric_buffer(ipc_bytes)
            open_handles = native.open_hip_fabric_handles
        else:
            self.buffer, buffer_ptr, local_handle = native.allocate_hip_ipc_buffer(ipc_bytes)
            open_handles = native.open_hip_ipc_handles

        # 2b. Allocate local buffer (regular hipMalloc, with L2 cache — for GEMM)
        self.local_buffer, local_buffer_ptr = native.allocate_hip_local_buffer(local_bytes)

        # 3. All-gather handles across ALL ranks, including the other nodes
        handles = [None] * group.size()
        dist.all_gather_object(handles, local_handle, group)
        buffer_ptrs = open_handles(handles, group.rank())
        buffer_ptrs[group.rank()] = buffer_ptr

        # 4. Signal buffer for the rank barrier: it must be remote-writable too,
        #    so it follows the same transport as the data buffer.
        #    Four rows of num_ranks int slots. WFP4A8 uses two rows per
        #    epoch parity for the pre-pull and pre-combine barriers.
        signal_num_bytes = _align(max(group.size(), 4) * 4 * 4, 128)
        if use_fabric:
            signal_ptr, signal_handle = native.allocate_hip_fabric_signal_buffer(signal_num_bytes)
        else:
            signal_ptr, signal_handle = native.allocate_hip_ipc_signal_buffer(signal_num_bytes)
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
        native.set_mega_moe_peer_ptrs(self.buffer, buffer_ptrs, signal_ptrs)
        torch.cuda.synchronize()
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
        return slices

    def destroy(self):
        if getattr(self, "handle", None) is not None:
            native = _get_native()
            torch.cuda.synchronize()
            close_handles = (
                native.close_hip_fabric_handles
                if getattr(self.handle, "peer_memory_mode", _PEER_MEMORY_IPC)
                == _PEER_MEMORY_FABRIC
                else native.close_hip_ipc_handles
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
            native.free_hip_ipc_buffer(self.handle.buffer_ptr)
            native.free_hip_ipc_signal_buffer(self.handle.signal_buffer_ptr)
            # Free local GEMM buffer (allocated via hipMalloc, with L2 cache)
            native.free_hip_local_buffer(self.handle.local_buffer_ptr)
        self.handle = None
        self.buffer = None
        self.local_buffer = None
        self.group = None

    def __del__(self):
        try:
            self.destroy()
        except Exception:
            pass
