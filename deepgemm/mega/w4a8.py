# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: MIT

"""Standalone Python interface for HCU W4A8 (WINT4A8) MegaMoE.

Provides the complete W4A8 lifecycle independent of W8A8/WFP4A8:
  - W4A8SymmBuffer / get_symm_buffer_for_w4a8_mega_moe
  - transform_w4a8_weights_for_mega_moe
  - w4a8_mega_moe_preprocess
  - w4a8_mega_moe
"""

import os
import weakref
from typing import Optional, Tuple

import torch
import torch.distributed as dist

from ._common import (
    _C,
    SymmBuffer,
    _ext_available,
    _get_native,
    _mega_arch_supported,
    _pack_4bit_hipc_weights,
    _validated_transport,
)

# ---------------------------------------------------------------------------
# W4A8 MLS (gfx938 zero-grid-sync U1_OFFSET_BIN prefill + decode) selection.
#
# Controlled by DG_W4A8_MLS ("1" = force ON, "0" = force OFF, unset = auto).
# In auto mode on gfx938, MLS is enabled for ALL supported shapes (Prefill AND
# Decode, with unified single 5D weight layout and CUDA Graph support) unless
# legacy overrides (DG_W4A8_MLS=0, W4A8_BM=16/32, W4A8_L1_LAYOUT=plain, or an
# explicit DG_W4A8_MLS_THRESHOLD >= hint) are set.
# Both transform_w4a8_weights_for_mega_moe and W4A8SymmBuffer consult this
# exact same predicate so weight packing and buffer allocation never disagree.
# ---------------------------------------------------------------------------
_W4A8_MLS_DEFAULT_THRESHOLD = 0
_W4A8_MLS_MAX_TOKENS_HINT: Optional[int] = None


def set_megamoe_w4a8_mls_max_tokens(num_max_tokens_per_rank: Optional[int]) -> None:
    """Record per-rank capacity hint for W4A8 MLS vs legacy decode selection."""
    global _W4A8_MLS_MAX_TOKENS_HINT
    _W4A8_MLS_MAX_TOKENS_HINT = (
        None if num_max_tokens_per_rank is None
        else max(0, int(num_max_tokens_per_rank))
    )


def w4a8_mls_build_enabled(tile256: bool = True) -> bool:
    native = _get_native(_C)
    if not tile256 or native is None or not hasattr(native, "w4a8_mls_launch"):
        return False
    if not _mega_arch_supported(("gfx938",)):
        return False
    env = os.environ.get("DG_W4A8_MLS")
    if env is not None and env.strip() != "":
        if env.strip() not in ("0", "1"):
            raise ValueError(f"DG_W4A8_MLS must be 0 or 1, got {env!r}")
        return env.strip() == "1"
    if os.environ.get("W4A8_BM", "").strip() in ("16", "32"):
        return False
    if os.environ.get("W4A8_L1_LAYOUT", "").strip() == "plain":
        return False
    if _W4A8_MLS_MAX_TOKENS_HINT is not None:
        try:
            thr = int(os.environ.get("DG_W4A8_MLS_THRESHOLD", str(_W4A8_MLS_DEFAULT_THRESHOLD)))
        except ValueError:
            thr = _W4A8_MLS_DEFAULT_THRESHOLD
        if _W4A8_MLS_MAX_TOKENS_HINT <= thr:
            return False
    return True


def w4a8_mls_enabled_for_config(
    num_experts: int,
    num_max_tokens_per_rank: int,
    num_topk: int,
    hidden: int,
    intermediate_hidden: int,
    num_ranks: int,
) -> bool:
    if not w4a8_mls_build_enabled(tile256=True):
        return False
    h = int(hidden)
    ih = int(intermediate_hidden)
    topk = int(num_topk)
    if not (h >= 256 and h % 256 == 0 and ih >= 256 and ih % 256 == 0):
        return False
    if not (1 <= topk <= 32):
        return False
    if not (1 <= num_ranks <= 32 and num_experts > 0 and num_experts % num_ranks == 0):
        return False
    epr = num_experts // num_ranks
    if not (1 <= epr <= 128 and num_experts <= 1024):
        return False
    if not (1 <= num_max_tokens_per_rank <= 131072):
        return False
    return True


# ---------------------------------------------------------------------------
# W4A8 gfx936 prefill backend selection.
#
# Controlled by DG_W4A8_GFX936 ("1" = force ON, "0" = force OFF, unset = auto).
# Supports (5120, 2304, topk=6/3) and (1536, 1536, topk=16) across dynamic
# EP=1..32, epr<=128, E<=1024, T_max<=131072.
# ---------------------------------------------------------------------------
def w4a8_gfx936_build_enabled(tile256: bool = True) -> bool:
    native = _get_native(_C)
    if not tile256 or native is None or not hasattr(native, "w4a8_gfx936_launch"):
        return False
    if not _mega_arch_supported(("gfx936",)):
        return False
    env = os.environ.get("DG_W4A8_GFX936")
    if env is not None and env.strip() != "":
        if env.strip() not in ("0", "1"):
            raise ValueError(f"DG_W4A8_GFX936 must be 0 or 1, got {env!r}")
        return env.strip() == "1"
    if os.environ.get("W4A8_BM", "").strip() in ("16", "32"):
        return False
    if os.environ.get("W4A8_L1_LAYOUT", "").strip() == "plain":
        return False
    return True


def w4a8_gfx936_enabled_for_config(
    num_experts: int,
    num_max_tokens_per_rank: int,
    num_topk: int,
    hidden: int,
    intermediate_hidden: int,
    num_ranks: int,
) -> bool:
    if not w4a8_gfx936_build_enabled(tile256=True):
        return False
    h = int(hidden)
    ih = int(intermediate_hidden)
    topk = int(num_topk)
    shape_ok = (
        (h == 5120 and ih == 2304 and topk in (6, 3))
        or (h == 1536 and ih == 1536 and topk == 16)
    )
    if not shape_ok:
        return False
    if not (1 <= num_ranks <= 32 and num_experts > 0 and num_experts % num_ranks == 0):
        return False
    epr = num_experts // num_ranks
    if not (1 <= epr <= 128 and num_experts <= 1024):
        return False
    if not (1 <= num_max_tokens_per_rank <= 131072):
        return False
    return True


def _w4a8_hang_fix_shape_supported(
    num_experts: int,
    num_topk: int,
    hidden: int,
    intermediate_hidden: int,
    num_ranks: int,
) -> bool:
    shape = (int(hidden), int(intermediate_hidden), int(num_topk))
    v41 = shape == (5120, 2304, 6) and (
        (num_ranks == 4 and num_experts == num_ranks * 48)
        or (num_ranks == 8 and num_experts in (num_ranks * 48, num_ranks * 52, num_ranks * 56))
        or (num_ranks == 16 and num_experts == 384)
    )
    v42 = (
        shape == (6144, 2048, 8)
        and num_ranks == 16
        and num_experts in (num_ranks * 16, num_ranks * 17)
    )
    return v41 or v42


def _w4a8_hang_fix_env_compatible(
    num_experts: int,
    hidden: int,
    intermediate_hidden: int,
    num_ranks: int,
) -> bool:
    """Return True when current W4A8_* env overrides are compatible with W4A8HangFix."""
    def _env_int(name: str, default: int) -> Optional[int]:
        raw = os.environ.get(name)
        if raw is None or raw.strip() == "":
            return default
        try:
            return int(raw.strip())
        except ValueError:
            return None

    if _env_int("W4A8_BM", 64) != 64:
        return False
    layout = os.environ.get("W4A8_L1_LAYOUT", "").strip()
    if layout and layout != "tile256":
        return False
    if _env_int("W4A8_NDISP", 48) != 48:
        return False
    if _env_int("W4A8_LOCAL_CONTROL_CACHED", 1) != 1:
        return False
    if _env_int("W4A8_BLOCK_TIMER", 0) != 0:
        return False
    if _env_int("W4A8_SPIN_TRAP", 0) != 0:
        return False
    if _env_int("W4A8_L2_PREEMPT_TAIL", 48) != 48:
        return False
    grid = _env_int("W4A8_GRID", 240)
    if grid is None or not (49 <= grid <= 240):
        return False

    v42 = (int(hidden), int(intermediate_hidden)) == (6144, 2048)
    raw_ng = os.environ.get("W4A8_L1_NGROUP", "").strip()
    if raw_ng:
        ng = _env_int("W4A8_L1_NGROUP", 0)
        if v42:
            if ng not in (1, 2, 4):
                return False
        else:
            if ng != 3:
                return False

    raw_pe = os.environ.get("W4A8_L1_PREPULL_EXPERTS", "").strip()
    raw_pp = os.environ.get("W4A8_L1_PULL_SMS", "").strip()
    if raw_pe or raw_pp:
        epr = num_experts // num_ranks
        pe = _env_int("W4A8_L1_PREPULL_EXPERTS", 2 if v42 else 8)
        pp = _env_int("W4A8_L1_PULL_SMS", 16)
        if pe is None or pp is None:
            return False
        if not ((pe == 0 and pp == 0) or (1 <= pe <= epr and 1 <= pp < 48)):
            return False
    return True


def w4a8_hang_fix_enabled_for_config(
    num_experts: int,
    num_topk: int,
    hidden: int,
    intermediate_hidden: int,
    num_ranks: int,
) -> bool:
    """Return True when the legacy W4A8 path should use the hang-fix scheduler.

    Default behavior (W4A8_HANG_FIX unset): enabled automatically for all
    configs and env overrides supported by W4A8HangFix (e.g. gfx936 default
    and gfx938 with DG_W4A8_MLS=0). Set W4A8_HANG_FIX=0 to explicitly opt out
    (e.g. for CUDA Graph capture), or W4A8_HANG_FIX=1 to force it strictly.
    """
    raw = os.environ.get("W4A8_HANG_FIX")
    if raw is not None and raw.strip() != "":
        val = raw.strip()
        if val not in ("0", "1"):
            raise ValueError("W4A8_HANG_FIX must be 0 or 1")
        return val == "1"
    native = _get_native(_C)
    if native is None or not hasattr(native, "w4a8_mega_moe_hang_fix"):
        return False
    if not _w4a8_hang_fix_shape_supported(
        num_experts, num_topk, hidden, intermediate_hidden, num_ranks
    ):
        return False
    return _w4a8_hang_fix_env_compatible(
        num_experts, hidden, intermediate_hidden, num_ranks
    )


# ---------------------------------------------------------------------------
# W4A8 SymmBuffer
# ---------------------------------------------------------------------------
class W4A8SymmBuffer(SymmBuffer):
    """Symmetric buffer dedicated to W4A8 MegaMoE.

    Supports W4A8 MLS (gfx938), W4A8 gfx936 prefill, W4A8_HANG_FIX, and the
    legacy HIPC N32 W4A8 path.
    """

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
        combine_dtype: Optional[str] = None,
        _w4a8_hang_fix_slot: bool = False,
    ):
        self._w4a8_hang_fix = None
        self._w4a8_mls = None
        self._w4a8_gfx936 = None

        native = _get_native(_C)
        peer_memory_mode = _validated_transport("w4a8", peer_memory_mode, local_c=_C)

        use_w4a8_mls = (
            not _w4a8_hang_fix_slot
            and w4a8_mls_enabled_for_config(
                num_experts=num_experts,
                num_max_tokens_per_rank=num_max_tokens_per_rank,
                num_topk=num_topk,
                hidden=hidden,
                intermediate_hidden=intermediate_hidden,
                num_ranks=group.size(),
            )
        )
        use_w4a8_gfx936 = (
            not _w4a8_hang_fix_slot
            and not use_w4a8_mls
            and w4a8_gfx936_enabled_for_config(
                num_experts=num_experts,
                num_max_tokens_per_rank=num_max_tokens_per_rank,
                num_topk=num_topk,
                hidden=hidden,
                intermediate_hidden=intermediate_hidden,
                num_ranks=group.size(),
            )
        )
        if combine_dtype is not None and not (use_w4a8_mls or use_w4a8_gfx936):
            raise ValueError("combine_dtype is only supported for W4A8 MLS or W4A8 gfx936 prefill")

        if not (use_w4a8_mls or use_w4a8_gfx936):
            get_symm_buffer_size = getattr(native, "get_symm_buffer_size_for_w4a8_mega_moe", None)
            if get_symm_buffer_size is None:
                raise RuntimeError(
                    "W4A8 MegaMoE is not in this build. Rebuild without "
                    "DG_MEGA_BUILD_W4A8=0."
                )
            if (hidden, intermediate_hidden) not in ((5120, 2304), (6144, 2048)):
                raise ValueError(
                    "W4A8 MegaMoE supports (hidden=5120, intermediate_hidden=2304) "
                    "and (hidden=6144, intermediate_hidden=2048), got "
                    f"{hidden}/{intermediate_hidden}"
                )

        self._init_common_attrs(
            mode="w4a8",
            quant_mode="w4a8",
            group=group,
            num_experts=num_experts,
            num_max_tokens_per_rank=num_max_tokens_per_rank,
            num_topk=num_topk,
            hidden=hidden,
            intermediate_hidden=intermediate_hidden,
            cuda_graph_max_tokens_per_rank=cuda_graph_max_tokens_per_rank,
            decode=False,
            combine_dtype=None,
        )

        # On gfx938 with W4A8 MLS enabled, allocate only the compact 2-slot P2P
        # ring + single-buffered local work pool (skipping the legacy 5.5 GB
        # local buffer and dual-workspace duplication).
        if use_w4a8_mls:
            from ._w4a8_mls import DEFAULT_COMBINE_DTYPE, W4A8Mls
            dtype = DEFAULT_COMBINE_DTYPE if combine_dtype is None else combine_dtype
            self._w4a8_mls = W4A8Mls(self, native, peer_memory_mode, dtype)
            self.combine_dtype = self._w4a8_mls.combine_dtype
            return
        if use_w4a8_gfx936:
            from ._w4a8_gfx936 import DEFAULT_COMBINE_DTYPE, W4A8Gfx936
            dtype = DEFAULT_COMBINE_DTYPE if combine_dtype is None else combine_dtype
            self._w4a8_gfx936 = W4A8Gfx936(self, native, peer_memory_mode, dtype)
            self.combine_dtype = self._w4a8_gfx936.combine_dtype
            return

        ipc_bytes, local_bytes, slice_fn = get_symm_buffer_size(
            group.size(),
            num_experts,
            num_max_tokens_per_rank,
            num_topk,
            hidden,
            intermediate_hidden,
        )
        slices = self._allocate_peer_memory(
            ipc_bytes=ipc_bytes,
            local_bytes=local_bytes,
            slice_fn=slice_fn,
            peer_memory_mode=peer_memory_mode,
            native=native,
        )
        # W4A8 exposes the L1 topk-weight scratch and the two non-P2P staging
        # areas its layout carries (BF16 L1 output for the BM<64 split path,
        # and the per-token L2 output anchor).
        (
            self.l1_topk_weights,
            self.l1_output,
            self.l2_output,
        ) = slices[8:11]

        # Capture the hang-fix scheduler selection once per buffer; never switch
        # workspace lifetime in the middle of a run.
        if not _w4a8_hang_fix_slot:
            if w4a8_hang_fix_enabled_for_config(
                num_experts=num_experts,
                num_topk=num_topk,
                hidden=hidden,
                intermediate_hidden=intermediate_hidden,
                num_ranks=group.size(),
            ):
                from ._w4a8_hang_fix import W4A8HangFix
                self._w4a8_hang_fix = W4A8HangFix(self, native)

    @classmethod
    def _from_legacy_args(cls, bound: dict) -> "W4A8SymmBuffer":
        return cls(
            bound["group"],
            bound["num_experts"],
            bound["num_max_tokens_per_rank"],
            bound["num_topk"],
            bound["hidden"],
            bound["intermediate_hidden"],
            cuda_graph_max_tokens_per_rank=bound.get("cuda_graph_max_tokens_per_rank"),
            peer_memory_mode=bound.get("peer_memory_mode"),
            combine_dtype=bound.get("combine_dtype"),
            _w4a8_hang_fix_slot=bound.get("_w4a8_hang_fix_slot", False),
        )

    def destroy(self):
        mls = getattr(self, "_w4a8_mls", None)
        if mls is not None:
            mls.destroy()
            self._w4a8_mls = None
            self.handle = None
            self.buffer = None
            self.local_buffer = None
            self.group = None
            return
        g936 = getattr(self, "_w4a8_gfx936", None)
        if g936 is not None:
            g936.destroy()
            self._w4a8_gfx936 = None
            self.handle = None
            self.buffer = None
            self.local_buffer = None
            self.group = None
            return
        hang_fix = getattr(self, "_w4a8_hang_fix", None)
        if hang_fix is not None:
            hang_fix.destroy()
            self._w4a8_hang_fix = None
        super().destroy()


def get_symm_buffer_for_w4a8_mega_moe(
    group: dist.ProcessGroup,
    num_experts: int,
    num_max_tokens_per_rank: int,
    num_topk: int,
    hidden: int,
    intermediate_hidden: int,
    cuda_graph_max_tokens_per_rank: Optional[int] = None,
    peer_memory_mode: Optional[str] = None,
    combine_dtype: Optional[str] = None,
) -> W4A8SymmBuffer:
    """Allocate a W4A8SymmBuffer for W4A8 MegaMoE.

    Capacity is rounded up to 64 so the symmetric layout and pooled-row upper
    bound stay aligned with the 64-row expert segments.

    W4A8 MLS prefill accepts ``combine_dtype="fp8"`` (E4M3, default),
    ``"int8"``, or ``"bf16"`` for peer writeback. All ranks must agree.
    """
    aligned_max_tokens = ((int(num_max_tokens_per_rank) + 63) // 64) * 64
    return W4A8SymmBuffer(
        group,
        num_experts,
        aligned_max_tokens,
        num_topk,
        hidden,
        intermediate_hidden,
        cuda_graph_max_tokens_per_rank=cuda_graph_max_tokens_per_rank,
        peer_memory_mode=peer_memory_mode,
        combine_dtype=combine_dtype,
    )


# ---------------------------------------------------------------------------
# W4A8 weight packing
# ---------------------------------------------------------------------------
def transform_w4a8_weights_for_mega_moe(
    l1_weights,
    l2_weights,
    tile256: bool = True,
) -> Tuple:
    """Transform quantized u4 weights into the W4A8 MegaMoE kernel layout.

    Input is the quantized u4 weight ``[E, N, K]`` (int8/uint8, one 4-bit value
    per byte, 0..15) bare or as ``(weight, scale)`` tuples. Packs into HIPC N32
    ``[E, N, K/2]`` int8, and when W4A8 MLS (gfx938) or W4A8 gfx936 prefill is
    active on matching shapes, repacks into the 5D layout expected by that
    backend.
    """
    native = _get_native(_C)
    packed = _pack_4bit_hipc_weights(
        l1_weights,
        l2_weights,
        tile256,
        weight_label="W4A8",
        entry_name="transform_weights_for_mega_moe",
    )
    if (
        w4a8_mls_build_enabled(tile256=tile256)
        and isinstance(packed[0], tuple)
        and isinstance(packed[1], tuple)
    ):
        l1_w, l1_sf = packed[0]
        l2_w, l2_sf = packed[1]
        mls_shape_ok = (
            l1_w.dim() == 3
            and l2_w.dim() == 3
            and l1_w.shape[1] % 2 == 0
            and l2_w.shape[1] == l1_w.shape[2] * 2
            and l2_w.shape[2] * 2 == l1_w.shape[1] // 2
            and (l1_w.shape[2] * 2) >= 256
            and (l1_w.shape[2] * 2) % 256 == 0
            and (l1_w.shape[1] // 2) >= 256
            and (l1_w.shape[1] // 2) % 256 == 0
        )
        if (
            mls_shape_ok
            and l1_w.is_cuda
            and l2_w.device == l1_w.device
            and l1_sf is not None
            and l2_sf is not None
        ):
            w13_ob, w13s_ob, w2_ob, w2s_ob = native.w4a8_mls_repack_weights(
                l1_w, l1_sf, l2_w, l2_sf
            )
            return (w13_ob, w13s_ob), (w2_ob, w2s_ob)
    if (
        w4a8_gfx936_build_enabled(tile256=tile256)
        and isinstance(packed[0], tuple)
        and isinstance(packed[1], tuple)
    ):
        l1_w, l1_sf = packed[0]
        l2_w, l2_sf = packed[1]
        g936_shape_ok = (
            l1_w.dim() == 3
            and l2_w.dim() == 3
            and l1_w.shape[1] % 2 == 0
            and l2_w.shape[1] == l1_w.shape[2] * 2
            and l2_w.shape[2] * 2 == l1_w.shape[1] // 2
            and (l1_w.shape[2] * 2, l1_w.shape[1] // 2) in ((5120, 2304), (1536, 1536))
        )
        if (
            g936_shape_ok
            and l1_w.is_cuda
            and l2_w.device == l1_w.device
            and l1_sf is not None
            and l2_sf is not None
        ):
            w13_t, w13s_t, w2_t, w2s_t = native.w4a8_gfx936_repack_weights(
                l1_w, l1_sf, l2_w, l2_sf
            )
            return (w13_t, w13s_t), (w2_t, w2s_t)
    return packed


# ---------------------------------------------------------------------------
# W4A8 runtime caches (scale /16 and fallback repack)
# ---------------------------------------------------------------------------
_W4A8_SF_DIV16_CACHE: dict = {}
_W4A8_SF_DIV16_KEYS: list = []


def _w4a8_sf_div16(sf: torch.Tensor) -> torch.Tensor:
    """``sf / 16`` built once per weight tensor."""
    ver = -1 if sf.is_inference() else sf._version
    key = (sf.data_ptr(), ver, tuple(sf.shape), sf.dtype)
    entry = _W4A8_SF_DIV16_CACHE.get(key)
    if entry is not None:
        sf_ref, cached = entry
        if sf_ref() is sf:
            if os.environ.get("DG_SF_DIV16_LOG") == "1":
                print(f"[sf_div16] HIT  ptr={key[0]:#x} ver={key[1]}", flush=True)
            return cached
        _W4A8_SF_DIV16_CACHE.pop(key, None)
    div = (sf / 16.0).contiguous()
    _W4A8_SF_DIV16_CACHE[key] = (weakref.ref(sf), div)
    _W4A8_SF_DIV16_KEYS.append(key)
    while len(_W4A8_SF_DIV16_KEYS) > 4:
        _W4A8_SF_DIV16_CACHE.pop(_W4A8_SF_DIV16_KEYS.pop(0), None)
    if os.environ.get("DG_SF_DIV16_LOG") == "1":
        print(f"[sf_div16] MISS ptr={key[0]:#x} ver={key[1]}", flush=True)
    return div


def _w4a8_sf_div16_pair(l1_sf: torch.Tensor, l2_sf: torch.Tensor):
    """(l1/16, l2/16) for the launcher, or (None, None) to make it divide."""
    if os.environ.get("DG_SF_DIV16_OFF") == "1":
        return None, None
    return _w4a8_sf_div16(l1_sf), _w4a8_sf_div16(l2_sf)


_W4A8_MLS_REPACK_CACHE: dict = {}
_W4A8_MLS_REPACK_KEYS: list = []


def _w4a8_mls_repack_cached(
    l1_w: torch.Tensor, l1_sf: torch.Tensor,
    l2_w: torch.Tensor, l2_sf: torch.Tensor,
):
    """Fallback one-time repack cache when 3D HIPC N32 weights are passed to MLS."""
    key = (
        l1_w.data_ptr(), -1 if l1_w.is_inference() else l1_w._version, tuple(l1_w.shape),
        l1_sf.data_ptr(), -1 if l1_sf.is_inference() else l1_sf._version,
        l2_w.data_ptr(), -1 if l2_w.is_inference() else l2_w._version, tuple(l2_w.shape),
        l2_sf.data_ptr(), -1 if l2_sf.is_inference() else l2_sf._version,
    )
    entry = _W4A8_MLS_REPACK_CACHE.get(key)
    if entry is not None:
        refs, cached = entry
        if (refs[0]() is l1_w and refs[1]() is l1_sf
                and refs[2]() is l2_w and refs[3]() is l2_sf):
            return cached
        _W4A8_MLS_REPACK_CACHE.pop(key, None)
    repacked = _get_native(_C).w4a8_mls_repack_weights(l1_w, l1_sf, l2_w, l2_sf)
    _W4A8_MLS_REPACK_CACHE[key] = (
        (weakref.ref(l1_w), weakref.ref(l1_sf), weakref.ref(l2_w), weakref.ref(l2_sf)),
        repacked,
    )
    _W4A8_MLS_REPACK_KEYS.append(key)
    while len(_W4A8_MLS_REPACK_KEYS) > 4:
        _W4A8_MLS_REPACK_CACHE.pop(_W4A8_MLS_REPACK_KEYS.pop(0), None)
    return repacked


_W4A8_GFX936_REPACK_CACHE: dict = {}
_W4A8_GFX936_REPACK_KEYS: list = []


def _w4a8_gfx936_repack_cached(
    l1_w: torch.Tensor, l1_sf: torch.Tensor,
    l2_w: torch.Tensor, l2_sf: torch.Tensor,
):
    """Fallback one-time repack cache when 3D HIPC N32 weights are passed to W4A8 gfx936."""
    key = (
        l1_w.data_ptr(), -1 if l1_w.is_inference() else l1_w._version, tuple(l1_w.shape),
        l1_sf.data_ptr(), -1 if l1_sf.is_inference() else l1_sf._version,
        l2_w.data_ptr(), -1 if l2_w.is_inference() else l2_w._version, tuple(l2_w.shape),
        l2_sf.data_ptr(), -1 if l2_sf.is_inference() else l2_sf._version,
    )
    entry = _W4A8_GFX936_REPACK_CACHE.get(key)
    if entry is not None:
        refs, cached = entry
        if (refs[0]() is l1_w and refs[1]() is l1_sf
                and refs[2]() is l2_w and refs[3]() is l2_sf):
            return cached
        _W4A8_GFX936_REPACK_CACHE.pop(key, None)
    repacked = _get_native(_C).w4a8_gfx936_repack_weights(l1_w, l1_sf, l2_w, l2_sf)
    _W4A8_GFX936_REPACK_CACHE[key] = (
        (weakref.ref(l1_w), weakref.ref(l1_sf), weakref.ref(l2_w), weakref.ref(l2_sf)),
        repacked,
    )
    _W4A8_GFX936_REPACK_KEYS.append(key)
    while len(_W4A8_GFX936_REPACK_KEYS) > 4:
        _W4A8_GFX936_REPACK_CACHE.pop(_W4A8_GFX936_REPACK_KEYS.pop(0), None)
    return repacked


# ---------------------------------------------------------------------------
# W4A8 preprocess and launch
# ---------------------------------------------------------------------------
def w4a8_mega_moe_preprocess(
    x_bf16: torch.Tensor,
    topk_idx: torch.Tensor,
    topk_weights: torch.Tensor,
    sym_buffer: SymmBuffer,
    num_tokens: int,
) -> None:
    """Fused bf16 -> INT8 channelwise quantization + topk copy into a W4A8 buffer.

    Uses the W4A8 kernel convention: scale = max(amax, 1e-4) / 127 with
    nearbyintf rounding.
    """
    native = _get_native(_C)
    if not hasattr(native, "mega_moe_preprocess_int8"):
        raise RuntimeError(
            "W4A8 MegaMoE is not in this build. Rebuild without "
            "DG_MEGA_BUILD_W4A8=0."
        )
    if getattr(sym_buffer, "mode", "w8a8") != "w4a8":
        raise RuntimeError(
            "w4a8_mega_moe_preprocess needs a W4A8SymmBuffer (or SymmBuffer "
            "created with mode='w4a8'); writing INT8 activations into a non-W4A8 "
            "buffer would silently feed mismatched data to the kernel."
        )
    mls = getattr(sym_buffer, "_w4a8_mls", None)
    if mls is not None:
        mls.preprocess(x_bf16, topk_idx, topk_weights, int(num_tokens))
        return
    g936 = getattr(sym_buffer, "_w4a8_gfx936", None)
    if g936 is not None:
        g936.preprocess(x_bf16, topk_idx, topk_weights, int(num_tokens))
        return
    hang_fix = getattr(sym_buffer, "_w4a8_hang_fix", None)
    if hang_fix is not None:
        # Prepare waits for peer retirement before preprocessing overwrites
        # this slot's inputs. Launch consumes the same selected slot.
        sym_buffer = hang_fix.begin()
    native.mega_moe_preprocess_int8(
        x_bf16,
        topk_idx,
        topk_weights,
        sym_buffer.x,
        sym_buffer.x_sf,
        sym_buffer.topk_idx,
        sym_buffer.topk_weights,
        int(num_tokens),
    )


def w4a8_mega_moe(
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
    *,
    combine_dtype: Optional[str] = None,
) -> None:
    """Launch fused W4A8 (WINT4A8) MegaMoE.

    Supports W4A8 MLS (gfx938), W4A8 gfx936 prefill, W4A8_HANG_FIX, and the
    legacy HIPC N32 BM16/32/64 path. Consumes weights returned by
    ``transform_w4a8_weights_for_mega_moe`` and a buffer created by
    ``get_symm_buffer_for_w4a8_mega_moe`` (or ``W4A8SymmBuffer``).
    """
    native = _get_native(_C)
    if not hasattr(native, "w4a8_mega_moe"):
        raise RuntimeError(
            "W4A8 MegaMoE is not in this build. Rebuild without "
            "DG_MEGA_BUILD_W4A8=0."
        )
    if getattr(sym_buffer, "mode", "w8a8") != "w4a8":
        raise RuntimeError(
            "W4A8 launch needs a W4A8SymmBuffer (or SymmBuffer created with mode='w4a8') "
            "(its local layout carries the per-CTA L2 tile and L1 park areas)."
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

    mls = getattr(sym_buffer, "_w4a8_mls", None)
    if mls is not None:
        if combine_dtype is not None:
            from ._w4a8_mls import normalize_combine_dtype
            combine_dtype = normalize_combine_dtype(combine_dtype)
            if combine_dtype != mls.combine_dtype:
                raise ValueError(
                    f"combine_dtype={combine_dtype!r} conflicts with SymmBuffer "
                    f"combine_dtype={mls.combine_dtype!r}"
                )
        if num_experts != sym_buffer.num_experts or num_topk != sym_buffer.num_topk:
            raise ValueError("W4A8 MLS launch must match the buffer expert/topk configuration")
        if l1_weights.dim() == 5 and l2_weights.dim() == 5:
            mls.launch(
                y, l1_weights, l2_weights, l1_weights_sf, l2_weights_sf,
                activation_clamp, fast_math,
            )
            return
        if l1_weights.dim() == 3 and l2_weights.dim() == 3:
            w13_ob, w13s_ob, w2_ob, w2s_ob = _w4a8_mls_repack_cached(
                l1_weights, l1_weights_sf, l2_weights, l2_weights_sf
            )
            mls.launch(
                y, w13_ob, w2_ob, w13s_ob, w2s_ob,
                activation_clamp, fast_math,
            )
            return
        raise ValueError(
            "W4A8 MLS expects 5D U1_OFFSET_BIN or 3D HIPC N32 weights from "
            "transform_w4a8_weights_for_mega_moe"
        )

    g936 = getattr(sym_buffer, "_w4a8_gfx936", None)
    if g936 is not None:
        if combine_dtype is not None:
            from ._w4a8_gfx936 import normalize_combine_dtype
            combine_dtype = normalize_combine_dtype(combine_dtype)
            if combine_dtype != g936.combine_dtype:
                raise ValueError(
                    f"combine_dtype={combine_dtype!r} conflicts with SymmBuffer "
                    f"combine_dtype={g936.combine_dtype!r}"
                )
        if num_experts != sym_buffer.num_experts or num_topk != sym_buffer.num_topk:
            raise ValueError("W4A8 gfx936 launch must match the buffer expert/topk configuration")
        if l1_weights.dim() == 5 and l2_weights.dim() == 5:
            g936.launch(
                y, l1_weights, l2_weights, l1_weights_sf, l2_weights_sf,
                activation_clamp, fast_math,
            )
            return
        if l1_weights.dim() == 3 and l2_weights.dim() == 3:
            w13_t, w13s_t, w2_t, w2s_t = _w4a8_gfx936_repack_cached(
                l1_weights, l1_weights_sf, l2_weights, l2_weights_sf
            )
            g936.launch(
                y, w13_t, w2_t, w13s_t, w2s_t,
                activation_clamp, fast_math,
            )
            return
        raise ValueError(
            "W4A8 gfx936 expects 5D Tile-Major or 3D HIPC N32 weights from "
            "transform_w4a8_weights_for_mega_moe"
        )

    if combine_dtype is not None:
        raise ValueError(
            "combine_dtype is only supported for W4A8 MLS prefill; this "
            "SymmBuffer uses the legacy W4A8 path"
        )

    if l1_weights.dim() == 5 or l2_weights.dim() == 5:
        raise RuntimeError(
            "5D U1_OFFSET_BIN W4A8 weights were packed for W4A8 MLS, but this "
            "SymmBuffer was built for the legacy HIPC N32 path. Make sure "
            "DG_W4A8_MLS / W4A8_BM / set_megamoe_w4a8_mls_max_tokens match "
            "between transform_w4a8_weights_for_mega_moe and W4A8SymmBuffer creation."
        )
    if l1_weights.dim() != 3 or l2_weights.dim() != 3:
        raise ValueError(
            "W4A8 weights must be the [E, N, K/2] HIPC N32 tensors returned by "
            "transform_w4a8_weights_for_mega_moe"
        )

    hang_fix = getattr(sym_buffer, "_w4a8_hang_fix", None)
    if hang_fix is not None:
        if num_experts != sym_buffer.num_experts or num_topk != sym_buffer.num_topk:
            raise ValueError("W4A8_HANG_FIX launch must match the buffer expert/topk configuration")
        hang_fix.launch(
            y,
            l1_weights,
            l2_weights,
            _w4a8_sf_div16(l1_weights_sf),
            _w4a8_sf_div16(l2_weights_sf),
            activation_clamp,
            fast_math,
        )
        return

    native.w4a8_mega_moe(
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


__all__ = [
    "W4A8SymmBuffer",
    "get_symm_buffer_for_w4a8_mega_moe",
    "transform_w4a8_weights_for_mega_moe",
    "w4a8_mega_moe_preprocess",
    "w4a8_mega_moe",
    "w4a8_mls_build_enabled",
    "w4a8_mls_enabled_for_config",
    "set_megamoe_w4a8_mls_max_tokens",
    "w4a8_gfx936_build_enabled",
    "w4a8_gfx936_enabled_for_config",
    "w4a8_hang_fix_enabled_for_config",
]
