"""Stateless Tier-1 InitContract policy resolver & layout fingerprint helpers.

Resolves immutable initialization contracts (weight_layout, buffer_layout) consistently
across two-phase lifecycles (e.g. sglang-das packing weights at model-load time before
SymmBuffer is created on first forward).

Priority order:
  1. Explicit environment variable overrides
     (MEGAMOE_W8A8_DECODE_OPT_ENABLE, DG_MEGA_ENABLE_RING, DG_MEGA_DISABLE_RING,
      DG_MEGA_W4A8_DECODE, W4A8_L1_LAYOUT)
  2. Tier-1 policy JSON:
     deepgemm/mega/configs/<arch>/<quant_mode>/<transport>/init_policy_CU<cu>.json
     (falling back to init_policy.json)
  3. Built-in compatible defaults
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, Optional, Tuple
import warnings

from .dispatcher import InitContract

WFP4A8_DECODE_WEIGHT_LAYOUT = "fp4_pair32_gupair_fast5"
WFP4A8_DECODE_SCALE_MODE = "channelwise_fp32_x64_l1_gupair"
WFP4A8_DECODE_MAX_TOKENS = 256
W4A8_DECODE_WEIGHT_LAYOUT = "int4_pair32_gupair_fast3"
W4A8_DECODE_SCALE_MODE = "channelwise_fp32_div16_l1_gupair_q256"
W4A8_DECODE_BUFFER_LAYOUT = "w4a8_decode_phased"
W4A8_DECODE_MAX_TOKENS = 256


def _w4a8_decode_contract(transport: str, capacity: int) -> InitContract:
    if capacity < 0 or capacity >= 1024:
        raise ValueError("W4A8 decode requires capacity in [1, 1023] (0 means unspecified)")
    return InitContract(
        "w4a8", W4A8_DECODE_WEIGHT_LAYOUT, W4A8_DECODE_BUFFER_LAYOUT,
        transport, W4A8_DECODE_SCALE_MODE,
    )


def _default_contract(
    quant_mode: str,
    transport: str,
    num_max_tokens_per_rank: int = 0,
) -> InitContract:
    if quant_mode == "wfp4a8":
        if num_max_tokens_per_rank > WFP4A8_DECODE_MAX_TOKENS:
            raise ValueError(
                f"No WFP4A8 init policy for capacity={num_max_tokens_per_rank}; "
                f"decode covers up to {WFP4A8_DECODE_MAX_TOKENS} tokens per rank"
            )
        return InitContract(
            quant_mode="wfp4a8",
            weight_layout=WFP4A8_DECODE_WEIGHT_LAYOUT,
            buffer_layout="decode_phased",
            transport=transport,
            scale_mode=WFP4A8_DECODE_SCALE_MODE,
        )
    if quant_mode == "w4a8":
        return InitContract(
            quant_mode="w4a8",
            weight_layout="hipc_n32_tile256",
            buffer_layout="w4a8_local_tile",
            transport=transport,
        )
    if quant_mode == "w8a8_int8":
        bl = "unified_ring" if num_max_tokens_per_rank >= 1024 else "unified_full"
        return InitContract(
            quant_mode="w8a8_int8",
            weight_layout="w6_interleave8",
            buffer_layout=bl,
            transport=transport,
        )
    if quant_mode == "w8a8_fp8":
        if 0 < num_max_tokens_per_rank <= 256:
            return InitContract(
                quant_mode="w8a8_fp8",
                weight_layout="fp8_pair32_sep",
                buffer_layout="decode_phased",
                transport=transport,
            )
        bl = "unified_ring" if num_max_tokens_per_rank >= 1024 else "unified_full"
        return InitContract(
            quant_mode="w8a8_fp8",
            weight_layout="w6_interleave8",
            buffer_layout=bl,
            transport=transport,
        )
    raise ValueError(f"Unsupported quant_mode for InitContract: {quant_mode!r}")


def _env_override_contract(
    quant_mode: str,
    transport: str,
    num_max_tokens_per_rank: int,
    decode: Optional[bool] = None,
) -> Optional[InitContract]:
    if quant_mode == "w4a8":
        if decode is True or (decode is None and os.environ.get("DG_MEGA_W4A8_DECODE") == "1"):
            return _w4a8_decode_contract(transport, num_max_tokens_per_rank)
        l1_layout = os.environ.get("W4A8_L1_LAYOUT", "").strip().lower()
        if l1_layout in ("plain", "hipc_n32_plain"):
            return InitContract("w4a8", "hipc_n32_plain", "w4a8_local_tile", transport)
        if l1_layout in ("tile256", "hipc_n32_tile256"):
            return InitContract("w4a8", "hipc_n32_tile256", "w4a8_local_tile", transport)
        if decode is None and os.environ.get("DG_MEGA_W4A8_DECODE") == "0":
            return _default_contract(quant_mode, transport, num_max_tokens_per_rank)
        return None

    if quant_mode in ("w8a8_fp8", "w8a8_int8"):
        decode_env = os.environ.get("MEGAMOE_W8A8_DECODE_OPT_ENABLE", "").strip()
        if quant_mode == "w8a8_fp8" and decode_env == "1":
            return InitContract("w8a8_fp8", "fp8_pair32_sep", "decode_phased", transport)
        ring_en = os.environ.get("DG_MEGA_ENABLE_RING", "").strip() == "1"
        ring_dis = os.environ.get("DG_MEGA_DISABLE_RING", "").strip() == "1"
        if ring_en and not ring_dis:
            return InitContract(quant_mode, "w6_interleave8", "unified_ring", transport)
        if ring_dis:
            return InitContract(quant_mode, "w6_interleave8", "unified_full", transport)
        if quant_mode == "w8a8_fp8" and decode_env == "0":
            bl = "unified_ring" if num_max_tokens_per_rank >= 1024 else "unified_full"
            return InitContract("w8a8_fp8", "w6_interleave8", bl, transport)
    return None


def _lookup_policy_file(
    config_root: Path,
    arch: str,
    num_cus: int,
    quant_mode: str,
    transport: str,
    num_topk: int,
    hidden: int,
    intermediate_hidden: int,
    num_max_tokens_per_rank: int,
) -> Optional[Tuple[str, str, Optional[str]]]:
    if not arch:
        return None
    base = config_root / arch / quant_mode / transport
    candidates = []
    if num_cus > 0:
        candidates.append(base / f"init_policy_CU{num_cus}.json")
    candidates.append(base / "init_policy.json")

    shape_key = f"TK{num_topk}_H{hidden}_IH{intermediate_hidden}"
    for path in candidates:
        if not path.is_file():
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                raise ValueError("top-level JSON must be an object")
            shape_policies = data.get("shape_policies", {})
            if not isinstance(shape_policies, dict):
                raise ValueError("'shape_policies' must be an object")
            pol = shape_policies.get(shape_key) or shape_policies.get("DEFAULT")
            if not isinstance(pol, dict):
                continue
            rules = pol.get("rules", [])
            if not isinstance(rules, list):
                raise ValueError("'rules' must be a list")
            for rule in rules:
                if not isinstance(rule, dict):
                    continue
                max_t = rule.get("max_tokens_per_rank")
                if max_t is None or (num_max_tokens_per_rank > 0 and num_max_tokens_per_rank <= int(max_t)):
                    wl = str(rule.get("weight_layout", "")).strip()
                    bl = str(rule.get("buffer_layout", "")).strip()
                    if wl and bl:
                        scale_mode = rule.get("scale_mode")
                        return wl, bl, str(scale_mode).strip() if scale_mode else None
        except (OSError, json.JSONDecodeError, ValueError, TypeError) as exc:
            warnings.warn(
                f"[MegaMoE Policy] Ignoring unreadable/corrupted init policy {path}: {exc}",
                RuntimeWarning,
                stacklevel=2,
            )
            continue
    return None


def resolve_init_contract(
    quant_mode: str,
    transport: str = "ipc",
    arch: str = "",
    num_cus: int = 0,
    num_topk: int = 0,
    hidden: int = 0,
    intermediate_hidden: int = 0,
    num_max_tokens_per_rank: int = 0,
    config_root: Optional[Path] = None,
    decode: Optional[bool] = None,
) -> InitContract:
    """Resolve env > CU-specific policy > defaults; W4A8 defaults stay legacy.

    ``decode=True`` explicitly selects W4A8 FAST3, while ``decode=False`` pins
    its legacy layout. Automatic FAST3 policies require a known capacity <=256.
    CU filenames are formed dynamically, including CU80 on gfx936.
    """
    env_contract = _env_override_contract(quant_mode, transport, num_max_tokens_per_rank, decode)
    if env_contract is not None:
        return env_contract
    if quant_mode == "w4a8" and decode is False:
        return _default_contract(quant_mode, transport, num_max_tokens_per_rank)

    cfg_root = (
        Path(config_root)
        if config_root is not None
        else Path(__file__).resolve().parent.parent / "configs"
    )
    pol = _lookup_policy_file(
        cfg_root, arch, num_cus, quant_mode, transport,
        num_topk, hidden, intermediate_hidden, num_max_tokens_per_rank,
    )
    if pol is not None:
        wl, bl, scale_mode = pol
        if quant_mode == "w4a8" and (
            wl == W4A8_DECODE_WEIGHT_LAYOUT or bl == W4A8_DECODE_BUFFER_LAYOUT
        ):
            if (wl, bl) != (W4A8_DECODE_WEIGHT_LAYOUT, W4A8_DECODE_BUFFER_LAYOUT):
                raise ValueError(f"Incompatible W4A8 decode policy layouts: {wl}/{bl}")
            if not 0 < num_max_tokens_per_rank <= W4A8_DECODE_MAX_TOKENS:
                return _default_contract(quant_mode, transport, num_max_tokens_per_rank)
            if scale_mode not in (None, W4A8_DECODE_SCALE_MODE):
                raise ValueError(f"Unsupported W4A8 decode scale mode: {scale_mode}")
            return _w4a8_decode_contract(transport, num_max_tokens_per_rank)
        if scale_mode is None and quant_mode == "wfp4a8" and wl == WFP4A8_DECODE_WEIGHT_LAYOUT:
            scale_mode = WFP4A8_DECODE_SCALE_MODE
        return InitContract(
            quant_mode=quant_mode,
            weight_layout=wl,
            buffer_layout=bl,
            transport=transport,
            scale_mode=scale_mode,
        )

    return _default_contract(quant_mode, transport, num_max_tokens_per_rank)


def stamp_weight_layout(tensor: Any, weight_layout: str) -> Any:
    """Attach a lightweight contract layout fingerprint onto a packed weight tensor."""
    if tensor is not None:
        setattr(tensor, "_mega_weight_layout", weight_layout)
    return tensor


def verify_weight_layout(tensor: Any, expected_layout: str, tensor_name: str = "weight") -> None:
    """Verify a packed weight tensor's layout fingerprint matches SymmBuffer's InitContract."""
    actual = getattr(tensor, "_mega_weight_layout", None)
    if actual is not None and actual != expected_layout:
        raise RuntimeError(
            f"MegaMoE InitContract mismatch on {tensor_name}: packed weight layout is "
            f"{actual!r}, but SymmBuffer expects {expected_layout!r}. Ensure weight packing "
            "and SymmBuffer creation use matching resolve_init_contract(...) settings."
        )
