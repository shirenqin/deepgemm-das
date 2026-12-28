"""In-memory MegaMoE kernel tactic dispatcher (no hot-path I/O or dict parsing).

Constructed once on SymmBuffer initialization:
  1. Pre-filters compiled kernels from _C.list_mega_moe_kernels(...)
  2. Resolves priority: DG_MEGA_TACTIC (3-mode selector) > legacy C++ env > JSON tables > C++ fallback
  3. Pre-resolves bucket primary -> fallbacks chain into (KernelHandle, C++ LaunchConfig)
  4. Optional DG_MEGA_LOG_TACTIC=1 logs init summary and first hit per bucket (zero per-step spam)
"""

from __future__ import annotations

from bisect import bisect_left
from dataclasses import dataclass, field
import fnmatch
import json
import os
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple
import warnings


@dataclass(frozen=True)
class InitContract:
    quant_mode: str        # "w8a8_fp8" | "w8a8_int8" | "w4a8" | "wfp4a8"
    weight_layout: str     # Includes int4_pair32_gupair_fast3 for W4A8 decode.
    buffer_layout: str     # unified_full/ring, decode_phased, w4a8_local_tile/decode_phased
    transport: str         # "ipc" | "fabric"
    scale_mode: Optional[str] = None


@dataclass(frozen=True)
class MoeTactic:
    kernel_id: str                      # "" => fallback to C++ built-in default heuristic
    kernel_handle: int = -1             # Pre-resolved C++ KernelHandle (>=0 for O(1) launch)
    launch_config: Any = None           # Pre-built C++ MegaMoeLaunchConfig object
    launch: Dict[str, Any] = field(default_factory=dict)
    source: str = "cpp_fallback"        # "env" | "env_legacy_cpp" | "exact" | "shape" | "default" | "cpp_fallback"


# Legacy fine-grained env vars keep highest compatibility by yielding to C++ native logic.
_LEGACY_OVERRIDE_ENVS: Dict[str, Tuple[str, ...]] = {
    "wfp4a8": (),
}

# Short CLI aliases for inline launch overrides in DG_MEGA_TACTIC="<pattern>:k=v,..."
_LAUNCH_KEY_ALIASES: Dict[str, str] = {
    "ctas": "ctas_per_cu",
    "ctas_per_cu": "ctas_per_cu",
    "grid": "grid_size",
    "grid_size": "grid_size",
    "ndisp": "num_dispatch_ctas",
    "num_dispatch_ctas": "num_dispatch_ctas",
    "pre_e": "prepull_experts",
    "prepull_experts": "prepull_experts",
    "pre_p": "pull_ctas",
    "pull_ctas": "pull_ctas",
    "cached": "use_cached_control",
    "use_cached_control": "use_cached_control",
    "ov_th": "overlap_threshold",
    "overlap_threshold": "overlap_threshold",
    "pull_b": "pull_blocks",
    "pull_blocks": "pull_blocks",
    "sk_th": "split_k_threshold",
    "split_k_threshold": "split_k_threshold",
}


def detect_device_arch_and_cus(device: Any = None) -> Tuple[str, int]:
    """Return normalized (arch, num_cus), e.g. ('gfx938', 64)."""
    import torch

    props = torch.cuda.get_device_properties(device if device is not None else torch.cuda.current_device())
    raw_arch = getattr(props, "gcnArchName", "") or ""
    arch = raw_arch.split(":", 1)[0].strip() or "unknown"
    num_cus = int(props.multi_processor_count)
    return arch, num_cus


def _parse_inline_launch(spec_str: str) -> Dict[str, int]:
    out: Dict[str, int] = {}
    for item in spec_str.split(","):
        item = item.strip()
        if not item:
            continue
        if "=" not in item:
            raise ValueError(f"Invalid inline launch override {item!r}; expected key=int")
        k, v = item.split("=", 1)
        canon = _LAUNCH_KEY_ALIASES.get(k.strip())
        if canon is None:
            raise ValueError(
                f"Unknown launch override key {k.strip()!r} "
                f"(allowed: {sorted(_LAUNCH_KEY_ALIASES.keys())})"
            )
        out[canon] = int(v.strip())
    return out


class MegaMoeDispatcher:
    """Built once per SymmBuffer; hot path is pure in-memory O(log B) bisect + O(1) KernelHandle."""

    def __init__(
        self,
        arch: str,
        num_cus: int,
        contract: InitContract,
        num_experts: int,
        num_ranks: int,
        num_topk: int,
        hidden: int,
        intermediate_hidden: int,
        num_max_tokens_per_rank: int,
        pool_tokens: int,
        ring_pool_tokens: int,
        kernel_metas: Dict[str, Any],
        build_launch_config: Callable[[str, Dict[str, Any]], Any],
        config_root: Optional[Path] = None,
        rank_idx: int = 0,
    ):
        self.arch = arch
        self.num_cus = int(num_cus)
        self.contract = contract
        self.num_experts = int(num_experts)
        self.num_ranks = int(num_ranks)
        self.num_topk = int(num_topk)
        self.hidden = int(hidden)
        self.intermediate_hidden = int(intermediate_hidden)
        self.num_max_tokens_per_rank = int(num_max_tokens_per_rank)
        self.tok2exp = float(self.num_ranks * self.num_topk) / float(self.num_experts)
        self._build_launch_config = build_launch_config
        self._rank_idx = int(rank_idx)
        self._config_root = (
            Path(config_root)
            if config_root is not None
            else Path(__file__).resolve().parent.parent / "configs"
        )

        # 1. Pre-filter candidates by pool/ring BM divisibility constraints.
        self.valid_metas: Dict[str, Any] = {}
        for kid, meta in kernel_metas.items():
            bm = int(meta["bm"])
            if contract.buffer_layout in ("unified_full", "unified_ring"):
                if pool_tokens > 0 and pool_tokens % bm != 0:
                    continue
                if contract.buffer_layout == "unified_ring" and ring_pool_tokens > 0 and ring_pool_tokens % bm != 0:
                    continue
            self.valid_metas[kid] = meta

        # 2. Snapshot runtime-invariant env flags (zero os.environ calls on hot path).
        self._ht_on_empty = os.environ.get("DG_MEGA_HT_ON_EMPTY", "1") != "0"
        self._cfg_actual = os.environ.get("DG_MEGA_CFG_ACTUAL", "1") != "0"
        self._log_tactic = os.environ.get("DG_MEGA_LOG_TACTIC", "0") == "1"
        self._logged_buckets: set = set()

        # 3. Check environment overrides (DG_MEGA_TACTIC > legacy env > JSON tables).
        self._pinned_tactic = self._resolve_env_override() if self.valid_metas else None
        self._tables: List[Tuple[str, str, str, List[float], Dict[float, Optional[MoeTactic]]]] = []
        if self.valid_metas and self._pinned_tactic is None:
            self._load_candidate_tables(
                arch, self.num_cus, contract,
                self.num_experts, self.num_ranks, self.num_topk,
                self.hidden, self.intermediate_hidden,
            )
        self._registered_fallback = None

        if self._log_tactic and self._rank_idx == 0:
            if self._pinned_tactic is not None:
                print(
                    f"[MegaMoE Tactic] init contract={contract} candidates={len(self.valid_metas)} "
                    f"pinned={self._pinned_tactic.kernel_id or '<cpp_fallback>'} "
                    f"launch={self._pinned_tactic.launch} source={self._pinned_tactic.source}",
                    flush=True,
                )
            else:
                table_desc = [f"{src}:{p}" for src, p, _, _, _ in self._tables]
                fallback = (self._registered_fallback.kernel_id
                            if self._registered_fallback is not None else "cpp_fallback")
                print(
                    f"[MegaMoE Tactic] init contract={contract} candidates={len(self.valid_metas)} "
                    f"tables={table_desc or [f'<none -> {fallback}>']}",
                    flush=True,
                )

    @property
    def has_env_override(self) -> bool:
        return self._pinned_tactic is not None

    @property
    def loaded_table_paths(self) -> List[Tuple[str, str]]:
        return [(src, path_str) for src, path_str, _, _, _ in self._tables]

    def _launch_is_supported(self, kernel_id: str, launch: Dict[str, Any]) -> bool:
        meta = self.valid_metas.get(kernel_id)
        if meta is None or not isinstance(launch, dict):
            return False
        if self.contract.quant_mode == "wfp4a8" and self.contract.buffer_layout == "decode_phased":
            # Push has no pull/compute split, but supports optional split_k_threshold (-1=off, 0=auto, >0=explicit).
            for key, value in launch.items():
                if key not in ("ctas_per_cu", "grid_size", "split_k_threshold") or type(value) is not int:
                    return False
                if key == "split_k_threshold":
                    if not -1 <= value <= 0x7fffffff:
                        return False
                elif not 0 <= value <= 0x7fffffff:
                    return False
        try:
            ndisp = int(launch.get("num_dispatch_ctas", 0) or 0)
            cpc = int(launch.get("ctas_per_cu", 0) or 0)
            grid_size = int(launch.get("grid_size", 0) or 0)
            ov_thresh = int(launch.get("overlap_threshold", 0) or 0)
            pull_blocks = int(launch.get("pull_blocks", 0) or 0)
        except (TypeError, ValueError):
            return False
        if ndisp < 0 or cpc < 0 or grid_size < 0 or ov_thresh < 0 or pull_blocks < 0:
            return False
        supported_ndisp = meta.get("supported_ndisp") or []
        if ndisp > 0 and supported_ndisp and ndisp not in supported_ndisp:
            return False
        meta_cpc = int(meta.get("ctas_per_cu", 0) or 0)
        if cpc > 0 and meta_cpc > 0 and cpc != meta_cpc:
            return False
        effective_grid = (
            grid_size
            if grid_size > 0
            else (self.num_cus * meta_cpc if self.num_cus > 0 and meta_cpc > 0 else 0)
        )
        if (
            self.contract.buffer_layout in ("decode_phased", "w4a8_decode_phased")
            and grid_size > 0
            and self.num_cus > 0
            and meta_cpc > 0
            and grid_size != self.num_cus * meta_cpc
        ):
            return False
        if pull_blocks > 0 and effective_grid > 0 and pull_blocks >= effective_grid:
            return False
        return True

    def make_tactic(
        self,
        kernel_id: str,
        launch: Optional[Dict[str, Any]] = None,
        source: str = "explicit",
    ) -> MoeTactic:
        """Build a pre-resolved MoeTactic for an explicit canonical kernel_id."""
        if kernel_id not in self.valid_metas:
            raise ValueError(
                f"kernel_id={kernel_id!r} is not valid/compiled for {self.contract} "
                f"(available: {sorted(self.valid_metas.keys())})"
            )
        rt = dict(launch) if launch else {}
        if not self._launch_is_supported(kernel_id, rt):
            raise ValueError(
                f"launch={rt!r} is not supported by kernel_id={kernel_id!r} "
                f"(supported_ndisp={self.valid_metas[kernel_id].get('supported_ndisp')})"
            )
        meta = self.valid_metas[kernel_id]
        return MoeTactic(
            kernel_id=kernel_id,
            kernel_handle=int(meta["handle"]),
            launch_config=self._build_launch_config(self.contract.quant_mode, rt),
            launch=rt,
            source=source,
        )

    def resolve_selector(self, raw: str, source: str = "env") -> MoeTactic:
        """Resolve 3-mode tactic selector:
          1. Canonical kernel_id string
          2. Structured JSON object (exact kernel_id or KernelDescriptor field filter + launch)
          3. Glob shorthand with optional ':k=v,...' inline launch overrides
        """
        raw = raw.strip()
        if raw.startswith("{"):
            obj = json.loads(raw)
            if not isinstance(obj, dict):
                raise ValueError(f"DG_MEGA_TACTIC JSON must be an object, got {type(obj).__name__}")
            launch = obj.get("launch", obj.get("runtime", {})) or {}
            if "kernel_id" in obj:
                return self.make_tactic(str(obj["kernel_id"]), launch, source=source)
            # Structured descriptor filter: match all specified keys against meta["spec"]
            filter_keys = {k: v for k, v in obj.items() if k not in ("launch", "runtime")}
            if not filter_keys:
                raise ValueError("DG_MEGA_TACTIC JSON filter must specify kernel_id or descriptor fields")
            matches = []
            for kid, meta in sorted(self.valid_metas.items()):
                spec = meta.get("spec", {})
                if all(spec.get(fk) == fv for fk, fv in filter_keys.items()):
                    matches.append(kid)
            if len(matches) == 1:
                return self.make_tactic(matches[0], launch, source=source)
            if not matches:
                raise ValueError(
                    f"DG_MEGA_TACTIC filter {filter_keys!r} matched 0 compiled kernels "
                    f"(available: {sorted(self.valid_metas.keys())})"
                )
            raise ValueError(
                f"DG_MEGA_TACTIC filter {filter_keys!r} is ambiguous; matched {len(matches)} kernels: {matches}"
            )

        # Inline launch suffix: "<pattern>:ndisp=4,grid=192"
        pattern = raw
        launch: Dict[str, int] = {}
        if ":" in raw:
            pattern, launch_str = raw.split(":", 1)
            pattern = pattern.strip()
            launch = _parse_inline_launch(launch_str)

        if pattern in self.valid_metas:
            return self.make_tactic(pattern, launch, source=source)

        # Glob / wildcard shorthand match
        matches = [kid for kid in sorted(self.valid_metas.keys()) if fnmatch.fnmatchcase(kid, pattern)]
        if len(matches) == 1:
            return self.make_tactic(matches[0], launch, source=source)
        if not matches:
            raise ValueError(
                f"DG_MEGA_TACTIC={raw!r} matched 0 compiled kernels for {self.contract} "
                f"(available: {sorted(self.valid_metas.keys())})"
            )
        raise ValueError(
            f"DG_MEGA_TACTIC={raw!r} is ambiguous; matched {len(matches)} kernels: {matches}"
        )

    def _resolve_env_override(self) -> Optional[MoeTactic]:
        raw = os.environ.get("DG_MEGA_TACTIC", "").strip()
        if raw:
            return self.resolve_selector(raw, source="env")
        for env_key in _LEGACY_OVERRIDE_ENVS.get(self.contract.quant_mode, ()):
            if os.environ.get(env_key, "").strip() != "":
                return MoeTactic(kernel_id="", source="env_legacy_cpp")
        return None

    def _candidate_paths(
        self, arch: str, num_cus: int, c: InitContract,
        e: int, ep: int, topk: int, h: int, ih: int,
    ) -> List[Tuple[str, Path]]:
        override = os.environ.get("DG_MEGA_CONFIG", "").strip()
        if override:
            return [("env_file", Path(override))]
        base_bl = self._config_root / arch / c.quant_mode / c.transport / c.weight_layout / c.buffer_layout
        base_legacy = self._config_root / arch / c.quant_mode / c.transport / c.weight_layout
        stems = [
            ("exact",   f"E{e}_EP{ep}_TK{topk}_H{h}_IH{ih}"),
            ("shape",   f"TK{topk}_H{h}_IH{ih}"),
            ("default", "DEFAULT"),
        ]
        paths: List[Tuple[str, Path]] = []
        for source, stem in stems:
            for suffix in (f"_CU{num_cus}", ""):
                paths.append((source, base_bl / f"{stem}{suffix}.json"))
            for suffix in (f"_CU{num_cus}", ""):
                paths.append((source, base_legacy / f"{stem}{suffix}.json"))
        return paths

    def _resolve_bucket_entry(self, item: Dict[str, Any], source: str) -> Optional[MoeTactic]:
        """Walk primary -> fallbacks and return the first compiled & legal MoeTactic.

        An explicit ``mode == "cpp_fallback"`` entry resolves to a sentinel
        ``MoeTactic(kernel_id="", source=f"{source}_cpp_fallback")`` so ``select()``
        stops and falls back to C++ heuristic instead of clamping to a neighboring
        bucket or falling through to a lower-priority table.
        """
        if item.get("mode") == "cpp_fallback":
            return MoeTactic(kernel_id="", source=f"{source}_cpp_fallback")

        chain: List[Dict[str, Any]] = [item]
        fallbacks = item.get("fallbacks")
        if isinstance(fallbacks, list):
            chain.extend(fb for fb in fallbacks if isinstance(fb, dict))

        for idx, cand in enumerate(chain):
            if cand.get("mode") == "cpp_fallback":
                return MoeTactic(kernel_id="", source=f"{source}_fb{idx}_cpp_fallback")
            kid = cand.get("kernel_id", "")
            if not kid:
                continue
            launch = cand.get("launch", {})
            if launch is None:
                launch = {}
            if not isinstance(launch, dict):
                continue
            if self._launch_is_supported(kid, launch):
                eff_source = source if idx == 0 else f"{source}_fb{idx}"
                return self.make_tactic(kid, launch, source=eff_source)
        return None

    def _load_candidate_tables(self, arch: str, num_cus: int, c: InitContract,
                               e: int, ep: int, topk: int, h: int, ih: int) -> None:
        for source, path in self._candidate_paths(arch, num_cus, c, e, ep, topk, h, ih):
            if not path.is_file():
                continue
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                if not isinstance(data, dict):
                    raise ValueError("top-level JSON must be an object")
                meta = data.get("meta", {})
                if not isinstance(meta, dict):
                    raise ValueError("'meta' must be an object")
                if meta.get("arch") and str(meta["arch"]) != arch:
                    warnings.warn(
                        f"[MegaMoE Tactic] Ignoring table {path}: arch={meta['arch']!r} != {arch!r}",
                        RuntimeWarning,
                        stacklevel=2,
                    )
                    continue
                if meta.get("quant_mode") and str(meta["quant_mode"]) != c.quant_mode:
                    warnings.warn(
                        f"[MegaMoE Tactic] Ignoring table {path}: quant_mode={meta['quant_mode']!r} != {c.quant_mode!r}",
                        RuntimeWarning,
                        stacklevel=2,
                    )
                    continue
                if meta.get("bucket_key") and str(meta["bucket_key"]) != "expected_tokens_per_expert":
                    warnings.warn(
                        f"[MegaMoE Tactic] Ignoring table {path}: unsupported bucket_key={meta['bucket_key']!r}",
                        RuntimeWarning,
                        stacklevel=2,
                    )
                    continue
                if meta.get("weight_layout") and meta["weight_layout"] != c.weight_layout:
                    continue
                if meta.get("buffer_layout") and meta["buffer_layout"] != c.buffer_layout:
                    continue
                if c.scale_mode and meta.get("scale_mode") and meta["scale_mode"] != c.scale_mode:
                    continue
                empty_policy = str(meta.get("empty_rank_policy", "capacity_expected"))
                raw_buckets = data.get("buckets", {})
                if not isinstance(raw_buckets, dict):
                    raise ValueError("'buckets' must be an object")
                bucket_map: Dict[float, Optional[MoeTactic]] = {}
                has_any_valid = False
                for k_str, item in raw_buckets.items():
                    if not isinstance(item, dict):
                        continue
                    tactic = self._resolve_bucket_entry(item, source=source)
                    # Keep the original bucket key (None if all candidates are invalid)
                    # so select() falls through to the next table instead of clamping
                    # to a neighboring bucket in this table.
                    bucket_map[float(k_str)] = tactic
                    if tactic is not None:
                        has_any_valid = True
                if has_any_valid:
                    self._tables.append((source, str(path), empty_policy, sorted(bucket_map.keys()), bucket_map))
            except (OSError, json.JSONDecodeError, ValueError, TypeError) as exc:
                warnings.warn(
                    f"[MegaMoE Tactic] Ignoring unreadable/corrupted config table {path}: {exc}",
                    RuntimeWarning,
                    stacklevel=2,
                )
                continue

    def compute_expected(self, num_tokens: int, tokens_all_ranks: int = -1,
                         empty_policy: str = "capacity_expected") -> float:
        if tokens_all_ranks >= 0:
            return float(tokens_all_ranks * self.num_topk) / float(self.num_experts)
        # 0-token empty-rank protection: when DP is imbalanced and global token sum is unknown,
        # an empty sending rank still receives expert traffic from peer ranks.
        if num_tokens == 0 and empty_policy == "capacity_expected" and self._ht_on_empty:
            return float(self.num_max_tokens_per_rank) * self.tok2exp
        base_tokens = num_tokens if self._cfg_actual else self.num_max_tokens_per_rank
        return float(base_tokens) * self.tok2exp

    def select(self, num_tokens: int, tokens_all_ranks: int = -1) -> MoeTactic:
        if self._pinned_tactic is not None:
            return self._pinned_tactic

        for _source, _path_str, empty_policy, keys, bucket_map in self._tables:
            expected = self.compute_expected(num_tokens, tokens_all_ranks, empty_policy)
            idx = bisect_left(keys, expected - 1e-5)
            sel_key = keys[idx] if idx < len(keys) else keys[-1]
            tactic = bucket_map[sel_key]
            if tactic is None:
                continue
            if self._log_tactic and self._rank_idx == 0 and sel_key not in self._logged_buckets:
                self._logged_buckets.add(sel_key)
                print(
                    f"[MegaMoE Tactic] rank=0 T={num_tokens} (epe={expected:.4f} -> bucket={sel_key}) "
                    f"-> {tactic.kernel_id or '<cpp_fallback>'} launch={tactic.launch} (source={tactic.source})",
                    flush=True,
                )
            return tactic

        if self._registered_fallback is not None:
            return self._registered_fallback
        return MoeTactic(kernel_id="", source="cpp_fallback")
