import json
import os
from functools import lru_cache
from typing import Any


DEFAULT_W8A8_MASKED_MODE = 1100
DEFAULT_W8A8_MASKED_MODE_BY_LAYOUT: dict[str, int] = {
    "asm": 1000,
    "hipc": 1100,
    "hipc_pair32": 1000,
    "hipc_pair32_v2": 1001,
}
W8A8_MASKED_CONFIG_DIR = "w8a8_masked"


def _configs_dir() -> str:
    return os.path.dirname(os.path.realpath(__file__))


def _current_gfx_arch() -> str:
    override = os.environ.get("DEEPGEMM_W8A8_INT8_MASKED_ARCH")
    if override:
        return override.lower()

    try:
        import torch

        if torch.cuda.is_available():
            arch = torch.cuda.get_device_properties(torch.cuda.current_device()).gcnArchName
            arch = arch.split(":", 1)[0].lower()
            if arch:
                return arch
    except Exception:
        pass
    return "unknown"


def _current_num_cus() -> int | None:
    try:
        override = int(os.environ.get("DEEPGEMM_GPU_CUS", "0"))
        if override > 0:
            return override
    except ValueError:
        pass

    try:
        import torch

        if torch.cuda.is_available():
            return int(torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count)
    except Exception:
        pass
    return None


def _config_file_candidates(
    arch: str, layout_dir: str, n: int, k: int, experts: int | None, num_cus: int | None = None
) -> tuple[str, ...]:
    override = os.environ.get("DEEPGEMM_W8A8_INT8_MASKED_CONFIG")
    if override:
        return (override,)
    arch_config_dir = os.path.join(_configs_dir(), arch, W8A8_MASKED_CONFIG_DIR)
    if layout_dir and os.path.isdir(os.path.join(arch_config_dir, layout_dir)):
        arch_config_dir = os.path.join(arch_config_dir, layout_dir)
    e_candidates = ()
    if experts is not None:
        e_candidates = (
            os.path.join(arch_config_dir, f"DEEPGEMM_W8A8_INT8_MASKED_E{experts}_N{n}_K{k}.json"),
            os.path.join(arch_config_dir, f"DEEPGEMM_W8A8_INT8_MASKED_E{experts}.json"),
        )
    arch_candidates = (
        *e_candidates,
        os.path.join(arch_config_dir, f"DEEPGEMM_W8A8_INT8_MASKED_N{n}_K{k}.json"),
        os.path.join(arch_config_dir, "DEEPGEMM_W8A8_INT8_MASKED_DEFAULT.json"),
    )
    cu_candidates = ()
    if num_cus is not None and num_cus > 0:
        cu_candidates = tuple(f"{os.path.splitext(path)[0]}_CU{num_cus}.json" for path in arch_candidates)
        return cu_candidates
    return arch_candidates


@lru_cache(maxsize=256)
def _load_w8a8_masked_config(
    arch: str, layout_dir: str, n: int, k: int, experts: int | None, num_cus: int | None = None
) -> dict[str, Any]:
    for path in _config_file_candidates(arch, layout_dir, n, k, experts, num_cus):
        try:
            with open(path, "r") as file:
                return json.load(file)
        except FileNotFoundError:
            continue
    return {}


def _lookup_expected_m_config(
    config_infos: dict[str, Any],
    expected_m: int,
) -> dict[str, Any]:
    raw_configs = config_infos.get("configs", config_infos)
    int_keys = []
    for raw_key in raw_configs.keys():
        try:
            int_keys.append(int(raw_key))
        except (TypeError, ValueError):
            continue
    if not int_keys:
        return {}
    selected_m = min((m for m in int_keys if m >= expected_m), default=None)
    if selected_m is None:
        return {}
    config = raw_configs.get(str(selected_m), {})
    return config if isinstance(config, dict) else {}


def select_w8a8_masked_mode(
    expected_m: int, n: int, k: int, experts: int = None, layout_dir: str = ""
) -> int:
    arch = _current_gfx_arch()
    num_cus = _current_num_cus() if arch == "gfx938" else None
    config_infos = _load_w8a8_masked_config(
        arch,
        layout_dir or "",
        int(n),
        int(k),
        None if experts is None else int(experts),
        num_cus,
    )
    config = _lookup_expected_m_config(config_infos, int(expected_m))
    default_mode = DEFAULT_W8A8_MASKED_MODE_BY_LAYOUT.get(layout_dir, DEFAULT_W8A8_MASKED_MODE)
    return int(config.get("MODE", default_mode))
