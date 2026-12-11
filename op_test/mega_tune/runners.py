"""Pluggable multi-precision MegaMoE runner adapters for offline tuning.

Each runner encapsulates:
  - SymmBuffer creation
  - Deterministic weight allocation & layout packing
  - Pure PyTorch distributed exact quantization reference (zero deep_ep / rocshmem dependency)
  - Preprocess & fused kernel launch (accepting MoeTactic or None for __cpp_heuristic__)
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any, Dict, Optional, Tuple

if TYPE_CHECKING:
    import torch


class MegaMoeRunner(ABC):
    quant_mode: str
    default_min_cos_sim: float

    @abstractmethod
    def contract_meta(self, transport: str) -> Dict[str, str]:
        """Return dict with quant_mode, transport, weight_layout, buffer_layout."""

    @abstractmethod
    def build_symm_buffer(
        self,
        megamoe: Any,
        group: Any,
        num_experts: int,
        cap: int,
        num_topk: int,
        hidden: int,
        ih: int,
        transport: str,
    ) -> Any:
        pass

    @abstractmethod
    def alloc_and_pack_weights(
        self,
        megamoe: Any,
        epr: int,
        hidden: int,
        ih: int,
        rank: int,
    ) -> Tuple[Any, Any]:
        """Return (raw_weights_for_ref, packed_weights_for_kernel)."""

    @abstractmethod
    def compute_reference(
        self,
        x_bf16: torch.Tensor,
        topk_idx: torch.Tensor,
        topk_weights: torch.Tensor,
        raw_weights: Any,
        rank: int,
        world_size: int,
        num_experts: int,
        clamp: float,
    ) -> torch.Tensor:
        pass

    @abstractmethod
    def preprocess(
        self,
        megamoe: Any,
        x_bf16: torch.Tensor,
        topk_idx: torch.Tensor,
        topk_weights: torch.Tensor,
        sym_buf: Any,
        num_tokens: int,
    ) -> None:
        pass

    @abstractmethod
    def launch(
        self,
        megamoe: Any,
        y: torch.Tensor,
        packed_weights: Any,
        sym_buf: Any,
        clamp: float,
        tactic: Optional[Any],
    ) -> None:
        pass

RUNNER_TYPES: Dict[str, type[MegaMoeRunner]] = {}


def create_runner(quant_mode: str) -> MegaMoeRunner:
    runner_type = RUNNER_TYPES.get(quant_mode)
    if runner_type is None:
        available = ", ".join(sorted(RUNNER_TYPES)) or "none"
        raise ValueError(f"No MegaMoE tune runner for {quant_mode!r} (available: {available})")
    return runner_type()
