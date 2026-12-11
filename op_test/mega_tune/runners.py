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


class Wfp4a8DecodeRunner(MegaMoeRunner):
    quant_mode = "wfp4a8"
    default_min_cos_sim = 0.985

    def contract_meta(self, transport: str) -> Dict[str, str]:
        from deepgemm.mega.tune.policy import WFP4A8_DECODE_WEIGHT_LAYOUT

        return {
            "quant_mode": "wfp4a8",
            "transport": transport,
            "weight_layout": WFP4A8_DECODE_WEIGHT_LAYOUT,
            "buffer_layout": "decode_phased",
        }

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
        return megamoe.get_symm_buffer_for_mega_moe(
            group=group,
            num_experts=num_experts,
            num_max_tokens_per_rank=cap,
            num_topk=num_topk,
            hidden=hidden,
            intermediate_hidden=ih,
            mode="wfp4a8",
            peer_memory_mode=transport,
        )

    def alloc_and_pack_weights(
        self,
        megamoe: Any,
        epr: int,
        hidden: int,
        ih: int,
        rank: int,
    ) -> Tuple[Any, Any]:
        import torch

        gen = torch.Generator(device="cuda").manual_seed(20261208 + rank)
        w1_u8 = torch.randint(0, 256, (epr, 2 * ih, hidden // 2), generator=gen, device="cuda", dtype=torch.uint8)
        w2_u8 = torch.randint(0, 256, (epr, hidden, ih // 2), generator=gen, device="cuda", dtype=torch.uint8)
        w1_sf = torch.empty((epr, 2 * ih), device="cuda", dtype=torch.float32).uniform_(0.005, 0.02, generator=gen)
        w2_sf = torch.empty((epr, hidden), device="cuda", dtype=torch.float32).uniform_(0.005, 0.02, generator=gen)
        w1_pair, w2_pair = megamoe.transform_weights_for_mega_moe(
            (w1_u8, w1_sf), (w2_u8, w2_sf), mode="wfp4a8"
        )
        return (w1_u8, w1_sf, w2_u8, w2_sf), (w1_pair, w2_pair)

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
        from op_test.mega_tune.reference_wfp4a8 import reference_wfp4a8_moe_ep

        return reference_wfp4a8_moe_ep(
            x_bf16, topk_idx, topk_weights, *raw_weights, rank, world_size, num_experts, clamp,
        )

    def preprocess(
        self,
        megamoe: Any,
        x_bf16: torch.Tensor,
        topk_idx: torch.Tensor,
        topk_weights: torch.Tensor,
        sym_buf: Any,
        num_tokens: int,
    ) -> None:
        megamoe.mega_moe_preprocess(x_bf16, topk_idx, topk_weights, sym_buf, num_tokens, mode="wfp4a8")

    def launch(
        self,
        megamoe: Any,
        y: torch.Tensor,
        packed_weights: Any,
        sym_buf: Any,
        clamp: float,
        tactic: Optional[Any],
    ) -> None:
        w1_pair, w2_pair = packed_weights
        megamoe.wfp4a8_mega_moe(y, w1_pair, w2_pair, sym_buf, activation_clamp=clamp, tactic=tactic)


RUNNER_TYPES: Dict[str, type[MegaMoeRunner]] = {"wfp4a8": Wfp4a8DecodeRunner}


def create_runner(quant_mode: str) -> MegaMoeRunner:
    runner_type = RUNNER_TYPES.get(quant_mode)
    if runner_type is None:
        available = ", ".join(sorted(RUNNER_TYPES)) or "none"
        raise ValueError(f"No MegaMoE tune runner for {quant_mode!r} (available: {available})")
    return runner_type()
