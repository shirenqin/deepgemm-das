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


class W4a8DecodeRunner(MegaMoeRunner):
    """INT4 FAST3 decode with FP32 SwiGLU and group-256 INT8 requantization.

    The shared worker enumerates registered tiles and measures Cold-L2 HIP
    Graph replay; use --no-prune to measure every resident candidate.
    """

    quant_mode = "w4a8"
    default_min_cos_sim = 0.995

    def contract_meta(self, transport: str) -> Dict[str, str]:
        from deepgemm.mega.tune.policy import (
            W4A8_DECODE_WEIGHT_LAYOUT, W4A8_DECODE_BUFFER_LAYOUT, W4A8_DECODE_SCALE_MODE,
        )

        return {
            "quant_mode": self.quant_mode,
            "transport": transport,
            "weight_layout": W4A8_DECODE_WEIGHT_LAYOUT,
            "buffer_layout": W4A8_DECODE_BUFFER_LAYOUT,
        }

    def build_symm_buffer(
        self, megamoe: Any, group: Any, num_experts: int, cap: int,
        num_topk: int, hidden: int, ih: int, transport: str,
    ) -> Any:
        return megamoe.get_symm_buffer_for_mega_moe(
            group=group, num_experts=num_experts, num_max_tokens_per_rank=cap,
            num_topk=num_topk, hidden=hidden, intermediate_hidden=ih,
            mode=self.quant_mode, decode=True, peer_memory_mode=transport,
        )

    def alloc_and_pack_weights(
        self, megamoe: Any, epr: int, hidden: int, ih: int, rank: int,
    ) -> Tuple[Any, Any]:
        import torch

        gen = torch.Generator(device="cuda").manual_seed(20261212 + rank)
        w1 = torch.randint(0, 16, (epr, 2 * ih, hidden), generator=gen, device="cuda", dtype=torch.uint8)
        w2 = torch.randint(0, 16, (epr, hidden, ih), generator=gen, device="cuda", dtype=torch.uint8)
        sf1 = torch.empty((epr, 2 * ih), device="cuda", dtype=torch.float32).uniform_(0.005, 0.02, generator=gen)
        sf2 = torch.empty((epr, hidden), device="cuda", dtype=torch.float32).uniform_(0.005, 0.02, generator=gen)
        packed = megamoe.transform_weights_for_mega_moe(
            (w1, sf1), (w2, sf2), mode=self.quant_mode, decode=True, signed_nibble=False,
        )
        return (w1, sf1, w2, sf2), packed

    @staticmethod
    def _quant_int8(x: torch.Tensor, min_amax: float) -> Tuple[torch.Tensor, torch.Tensor]:
        """Quantize the last axis; callers reshape it to select Q256 groups."""
        import torch

        x = x.float()
        scale = x.abs().amax(dim=-1, keepdim=True).clamp_min(min_amax) / 127.0
        return (x / scale).round().clamp(-127, 127).to(torch.int8), scale

    def compute_reference(
        self, x_bf16: torch.Tensor, topk_idx: torch.Tensor, topk_weights: torch.Tensor,
        raw_weights: Any, rank: int, world_size: int, num_experts: int, clamp: float,
    ) -> torch.Tensor:
        """Pure PyTorch all-gather/local experts/reduce-scatter Q256 reference.

        Keep L1 outputs and SwiGLU in FP32, clamp gate before SiLU, quantize
        each 256-channel group separately, and round L2 to BF16 before combine.
        Raw nibbles use the legacy unsigned-minus-eight convention.
        """
        import torch
        import torch.distributed as dist

        w1, sf1, w2, sf2 = raw_weights
        tokens, hidden = x_bf16.shape
        topk = topk_idx.shape[1]
        epr = num_experts // world_size
        ih = w2.shape[-1]
        xq, xs = self._quant_int8(x_bf16, 1e-4)
        all_x = [torch.empty_like(xq) for _ in range(world_size)]
        all_sf = [torch.empty_like(xs) for _ in range(world_size)]
        all_idx = [torch.empty_like(topk_idx) for _ in range(world_size)]
        dist.all_gather(all_x, xq)
        dist.all_gather(all_sf, xs)
        dist.all_gather(all_idx, topk_idx)
        combines = [
            torch.zeros((tokens, topk, hidden), device=x_bf16.device, dtype=torch.bfloat16)
            for _ in range(world_size)
        ]
        for expert in range(epr):
            routes = [(r, (idx == rank * epr + expert).nonzero(as_tuple=True))
                      for r, idx in enumerate(all_idx)]
            routes = [(r, tok, k) for r, (tok, k) in routes if tok.numel()]
            if not routes:
                continue
            a = torch.cat([all_x[r][tok] for r, tok, _ in routes]).float()
            sa = torch.cat([all_sf[r][tok] for r, tok, _ in routes])
            # Integer products are exactly representable for these K dimensions.
            y1 = (a @ (w1[expert].float() - 8).t()) * sa * sf1[expert]
            gate = y1[:, :ih].clamp(max=clamp)
            up = y1[:, ih:].clamp(-clamp, clamp)
            act = gate / (1.0 + torch.exp(-gate)) * up
            aq, asc = self._quant_int8(act.reshape(-1, ih // 256, 256), 1e-10)
            # Match the kernel's FP32 accumulation of independently scaled Q256 groups.
            y2 = torch.zeros((a.shape[0], hidden), device=a.device, dtype=torch.float32)
            for q in range(ih // 256):
                b = w2[expert, :, q * 256:(q + 1) * 256].float() - 8
                y2.add_((aq[:, q].float() @ b.t()) * asc[:, q])
            y2 = (y2 * sf2[expert]).to(torch.bfloat16)
            offset = 0
            for r, tok, k in routes:
                count = tok.numel()
                combines[r][tok, k] = y2[offset:offset + count]
                offset += count
        recv = torch.empty_like(combines[rank])
        dist.reduce_scatter(recv, combines, op=dist.ReduceOp.SUM)
        return (recv.float() * topk_weights.unsqueeze(-1)).sum(dim=1).to(torch.bfloat16)

    def preprocess(
        self, megamoe: Any, x_bf16: torch.Tensor, topk_idx: torch.Tensor,
        topk_weights: torch.Tensor, sym_buf: Any, num_tokens: int,
    ) -> None:
        megamoe.mega_moe_preprocess(
            x_bf16, topk_idx, topk_weights, sym_buf, num_tokens, mode=self.quant_mode,
        )

    def launch(
        self, megamoe: Any, y: torch.Tensor, packed_weights: Any,
        sym_buf: Any, clamp: float, tactic: Optional[Any],
    ) -> None:
        megamoe.fp8_mega_moe(
            y, *packed_weights, sym_buf, activation_clamp=clamp,
            mode=self.quant_mode, fast_math=False, tactic=tactic,
        )


RUNNER_TYPES: Dict[str, type[MegaMoeRunner]] = {
    "wfp4a8": Wfp4a8DecodeRunner,
    "w4a8": W4a8DecodeRunner,
}


def create_runner(quant_mode: str) -> MegaMoeRunner:
    runner_type = RUNNER_TYPES.get(quant_mode)
    if runner_type is None:
        available = ", ".join(sorted(RUNNER_TYPES)) or "none"
        raise ValueError(f"No MegaMoE tune runner for {quant_mode!r} (available: {available})")
    return runner_type()
