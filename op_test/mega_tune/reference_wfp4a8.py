"""PyTorch reference for channelwise WFP4A8 decode."""

import torch
import torch.distributed as dist
import torch.nn.functional as F


FP4_E2M1_LUT = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
]


def dequant_fp4_e2m1(packed_u8: torch.Tensor) -> torch.Tensor:
    """Unpack [..., K/2] uint8 FP4 E2M1 -> [..., K] float32."""
    lut = torch.tensor(FP4_E2M1_LUT, device=packed_u8.device, dtype=torch.float32)
    lo = (packed_u8 & 0x0F).to(torch.long)
    hi = ((packed_u8 >> 4) & 0x0F).to(torch.long)
    out = torch.stack([lut[lo], lut[hi]], dim=-1)
    return out.reshape(*packed_u8.shape[:-1], packed_u8.shape[-1] * 2)


def quant_fp8_per_token(x_bf16: torch.Tensor, min_amax: float = 1e-10) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-token symmetric FP8 E4M3FN quantization matching mega_moe_preprocess."""
    x_f32 = x_bf16.float()
    amax = x_f32.abs().amax(dim=-1, keepdim=True).clamp(min=min_amax)
    scale = amax / 448.0
    x_q = (x_f32 / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return x_q, scale.squeeze(-1)


def swiglu_clamped_bf16(gate_bf16: torch.Tensor, up_bf16: torch.Tensor, clamp: float) -> torch.Tensor:
    g = gate_bf16.float()
    u = up_bf16.float()
    silu = F.silu(g)
    if clamp < float("inf"):
        silu = silu.clamp(max=clamp)
        u = u.clamp(-clamp, clamp)
    return (silu * u).to(torch.bfloat16)


@torch.no_grad()
def reference_wfp4a8_moe_ep(
    x_bf16: torch.Tensor,         # [T, H] BF16 (local rank's tokens)
    topk_idx: torch.Tensor,       # [T, topk] int64
    topk_weights: torch.Tensor,   # [T, topk] float32
    w1_fp4_local: torch.Tensor,   # [E_local, 2*IH, H/2] uint8
    w1_sf_local: torch.Tensor,    # [E_local, 2*IH] float32
    w2_fp4_local: torch.Tensor,   # [E_local, H, IH/2] uint8
    w2_sf_local: torch.Tensor,    # [E_local, H] float32
    rank: int,
    world_size: int,
    num_experts: int,
    clamp: float,
) -> torch.Tensor:
    """Exact distributed reference matching WFP4A8 channelwise decode semantics."""
    T, H = x_bf16.shape
    topk = topk_idx.shape[1]
    epr = num_experts // world_size
    IH = w1_fp4_local.shape[1] // 2

    # Per-token FP8 quantization on sender side (same as mega_moe_preprocess).
    x_q_local, x_sf_local = quant_fp8_per_token(x_bf16, min_amax=1e-4)
    x_deq_local = x_q_local.float() * x_sf_local.unsqueeze(-1)

    # All-gather inputs across EP ranks.
    all_x = [torch.empty_like(x_deq_local) for _ in range(world_size)]
    all_idx = [torch.empty_like(topk_idx) for _ in range(world_size)]
    dist.all_gather(all_x, x_deq_local)
    dist.all_gather(all_idx, topk_idx)

    # Local rank computes outputs for its owned experts [rank*epr, (rank+1)*epr).
    local_combines = [
        torch.zeros((T, topk, H), device=x_bf16.device, dtype=torch.bfloat16)
        for _ in range(world_size)
    ]

    e_lo = rank * epr
    for local_e in range(epr):
        global_e = e_lo + local_e
        # Gather all (src_rank, tok, k) routed to global_e
        rows_x = []
        meta = []
        for r in range(world_size):
            matches = (all_idx[r] == global_e).nonzero(as_tuple=False)
            for m in range(matches.shape[0]):
                tok = int(matches[m, 0].item())
                k = int(matches[m, 1].item())
                rows_x.append(all_x[r][tok])
                meta.append((r, tok, k))
        if not rows_x:
            continue

        a1 = torch.stack(rows_x, dim=0)  # [M_e, H] float32
        w1 = dequant_fp4_e2m1(w1_fp4_local[local_e]) * w1_sf_local[local_e].unsqueeze(-1)
        y1 = (a1 @ w1.t()).to(torch.bfloat16)  # [M_e, 2*IH] BF16
        act = swiglu_clamped_bf16(y1[:, :IH], y1[:, IH:], clamp)  # [M_e, IH] BF16

        a2_q, a2_sf = quant_fp8_per_token(act)
        a2 = a2_q.float() * a2_sf.unsqueeze(-1)
        w2 = dequant_fp4_e2m1(w2_fp4_local[local_e]) * w2_sf_local[local_e].unsqueeze(-1)
        y2 = (a2 @ w2.t()).to(torch.bfloat16)  # [M_e, H] BF16

        for i, (r, tok, k) in enumerate(meta):
            local_combines[r][tok, k] = y2[i]

    # Reduce-scatter (sum across ranks, since each (tok, k) is owned by exactly one rank).
    recv_combine = torch.empty((T, topk, H), device=x_bf16.device, dtype=torch.bfloat16)
    dist.reduce_scatter(recv_combine, local_combines, op=dist.ReduceOp.SUM)

    # Weighted combine in FP32 -> BF16.
    out = (recv_combine.float() * topk_weights.unsqueeze(-1)).sum(dim=1).to(torch.bfloat16)
    return out
