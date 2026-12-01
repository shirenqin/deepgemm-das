# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""Non-paged MQA with Tensor inputs for dense output and tuples for compact output."""
from typing import Optional, Tuple, overload

import torch
from torch import Tensor

from . import op

__all__ = ["mqa_logits"]

_ORDINARY_QK_DTYPES = (torch.bfloat16, torch.int8, torch.float8_e4m3fn)


def _tensor_mqa_logits(
    Q: Tensor,
    K: Tensor,
    Weights: Tensor,
    ks: Tensor,
    ke: Tensor,
    kv_scale: Optional[Tensor] = None,
    clean_logit: bool = True,
    D_out: Optional[Tensor] = None,
    *, max_seqlen_k: None = None,
) -> Tensor:
    """Sum_h(ReLU(Q[m,h,:] @ K[n,:]) * Weights[m,h]), masked by [ks,ke).

    Q/K dtype selects BF16, INT8 or FP8 E4M3FN. Quantized Q scales must
    already be included in Weights. INT8 requires kv_scale; FP8 accepts it
    optionally; BF16 rejects it. BF16/INT8 target gfx936/gfx938; FP8 targets gfx938.

    Dense output is FP32 [M,N]. clean_logit=True fills invalid cells with -inf.
    With clean_logit=False only window values are defined; skipped tiles
    preserve caller contents. D_out may supply a compatible output buffer.

    Calls are asynchronous on the current stream and support graph capture.
    """
    if max_seqlen_k is not None:
        raise TypeError("compact mqa_logits requires tuple inputs q=(q_data, None) and kv=(kv_data, kv_scale)")
    q_seq_len, num_heads, head_dim = Q.shape
    kv_seq_len = K.shape[0]
    assert num_heads in [1, 2, 4, 8, 16, 32, 64, 128], "num_heads must be a power of two in [1,128]"
    assert head_dim == 128, "head_dim only supports 128"
    return op.mqa_logits(
        Q, K, Weights, ks, ke, q_seq_len, kv_seq_len, num_heads, head_dim,
        kv_scale, clean_logit, D_out,
    )


def _tuple_mqa_logits(
    q: Tuple[Tensor, None],
    kv: Tuple[Tensor, Optional[Tensor]],
    weights: Tensor,
    cu_seq_len_k_start: Tensor,
    cu_seq_len_k_end: Tensor,
    max_seqlen_k: int,
    schedule_meta: None = None,
    *,
    clean_logits: bool = False,
) -> Tensor:
    if schedule_meta is not None:
        raise NotImplementedError("schedule_meta is unsupported by the non-paged MQA backend")
    if not isinstance(q, tuple) or len(q) != 2:
        raise TypeError("q must be a (data, scale) tuple")
    Q, q_scale = q
    if not isinstance(Q, Tensor):
        raise TypeError("q data must be a Tensor")
    if q_scale is not None and not isinstance(q_scale, Tensor):
        raise TypeError("q scale must be a Tensor or None")
    if not isinstance(kv, tuple) or len(kv) != 2:
        raise TypeError("kv must be a (data, scale) tuple")
    K, kv_scale = kv
    if not isinstance(K, Tensor):
        raise TypeError("kv data must be a Tensor")
    if kv_scale is not None and not isinstance(kv_scale, Tensor):
        raise TypeError("kv scale must be a Tensor or None")
    if isinstance(max_seqlen_k, bool) or not isinstance(max_seqlen_k, int):
        raise TypeError("max_seqlen_k must be an int, excluding bool")
    if not 1 <= max_seqlen_k <= 2**31 - 1:
        raise ValueError("max_seqlen_k must be in [1, INT32_MAX]")
    if q_scale is not None:
        raise NotImplementedError("Q scales must be folded into weights")
    k_dtype = K.dtype
    kv_scale_dtype = kv_scale.dtype if kv_scale is not None else None
    if (kv_scale_dtype == torch.int32 and k_dtype == torch.int8
            and K.ndim == 2 and K.shape[1] == 64):
        if Q.dtype != torch.bfloat16:
            raise NotImplementedError("packed FP4 requires (BF16 Q, None)")
    else:
        q_dtype = Q.dtype
        if q_dtype != k_dtype or q_dtype not in _ORDINARY_QK_DTYPES:
            raise NotImplementedError("unsupported Q/K tuple format")
        if kv_scale is not None and kv_scale_dtype != torch.float32:
            raise NotImplementedError("ordinary KV scales must be per-token FP32")
    q_seq_len, num_heads, head_dim = Q.shape
    kv_seq_len = K.shape[0]
    return op.mqa_logits_compact(
        Q, K, weights, cu_seq_len_k_start, cu_seq_len_k_end,
        q_seq_len, kv_seq_len, num_heads, head_dim, kv_scale, max_seqlen_k,
    )


_MISSING = object()


@overload
def mqa_logits(
    Q: Tensor,
    K: Tensor,
    Weights: Tensor,
    ks: Tensor,
    ke: Tensor,
    kv_scale: Optional[Tensor] = None,
    clean_logit: bool = True,
    D_out: Optional[Tensor] = None,
    *,
    max_seqlen_k: None = None,
) -> Tensor: ...


@overload
def mqa_logits(
    q: Tuple[Tensor, None],
    kv: Tuple[Tensor, Optional[Tensor]],
    weights: Tensor,
    cu_seq_len_k_start: Tensor,
    cu_seq_len_k_end: Tensor,
    max_seqlen_k: int,
    schedule_meta: None = None,
    *,
    clean_logits: bool = False,
) -> Tensor: ...


def mqa_logits(*args, **kwargs) -> Tensor:
    """Compute non-paged MQA logits on the current stream.

    Pass Tensor arguments for dense output.

        mqa_logits(Q, K, Weights, ks, ke, kv_scale=None, clean_logit=True,
                   D_out=None)

    Pass (data, scale) tuples for compact, window-relative output.

        mqa_logits(q=(Q, None), kv=(K, kv_scale), weights=weights,
                   cu_seq_len_k_start=ks, cu_seq_len_k_end=ke,
                   max_seqlen_k=W, schedule_meta=None)

    Tuple inputs select BF16, INT8, FP8 E4M3FN, or BF16 Q with packed FP4 K.
    The output is FP32 [M,W] with row stride align(W,256). W must cover
    every window. Only the valid prefix of each window is defined; the remaining
    columns are uninitialized. Downstream top-k must respect per-row valid
    lengths and the output stride, or mask the tail before sorting all W columns.
    clean_logits is accepted and ignored for tuples.

    For FP4, pass BF16 Q [M,H,128], E2M1 K packed into int8 [N,64],
    and int32 [N] scales containing four UE8M0 bytes per key. FP4 requires
    gfx936/gfx938 and 0 <= ks <= ke <= N.

    The compact interface accepts schedule_meta=None.
    """
    first = args[0] if args else kwargs.get("Q", kwargs.get("q", _MISSING))
    if isinstance(first, Tensor):
        return _tensor_mqa_logits(*args, **kwargs)
    if isinstance(first, tuple):
        return _tuple_mqa_logits(*args, **kwargs)
    if first is _MISSING:
        if any(key in kwargs for key in ("Q", "K", "Weights", "ks", "ke")):
            return _tensor_mqa_logits(*args, **kwargs)
        return _tuple_mqa_logits(*args, **kwargs)
    raise TypeError("mqa_logits requires Tensor/Tensor or tuple/tuple Q/K inputs")
