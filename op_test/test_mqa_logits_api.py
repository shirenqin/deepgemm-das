# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""CPU tests for Tensor/tuple binding, independent of the native extension."""
import importlib.util
from pathlib import Path
import sys
import types

import pytest
import torch


@pytest.fixture
def api(monkeypatch):
    package = types.ModuleType('_mqa_api_test')
    package.__path__ = []
    calls = []
    native = types.SimpleNamespace()
    for name in ('mqa_logits', 'mqa_logits_compact'):
        def record(*args, _name=name):
            calls.append((_name, args))
            return calls[-1]
        setattr(native, name, record)
    package.op = native
    monkeypatch.setitem(sys.modules, package.__name__, package)
    path = Path(__file__).resolve().parents[1] / 'deepgemm/mqa_logits.py'
    spec = importlib.util.spec_from_file_location(package.__name__ + '.mqa_logits', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.mqa_logits, native, calls


def tensors(dtype=torch.bfloat16):
    return (torch.empty(3, 4, 128, dtype=dtype), torch.empty(9, 128, dtype=dtype),
            torch.empty(3, 4), torch.empty(3, dtype=torch.int32),
            torch.empty(3, dtype=torch.int32))


@pytest.mark.parametrize('dtype', [torch.bfloat16, torch.int8, torch.float8_e4m3fn])
def test_tensor_sixth_argument_remains_kv_scale(api, dtype):
    call, _, _ = api
    data = tensors(dtype)
    scale = torch.empty(9)
    out = torch.empty(3, 9)
    name, args = call(*data, scale, False, out)
    assert name == 'mqa_logits'
    assert args[5:9] == (3, 9, 4, 128)
    assert args[9] is scale and args[10] is False and args[11] is out


def test_tensor_input_requires_tuple_for_compact(api):
    call, _, calls = api
    q, k, w, ks, ke = tensors()
    with pytest.raises(TypeError, match='compact.*tuple'):
        call(Q=q, K=k, Weights=w, ks=ks, ke=ke, max_seqlen_k=7)
    assert not calls
    assert call(Q=q, K=k, Weights=w, ks=ks, ke=ke, max_seqlen_k=None)[0] == 'mqa_logits'


def fp4_args():
    q, _, w, ks, ke = tensors()
    return ((q, None), (torch.empty(9, 64, dtype=torch.int8),
                        torch.empty(9, dtype=torch.int32)), w, ks, ke)


@pytest.mark.parametrize('clean', [False, True])
def test_fp4_tuple_uses_common_compact_binding(api, clean):
    call, _, _ = api
    q, kv, weights, ks, ke = fp4_args()
    name, args = call(q, kv, weights, ks, ke, 7, clean_logits=clean)
    assert name == 'mqa_logits_compact'
    assert args[0] is q[0] and args[1] is kv[0]
    assert args[5:9] == (3, 9, 4, 128)
    assert args[9] is kv[1] and args[10] == 7


@pytest.mark.parametrize('keyword', ['candidate_blocks', 'candidate_query_lens'])
def test_removed_candidate_keywords_are_rejected(api, keyword):
    call, _, calls = api
    with pytest.raises(TypeError, match=keyword):
        call(*fp4_args(), 7, **{keyword: None})
    assert not calls


def test_tuple_keyword_binding_and_duplicate_errors(api):
    call, _, calls = api
    q, kv, w, ks, ke = fp4_args()
    assert call(q=q, kv=kv, weights=w, cu_seq_len_k_start=ks,
                cu_seq_len_k_end=ke, max_seqlen_k=259, schedule_meta=None)[0] == 'mqa_logits_compact'
    with pytest.raises(TypeError):
        call(q, kv, w, ks, ke, 8, max_seqlen_k=8)
    with pytest.raises(TypeError):
        call(q, kv, w, ks, ke, 8, D_out=None)
    assert len(calls) == 1


@pytest.mark.parametrize('width,exception', [(True, TypeError), (2.0, TypeError),
                                           (0, ValueError), (-1, ValueError),
                                           (2**31, ValueError)])
def test_tuple_width_guard_before_native_call(api, width, exception):
    call, _, calls = api
    with pytest.raises(exception):
        call(*fp4_args(), width)
    assert not calls


@pytest.mark.parametrize('dtype', [torch.bfloat16, torch.int8, torch.float8_e4m3fn])
@pytest.mark.parametrize('clean', [False, True])
def test_ordinary_tuple_keyword_dispatch(api, dtype, clean):
    call, _, _ = api
    q, k, w, ks, ke = tensors(dtype)
    kv_scale = None if dtype == torch.bfloat16 else torch.empty(9)
    name, args = call(q=(q, None), kv=(k, kv_scale), weights=w,
                      cu_seq_len_k_start=ks, cu_seq_len_k_end=ke,
                      max_seqlen_k=259, schedule_meta=None, clean_logits=clean)
    assert name == 'mqa_logits_compact'
    assert args[0] is q and args[1] is k
    assert args[9] is kv_scale and args[10] == 259


def test_native_failure_is_not_used_for_fallback(api):
    call, native, calls = api
    def fail(*args):
        raise RuntimeError('device kernel rejected input')
    native.mqa_logits_compact = fail
    with pytest.raises(RuntimeError, match='device kernel rejected input'):
        call(*fp4_args(), 8)
    assert not calls
