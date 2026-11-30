// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.

#pragma once
#include "mqa_logits/common/types.hpp"
#include "mqa_logits/common/params.hpp"
#include "mqa_logits/common/window.hpp"

namespace deepgemm::mqa::common {
__device__ __forceinline__ void store4(float *destination, F4 value) {
    // DCC must see the store to protect its source registers from early reuse.
    // An opaque global_store ASM miscompiled the last M16's aligned writeback.
    *reinterpret_cast<F4 *>(destination) = value;
}

__device__ __forceinline__ void store1(float *destination, float value) { *destination = value; }

// The input/scales retain their global KV column. Only the output is rebased.
// This helper is used by no-clean/compact epilogues; dense clean fast paths
// retain their existing stores and mask handling.
template <class Params>
__device__ __forceinline__ void store_window_value(const Params &p, int64_t row,
                                                   int64_t col, float value) {
    if (row < 0 || row >= p.m || col < 0 || col >= p.n)
        return;
    const Window w = load_window(p.ks, p.ke, p.n, row);
    if (col < w.start || col >= w.end)
        return;
    const int64_t out_col = p.output_compressed ? col - w.start : col;
    if (p.output_compressed && uint64_t(out_col) >= uint64_t(p.output_width))
        return;
    store1(p.out + row * p.out_stride_m + out_col, value);
}

template <class Params>
__device__ __forceinline__ void store_window4(const Params &p, int64_t row,
                                              int64_t col, F4 value) {
    if (row < 0 || row >= p.m)
        return;
    const Window w = load_window(p.ks, p.ke, p.n, row);
    if (col >= 0 && col + 3 < p.n && w.start <= col && col + 3 < w.end) {
        const int64_t out_col = p.output_compressed ? col - w.start : col;
        if (!p.output_compressed || uint64_t(out_col + 3) < uint64_t(p.output_width)) {
            float *dst = p.out + row * p.out_stride_m + out_col;
            if ((reinterpret_cast<uintptr_t>(dst) & 15) == 0) {
                store4(dst, value);
                return;
            }
        }
    }
#pragma unroll
    for (int j = 0; j < 4; ++j)
        store_window_value(p, row, col + j, value[j]);
}

// AlignN is the logical N divisibility. An arbitrary caller-owned output may
// have weaker base/row alignment; retain scalar fallback without touching padding.
template <int AlignN>
__device__ __forceinline__ bool output_vector_aligned(const float *out, int64_t stride) {
    static_assert(AlignN == 4 || AlignN == 2 || AlignN == 1);
    return ((uintptr_t(out) | (uint64_t(stride) * sizeof(float))) & (AlignN * sizeof(float) - 1)) ==
           0;
}

__device__ __forceinline__ void store_logits4(float *out, F4 value, bool vector_out) {
    // The caller guards the packet's first column; N%4 guarantees all four.
    if (vector_out)
        store4(out, value);
    else {
#pragma unroll
        for (int j = 0; j < 4; ++j)
            store1(out + j, value[j]);
    }
}

template <int AlignN, int Waves = 4>
__device__ __forceinline__ void fill_empty_tile(float *out, int64_t stride, int64_t m0, int64_t n0,
                                                int valid_m, int valid_n, int wave, int lane) {
    const float ni = -__builtin_inff();
    const bool vector_out = output_vector_aligned<AlignN>(out, stride);
    for (int row = wave; row < valid_m; row += Waves) {
        for (int col = AlignN * lane; col < valid_n; col += AlignN * 64) {
            float *dst = out + (m0 + row) * stride + n0 + col;
            if constexpr (AlignN == 4)
                store_logits4(dst, F4{ni, ni, ni, ni}, vector_out);
            else if constexpr (AlignN == 2) {
                const F2 value = {ni, ni};
                __builtin_memcpy(dst, &value, sizeof(value));
            } else
                store1(dst, ni);
        }
    }
}

struct RowWindow { int32_t start, end; };
struct EmptyWindow {};

template <bool Packet = true, class Params>
__device__ __forceinline__ TileWindow compact_window(const Params &p, int64_t m0,
    int64_t n0, int vm, int vn, int lane, RowWindow &row) {
    bool any = false, covered = true;
    row = {0, 0};
    if (lane < vm) {
        const int32_t n = int32_t(p.n);
        int32_t s = p.ks ? p.ks[m0 + lane] : 0;
        int32_t e = p.ke ? p.ke[m0 + lane] : n;
        s = s < 0 ? 0 : (s > n ? n : s);
        e = e < 0 ? 0 : (e > n ? n : e);
        const int64_t limit = int64_t(s) + int64_t(p.output_width);
        row = {s, int32_t(e < limit ? e : limit)};
        any = row.start < row.end && row.start < int32_t(n0 + vn) && row.end > int32_t(n0);
        // The full fast path writes complete four-float packets, including N tails.
        covered = row.start <= int32_t(n0) &&
            int64_t(row.end) >= n0 + (Packet ? ((vn + 3) & ~3) : vn);
    }
    // Conditional loads must reconverge before full-wave collectives.
    return {__ballot(any) != 0, __ballot(!covered) == 0};
}

__device__ __forceinline__ RowWindow compact_shuffle(RowWindow w, int row, bool full = false) {
    const int32_t start = __shfl(w.start, row, 64);
    const int32_t end = full ? 0 : __shfl(w.end, row, 64);
    return {start, end};
}

template <int Row>
__device__ __forceinline__ RowWindow compact_readlane(RowWindow w) {
    return {int32_t(__builtin_amdgcn_readlane(w.start, Row)),
            int32_t(__builtin_amdgcn_readlane(w.end, Row))};
}

template <class Params, class Value>
__device__ __forceinline__ void compact_store4(const Params &p, int64_t row,
    int64_t col, Value value, RowWindow w, bool tile_full) {
    static_assert(sizeof(Value) == 16);
    const int32_t c = int32_t(col);
    const int64_t packet_index = row * p.out_stride_m + int64_t(c - w.start);
    if (tile_full || (w.start <= c && c + 3 < w.end)) {
        float *dst = p.out + packet_index;
        // Float-aligned memcpy permits an unaligned compact start without
        // imposing the vector type's stronger alignment requirement.
        __builtin_memcpy(dst, &value, 16);
    } else if (w.start <= c + 3 && c < w.end) {
#pragma unroll
        for (int j = 0; j < 4; ++j)
            if (w.start <= c + j && c + j < w.end)
                p.out[packet_index + j] = value[j];
    }
}

template <class Params>
__device__ __forceinline__ void compact_store1(const Params &p, int64_t row,
    int64_t col, float value, RowWindow w, bool tile_full) {
    if (tile_full || (w.start <= col && col < w.end))
        p.out[row * p.out_stride_m + col - w.start] = value;
}

} // namespace deepgemm::mqa::common

namespace deepgemm::mqa::fp8 {
using common::F2;
using common::F4;
using common::output_vector_aligned;
using common::store1;
using common::store4;
using common::store_logits4;

template <int AlignN>
__device__ __forceinline__ void fill_empty_tile(const MqaFp8Params &p, int64_t m0, int64_t n0,
                                                int valid_m, int valid_n, int wave, int lane) {
    common::fill_empty_tile<AlignN>(p.out, p.out_stride_m, m0, n0, valid_m, valid_n, wave, lane);
}

__device__ __forceinline__ void empty_output(const MqaFp8Params &p, int64_t m0, int64_t n0, int vm,
                                             int vn) {
    for (int i = threadIdx.x; i < vm * vn; i += 256)
        p.out[(m0 + i / vn) * p.out_stride_m + n0 + i % vn] = -__builtin_inff();
}

using common::RowWindow;
using common::compact_window;
using common::compact_shuffle;

__device__ __forceinline__ void compact_store4(const MqaFp8Params &p, int64_t row,
    int64_t col, F4 value, RowWindow w, bool tile_full) {
    // Every consumer's first column is a multiple of four and below N;
    // its last column is <= INT32_MAX, including the physical tail packet.
    const int32_t c = int32_t(col);
    if (tile_full || (w.start <= c && c + 3 < w.end)) {
        float *dst = p.out + row * p.out_stride_m + int64_t(c - w.start);
        // AICC emits global_store_dwordx4 for this 16-byte memcpy, including
        // float-aligned destinations. Avoid splitting identical store paths.
        __builtin_memcpy(dst, &value, 16);
    } else if (w.start <= c + 3 && c < w.end) {
        // Entirely outside packets need no scalar boundary predicates.
#pragma unroll
        for (int j = 0; j < 4; ++j)
            if (w.start <= c + j && c + j < w.end)
                store1(p.out + row * p.out_stride_m + int64_t(c + j - w.start), value[j]);
    }
}

} // namespace deepgemm::mqa::fp8
