// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// BF16 32 x 256 kernel for dense and compact output.

#pragma once
#include "mqa_logits/common/dispatch_config.hpp"
#include "mqa_logits/common/types.hpp"
#include "mqa_logits/common/window.hpp"
#include "mqa_logits/common/epilogue.hpp"

namespace deepgemm::mqa::bf16 {
using common::classify_window;
using common::F4;
using common::fill_empty_tile;
using common::I4;
using common::load_window;
using common::output_vector_aligned;
using common::store1;
using common::store_logits4;
using common::tail_rows;
using common::TileWindow;
using common::Window;

#if !defined(__HIP_DEVICE_COMPILE__) || defined(__gfx936__) || defined(__gfx938__)
using B4 = short __attribute__((ext_vector_type(4)));

// Rebase the KV descriptor at each tile to bound the 32-bit byte offsets.
__device__ __forceinline__ I4 make_kv_resource(const uint16_t *tile) {
    const uint64_t address = reinterpret_cast<uint64_t>(tile);
    return {static_cast<int>(address), static_cast<int>(address >> 32),
            -1, 0x00020000};
}
__device__ __forceinline__ I4 load_kv4(I4 resource, int byte_offset) {
    return __builtin_amdgcn_buffer_load_dwordx4(resource, 0, byte_offset, false, true);
}

__device__ __forceinline__ void mmac_bf16(const B4 &a, const B4 &b, F4 &c) {
#if defined(__gfx936__) || defined(__gfx938__)
    c = __builtin_hcu_mmac_f32_16x16x16_bf16(a, b, c);
#endif
    return;
}
// Keep the independent zero-C input; let aicc allocate and schedule the builtin result.
__device__ __forceinline__ F4 mmac_first(const B4 &a, const B4 &b, const F4 &zero) {
    F4 result = zero;
#if defined(__gfx936__) || defined(__gfx938__)
    result = __builtin_hcu_mmac_f32_16x16x16_bf16(a, b, zero);
#endif
    return result;
}
// An ordered comparison clamps negative values while preserving NaNs.
// Keep this in compiler-visible code so MMAC consumer waits are scheduled.
__device__ __forceinline__ float relu(float x) {
    return x < 0.f ? 0.f : x;
}

// Requires NaN-free values; the integer clamp normalizes -0 to +0.
// Pass a scalar to bit_cast: DTK miscompiles bit_cast(vector[index]).
__device__ __forceinline__ float relu_non_nan(float x) {
    return __builtin_bit_cast(
        float, __builtin_elementwise_max(__builtin_bit_cast(int, x), 0));
}

__device__ __forceinline__ void weighted_sum_only(const F4 &value, float w, F4 &accum) {
    using F2 = float __attribute__((ext_vector_type(2)));
    accum.xy = __builtin_hcu_pk_fma_f32(value.xy, F2{w, w}, accum.xy);
    accum.zw = __builtin_hcu_pk_fma_f32(value.zw, F2{w, w}, accum.zw);
    return;
}

__device__ __forceinline__ void prefetch4(I4 *dst, const uint16_t *ptr, int offset, bool valid) {
    offset *= 2; // BF16 element offset to bytes
    using resource_t = uint32_t __attribute__((ext_vector_type(4)));
    const uint64_t address = reinterpret_cast<uint64_t>(ptr);
    resource_t resource = {
        static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<uint32_t>(address))),
        __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(address >> 32)) + 0x41000000u,
        0x80000000u, 0x00020000u};
    if (valid) {
        // Q uses no explicit SLC modifier, following the measured gfx936 policy.
        // The KV load enables SLC separately.
        // Expose the loaded value to the compiler for dependency scheduling.
        // The caller waits for VMEM before publishing these vectors through LDS.
        *dst = __builtin_bit_cast(
            I4, __builtin_amdgcn_buffer_load_dwordx4(
                    __builtin_bit_cast(I4, resource), 0, offset, false, false));
    }
    return;
}

// Four waves compute a 32 x 256 tile, reusing register-resident K across heads.
template <bool Compact, bool EvenM, bool EvenN, bool CleanLogits>
__global__ __launch_bounds__(256) void tiled(MqaBf16Params p) {
    static_assert(!Compact || !CleanLogits);
    // The launcher enforces the int32 dimension range.
    p.m = int(p.m);
    p.n = int(p.n);
    constexpr int BM = kBlockM, BN = kBlockN;
    const int Heads = __builtin_amdgcn_readfirstlane(int(p.h));
    const int tid = threadIdx.x;
    const int lane = tid % 64;
    const int wave = __builtin_amdgcn_readfirstlane(tid / 64);
    const int bx = blockIdx.y;
    const int by = (blockIdx.x + blockIdx.y) % gridDim.x;
    const int row_begin = bx * BM;
    const int col_begin = by * BN;
    constexpr float neg_inf = -__builtin_inff();
    constexpr int WN = BN / 4;
    // Final Q/weight reads complete before the same storage becomes output scratch.
    union SharedStorage {
        struct {
            alignas(16) I4 q[BM / 16][4][64];
            float weights[BM];
        } inputs;
        alignas(16) float output[4][16][WN];
    };
    __shared__ SharedStorage shared;
    auto &q_lds = shared.inputs.q;
    auto &weights_lds = shared.inputs.weights;
    // Four 16-byte fragments per lane cover a 256-byte BF16 row.
    // The low-bit permutation separates adjacent producer chunks while
    // preserving the bank groups of the vector LDS readers.
    const auto q_slot = [](int l, int fragment) {
        return l ^ (2 * fragment + ((l / 16) & 1));
    };
    const int valid_m = EvenM ? BM : tail_rows<BM>(int64_t(p.m) - row_begin);
    const int valid_n = EvenN ? BN : tail_rows<BN>(int64_t(p.n) - col_begin);
    common::RowWindow cached_window;
    TileWindow tile;
    if constexpr (Compact) {
        tile = common::compact_window(p, row_begin, col_begin, valid_m, valid_n, lane, cached_window);
    } else {
        // Only the first 32 lanes classify rows even for a complete M tile.
        tile = classify_window<false, CleanLogits>(p, row_begin, col_begin, valid_m, valid_n, lane);
    }
    const bool tile_full = tile.full;
    if (!tile.any) {
        const int vm = valid_m;
        const int vn = valid_n;
        if constexpr (CleanLogits) {
            if (EvenN || p.n % 4 == 0)
                fill_empty_tile<4>(p.out, p.out_stride_m, row_begin, col_begin, vm, vn, wave, lane);
            else if (p.n % 2 == 0)
                fill_empty_tile<2>(p.out, p.out_stride_m, row_begin, col_begin, vm, vn, wave, lane);
            else
                fill_empty_tile<1>(p.out, p.out_stride_m, row_begin, col_begin, vm, vn, wave, lane);
        }
        return;
    }
    constexpr int NT = BN / 64, MT = BM / 16;
    const I4 kv_resource = make_kv_resource(
        reinterpret_cast<const uint16_t *>(p.kv) + int64_t(col_begin) * 128);
    B4 kr[NT][8];
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        const int col = col_begin + wave * (BN / 4) + t * 16 + (lane % 4 * 4 + lane % 16 / 4);
#pragma unroll
        for (int d = 0; d < 4; ++d) {
            I4 value = {};
            if (EvenN || col < p.n)
                value = load_kv4(kv_resource, (col - col_begin) * 256 + lane / 16 * 64 + d * 16);
            // DTK miscompiles bit_cast of a vector swizzle; copy exact byte ranges.
            __builtin_memcpy(&kr[t][d * 2], &value, 8);
            __builtin_memcpy(&kr[t][d * 2 + 1],
                             reinterpret_cast<const char *>(&value) + 8, 8);
        }
    }
    F4 accum[MT][NT] = {};
    F4 zero = {};
    // Keep a scheduling boundary before the head loop.
    __builtin_amdgcn_sched_barrier(0);
    constexpr int Copies = BM * 16 / 256;
    I4 next_q[Copies];
    const uint16_t *q_block = reinterpret_cast<const uint16_t *>(p.q) + int64_t(row_begin) * Heads * 128;
#pragma unroll
    for (int c = 0; c < Copies; ++c) {
        const int i = tid + c * 256;
        const int row = i / 16, d = i % 16 * 8;
        next_q[c] = {0, 0, 0, 0};
        prefetch4(&next_q[c], q_block, row * Heads * 128 + d, EvenM || row_begin + row < p.m);
    }
    float next_weight = 0.f;
    if (tid < BM && (EvenM || row_begin + tid < p.m))
        next_weight = p.weights[int64_t(row_begin + tid) * p.weights_stride_m];
#pragma unroll 1
    for (int head = 0; head < Heads; ++head) {
        __builtin_amdgcn_s_waitcnt(0);
#pragma unroll
        for (int c = 0; c < Copies; ++c) {
            const int i = tid + c * 256;
            const int row = i / 16, chunk = i % 16;
            const int fragment = chunk % 4;
            const int qlane = chunk / 4 * 16 + row % 16;
            q_lds[row / 16][fragment][q_slot(qlane, fragment)] = next_q[c];
        }
        if (tid < BM)
            weights_lds[tid] = next_weight;
        __syncthreads();
        if (head + 1 < Heads) {
#pragma unroll
            for (int c = 0; c < Copies; ++c) {
                const int i = tid + c * 256;
                const int row = i / 16, d = i % 16 * 8;
                prefetch4(&next_q[c], q_block, (row * Heads + head + 1) * 128 + d,
                          EvenM || row_begin + row < p.m);
            }
            if (tid < BM && (EvenM || row_begin + tid < p.m))
                next_weight = p.weights[int64_t(row_begin + tid) * p.weights_stride_m + head + 1];
        }
        F4 dot[MT][NT];
#pragma unroll
        for (int fragment = 0; fragment < 4; ++fragment) {
#pragma unroll
            for (int r = 0; r < MT; ++r) {
                const I4 packet = q_lds[r][fragment][q_slot(lane, fragment)];
                B4 q[2];
                // Copy byte ranges: DTK miscompiles bit_cast(vector.xy/zw).
                __builtin_memcpy(&q[0], &packet, 8);
                __builtin_memcpy(&q[1], reinterpret_cast<const char *>(&packet) + 8, 8);
#pragma unroll
                for (int step = 0; step < 2; ++step) {
#pragma unroll
                    for (int t = 0; t < NT; ++t) {
                        if (fragment == 0 && step == 0) {
                            dot[r][t] = mmac_first(q[step], kr[t][fragment * 2 + step], zero);
                            __builtin_amdgcn_sched_barrier(0);
                        } else {
                            mmac_bf16(q[step], kr[t][fragment * 2 + step], dot[r][t]);
                        }
                    }
                }
            }
        }
        // Use ordered ReLU when any lane may have a NaN. Overflow or opposite
        // infinities in the reduction can also select the ordered path.
        F4 detect = dot[0][0];
#pragma unroll
        for (int r = 0; r < MT; ++r)
#pragma unroll
            for (int t = 0; t < NT; ++t)
                if (r != 0 || t != 0)
                    detect += dot[r][t];
        using F2 = float __attribute__((ext_vector_type(2)));
        const F2 pair = detect.xy + detect.zw;
        const float total = pair[0] + pair[1];
        const bool exceptional = __builtin_amdgcn_ballot_w64(__builtin_isnan(total)) != 0;
        if (__builtin_expect(exceptional, false)) {
#pragma unroll
            for (int r = 0; r < MT; ++r)
#pragma unroll
                for (int t = 0; t < NT; ++t)
#pragma unroll
                    for (int e = 0; e < 4; ++e)
                        dot[r][t][e] = relu(dot[r][t][e]);
        } else {
#pragma unroll
            for (int r = 0; r < MT; ++r)
#pragma unroll
                for (int t = 0; t < NT; ++t)
#pragma unroll
                    for (int e = 0; e < 4; ++e)
                        dot[r][t][e] = relu_non_nan(dot[r][t][e]);
        }
#pragma unroll
        for (int r = 0; r < MT; ++r) {
            const float weight = weights_lds[lane % 16 + r * 16];
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                weighted_sum_only(dot[r][t], weight, accum[r][t]);
            }
        }
        // Publish all final Q reads before the next producer reuses LDS.
        __syncthreads();
    }

    const bool vector_out = !Compact && output_vector_aligned<4>(p.out, p.out_stride_m);
    const bool pair_out = !Compact && !EvenN && p.n % 4 == 2;
    // Permute the key lanes as in INT8 so each accumulator owns four
    // consecutive keys. Both LDS phases transfer aligned F4 packets.
    constexpr int PacketsPerRow = WN / 4;
    const auto swizzle = [](int row) {
        return row & (PacketsPerRow - 1);
    };
    using LdsF4 = F4 __attribute__((address_space(3)));
    const uint32_t lds_base = uint32_t(reinterpret_cast<uintptr_t>(&shared.output[0][0][0]));
    auto *output = reinterpret_cast<LdsF4 *>(uintptr_t(lds_base)) +
                   wave * 16 * PacketsPerRow;
#pragma unroll
    for (int r = 0; r < MT; ++r) {
        const int producer_row = lane % 16;
#pragma unroll
        for (int t = 0; t < NT; ++t)
            output[producer_row * PacketsPerRow +
                   ((t * 4 + lane / 16) ^ swizzle(producer_row))] = accum[r][t];
        __builtin_hcu_sched_barrier(0);
        __builtin_amdgcn_fence(__ATOMIC_ACQ_REL, "workgroup");
        __builtin_hcu_sched_barrier(0);
#pragma unroll
        for (int packet = 0; packet < NT; ++packet) {
            const int consumer_row = packet * (64 / PacketsPerRow) + lane / PacketsPerRow;
            const int consumer_col = 4 * (lane % PacketsPerRow);
            F4 result = output[consumer_row * PacketsPerRow +
                               ((lane % PacketsPerRow) ^ swizzle(consumer_row))];
            const int out_row = row_begin + r * 16 + consumer_row;
            const int out_col = col_begin + wave * WN + consumer_col;
            if constexpr (Compact) {
                // All lanes in the consumer group must participate in the shuffle.
                if (EvenM || row_begin + r * 16 + packet * (64 / PacketsPerRow) < p.m) {
                    const auto bounds = common::compact_shuffle(
                        cached_window, r * 16 + consumer_row, tile_full);
                    if ((EvenM || out_row < p.m) && (EvenN || out_col < p.n))
                        common::compact_store4(p, out_row, out_col, result, bounds, tile_full);
                }
            } else {
                if ((EvenM || out_row < p.m) && (EvenN || out_col < p.n)) {
                    Window bounds{};
                    if constexpr (CleanLogits)
                        if (!tile_full)
                            bounds = load_window(p.ks, p.ke, p.n, out_row);
                    if constexpr (CleanLogits) {
                        if (!tile_full) {
#pragma unroll
                            for (int e = 0; e < 4; ++e)
                                if (!(bounds.start <= out_col + e && out_col + e < bounds.end))
                                    result[e] = neg_inf;
                        }
                    }
                    float *dst = p.out + int64_t(out_row) * p.out_stride_m + out_col;
                    if (EvenN || out_col + 3 < p.n) {
                        if (pair_out) {
                            // Keep the F4 LDS mapping and emit two contiguous F2 stores.
                            // memcpy retains support for four-byte-aligned output views.
                            const common::F2 first = {result[0], result[1]};
                            const common::F2 second = {result[2], result[3]};
                            __builtin_memcpy(dst, &first, sizeof(first));
                            __builtin_memcpy(dst + 2, &second, sizeof(second));
                        } else
                            store_logits4(dst, result, vector_out);
                    } else if (pair_out) {
                        // N % 4 == 2 leaves exactly two columns in the final packet.
                        const common::F2 last = {result[0], result[1]};
                        __builtin_memcpy(dst, &last, sizeof(last));
                    } else {
#pragma unroll
                        for (int e = 0; e < 4; ++e)
                            if (out_col + e < p.n)
                                store1(dst + e, result[e]);
                    }
                }
            }
        }
        // Drain reads before the next M16 overwrites this wave's scratch.
        __builtin_hcu_sched_barrier(0);
        __builtin_amdgcn_fence(__ATOMIC_ACQ_REL, "workgroup");
        __builtin_hcu_sched_barrier(0);
    }
    return;
}
#endif
} // namespace deepgemm::mqa::bf16
