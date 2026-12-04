// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.

#pragma once

#if !defined(__HIP_DEVICE_COMPILE__) || defined(__gfx938__)
#include "mqa_logits/common/types.hpp"
#include "mqa_logits/common/epilogue.hpp"
#include "mqa_logits/common/params.hpp"
#include <type_traits>
#include <cstdint>

namespace deepgemm::mqa::fp8::arch {
using common::I2;
using common::I4;
using common::F2;
using common::F4;
using common::LdsInt;

// One MLS instruction and its matching DS format. A kernel owns the LDS layout,
// including how several MLS requests are combined and when their data is ready.
enum class MLSKind { B8_64x32_T1_F1, B8_128x16_T1_F0 };

struct MLSB8TransDS {
    static constexpr int kDSRow = 3;
    static constexpr int kDSCol = 1;
    static constexpr int kDSAlt = 0;
    static constexpr int kNonmajorFilterShift = 8;
};

template <MLSKind Kind> struct MLSTraits;

template <> struct MLSTraits<MLSKind::B8_64x32_T1_F1> : MLSB8TransDS {
    static constexpr int kRows = 32;
    static constexpr int kLdsBytesPerIssue = 2048;
    static constexpr int kControlWord = 1 << 17;
    static constexpr bool kSupportsTail = true;
};

template <> struct MLSTraits<MLSKind::B8_128x16_T1_F0> : MLSB8TransDS {
    static constexpr int kRows = 16;
    static constexpr int kLdsBytesPerIssue = 2048;
    static constexpr int kControlWord = 0;
    static constexpr bool kSupportsTail = true;
};

template <MLSKind Kind> struct MLSAccessor {
    using Traits = MLSTraits<Kind>;
    using Descriptor = I4;

    // valid_nonmajor is in [1, kRows]. A zero-row tile is handled by the
    // kernel: the filter does not promise to initialize its LDS destination.
    template <bool Tail = false>
    __device__ __forceinline__ static Descriptor make_descriptor(const uint8_t *source,
                                                                  int stride_bytes,
                                                                  int valid_nonmajor = Traits::kRows) {
        static_assert(!Tail || Traits::kSupportsTail, "MLS tail mode is not verified");
        const uintptr_t address = reinterpret_cast<uintptr_t>(source);
        int control = Traits::kControlWord;
        if constexpr (Tail)
            control |= (Traits::kRows - valid_nonmajor) << Traits::kNonmajorFilterShift;
        return {int(address), int(address >> 32), stride_bytes, control};
    }

    __device__ __forceinline__ static void matrix_load(Descriptor descriptor, uint32_t destination) {
        const uint32_t offset = destination | 0x80000000u;
        using LdsByte = char __attribute__((address_space(3)));
        auto *dst = reinterpret_cast<LdsByte *>(uintptr_t(offset));
        // Preserve the transposed LDS address bit and t=1, r=glc=slc=0.
        // The gfx938 compiler emits the MLS instruction's leading s_nop 0.
        if constexpr (Kind == MLSKind::B8_64x32_T1_F1)
            __builtin_hcu_matrix_load_64x32_b8(descriptor, dst, 0, true, false, false, false);
        else
            __builtin_hcu_matrix_load_128x16_b8(descriptor, dst, 0, true, false, false, false);
    }

    // OffsetBytes is an immediate relative to the caller's LDS base. It may
    // select data written by a different MLS request in the same stage.
    template <int OffsetBytes = 0>
    __device__ __forceinline__ static I4 ds_read_format(uint32_t source) {
        auto *p = reinterpret_cast<LdsInt *>(uintptr_t(source));
        return __builtin_bit_cast(
            I4, __builtin_hcu_ds_read_matrix_trans_format_i8(
                    p, OffsetBytes, Traits::kDSRow, Traits::kDSCol, Traits::kDSAlt));
    }
};

template <int BytesPerAccess> struct BufferValue;
template <> struct BufferValue<4> { using type = float; };
template <> struct BufferValue<8> { using type = F2; };
template <> struct BufferValue<16> { using type = F4; };

template <int BytesPerAccess> struct BufferLoadAccessor {
    static_assert(BytesPerAccess == 4 || BytesPerAccess == 8 || BytesPerAccess == 16);
    using Value = typename BufferValue<BytesPerAccess>::type;
    using Descriptor = I4;
    static constexpr uint32_t kOOBOffset = UINT32_MAX;

    // Raw gfx938 resource descriptor. The UINT32_MAX offset is the tested
    // invalid-request sentinel; every other issued access must be fully valid.
    __device__ __forceinline__ static Descriptor make_descriptor(const void *source) {
        const uintptr_t address = reinterpret_cast<uintptr_t>(source);
        return {int(address), int(address >> 32), -1, 0x00020000};
    }

    // Builtins expose their result dependency to the compiler.
    __device__ __forceinline__ static Value load(Descriptor descriptor, uint32_t offset) {
        if constexpr (BytesPerAccess == 16)
            return __builtin_bit_cast(
                F4, __builtin_amdgcn_buffer_load_dwordx4(descriptor, 0, offset, false, false));
        else if constexpr (BytesPerAccess == 8)
            return __builtin_bit_cast(
                F2, __builtin_amdgcn_buffer_load_dwordx2(descriptor, 0, offset, false, false));
        else
            return __builtin_bit_cast(
                float, __builtin_amdgcn_buffer_load_dword(descriptor, 0, offset, false, false));
    }

    // The builtin takes a byte offset, not separate voffset/soffset operands.
    // Preserve the OOB sentinel when adding the head offset: UINT32_MAX plus
    // a nonzero head offset would wrap into an otherwise valid weight row.
    __device__ __forceinline__ static Value load(Descriptor descriptor, uint32_t row_offset,
                                                 uint32_t head_offset) {
        static_assert(BytesPerAccess == 4, "Head offsets are used only for scalar weights");
        const uint32_t offset = row_offset == kOOBOffset ? kOOBOffset : row_offset + head_offset;
        return load(descriptor, offset);
    }
};

enum class MMADataType { FP8E4M3FN };
enum class MMAEmitMode { Builtin };

// A and B are selected pairs of adjacent VGPRs. Preserve the FP8/LIT layout
// while exposing MMAC dependencies to aicc, including independent first D/C.
template <MMADataType DataType, bool Lit, bool Lts, MMAEmitMode Mode>
__device__ __forceinline__ F4 mmac(I2 a, I2 b, F4 c) {
    static_assert(DataType == MMADataType::FP8E4M3FN && Lit && !Lts &&
                      Mode == MMAEmitMode::Builtin,
                  "Unverified MMAC type, layout or emission mode");
    return __builtin_hcu_mmac_f32_16x16x32_fp8_fp8_lit_lts(a, b, c, Lit, Lts);
}

__device__ __forceinline__ float shuffle_weight(float x, int row) {
    return __builtin_bit_cast(float,
                              __builtin_amdgcn_ds_bpermute(row * 4, __builtin_bit_cast(int, x)));
}

// A single-output ASM avoids this DTK's incorrect extraction of multiple
// FP32 ASM outputs. Native max semantics intentionally replace fmaxf's
// extra input canonicalization; non-finite values follow the ISA operation.
__device__ __forceinline__ float relu(float value) {
    float result;
    asm volatile("v_max_f32 %0, 0, %1" : "=&v"(result) : "v"(value));
    return result;
}

// Synchronize the workgroup after the caller satisfies pending-memory
// and LDS ownership requirements. Scheduling barriers constrain ordering.
__device__ __forceinline__ void barrier() {
    __builtin_hcu_sched_barrier(0);
    __builtin_amdgcn_s_barrier();
    __builtin_hcu_sched_barrier(0);
}

// The zero wait immediate drains the current wave's VM, EXP and LGKM counters.
__device__ __forceinline__ void wait_vm() {
    __builtin_hcu_sched_barrier(0);
    __builtin_amdgcn_s_waitcnt(0);
    __builtin_hcu_sched_barrier(0);
}

// Complete the wave's pending operations before the workgroup barrier.
__device__ __forceinline__ void wait_vm_barrier() {
    wait_vm();
    __builtin_amdgcn_s_barrier();
    __builtin_hcu_sched_barrier(0);
}

// Finish this wave's matrix DS reads before the caller reuses the LDS half.
// Scheduling boundaries keep requests ahead of the VM, EXP and LGKM drain.
__device__ __forceinline__ void finish_kv_half(I4 x0, I4 x1, I4 x2, I4 x3) {
    __builtin_hcu_sched_barrier(0);
    __builtin_amdgcn_s_waitcnt(0);
    __builtin_hcu_sched_barrier(0);
}

// Drain VM, EXP and LGKM before the weight handoff.
__device__ __forceinline__ void finish_weight(float &x) {
    __builtin_hcu_sched_barrier(0);
    __builtin_amdgcn_s_waitcnt(0);
    __builtin_hcu_sched_barrier(0);
}

// Drain VM, EXP and LGKM before the scale group is consumed.
__device__ __forceinline__ void finish_scales(F4 (&x)[4]) {
    __builtin_hcu_sched_barrier(0);
    __builtin_amdgcn_s_waitcnt(0);
    __builtin_hcu_sched_barrier(0);
}
} // namespace deepgemm::mqa::fp8::arch

namespace deepgemm::mqa {
namespace fp8 {

using common::I2;
using common::I4;
using common::F2;
using common::F4;
using arch::wait_vm;
using arch::wait_vm_barrier;
using arch::barrier;
using arch::finish_kv_half;
using arch::finish_weight;
using arch::finish_scales;
using MLS64x32B8 = arch::MLSAccessor<arch::MLSKind::B8_64x32_T1_F1>;
using MLS128x16B8 = arch::MLSAccessor<arch::MLSKind::B8_128x16_T1_F0>;
using arch::shuffle_weight;
using arch::relu;

__device__ __forceinline__ F2 pk_fma(F2 a, F2 b, F2 c) {
    return __builtin_hcu_pk_fma_f32(a, b, c);
}

__device__ __forceinline__ F4 pk_mul(F4 a, F4 b) {
    F4 result;
    result.xy = __builtin_hcu_pk_mul_f32(a.xy, b.xy);
    result.zw = __builtin_hcu_pk_mul_f32(a.zw, b.zw);
    return result;
}

// Keep a scheduling boundary before the paired MMAC results are consumed.
// gfx938 packed FMA has no op_sel broadcast: both weight lanes are explicit.
__device__ __forceinline__ F4 accumulate_relu_ready(F4 sum, F4 dot, F2 weight) {
    // The paired-dot caller issues four independent MMACs before consuming
    // its first dot, then four independent maxes before consuming the second.
    __builtin_hcu_sched_barrier(0);
    F4 activated;
#pragma unroll
    for (int j = 0; j < 4; ++j)
        activated[j] = relu(dot[j]);
    sum.xy = pk_fma(activated.xy, weight, sum.xy);
    sum.zw = pk_fma(activated.zw, weight, sum.zw);
    return sum;
}

template <int Pair> __device__ __forceinline__ F4 mmac(I4 a, I4 b, F4 c) {
    static_assert(Pair == 0 || Pair == 1);
    const I2 av = {a[2 * Pair], a[2 * Pair + 1]};
    const I2 bv = {b[2 * Pair], b[2 * Pair + 1]};
    return arch::mmac<arch::MMADataType::FP8E4M3FN, true, false,
                          arch::MMAEmitMode::Builtin>(av, bv, c);
}

using ScalarBufferLoad = arch::BufferLoadAccessor<4>;
// The three-argument overload adds the head offset while preserving masked rows.
// finish_weight waits for pending memory operations at the head boundary.
using WeightBufferLoad = ScalarBufferLoad;

// Assemble four adjacent scales using the widest fully valid buffer requests.
// Each issued request is either entirely valid or uses the OOB sentinel.
template <int AlignN, bool EvenN>
__device__ __forceinline__ common::F4 load_scale_buffer(common::I4 descriptor, int col,
                                                           int valid_n) {
    static_assert(AlignN == 4 || AlignN == 2 || AlignN == 1);
    common::F4 value;
#pragma unroll
    for (int j = 0; j < 4; j += AlignN) {
        uint32_t offset = uint32_t(col + j) * 4;
        if constexpr (!EvenN)
            offset = col + j < valid_n ? offset : ScalarBufferLoad::kOOBOffset;
        if constexpr (AlignN == 4) {
            value = arch::BufferLoadAccessor<16>::load(
                descriptor, offset);
        } else if constexpr (AlignN == 2) {
            const common::F2 pair =
                arch::BufferLoadAccessor<8>::load(
                    descriptor, offset);
            value[j] = pair[0];
            value[j + 1] = pair[1];
        } else {
            value[j] = ScalarBufferLoad::load(descriptor, offset);
        }
    }
    return value;
}

// Read the same XOR-swizzled LDS tile with a lane grid matching store width.
// Align2: two rows per wave, 32 lanes/row. Align1: one row, 64 lanes/row.
// This avoids issuing four sparse scalar store passes over an Align4 lane grid.
template <int AlignN, bool EvenM>
__device__ __forceinline__ void store_logits_narrow(const MqaFp8Params &p, uint32_t shared_base,
                                                    int64_t m0, int64_t n0, int m16, int valid_m,
                                                    int valid_n, int wave, int lane) {
    static_assert(AlignN == 2 || AlignN == 1);
    using LdsF2 = F2 __attribute__((address_space(3)));
    using LdsF1 = float __attribute__((address_space(3)));
#pragma unroll
    for (int r = 0; r < 16 / AlignN; ++r) {
        const int row = AlignN * r + lane / (64 / AlignN);
        const int col = AlignN * (lane % (64 / AlignN));
        const int lds_index = wave * 1024 + row * 64 + (col ^ (row << 2));
        bool valid = wave * 64 + col < valid_n;
        if constexpr (!EvenM)
            valid = valid && m16 * 16 + row < valid_m;
        if (valid) {
            float *out = p.out + (m0 + m16 * 16 + row) * p.out_stride_m + n0 + wave * 64 + col;
            if constexpr (AlignN == 2) {
                const F2 value = reinterpret_cast<LdsF2 *>(uintptr_t(shared_base))[lds_index / 2];
                // Only 4-byte destination alignment is guaranteed for a
                // caller-owned view. LLVM can emit dwordx2 without asserting
                // an 8-byte-aligned C++ vector pointer or duplicating this path.
                __builtin_memcpy(out, &value, sizeof(value));
            } else {
                const float value = reinterpret_cast<LdsF1 *>(uintptr_t(shared_base))[lds_index];
                store1(out, value);
            }
        }
    }
}

#ifndef MQA_WINDOW_FULL_BYPASS
#define MQA_WINDOW_FULL_BYPASS 1
#endif

// One implementation; the host selects compile-time M/N alignment.
template <bool Compact, bool is_even_m, bool is_even_n, int AlignN,
          bool CleanLogits, bool UnitScale>
__device__ __forceinline__ void mqa_fp8_body(MqaFp8Params p) {
    static_assert(!Compact || !CleanLogits);
    constexpr int64_t HeadDim = 128;
    __shared__ __align__(256) uint8_t shared[16384];
    const uint32_t shared_base = uint32_t(reinterpret_cast<uintptr_t>(shared));
    const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 6);
    const int lane = threadIdx.x & 63;
    const int64_t m0 = int64_t(blockIdx.y) * 64;
    const int64_t n0 = int64_t(blockIdx.x) * 256;

    const int heads = int(p.h);                   // Host validates H=1..128.
    const int64_t q_row_stride = heads * HeadDim; // Host validates contiguous Q/KV.
    int valid_m = 64, valid_n = 256;
    if constexpr (!is_even_m)
        valid_m = tail_rows<64>(p.m - m0);
    if constexpr (!is_even_n)
        valid_n = tail_rows<256>(p.n - n0);
    bool tile_full = false;
    RowWindow cached_window;
    {
        TileWindow tile;
        if constexpr (Compact) {
            tile = compact_window(p, m0, n0, valid_m, valid_n, lane, cached_window);
        } else {
            tile = classify_window<is_even_m, CleanLogits && MQA_WINDOW_FULL_BYPASS>(
                p, m0, n0, valid_m, valid_n, lane);
        }
        if (!tile.any) {
            if constexpr (CleanLogits)
                fill_empty_tile<AlignN>(p, m0, n0, valid_m, valid_n, wave, lane);
            return;
        }
        tile_full = tile.full;
    }
    I4 kv[4][2];
    F4 scales[4];
    const float *scale_base = nullptr;
    if constexpr (!UnitScale)
        scale_base = p.kv_scale + n0;
    const I4 scale_descriptor = ScalarBufferLoad::make_descriptor(scale_base);
    // Each wave owns 4 KiB. Two N32 x D128 phases load all of its N64 keys.
    // Each MLS reads a contiguous N16 x D128 region with the compact mfmt=0 layout.
#pragma unroll
    for (int phase = 0; phase < 2; ++phase) {
#pragma unroll
        for (int n = 0; n < 2; ++n) {
            int64_t kv_row = n0 + wave * 64 + phase * 32 + n * 16;
            int valid_rows = 16;
            if constexpr (!is_even_n) {
                valid_rows = tail_rows<16>(valid_n - (wave * 64 + phase * 32 + n * 16));
                if (!valid_rows)
                    kv_row = n0; // Keep pointer formation within the input.
            }
            if (valid_rows > 0)
                MLS128x16B8::matrix_load(
                    MLS128x16B8::make_descriptor<!is_even_n>(p.kv + kv_row * 128, 128,
                                                               valid_rows),
                    shared_base + wave * 4096 + n * 2048);
        }
        if (phase == 0) {
            // Each lane holds four F4 scales, reused by its four M16 fragments.
            // The 16 lanes with equal lane/16 share the same N coordinates.
#pragma unroll
            for (int n16 = 0; n16 < 4; ++n16) {
                const int local_col = wave * 64 + n16 * 16 + 4 * (lane / 16);
                if constexpr (UnitScale)
                    scales[n16] = F4{1, 1, 1, 1};
                else
                    scales[n16] =
                        load_scale_buffer<AlignN, is_even_n>(scale_descriptor, local_col, valid_n);
            }
        }
        wait_vm();
#pragma unroll
        for (int n = 0; n < 2; ++n) {
#pragma unroll
            for (int d = 0; d < 2; ++d)
                kv[phase * 2 + n][d] = MLS128x16B8::ds_read_format<>(
                    shared_base + wave * 4096 + n * 2048 + d * 1024);
        }
        finish_kv_half(kv[phase * 2][0], kv[phase * 2][1], kv[phase * 2 + 1][0],
                       kv[phase * 2 + 1][1]);
    }
    // Q subsequently uses data produced by other waves; release all KV spans.
    barrier();

    // Four producers load Q[64,D128] for one head. Q rows have stride H*128.
    const int q32 = wave / 2;
    const int qk64 = wave % 2;
    int64_t q_row = m0 + q32 * 32;
    int q_valid_rows = 32;
    if constexpr (!is_even_m) {
        q_valid_rows = tail_rows<32>(valid_m - q32 * 32);
        if (!q_valid_rows) {
            q_row = m0;
            q_valid_rows = 1;
        } // Safe dummy row; its outputs are masked.
    }
    const uint8_t *q_head0 = p.q + q_row * q_row_stride + qk64 * 64;
    const int q_lds = q32 * 4096 + qk64 * 2048;
    // Rebase once per CTA in 64 bits; the host checks the 64-row byte span.
    // WeightBufferLoad preserves an OOB row offset when adding each head offset.
    const I4 weight_descriptor =
        WeightBufferLoad::make_descriptor(p.weights + m0 * p.weights_stride_m);
    uint32_t weight_offset = uint32_t(lane) * uint32_t(p.weights_stride_m) * 4;
    if constexpr (!is_even_m)
        weight_offset = lane < valid_m ? weight_offset : UINT32_MAX;
    float current_weight, pending_weight = 0;
    MLS64x32B8::matrix_load(
        MLS64x32B8::make_descriptor<!is_even_m>(q_head0, int(q_row_stride), q_valid_rows),
        shared_base + q_lds);
    current_weight = WeightBufferLoad::load(weight_descriptor, weight_offset, 0);
    wait_vm_barrier();

    F4 sums[4][4] = {};
    auto compute_head = [&](auto prefetch_tag, int head, int stage) {
        constexpr bool prefetch = decltype(prefetch_tag)::value;
        // The preceding WG barrier published this head's Q. Read its first
        // M16 and shuffle the ready W before next-head GMEM address work.
        // Matrix DS, shuffle and builtin MMAC retain compiler-managed dependencies.
        // Keep Q double buffered and preserve the paired-dot scheduling boundaries.
        I4 queries[4][2];
        float weights[2];
        const uint32_t q_stage = shared_base + stage * 8192;
        queries[0][0] = MLS64x32B8::ds_read_format<0>(q_stage);
        queries[0][1] = MLS64x32B8::ds_read_format<2048>(q_stage);
        weights[0] = shuffle_weight(current_weight, lane % 16);
        __builtin_hcu_sched_barrier(0);

        // Start the next head's weight load now. Its Q MLS is issued below,
        // after the remaining current-head Q fragments have been read.
        // The head-end wait completes both loads before weight rotation.
        if constexpr (prefetch) {
            pending_weight =
                WeightBufferLoad::load(weight_descriptor, weight_offset, uint32_t(head + 1) * 4);
        }

        // Immediate DS offsets let all four M16 reads share the stage's M0.
        auto compute_m16 = [&](auto m_tag) {
            constexpr int m16 = decltype(m_tag)::value;
            constexpr int current = m16;
            // Readiness waits are inserted by the compiler for the actual uses.
            const F2 weight_pair = {weights[current & 1], weights[current & 1]};
            auto compute_dot = [&](int n16) {
                F4 dot = {};
                // Keep the first peeled dot behind a scheduling boundary; the MMAC
                // builtin exposes its zero-C input dependency to the compiler.
                if constexpr (CleanLogits && !prefetch && m16 == 0) {
                    if (n16 == 0)
                        __builtin_hcu_sched_barrier(0);
                }
                dot = mmac<0>(queries[current][0], kv[n16][0], dot);
                dot = mmac<1>(queries[current][0], kv[n16][0], dot);
                dot = mmac<0>(queries[current][1], kv[n16][1], dot);
                dot = mmac<1>(queries[current][1], kv[n16][1], dot);
                // Finish this dot before scheduling its independent paired dot.
                // The second chain then covers the first dot's MMAC-to-ReLU gap.
                __builtin_amdgcn_sched_barrier(0);
                return dot;
            };
#pragma unroll
            for (int n16 = 0; n16 < 4; n16 += 2) {
                F4 dot0 = compute_dot(n16);
                if (m16 < 3 && n16 == 0) {
                    constexpr int next_m = m16 + 1;
                    if constexpr (m16 == 0) {
                        queries[1][0] = MLS64x32B8::ds_read_format<1024>(q_stage);
                        queries[1][1] = MLS64x32B8::ds_read_format<3072>(q_stage);
                        queries[2][0] = MLS64x32B8::ds_read_format<4096>(q_stage);
                        queries[2][1] = MLS64x32B8::ds_read_format<6144>(q_stage);
                        queries[3][0] = MLS64x32B8::ds_read_format<5120>(q_stage);
                        queries[3][1] = MLS64x32B8::ds_read_format<7168>(q_stage);
                    }
                    weights[(current ^ 1) & 1] = shuffle_weight(current_weight, next_m * 16 + lane % 16);
                    __builtin_hcu_sched_barrier(0);
                    if constexpr (prefetch && m16 == 0) {
                        MLS64x32B8::matrix_load(
                            MLS64x32B8::make_descriptor<!is_even_m>(q_head0 + (head + 1) * HeadDim,
                                                                     int(q_row_stride), q_valid_rows),
                            shared_base + (stage ^ 1) * 8192 + q_lds);
                    }
                }
                F4 dot1 = compute_dot(n16 + 1);
                sums[m16][n16] = accumulate_relu_ready(sums[m16][n16], dot0, weight_pair);
                sums[m16][n16 + 1] = accumulate_relu_ready(sums[m16][n16 + 1], dot1, weight_pair);
            }
            __builtin_hcu_sched_barrier(0);
        };
        compute_m16(std::integral_constant<int, 0>{});
        compute_m16(std::integral_constant<int, 1>{});
        compute_m16(std::integral_constant<int, 2>{});
        compute_m16(std::integral_constant<int, 3>{});
        // Complete both next-head loads before publishing Q and rotating W.
        if constexpr (prefetch)
            finish_weight(pending_weight);
        // The final head can defer W consumers past the barrier. Explicitly
        // finish compiler-owned LDS requests before epilogue scratch reuse.
        if constexpr (!prefetch)
            __builtin_amdgcn_fence(__ATOMIC_ACQ_REL, "workgroup");
        // Keep one scheduling boundary before the final window branches.
        if constexpr (CleanLogits && !prefetch)
            __builtin_amdgcn_sched_barrier(0);
        // Tail still releases Q read by all waves before output reuses LDS.
        barrier();
        if constexpr (prefetch)
            current_weight = pending_weight;
    };
    int head = 0;
    for (; head + 2 < heads; head += 2) {
        compute_head(std::true_type{}, head, 0);
        compute_head(std::true_type{}, head + 1, 1);
    }
    if (head + 1 < heads)
        compute_head(std::true_type{}, head, 0);
    compute_head(std::false_type{}, heads - 1, (heads - 1) & 1);

    finish_scales(scales);
    const bool vector_out = !Compact && output_vector_aligned<AlignN>(p.out, p.out_stride_m);
    // Reuse 16 KiB only after the final Q/W handoff. Each wave owns 4 KiB.
    // F4-aligned XOR swizzle redistributes the MMAC ownership into consecutive
    // lane stores. Four M16 stages cover the full 64 KiB CTA output.
    using LdsF4 = F4 __attribute__((address_space(3)));
    auto *output_lds =
        reinterpret_cast<LdsF4 *>(uintptr_t(uint32_t(reinterpret_cast<uintptr_t>(shared))));
#pragma unroll
    for (int m16 = 0; m16 < 4; ++m16) {
        const int producer_row = lane % 16;
        Window bounds{0, p.n};
        if constexpr (CleanLogits) {
            if (!tile_full && (is_even_m || m16 * 16 + producer_row < valid_m))
                bounds = load_window(p.ks, p.ke, p.n, m0 + m16 * 16 + producer_row);
        }
#pragma unroll
        for (int n16 = 0; n16 < 4; ++n16) {
            const int producer_col = n16 * 16 + 4 * (lane / 16);
            const int swizzled_col = producer_col ^ (producer_row << 2);
            F4 result = pk_mul(sums[m16][n16], scales[n16]);
            if constexpr (CleanLogits) {
                if (!tile_full) {
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const int64_t col = n0 + wave * 64 + producer_col + j;
                        result[j] =
                            bounds.start <= col && col < bounds.end ? result[j] : -__builtin_inff();
                    }
                }
            }
            output_lds[wave * 256 + producer_row * 16 + swizzled_col / 4] = result;
        }
        // This wave owns its 4 KiB region. Drain writes before cross-lane reads.
        __builtin_hcu_sched_barrier(0);
        __builtin_amdgcn_fence(__ATOMIC_ACQ_REL, "workgroup");
        __builtin_hcu_sched_barrier(0);
        if constexpr (Compact || AlignN == 4) {
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const int consumer_row = 4 * r + lane / 16;
                const int consumer_col = 4 * (lane % 16);
                const int swizzled_col = consumer_col ^ (consumer_row << 2);
                const F4 result = output_lds[wave * 256 + consumer_row * 16 + swizzled_col / 4];
                const int64_t row = m0 + m16 * 16 + consumer_row;
                const int64_t col = n0 + wave * 64 + consumer_col;
                bool valid = true;
                if constexpr (!is_even_m)
                    valid = m16 * 16 + consumer_row < valid_m;
                if constexpr (!is_even_n)
                    valid = valid && wave * 64 + consumer_col < valid_n;
                if constexpr (Compact) {
                    // Uniform row-group guard: do not broadcast for four rows
                    // that are all outside M; participating waves stay converged.
                    if (is_even_m || m16 * 16 + 4 * r < valid_m) {
                        const RowWindow w = compact_shuffle(cached_window, m16 * 16 + consumer_row, tile_full);
                        if (valid)
                            fp8::compact_store4(p, row, col, result, w, tile_full);
                    }
                } else {
                    if (valid) {
                        float *out = p.out + row * p.out_stride_m + col;
                        store_logits4(out, result, vector_out);
                    }
                }
            }
        } else {
            store_logits_narrow<AlignN, is_even_m>(p, shared_base, m0, n0, m16, valid_m, valid_n,
                                                   wave, lane);
        }
        // Complete all reads before the next M16 overwrites this scratch.
        __builtin_hcu_sched_barrier(0);
        __builtin_amdgcn_fence(__ATOMIC_ACQ_REL, "workgroup");
        __builtin_hcu_sched_barrier(0);
    }
}

template <bool Compact, bool EvenM, bool EvenN, int AlignN, bool CleanLogits,
          bool UnitScale>
__global__ __launch_bounds__(256) void mqa_fp8_64x256_kernel(MqaFp8Params p) {
    mqa_fp8_body<Compact, EvenM, EvenN, AlignN, CleanLogits, UnitScale>(p);
}

} // namespace fp8
} // namespace deepgemm::mqa
#endif
