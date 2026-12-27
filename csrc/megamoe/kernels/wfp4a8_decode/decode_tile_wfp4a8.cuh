// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT

#pragma once

// Decode (small-token) phased WFP4A8 channelwise GEMM tile for HCU gfx938.
//
// Unified with WFP4A8 Prefill weight layout & dequantization:
//   * Weight layout: HIPC N32 + TILE256 + BF8 Packed8
//     [E, K/64, N/32, 4 (k_group), 32 (n_in_32, evenodd), 8 (bytes)]
//     with trailing singleton marker dims [..., 1, 1] on the host tensor.
//   * Each (k64, n32) tile is 1024 bytes = 64 lanes * 16 bytes (one dwordx4/lane):
//       word[0]: pair=0 (even cols), k_half=0 (K[cg*16 + 0..7])
//       word[1]: pair=0 (even cols), k_half=1 (K[cg*16 + 8..15])
//       word[2]: pair=1 (odd  cols), k_half=0 (K[cg*16 + 0..7])
//       word[3]: pair=1 (odd  cols), k_half=1 (K[cg*16 + 8..15])
//   * 3-VALU BF8 Packed8 dequant (v_and_b32 + v_bfrev_b32 + v_and_b32) +
//     __builtin_hcu_mmac_f32_16x16x32_fp8_bf8_lit_lts(..., 0, 0).
//   * Raw per-output-channel FP32 weight scales (TILE256 order for L1, contiguous for L2);
//     exact exponent restoration 0x1p14f folded into epilogue a_scale.
//   * L1 (GateUp=true): each wave loads a matching (gate_n32, up_n32 = gate_n32 + 8) pair
//     from TILE256, performs zero-LDS register SwiGLU, and writes Bf16x8 (16 B).
//   * L2 (GateUp=false): Direct PeerStore writes Bf16x8 (16 B) to peer_row_ptrs.
//   * Activation staging:
//       - BM == 16: raw_buffer_load_lds + single ds_read_b128 (matches HIPC K order).
//       - BM >= 32: multi-wave MLS (matrix_load_128x16_b8) + ds_read_matrix_trans_format,
//         paired with K8 permutation in peer Push and L1->L2 quantization.

#include <type_traits>
#include "../activation_device.cuh"
#include "../params.h"
#include "wfp4a8_dequant.cuh"

namespace deep_gemm::mega::wfp4a8_decode {

#if defined(__gfx938__)

constexpr int kRows = 16;
constexpr int kStepK = 128;
constexpr int kActivationBytes = kRows * kStepK;

union ActFragment {
    I32x2 halves[2];
    I32x4 words;
};

// One K=128 x N=32 FP4 weight packet: 2 x 16 bytes per lane (2048 B / wave).
struct Fp4WeightPacket {
    U32x4 stripes[2];  // stripes[0]: k in [0, 64), stripes[1]: k in [64, 128)
};

__device__ __forceinline__ void wait_global() {
    __builtin_amdgcn_sched_barrier(0);
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    __builtin_amdgcn_sched_barrier(0);
}

__device__ __forceinline__ void tile_barrier() {
    __builtin_amdgcn_sched_barrier(0);
    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
    __builtin_amdgcn_sched_barrier(0);
}

__device__ __forceinline__ U32x4 make_buffer_resource(const void* base, uint32_t bytes) {
    const uint64_t address = reinterpret_cast<uint64_t>(base);
    return U32x4{
        static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<uint32_t>(address))),
        static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<uint32_t>(address >> 32))),
        static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(bytes)),
        0x00020000u};
}

// Async DMA of BM x 128 FP8 activation tile into LDS (bank-swizzled layout).
// Each wave loads 8 rows x 128 B = 1024 B per raw_buffer_load_lds.
template <int BM, int K, int Waves>
__device__ __forceinline__ void stage_activation(
    int8_t* shared, const U32x4& input, int stage, int wave, int lane, int valid_rows,
    int runtime_k = K) {
    constexpr int kRowStrips = BM / 8;
    constexpr int kTileActBytes = BM * kStepK;
    const int eff_k = (K > 0) ? K : runtime_k;
    asm volatile("" : "+s"(wave));
    const int row_group = lane >> 3;
    const int panel = ((lane & 7) ^ row_group) * 16;
    #pragma unroll
    for (int strip = wave; strip < kRowStrips; strip += Waves) {
        if (strip * 8 >= valid_rows) break;
        const int offset = (strip * 8 + row_group) * eff_k + stage * kStepK + panel;
        auto* lds = shared + (stage % 2) * kTileActBytes + strip * 1024;
        __builtin_amdgcn_raw_buffer_load_lds(
            input, (__attribute__((address_space(3))) int*)lds, 16, offset, 0, 0, 0);
    }
}

// Multi-wave MLS DMA of BM x 128 FP8 activation tile into LDS (m_ab=1, interleave=0).
// Waves 0..(BM/16 - 1) each issue one matrix_load_128x16_b8 in parallel (2048 B / strip).
template <int BM, int K, int Waves>
__device__ __forceinline__ void stage_activation_mls(
    bool mls_active, uint64_t strip_base, uint32_t rsrc_w3, uint32_t lds_soff, int stage,
    int runtime_k = K) {
#ifdef __HIP_DEVICE_COMPILE__
    if (mls_active) {
        const int eff_k = (K > 0) ? K : __builtin_amdgcn_readfirstlane(runtime_k);
        const uint64_t addr = strip_base + static_cast<uint64_t>(stage) * kStepK;
        const I32x4 rsrc{
            static_cast<int>(__builtin_amdgcn_readfirstlane(static_cast<uint32_t>(addr))),
            static_cast<int>(__builtin_amdgcn_readfirstlane(static_cast<uint32_t>(addr >> 32))),
            static_cast<int>(eff_k),
            static_cast<int>(__builtin_amdgcn_readfirstlane(rsrc_w3))};
        const uint32_t soff = __builtin_amdgcn_readfirstlane(lds_soff);
        asm volatile("s_nop 4\n\t"
                     "matrix_load_128x16_b8 %0, %1, moffset:0 t lds\n"
                     :: "s"(rsrc), "s"(soff) : "memory");
    }
#endif
}

template <int MPerWave>
__device__ __forceinline__ void read_activations_mls(
    uint32_t m0_addr, ActFragment (&a_frag)[MPerWave]) {
#ifdef __HIP_DEVICE_COMPILE__
    if constexpr (MPerWave == 1) {
        asm volatile("s_mov_b32 m0, %1\n\t"
                     "s_nop 0\n\t"
                     "ds_read_matrix_trans_format %0, m0 offset:0 element:0x1 row:0x3 col:0x1 alt:0x0\n\t"
                     "s_waitcnt lgkmcnt(0)"
                     : "=&v"(a_frag[0].words)
                     : "s"(m0_addr) : "memory", "m0");
    } else if constexpr (MPerWave == 2) {
        asm volatile("s_mov_b32 m0, %2\n\t"
                     "s_nop 0\n\t"
                     "ds_read_matrix_trans_format %0, m0 offset:0 element:0x1 row:0x3 col:0x1 alt:0x0\n\t"
                     "ds_read_matrix_trans_format %1, m0 offset:2048 element:0x1 row:0x3 col:0x1 alt:0x0\n\t"
                     "s_waitcnt lgkmcnt(0)"
                     : "=&v"(a_frag[0].words), "=&v"(a_frag[1].words)
                     : "s"(m0_addr) : "memory", "m0");
    } else if constexpr (MPerWave == 3) {
        asm volatile("s_mov_b32 m0, %3\n\t"
                     "s_nop 0\n\t"
                     "ds_read_matrix_trans_format %0, m0 offset:0 element:0x1 row:0x3 col:0x1 alt:0x0\n\t"
                     "ds_read_matrix_trans_format %1, m0 offset:2048 element:0x1 row:0x3 col:0x1 alt:0x0\n\t"
                     "ds_read_matrix_trans_format %2, m0 offset:4096 element:0x1 row:0x3 col:0x1 alt:0x0\n\t"
                     "s_waitcnt lgkmcnt(0)"
                     : "=&v"(a_frag[0].words), "=&v"(a_frag[1].words), "=&v"(a_frag[2].words)
                     : "s"(m0_addr) : "memory", "m0");
    } else if constexpr (MPerWave == 4) {
        asm volatile("s_mov_b32 m0, %4\n\t"
                     "s_nop 0\n\t"
                     "ds_read_matrix_trans_format %0, m0 offset:0 element:0x1 row:0x3 col:0x1 alt:0x0\n\t"
                     "ds_read_matrix_trans_format %1, m0 offset:2048 element:0x1 row:0x3 col:0x1 alt:0x0\n\t"
                     "ds_read_matrix_trans_format %2, m0 offset:4096 element:0x1 row:0x3 col:0x1 alt:0x0\n\t"
                     "ds_read_matrix_trans_format %3, m0 offset:6144 element:0x1 row:0x3 col:0x1 alt:0x0\n\t"
                     "s_waitcnt lgkmcnt(0)"
                     : "=&v"(a_frag[0].words), "=&v"(a_frag[1].words), "=&v"(a_frag[2].words), "=&v"(a_frag[3].words)
                     : "s"(m0_addr) : "memory", "m0");
    }
#endif
}

// Two dwordx4 loads fetch one 2048-byte FP4 B packet (32 N columns x 128 K elements)
// from HIPC N32 layout [K/64, N/32, 4, 32, 8].
// Lane offset (panel << 8) + (row << 4) == lane * 16.
template <int N>
__device__ __forceinline__ void load_fp4_weight_stripe(
    U32x4& dst_stripe, const U32x4& weights, int stage, int stripe, int n32, int lane,
    int runtime_n = N) {
    constexpr int kN32Bytes = 4 * 32 * 8;  // 1024 bytes per (k64, n32)
    const int n32_stride = (N > 0) ? (N / 32) : (__builtin_amdgcn_readfirstlane(runtime_n) >> 5);
    const int soff = __builtin_amdgcn_readfirstlane(((stage * 2 + stripe) * n32_stride + n32) * kN32Bytes);
    const int lane_offset = lane * 16;
    asm volatile("buffer_load_dwordx4 %0, %1, %2, %3 offen offset:0"
                 : "=v"(dst_stripe)
                 : "v"(lane_offset), "s"(weights), "s"(soff)
                 : "memory");
}

template <int N>
__device__ __forceinline__ void load_fp4_weights(
    Fp4WeightPacket& packet, const U32x4& weights, int stage, int n32, int lane,
    int runtime_n = N) {
    constexpr int kN32Bytes = 4 * 32 * 8;  // 1024 bytes per (k64, n32)
    const int n32_stride = (N > 0) ? (N / 32) : (__builtin_amdgcn_readfirstlane(runtime_n) >> 5);
    const int first = __builtin_amdgcn_readfirstlane((stage * 2 * n32_stride + n32) * kN32Bytes);
    const int lane_offset = lane * 16;
    const int second = first + n32_stride * kN32Bytes;
    asm volatile("buffer_load_dwordx4 %0, %1, %2, %3 offen offset:0"
                 : "=v"(packet.stripes[0])
                 : "v"(lane_offset), "s"(weights), "s"(first)
                 : "memory");
    asm volatile("buffer_load_dwordx4 %0, %1, %2, %3 offen offset:0"
                 : "=v"(packet.stripes[1])
                 : "v"(lane_offset), "s"(weights), "s"(second)
                 : "memory");
}

// Dequantize one k64 stripe (pair=0 even cols and pair=1 odd cols) ONCE from
// BF8 Packed8 -> BF8 E5M2 in registers (3 VALU/dword) and reuse across ActiveM fragments.
template <int ActiveM, int MPerWave>
__device__ __forceinline__ void accumulate_fp4_bf8_multi_m(
    F32x4 (&acc)[MPerWave][2], const ActFragment (&a)[ActiveM],
    const Fp4WeightPacket& b, int half, uint32_t bf8_mask) {
    static_assert(1 <= ActiveM && ActiveM <= MPerWave);
#ifdef __HIP_DEVICE_COMPILE__
    const U32x4 packed = b.stripes[half];
    // pair = 0 (even columns in N32)
    {
        const I32x2 b0 = fp4x8_bf8_to_bf8x8(packed[0], bf8_mask);
        const I32x2 b1 = fp4x8_bf8_to_bf8x8(packed[1], bf8_mask);
        #pragma unroll
        for (int mg = 0; mg < ActiveM; ++mg)
            acc[mg][0] = __builtin_hcu_mmac_f32_16x16x32_fp8_bf8_lit_lts(
                a[mg].halves[0], b0, acc[mg][0], 0, 0);
        #pragma unroll
        for (int mg = 0; mg < ActiveM; ++mg)
            acc[mg][0] = __builtin_hcu_mmac_f32_16x16x32_fp8_bf8_lit_lts(
                a[mg].halves[1], b1, acc[mg][0], 0, 0);
    }
    // pair = 1 (odd columns in N32)
    {
        const I32x2 b0 = fp4x8_bf8_to_bf8x8(packed[2], bf8_mask);
        const I32x2 b1 = fp4x8_bf8_to_bf8x8(packed[3], bf8_mask);
        #pragma unroll
        for (int mg = 0; mg < ActiveM; ++mg)
            acc[mg][1] = __builtin_hcu_mmac_f32_16x16x32_fp8_bf8_lit_lts(
                a[mg].halves[0], b0, acc[mg][1], 0, 0);
        #pragma unroll
        for (int mg = 0; mg < ActiveM; ++mg)
            acc[mg][1] = __builtin_hcu_mmac_f32_16x16x32_fp8_bf8_lit_lts(
                a[mg].halves[1], b1, acc[mg][1], 0, 0);
    }
#else
    (void)acc; (void)a; (void)b; (void)half; (void)bf8_mask;
#endif
}

__device__ __forceinline__ float from_bf16(uint16_t value) {
    return __uint_as_float(static_cast<uint32_t>(value) << 16);
}

// Multi-tier workgroup tile of the WFP4A8 channelwise decode phased kernel.
//   BM          : rows per tile (16, 32, 48, 64)
//   N, K        : problem extents (N = 2*IH, K = H for L1; N = H, K = IH for L2)
//   Columns     : tile width in N (64, 128, 256)
//   GateUp      : true for L1 (TILE256 Gate/Up + SwiGLU), false for L2 (Direct PeerStore)
//   Waves       : number of active waves (2, 4, 8)
//   ScaleStride : stride in floats between consecutive rows of a_scale
template <int BM, int N, int K, int Columns, bool GateUp, int Waves = 4, int ScaleStride = 1, int QuantGroup = 256>
__device__ __forceinline__ bool wfp4a8_decode_tile(
    const char* matrix_a,
    const float* a_scale,
    const uint8_t* matrix_b,
    const float* b_scale,
    int column_base,
    int valid_rows,
    hip_bfloat16* scratch,
    uint8_t* l2_fp8_out,
    float* l2_sf_out,
    float* l2_ratios,
    uint16_t* const* peer_row_ptrs,
    float clamp,
    bool fast_math,
    int k_stage_begin = 0,
    int k_stage_end = -1,
    float* split_buf = nullptr,
    uint32_t* split_cnt = nullptr,
    uint32_t* split_ready = nullptr,
    int runtime_n = N,
    int runtime_k = K) {
    constexpr bool kStaticN = (N > 0);
    constexpr bool kStaticK = (K > 0);
    static_assert(BM == 16 || BM == 32 || BM == 48 || BM == 64);
    static_assert(Columns == 64 || Columns == 128 || Columns == 256 || Columns == 512);
    static_assert(Waves == 2 || Waves == 4 || Waves == 8);
    static_assert(!kStaticK || (K % (2 * kStepK) == 0));
    static_assert(!kStaticN || (N % Columns == 0));
    static_assert(QuantGroup == 128 || QuantGroup == 256);
    static_assert(!GateUp || Columns == 2 * QuantGroup);
    static_assert(!GateUp || !kStaticN || ((N / 2) % QuantGroup == 0));
    static_assert(GateUp || !kStaticK || (K % QuantGroup == 0));

    const int eff_n = kStaticN ? N : __builtin_amdgcn_readfirstlane(runtime_n);
    const int eff_k = kStaticK ? K : __builtin_amdgcn_readfirstlane(runtime_k);

    constexpr int kTileActBytes = BM * kStepK;
    constexpr int kMGroups      = BM / 16;
    constexpr int kMWaves       = (!GateUp && BM == 64 && Waves == 8 && Columns <= 256) ? 2 : 1;
    constexpr int kNWaves       = Waves / kMWaves;
    constexpr int kMPerWave     = kMGroups / kMWaves;
    const int stages            = eff_k / kStepK;
    constexpr int kPairBands    = GateUp
        ? ((Columns > kNWaves * 64) ? (Columns / (kNWaves * 64)) : 1)
        : 1;
    constexpr int kBands        = GateUp
        ? (2 * kPairBands)
        : ((Columns > kNWaves * 32) ? (Columns / (kNWaves * 32)) : 1);
    constexpr int kActiveNWaves = GateUp ? (Columns / 64) : (Columns / 32);
    // BM >= 32 uses multi-wave MLS (K8 layout). BM == 16 uses 2-wave raw_buffer_load_lds
    // (paired ds_read_b64 for K8 Push rows in GateUp, single ds_read_b128 for linear L2 rows).
    constexpr bool kUseMlsA     = (BM >= 32);
    static_assert(kMGroups % kMWaves == 0);
    static_assert(Columns % 32 == 0);
    static_assert(!kUseMlsA || Waves >= kMGroups);

    const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x / hcu::kWarpSize);
    const int lane = threadIdx.x % hcu::kWarpSize;
    const int mw   = wave / kNWaves;
    const int nw   = wave % kNWaves;
    const uint32_t m_base_rows = static_cast<uint32_t>(mw * kMPerWave * 16);
    const bool math_wave = (nw < kActiveNWaves) && (static_cast<int>(m_base_rows) < valid_rows);
    const int row = lane & 15;
    const int panel = lane >> 4;

    uint32_t bf8_mask = kWfp4a8Bf8Mask;
    asm("s_mov_b32 %0, 0x8e8e8e8e" : "=s"(bf8_mask));

    // For GateUp (TILE256): band = 2*pb + is_up, covering 32 Gate + 32 Up cols per wave.
    // For L2 (contiguous N32): band covers 32 output cols per wave.
    auto band_n32 = [&](int band) -> int {
        if constexpr (GateUp) {
            const int pb = band >> 1;
            const int is_up = band & 1;
            const int out_col = (column_base >> 1) + pb * (kNWaves * 32) + nw * 32;
            const int t256 = out_col >> 8;
            const int sub32 = (out_col & 255) >> 5;
            return t256 * 16 + sub32 + (is_up << 3);
        } else {
            return (column_base + band * (kNWaves * 32) + nw * 32) >> 5;
        }
    };

    auto* shared = reinterpret_cast<int8_t*>(scratch);
    const auto lhs = make_buffer_resource(matrix_a, static_cast<uint32_t>(valid_rows * eff_k));
    const auto rhs = make_buffer_resource(
        matrix_b, static_cast<uint32_t>(static_cast<uint64_t>(eff_n) * (eff_k >> 1)));
    const uint32_t lds = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(shared));
    // BM == 16 address temps (zeroed for kUseMlsA so BM>=32 does not allocate VGPRs for them).
    const uint32_t a_first  = kUseMlsA ? 0u : (lds + (m_base_rows + row) * kStepK + (panel ^ (row & 7)) * 16);
    const uint32_t a_second = kUseMlsA ? 0u : (lds + (m_base_rows + row) * kStepK + ((panel + 4) ^ (row & 7)) * 16);
    const uint32_t k8_row_base = kUseMlsA ? 0u : (lds + (m_base_rows + row) * kStepK + (panel & 1) * 8);
    const uint32_t a_first_lo  = kUseMlsA ? 0u : (k8_row_base + ((panel >> 1) ^ (row & 7)) * 16);
    const uint32_t a_first_hi  = kUseMlsA ? 0u : (k8_row_base + (((panel >> 1) + 2) ^ (row & 7)) * 16);
    const uint32_t a_second_lo = kUseMlsA ? 0u : (k8_row_base + (((panel >> 1) + 4) ^ (row & 7)) * 16);
    const uint32_t a_second_hi = kUseMlsA ? 0u : (k8_row_base + (((panel >> 1) + 6) ^ (row & 7)) * 16);

    // Precomputed per-wave MLS descriptors for BM >= 32 (waves 0..kMGroups-1 load in parallel).
    const bool mls_active = kUseMlsA && (wave < kMGroups) && (wave * 16 < valid_rows);
    const int mls_strip_rows = mls_active ? min(16, valid_rows - wave * 16) : 16;
    const uint32_t mls_rsrc_w3 = static_cast<uint32_t>(16 - mls_strip_rows) << 8;
    const uint64_t mls_strip_base =
        reinterpret_cast<uint64_t>(matrix_a) + static_cast<uint64_t>(wave * 16) * eff_k;
    const uint32_t mls_lds_slot[2] = {
        (lds + static_cast<uint32_t>(wave * 2048)) | 0x80000000u,
        (lds + static_cast<uint32_t>(kTileActBytes + wave * 2048)) | 0x80000000u};
    const uint32_t mls_read_h0[2] = {
        static_cast<uint32_t>(__builtin_amdgcn_readfirstlane((lds + m_base_rows * kStepK) | 0x80000000u)),
        static_cast<uint32_t>(__builtin_amdgcn_readfirstlane((lds + static_cast<uint32_t>(kTileActBytes) + m_base_rows * kStepK) | 0x80000000u))};
    const uint32_t mls_read_h1[2] = {
        static_cast<uint32_t>(__builtin_amdgcn_readfirstlane((lds + m_base_rows * kStepK + 1024u) | 0x80000000u)),
        static_cast<uint32_t>(__builtin_amdgcn_readfirstlane((lds + static_cast<uint32_t>(kTileActBytes) + m_base_rows * kStepK + 1024u) | 0x80000000u))};

    if constexpr (!GateUp) {
        if constexpr (kStaticK) {
            constexpr int kL2Groups = K / QuantGroup;
            constexpr int kSfRowStride = K / 128;
            for (int r = static_cast<int>(threadIdx.x); r < BM; r += static_cast<int>(blockDim.x)) {
                if (r < valid_rows) {
                    const float* src_s = a_scale + r * kSfRowStride;
                    float sc[kL2Groups];
                    #pragma unroll
                    for (int g = 0; g < kL2Groups; ++g) sc[g] = src_s[g];
                    l2_ratios[r] = sc[kL2Groups - 1] * kWfp4a8Bf8Restore;
                    #pragma unroll
                    for (int g = 1; g < kL2Groups; ++g) {
                        l2_ratios[g * BM + r] = sc[g - 1] * __frcp_rn(sc[g]);
                    }
                } else {
                    #pragma unroll
                    for (int g = 0; g < kL2Groups; ++g) l2_ratios[g * BM + r] = 1.0f;
                }
            }
        } else {
            const int l2_groups = eff_k / QuantGroup;
            const int sf_row_stride = eff_k >> 7;
            for (int r = static_cast<int>(threadIdx.x); r < BM; r += static_cast<int>(blockDim.x)) {
                if (r < valid_rows) {
                    const float* src_s = a_scale + r * sf_row_stride;
                    float prev_sc = src_s[0];
                    for (int g = 1; g < l2_groups; ++g) {
                        const float cur_sc = src_s[g];
                        l2_ratios[g * BM + r] = prev_sc * __frcp_rn(cur_sc);
                        prev_sc = cur_sc;
                    }
                    l2_ratios[r] = prev_sc * kWfp4a8Bf8Restore;
                } else {
                    for (int g = 0; g < l2_groups; ++g) l2_ratios[g * BM + r] = 1.0f;
                }
            }
        }
    }

    constexpr bool kSingleBufWeights = (BM == 64 && kBands >= 2);
    constexpr bool kAllowSplitK = (BM == 16 && GateUp && Columns == 512);
    const int eff_k_stage_end = (k_stage_end >= 0) ? k_stage_end : stages;
    const int stage_begin = kAllowSplitK ? k_stage_begin : 0;
    const int stage_end   = kAllowSplitK ? eff_k_stage_end : stages;
    F32x4 acc[kBands][kMPerWave][2]{};
    Fp4WeightPacket weights[kSingleBufWeights ? 1 : 2][kBands];

    if constexpr (kUseMlsA) {
        stage_activation_mls<BM, K, Waves>(mls_active, mls_strip_base, mls_rsrc_w3, mls_lds_slot[0], stage_begin, eff_k);
    } else {
        stage_activation<BM, K, Waves>(shared, lhs, stage_begin, wave, lane, valid_rows, eff_k);
    }
    if (math_wave) {
        #pragma unroll
        for (int band = 0; band < kBands; ++band) {
            const int n32 = band_n32(band);
            load_fp4_weights<N>(weights[0][band], rhs, stage_begin, n32, lane, eff_n);
            if constexpr (!kSingleBufWeights) {
                load_fp4_weights<N>(weights[1][band], rhs, stage_begin + 1, n32, lane, eff_n);
            }
        }
    }
    wait_global();
    tile_barrier();

    auto execute_stage = [&](auto active_m_tag, auto slot_tag, int stage) {
        constexpr int ActiveM = decltype(active_m_tag)::value;
        constexpr int slot = decltype(slot_tag)::value;
        if constexpr (kSingleBufWeights) {
            // Half-Stage Ping-Pong Weight Pipeline (0 extra VGPRs, 100% HBM/MMAC overlap):
            // On entry: mls(stage) and stripes[0](stage) are complete; stripes[1](stage) is in flight
            // (except stage == stage_begin where both stripes[0] and stripes[1] are complete).
            if (math_wave) {
                ActFragment a_frag[ActiveM];
                if constexpr (kUseMlsA) {
                    read_activations_mls<ActiveM>(mls_read_h0[slot], a_frag);
                } else if constexpr (GateUp) {
                    static_assert(kMPerWave == 1, "BM<32 path expects kMPerWave == 1");
                    asm volatile("ds_read_b64 %0, %2 offset:%c4\n\t"
                                 "ds_read_b64 %1, %3 offset:%c4\n\t"
                                 "s_waitcnt lgkmcnt(0)"
                                 : "=&v"(a_frag[0].halves[0]), "=&v"(a_frag[0].halves[1])
                                 : "v"(a_first_lo), "v"(a_first_hi), "n"(slot * kTileActBytes)
                                 : "memory");
                } else {
                    static_assert(kMPerWave == 1, "BM<32 path expects kMPerWave == 1");
                    asm volatile("ds_read_b128 %0, %1 offset:%c2\n\t"
                                 "s_waitcnt lgkmcnt(0)"
                                 : "=&v"(a_frag[0].words)
                                 : "v"(a_first), "n"(slot * kTileActBytes)
                                 : "memory");
                }
                #pragma unroll
                for (int band = 0; band < kBands; ++band)
                    accumulate_fp4_bf8_multi_m<ActiveM>(acc[band], a_frag, weights[0][band], 0, bf8_mask);

                // Drain stripes[1](stage) right before Half 1 uses it (hidden by Half 0 MMAC).
                wait_global();
            }
            // Issue mls(stage+1) and stripes[0](stage+1) to overlap with Half 1 MMAC.
            if (stage + 1 < stage_end) {
                if constexpr (kUseMlsA) {
                    stage_activation_mls<BM, K, Waves>(
                        mls_active, mls_strip_base, mls_rsrc_w3, mls_lds_slot[slot ^ 1], stage + 1, eff_k);
                } else {
                    stage_activation<BM, K, Waves>(shared, lhs, stage + 1, wave, lane, valid_rows, eff_k);
                }
                if (math_wave) {
                    #pragma unroll
                    for (int band = 0; band < kBands; ++band)
                        load_fp4_weight_stripe<N>(weights[0][band].stripes[0], rhs, stage + 1, 0, band_n32(band), lane, eff_n);
                }
            }
            if (math_wave) {
                ActFragment a_frag[ActiveM];
                if constexpr (kUseMlsA) {
                    read_activations_mls<ActiveM>(mls_read_h1[slot], a_frag);
                } else if constexpr (GateUp) {
                    static_assert(kMPerWave == 1, "BM<32 path expects kMPerWave == 1");
                    asm volatile("ds_read_b64 %0, %2 offset:%c4\n\t"
                                 "ds_read_b64 %1, %3 offset:%c4\n\t"
                                 "s_waitcnt lgkmcnt(0)"
                                 : "=&v"(a_frag[0].halves[0]), "=&v"(a_frag[0].halves[1])
                                 : "v"(a_second_lo), "v"(a_second_hi), "n"(slot * kTileActBytes)
                                 : "memory");
                } else {
                    static_assert(kMPerWave == 1, "BM<32 path expects kMPerWave == 1");
                    asm volatile("ds_read_b128 %0, %1 offset:%c2\n\t"
                                 "s_waitcnt lgkmcnt(0)"
                                 : "=&v"(a_frag[0].words)
                                 : "v"(a_second), "n"(slot * kTileActBytes)
                                 : "memory");
                }
                #pragma unroll
                for (int band = 0; band < kBands; ++band)
                    accumulate_fp4_bf8_multi_m<ActiveM>(acc[band], a_frag, weights[0][band], 1, bf8_mask);
            }
            if (stage + 1 < stage_end) {
                if (math_wave) {
                    #pragma unroll
                    for (int band = 0; band < kBands; ++band)
                        load_fp4_weight_stripe<N>(weights[0][band].stripes[1], rhs, stage + 1, 1, band_n32(band), lane, eff_n);
                    // Wait until mls(stage+1) + stripes[0](stage+1) complete; keep stripes[1](stage+1) in flight.
                    __builtin_amdgcn_sched_barrier(0);
                    asm volatile("s_waitcnt vmcnt(%c0)" :: "n"(kBands) : "memory");
                    __builtin_amdgcn_sched_barrier(0);
                } else {
                    wait_global();
                }
            } else {
                wait_global();
            }
            tile_barrier();
            return;
        }
        if (stage + 1 < stage_end) {
            if constexpr (kUseMlsA) {
                stage_activation_mls<BM, K, Waves>(
                    mls_active, mls_strip_base, mls_rsrc_w3, mls_lds_slot[slot ^ 1], stage + 1, eff_k);
            } else {
                stage_activation<BM, K, Waves>(shared, lhs, stage + 1, wave, lane, valid_rows, eff_k);
            }
        }
        if (math_wave) {
            // Half 0 (k in [0..64)): read ActiveM A fragments, dequant B once per band.
            ActFragment a_frag[ActiveM];
            if constexpr (kUseMlsA) {
                read_activations_mls<ActiveM>(mls_read_h0[slot], a_frag);
            } else if constexpr (GateUp) {
                static_assert(kMPerWave == 1, "BM<32 path expects kMPerWave == 1");
                asm volatile("ds_read_b64 %0, %2 offset:%c4\n\t"
                             "ds_read_b64 %1, %3 offset:%c4\n\t"
                             "s_waitcnt lgkmcnt(0)"
                             : "=&v"(a_frag[0].halves[0]), "=&v"(a_frag[0].halves[1])
                             : "v"(a_first_lo), "v"(a_first_hi), "n"(slot * kTileActBytes)
                             : "memory");
            } else {
                static_assert(kMPerWave == 1, "BM<32 path expects kMPerWave == 1");
                asm volatile("ds_read_b128 %0, %1 offset:%c2\n\t"
                             "s_waitcnt lgkmcnt(0)"
                             : "=&v"(a_frag[0].words)
                             : "v"(a_first), "n"(slot * kTileActBytes)
                             : "memory");
            }
            #pragma unroll
            for (int band = 0; band < kBands; ++band)
                accumulate_fp4_bf8_multi_m<ActiveM>(acc[band], a_frag, weights[slot][band], 0, bf8_mask);

            // Half 1 (k in [64..128)): read ActiveM A fragments, dequant B once per band.
            if constexpr (kUseMlsA) {
                read_activations_mls<ActiveM>(mls_read_h1[slot], a_frag);
            } else if constexpr (GateUp) {
                static_assert(kMPerWave == 1, "BM<32 path expects kMPerWave == 1");
                asm volatile("ds_read_b64 %0, %2 offset:%c4\n\t"
                             "ds_read_b64 %1, %3 offset:%c4\n\t"
                             "s_waitcnt lgkmcnt(0)"
                             : "=&v"(a_frag[0].halves[0]), "=&v"(a_frag[0].halves[1])
                             : "v"(a_second_lo), "v"(a_second_hi), "n"(slot * kTileActBytes)
                             : "memory");
            } else {
                static_assert(kMPerWave == 1, "BM<32 path expects kMPerWave == 1");
                asm volatile("ds_read_b128 %0, %1 offset:%c2\n\t"
                             "s_waitcnt lgkmcnt(0)"
                             : "=&v"(a_frag[0].words)
                             : "v"(a_second), "n"(slot * kTileActBytes)
                             : "memory");
            }
            #pragma unroll
            for (int band = 0; band < kBands; ++band)
                accumulate_fp4_bf8_multi_m<ActiveM>(acc[band], a_frag, weights[slot][band], 1, bf8_mask);
        }
        wait_global();
        if (math_wave && stage + 2 < stage_end) {
            #pragma unroll
            for (int band = 0; band < kBands; ++band)
                load_fp4_weights<N>(weights[slot][band], rhs, stage + 2, band_n32(band), lane, eff_n);
        }
        tile_barrier();
    };

    auto run_k_loop = [&](auto active_m_tag) {
        constexpr int ActiveM = decltype(active_m_tag)::value;
        auto apply_l2_rescale = [&](int g) {
            #pragma unroll
            for (int mg = 0; mg < ActiveM; ++mg) {
                const float ratio = l2_ratios[g * BM + static_cast<int>(m_base_rows) + mg * 16 + row];
                const F32x2 r2{ratio, ratio};
                #pragma unroll
                for (int band = 0; band < kBands; ++band) {
                    auto& c0 = acc[band][mg][0];
                    auto& c1 = acc[band][mg][1];
                    const F32x2 a01 = pk_mul_f32(F32x2{c0[0], c0[1]}, r2);
                    const F32x2 a23 = pk_mul_f32(F32x2{c0[2], c0[3]}, r2);
                    const F32x2 b01 = pk_mul_f32(F32x2{c1[0], c1[1]}, r2);
                    const F32x2 b23 = pk_mul_f32(F32x2{c1[2], c1[3]}, r2);
                    c0 = F32x4{a01[0], a01[1], a23[0], a23[1]};
                    c1 = F32x4{b01[0], b01[1], b23[0], b23[1]};
                }
            }
        };
        #pragma unroll 1
        for (int stage = stage_begin; stage < stage_end; stage += 2) {
            if constexpr (!GateUp) {
                if (stage > 0 && math_wave) {
                    apply_l2_rescale(QuantGroup == 128 ? stage : (stage >> 1));
                }
            }
            execute_stage(active_m_tag, std::integral_constant<int, 0>{}, stage);
            if constexpr (!GateUp && QuantGroup == 128) {
                if (math_wave) {
                    apply_l2_rescale(stage + 1);
                }
            }
            execute_stage(active_m_tag, std::integral_constant<int, 1>{}, stage + 1);
        }
    };

    if constexpr (kUseMlsA && kMWaves == 1 && (kMPerWave >= 2 && kMPerWave <= 4)) {
        // All waves use the CTA's row count to select the same K-loop barrier path.
        const int uniform_valid_rows = __builtin_amdgcn_readfirstlane(valid_rows);
        if (uniform_valid_rows <= 16) {
            run_k_loop(std::integral_constant<int, 1>{});
        } else if constexpr (kMPerWave == 2) {
            run_k_loop(std::integral_constant<int, 2>{});
        } else if constexpr (kMPerWave == 3) {
            if (uniform_valid_rows <= 32) {
                run_k_loop(std::integral_constant<int, 2>{});
            } else {
                run_k_loop(std::integral_constant<int, 3>{});
            }
        } else {
            if (uniform_valid_rows <= 32) {
                run_k_loop(std::integral_constant<int, 2>{});
            } else if (uniform_valid_rows <= 48) {
                run_k_loop(std::integral_constant<int, 3>{});
            } else {
                run_k_loop(std::integral_constant<int, 4>{});
            }
        }
    } else {
        run_k_loop(std::integral_constant<int, kMPerWave>{});
    }

    if constexpr (GateUp) {
        // Post-Push Dynamic L1 Split-K=2 deterministic handoff (BM == 16 only):
        // First arriver stores FP32 partial acc (valid rows only) to L2-cached split_buf and exits;
        // Second arriver waits for split_ready, accumulates into registers, and runs SwiGLU+Quant.
        if constexpr (kAllowSplitK) {
            if (split_buf != nullptr) {
                __shared__ uint32_t s_split_role;
                __syncthreads();
                if (threadIdx.x == 0) {
                    s_split_role = __hip_atomic_fetch_add(
                        split_cnt, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
                }
                __syncthreads();
                auto* partial_v4 = reinterpret_cast<F32x4*>(split_buf);
                if (s_split_role == 0u) {
                    if (math_wave && row < valid_rows) {
                        #pragma unroll
                        for (int band = 0; band < kBands; ++band) {
                            const int idx = ((band * kNWaves + nw) * hcu::kWarpSize + lane) * 2;
                            __builtin_nontemporal_store(acc[band][0][0], partial_v4 + idx);
                            __builtin_nontemporal_store(acc[band][0][1], partial_v4 + idx + 1);
                        }
                    }
                    // Publish ordering contract: __threadfence() (compiler barrier + device
                    // fence; emits s_waitcnt vmcnt(0) + barrier) drains the nontemporal partial
                    // stores to L2 before the RELEASE store to split_ready becomes visible.
                    __syncthreads();
                    __threadfence();
                    __syncthreads();
                    if (threadIdx.x == 0) {
                        __hip_atomic_store(split_ready, 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
                    }
                    return false;
                } else {
                    // Role1 spin: reopen the L1 cache line via the acquire atomic before
                    // the nontemporal (glc, L1-bypassing) partial loads below.
                    if (threadIdx.x == 0) {
                        while (__hip_atomic_load(split_ready, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) == 0u) {
                            __builtin_amdgcn_s_sleep(1);
                        }
                    }
                    __syncthreads();
                    if (math_wave && row < valid_rows) {
                        #pragma unroll
                        for (int band = 0; band < kBands; ++band) {
                            const int idx = ((band * kNWaves + nw) * hcu::kWarpSize + lane) * 2;
                            // Bypass TCP L1 (glc/nontemporal) so repeated Graph replays never read stale L1 lines.
                            const F32x4 p0 = __builtin_nontemporal_load(partial_v4 + idx);
                            const F32x4 p1 = __builtin_nontemporal_load(partial_v4 + idx + 1);
                            acc[band][0][0] = F32x4{
                                acc[band][0][0][0] + p0[0], acc[band][0][0][1] + p0[1],
                                acc[band][0][0][2] + p0[2], acc[band][0][0][3] + p0[3]};
                            acc[band][0][1] = F32x4{
                                acc[band][0][1][0] + p1[0], acc[band][0][1][1] + p1[1],
                                acc[band][0][1][2] + p1[2], acc[band][0][1][3] + p1[3]};
                        }
                    }
                }
            }
        }
        // Fused Groupwise-256 L1 Epilogue (Columns == 512 -> 256 SwiGLU cols = 1 group):
        //   1) Compute SwiGLU in FP32, overwrite acc[2*pb][mg][0..1] in place (0 extra VGPRs),
        //      and reduce per-row amax within each wave.
        //   2) Reduce row amax across kNWaves in LDS scratch (kNWaves * BM floats <= 2 KB).
        //   3) Quantize to FP8 E4M3FN in registers via __builtin_hcu_cvt_pk_fp8_f32 and
        //      write directly to l2_token_buffer (with K8 permute for BM>=32) + l2_sf_out.
        static_assert(kMWaves == 1, "Fused groupwise L1 epilogue expects kMWaves == 1");
        const int sf_row_stride = (eff_n >> 1) >> 7;
        const int g_col = (column_base >> 1) / QuantGroup;
        float* smem_max = reinterpret_cast<float*>(scratch);

        float row_max[kMPerWave];
        #pragma unroll
        for (int mg = 0; mg < kMPerWave; ++mg) row_max[mg] = 0.0f;

        if (math_wave) {
            #pragma unroll
            for (int pb = 0; pb < kPairBands; ++pb) {
                const int gate_sf_col = band_n32(2 * pb) * 32 + panel * 8;
                const int up_sf_col   = band_n32(2 * pb + 1) * 32 + panel * 8;
                const F32x4 wsg0 = *reinterpret_cast<const F32x4*>(b_scale + gate_sf_col);
                const F32x4 wsg1 = *reinterpret_cast<const F32x4*>(b_scale + gate_sf_col + 4);
                const F32x4 wsu0 = *reinterpret_cast<const F32x4*>(b_scale + up_sf_col);
                const F32x4 wsu1 = *reinterpret_cast<const F32x4*>(b_scale + up_sf_col + 4);
                #pragma unroll
                for (int mg = 0; mg < kMPerWave; ++mg) {
                    const int global_row = static_cast<int>(m_base_rows) + mg * 16 + row;
                    if (global_row >= valid_rows) continue;
                    const float scale = a_scale[global_row * ScaleStride] * kWfp4a8Bf8Restore;
                    const F32x2 s2{scale, scale};

                    const F32x4 ag0 = acc[2 * pb][mg][0];
                    const F32x4 ag1 = acc[2 * pb][mg][1];
                    const F32x4 au0 = acc[2 * pb + 1][mg][0];
                    const F32x4 au1 = acc[2 * pb + 1][mg][1];

                    auto swiglu_pair_f32 = [&](float g_even, float g_odd, float u_even, float u_odd,
                                               F32x2 sg, F32x2 su) -> F32x2 {
                        const F32x2 gv = pk_mul_f32(pk_mul_f32(F32x2{g_even, g_odd}, s2), sg);
                        const F32x2 uv = pk_mul_f32(pk_mul_f32(F32x2{u_even, u_odd}, s2), su);
                        const S16x2 gb = cvt_pk_bf16_f32(gv[0], gv[1]);
                        const S16x2 ub = cvt_pk_bf16_f32(uv[0], uv[1]);
                        const float r0 = hcu::swiglu_nv(
                            from_bf16(static_cast<uint16_t>(gb[0])),
                            from_bf16(static_cast<uint16_t>(ub[0])), clamp, fast_math);
                        const float r1 = hcu::swiglu_nv(
                            from_bf16(static_cast<uint16_t>(gb[1])),
                            from_bf16(static_cast<uint16_t>(ub[1])), clamp, fast_math);
                        return F32x2{r0, r1};
                    };

                    const F32x2 o01 = swiglu_pair_f32(ag0[0], ag1[0], au0[0], au1[0],
                                                      F32x2{wsg0[0], wsg0[1]}, F32x2{wsu0[0], wsu0[1]});
                    const F32x2 o23 = swiglu_pair_f32(ag0[1], ag1[1], au0[1], au1[1],
                                                      F32x2{wsg0[2], wsg0[3]}, F32x2{wsu0[2], wsu0[3]});
                    const F32x2 o45 = swiglu_pair_f32(ag0[2], ag1[2], au0[2], au1[2],
                                                      F32x2{wsg1[0], wsg1[1]}, F32x2{wsu1[0], wsu1[1]});
                    const F32x2 o67 = swiglu_pair_f32(ag0[3], ag1[3], au0[3], au1[3],
                                                      F32x2{wsg1[2], wsg1[3]}, F32x2{wsu1[2], wsu1[3]});
                    // Overwrite dead Gate accumulator in place to hold the 8 FP32 SwiGLU outputs.
                    acc[2 * pb][mg][0] = F32x4{o01[0], o01[1], o23[0], o23[1]};
                    acc[2 * pb][mg][1] = F32x4{o45[0], o45[1], o67[0], o67[1]};

                    float lm = row_max[mg];
                    lm = fmaxf(lm, fabsf(o01[0])); lm = fmaxf(lm, fabsf(o01[1]));
                    lm = fmaxf(lm, fabsf(o23[0])); lm = fmaxf(lm, fabsf(o23[1]));
                    lm = fmaxf(lm, fabsf(o45[0])); lm = fmaxf(lm, fabsf(o45[1]));
                    lm = fmaxf(lm, fabsf(o67[0])); lm = fmaxf(lm, fabsf(o67[1]));
                    row_max[mg] = lm;
                }
            }
            // Reduce row_max across the 4 panel lanes (offset 16 and 32 in wave64).
            #pragma unroll
            for (int mg = 0; mg < kMPerWave; ++mg) {
                float lm = row_max[mg];
                lm = fmaxf(lm, __shfl_xor(lm, 16, hcu::kWarpSize));
                lm = fmaxf(lm, __shfl_xor(lm, 32, hcu::kWarpSize));
                if (panel == 0) {
                    const int global_row = static_cast<int>(m_base_rows) + mg * 16 + row;
                    smem_max[nw * BM + global_row] = lm;
                }
            }
        }
        tile_barrier();

        if (math_wave) {
            #pragma unroll
            for (int mg = 0; mg < kMPerWave; ++mg) {
                const int global_row = static_cast<int>(m_base_rows) + mg * 16 + row;
                if (global_row >= valid_rows) continue;
                float g_amax = 1.0e-10f;
                constexpr int kReduceWaves = (kNWaves < kActiveNWaves) ? kNWaves : kActiveNWaves;
                #pragma unroll
                for (int w = 0; w < kReduceWaves; ++w) {
                    g_amax = fmaxf(g_amax, smem_max[w * BM + global_row]);
                }
                const float g_scale = g_amax * (1.0f / 448.0f);
                const float inv_scale = 448.0f / g_amax;
                if (nw == 0 && panel == 0) {
                    l2_sf_out[global_row * sf_row_stride + g_col] = g_scale;
                }

                #pragma unroll
                for (int pb = 0; pb < kPairBands; ++pb) {
                    const F32x4 v0 = acc[2 * pb][mg][0];
                    const F32x4 v1 = acc[2 * pb][mg][1];
                    auto pack2 = [&](float f0, float f1, uint32_t prev, auto hi_tag) -> uint32_t {
                        const float c0 = fminf(fmaxf(f0 * inv_scale, -448.0f), 448.0f);
                        const float c1 = fminf(fmaxf(f1 * inv_scale, -448.0f), 448.0f);
                        constexpr bool kHi = decltype(hi_tag)::value;
#ifdef __HIP_DEVICE_COMPILE__
                        return __builtin_hcu_cvt_pk_fp8_f32(c0, c1, prev, kHi);
#else
                        const auto fp8 = __hip_cvt_float2_to_fp8x2(make_float2(c0, c1), __HIP_SATFINITE, __HIP_E4M3);
                        return prev | (static_cast<uint32_t>(__builtin_bit_cast(uint16_t, fp8)) << (kHi ? 16 : 0));
#endif
                    };
                    uint32_t out0 = pack2(v0[0], v0[1], 0u, std::false_type{});
                    out0 = pack2(v0[2], v0[3], out0, std::true_type{});
                    uint32_t out1 = pack2(v1[0], v1[1], 0u, std::false_type{});
                    out1 = pack2(v1[2], v1[3], out1, std::true_type{});

                    const uint32_t out_col = static_cast<uint32_t>(
                        (column_base >> 1) + pb * (kNWaves * 32) + nw * 32 + panel * 8);
                    const uint32_t c_idx = out_col >> 3;
                    const uint32_t dst_idx = BM >= 32
                        ? ((c_idx & ~7u) | ((c_idx & 1u) << 2) | ((c_idx >> 1) & 3u))
                        : c_idx;
                    *reinterpret_cast<uint2*>(l2_fp8_out + global_row * (eff_n >> 1) + (dst_idx << 3)) =
                        make_uint2(out0, out1);
                }
            }
        }
    } else if (math_wave) {
        // L2 down projection (lit=0 evenodd) + Direct PeerStore:
        // Writes 8 contiguous BF16s (16 B) directly to peer combine buffer with zero LDS roundtrip.
        #pragma unroll
        for (int band = 0; band < kBands; ++band) {
            const int col = band_n32(band) * 32 + panel * 8;
            const F32x4 ws0 = *reinterpret_cast<const F32x4*>(b_scale + col);
            const F32x4 ws1 = *reinterpret_cast<const F32x4*>(b_scale + col + 4);
            #pragma unroll
            for (int mg = 0; mg < kMPerWave; ++mg) {
                const int global_row = static_cast<int>(m_base_rows) + mg * 16 + row;
                if (global_row >= valid_rows) continue;
                const float scale = l2_ratios[global_row];
                const F32x2 s2{scale, scale};

                const F32x2 v01 = pk_mul_f32(
                    pk_mul_f32(F32x2{acc[band][mg][0][0], acc[band][mg][1][0]}, s2),
                    F32x2{ws0[0], ws0[1]});
                const F32x2 v23 = pk_mul_f32(
                    pk_mul_f32(F32x2{acc[band][mg][0][1], acc[band][mg][1][1]}, s2),
                    F32x2{ws0[2], ws0[3]});
                const F32x2 v45 = pk_mul_f32(
                    pk_mul_f32(F32x2{acc[band][mg][0][2], acc[band][mg][1][2]}, s2),
                    F32x2{ws1[0], ws1[1]});
                const F32x2 v67 = pk_mul_f32(
                    pk_mul_f32(F32x2{acc[band][mg][0][3], acc[band][mg][1][3]}, s2),
                    F32x2{ws1[2], ws1[3]});

                const S16x2 b01 = cvt_pk_bf16_f32(v01[0], v01[1]);
                const S16x2 b23 = cvt_pk_bf16_f32(v23[0], v23[1]);
                const S16x2 b45 = cvt_pk_bf16_f32(v45[0], v45[1]);
                const S16x2 b67 = cvt_pk_bf16_f32(v67[0], v67[1]);
                const Bf16x8 result{
                    static_cast<uint16_t>(b01[0]), static_cast<uint16_t>(b01[1]),
                    static_cast<uint16_t>(b23[0]), static_cast<uint16_t>(b23[1]),
                    static_cast<uint16_t>(b45[0]), static_cast<uint16_t>(b45[1]),
                    static_cast<uint16_t>(b67[0]), static_cast<uint16_t>(b67[1])};
                *reinterpret_cast<Bf16x8*>(peer_row_ptrs[global_row] + col) = result;
            }
        }
    }
    return true;
}

#endif  // defined(__gfx938__)

}  // namespace deep_gemm::mega::wfp4a8_decode
