#pragma once

// Decode (small-token) phased WFP4A8 channelwise GEMM tile for HCU gfx938.
//
// Combines:
//   * FP4 E2M1 -> FP8 E4M3FN on-the-fly dequantization + FP8 MFMA
//     (__builtin_hcu_mmac_f32_16x16x32_fp8_fp8_lit_lts) referenced from
//     aiter-das (moe_wfp4a8_utils.h / gemm_nt_marlin_decode_wfp4a8);
//   * decode_phased/decode_tile.cuh persistent 16-row tile pipeline
//     (async LDS activation staging, double-buffered K=128 stages,
//      separated gate/up L1 SwiGLU epilogue, and BF16 L2 scratch output).
//
// Weight layout (7D fp4_pair32, produced by pack_fp4_weight_pair32):
//   [E, K/64, N/32, 4 (panel), 16 (row), 2 (pair), 8 (bytes = 16 FP4)]
// Each (k64, n32) tile is 1024 bytes = 64 lanes * 16 bytes (one dwordx4/lane):
//   word[0]: pair=0, k_half=0 (8 FP4)
//   word[1]: pair=0, k_half=1 (8 FP4)
//   word[2]: pair=1, k_half=0 (8 FP4)
//   word[3]: pair=1, k_half=1 (8 FP4)
// One K=128 stage (two k64 stripes) needs only 2 buffer_load_dwordx4 per band.
//
// For GateUp (L1) tiles the N axis keeps SEPARATED halves:
//   columns [0, N/2) = gate, columns [N/2, N) = up.

#include <type_traits>
#include "../activation_device.cuh"
#include "../params.h"
#include "wfp4a8_dequant.cuh"

namespace deep_gemm::mega::wfp4a8 {

#if defined(__gfx938__)

constexpr int kRows = 16;
constexpr int kStepK = 128;
constexpr int kActivationBytes = kRows * kStepK;

union ActFragment {
    I32x2 halves[2];
    I32x4 words;
};

// One K=128 x N=32 FP4 weight packet: 2 x 16 bytes per lane (half the size of FP8).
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
    asm volatile("s_barrier" ::: "memory");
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
    int8_t* shared, const U32x4& input, int stage, int wave, int lane, int valid_rows) {
    constexpr int kRowStrips = BM / 8;
    constexpr int kActivationBytes = BM * kStepK;
    asm volatile("" : "+s"(wave));
    const int row_group = lane >> 3;
    const int panel = ((lane & 7) ^ row_group) * 16;
    #pragma unroll
    for (int strip = wave; strip < kRowStrips; strip += Waves) {
        if (strip * 8 >= valid_rows) break;
        const int offset = (strip * 8 + row_group) * K + stage * kStepK + panel;
        auto* lds = shared + (stage % 2) * kActivationBytes + strip * 1024;
        __builtin_amdgcn_raw_buffer_load_lds(
            input, (__attribute__((address_space(3))) int*)lds, 16, offset, 0, 0, 0);
    }
}

// Multi-wave MLS DMA of BM x 128 FP8 activation tile into LDS (m_ab=1, interleave=0).
// Waves 0..(BM/16 - 1) each issue one matrix_load_128x16_b8 in parallel (2048 B / strip).
template <int BM, int K, int Waves>
__device__ __forceinline__ void stage_activation_mls(
    bool mls_active, uint64_t strip_base, uint32_t rsrc_w3, uint32_t lds_soff, int stage) {
#ifdef __HIP_DEVICE_COMPILE__
    if (mls_active) {
        const uint64_t addr = strip_base + static_cast<uint64_t>(stage) * kStepK;
        const I32x4 rsrc{
            static_cast<int>(__builtin_amdgcn_readfirstlane(static_cast<uint32_t>(addr))),
            static_cast<int>(__builtin_amdgcn_readfirstlane(static_cast<uint32_t>(addr >> 32))),
            static_cast<int>(K),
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
    }
#endif
}

// Two dwordx4 loads fetch one 2048-byte FP4 B packet (32 N columns x 128 K elements).
template <int N>
__device__ __forceinline__ void load_fp4_weights(
    Fp4WeightPacket& packet, const U32x4& weights, int stage, int n32, int lane) {
    constexpr int kN32Bytes = 4 * 16 * 2 * 8;  // 1024 bytes per (k64, n32)
    const int first = __builtin_amdgcn_readfirstlane((stage * 2 * (N / 32) + n32) * kN32Bytes);
    const int lane_offset = lane * 16;
    const int second = first + (N / 32) * kN32Bytes;
    asm volatile("buffer_load_dwordx4 %0, %1, %2, %3 offen offset:0"
                 : "=v"(packet.stripes[0])
                 : "v"(lane_offset), "s"(weights), "s"(first)
                 : "memory");
    asm volatile("buffer_load_dwordx4 %0, %1, %2, %3 offen offset:0"
                 : "=v"(packet.stripes[1])
                 : "v"(lane_offset), "s"(weights), "s"(second)
                 : "memory");
}

template <int Offset>
__device__ __forceinline__ void read_activations(
    uint32_t first_address, uint32_t second_address, ActFragment& first, ActFragment& second) {
    asm volatile("ds_read_b128 %0, %2 offset:%c4\n\t"
                 "ds_read_b128 %1, %3 offset:%c4\n\t"
                 "s_waitcnt lgkmcnt(0)"
                 : "=&v"(first.words), "=&v"(second.words)
                 : "v"(first_address), "v"(second_address), "n"(Offset)
                 : "memory");
}

// Dequantize one k64 stripe (pair=0 and pair=1) ONCE from FAST5 FP4 -> FP8 in registers
// and reuse across all MPerWave 16-row A fragments (2x fewer dequant VALUs for BM=32/64,
// 3x fewer for BM=48, and hides 16.4-cyc MMAC RAW latency across independent M accumulators).
template <int MPerWave>
__device__ __forceinline__ void accumulate_fp4_multi_m(
    F32x4 (&acc)[MPerWave][2], const ActFragment (&a)[MPerWave], const Fp4WeightPacket& b, int half) {
#ifdef __HIP_DEVICE_COMPILE__
    const U32x4 packed = b.stripes[half];
    // pair = 0 (Gate16 for L1 GUPAIR; cols [8*panel + 0..3] for L2)
    {
        const I32x2 b0 = fp4x8_to_fp8x8(packed[0]);
        const I32x2 b1 = fp4x8_to_fp8x8(packed[1]);
        #pragma unroll
        for (int mg = 0; mg < MPerWave; ++mg)
            acc[mg][0] = __builtin_hcu_mmac_f32_16x16x32_fp8_fp8(a[mg].halves[0], b0, acc[mg][0], true, false);
        #pragma unroll
        for (int mg = 0; mg < MPerWave; ++mg)
            acc[mg][0] = __builtin_hcu_mmac_f32_16x16x32_fp8_fp8(a[mg].halves[1], b1, acc[mg][0], true, false);
    }
    // pair = 1 (Up16 for L1 GUPAIR; cols [8*panel + 4..7] for L2)
    {
        const I32x2 b0 = fp4x8_to_fp8x8(packed[2]);
        const I32x2 b1 = fp4x8_to_fp8x8(packed[3]);
        #pragma unroll
        for (int mg = 0; mg < MPerWave; ++mg)
            acc[mg][1] = __builtin_hcu_mmac_f32_16x16x32_fp8_fp8(a[mg].halves[0], b0, acc[mg][1], true, false);
        #pragma unroll
        for (int mg = 0; mg < MPerWave; ++mg)
            acc[mg][1] = __builtin_hcu_mmac_f32_16x16x32_fp8_fp8(a[mg].halves[1], b1, acc[mg][1], true, false);
    }
#endif
}

__device__ __forceinline__ uint16_t bf16_bits(float value) {
    return __builtin_bit_cast(uint16_t, hip_bfloat16(value));
}

__device__ __forceinline__ float from_bf16(uint16_t value) {
    return __uint_as_float(static_cast<uint32_t>(value) << 16);
}

// Multi-tier workgroup tile of the WFP4A8 channelwise decode phased kernel.
//   BM          : rows per tile (16, 32, 48, 64)
//   N, K        : problem extents (N = 2*IH, K = H for L1; N = H, K = IH for L2)
//   Columns     : tile width in N (64, 128, 256)
//   GateUp      : true for L1 (GUPAIR + SwiGLU), false for L2 (Direct PeerStore)
//   Waves       : number of active waves (2, 4, 8)
//   ScaleStride : stride in floats between consecutive rows of a_scale
template <int BM, int N, int K, int Columns, bool GateUp, int Waves = 4, int ScaleStride = 1>
__device__ __forceinline__ void wfp4a8_decode_tile(
    const char* matrix_a,
    const float* a_scale,
    const uint8_t* matrix_b,
    const float* b_scale,
    int column_base,
    int valid_rows,
    hip_bfloat16* scratch,
    uint16_t* activation,
    uint16_t* const* peer_row_ptrs,
    float clamp,
    bool fast_math) {
    static_assert(BM == 16 || BM == 32 || BM == 48 || BM == 64);
    static_assert(Columns == 64 || Columns == 128 || Columns == 256);
    static_assert(Waves == 2 || Waves == 4 || Waves == 8);
    static_assert(K % (2 * kStepK) == 0);
    static_assert(N % Columns == 0);

    constexpr int kTileActBytes = BM * kStepK;
    constexpr int kMGroups      = BM / 16;
    constexpr int kMWaves       = (BM == 64 && Waves == 8) ? 2 : 1;
    constexpr int kNWaves       = Waves / kMWaves;
    constexpr int kMPerWave     = kMGroups / kMWaves;
    constexpr int stages        = K / kStepK;
    constexpr int band_columns  = kNWaves * 32;
    constexpr int bands         = Columns > band_columns ? Columns / band_columns : 1;
    constexpr bool kUseMlsA     = (BM >= 32);
    static_assert(kMGroups % kMWaves == 0);
    static_assert(Columns % 32 == 0);
    static_assert(!kUseMlsA || Waves >= kMGroups);

    const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x / hcu::kWarpSize);
    const int lane = threadIdx.x % hcu::kWarpSize;
    const int mw   = wave / kNWaves;
    const int nw   = wave % kNWaves;
    const uint32_t m_base_rows = static_cast<uint32_t>(mw * kMPerWave * 16);
    const bool math_wave = (nw < (Columns / 32)) && (static_cast<int>(m_base_rows) < valid_rows);
    const int row = lane & 15;
    const int panel = lane >> 4;
    const int raw_warp_col = nw * 32;

    auto weight_column = [&](int band) {
        return column_base + band * band_columns + raw_warp_col;
    };

    auto* shared = reinterpret_cast<int8_t*>(scratch);
    const auto lhs = make_buffer_resource(matrix_a, static_cast<uint32_t>(valid_rows * K));
    const auto rhs = make_buffer_resource(matrix_b, static_cast<uint32_t>(N * (K / 2)));
    const uint32_t lds = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(shared));
    const uint32_t a_first = lds + (m_base_rows + row) * kStepK + (panel ^ (row & 7)) * 16;
    const uint32_t a_second = lds + (m_base_rows + row) * kStepK + ((panel + 4) ^ (row & 7)) * 16;
    // BM=16 (kUseMlsA == false) reads two 8B halves per k64 via ds_read_b64 to match
    // the unified (k_panel=4, k_half=2, 8_elem) weight layout used by BM>=32 MLS+DS.
    const int p_hi = panel >> 1;
    const int sub_off = (panel & 1) * 8;
    const uint32_t a_h0_0 = lds + (m_base_rows + row) * kStepK + (p_hi ^ (row & 7)) * 16 + sub_off;
    const uint32_t a_h0_1 = lds + (m_base_rows + row) * kStepK + ((p_hi + 2) ^ (row & 7)) * 16 + sub_off;
    const uint32_t a_h1_0 = lds + (m_base_rows + row) * kStepK + ((p_hi + 4) ^ (row & 7)) * 16 + sub_off;
    const uint32_t a_h1_1 = lds + (m_base_rows + row) * kStepK + ((p_hi + 6) ^ (row & 7)) * 16 + sub_off;

    // Precomputed per-wave MLS descriptors for BM >= 32 (waves 0..kMGroups-1 load in parallel).
    const bool mls_active = kUseMlsA && (wave < kMGroups) && (wave * 16 < valid_rows);
    const int mls_strip_rows = mls_active ? min(16, valid_rows - wave * 16) : 16;
    const uint32_t mls_rsrc_w3 = static_cast<uint32_t>(16 - mls_strip_rows) << 8;
    const uint64_t mls_strip_base =
        reinterpret_cast<uint64_t>(matrix_a) + static_cast<uint64_t>(wave * 16) * K;
    const uint32_t mls_lds_slot[2] = {
        (lds + static_cast<uint32_t>(wave * 2048)) | 0x80000000u,
        (lds + static_cast<uint32_t>(kTileActBytes + wave * 2048)) | 0x80000000u};
    const uint32_t mls_read_h0[2] = {
        static_cast<uint32_t>(__builtin_amdgcn_readfirstlane((lds + m_base_rows * kStepK) | 0x80000000u)),
        static_cast<uint32_t>(__builtin_amdgcn_readfirstlane((lds + static_cast<uint32_t>(kTileActBytes) + m_base_rows * kStepK) | 0x80000000u))};
    const uint32_t mls_read_h1[2] = {
        static_cast<uint32_t>(__builtin_amdgcn_readfirstlane((lds + m_base_rows * kStepK + 1024u) | 0x80000000u)),
        static_cast<uint32_t>(__builtin_amdgcn_readfirstlane((lds + static_cast<uint32_t>(kTileActBytes) + m_base_rows * kStepK + 1024u) | 0x80000000u))};

    F32x4 acc[bands][kMPerWave][2]{};
    Fp4WeightPacket weights[2][bands];

    if constexpr (kUseMlsA) {
        stage_activation_mls<BM, K, Waves>(mls_active, mls_strip_base, mls_rsrc_w3, mls_lds_slot[0], 0);
    } else {
        stage_activation<BM, K, Waves>(shared, lhs, 0, wave, lane, valid_rows);
    }
    if (math_wave) {
        #pragma unroll
        for (int band = 0; band < bands; ++band) {
            load_fp4_weights<N>(weights[0][band], rhs, 0, weight_column(band) / 32, lane);
            load_fp4_weights<N>(weights[1][band], rhs, 1, weight_column(band) / 32, lane);
        }
    }
    wait_global();
    tile_barrier();

    auto execute_stage = [&](auto slot_tag, int stage) {
        constexpr int slot = decltype(slot_tag)::value;
        if (stage + 1 < stages) {
            if constexpr (kUseMlsA) {
                stage_activation_mls<BM, K, Waves>(
                    mls_active, mls_strip_base, mls_rsrc_w3, mls_lds_slot[slot ^ 1], stage + 1);
            } else {
                stage_activation<BM, K, Waves>(shared, lhs, stage + 1, wave, lane, valid_rows);
            }
        }
        if (math_wave) {
            // Half 0 (k in [0..64)): read all kMPerWave A fragments, dequant B once per band.
            ActFragment a_frag[kMPerWave];
            if constexpr (kUseMlsA) {
                read_activations_mls<kMPerWave>(mls_read_h0[slot], a_frag);
            } else {
                static_assert(kMPerWave == 1, "BM<32 path expects kMPerWave == 1");
                asm volatile("ds_read_b64 %0, %2 offset:%c4\n\t"
                             "ds_read_b64 %1, %3 offset:%c4\n\t"
                             "s_waitcnt lgkmcnt(0)"
                             : "=&v"(a_frag[0].halves[0]), "=&v"(a_frag[0].halves[1])
                             : "v"(a_h0_0), "v"(a_h0_1), "n"(slot * kTileActBytes)
                             : "memory");
            }
            #pragma unroll
            for (int band = 0; band < bands; ++band)
                accumulate_fp4_multi_m<kMPerWave>(acc[band], a_frag, weights[slot][band], 0);

            // Half 1 (k in [64..128)): read all kMPerWave A fragments, dequant B once per band.
            if constexpr (kUseMlsA) {
                read_activations_mls<kMPerWave>(mls_read_h1[slot], a_frag);
            } else {
                static_assert(kMPerWave == 1, "BM<32 path expects kMPerWave == 1");
                asm volatile("ds_read_b64 %0, %2 offset:%c4\n\t"
                             "ds_read_b64 %1, %3 offset:%c4\n\t"
                             "s_waitcnt lgkmcnt(0)"
                             : "=&v"(a_frag[0].halves[0]), "=&v"(a_frag[0].halves[1])
                             : "v"(a_h1_0), "v"(a_h1_1), "n"(slot * kTileActBytes)
                             : "memory");
            }
            #pragma unroll
            for (int band = 0; band < bands; ++band)
                accumulate_fp4_multi_m<kMPerWave>(acc[band], a_frag, weights[slot][band], 1);
        }
        wait_global();
        if (math_wave && stage + 2 < stages) {
            #pragma unroll
            for (int band = 0; band < bands; ++band)
                load_fp4_weights<N>(weights[slot][band], rhs, stage + 2, weight_column(band) / 32, lane);
        }
        tile_barrier();
    };

    #pragma unroll 1
    for (int stage = 0; stage < stages; stage += 2) {
        execute_stage(std::integral_constant<int, 0>{}, stage);
        execute_stage(std::integral_constant<int, 1>{}, stage + 1);
    }

    if (math_wave) {
        if constexpr (GateUp) {
            // GUPAIR + lit=1: every wave holds matching 4 consecutive Gate cols in acc[mg][band][0]
            // and 4 consecutive Up cols in acc[mg][band][1]. Zero LDS exchange, zero __syncthreads()!
            #pragma unroll
            for (int band = 0; band < bands; ++band) {
                const int n32_col = weight_column(band);
                const int gate_col = (n32_col >> 1) + panel * 4;
                const F32x4 ws_gate = *reinterpret_cast<const F32x4*>(b_scale + n32_col + panel * 4);
                const F32x4 ws_up   = *reinterpret_cast<const F32x4*>(b_scale + n32_col + 16 + panel * 4);
                #pragma unroll
                for (int mg = 0; mg < kMPerWave; ++mg) {
                    const int global_row = static_cast<int>(m_base_rows) + mg * 16 + row;
                    if (global_row >= valid_rows) continue;
                    const float scale = a_scale[global_row * ScaleStride];
                    const F32x2 s2{scale, scale};

                    const F32x2 g01 = pk_mul_f32(
                        pk_mul_f32(F32x2{acc[band][mg][0][0], acc[band][mg][0][1]}, s2),
                        F32x2{ws_gate[0], ws_gate[1]});
                    const F32x2 g23 = pk_mul_f32(
                        pk_mul_f32(F32x2{acc[band][mg][0][2], acc[band][mg][0][3]}, s2),
                        F32x2{ws_gate[2], ws_gate[3]});
                    const F32x2 u01 = pk_mul_f32(
                        pk_mul_f32(F32x2{acc[band][mg][1][0], acc[band][mg][1][1]}, s2),
                        F32x2{ws_up[0], ws_up[1]});
                    const F32x2 u23 = pk_mul_f32(
                        pk_mul_f32(F32x2{acc[band][mg][1][2], acc[band][mg][1][3]}, s2),
                        F32x2{ws_up[2], ws_up[3]});

                    const S16x2 gb01 = cvt_pk_bf16_f32(g01[0], g01[1]);
                    const S16x2 gb23 = cvt_pk_bf16_f32(g23[0], g23[1]);
                    const S16x2 ub01 = cvt_pk_bf16_f32(u01[0], u01[1]);
                    const S16x2 ub23 = cvt_pk_bf16_f32(u23[0], u23[1]);

                    const float r0 = hcu::swiglu_nv(
                        from_bf16(static_cast<uint16_t>(gb01[0])),
                        from_bf16(static_cast<uint16_t>(ub01[0])), clamp, fast_math);
                    const float r1 = hcu::swiglu_nv(
                        from_bf16(static_cast<uint16_t>(gb01[1])),
                        from_bf16(static_cast<uint16_t>(ub01[1])), clamp, fast_math);
                    const float r2 = hcu::swiglu_nv(
                        from_bf16(static_cast<uint16_t>(gb23[0])),
                        from_bf16(static_cast<uint16_t>(ub23[0])), clamp, fast_math);
                    const float r3 = hcu::swiglu_nv(
                        from_bf16(static_cast<uint16_t>(gb23[1])),
                        from_bf16(static_cast<uint16_t>(ub23[1])), clamp, fast_math);

                    const S16x2 o01 = cvt_pk_bf16_f32(r0, r1);
                    const S16x2 o23 = cvt_pk_bf16_f32(r2, r3);
                    const Bf16x4 out_val{
                        static_cast<uint16_t>(o01[0]), static_cast<uint16_t>(o01[1]),
                        static_cast<uint16_t>(o23[0]), static_cast<uint16_t>(o23[1])};
                    *reinterpret_cast<Bf16x4*>(activation + global_row * (N / 2) + gate_col) = out_val;
                }
            }
        } else {
            // L2 down projection (lit=1) + Direct PeerStore:
            // Writes 8 contiguous BF16s (16 B) directly to peer combine buffer with zero LDS roundtrip.
            #pragma unroll
            for (int band = 0; band < bands; ++band) {
                const int col = weight_column(band) + panel * 8;
                const F32x4 ws0 = *reinterpret_cast<const F32x4*>(b_scale + col);
                const F32x4 ws1 = *reinterpret_cast<const F32x4*>(b_scale + col + 4);
                #pragma unroll
                for (int mg = 0; mg < kMPerWave; ++mg) {
                    const int global_row = static_cast<int>(m_base_rows) + mg * 16 + row;
                    if (global_row >= valid_rows) continue;
                    const float scale = a_scale[global_row * ScaleStride];
                    const F32x2 s2{scale, scale};

                    const F32x2 v01 = pk_mul_f32(
                        pk_mul_f32(F32x2{acc[band][mg][0][0], acc[band][mg][0][1]}, s2),
                        F32x2{ws0[0], ws0[1]});
                    const F32x2 v23 = pk_mul_f32(
                        pk_mul_f32(F32x2{acc[band][mg][0][2], acc[band][mg][0][3]}, s2),
                        F32x2{ws0[2], ws0[3]});
                    const F32x2 v45 = pk_mul_f32(
                        pk_mul_f32(F32x2{acc[band][mg][1][0], acc[band][mg][1][1]}, s2),
                        F32x2{ws1[0], ws1[1]});
                    const F32x2 v67 = pk_mul_f32(
                        pk_mul_f32(F32x2{acc[band][mg][1][2], acc[band][mg][1][3]}, s2),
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
    }
}

#endif  // defined(__gfx938__)

}  // namespace deep_gemm::mega::wfp4a8
