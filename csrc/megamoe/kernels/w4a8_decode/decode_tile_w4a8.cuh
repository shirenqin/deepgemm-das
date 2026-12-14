#pragma once

#include "w4a8_arch_traits.cuh"

namespace deep_gemm::mega::w4a8_decode {

#if defined(__gfx936__) || defined(__gfx938__)
union ActFragment {
    I32x2 halves[2];
    I32x4 words;
};

// One K=128 x N=32 INT4 weight packet: 2 x 16 bytes per lane (half the size of INT8).
struct Int4WeightPacket {
    U32x4 stripes[2];  // stripes[0]: k in [0, 64), stripes[1]: k in [64, 128)
};

// Async DMA of BM x 128 INT8 activation tile into LDS (bank-swizzled layout).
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

#if defined(__gfx938__)
// Multi-wave MLS DMA of BM x 128 INT8 activation tile into LDS (m_ab=1, interleave=0).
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

#endif

// Two dwordx4 loads fetch one 2048-byte INT4 B packet (32 N columns x 128 K elements).
template <int N>
__device__ __forceinline__ void load_int4_weights(
    Int4WeightPacket& packet, const U32x4& weights, int stage, int n32, int lane) {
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

// Two aligned b128 reads supply the two K32 operands of one K64 stripe.
// panel selects the low/high 8 bytes. This matches MLS K=32*half+8*panel+j,
// while retaining the 16B XOR bank swizzle on both raw-LDS architectures.
template <int MPerWave, int TileBytes, int Slot, int Stripe>
__device__ __forceinline__ void read_activations_raw(
    uint32_t lds, int m_base, int row, int panel, int active_rows, ActFragment (&a)[MPerWave]) {
    #pragma unroll
    for (int mg = 0; mg < MPerWave; ++mg) {
        if (mg * 16 >= active_rows) continue;  // wave-uniform empty M slice
        const uint32_t base = lds + (m_base + mg * 16 + row) * kStepK;
        const uint32_t first = base + (((panel >> 1) + Stripe * 4) ^ (row & 7)) * 16;
        const uint32_t second = base + (((panel >> 1) + Stripe * 4 + 2) ^ (row & 7)) * 16;
        ActFragment lo, hi;
        read_activations<Slot * TileBytes>(first, second, lo, hi);
        // Explicit selects avoid dynamically indexing a private array, which
        // can force scratch allocation even for these two-register operands.
        a[mg].halves[0] = (panel & 1) ? lo.halves[1] : lo.halves[0];
        a[mg].halves[1] = (panel & 1) ? hi.halves[1] : hi.halves[0];
    }
}

template <int MPerWave>
__device__ __forceinline__ void accumulate_multi_m(
    I32x4 (&acc)[MPerWave][2], const ActFragment (&a)[MPerWave],
    const Int4WeightPacket& b, int stripe, int active_rows) {
    const U32x4 packed = b.stripes[stripe];
    #pragma unroll
    for (int pair = 0; pair < 2; ++pair) {
        const I32x2 b0 = unpack_int4x8_fast3(packed[pair * 2]);
        const I32x2 b1 = unpack_int4x8_fast3(packed[pair * 2 + 1]);
        #pragma unroll
        for (int mg = 0; mg < MPerWave; ++mg) {
            if (mg * 16 >= active_rows) continue;  // wave-uniform
            acc[mg][pair] = mmac(a[mg].halves[0], b0, acc[mg][pair]);
            acc[mg][pair] = mmac(a[mg].halves[1], b1, acc[mg][pair]);
        }
    }
}

// GateUp Columns counts BOTH projections; a 512-column tile produces one
// complete Q256 group. Smaller tiles write FP32 SwiGLU for last-producer Q256.
#pragma float_control(precise, on, push)
template <int BM, int N, int K, int Columns, bool GateUp, int Waves = 4>
__device__ __forceinline__ void w4a8_decode_tile(
    const char* matrix_a, const float* a_scale, const uint8_t* matrix_b,
    const float* b_scale, int column_base, int valid_rows, hip_bfloat16* scratch,
    float* staging, int8_t* q_output, float* q_scales,
    uint16_t* const* peer_row_ptrs, float clamp) {
    static_assert(BM == 16 || BM == 32 || BM == 48 || BM == 64);
    static_assert(Columns == 64 || Columns == 128 || Columns == 256 || Columns == 512);
    static_assert(Waves == 2 || Waves == 4 || Waves == 8);
    static_assert(K % 256 == 0 && N % Columns == 0);
    constexpr int TileBytes = BM * kStepK;
    constexpr int MGroups = BM / 16;
    // BM64: two four-wave M subgroups, each reusing B over two M slices.
    constexpr int MWaves = (BM == 64 && Waves == 8) ? 2 : 1;
    constexpr int NWaves = Waves / MWaves;
    constexpr int MPerWave = MGroups / MWaves;
    constexpr int BandColumns = NWaves * 32;
    constexpr int Bands = Columns / BandColumns;
    constexpr int Stages = K / kStepK;
    static_assert(MGroups % MWaves == 0 && MPerWave <= 3);
    static_assert(Columns % BandColumns == 0 && Bands > 0);
    static_assert(Waves >= MGroups, "One MLS producer wave per 16-row strip");
    static_assert(2 * TileBytes <= 32768);
    static_assert(!GateUp || Columns != 512 || Waves * BM * sizeof(float) <= 2 * TileBytes);
#if defined(__gfx938__)
    constexpr bool UseMlsA = BM >= 32;
#else
    constexpr bool UseMlsA = false;
#endif
    const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x / 64);
    const int lane = threadIdx.x % 64;
    const int row = lane & 15;
    const int panel = lane >> 4;
    const int mw = wave / NWaves;
    const int nw = wave % NWaves;
    const int m_base = mw * MPerWave * 16;
    const int active_rows = valid_rows - m_base;
    const bool math_wave = nw * 32 < Columns && active_rows > 0;
    auto column = [&](int band) { return column_base + band * BandColumns + nw * 32; };
    auto* shared = reinterpret_cast<int8_t*>(scratch);
    const uint32_t lds = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(shared));
    const auto lhs = make_buffer_resource(matrix_a, valid_rows * K);
    const auto rhs = make_buffer_resource(matrix_b, N * (K / 2));
#if defined(__gfx938__)
    const bool mls_active = UseMlsA && wave < MGroups && wave * 16 < valid_rows;
    const int mls_rows = mls_active ? min(16, valid_rows - wave * 16) : 16;
    const uint32_t mls_w3 = static_cast<uint32_t>(16 - mls_rows) << 8;
    const uint64_t mls_base = reinterpret_cast<uint64_t>(matrix_a) + static_cast<uint64_t>(wave * 16) * K;
    const uint32_t mls_slot[2] = {
        (lds + wave * 2048u) | 0x80000000u,
        (lds + TileBytes + wave * 2048u) | 0x80000000u};
#endif
    I32x4 acc[Bands][MPerWave][2]{};
    // Eliminated entirely in L1 instantiations; L2 keeps exact Q256 partials.
    F32x4 f32_acc[GateUp ? 1 : Bands][GateUp ? 1 : MPerWave][2]{};
    Int4WeightPacket weights[2][Bands];
#if defined(__gfx938__)
    if constexpr (UseMlsA)
        stage_activation_mls<BM, K, Waves>(mls_active, mls_base, mls_w3, mls_slot[0], 0);
    else
#endif
        stage_activation<BM, K, Waves>(shared, lhs, 0, wave, lane, valid_rows);
    if (math_wave) {
        #pragma unroll
        for (int band = 0; band < Bands; ++band) {
            load_int4_weights<N>(weights[0][band], rhs, 0, column(band) / 32, lane);
            load_int4_weights<N>(weights[1][band], rhs, 1, column(band) / 32, lane);
        }
    }
    wait_global();
    tile_barrier();

    auto execute_stage = [&](auto slot_tag, int stage) {
        constexpr int Slot = decltype(slot_tag)::value;
        if (stage + 1 < Stages) {
#if defined(__gfx938__)
            if constexpr (UseMlsA)
                stage_activation_mls<BM, K, Waves>(mls_active, mls_base, mls_w3, mls_slot[Slot ^ 1], stage + 1);
            else
#endif
                stage_activation<BM, K, Waves>(shared, lhs, stage + 1, wave, lane, valid_rows);
        }
        if (math_wave) {
            ActFragment a[MPerWave];
#if defined(__gfx938__)
            if constexpr (UseMlsA) {
                const uint32_t address = __builtin_amdgcn_readfirstlane((lds + Slot * TileBytes + m_base * kStepK) | 0x80000000u);
                read_activations_mls<MPerWave>(address, a);
            } else
#endif
                read_activations_raw<MPerWave, TileBytes, Slot, 0>(lds, m_base, row, panel, active_rows, a);
            #pragma unroll
            for (int band = 0; band < Bands; ++band)
                accumulate_multi_m<MPerWave>(acc[band], a, weights[Slot][band], 0, active_rows);
#if defined(__gfx938__)
            if constexpr (UseMlsA) {
                const uint32_t address = __builtin_amdgcn_readfirstlane((lds + Slot * TileBytes + m_base * kStepK + 1024) | 0x80000000u);
                read_activations_mls<MPerWave>(address, a);
            } else
#endif
                read_activations_raw<MPerWave, TileBytes, Slot, 1>(lds, m_base, row, panel, active_rows, a);
            #pragma unroll
            for (int band = 0; band < Bands; ++band)
                accumulate_multi_m<MPerWave>(acc[band], a, weights[Slot][band], 1, active_rows);

            if constexpr (!GateUp && Slot == 1) {
                #pragma unroll
                for (int mg = 0; mg < MPerWave; ++mg) {
                    if (mg * 16 >= active_rows) continue;  // wave-uniform empty M slice
                    const int r = m_base + mg * 16 + row;
                    const float sa = r < valid_rows ? a_scale[r * (K / 256) + stage / 2] : 0.0f;
                    #pragma unroll
                    for (int band = 0; band < Bands; ++band) {
                        #pragma unroll
                        for (int pair = 0; pair < 2; ++pair) {
                            #pragma unroll
                            for (int j = 0; j < 4; ++j)
                                f32_acc[band][mg][pair][j] += static_cast<float>(acc[band][mg][pair][j]) * sa;
                            acc[band][mg][pair] = I32x4{};
                        }
                    }
                }
            }
        }
        wait_global();
        if (math_wave && stage + 2 < Stages) {
            #pragma unroll
            for (int band = 0; band < Bands; ++band)
                load_int4_weights<N>(weights[Slot][band], rhs, stage + 2, column(band) / 32, lane);
        }
        tile_barrier();
    };
    #pragma unroll 1
    for (int stage = 0; stage < Stages; stage += 2) {
        execute_stage(std::integral_constant<int, 0>{}, stage);
        execute_stage(std::integral_constant<int, 1>{}, stage + 1);
    }

    if constexpr (GateUp) {
        F32x4 values[Bands][MPerWave];
        float row_amax[MPerWave]{};
        if (math_wave) {
            #pragma unroll
            for (int band = 0; band < Bands; ++band) {
                const int n = column(band);
                const F32x4 sg = *reinterpret_cast<const F32x4*>(b_scale + n + panel * 4);
                const F32x4 su = *reinterpret_cast<const F32x4*>(b_scale + n + 16 + panel * 4);
                #pragma unroll
                for (int mg = 0; mg < MPerWave; ++mg) {
                    if (mg * 16 >= active_rows) continue;  // wave-uniform empty M slice
                    const int r = m_base + mg * 16 + row;
                    const float sa = r < valid_rows ? a_scale[r] : 0.0f;
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float g = static_cast<float>(acc[band][mg][0][j]) * (sa * sg[j]);
                        const float u = static_cast<float>(acc[band][mg][1][j]) * (sa * su[j]);
                        values[band][mg][j] = swiglu(g, u, clamp);
                        row_amax[mg] = fmaxf(row_amax[mg], fabsf(values[band][mg][j]));
                    }
                    if constexpr (Columns < 512) {
                        if (r < valid_rows)
                            *reinterpret_cast<F32x4*>(staging + r * (N / 2) + n / 2 + panel * 4) = values[band][mg];
                    }
                }
            }
        }
        if constexpr (Columns == 512) {
            // Zero global staging: all 256 values remain FP32 in registers.
            // Reuse retired A LDS for one amax per wave per row (<=2048B).
            auto* maxima = reinterpret_cast<float*>(scratch);
            #pragma unroll
            for (int mg = 0; mg < MPerWave; ++mg) {
                if (mg * 16 >= active_rows) continue;
                float amax = row_amax[mg];
                amax = fmaxf(amax, __shfl_xor(amax, 16, 64));
                amax = fmaxf(amax, __shfl_xor(amax, 32, 64));
                if (panel == 0) maxima[wave * BM + m_base + mg * 16 + row] = amax;
            }
            tile_barrier();
            #pragma unroll
            for (int mg = 0; mg < MPerWave; ++mg) {
                if (mg * 16 >= active_rows) continue;  // wave-uniform empty M slice
                const int r = m_base + mg * 16 + row;
                float amax = 0.0f;
                #pragma unroll
                for (int w = 0; w < NWaves; ++w)
                    amax = fmaxf(amax, maxima[(mw * NWaves + w) * BM + r]);
                const float scale = fmaxf(amax, 1.0e-10f) / 127.0f;
                if (r < valid_rows) {
                    if (nw == 0 && panel == 0) q_scales[r * (N / 512) + column_base / 512] = scale;
                    #pragma unroll
                    for (int band = 0; band < Bands; ++band) {
                        const int c = column(band) / 2 + panel * 4;
                        *reinterpret_cast<uint32_t*>(q_output + r * (N / 2) + c) = pack_i8x4(values[band][mg], scale);
                    }
                }
            }
        }
    } else if (math_wave) {
        #pragma unroll
        for (int band = 0; band < Bands; ++band) {
            const int col = column(band) + panel * 8;
            const F32x4 sw0 = *reinterpret_cast<const F32x4*>(b_scale + col);
            const F32x4 sw1 = *reinterpret_cast<const F32x4*>(b_scale + col + 4);
            #pragma unroll
            for (int mg = 0; mg < MPerWave; ++mg) {
                if (mg * 16 >= active_rows) continue;  // wave-uniform empty M slice
                const int r = m_base + mg * 16 + row;
                if (r >= valid_rows) continue;
                U32x4 bits;
                bits[0] = pack_bf16(f32_acc[band][mg][0][0] * sw0[0], f32_acc[band][mg][0][1] * sw0[1]);
                bits[1] = pack_bf16(f32_acc[band][mg][0][2] * sw0[2], f32_acc[band][mg][0][3] * sw0[3]);
                bits[2] = pack_bf16(f32_acc[band][mg][1][0] * sw1[0], f32_acc[band][mg][1][1] * sw1[1]);
                bits[3] = pack_bf16(f32_acc[band][mg][1][2] * sw1[2], f32_acc[band][mg][1][3] * sw1[3]);
                const Bf16x8 result = __builtin_bit_cast(Bf16x8, bits);
                *reinterpret_cast<Bf16x8*>(peer_row_ptrs[r] + col) = result;
            }
        }
    }
}
#pragma float_control(pop)
#endif

}  // namespace deep_gemm::mega::w4a8_decode
