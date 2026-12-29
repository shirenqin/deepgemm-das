// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT

// gfx938 K128 MLS (matrix_load_128x16_b8) + Ahead=2 4-bank B-prefetch GEMM core.
// Uses the exact same U1_OFFSET_BIN 5D weight layout as mls_gemm_core.cuh (zero repack).
// Supports M in {16, 32, 48, 64} and any runtime size_k % 256 == 0 (V4.1 & V4.2).

#pragma once

#include "mls_gemm_core.cuh"

namespace deep_gemm::mega::w4a8_mls {

struct B128 {
    Reg16 data[2][2];
};

template <int M>
__device__ __forceinline__ void prefetch_a128(
    const int8_t* a, int valid, int size_k, int w, unsigned dst)
{
    // Caller guarantees 16 * (M / 16 - 1) < valid <= M.
    if (M == 64 || w < M / 16) {
        const uint64_t addr = reinterpret_cast<uint64_t>(a + int64_t(w) * 16 * size_k);
        const int tail = max(0, 16 * (w + 1) - valid) << 8;
        const rsrc_t ar = {
            int32_t(__builtin_hcu_readfirstlane(uint32_t(addr))),
            int32_t(__builtin_hcu_readfirstlane(uint32_t((addr >> 32) & 0xffffull))),
            size_k,
            int32_t(__builtin_hcu_readfirstlane(uint32_t(tail)))
        };
        const unsigned dest = __builtin_hcu_readfirstlane((dst + unsigned(w) * 2048u) | 0x80000000u);
        asm volatile("s_nop 0\n\tmatrix_load_128x16_b8 %0, %1, moffset:0 t lds\n"
                     :: "s"(ar), "s"(dest) : "memory");
    }
}

__device__ __forceinline__ void prefetch_b128(
    B128& b, rsrc_t br, int lane, int lo, int hi)
{
    asm volatile(
        "buffer_load_dwordx4 %0, %4, %6, %7 offen\n\t"
        "buffer_load_dwordx4 %1, %4, %6, %8 offen\n\t"
        "buffer_load_dwordx4 %2, %5, %6, %7 offen\n\t"
        "buffer_load_dwordx4 %3, %5, %6, %8 offen\n"
        : "=&v"(b.data[0][0].d4), "=&v"(b.data[0][1].d4),
          "=&v"(b.data[1][0].d4), "=&v"(b.data[1][1].d4)
        : "v"(lane * 16), "v"(lane * 16 + 8192), "s"(br), "s"(lo), "s"(hi)
        : "memory");
}

template <int M>
__device__ __forceinline__ void consume128(
    unsigned src, const B128& b, vec4_int (&acc)[M / 16][4])
{
    constexpr int R = M / 16;
    constexpr int Panels = 2;
    set_m0_lds(src);
    unsigned mask;
    asm("s_mov_b32 %0, 0x0f0f0f0f" : "=s"(mask));
    Reg16 frag[Panels][R];
    static_for<Panels>([&](auto sub) {
        constexpr int i = decltype(sub)::value;
        static_for<R>([&](auto row) {
            constexpr int m = decltype(row)::value;
            ds_read_a_1<(m * Panels + i) * 1024>(frag[i][m]);
        });
    });
    static_for<Panels>([&](auto sub) {
        constexpr int i = decltype(sub)::value;
        auto& a = frag[i];
        Reg16 low[2];
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            #pragma unroll
            for (int t = 0; t < 4; ++t) {
                asm("v_and_b32 %0, %1, %2"
                    : "=v"(low[j].d4[t]) : "s"(mask), "v"(b.data[i][j].d4[t]));
            }
        }
        static_for<R>([&](auto row) {
            constexpr int m = decltype(row)::value;
            if constexpr (m == 0) {
                asm volatile("s_waitcnt lgkmcnt(%0)\n" :: "n"((Panels - 1 - i) * R) : "memory");
            }
            __builtin_hcu_sched_barrier(0);
            #pragma unroll
            for (int k = 0; k < 2; ++k) {
                #pragma unroll
                for (int j = 0; j < 2; ++j) {
                    acc[m][j * 2] = __builtin_hcu_mmac_i32_16x16x32_i8(
                        a[m].i8[k], b.data[i][j].i8[k], acc[m][j * 2]);
                    acc[m][j * 2 + 1] = __builtin_hcu_mmac_i32_16x16x32_i8(
                        a[m].i8[k], low[j].i8[k], acc[m][j * 2 + 1]);
                }
            }
        });
    });
}

// Ahead=2 rotates 4 physical B banks to keep 2 future K128 requests in flight.
// Requires 16384 B LDS when M==64 (2 * 64 * 128 B).
template <int M, int Ahead = 2>
__device__ __forceinline__ void mls_4wave_kloop128(
    const int8_t* a,
    const int8_t* b,
    int valid,
    int w,
    int lane,
    const int (&bands)[2],
    char* lds,
    vec4_int (&acc)[M / 16][4],
    int size_k)
{
    static_assert(M == 16 || M == 32 || M == 48 || M == 64);
    static_assert(Ahead == 1 || Ahead == 2);
    const int steps = int(__builtin_hcu_readfirstlane(uint32_t(size_k >> 7)));
    const unsigned base = __builtin_hcu_readfirstlane(unsigned(reinterpret_cast<uintptr_t>(lds)));
    const int lo = __builtin_hcu_readfirstlane(bands[0] * 1024);
    const int hi = __builtin_hcu_readfirstlane(bands[1] * 1024);
    const rsrc_t br = make_b_rsrc(uniform_ptr(b));
    a = uniform_ptr(a);
    size_k = int(__builtin_hcu_readfirstlane(uint32_t(size_k)));

    constexpr int banks = 2 * Ahead;
    B128 bank[banks];
    prefetch_a128<M>(a, valid, size_k, w, base);
    prefetch_b128(bank[0], br, lane, lo, hi);
    if constexpr (Ahead == 2) {
        if (steps > 1) prefetch_b128(bank[1], br, lane, lo + 16384, hi + 16384);
    }

    #pragma unroll
    for (int m = 0; m < M / 16; ++m)
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            acc[m][j] = {0, 0, 0, 0};

    #pragma unroll 1
    for (int block = 0; block < steps; block += banks) {
        static_for<banks>([&](auto slot) {
            constexpr int i = decltype(slot)::value;
            constexpr int ping = i % 2;
            const int stage = block + i;
            if (stage < steps) {
                auto& cur = bank[i];
                if constexpr (Ahead == 2) {
                    if (stage + 1 == steps) asm volatile("s_waitcnt vmcnt(0)\n" ::: "memory");
                }
                asm volatile("s_waitcnt vmcnt(%4)\n\ts_barrier\n"
                    : "+v"(cur.data[0][0].d4), "+v"(cur.data[0][1].d4),
                      "+v"(cur.data[1][0].d4), "+v"(cur.data[1][1].d4)
                    : "n"(4 * (Ahead - 1)) : "memory");
                if (stage + 1 < steps) {
                    prefetch_a128<M>(a + int64_t(stage + 1) * 128, valid, size_k, w,
                                     base + unsigned(1 - ping) * unsigned(M * 128));
                }
                if (stage + Ahead < steps) {
                    const int off = (stage + Ahead) * 16384;
                    prefetch_b128(bank[(i + Ahead) % banks], br, lane, lo + off, hi + off);
                }
                __builtin_hcu_sched_barrier(0);
                consume128<M>(base + unsigned(ping) * unsigned(M * 128), cur, acc);
                __builtin_hcu_sched_barrier(0);
            }
        });
    }
}

}  // namespace deep_gemm::mega::w4a8_mls

