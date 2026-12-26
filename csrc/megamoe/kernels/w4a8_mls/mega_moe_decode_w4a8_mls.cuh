// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT

#pragma once

// Generic gfx938 W4A8 MLS Decode MegaMoE kernels (zero-grid-sync hang_fix + CUDA Graph safe):
//   - Shares the EXACT SAME 5D U1_OFFSET_BIN Tile-Major weights as W4A8 MLS Prefill
//     (zero duplicate weight memory for both PD-separated and PD-colocated deployments).
//   - Full shape generality:
//       * ANY H >= 256 (H % 256 == 0), IH >= 256 (IH % 256 == 0)
//       * ANY topk in [1, 32], EP1-32 (num_ranks <= 32), epr <= 128, E <= 1024
//       * Dynamic T (including T=0 empty rank & tot_blks=0 empty dest rank)
//   - Two complementary high-occupancy engines selected by T*topk/epr:
//       1) w4a8_mls_decode_1w_kernel<kFastMath> (64t, 2 KiB LDS, <=96 VGPR, Occ<=32, 0 s_barrier):
//          1-wave BM=16 with 3-deep B prefetch + Direct BF16 P2P Combine (no Phase 4).
//          Optimal for small-batch PD-separated Decode (T*topk <= 10*epr).
//       2) w4a8_mls_decode_4w_kernel<kBf16Combine, kFastMath> (256t, 8 KiB LDS, Occ<=6):
//          4-wave adaptive BM=16/32/64 with 3-deep B prefetch.
//          - kBf16Combine=true : Direct BF16 P2P Combine (PD-separated larger T).
//          - kBf16Combine=false: INT8-Blk256 Combine (100% wire-compatible with Prefill for
//                                PD-colocated heterogeneous rank interop!).
//   - Device-managed 2-slot ring via loc->device_epoch -> 100% CUDA Graph Capture & Replay safe.

#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <cstdint>

#include "mls_gemm_core.cuh"
#include "buffer_layout_w4a8_mls.cuh"
#include "mega_moe_preprocess_w4a8_mls.cuh"
#include "mega_moe_kernel_w4a8_mls.cuh"

namespace deep_gemm::mega::w4a8_mls {

// Branchless scalar binary search over uint32_t pref[0..n] (n <= 1024).
// Returns largest lo in [0, n-1] such that pref[lo] <= key.
__device__ __forceinline__ uint32_t binsearch_etot_smem(
    const uint32_t* pref, uint32_t key, int n)
{
    int lo = 0, hi = n;
    #pragma unroll
    for (int step = 0; step < 10; ++step) {
        const int mid = (lo + hi) >> 1;
        if (ld_u32_smem(pref + mid) <= key) lo = mid;
        else                                hi = mid;
    }
    return static_cast<uint32_t>(__builtin_hcu_readfirstlane(uint32_t(lo)));
}

// Wave-uniform atomic fetch-add on lane 0 returning an SGPR (`=s`).
// Zero C++ divergent branches -> LLVM DivergenceAnalysis sees a 100% uniform SGPR,
// completely preventing AMDGPU StructurizeCFG divergent-loop miscompilation.
__device__ __forceinline__ uint32_t wave_atomic_add_u32(uint32_t* ptr, uint32_t inc) {
    const uint64_t saddr = to_scalar_addr(ptr);
    uint64_t saved_exec;
    const uint32_t v_off = 0u;
    const uint32_t v_inc = inc;
    uint32_t v_ret;
    uint32_t s_ret;
    asm volatile(
        "s_and_saveexec_b64 %0, 1\n\t"
        "global_atomic_add %1, %3, %4, %5 glc\n\t"
        "s_waitcnt vmcnt(0)\n\t"
        "v_readfirstlane_b32 %2, %1\n\t"
        "s_mov_b64 exec, %0\n"
        : "=&s"(saved_exec), "=&v"(v_ret), "=&s"(s_ret)
        : "v"(v_off), "v"(v_inc), "s"(saddr)
        : "scc", "memory");
    return s_ret;
}

// Wave-uniform global GLC load on lane 0 returning an SGPR (`=s`).
__device__ __forceinline__ uint32_t wave_load_glc_u32(const uint32_t* ptr) {
    const uint64_t saddr = to_scalar_addr(ptr);
    uint64_t saved_exec;
    const uint32_t v_off = 0u;
    uint32_t v_val;
    uint32_t s_val;
    asm volatile(
        "s_and_saveexec_b64 %0, 1\n\t"
        "global_load_dword %1, %3, %4 glc\n\t"
        "s_waitcnt vmcnt(0)\n\t"
        "v_readfirstlane_b32 %2, %1\n\t"
        "s_mov_b64 exec, %0\n"
        : "=&s"(saved_exec), "=&v"(v_val), "=&s"(s_val)
        : "v"(v_off), "s"(saddr)
        : "scc", "memory");
    return s_val;
}

// Wave-uniform spin until *ptr >= target (0 C++ divergent branches).
__device__ __forceinline__ void wave_spin_ge_u32(const uint32_t* ptr, uint32_t target) {
    const uint32_t tgt = __builtin_hcu_readfirstlane(target);
    while (wave_load_glc_u32(ptr) < tgt) {
        __builtin_amdgcn_s_sleep(1);
    }
}

// Wave-uniform global store of a 32-bit value on lane 0 (0 C++ divergent branches).
__device__ __forceinline__ void wave_store_glc_u32(uint32_t* ptr, uint32_t val) {
    const uint64_t saddr = to_scalar_addr(ptr);
    uint64_t saved_exec;
    uint32_t v_off = 0u;
    const uint32_t v_val = val;
    asm volatile(
        "s_and_saveexec_b64 %0, 1\n\t"
        "global_store_dword %1, %2, %3 glc\n\t"
        "s_waitcnt vmcnt(0)\n\t"
        "s_mov_b64 exec, %0\n"
        : "=&s"(saved_exec)
        : "v"(v_off), "v"(v_val), "s"(saddr)
        : "scc", "memory");
}

// ============================================================================
// 1-wave (64t) BM=16 U1_OFFSET_BIN K-loop: ZERO s_barrier, 3-deep B prefetch
//   Supports arbitrary [stage_begin, stage_end) slices for Dynamic Split-K=2!
// ============================================================================
__device__ __forceinline__ void mls_1wave_bm16_kloop_ob_p3_slice(
    const int8_t* __restrict__ matA,
    const int8_t* __restrict__ matB_tile,
    int32_t valid_m,
    int lane_id,
    int band0,
    int band1,
    char* smem_a,
    vec4_int (&acc)[1][4],
    int size_k,
    int stage_begin,
    int stage_end)
{
    constexpr int STAGE_BYTES = 16 * 64;
    const int s_beg = int(__builtin_hcu_readfirstlane(uint32_t(stage_begin)));
    const int n_st  = int(__builtin_hcu_readfirstlane(uint32_t(stage_end - stage_begin)));
    matA = uniform_ptr(matA);
    matB_tile = uniform_ptr(matB_tile);
    valid_m = int32_t(__builtin_hcu_readfirstlane(uint32_t(valid_m)));

    const uint32_t lds_base = __builtin_hcu_readfirstlane(
        uint32_t(reinterpret_cast<uintptr_t>(smem_a)));
    uint32_t mask_lo;
    asm("s_mov_b32 %0, 0x0f0f0f0f" : "=s"(mask_lo));
    const uint32_t b_lane = uint32_t(lane_id) * 16u;
    const rsrc_t br = make_b_rsrc(matB_tile);

    int nm_filter = 16 - valid_m;
    if (nm_filter < 0) nm_filter = 0;
    if (nm_filter > 15) nm_filter = 15;
    const uint64_t a_wave_base = reinterpret_cast<uint64_t>(matA) + uint64_t(s_beg) * 64ull;
    const uint32_t a_ctrl_s = __builtin_hcu_readfirstlane(uint32_t(nm_filter) << 8);

    constexpr uint32_t k64_b_step = 8u * 1024u;
    const uint32_t b_base_off = __builtin_hcu_readfirstlane(uint32_t(s_beg) * k64_b_step);
    const uint32_t boff0 = __builtin_hcu_readfirstlane(b_base_off + uint32_t(band0) * 1024u);
    const uint32_t boff1 = __builtin_hcu_readfirstlane(b_base_off + uint32_t(band1) * 1024u);

    auto load_a = [&](int stage) {
        const uint64_t addr = a_wave_base + uint64_t(stage) * 64ull;
        const rsrc_t ar = {
            int32_t(__builtin_hcu_readfirstlane(uint32_t(addr))),
            int32_t(__builtin_hcu_readfirstlane(uint32_t((addr >> 32) & 0xffffull))),
            size_k, int32_t(a_ctrl_s)
        };
        const uint32_t dst = lds_base + uint32_t(stage & 1) * uint32_t(STAGE_BYTES);
        mls_64x16_b8_t(ar, dst);
    };

    Reg16 b_ring[3][2];
    Reg16 b_n1[2];
    auto load_b = [&](int stage, Reg16 (&dst)[2]) {
        const uint32_t k_off = __builtin_hcu_readfirstlane(uint32_t(stage) * k64_b_step);
        const uint32_t s0 = __builtin_hcu_readfirstlane(k_off + boff0);
        const uint32_t s1 = __builtin_hcu_readfirstlane(k_off + boff1);
        asm volatile("buffer_load_dwordx4 %0, %1, %2, %3 offen offset:0\n"
                     : "=&v"(dst[0].d4) : "v"(b_lane), "s"(br), "s"(s0) : "memory");
        asm volatile("buffer_load_dwordx4 %0, %1, %2, %3 offen offset:0\n"
                     : "=&v"(dst[1].d4) : "v"(b_lane), "s"(br), "s"(s1) : "memory");
    };

    #pragma unroll
    for (int n = 0; n < 4; ++n) acc[0][n] = {0, 0, 0, 0};

    // n_st >= 4 guaranteed (full size_k >= 256, Split-K=2 only when size_k >= 512)
    load_a(0); load_b(0, b_ring[0]);
    load_a(1); load_b(1, b_ring[1]);
    load_b(2, b_ring[2]);
    __builtin_hcu_sched_barrier(0);

    Reg16 a_reg;
    auto do_stage = [&](int s, Reg16 (&cur_b)[2]) {
        if (s + 2 < n_st)      asm volatile("s_waitcnt vmcnt(5)\n" ::: "memory");
        else if (s + 1 < n_st) asm volatile("s_waitcnt vmcnt(3)\n" ::: "memory");
        else                   asm volatile("s_waitcnt vmcnt(0)\n" ::: "memory");
        __builtin_hcu_sched_barrier(0);

        set_m0_lds(__builtin_hcu_readfirstlane(lds_base + uint32_t(s & 1) * uint32_t(STAGE_BYTES)));
        ds_read_a_1<0>(a_reg);

        #pragma unroll
        for (int b = 0; b < 2; ++b) {
            #pragma unroll
            for (int w = 0; w < 4; ++w) {
                uint32_t v;
                asm("v_and_b32 %0, %1, %2" : "=v"(v) : "s"(mask_lo), "v"(cur_b[b].d4[w]));
                b_n1[b].d4[w] = int32_t(v);
            }
        }
        asm volatile("s_waitcnt lgkmcnt(0)\n" ::: "memory");
        __builtin_hcu_sched_barrier(0);

        if (s + 2 < n_st) load_a(s + 2);
        __builtin_hcu_sched_barrier(0);

        #pragma unroll
        for (int b = 0; b < 2; ++b) {
            acc[0][b * 2 + 0] = __builtin_hcu_mmac_i32_16x16x32_i8(a_reg.i8[0], cur_b[b].i8[0], acc[0][b * 2 + 0]);
            acc[0][b * 2 + 1] = __builtin_hcu_mmac_i32_16x16x32_i8(a_reg.i8[0], b_n1[b].i8[0],  acc[0][b * 2 + 1]);
            acc[0][b * 2 + 0] = __builtin_hcu_mmac_i32_16x16x32_i8(a_reg.i8[1], cur_b[b].i8[1], acc[0][b * 2 + 0]);
            acc[0][b * 2 + 1] = __builtin_hcu_mmac_i32_16x16x32_i8(a_reg.i8[1], b_n1[b].i8[1],  acc[0][b * 2 + 1]);
        }
        __builtin_hcu_sched_barrier(0);
        if (s + 3 < n_st) load_b(s + 3, cur_b);
        __builtin_hcu_sched_barrier(0);
    };

    #pragma unroll 1
    for (int s = 0; s < n_st; s += 3) {
        do_stage(s, b_ring[0]);
        if (s + 1 < n_st) do_stage(s + 1, b_ring[1]);
        if (s + 2 < n_st) do_stage(s + 2, b_ring[2]);
    }
}

// ============================================================================
// 4-wave (256t) BM=16/32/64 U1_OFFSET_BIN K-loop: 3-deep B prefetch, <=8 KiB LDS
// ============================================================================
template <int BM>
__device__ __forceinline__ void mls_4wave_kloop_ob_p3(
    const int8_t* __restrict__ matA,
    const int8_t* __restrict__ matB_tile,
    int32_t valid_m,
    int warp_id,
    int lane_id,
    const int (&band_n32)[2],
    char* smem_a,
    vec4_int (&acc)[BM / 16][4],
    int size_k)
{
    static_assert(BM == 16 || BM == 32 || BM == 64, "Decode4W supports BM in {16, 32, 64}");
    constexpr int M_TILES = BM / 16;
    constexpr int STAGE_BYTES = BM * 64;
    constexpr int LOAD_ROWS = 16;
    constexpr int LOAD_WAVES = BM / 16;

    const int num_stages = int(__builtin_hcu_readfirstlane(uint32_t(size_k >> 6)));
    matA = uniform_ptr(matA);
    matB_tile = uniform_ptr(matB_tile);
    valid_m = int32_t(__builtin_hcu_readfirstlane(uint32_t(valid_m)));

    const uint32_t lds_base = __builtin_hcu_readfirstlane(
        uint32_t(reinterpret_cast<uintptr_t>(smem_a)));
    uint32_t mask_lo;
    asm("s_mov_b32 %0, 0x0f0f0f0f" : "=s"(mask_lo));
    const uint32_t b_lane = uint32_t(lane_id) * 16u;
    const rsrc_t br = make_b_rsrc(matB_tile);

    const int my_row0 = warp_id * LOAD_ROWS;
    int nm_filter = LOAD_ROWS - (valid_m - my_row0);
    if (nm_filter < 0) nm_filter = 0;
    const bool is_loader = (warp_id < LOAD_WAVES) && (nm_filter < LOAD_ROWS);
    const int safe_row0 = is_loader ? my_row0 : 0;
    const uint64_t a_wave_base = reinterpret_cast<uint64_t>(matA + int64_t(safe_row0) * size_k);
    const uint32_t a_ctrl_s = __builtin_hcu_readfirstlane(uint32_t(is_loader ? nm_filter : 0) << 8);
    const uint32_t a_lds_wave = __builtin_hcu_readfirstlane(
        lds_base + uint32_t(warp_id) * uint32_t(LOAD_ROWS * 64));

    constexpr uint32_t k64_b_step = 8u * 1024u;
    const uint32_t boff0 = __builtin_hcu_readfirstlane(uint32_t(band_n32[0]) * 1024u);
    const uint32_t boff1 = __builtin_hcu_readfirstlane(uint32_t(band_n32[1]) * 1024u);

    auto load_a = [&](int stage) {
        if (is_loader) {
            const uint64_t addr = a_wave_base + uint64_t(stage) * 64ull;
            const rsrc_t ar = {
                int32_t(__builtin_hcu_readfirstlane(uint32_t(addr))),
                int32_t(__builtin_hcu_readfirstlane(uint32_t((addr >> 32) & 0xffffull))),
                size_k, int32_t(a_ctrl_s)
            };
            const uint32_t dst = a_lds_wave + uint32_t(stage & 1) * uint32_t(STAGE_BYTES);
            mls_64x16_b8_t(ar, dst);
        }
    };

    Reg16 b_ring[3][2];
    Reg16 b_n1[2];
    auto load_b = [&](int stage, Reg16 (&dst)[2]) {
        const uint32_t k_off = __builtin_hcu_readfirstlane(uint32_t(stage) * k64_b_step);
        const uint32_t s0 = __builtin_hcu_readfirstlane(k_off + boff0);
        const uint32_t s1 = __builtin_hcu_readfirstlane(k_off + boff1);
        asm volatile("buffer_load_dwordx4 %0, %1, %2, %3 offen offset:0\n"
                     : "=&v"(dst[0].d4) : "v"(b_lane), "s"(br), "s"(s0) : "memory");
        asm volatile("buffer_load_dwordx4 %0, %1, %2, %3 offen offset:0\n"
                     : "=&v"(dst[1].d4) : "v"(b_lane), "s"(br), "s"(s1) : "memory");
    };

    #pragma unroll
    for (int mi = 0; mi < M_TILES; ++mi)
        #pragma unroll
        for (int n = 0; n < 4; ++n) acc[mi][n] = {0, 0, 0, 0};

    load_a(0); load_b(0, b_ring[0]);
    load_a(1); load_b(1, b_ring[1]);
    load_b(2, b_ring[2]);
    __builtin_hcu_sched_barrier(0);

    Reg16 a_ring[3];
    auto do_stage = [&](int s, Reg16 (&cur_b)[2]) {
        if (s + 2 < num_stages)      asm volatile("s_waitcnt vmcnt(4)\n\ts_barrier\n" ::: "memory");
        else if (s + 1 < num_stages) asm volatile("s_waitcnt vmcnt(2)\n\ts_barrier\n" ::: "memory");
        else                         asm volatile("s_waitcnt vmcnt(0)\n\ts_barrier\n" ::: "memory");
        __builtin_hcu_sched_barrier(0);

        set_m0_lds(__builtin_hcu_readfirstlane(lds_base + uint32_t(s & 1) * uint32_t(STAGE_BYTES)));
        ds_read_a_1<0 * 1024>(a_ring[0]);
        if constexpr (M_TILES > 1) ds_read_a_1<1 * 1024>(a_ring[1]);

        #pragma unroll
        for (int b = 0; b < 2; ++b) {
            #pragma unroll
            for (int w = 0; w < 4; ++w) {
                uint32_t v;
                asm("v_and_b32 %0, %1, %2" : "=v"(v) : "s"(mask_lo), "v"(cur_b[b].d4[w]));
                b_n1[b].d4[w] = int32_t(v);
            }
        }

        static_for<M_TILES>([&](auto ic) {
            constexpr int mi = decltype(ic)::value;
            if constexpr (mi < M_TILES - 1) asm volatile("s_waitcnt lgkmcnt(1)\n" ::: "memory");
            else                            asm volatile("s_waitcnt lgkmcnt(0)\n" ::: "memory");
            __builtin_hcu_sched_barrier(0);
            const Reg16& cur_a = a_ring[mi % 3];
            #pragma unroll
            for (int b = 0; b < 2; ++b) {
                acc[mi][b * 2 + 0] = __builtin_hcu_mmac_i32_16x16x32_i8(cur_a.i8[0], cur_b[b].i8[0], acc[mi][b * 2 + 0]);
                acc[mi][b * 2 + 1] = __builtin_hcu_mmac_i32_16x16x32_i8(cur_a.i8[0], b_n1[b].i8[0],  acc[mi][b * 2 + 1]);
            }
            if constexpr (mi + 2 < M_TILES) {
                ds_read_a_1<(mi + 2) * 1024>(a_ring[(mi + 2) % 3]);
            }
            #pragma unroll
            for (int b = 0; b < 2; ++b) {
                acc[mi][b * 2 + 0] = __builtin_hcu_mmac_i32_16x16x32_i8(cur_a.i8[1], cur_b[b].i8[1], acc[mi][b * 2 + 0]);
                acc[mi][b * 2 + 1] = __builtin_hcu_mmac_i32_16x16x32_i8(cur_a.i8[1], b_n1[b].i8[1],  acc[mi][b * 2 + 1]);
            }
        });

        if (s + 2 < num_stages) {
            asm volatile("s_barrier\n" ::: "memory");
            load_a(s + 2);
        }
        if (s + 3 < num_stages) {
            load_b(s + 3, cur_b);
        }
        __builtin_hcu_sched_barrier(0);
    };

    #pragma unroll 1
    for (int s = 0; s < num_stages; s += 3) {
        do_stage(s, b_ring[0]);
        if (s + 1 < num_stages) do_stage(s + 1, b_ring[1]);
        if (s + 2 < num_stages) do_stage(s + 2, b_ring[2]);
    }
}

// ============================================================================
// Single-CTA Fused Phase 0 + 1A + 1B + rank_barrier(0) + Transposed Pull Table
//   - Zero LDS usage; works identically for Threads=64 (Decode1W) and 256 (Decode4W)
//   - 100% wire-compatible with Prefill w4a8_mls_fused_kernel
// ============================================================================
template <int Threads>
__device__ __forceinline__ void decode_setup_phase01(
    const MlsFusedParams& P,
    LocalWorkHeader* loc,
    uint64_t ep,
    uint8_t* const* peers_u,
    uint8_t* const* peers_c,
    const uint8_t* my_c,
    HangFixMailbox* my_mb,
    int tid,
    int lane_id,
    char* smem_a = nullptr)
{
    const int rank = P.rank;
    const int num_ranks = P.num_ranks;
    const int epr = P.epr;
    const int T = P.T;
    const int H = P.H;
    const int IH = P.IH;
    const int topk = P.topk;
    const int active_etot = num_ranks * epr;
    uint8_t* my_u = peers_u[rank];
    const int64_t* in_topk_idx = reinterpret_cast<const int64_t*>(my_u + P.u_off.off_in_topk_idx);
    // D-A2: when fused, topk_idx is read directly from the host tensor (no leader staging);
    // the active slot's copy is still written by the quantizer CTAs for downstream phases.
    const bool     ti_from_prep = (P.prep_inline != 0);
    const bool     ti_i64       = (P.prep_flags & 1) != 0;
    const int64_t* prep_ti64    = reinterpret_cast<const int64_t*>(P.prep_topk_idx);
    const int32_t* prep_ti32    = reinterpret_cast<const int32_t*>(P.prep_topk_idx);
    uint32_t* my_send_packed   = reinterpret_cast<uint32_t*>(my_u + P.u_off.off_send_packed);

    if (tid == 0) {
        loc->phase_args[0]  = reinterpret_cast<uint64_t>(P.w13_ob_tmaj);
        loc->phase_args[1]  = reinterpret_cast<uint64_t>(P.w13s_tmaj);
        loc->phase_args[2]  = reinterpret_cast<uint64_t>(P.w2_ob_tmaj);
        loc->phase_args[3]  = reinterpret_cast<uint64_t>(P.w2s_ob);
        loc->phase_args[4]  = reinterpret_cast<uint64_t>(peers_u);
        loc->phase_args[5]  = reinterpret_cast<uint64_t>(peers_c);
        loc->phase_args[6]  = reinterpret_cast<uint64_t>(my_c);
        loc->phase_args[7]  = reinterpret_cast<uint64_t>(my_u + P.u_off.off_in_topk_w);
        loc->phase_args[8]  = reinterpret_cast<uint64_t>(P.out_y);
        loc->phase_args[9]  = uint64_t(uint32_t(rank)) | (uint64_t(uint32_t(num_ranks)) << 32);
        loc->phase_args[10] = uint64_t(uint32_t(T)) | (uint64_t(__float_as_uint(P.clamp_val)) << 32);
        loc->phase_args[11] = reinterpret_cast<uint64_t>(my_mb);
        loc->phase_args[12] = ep;
        loc->phase_args[13] = uint64_t(uint32_t(epr)) | (uint64_t(uint32_t(topk)) << 32);
        loc->phase_args[14] = P.comb_sc_off;
        loc->phase_args[15] = uint64_t(uint32_t(H)) | (uint64_t(uint32_t(IH)) << 32);
        loc->phase_args[16] = P.div_l1_pk;
        loc->phase_args[17] = P.div_l2_pk;
        loc->phase_args[18] = P.div_topk_pk;
        loc->phase_args[19] = P.div_l1w_pk;
        loc->phase_args[20] = P.div_l2w_pk;
        loc->phase_args[21] = P.div_nr_pk;
    }

    // Phase 0: Histogram topk_idx directly into L2-cached loc->send_cnt (already zeroed by prepare)
    const uint32_t tot_pairs = uint32_t(T) * uint32_t(topk);
    for (uint32_t p = uint32_t(tid); p < tot_pairs; p += uint32_t(Threads)) {
        const int64_t e64 = ti_from_prep ? (ti_i64 ? prep_ti64[p] : int64_t(prep_ti32[p]))
                                         : in_topk_idx[p];
        if (e64 >= 0 && e64 < active_etot) {
            atomicAdd(&loc->send_cnt[int(e64)], 1u);
        }
    }
    asm volatile("s_waitcnt vmcnt(0)\n" ::: "memory");
    if constexpr (Threads > 64) __syncthreads();
    asm volatile("buffer_wbinvl1_vol\n" ::: "memory");

    if (tid == 0) mls_prof_ts(P.prof_buf, 12);   // prof: end of Phase 0 histogram
    // Phase 1A: Wave 0 computes exclusive prefix sum over L2-cached send_cnt;
    // then ALL Threads (4 waves in Decode4W, 1 wave in Decode1W) push peer_rcnt/peer_roff in parallel!
    if (tid < 64) {
        uint32_t running_tot = 0u;
        for (int base = 0; base < active_etot; base += 64) {
            const int idx = base + lane_id;
            const uint32_t c = (idx < active_etot) ? loc->send_cnt[idx] : 0u;
            uint32_t inc = c;
            #pragma unroll
            for (int d = 1; d < 64; d <<= 1) {
                const uint32_t p = __shfl_up(inc, d, 64);
                if (lane_id >= d) inc += p;
            }
            const uint32_t exc = running_tot + inc - c;
            if (idx < active_etot) loc->send_cur[idx] = exc;
            running_tot += __shfl(inc, 63, 64);
        }
        asm volatile("s_waitcnt vmcnt(0)\n" ::: "memory");
    }
    if constexpr (Threads > 64) {
        __syncthreads();
        asm volatile("buffer_wbinvl1_vol\n" ::: "memory");
    }
    {
        const FastDivU32 div_epr = FastDivU32::make(uint32_t(epr));
        for (int idx = tid; idx < active_etot; idx += Threads) {
            const uint32_t c = loc->send_cnt[idx];
            const int dst_r = int(div_epr.div(uint32_t(idx)));
            const int le = idx - dst_r * epr;
            uint32_t* peer_rcnt = reinterpret_cast<uint32_t*>(peers_u[dst_r] + P.u_off.off_recv_cnt);
            peer_rcnt[rank * epr + le] = c;
            if (c > 0u) {
                uint32_t* peer_roff = reinterpret_cast<uint32_t*>(peers_u[dst_r] + P.u_off.off_recv_src_off);
                peer_roff[rank * epr + le] = loc->send_cur[idx];
            }
        }
        asm volatile("s_waitcnt vmcnt(0)\n" ::: "memory");
    }
    __threadfence();
    if constexpr (Threads > 64) __syncthreads();

    if (tid == 0) mls_prof_ts(P.prof_buf, 13);   // prof: end of Phase 1A (prefix + peer publish)
    // Phase 1B: Scatter my_send_packed using loc->send_cur
    const FastDivU32 div_topk = FastDivU32::unpack_u64(P.div_topk_pk);
    for (uint32_t p = uint32_t(tid); p < tot_pairs; p += uint32_t(Threads)) {
        const uint32_t tok = div_topk.div(p);
        const uint32_t k   = p - tok * uint32_t(topk);
        const int64_t e64  = ti_from_prep ? (ti_i64 ? prep_ti64[p] : int64_t(prep_ti32[p]))
                                          : in_topk_idx[p];
        if (e64 >= 0 && e64 < active_etot) {
            const uint32_t pos = atomicAdd(&loc->send_cur[int(e64)], 1u);
            my_send_packed[pos] = (uint32_t(rank) << kMetaRankShift) | (tok << kMetaTokShift) | k;
        }
    }
    asm volatile("s_waitcnt vmcnt(0)\n" ::: "memory");
    if constexpr (Threads > 64) __syncthreads();

    if (tid == 0) mls_prof_ts(P.prof_buf, 14);   // prof: end of Phase 1B scatter
    if (P.prep_inline) {
        // Partial-CU-safe dynamic row-stealing D-A2: non-0 CTAs grab rows from prep_arrive
        // at t=0 in parallel with setup; sm_idx==0 steals any remaining rows itself before
        // Barrier(0) so prep_quant_done is guaranteed to reach T even under 1-CTA overlap.
        if constexpr (Threads == 256) {
            if (smem_a != nullptr && T > 0) {
                const uint32_t qslot = uint32_t((ep - 1ull) & 1ull);
                uint8_t* slot_base = reinterpret_cast<uint8_t*>(ld_u64_smem(&loc->slot_my_u[qslot]));
                int8_t*   out_i8   = reinterpret_cast<int8_t*>(slot_base + P.u_off.off_in_i8);
                uint64_t* out_sfr  = reinterpret_cast<uint64_t*>(slot_base + P.u_off.off_in_sfrsum);
                float*    out_sc   = reinterpret_cast<float*>(slot_base + P.u_off.off_in_sf);
                int64_t*  out_ti   = reinterpret_cast<int64_t*>(slot_base + P.u_off.off_in_topk_idx);
                float*    out_tw   = reinterpret_cast<float*>(slot_base + P.u_off.off_in_topk_w);
                float (&sm_wmax)[4] = *reinterpret_cast<float (*)[4]>(smem_a);
                int32_t (&sm_wsum)[4] = *reinterpret_cast<int32_t (*)[4]>(smem_a + 16);
                float&    sm_rscale = *reinterpret_cast<float*>(smem_a + 32);
                uint32_t* sm_row = reinterpret_cast<uint32_t*>(smem_a + 48);
                const bool i64 = (P.prep_flags & 1) != 0;
                const bool wbf = (P.prep_flags & 2) != 0;
                uint32_t rows_done = 0u;
                while (true) {
                    if (tid == 0) sm_row[0] = atomicAdd(&loc->prep_arrive, 1u);
                    __syncthreads();
                    const uint32_t row = __builtin_hcu_readfirstlane(sm_row[0]);
                    __syncthreads();
                    if (row >= uint32_t(T)) break;
                    if (i64) {
                        if (wbf) mls_preprocess_one_row<256, true, true>(
                            P.prep_x, P.prep_topk_idx, P.prep_topk_w, out_i8, out_sfr, out_sc, out_ti, out_tw,
                            sm_wmax, sm_wsum, sm_rscale, int(row), H, topk);
                        else mls_preprocess_one_row<256, true, false>(
                            P.prep_x, P.prep_topk_idx, P.prep_topk_w, out_i8, out_sfr, out_sc, out_ti, out_tw,
                            sm_wmax, sm_wsum, sm_rscale, int(row), H, topk);
                    } else {
                        if (wbf) mls_preprocess_one_row<256, false, true>(
                            P.prep_x, P.prep_topk_idx, P.prep_topk_w, out_i8, out_sfr, out_sc, out_ti, out_tw,
                            sm_wmax, sm_wsum, sm_rscale, int(row), H, topk);
                        else mls_preprocess_one_row<256, false, false>(
                            P.prep_x, P.prep_topk_idx, P.prep_topk_w, out_i8, out_sfr, out_sc, out_ti, out_tw,
                            sm_wmax, sm_wsum, sm_rscale, int(row), H, topk);
                    }
                    __syncthreads();
                    ++rows_done;
                }
                if (rows_done > 0u) {
                    hf_fence_system();
                    __syncthreads();
                    if (tid == 0) {
                        __hip_atomic_fetch_add(&loc->prep_quant_done, rows_done,
                                               __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
                    }
                }
            }
        }
        if (tid == 0) {
            while (__hip_atomic_load(&loc->prep_quant_done, __ATOMIC_ACQUIRE,
                                     __HIP_MEMORY_SCOPE_AGENT) < uint32_t(P.T)) {
                __builtin_amdgcn_s_sleep(1);
            }
        }
        if constexpr (Threads > 64) __syncthreads();
    }
    // Cross-rank Barrier(0) — includes system fences before & after
    rank_barrier_wave0(peers_u, rank, num_ranks, 0);
    if constexpr (Threads > 64) __syncthreads();

    if (tid == 0) mls_prof_ts(P.prof_buf, 15);   // prof: end of Barrier(0)
    // Build transposed Pull lookup tables in loc->send_off[0..active_etot] & loc->send_cur[0..active_etot-1]
    // (send_cnt/send_off/send_cur are free after Barrier(0)!), plus exp_cnt/exp_row128/exp_blk_pref.
    const uint32_t* my_rcnt = reinterpret_cast<const uint32_t*>(my_u + P.u_off.off_recv_cnt);
    const uint32_t* my_roff = reinterpret_cast<const uint32_t*>(my_u + P.u_off.off_recv_src_off);
    const FastDivU32 div_nr = FastDivU32::unpack_u64(P.div_nr_pk);
    if constexpr (Threads > 64) {
        // 4-wave parallel uncached read from my_rcnt/my_roff into L2-cached send_cnt/send_cur
        for (int er_idx = tid; er_idx < active_etot; er_idx += Threads) {
            const uint32_t e = div_nr.div(uint32_t(er_idx));
            const uint32_t r = uint32_t(er_idx) - e * uint32_t(num_ranks);
            const int src_i = int(r) * epr + int(e);
            const uint32_t c = my_rcnt[src_i];
            loc->send_cnt[er_idx] = c;
            if (c > 0u) loc->send_cur[er_idx] = my_roff[src_i];
        }
        asm volatile("s_waitcnt vmcnt(0)\n" ::: "memory");
        __syncthreads();
        asm volatile("buffer_wbinvl1_vol\n" ::: "memory");
    }
    if (tid < 64) {
        uint32_t running_tot = 0u;
        for (int base = 0; base < active_etot; base += 64) {
            const int er_idx = base + lane_id;
            uint32_t c = 0u, roff = 0u;
            if (er_idx < active_etot) {
                if constexpr (Threads > 64) {
                    c = loc->send_cnt[er_idx];
                } else {
                    const uint32_t e = div_nr.div(uint32_t(er_idx));
                    const uint32_t r = uint32_t(er_idx) - e * uint32_t(num_ranks);
                    const int src_i = int(r) * epr + int(e);
                    c = my_rcnt[src_i];
                    if (c > 0u) roff = my_roff[src_i];
                }
            }
            uint32_t inc = c;
            #pragma unroll
            for (int d = 1; d < 64; d <<= 1) {
                const uint32_t p = __shfl_up(inc, d, 64);
                if (lane_id >= d) inc += p;
            }
            const uint32_t exc = running_tot + inc - c;
            if (er_idx < active_etot) {
                loc->send_off[er_idx] = exc;
                if constexpr (Threads == 64) loc->send_cur[er_idx] = roff;
            }
            running_tot += __shfl(inc, 63, 64);
        }
        if (lane_id == 0) {
            loc->send_off[active_etot] = running_tot;
            loc->hf_words[HF_RECV_TOT] = running_tot;
        }
        asm volatile("s_waitcnt vmcnt(0)\n" ::: "memory");

        // Compute exp_cnt[e], exp_row128[e], exp_blk_pref[e], and max_ec for Decode1W Split-K=2
        int c0 = 0;
        if (lane_id < epr) {
            c0 = int(loc->send_off[(lane_id + 1) * num_ranks] - loc->send_off[lane_id * num_ranks]);
        }
        const int nb0 = (lane_id < epr) ? ((c0 + 127) >> 7) : 0;
        int inc0 = nb0;
        #pragma unroll
        for (int d = 1; d < 64; d <<= 1) {
            const int p = __shfl_up(inc0, d, 64);
            if (lane_id >= d) inc0 += p;
        }
        const int exc0 = inc0 - nb0;
        if (lane_id < epr) {
            loc->exp_cnt[lane_id]      = c0;
            loc->exp_row128[lane_id]   = exc0 * 128;
            loc->exp_blk_pref[lane_id] = exc0;
        }
        const int tot_b0 = __shfl(inc0, 63, 64);
        int max_c = c0;
        uint32_t tot_blks_local = 0u;
        if (epr <= 64) {
            tot_blks_local = uint32_t(__shfl(inc0, epr - 1, 64));
            if (lane_id == epr - 1) {
                loc->exp_blk_pref[epr]     = inc0;
                loc->hf_words[HF_TOT_BLKS] = uint32_t(inc0);
            }
        } else {
            const int e1 = 64 + lane_id;
            int c1 = 0;
            if (e1 < epr) {
                c1 = int(loc->send_off[(e1 + 1) * num_ranks] - loc->send_off[e1 * num_ranks]);
            }
            max_c = max(max_c, c1);
            const int nb1 = (e1 < epr) ? ((c1 + 127) >> 7) : 0;
            int inc1 = nb1;
            #pragma unroll
            for (int d = 1; d < 64; d <<= 1) {
                const int p = __shfl_up(inc1, d, 64);
                if (lane_id >= d) inc1 += p;
            }
            const int exc1 = tot_b0 + inc1 - nb1;
            if (e1 < epr) {
                loc->exp_cnt[e1]      = c1;
                loc->exp_row128[e1]   = exc1 * 128;
                loc->exp_blk_pref[e1] = exc1;
            }
            tot_blks_local = uint32_t(tot_b0 + __shfl(inc1, epr - 65, 64));
            if (e1 == epr - 1) {
                loc->exp_blk_pref[epr]     = tot_b0 + inc1;
                loc->hf_words[HF_TOT_BLKS] = uint32_t(tot_b0 + inc1);
            }
        }
        if constexpr (Threads == 64) {
            #pragma unroll
            for (int off = 32; off >= 1; off >>= 1) {
                max_c = max(max_c, __shfl_xor(max_c, off));
            }
            const uint32_t n_sk_cnt = tot_blks_local * uint32_t((IH >> 5) + (H >> 6));
            const uint64_t avail_u32 = uint64_t(loc->max_pool) * uint64_t(H >> 8);
            const uint32_t use_sk2 = (tot_blks_local > 0u && tot_blks_local <= 16u &&
                                      max_c <= 16 && H >= 512 && IH >= 512 &&
                                      uint64_t(n_sk_cnt) <= avail_u32) ? 1u : 0u;
            if (lane_id == 0) loc->hf_words[HF_P1_READY] = use_sk2;
            if (use_sk2) {
                uint32_t* sk_cnt = reinterpret_cast<uint32_t*>(loc->local_comb_sc);
                for (uint32_t i = uint32_t(lane_id); i < n_sk_cnt; i += 64u) {
                    sk_cnt[i] = 0u;
                }
            }
            asm volatile("s_waitcnt vmcnt(0)\n" ::: "memory");
        }
    }
    __threadfence();
    if constexpr (Threads > 64) __syncthreads();
    if (tid == 0) {
        // Epoch-stamped pull-ready gate (works identically for prep_inline=0 and 1, >= 1 for decode_1w).
        __hip_atomic_store(&loc->hf_words[HF_PULL_READY], uint32_t(ep),
                           __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
    }
}

// ============================================================================
// All-Wave Parallel 1-Wave Dynamic Pull (ZERO LDS, ZERO s_barrier, 0 Async Hazards)
//   Each wave claims 1 token row at a time via loc->req_head, copies H bytes
//   from remote UncachedIpc into L2-cached l1_a_i8, and signals blk_arrived[pb].
//   Deadlock-free down to 1 single wave!
// ============================================================================
__device__ __forceinline__ void decode_pull_1wave_loop(
    LocalWorkHeader* loc,
    uint8_t* const* peers_u,
    const UncachedIpcOffsets& u_off,
    int num_ranks,
    int active_etot,
    int H,
    uint32_t recv_total_u,
    FastDivU32 div_nr,
    int lane_id)
{
    if (recv_total_u == 0u) return;
    int8_t*   const l1_a_i8     = reinterpret_cast<int8_t*>(ld_u64_smem(&loc->l1_a_i8));
    uint64_t* const l1_a_sfrsum = reinterpret_cast<uint64_t*>(ld_u64_smem(&loc->l1_a_sfrsum));
    uint32_t* const l1_meta     = reinterpret_cast<uint32_t*>(ld_u64_smem(&loc->l1_meta));
    uint32_t* const blk_arrived = reinterpret_cast<uint32_t*>(ld_u64_smem(&loc->blk_arrived));
    const int n_chunks = (H + 1023) >> 10;

    while (true) {
        const uint32_t tok_idx = wave_atomic_add_u32(&loc->req_head, 1u);
        if (tok_idx >= recv_total_u) break;

        const uint32_t er_idx   = binsearch_etot_smem(loc->send_off, tok_idx, active_etot);
        const uint32_t e        = __builtin_hcu_readfirstlane(div_nr.div(er_idx));
        const uint32_t r        = __builtin_hcu_readfirstlane(er_idx - e * uint32_t(num_ranks));
        const uint32_t off_re   = ld_u32_smem(loc->send_off + er_idx);
        const uint32_t off_e    = ld_u32_smem(loc->send_off + e * uint32_t(num_ranks));
        const uint32_t roff_re  = ld_u32_smem(loc->send_cur + er_idx);
        const uint32_t erow128  = ld_u32_smem(loc->exp_row128 + e);
        const uint32_t eblk0    = ld_u32_smem(loc->exp_blk_pref + e);
        const uint32_t within_e = tok_idx - off_e;
        const uint32_t pool_row = erow128 + within_e;
        const uint32_t pb       = eblk0 + (within_e >> 7);
        const uint32_t pack_idx = roff_re + (tok_idx - off_re);

        const uint64_t peer_u_s = ld_u64_smem(peers_u + r);

        const uint32_t packed = wave_load_glc_u32(
            reinterpret_cast<const uint32_t*>(peer_u_s + u_off.off_send_packed) + pack_idx);
        const uint32_t src_tok = (packed >> kMetaTokShift) & kMetaTokMask;

        const uint64_t src_base = peer_u_s + u_off.off_in_i8
                                + int64_t(src_tok) * H + int64_t(lane_id) * 16;
        const uint64_t dst_base = reinterpret_cast<uint64_t>(
            l1_a_i8 + int64_t(pool_row) * H + int64_t(lane_id) * 16);
        uint64_t sfrsum = 0ull;

        for (int st = 0; st < n_chunks; st += 6) {
            const bool is_last = (st + 6 >= n_chunks);
            intx4 buf[6];
            #pragma unroll
            for (int c = 0; c < 6; ++c) {
                buf[c] = {0, 0, 0, 0};
                const int bo = (st + c) * 1024 + lane_id * 16;
                if (bo < H) {
                    const uint64_t a = src_base + uint64_t(st + c) * 1024ull;
                    asm volatile("global_load_dwordx4 %0, %1, off glc slc\n"
                                 : "+v"(buf[c]) : "v"(a) : "memory");
                }
            }
            if (is_last && lane_id == 0) {
                const uint64_t sf_a = peer_u_s + u_off.off_in_sfrsum + uint64_t(src_tok) * 8ull;
                asm volatile("global_load_dwordx2 %0, %1, off glc slc\n"
                             : "+v"(sfrsum) : "v"(sf_a) : "memory");
            }
            __builtin_amdgcn_sched_barrier(0);
            asm volatile("s_waitcnt vmcnt(0)\n"
                         : "+v"(buf[0]), "+v"(buf[1]), "+v"(buf[2]),
                           "+v"(buf[3]), "+v"(buf[4]), "+v"(buf[5]),
                           "+v"(sfrsum) :: "memory");
            __builtin_amdgcn_sched_barrier(0);
            #pragma unroll
            for (int c = 0; c < 6; ++c) {
                const int bo = (st + c) * 1024 + lane_id * 16;
                if (bo < H) {
                    const uint64_t d = dst_base + uint64_t(st + c) * 1024ull;
                    asm volatile("global_store_dwordx4 %0, %1, off\n" :: "v"(d), "v"(buf[c]) : "memory");
                }
            }
        }
        if (lane_id == 0) {
            const uint64_t sf_d = reinterpret_cast<uint64_t>(l1_a_sfrsum + pool_row);
            const uint64_t mt_d = reinterpret_cast<uint64_t>(l1_meta + pool_row);
            asm volatile("global_store_dwordx2 %0, %1, off\n" :: "v"(sf_d), "v"(sfrsum) : "memory");
            asm volatile("global_store_dword %0, %1, off\n"   :: "v"(mt_d), "v"(packed) : "memory");
        }
        __builtin_amdgcn_sched_barrier(0);
        asm volatile("s_waitcnt vmcnt(0)\n" ::: "memory");
        __builtin_amdgcn_sched_barrier(0);
        (void)wave_atomic_add_u32(blk_arrived + pb, 1u);
    }
}

// ============================================================================
// Low-VGPR Generic Full-Row BF16 -> INT8 + {scale, rsum} (single-buffered cur[5])
//   - Works for both 1-wave (step=1, warp_id=0) and 4-wave (step=4, warp_id=0..3)
//   - 1-pass for IH <= 2560 (20 VGPRs, 0 spill); 2-pass streaming for IH > 2560
// ============================================================================
template <int RowStep>
__device__ __forceinline__ void decode_fullrow_bf16_to_i8_sfrsum(
    const uint16_t* __restrict__ bf16_in,
    int8_t* __restrict__ i8_out,
    uint64_t* __restrict__ qs_sfrsum_out,
    int valid_m,
    int warp_id,
    int lane_id,
    int ih)
{
    bf16_in = uniform_ptr(bf16_in);
    i8_out = uniform_ptr(i8_out);
    qs_sfrsum_out = uniform_ptr(qs_sfrsum_out);
    ih = int(__builtin_hcu_readfirstlane(uint32_t(ih)));

    const uint32_t sp0 = __builtin_amdgcn_readfirstlane(0x0c0c0400u);
    const uint32_t sp1 = __builtin_amdgcn_readfirstlane(0x05040100u);
    const uint32_t mask7f = __builtin_hcu_readfirstlane(0x7fff7fffu);

    if (ih <= 2560) {
        for (int row = warp_id; row < valid_m; row += RowStep) {
            u32x4_t cur[5];
            const uint64_t base = reinterpret_cast<uint64_t>(bf16_in + int64_t(row) * ih);
            #pragma unroll
            for (int it = 0; it < 5; ++it) {
                cur[it] = {0u, 0u, 0u, 0u};
                const int col = it * 512 + lane_id * 8;
                if (col < ih) {
                    const uint64_t addr = base + uint64_t(col) * 2ull;
                    asm volatile("global_load_dwordx4 %0, %1, off glc\n"
                                 : "+v"(cur[it]) : "v"(addr) : "memory");
                }
            }
            __builtin_amdgcn_sched_barrier(0);
            asm volatile("s_waitcnt vmcnt(0)\n"
                         : "+v"(cur[0]), "+v"(cur[1]), "+v"(cur[2]), "+v"(cur[3]), "+v"(cur[4])
                         :: "memory");
            __builtin_amdgcn_sched_barrier(0);

            uint32_t max_pk = 0u;
            #pragma unroll
            for (int it = 0; it < 5; ++it) {
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    uint32_t m = cur[it][k] & mask7f;
                    asm volatile("v_pk_max_u16 %0, %0, %1\n" : "+v"(max_pk) : "v"(m));
                }
            }
            #pragma unroll
            for (int off = 32; off >= 1; off >>= 1) {
                uint32_t other = __shfl_xor(max_pk, off);
                asm volatile("v_pk_max_u16 %0, %0, %1\n" : "+v"(max_pk) : "v"(other));
            }
            const float amax = __uint_as_float(max(max_pk & 0xffffu, max_pk >> 16) << 16);
            const float scale = fmaxf(amax, 1.0e-10f) * (1.0f / 127.0f);
            const float inv_s = __frcp_rn(scale);

            int32_t rsum = 0;
            int8_t* r_out = i8_out + int64_t(row) * ih;
            #pragma unroll
            for (int it = 0; it < 5; ++it) {
                const int col = it * 512 + lane_id * 8;
                if (col < ih) {
                    const u32x4_t& v = cur[it];
                    uint32_t lo = pack_f32x4_to_i8x4_sum(
                        bf16_bits_to_f32(v[0] & 0xffffu), bf16_bits_to_f32(v[0] >> 16),
                        bf16_bits_to_f32(v[1] & 0xffffu), bf16_bits_to_f32(v[1] >> 16), inv_s, sp0, sp1, rsum);
                    uint32_t hi = pack_f32x4_to_i8x4_sum(
                        bf16_bits_to_f32(v[2] & 0xffffu), bf16_bits_to_f32(v[2] >> 16),
                        bf16_bits_to_f32(v[3] & 0xffffu), bf16_bits_to_f32(v[3] >> 16), inv_s, sp0, sp1, rsum);
                    gst_u64(r_out + col, uint64_t(lo) | (uint64_t(hi) << 32));
                }
            }
            rsum = wave_reduce_sum_i32(rsum);
            if (lane_id == 0) {
                const uint64_t pk = uint64_t(__float_as_uint(scale)) | (uint64_t(uint32_t(rsum)) << 32);
                gst_u64(qs_sfrsum_out + row, pk);
            }
        }
    } else {
        for (int row = warp_id; row < valid_m; row += RowStep) {
            const uint64_t base = reinterpret_cast<uint64_t>(bf16_in + int64_t(row) * ih);
            uint32_t max_pk = 0u;
            for (int col0 = 0; col0 < ih; col0 += 512) {
                const int col = col0 + lane_id * 8;
                u32x4_t v = {0u, 0u, 0u, 0u};
                if (col < ih) {
                    const uint64_t addr = base + uint64_t(col) * 2ull;
                    asm volatile("global_load_dwordx4 %0, %1, off glc\n"
                                 : "+v"(v) : "v"(addr) : "memory");
                }
                __builtin_amdgcn_sched_barrier(0);
                asm volatile("s_waitcnt vmcnt(0)\n" : "+v"(v) :: "memory");
                __builtin_amdgcn_sched_barrier(0);
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    uint32_t m = v[k] & mask7f;
                    asm volatile("v_pk_max_u16 %0, %0, %1\n" : "+v"(max_pk) : "v"(m));
                }
            }
            #pragma unroll
            for (int off = 32; off >= 1; off >>= 1) {
                uint32_t other = __shfl_xor(max_pk, off);
                asm volatile("v_pk_max_u16 %0, %0, %1\n" : "+v"(max_pk) : "v"(other));
            }
            const float amax = __uint_as_float(max(max_pk & 0xffffu, max_pk >> 16) << 16);
            const float scale = fmaxf(amax, 1.0e-10f) * (1.0f / 127.0f);
            const float inv_s = __frcp_rn(scale);

            int32_t rsum = 0;
            int8_t* r_out = i8_out + int64_t(row) * ih;
            for (int col0 = 0; col0 < ih; col0 += 512) {
                const int col = col0 + lane_id * 8;
                u32x4_t v = {0u, 0u, 0u, 0u};
                if (col < ih) {
                    const uint64_t addr = base + uint64_t(col) * 2ull;
                    asm volatile("global_load_dwordx4 %0, %1, off glc\n"
                                 : "+v"(v) : "v"(addr) : "memory");
                }
                __builtin_amdgcn_sched_barrier(0);
                asm volatile("s_waitcnt vmcnt(0)\n" : "+v"(v) :: "memory");
                __builtin_amdgcn_sched_barrier(0);
                if (col < ih) {
                    uint32_t lo = pack_f32x4_to_i8x4_sum(
                        bf16_bits_to_f32(v[0] & 0xffffu), bf16_bits_to_f32(v[0] >> 16),
                        bf16_bits_to_f32(v[1] & 0xffffu), bf16_bits_to_f32(v[1] >> 16), inv_s, sp0, sp1, rsum);
                    uint32_t hi = pack_f32x4_to_i8x4_sum(
                        bf16_bits_to_f32(v[2] & 0xffffu), bf16_bits_to_f32(v[2] >> 16),
                        bf16_bits_to_f32(v[3] & 0xffffu), bf16_bits_to_f32(v[3] >> 16), inv_s, sp0, sp1, rsum);
                    gst_u64(r_out + col, uint64_t(lo) | (uint64_t(hi) << 32));
                }
            }
            rsum = wave_reduce_sum_i32(rsum);
            if (lane_id == 0) {
                const uint64_t pk = uint64_t(__float_as_uint(scale)) | (uint64_t(uint32_t(rsum)) << 32);
                gst_u64(qs_sfrsum_out + row, pk);
            }
        }
    }
}

// ============================================================================
// Direct BF16 L2 Epilogue (ZERO LDS, ZERO s_barrier, 16-byte coalesced P2P stores)
//   Works for M_TILES in {1, 2, 4} (BM = 16, 32, 64) in BOTH Decode1W and Decode4W!
// ============================================================================
template <int M_TILES>
__device__ __forceinline__ void decode_l2_epilogue_bf16_p2p(
    const vec4_int (&acc)[M_TILES][4],
    const uint64_t* __restrict__ qs_rsum_ptr,
    const float* __restrict__ w2s_tile,
    const uint32_t* __restrict__ l1_meta_ptr,
    uint8_t* const* __restrict__ peers_c,
    uint64_t row_base,
    uint32_t tile_n,
    int32_t valid_m,
    int lane_id,
    int band0,
    int band1,
    int H,
    int topk)
{
    int r_ep = lane_id & 15, cg_ep = lane_id >> 4;
    asm volatile("" : "+v"(r_ep), "+v"(cg_ep) :: "memory");

    // Load 8 weight scales for band0 and 8 weight scales for band1 (L1-cached)
    const int col0 = band0 * 32 + cg_ep * 8;
    const int col1 = band1 * 32 + cg_ep * 8;
    f32x2_t bs0[4], bs1[4];
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        bs0[r] = {w2s_tile[col0 + 2 * r], w2s_tile[col0 + 2 * r + 1]};
        bs1[r] = {w2s_tile[col1 + 2 * r], w2s_tile[col1 + 2 * r + 1]};
    }

    const int64_t gcol0 = int64_t(tile_n) * 256ll + int64_t(col0);
    const int64_t gcol1 = int64_t(tile_n) * 256ll + int64_t(col1);

    #pragma unroll
    for (int mi = 0; mi < M_TILES; ++mi) {
        const int row = mi * 16 + r_ep;
        if (row < valid_m) {
            uint64_t as_rs = gld_u64(qs_rsum_ptr + row);
            uint32_t meta  = gld_u32(l1_meta_ptr + row_base + row);
            __builtin_amdgcn_sched_barrier(0);
            asm volatile("s_waitcnt vmcnt(0)\n" : "+v"(as_rs), "+v"(meta) :: "memory");
            __builtin_amdgcn_sched_barrier(0);

            const float as = __uint_as_float(uint32_t(as_rs));
            const f32x2_t as2 = {as, as};
            const int32_t bias8 = int32_t(uint32_t(as_rs >> 32)) << 3;

            const int dst_r   = int(meta >> kMetaRankShift);
            const int dst_tok = int((meta >> kMetaTokShift) & kMetaTokMask);
            const int dst_k   = int(meta & kMetaKMask);
            const uint64_t dst_peer = reinterpret_cast<uint64_t>(peers_c[dst_r]);
            const int64_t row_elem = (int64_t(dst_tok) * topk + dst_k) * H;

            u32x4_t pk0, pk1;
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                int32_t v0 = acc[mi][0][r], v1 = acc[mi][1][r];
                v0 = v0 - v1; v1 = v1 - bias8;
                f32x2_t fv = pk_mul_f32(pk_mul_f32(f32x2_t{float(v0), float(v1)}, as2), bs0[r]);
                pk0[r] = cvt_pk_bf16(fv[0], fv[1]);

                int32_t w0 = acc[mi][2][r], w1 = acc[mi][3][r];
                w0 = w0 - w1; w1 = w1 - bias8;
                f32x2_t fw = pk_mul_f32(pk_mul_f32(f32x2_t{float(w0), float(w1)}, as2), bs1[r]);
                pk1[r] = cvt_pk_bf16(fw[0], fw[1]);
            }
            const uint64_t addr0 = dst_peer + uint64_t(row_elem + gcol0) * 2ull;
            const uint64_t addr1 = dst_peer + uint64_t(row_elem + gcol1) * 2ull;
            asm volatile("global_store_dwordx4 %0, %1, off glc slc\n" :: "v"(addr0), "v"(pk0) : "memory");
            asm volatile("global_store_dwordx4 %0, %1, off glc slc\n" :: "v"(addr1), "v"(pk1) : "memory");
        }
    }
}

// ============================================================================
// Coalesced 512-Byte P2P BF16 L2 Epilogue for Decode4W<kBf16Combine=true>
//   Reuses existing 8 KiB smem_a (16 rows x 256 BF16 = 8192 B, XOR bank-swizzled)
//   so 32 consecutive lanes write ONE contiguous 512-byte row to ONE dst_r!
//   Cuts cross-rank P2P store transactions by 8x on EP8/EP32!
// ============================================================================
template <int M_TILES>
__device__ __forceinline__ void decode_l2_epilogue_bf16_p2p_coalesced(
    vec4_int (&acc)[M_TILES][4],
    const uint64_t* __restrict__ qs_rsum_ptr,
    const float* __restrict__ w2s_tile,
    const uint32_t* __restrict__ l1_meta_ptr,
    uint8_t* const* __restrict__ peers_c,
    uint64_t row_base,
    uint32_t tile_n,
    int32_t valid_m,
    int tid,
    int lane_id,
    int band0,
    int band1,
    char* smem_a,
    int H,
    int topk)
{
    s_bar_lgkm();  // Ensure all 4 waves finished reading smem_a from K-loop
    int r_ep = lane_id & 15, cg_ep = lane_id >> 4;
    asm volatile("" : "+v"(r_ep), "+v"(cg_ep) :: "memory");
    const int col0 = band0 * 32 + cg_ep * 8;
    const int col1 = band1 * 32 + cg_ep * 8;
    f32x2_t bs0[4], bs1[4];
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        bs0[r] = {w2s_tile[col0 + 2 * r], w2s_tile[col0 + 2 * r + 1]};
        bs1[r] = {w2s_tile[col1 + 2 * r], w2s_tile[col1 + 2 * r + 1]};
    }
    const int c16_0  = band0 * 4 + cg_ep;
    const int c16_1  = band1 * 4 + cg_ep;
    const int half_w = tid >> 5;
    const int c16    = tid & 31;
    const int64_t gcol = int64_t(tile_n) * 256ll + int64_t(c16) * 8ll;

    #pragma unroll
    for (int mi = 0; mi < M_TILES; ++mi) {
        const int r_base_mi = mi * 16;
        const int vm_mi = min(16, valid_m - r_base_mi);
        if (r_ep < vm_mi) {
            uint64_t as_rs = gld_u64(qs_rsum_ptr + r_base_mi + r_ep);
            __builtin_amdgcn_sched_barrier(0);
            asm volatile("s_waitcnt vmcnt(0)\n" : "+v"(as_rs) :: "memory");
            __builtin_amdgcn_sched_barrier(0);
            const float as = __uint_as_float(uint32_t(as_rs));
            const f32x2_t as2 = {as, as};
            const int32_t bias8 = int32_t(uint32_t(as_rs >> 32)) << 3;
            u32x4_t pk0, pk1;
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                int32_t v0 = acc[mi][0][r], v1 = acc[mi][1][r];
                v0 = v0 - v1; v1 = v1 - bias8;
                f32x2_t fv = pk_mul_f32(pk_mul_f32(f32x2_t{float(v0), float(v1)}, as2), bs0[r]);
                pk0[r] = cvt_pk_bf16(fv[0], fv[1]);

                int32_t w0 = acc[mi][2][r], w1 = acc[mi][3][r];
                w0 = w0 - w1; w1 = w1 - bias8;
                f32x2_t fw = pk_mul_f32(pk_mul_f32(f32x2_t{float(w0), float(w1)}, as2), bs1[r]);
                pk1[r] = cvt_pk_bf16(fw[0], fw[1]);
            }
            *reinterpret_cast<u32x4_t*>(smem_a + r_ep * 512 + (c16_0 ^ r_ep) * 16) = pk0;
            *reinterpret_cast<u32x4_t*>(smem_a + r_ep * 512 + (c16_1 ^ r_ep) * 16) = pk1;
        }
        s_bar_lgkm();

        #pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const int r_in = sub * 8 + half_w;
            if (r_in < vm_mi) {
                const uint32_t meta = l1_meta_ptr[row_base + uint64_t(r_base_mi + r_in)];
                const u32x4_t v = *reinterpret_cast<const u32x4_t*>(
                    smem_a + r_in * 512 + (c16 ^ r_in) * 16);
                const int dst_r   = int(meta >> kMetaRankShift);
                const int dst_tok = int((meta >> kMetaTokShift) & kMetaTokMask);
                const int dst_k   = int(meta & kMetaKMask);
                const uint64_t dst_peer = reinterpret_cast<uint64_t>(peers_c[dst_r]);
                const int64_t row_elem = (int64_t(dst_tok) * topk + dst_k) * H;
                const uint64_t addr = dst_peer + uint64_t(row_elem + gcol) * 2ull;
                asm volatile("global_store_dwordx4 %0, %1, off glc slc\n"
                             :: "v"(addr), "v"(v) : "memory");
            }
        }
        if (mi < M_TILES - 1) s_bar_lgkm();
    }
}

// ============================================================================
// 8-KiB LDS INT8-Blk256 L2 Epilogue for Decode4W<kBf16Combine=false> (PD-colocated)
//   Supports BM in {16, 32, 64} using only 4.6 KiB of smem_a (keeps Occ=6!)
//   Bit-identical wire format with Prefill l2_mls_256t_blk256_tile_ob!
// ============================================================================
template <int BM>
__device__ __forceinline__ void decode_l2_epilogue_i8_blk256_8k(
    vec4_int (&acc)[BM / 16][4],
    const uint64_t* __restrict__ qs_rsum_ptr,
    const float* __restrict__ w2s_tile,
    uint8_t* const* __restrict__ peers_c,
    const uint32_t* __restrict__ l1_meta_ptr,
    float* __restrict__ local_comb_sc_ptr,
    uint64_t row_base,
    uint32_t tile_n,
    int32_t valid_m,
    int tid,
    int warp_id,
    int lane_id,
    const int (&l2_bands)[2],
    char* smem_a,
    int H,
    int topk)
{
    constexpr int M_TILES = BM / 16;
    const int n_blk_l2 = H >> 8;

    int r_ep = lane_id & 15, cg_ep = lane_id >> 4, tid_ep = tid;
    asm volatile("" : "+v"(r_ep), "+v"(cg_ep), "+v"(tid_ep) :: "memory");
    float bs_tmp = gld_f32(w2s_tile + tid_ep);
    uint64_t as_rs = 0ull;
    if (tid_ep < valid_m) as_rs = gld_u64(qs_rsum_ptr + tid_ep);
    __builtin_amdgcn_sched_barrier(0);
    asm volatile("s_waitcnt vmcnt(0)\n" : "+v"(bs_tmp), "+v"(as_rs) :: "memory");
    __builtin_amdgcn_sched_barrier(0);

    // Stage 1 LDS layout (total 1792 B <= 8192 B):
    //   sm_as[0..255], sm_b8[256..511], sm_bs[512..1535]
    float*   sm_as = reinterpret_cast<float*>(smem_a);
    int32_t* sm_b8 = reinterpret_cast<int32_t*>(smem_a + 256);
    float*   sm_bs = reinterpret_cast<float*>(smem_a + 512);
    sm_bs[tid_ep] = bs_tmp;
    if (tid_ep < BM) {
        sm_as[tid_ep] = __uint_as_float(uint32_t(as_rs));
        sm_b8[tid_ep] = int32_t(uint32_t(as_rs >> 32)) << 3;
    }
    s_bar_lgkm();

    uint32_t meta_pref = 0u;
    if (tid_ep < valid_m) meta_pref = gld_u32(l1_meta_ptr + row_base + tid_ep);

    float w_amax[M_TILES];
    #pragma unroll
    for (int b = 0; b < 2; ++b) {
        f32x2_t bs[4];
        const int col = l2_bands[b] * 32 + cg_ep * 8;
        #pragma unroll
        for (int r = 0; r < 4; ++r) bs[r] = {sm_bs[col + 2 * r], sm_bs[col + 2 * r + 1]};
        #pragma unroll
        for (int mi = 0; mi < M_TILES; ++mi) {
            const int row = mi * 16 + r_ep;
            const float as = sm_as[row];
            const f32x2_t as2 = {as, as};
            const int32_t bias8 = sm_b8[row];
            float la = (b == 0) ? 0.0f : w_amax[mi];
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                int32_t v0 = acc[mi][b * 2][r], v1 = acc[mi][b * 2 + 1][r];
                v0 = v0 - v1; v1 = v1 - bias8;
                f32x2_t fv = pk_mul_f32(pk_mul_f32(f32x2_t{float(v0), float(v1)}, as2), bs[r]);
                acc[mi][b * 2][r]     = __float_as_int(fv[0]);
                acc[mi][b * 2 + 1][r] = __float_as_int(fv[1]);
                la = fmaxf(la, fmaxf(fabsf(fv[0]), fabsf(fv[1])));
            }
            if (b == 1) {
                la = fmaxf(la, __shfl_xor(la, 16));
                la = fmaxf(la, __shfl_xor(la, 32));
            }
            w_amax[mi] = la;
        }
    }
    s_bar_lgkm();

    // Stage 2 LDS layout (total 5632 B <= 8192 B):
    //   swiz_buf[0..4095] (16 rows x 256 B)
    //   sm_inv[4096..4351] (64 floats)
    //   sm_meta[4352..4607] (64 uint32)
    //   sm_amax[4608..5631] (4 x 64 floats)
    float*    sm_inv  = reinterpret_cast<float*>(smem_a + 4096);
    uint32_t* sm_meta = reinterpret_cast<uint32_t*>(smem_a + 4352);
    float*    sm_amax = reinterpret_cast<float*>(smem_a + 4608);

    if (lane_id < 16) {
        #pragma unroll
        for (int mi = 0; mi < M_TILES; ++mi) sm_amax[warp_id * 64 + mi * 16 + r_ep] = w_amax[mi];
    }
    __builtin_amdgcn_sched_barrier(0);
    if (tid_ep < valid_m) asm volatile("s_waitcnt vmcnt(0)\n" : "+v"(meta_pref) :: "memory");
    __builtin_amdgcn_sched_barrier(0);
    s_bar_lgkm();

    if (tid_ep < BM) {
        if (tid_ep < valid_m) {
            float rm = fmaxf(fmaxf(sm_amax[tid_ep], sm_amax[64 + tid_ep]),
                             fmaxf(sm_amax[128 + tid_ep], sm_amax[192 + tid_ep]));
            float sc = fmaxf(rm, 1.0e-10f) * (1.0f / 127.0f);
            sm_inv[tid_ep]  = __frcp_rn(sc);
            sm_meta[tid_ep] = meta_pref;
            gst_f32(local_comb_sc_ptr + (row_base + tid_ep) * uint64_t(n_blk_l2) + tile_n, sc);
        } else {
            sm_inv[tid_ep]  = 0.0f;
            sm_meta[tid_ep] = 0u;
        }
    }
    s_bar_lgkm();

    const uint32_t sp0 = __builtin_amdgcn_readfirstlane(0x0c0c0400u);
    const uint32_t sp1 = __builtin_amdgcn_readfirstlane(0x05040100u);
    const int s_row_h = tid_ep >> 4, s_c16 = tid_ep & 15;
    const int lc0_c16 = (l2_bands[0] * 32 + cg_ep * 8) >> 4;
    const int lc1_c16 = (l2_bands[1] * 32 + cg_ep * 8) >> 4;
    const int lc_sub8 = cg_ep & 1;

    // Swizzle & store 16 rows at a time (uses only 4096 B LDS!)
    #pragma unroll
    for (int mi = 0; mi < M_TILES; ++mi) {
        const int flip8 = (r_ep >> 3) & 1;
        const float inv = sm_inv[mi * 16 + r_ep];
        #pragma unroll
        for (int b = 0; b < 2; ++b) {
            uint32_t lo = pack_f32x4_to_i8x4_noclamp(
                __int_as_float(acc[mi][b * 2][0]), __int_as_float(acc[mi][b * 2 + 1][0]),
                __int_as_float(acc[mi][b * 2][1]), __int_as_float(acc[mi][b * 2 + 1][1]), inv, sp0, sp1);
            uint32_t hi = pack_f32x4_to_i8x4_noclamp(
                __int_as_float(acc[mi][b * 2][2]), __int_as_float(acc[mi][b * 2 + 1][2]),
                __int_as_float(acc[mi][b * 2][3]), __int_as_float(acc[mi][b * 2 + 1][3]), inv, sp0, sp1);
            const int c16 = (b == 0) ? lc0_c16 : lc1_c16;
            const int swiz_byte = (((c16 ^ r_ep) << 1) | (lc_sub8 ^ flip8)) << 3;
            *reinterpret_cast<uint64_t*>(smem_a + r_ep * 256 + swiz_byte) =
                uint64_t(lo) | (uint64_t(hi) << 32);
        }
        s_bar_lgkm();

        const int r_out = mi * 16 + s_row_h;
        if (r_out < valid_m) {
            const uint32_t meta = sm_meta[r_out];
            const int dst_r   = int(meta >> kMetaRankShift);
            const int dst_tok = int((meta >> kMetaTokShift) & kMetaTokMask);
            const int dst_k   = int(meta & kMetaKMask);
            intx4 v16 = *reinterpret_cast<const intx4*>(
                smem_a + s_row_h * 256 + (s_c16 ^ s_row_h) * 16);
            if ((s_row_h >> 3) & 1) {
                int t0 = v16[0], t1 = v16[1];
                v16[0] = v16[2]; v16[1] = v16[3];
                v16[2] = t0;     v16[3] = t1;
            }
            const uint64_t dst_peer = reinterpret_cast<uint64_t>(peers_c[dst_r]);
            const uint64_t addr = dst_peer +
                uint64_t((int64_t(dst_tok) * topk + dst_k) * H + int64_t(tile_n) * 256 + s_c16 * 16);
            asm volatile("global_store_dwordx4 %0, %1, off glc slc\n"
                         :: "v"(addr), "v"(v16) : "memory");
        }
        if (mi < M_TILES - 1) s_bar_lgkm();
    }
}

// ============================================================================
// Direct BF16 Phase 5 TopK-Sum (1-wave per (tok, 256-col) block, 0 s_barrier)
//   Works for ANY H % 256 == 0, ANY topk in [1, 32], ANY T >= 0
// ============================================================================
__device__ __forceinline__ void decode_phase5_bf16_topksum_wave(
    LocalWorkHeader* loc,
    const uint8_t* my_c_base,
    const float* topk_w,
    uint16_t* out_y,
    int T,
    int H,
    int topk,
    FastDivU32 div_l2,
    int lane_id)
{
    const int n_blk_l2 = H >> 8;
    const uint32_t tot_k3 = uint32_t(T) * uint32_t(n_blk_l2);
    const int last_k = topk - 1;

    while (true) {
        const uint32_t tk = wave_atomic_add_u32(&loc->hf_words[HF_K3_TICKET], 1u);
        if (tk >= tot_k3) break;

        const int tok = int(div_l2.div(tk));
        const int blk = int(tk) - tok * n_blk_l2;
        const int col = blk * 256 + lane_id * 4;
        const int64_t tok_k_base = int64_t(tok) * topk;

        f32x2_t acc0 = {0.0f, 0.0f};
        f32x2_t acc1 = {0.0f, 0.0f};

        uint64_t qA[4], qB[4];
        float wA[4], wB[4];

        auto load_grp = [&](int k_start, uint64_t (&qq)[4], float (&ww)[4]) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int64_t tk_i = tok_k_base + min(k_start + i, last_k);
                ww[i] = gld_f32(topk_w + tk_i);
                qq[i] = gld_u64(my_c_base + (tk_i * H + col) * 2ll);
            }
        };
        auto acc_grp = [&](int n_cur, const uint64_t (&qq)[4], const float (&ww)[4]) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                if (i < n_cur) {
                    const f32x2_t sv = {ww[i], ww[i]};
                    const uint32_t lo = uint32_t(qq[i]);
                    const uint32_t hi = uint32_t(qq[i] >> 32);
                    acc0 = pk_fma_f32(f32x2_t{bf16_bits_to_f32(lo & 0xffffu), bf16_bits_to_f32(lo >> 16)}, sv, acc0);
                    acc1 = pk_fma_f32(f32x2_t{bf16_bits_to_f32(hi & 0xffffu), bf16_bits_to_f32(hi >> 16)}, sv, acc1);
                }
            }
        };

        for (int k0 = 0; k0 < topk; k0 += 8) {
            const int n_a = min(4, topk - k0);
            const int n_b = (k0 + 4 < topk) ? min(4, topk - (k0 + 4)) : 0;
            if (n_b > 0) {
                load_grp(k0, qA, wA);
                __builtin_amdgcn_sched_barrier(0);
                load_grp(k0 + 4, qB, wB);
                __builtin_amdgcn_sched_barrier(0);
                asm volatile("s_waitcnt vmcnt(8)\n"
                             : "+v"(qA[0]), "+v"(qA[1]), "+v"(qA[2]), "+v"(qA[3]),
                               "+v"(wA[0]), "+v"(wA[1]), "+v"(wA[2]), "+v"(wA[3]) :: "memory");
                __builtin_amdgcn_sched_barrier(0);
                acc_grp(n_a, qA, wA);
                asm volatile("s_waitcnt vmcnt(0)\n"
                             : "+v"(qB[0]), "+v"(qB[1]), "+v"(qB[2]), "+v"(qB[3]),
                               "+v"(wB[0]), "+v"(wB[1]), "+v"(wB[2]), "+v"(wB[3]) :: "memory");
                __builtin_amdgcn_sched_barrier(0);
                acc_grp(n_b, qB, wB);
            } else {
                load_grp(k0, qA, wA);
                __builtin_amdgcn_sched_barrier(0);
                asm volatile("s_waitcnt vmcnt(0)\n"
                             : "+v"(qA[0]), "+v"(qA[1]), "+v"(qA[2]), "+v"(qA[3]),
                               "+v"(wA[0]), "+v"(wA[1]), "+v"(wA[2]), "+v"(wA[3]) :: "memory");
                __builtin_amdgcn_sched_barrier(0);
                acc_grp(n_a, qA, wA);
            }
        }
        const uint32_t p0 = cvt_pk_bf16(acc0[0], acc0[1]);
        const uint32_t p1 = cvt_pk_bf16(acc1[0], acc1[1]);
        gst_u64(out_y + int64_t(tok) * H + col, uint64_t(p0) | (uint64_t(p1) << 32));
    }
}

// ============================================================================
// KERNEL 1: Generic 1-Wave (64t) Decode Kernel (BM=16, 0 s_barrier, BF16 Combine)
//   Target: <=96 VGPR, 0 spill, 2048 B LDS, Occ up to 32 CTAs/CU!
// ============================================================================
template <bool kFastMath>
__launch_bounds__(64, 16)
__global__ void w4a8_mls_decode_1w_kernel(const MlsFusedParams P)
{
    __shared__ __align__(256) char smem_a[2048];
    const int lane_id = int(threadIdx.x);
    const int nblks = int(gridDim.x);
    LocalWorkHeader* const loc = P.loc;

    asm volatile("s_dcache_inv\n\ts_waitcnt lgkmcnt(0)\n" ::: "memory");
    const uint64_t ep = ld_u64_smem(&loc->device_epoch);
    const uint32_t slot = uint32_t((ep - 1ull) & 1ull);
    uint8_t* const* peers_u = reinterpret_cast<uint8_t* const*>(ld_u64_smem(&loc->slot_peers_u[slot]));
    uint8_t* const* peers_c = reinterpret_cast<uint8_t* const*>(ld_u64_smem(&loc->slot_peers_c[slot]));
    const uint8_t*  my_c    = reinterpret_cast<const uint8_t*>(ld_u64_smem(&loc->slot_my_c[slot]));
    HangFixMailbox* my_mb   = reinterpret_cast<HangFixMailbox*>(ld_u64_smem(&loc->my_mb));

    // Phase profile slots (DG_W4A8_MLS_PROF): 0 entry, 1 setup/pull-ready, 2 after pull,
    //   3 after L1, 4 after L2 loop, 5 after COMB_READY gate, 6 after phase5, 7 exit;
    //   8 sm_idx, 9 tot_blks | use_sk2<<32, 10 l1 tasks, 11 l2 tasks, 12 quant jobs.
    mls_prof_ts(P.prof_buf, 0);
    const uint32_t sm_idx = wave_atomic_add_u32(&loc->hf_words[HF_ENTRY_ID], 1u);

    // Phase 0-1B: Single-wave fast setup + rank_barrier(0) + transposed Pull table
    if (sm_idx == 0u) {
        decode_setup_phase01<64>(P, loc, ep, peers_u, peers_c, my_c, my_mb, lane_id, lane_id);
    } else {
        wave_spin_ge_u32(&loc->hf_words[HF_PULL_READY], 1u);
    }
    asm volatile("s_dcache_inv\n\ts_waitcnt lgkmcnt(0)\n" ::: "memory");
    mls_prof_ts(P.prof_buf, 1);

    const uint32_t tot_blks     = ld_u32_smem(&loc->hf_words[HF_TOT_BLKS]);
    const uint32_t recv_total_u = ld_u32_smem(&loc->hf_words[HF_RECV_TOT]);
    const bool     use_sk2      = (ld_u32_smem(&loc->hf_words[HF_P1_READY]) != 0u);
    const int num_ranks         = P.num_ranks;
    const int epr               = P.epr;
    const int H                 = P.H;
    const int IH                = P.IH;
    const int topk              = P.topk;
    const int active_etot       = num_ranks * epr;
    const FastDivU32 div_nr     = FastDivU32::unpack_u64(P.div_nr_pk);
    mls_prof_val(P.prof_buf, 8, uint64_t(sm_idx));
    mls_prof_val(P.prof_buf, 9, uint64_t(tot_blks) | (uint64_t(use_sk2) << 32));

    // Phase 2B: All-wave parallel dynamic Pull
    decode_pull_1wave_loop(loc, peers_u, P.u_off, num_ranks, active_etot, H, recv_total_u, div_nr, lane_id);
    asm volatile("buffer_wbinvl1_vol\n" ::: "memory");
    mls_prof_ts(P.prof_buf, 2);
    uint32_t prof_l1_cnt = 0u, prof_l2_cnt = 0u, prof_q_cnt = 0u;

    // Phase 2C-2D: 1-wave BM=16 L1 GEMM (with Dynamic Split-K=2 when tot_blks<=16 & max_ec<=16) + Inline 1-wave Quant
    {
        const int8_t*   w13_ob      = P.w13_ob_tmaj;
        const float*    w13s_tmaj   = P.w13s_tmaj;
        const float     clamp_val   = P.clamp_val;
        const int       n_blk_l1    = IH >> 7;
        const int       n_l1_waves  = IH >> 5;  // 4 waves per 128-col L1 tile
        const int       k1_stg      = H >> 6;
        const FastDivU32 div_l1w    = FastDivU32::unpack_u64(P.div_l1w_pk);
        const int8_t*   l1_a_i8     = reinterpret_cast<const int8_t*>(ld_u64_smem(&loc->l1_a_i8));
        const uint64_t* l1_a_sfrsum = reinterpret_cast<const uint64_t*>(ld_u64_smem(&loc->l1_a_sfrsum));
        uint16_t*       bf16_buf    = reinterpret_cast<uint16_t*>(ld_u64_smem(&loc->bf16_buf));
        int8_t*         q_buf       = reinterpret_cast<int8_t*>(ld_u64_smem(&loc->q_buf));
        uint64_t*       qs_sfrsum   = reinterpret_cast<uint64_t*>(ld_u64_smem(&loc->qs_sfrsum));
        uint32_t*       blk_arrived = reinterpret_cast<uint32_t*>(ld_u64_smem(&loc->blk_arrived));
        uint32_t*       l1_done     = reinterpret_cast<uint32_t*>(ld_u64_smem(&loc->l1_done));
        uint32_t*       q_done      = reinterpret_cast<uint32_t*>(ld_u64_smem(&loc->q_done));
        uint32_t*       sk_l1_cnt   = reinterpret_cast<uint32_t*>(ld_u64_smem(&loc->local_comb_sc));
        const uint32_t  base_tasks  = tot_blks * uint32_t(n_l1_waves);
        const uint32_t  tot_tasks   = use_sk2 ? (2u * base_tasks) : base_tasks;

        while (true) {
            const uint32_t tk = wave_atomic_add_u32(&loc->ticket_l1, 1u);
            if (tk >= tot_tasks) break;

            ++prof_l1_cnt;
            const bool     is_sk1 = use_sk2 && (tk >= base_tasks);
            const uint32_t sub_tk = is_sk1 ? (tk - base_tasks) : tk;
            const uint32_t pb     = __builtin_hcu_readfirstlane(div_l1w.div(sub_tk));
            const uint32_t rem    = __builtin_hcu_readfirstlane(sub_tk - pb * uint32_t(n_l1_waves));
            const uint32_t n_blk  = rem >> 2;
            const int      band   = int(rem & 3u);
            const uint32_t e      = binsearch_epr_smem(loc->exp_blk_pref, pb, epr);
            uint32_t ep0, ep1, ec_u, er_u;
            ld_4_smem(loc->exp_blk_pref + e, loc->exp_blk_pref + e + 1,
                      loc->exp_cnt + e, loc->exp_row128 + e, ep0, ep1, ec_u, er_u);
            const uint32_t m_blk  = __builtin_hcu_readfirstlane(pb - ep0);
            const int32_t valid_m = __builtin_hcu_readfirstlane(min(128, int32_t(ec_u) - int32_t(m_blk) * 128));
            const uint64_t row0   = uint64_t(er_u) + uint64_t(m_blk) * 128ull;

            if (wave_load_glc_u32(blk_arrived + pb) < uint32_t(valid_m)) {
                wave_spin_ge_u32(blk_arrived + pb, uint32_t(valid_m));
                asm volatile("buffer_wbinvl1_vol\n" ::: "memory");
            }

            const int8_t* wb_p  = w13_ob + (int64_t(e) * n_blk_l1 + n_blk) * (int64_t(k1_stg) * 8ll * 1024ll);
            const float*  wbs_p = w13s_tmaj + (int64_t(e) * n_blk_l1 + n_blk) * 256ll;

            int r_ep = lane_id & 15, cg_ep = lane_id >> 4;
            asm volatile("" : "+v"(r_ep), "+v"(cg_ep) :: "memory");
            const int cg_col = band * 32 + cg_ep * 8;
            const int cu_col = (4 + band) * 32 + cg_ep * 8;
            const int out_col = int(n_blk) * 128 + band * 32 + cg_ep * 8;

            if (use_sk2) {
                // valid_m <= 16 guaranteed by use_sk2; strict ticket order sk=0 < sk=1 -> 0 deadlock even on 1 CTA!
                const int half_k = k1_stg >> 1;
                const int sb = is_sk1 ? half_k : 0;
                const int se = is_sk1 ? k1_stg : half_k;
                const int8_t* a_p = l1_a_i8 + row0 * uint64_t(H);
                vec4_int acc[1][4];
                mls_1wave_bm16_kloop_ob_p3_slice(a_p, wb_p, valid_m, lane_id, band, 4 + band, smem_a, acc, H, sb, se);

                uint8_t* sk_base = reinterpret_cast<uint8_t*>(bf16_buf + (row0 + 16ull) * uint64_t(IH))
                                 + uint64_t(rem) * 4096ull;
                const uint64_t lane_ptr = reinterpret_cast<uint64_t>(sk_base) + uint64_t(lane_id) * 16ull;
                if (!is_sk1) {
                    if (r_ep < valid_m) {
                        asm volatile("global_store_dwordx4 %0, %1, off\n" :: "v"(lane_ptr + 0ull),    "v"(acc[0][0]) : "memory");
                        asm volatile("global_store_dwordx4 %0, %1, off\n" :: "v"(lane_ptr + 1024ull), "v"(acc[0][1]) : "memory");
                        asm volatile("global_store_dwordx4 %0, %1, off\n" :: "v"(lane_ptr + 2048ull), "v"(acc[0][2]) : "memory");
                        asm volatile("global_store_dwordx4 %0, %1, off\n" :: "v"(lane_ptr + 3072ull), "v"(acc[0][3]) : "memory");
                    }
                    asm volatile("s_waitcnt vmcnt(0)\n" ::: "memory");
                    (void)wave_atomic_add_u32(sk_l1_cnt + sub_tk, 1u);
                    continue;
                }
                wave_spin_ge_u32(sk_l1_cnt + sub_tk, 1u);
                if (r_ep < valid_m) {
                    intx4 p0, p1, p2, p3;
                    asm volatile("global_load_dwordx4 %0, %1, off glc\n" : "=&v"(p0) : "v"(lane_ptr + 0ull)    : "memory");
                    asm volatile("global_load_dwordx4 %0, %1, off glc\n" : "=&v"(p1) : "v"(lane_ptr + 1024ull) : "memory");
                    asm volatile("global_load_dwordx4 %0, %1, off glc\n" : "=&v"(p2) : "v"(lane_ptr + 2048ull) : "memory");
                    asm volatile("global_load_dwordx4 %0, %1, off glc\n" : "=&v"(p3) : "v"(lane_ptr + 3072ull) : "memory");
                    uint64_t as_rs = gld_u64(l1_a_sfrsum + row0 + uint64_t(r_ep));
                    __builtin_amdgcn_sched_barrier(0);
                    asm volatile("s_waitcnt vmcnt(0)\n" : "+v"(p0), "+v"(p1), "+v"(p2), "+v"(p3), "+v"(as_rs) :: "memory");
                    __builtin_amdgcn_sched_barrier(0);
                    f32x2_t bs_g[4], bs_u[4];
                    #pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        bs_g[r] = {wbs_p[cg_col + 2 * r], wbs_p[cg_col + 2 * r + 1]};
                        bs_u[r] = {wbs_p[cu_col + 2 * r], wbs_p[cu_col + 2 * r + 1]};
                    }
                    const float as = __uint_as_float(uint32_t(as_rs));
                    const f32x2_t as2 = {as, as};
                    const int32_t bias8 = int32_t(uint32_t(as_rs >> 32)) << 3;
                    u32x4_t pk;
                    #pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        int32_t g0 = acc[0][0][r] + p0[r], g1 = acc[0][1][r] + p1[r];
                        int32_t u0 = acc[0][2][r] + p2[r], u1 = acc[0][3][r] + p3[r];
                        g0 = g0 - g1; g1 = g1 - bias8;
                        u0 = u0 - u1; u1 = u1 - bias8;
                        f32x2_t gv = pk_mul_f32(pk_mul_f32(f32x2_t{float(g0), float(g1)}, as2), bs_g[r]);
                        f32x2_t uv = pk_mul_f32(pk_mul_f32(f32x2_t{float(u0), float(u1)}, as2), bs_u[r]);
                        pk[r] = cvt_pk_bf16(
                            swiglu_hw_t<kFastMath>(gv[0], uv[0], clamp_val),
                            swiglu_hw_t<kFastMath>(gv[1], uv[1], clamp_val));
                    }
                    gst_u32x4(bf16_buf + (row0 + uint64_t(r_ep)) * uint64_t(IH) + uint64_t(out_col), pk);
                }
            } else {
                for (int r0 = 0; r0 < valid_m; r0 += 16) {
                    const int vm = min(16, valid_m - r0);
                    const int8_t* a_p = l1_a_i8 + (row0 + uint64_t(r0)) * uint64_t(H);
                    vec4_int acc[1][4];
                    mls_1wave_bm16_kloop_ob_p3_slice(a_p, wb_p, vm, lane_id, band, 4 + band, smem_a, acc, H, 0, k1_stg);

                    if (r_ep < vm) {
                        f32x2_t bs_g[4], bs_u[4];
                        #pragma unroll
                        for (int r = 0; r < 4; ++r) {
                            bs_g[r] = {wbs_p[cg_col + 2 * r], wbs_p[cg_col + 2 * r + 1]};
                            bs_u[r] = {wbs_p[cu_col + 2 * r], wbs_p[cu_col + 2 * r + 1]};
                        }
                        uint64_t as_rs = gld_u64(l1_a_sfrsum + row0 + uint64_t(r0) + uint64_t(r_ep));
                        __builtin_amdgcn_sched_barrier(0);
                        asm volatile("s_waitcnt vmcnt(0)\n" : "+v"(as_rs) :: "memory");
                        __builtin_amdgcn_sched_barrier(0);
                        const float as = __uint_as_float(uint32_t(as_rs));
                        const f32x2_t as2 = {as, as};
                        const int32_t bias8 = int32_t(uint32_t(as_rs >> 32)) << 3;
                        u32x4_t pk;
                        #pragma unroll
                        for (int r = 0; r < 4; ++r) {
                            int32_t g0 = acc[0][0][r], g1 = acc[0][1][r];
                            int32_t u0 = acc[0][2][r], u1 = acc[0][3][r];
                            g0 = g0 - g1; g1 = g1 - bias8;
                            u0 = u0 - u1; u1 = u1 - bias8;
                            f32x2_t gv = pk_mul_f32(pk_mul_f32(f32x2_t{float(g0), float(g1)}, as2), bs_g[r]);
                            f32x2_t uv = pk_mul_f32(pk_mul_f32(f32x2_t{float(u0), float(u1)}, as2), bs_u[r]);
                            pk[r] = cvt_pk_bf16(
                                swiglu_hw_t<kFastMath>(gv[0], uv[0], clamp_val),
                                swiglu_hw_t<kFastMath>(gv[1], uv[1], clamp_val));
                        }
                        gst_u32x4(bf16_buf + (row0 + uint64_t(r0 + r_ep)) * uint64_t(IH) + uint64_t(out_col), pk);
                    }
                }
            }

            asm volatile("s_waitcnt vmcnt(0)\n" ::: "memory");
            const uint32_t prev_l1 = wave_atomic_add_u32(l1_done + pb, 1u);
            if (prev_l1 == uint32_t(n_l1_waves - 1)) {
                decode_fullrow_bf16_to_i8_sfrsum<1>(
                    bf16_buf + row0 * uint64_t(IH), q_buf + row0 * uint64_t(IH),
                    qs_sfrsum + row0, valid_m, 0, lane_id, IH);
                asm volatile("s_waitcnt vmcnt(0) lgkmcnt(0)\n" ::: "memory");
                __threadfence();
                (void)wave_atomic_add_u32(q_done + pb, 4u);
                (void)wave_atomic_add_u32(&loc->q_all_done, 1u);
                ++prof_q_cnt;
            }
        }
    }
    mls_prof_ts(P.prof_buf, 3);
    mls_prof_val(P.prof_buf, 10, uint64_t(prof_l1_cnt));

    // Phase 3: 1-wave BM=16 L2 GEMM (with Dynamic Split-K=2) + Direct BF16 P2P Combine (NO Phase 4!)
    {
        const int8_t*   w2_ob      = P.w2_ob_tmaj;
        const float*    w2s_ob     = P.w2s_ob;
        const int       n_blk_l2   = H >> 8;
        const int       n_l2_waves = H >> 6;  // 4 waves per 256-col L2 tile
        const int       k2_stg     = IH >> 6;
        const FastDivU32 div_l2w   = FastDivU32::unpack_u64(P.div_l2w_pk);
        int8_t*         l1_a_i8    = reinterpret_cast<int8_t*>(ld_u64_smem(&loc->l1_a_i8));
        const int8_t*   q_buf      = reinterpret_cast<const int8_t*>(ld_u64_smem(&loc->q_buf));
        const uint64_t* qs_sfrsum  = reinterpret_cast<const uint64_t*>(ld_u64_smem(&loc->qs_sfrsum));
        const uint32_t* l1_meta    = reinterpret_cast<const uint32_t*>(ld_u64_smem(&loc->l1_meta));
        uint32_t*       q_done     = reinterpret_cast<uint32_t*>(ld_u64_smem(&loc->q_done));
        uint32_t*       sk_l2_cnt  = reinterpret_cast<uint32_t*>(ld_u64_smem(&loc->local_comb_sc))
                                   + tot_blks * uint32_t(IH >> 5);
        const uint32_t  base_tasks = tot_blks * uint32_t(n_l2_waves);
        const uint32_t  tot_tasks  = use_sk2 ? (2u * base_tasks) : base_tasks;

        asm volatile("buffer_wbinvl1_vol\n" ::: "memory");
        bool all_q_ready = false;
        uint32_t l2_done_here = 0u;

        while (true) {
            const uint32_t tk = wave_atomic_add_u32(&loc->ticket_l2, 1u);
            if (tk >= tot_tasks) break;

            const bool     is_sk1 = use_sk2 && (tk >= base_tasks);
            const uint32_t sub_tk = is_sk1 ? (tk - base_tasks) : tk;
            ++prof_l2_cnt;
            const uint32_t pb     = __builtin_hcu_readfirstlane(div_l2w.div(sub_tk));
            const uint32_t rem    = __builtin_hcu_readfirstlane(sub_tk - pb * uint32_t(n_l2_waves));
            const uint32_t tile_n = rem >> 2;
            const int      band   = int(rem & 3u);
            const uint32_t e      = binsearch_epr_smem(loc->exp_blk_pref, pb, epr);
            uint32_t ep0, ep1, ec_u, er_u;
            ld_4_smem(loc->exp_blk_pref + e, loc->exp_blk_pref + e + 1,
                      loc->exp_cnt + e, loc->exp_row128 + e, ep0, ep1, ec_u, er_u);
            const uint32_t m_blk  = __builtin_hcu_readfirstlane(pb - ep0);
            const int32_t valid_m = __builtin_hcu_readfirstlane(min(128, int32_t(ec_u) - int32_t(m_blk) * 128));
            const uint64_t row0   = uint64_t(er_u) + uint64_t(m_blk) * 128ull;

            if (!all_q_ready) {
                if (wave_load_glc_u32(&loc->q_all_done) >= tot_blks) {
                    all_q_ready = true;
                } else {
                    wave_spin_ge_u32(q_done + pb, 4u);
                }
                asm volatile("buffer_wbinvl1_vol\n" ::: "memory");
            }

            const int8_t* w2_p  = w2_ob + (int64_t(e) * n_blk_l2 + tile_n) * (int64_t(k2_stg) * 8ll * 1024ll);
            const float*  w2s_p = w2s_ob + int64_t(e) * H + int64_t(tile_n) * 256;
            const int b0 = 2 * band;
            const int b1 = 2 * band + 1;

            if (use_sk2) {
                const int half_k = k2_stg >> 1;
                const int sb = is_sk1 ? half_k : 0;
                const int se = is_sk1 ? k2_stg : half_k;
                vec4_int acc[1][4];
                mls_1wave_bm16_kloop_ob_p3_slice(q_buf + row0 * uint64_t(IH), w2_p, valid_m, lane_id, b0, b1, smem_a, acc, IH, sb, se);

                // l1_a_i8[row0..row0+127] is 100% dead after q_done[pb]>=4; holds 128*H >= 64*H bytes!
                uint8_t* sk_base = reinterpret_cast<uint8_t*>(l1_a_i8 + row0 * uint64_t(H))
                                 + uint64_t(rem) * 4096ull;
                const uint64_t lane_ptr = reinterpret_cast<uint64_t>(sk_base) + uint64_t(lane_id) * 16ull;
                const int r_ep = lane_id & 15;
                if (!is_sk1) {
                    if (r_ep < valid_m) {
                        asm volatile("global_store_dwordx4 %0, %1, off\n" :: "v"(lane_ptr + 0ull),    "v"(acc[0][0]) : "memory");
                        asm volatile("global_store_dwordx4 %0, %1, off\n" :: "v"(lane_ptr + 1024ull), "v"(acc[0][1]) : "memory");
                        asm volatile("global_store_dwordx4 %0, %1, off\n" :: "v"(lane_ptr + 2048ull), "v"(acc[0][2]) : "memory");
                        asm volatile("global_store_dwordx4 %0, %1, off\n" :: "v"(lane_ptr + 3072ull), "v"(acc[0][3]) : "memory");
                    }
                    asm volatile("s_waitcnt vmcnt(0)\n" ::: "memory");
                    (void)wave_atomic_add_u32(sk_l2_cnt + sub_tk, 1u);
                    continue;
                }
                wave_spin_ge_u32(sk_l2_cnt + sub_tk, 1u);
                if (r_ep < valid_m) {
                    intx4 p0, p1, p2, p3;
                    asm volatile("global_load_dwordx4 %0, %1, off glc\n" : "=&v"(p0) : "v"(lane_ptr + 0ull)    : "memory");
                    asm volatile("global_load_dwordx4 %0, %1, off glc\n" : "=&v"(p1) : "v"(lane_ptr + 1024ull) : "memory");
                    asm volatile("global_load_dwordx4 %0, %1, off glc\n" : "=&v"(p2) : "v"(lane_ptr + 2048ull) : "memory");
                    asm volatile("global_load_dwordx4 %0, %1, off glc\n" : "=&v"(p3) : "v"(lane_ptr + 3072ull) : "memory");
                    __builtin_amdgcn_sched_barrier(0);
                    asm volatile("s_waitcnt vmcnt(0)\n" : "+v"(p0), "+v"(p1), "+v"(p2), "+v"(p3) :: "memory");
                    __builtin_amdgcn_sched_barrier(0);
                    #pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        acc[0][0][r] += p0[r];
                        acc[0][1][r] += p1[r];
                        acc[0][2][r] += p2[r];
                        acc[0][3][r] += p3[r];
                    }
                }
                decode_l2_epilogue_bf16_p2p<1>(
                    acc, qs_sfrsum + row0, w2s_p, l1_meta, peers_c, row0,
                    tile_n, valid_m, lane_id, b0, b1, H, topk);
                ++l2_done_here;
            } else {
                for (int r0 = 0; r0 < valid_m; r0 += 16) {
                    const int vm = min(16, valid_m - r0);
                    const uint64_t rbase = row0 + uint64_t(r0);
                    vec4_int acc[1][4];
                    mls_1wave_bm16_kloop_ob_p3_slice(q_buf + rbase * uint64_t(IH), w2_p, vm, lane_id, b0, b1, smem_a, acc, IH, 0, k2_stg);
                    decode_l2_epilogue_bf16_p2p<1>(
                        acc, qs_sfrsum + rbase, w2s_p, l1_meta, peers_c, rbase,
                        tile_n, vm, lane_id, b0, b1, H, topk);
                }
                ++l2_done_here;
            }
        }

        mls_prof_ts(P.prof_buf, 4);
        mls_prof_val(P.prof_buf, 11, uint64_t(prof_l2_cnt));
        if (l2_done_here > 0u) {
            hf_fence_system();
            (void)wave_atomic_add_u32(&loc->hf_words[HF_L2_DONE], l2_done_here);
        }
        if (sm_idx == 0u) {
            wave_spin_ge_u32(&loc->hf_words[HF_L2_DONE], base_tasks);
            rank_barrier_wave0(peers_u, P.rank, num_ranks, 1);
            wave_store_glc_u32(&loc->hf_words[HF_COMB_READY], 1u);
        } else {
            wave_spin_ge_u32(&loc->hf_words[HF_COMB_READY], 1u);
        }
        asm volatile("buffer_wbinvl1_vol\n" ::: "memory");
    }
    mls_prof_ts(P.prof_buf, 5);

    // Phase 5: Direct BF16 TopK-Sum + Non-Blocking Slot Retirement
    {
        const float* topk_w = reinterpret_cast<const float*>(ld_u64_smem(&loc->phase_args[7]));
        const FastDivU32 div_l2 = FastDivU32::unpack_u64(P.div_l2_pk);
        decode_phase5_bf16_topksum_wave(loc, my_c, topk_w, P.out_y, P.T, H, topk, div_l2, lane_id);

        hf_fence_system();
        mls_prof_ts(P.prof_buf, 6);
        const uint32_t prev = wave_atomic_add_u32(&loc->hf_words[HF_EXITED], 1u);
        if (prev == uint32_t(nblks - 1)) {
            if (lane_id == 0) {
                __hip_atomic_store(&my_mb->retired_epoch, ep,
                                   __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
            }
        }
        mls_prof_ts(P.prof_buf, 7);
    }
    (void)prof_q_cnt;
}

// ============================================================================
// KERNEL 2: Generic 4-Wave (256t) Decode Kernel (BM=16/32/64, 3-deep B, 8 KiB LDS)
//   - kBf16Combine=true : Direct BF16 P2P Combine (no Phase 4)
//   - kBf16Combine=false: INT8-Blk256 Combine (100% wire-compatible with Prefill!)
// ============================================================================
template <bool kBf16Combine, bool kFastMath>
__launch_bounds__(256, 6)
__global__ void w4a8_mls_decode_4w_kernel(const MlsFusedParams P)
{
    __shared__ __align__(256) char smem_a[8192];
    __shared__ uint32_t sm_ctl[4];
    __shared__ float    sm_wmax[4];
    __shared__ int32_t  sm_wsum[4];
    __shared__ float    sm_rscale;
    const int tid = int(threadIdx.x);
    const int nblks = int(gridDim.x);
    const int warp_id = __builtin_hcu_readfirstlane(tid >> 6);
    const int lane_id = tid & 63;
    LocalWorkHeader* const loc_g = P.loc;

    // Phase profile slots (DG_W4A8_MLS_PROF): 0 entry, 1 setup/pull-ready, 2 after pull,
    //   3 after L1, 4 after L2 loop, 5 after COMB_READY gate, 6 after phase5, 7 exit;
    //   8 sm_idx, 9 tot_blks, 10 l1 tasks, 11 l2 tasks.
    if (tid == 0) mls_prof_ts(P.prof_buf, 0);
    uint32_t sm_idx = 0u;
    uint64_t ep_cur = 0ull;
    if (P.prep_inline) {
        // Zero-spin D-A2: HIP stream serialization guarantees all CTAs of launch N-1 have
        // exited (and updated device_epoch & reset prep_quant_done=0) before launch N starts.
        // Thus device_epoch is immutable during launch N, so every CTA computes ep_cur = ep_old+1
        // immediately at t=0 without any prep_arrive 288-CTA spin barrier.
        LocalWorkHeader* loc = loc_g;
        asm volatile("s_dcache_inv\n\ts_waitcnt lgkmcnt(0)\n" ::: "memory");
        sm_idx = uint32_t(blockIdx.x);
        ep_cur = ld_u64_smem(&loc->device_epoch) + 1ull;
        const int num_ranks = P.num_ranks;
        if (sm_idx == 0u) {
            if (ep_cur > 2ull && tid < num_ranks) {
                const uint64_t need = ep_cur - 2ull;
                while (__hip_atomic_load(&loc->peers_mb[tid]->retired_epoch,
                                         __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) < need) {
                    __builtin_amdgcn_s_sleep(1);
                }
            }
            __syncthreads();
            const uint32_t max_blks = loc->max_blks;
            uint32_t* blk_arr = loc->blk_arrived;
            uint32_t* l1_dn   = loc->l1_done;
            uint32_t* q_dn    = loc->q_done;
            for (uint32_t i = uint32_t(tid); i < max_blks; i += 256u) {
                blk_arr[i] = 0u;
                l1_dn[i]   = 0u;
                q_dn[i]    = 0u;
            }
            const int num_experts = num_ranks * P.epr;
            for (int i = tid; i < num_experts; i += 256) {
                loc->send_cnt[i] = 0u;
            }
            // Clear all hf_words EXCEPT HF_PULL_READY (which is epoch-stamped to ep_cur).
            if (tid < 16 && tid != HF_PULL_READY) loc->hf_words[tid] = 0u;
            if (tid == 0) {
                loc->ticket_l1  = 0u;
                loc->ticket_l2  = 0u;
                loc->req_head   = 0u;
                loc->q_all_done = 0u;
            }
            __threadfence();
            __syncthreads();
        } else {
            const int Tq = P.T;
            if (Tq > 0) {
                const uint32_t qslot = uint32_t((ep_cur - 1ull) & 1ull);
                uint8_t* slot_base = reinterpret_cast<uint8_t*>(ld_u64_smem(&loc->slot_my_u[qslot]));
                const uint16_t* prep_x  = P.prep_x;
                const void* prep_ti     = P.prep_topk_idx;
                const void* prep_tw     = P.prep_topk_w;
                int8_t*   out_i8   = reinterpret_cast<int8_t*>(slot_base + P.u_off.off_in_i8);
                uint64_t* out_sfr  = reinterpret_cast<uint64_t*>(slot_base + P.u_off.off_in_sfrsum);
                float*    out_sc   = reinterpret_cast<float*>(slot_base + P.u_off.off_in_sf);
                int64_t*  out_ti   = reinterpret_cast<int64_t*>(slot_base + P.u_off.off_in_topk_idx);
                float*    out_tw   = reinterpret_cast<float*>(slot_base + P.u_off.off_in_topk_w);
                const bool i64 = (P.prep_flags & 1) != 0;
                const bool wbf = (P.prep_flags & 2) != 0;
                uint32_t rows_done = 0u;
                while (true) {
                    if (tid == 0) {
                        sm_ctl[0] = (__hip_atomic_load(&loc->prep_arrive, __ATOMIC_RELAXED,
                                                       __HIP_MEMORY_SCOPE_AGENT) < uint32_t(Tq))
                                  ? atomicAdd(&loc->prep_arrive, 1u) : uint32_t(Tq);
                    }
                    __syncthreads();
                    const uint32_t row = __builtin_hcu_readfirstlane(sm_ctl[0]);
                    __syncthreads();
                    if (row >= uint32_t(Tq)) break;
                    if (rows_done == 0u) {
                        if (ep_cur > 2ull && tid < num_ranks) {
                            const uint64_t need = ep_cur - 2ull;
                            while (__hip_atomic_load(&loc->peers_mb[tid]->retired_epoch,
                                                     __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) < need) {
                                __builtin_amdgcn_s_sleep(1);
                            }
                        }
                        __syncthreads();
                    }
                    if (i64) {
                        if (wbf) mls_preprocess_one_row<256, true, true>(
                            prep_x, prep_ti, prep_tw, out_i8, out_sfr, out_sc, out_ti, out_tw,
                            sm_wmax, sm_wsum, sm_rscale, int(row), P.H, P.topk);
                        else mls_preprocess_one_row<256, true, false>(
                            prep_x, prep_ti, prep_tw, out_i8, out_sfr, out_sc, out_ti, out_tw,
                            sm_wmax, sm_wsum, sm_rscale, int(row), P.H, P.topk);
                    } else {
                        if (wbf) mls_preprocess_one_row<256, false, true>(
                            prep_x, prep_ti, prep_tw, out_i8, out_sfr, out_sc, out_ti, out_tw,
                            sm_wmax, sm_wsum, sm_rscale, int(row), P.H, P.topk);
                        else mls_preprocess_one_row<256, false, false>(
                            prep_x, prep_ti, prep_tw, out_i8, out_sfr, out_sc, out_ti, out_tw,
                            sm_wmax, sm_wsum, sm_rscale, int(row), P.H, P.topk);
                    }
                    __syncthreads();
                    ++rows_done;
                }
                if (rows_done > 0u) {
                    hf_fence_system();
                    __syncthreads();
                    if (tid == 0) {
                        __hip_atomic_fetch_add(&loc->prep_quant_done, rows_done,
                                               __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
                    }
                }
            }
        }
    } else {
        if (tid == 0) {
            sm_ctl[0] = __hip_atomic_fetch_add(&loc_g->hf_words[HF_ENTRY_ID], 1u,
                                               __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        }
        __syncthreads();
        sm_idx = __builtin_hcu_readfirstlane(sm_ctl[0]);
        asm volatile("s_dcache_inv\n\ts_waitcnt lgkmcnt(0)\n" ::: "memory");
        ep_cur = ld_u64_smem(&loc_g->device_epoch);
    }

    // Phase 0-1B + Phase 2B (scoped so MlsFusedParams P does not stay live into GEMM phases!)
    uint32_t tot_blks = 0u;
    {
        LocalWorkHeader* loc = loc_g;
        const uint64_t ep = ep_cur;
        const uint32_t slot = uint32_t((ep - 1ull) & 1ull);
        uint8_t* const* peers_u = reinterpret_cast<uint8_t* const*>(ld_u64_smem(&loc->slot_peers_u[slot]));
        uint8_t* const* peers_c = reinterpret_cast<uint8_t* const*>(ld_u64_smem(&loc->slot_peers_c[slot]));
        const uint8_t*  my_c    = reinterpret_cast<const uint8_t*>(ld_u64_smem(&loc->slot_my_c[slot]));
        HangFixMailbox* my_mb   = reinterpret_cast<HangFixMailbox*>(ld_u64_smem(&loc->my_mb));

        if (sm_idx == 0u) {
            decode_setup_phase01<256>(P, loc, ep, peers_u, peers_c, my_c, my_mb, tid, lane_id, smem_a);
        } else {
            if (tid == 0) {
                while (__hip_atomic_load(&loc->hf_words[HF_PULL_READY],
                                         __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) < uint32_t(ep)) {
                    __builtin_amdgcn_s_sleep(4);
                }
            }
            __syncthreads();
        }
        if (tid == 0) mls_prof_ts(P.prof_buf, 1);
        asm volatile("s_dcache_inv\n\ts_waitcnt lgkmcnt(0)\n" ::: "memory");

        tot_blks = ld_u32_smem(&loc->hf_words[HF_TOT_BLKS]);
        if (tid == 0) {
            mls_prof_val(P.prof_buf, 8, uint64_t(sm_idx));
            mls_prof_val(P.prof_buf, 9, uint64_t(tot_blks));
        }
        const uint32_t recv_total_u = ld_u32_smem(&loc->hf_words[HF_RECV_TOT]);
        const int num_ranks         = P.num_ranks;
        const int active_etot       = num_ranks * P.epr;
        const FastDivU32 div_nr     = FastDivU32::unpack_u64(P.div_nr_pk);

        // Phase 2B: All 4 warps of every CTA dynamically pull in parallel (zero barrier)
        decode_pull_1wave_loop(loc, peers_u, P.u_off, num_ranks, active_etot, P.H, recv_total_u, div_nr, lane_id);
        __syncthreads();
        asm volatile("buffer_wbinvl1_vol\n" ::: "memory");
    }
    if (tid == 0) mls_prof_ts(P.prof_buf, 2);

    // Phase 2C-2D: 4-wave adaptive BM=16/32/64 L1 GEMM + Inline 4-wave Quant
    uint32_t prof_l1_cnt = 0u, prof_l2_cnt = 0u;
    {
        LocalWorkHeader* loc = loc_g;
        const int8_t*   w13_ob      = reinterpret_cast<const int8_t*>(ld_u64_smem(&loc->phase_args[0]));
        const float*    w13s_tmaj   = reinterpret_cast<const float*>(ld_u64_smem(&loc->phase_args[1]));
        const float     clamp_val   = __uint_as_float(uint32_t(ld_u64_smem(&loc->phase_args[10]) >> 32));
        const int       epr         = int(uint32_t(ld_u64_smem(&loc->phase_args[13])));
        const uint64_t  h_ih        = ld_u64_smem(&loc->phase_args[15]);
        const int       H           = int(uint32_t(h_ih));
        const int       IH          = int(uint32_t(h_ih >> 32));
        const int       n_blk_l1    = IH >> 7;
        const int       k1_stg      = H >> 6;
        const FastDivU32 div_l1     = FastDivU32::unpack_u64(ld_u64_smem(&loc->phase_args[16]));
        const int8_t*   l1_a_i8     = reinterpret_cast<const int8_t*>(ld_u64_smem(&loc->l1_a_i8));
        const uint64_t* l1_a_sfrsum = reinterpret_cast<const uint64_t*>(ld_u64_smem(&loc->l1_a_sfrsum));
        uint16_t*       bf16_buf    = reinterpret_cast<uint16_t*>(ld_u64_smem(&loc->bf16_buf));
        int8_t*         q_buf       = reinterpret_cast<int8_t*>(ld_u64_smem(&loc->q_buf));
        uint64_t*       qs_sfrsum   = reinterpret_cast<uint64_t*>(ld_u64_smem(&loc->qs_sfrsum));
        uint32_t*       blk_arrived = reinterpret_cast<uint32_t*>(ld_u64_smem(&loc->blk_arrived));
        uint32_t*       l1_done     = reinterpret_cast<uint32_t*>(ld_u64_smem(&loc->l1_done));
        uint32_t*       q_done      = reinterpret_cast<uint32_t*>(ld_u64_smem(&loc->q_done));
        const int l1_bands[2]       = {warp_id, 4 + warp_id};
        const uint32_t tot_tasks    = tot_blks * uint32_t(n_blk_l1);

        while (true) {
            if (tid == 0) sm_ctl[0] = atomicAdd(&loc->ticket_l1, 1u);
            __syncthreads();
            const uint32_t tk = __builtin_hcu_readfirstlane(sm_ctl[0]);
            if (tk >= tot_tasks) break;
            ++prof_l1_cnt;

            const uint32_t pb    = __builtin_hcu_readfirstlane(div_l1.div(tk));
            const uint32_t n_blk = __builtin_hcu_readfirstlane(tk - pb * uint32_t(n_blk_l1));
            const uint32_t e     = binsearch_epr_smem(loc->exp_blk_pref, pb, epr);
            uint32_t ep0, ep1, ec_u, er_u;
            ld_4_smem(loc->exp_blk_pref + e, loc->exp_blk_pref + e + 1,
                      loc->exp_cnt + e, loc->exp_row128 + e, ep0, ep1, ec_u, er_u);
            const uint32_t m_blk  = __builtin_hcu_readfirstlane(pb - ep0);
            const int32_t valid_m = __builtin_hcu_readfirstlane(min(128, int32_t(ec_u) - int32_t(m_blk) * 128));
            const uint64_t row0   = uint64_t(er_u) + uint64_t(m_blk) * 128ull;

            if (tid == 0) {
                uint32_t waited = 0u;
                while (ld_u32_glc(blk_arrived + pb) < uint32_t(valid_m)) {
                    waited = 1u;
                    __builtin_amdgcn_s_sleep(2);
                }
                sm_ctl[1] = waited;
            }
            __syncthreads();
            if (__builtin_hcu_readfirstlane(sm_ctl[1])) {
                asm volatile("buffer_wbinvl1_vol\n" ::: "memory");
            }

            const int8_t* wb_p  = w13_ob + (int64_t(e) * n_blk_l1 + n_blk) * (int64_t(k1_stg) * 8ll * 1024ll);
            const float*  wbs_p = w13s_tmaj + (int64_t(e) * n_blk_l1 + n_blk) * 256ll;

            // Load weight scales INSIDE l1_store (after K-loop) so bs_g/bs_u do not consume 16 VGPRs during K-loop!
            auto l1_store = [&](auto& acc, uint64_t rbase, int vm) {
                constexpr int MT = sizeof(acc) / sizeof(acc[0]);
                int r_ep = lane_id & 15, cg_ep = lane_id >> 4;
                asm volatile("" : "+v"(r_ep), "+v"(cg_ep) :: "memory");
                const int cg_col  = warp_id * 32 + cg_ep * 8;
                const int cu_col  = (4 + warp_id) * 32 + cg_ep * 8;
                const int out_col = int(n_blk) * 128 + warp_id * 32 + cg_ep * 8;
                f32x2_t bs_g[4], bs_u[4];
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    bs_g[r] = {wbs_p[cg_col + 2 * r], wbs_p[cg_col + 2 * r + 1]};
                    bs_u[r] = {wbs_p[cu_col + 2 * r], wbs_p[cu_col + 2 * r + 1]};
                }
                #pragma unroll
                for (int mi = 0; mi < MT; ++mi) {
                    const int row = mi * 16 + r_ep;
                    if (row < vm) {
                        uint64_t as_rs = gld_u64(l1_a_sfrsum + rbase + uint64_t(row));
                        __builtin_amdgcn_sched_barrier(0);
                        asm volatile("s_waitcnt vmcnt(0)\n" : "+v"(as_rs) :: "memory");
                        __builtin_amdgcn_sched_barrier(0);
                        const float as = __uint_as_float(uint32_t(as_rs));
                        const f32x2_t as2 = {as, as};
                        const int32_t bias8 = int32_t(uint32_t(as_rs >> 32)) << 3;
                        u32x4_t pk;
                        #pragma unroll
                        for (int r = 0; r < 4; ++r) {
                            int32_t g0 = acc[mi][0][r], g1 = acc[mi][1][r];
                            int32_t u0 = acc[mi][2][r], u1 = acc[mi][3][r];
                            g0 = g0 - g1; g1 = g1 - bias8;
                            u0 = u0 - u1; u1 = u1 - bias8;
                            f32x2_t gv = pk_mul_f32(pk_mul_f32(f32x2_t{float(g0), float(g1)}, as2), bs_g[r]);
                            f32x2_t uv = pk_mul_f32(pk_mul_f32(f32x2_t{float(u0), float(u1)}, as2), bs_u[r]);
                            pk[r] = cvt_pk_bf16(
                                swiglu_hw_t<kFastMath>(gv[0], uv[0], clamp_val),
                                swiglu_hw_t<kFastMath>(gv[1], uv[1], clamp_val));
                        }
                        gst_u32x4(bf16_buf + (rbase + uint64_t(row)) * uint64_t(IH) + uint64_t(out_col), pk);
                    }
                }
            };

            for (int r0 = 0; r0 < valid_m; r0 += 64) {
                const int vm = min(64, valid_m - r0);
                const uint64_t rbase = row0 + uint64_t(r0);
                const int8_t* a_p = l1_a_i8 + rbase * uint64_t(H);
                if (vm <= 16) {
                    vec4_int acc[1][4];
                    mls_4wave_kloop_ob_p3<16>(a_p, wb_p, vm, warp_id, lane_id, l1_bands, smem_a, acc, H);
                    l1_store(acc, rbase, vm);
                } else if (vm <= 32) {
                    vec4_int acc[2][4];
                    mls_4wave_kloop_ob_p3<32>(a_p, wb_p, vm, warp_id, lane_id, l1_bands, smem_a, acc, H);
                    l1_store(acc, rbase, vm);
                } else {
                    vec4_int acc[4][4];
                    mls_4wave_kloop_ob_p3<64>(a_p, wb_p, vm, warp_id, lane_id, l1_bands, smem_a, acc, H);
                    l1_store(acc, rbase, vm);
                }
                if (r0 + 64 < valid_m) __syncthreads();
            }

            asm volatile("s_waitcnt vmcnt(0)\n" ::: "memory");
            __syncthreads();
            if (tid == 0) {
                const uint32_t prev = atomicAdd(l1_done + pb, 1u);
                sm_ctl[1] = (prev == uint32_t(n_blk_l1 - 1)) ? 1u : 0u;
            }
            __syncthreads();
            const uint32_t do_q = __builtin_hcu_readfirstlane(sm_ctl[1]);
            if (do_q) {
                decode_fullrow_bf16_to_i8_sfrsum<4>(
                    bf16_buf + row0 * uint64_t(IH), q_buf + row0 * uint64_t(IH),
                    qs_sfrsum + row0, valid_m, warp_id, lane_id, IH);
                asm volatile("s_waitcnt vmcnt(0) lgkmcnt(0)\n" ::: "memory");
            }
            __syncthreads();
            if (do_q && tid == 0) {
                __threadfence();
                __hip_atomic_fetch_add(q_done + pb, 4u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
                __hip_atomic_fetch_add(&loc->q_all_done, 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
            }
        }
    }
    if (tid == 0) {
        mls_prof_ts(P.prof_buf, 3);
        mls_prof_val(P.prof_buf, 10, uint64_t(prof_l1_cnt));
    }

    // Phase 3: 4-wave adaptive BM=16/32/64 L2 GEMM
    {
        LocalWorkHeader* loc = loc_g;
        const int8_t*   w2_ob         = reinterpret_cast<const int8_t*>(ld_u64_smem(&loc->phase_args[2]));
        const float*    w2s_ob        = reinterpret_cast<const float*>(ld_u64_smem(&loc->phase_args[3]));
        uint8_t* const* peers_u       = reinterpret_cast<uint8_t* const*>(ld_u64_smem(&loc->phase_args[4]));
        uint8_t* const* peers_c       = reinterpret_cast<uint8_t* const*>(ld_u64_smem(&loc->phase_args[5]));
        const uint64_t  rnr           = ld_u64_smem(&loc->phase_args[9]);
        const int       rank          = int(uint32_t(rnr));
        const int       num_ranks     = int(uint32_t(rnr >> 32));
        const uint64_t  epr_tk        = ld_u64_smem(&loc->phase_args[13]);
        const int       epr           = int(uint32_t(epr_tk));
        const int       topk          = int(uint32_t(epr_tk >> 32));
        const uint64_t  h_ih          = ld_u64_smem(&loc->phase_args[15]);
        const int       H             = int(uint32_t(h_ih));
        const int       IH            = int(uint32_t(h_ih >> 32));
        const int       n_blk_l2      = H >> 8;
        const int       k2_stg        = IH >> 6;
        const FastDivU32 div_l2       = FastDivU32::unpack_u64(ld_u64_smem(&loc->phase_args[17]));
        const int8_t*   q_buf         = reinterpret_cast<const int8_t*>(ld_u64_smem(&loc->q_buf));
        const uint64_t* qs_sfrsum     = reinterpret_cast<const uint64_t*>(ld_u64_smem(&loc->qs_sfrsum));
        const uint32_t* l1_meta       = reinterpret_cast<const uint32_t*>(ld_u64_smem(&loc->l1_meta));
        float*          l_comb_sc_ptr = reinterpret_cast<float*>(ld_u64_smem(&loc->local_comb_sc));
        uint32_t*       q_done        = reinterpret_cast<uint32_t*>(ld_u64_smem(&loc->q_done));
        const int l2_bands[2]         = {2 * warp_id, 2 * warp_id + 1};
        const uint32_t tot_tasks      = tot_blks * uint32_t(n_blk_l2);

        asm volatile("buffer_wbinvl1_vol\n" ::: "memory");
        bool all_q_ready = false;
        uint32_t l2_done_here = 0u;

        while (true) {
            if (tid == 0) sm_ctl[0] = atomicAdd(&loc->ticket_l2, 1u);
            s_bar_lgkm();
            const uint32_t tk = __builtin_hcu_readfirstlane(sm_ctl[0]);
            if (tk >= tot_tasks) break;
            ++prof_l2_cnt;

            const uint32_t pb     = __builtin_hcu_readfirstlane(div_l2.div(tk));
            const uint32_t tile_n = __builtin_hcu_readfirstlane(tk - pb * uint32_t(n_blk_l2));
            const uint32_t e      = binsearch_epr_smem(loc->exp_blk_pref, pb, epr);
            uint32_t ep0, ep1, ec_u, er_u;
            ld_4_smem(loc->exp_blk_pref + e, loc->exp_blk_pref + e + 1,
                      loc->exp_cnt + e, loc->exp_row128 + e, ep0, ep1, ec_u, er_u);
            const uint32_t m_blk  = __builtin_hcu_readfirstlane(pb - ep0);
            const int32_t valid_m = __builtin_hcu_readfirstlane(min(128, int32_t(ec_u) - int32_t(m_blk) * 128));
            const uint64_t row0   = uint64_t(er_u) + uint64_t(m_blk) * 128ull;

            if (!all_q_ready) {
                if (tid == 0) {
                    uint32_t flg = 0u;
                    if (__hip_atomic_load(&loc->q_all_done, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) >= tot_blks) {
                        flg = 2u;
                    } else {
                        while (__hip_atomic_load(q_done + pb, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) < 4u) {
                            flg = 1u;
                            __builtin_amdgcn_s_sleep(2);
                        }
                    }
                    sm_ctl[1] = flg;
                }
                s_bar_lgkm();
                const uint32_t flg = __builtin_hcu_readfirstlane(sm_ctl[1]);
                if (flg) {
                    asm volatile("buffer_wbinvl1_vol\n" ::: "memory");
                    if (flg == 2u) all_q_ready = true;
                }
            }

            const int8_t* w2_p  = w2_ob + (int64_t(e) * n_blk_l2 + tile_n) * (int64_t(k2_stg) * 8ll * 1024ll);
            const float*  w2s_p = w2s_ob + int64_t(e) * H + int64_t(tile_n) * 256;

            for (int r0 = 0; r0 < valid_m; r0 += 64) {
                const int vm = min(64, valid_m - r0);
                const uint64_t rbase = row0 + uint64_t(r0);
                const int8_t* q_p = q_buf + rbase * uint64_t(IH);
                const uint64_t* qs_p = qs_sfrsum + rbase;
                if (vm <= 16) {
                    vec4_int acc[1][4];
                    mls_4wave_kloop_ob_p3<16>(q_p, w2_p, vm, warp_id, lane_id, l2_bands, smem_a, acc, IH);
                    if constexpr (kBf16Combine) {
                        decode_l2_epilogue_bf16_p2p_coalesced<1>(
                            acc, qs_p, w2s_p, l1_meta, peers_c, rbase,
                            tile_n, vm, tid, lane_id, l2_bands[0], l2_bands[1], smem_a, H, topk);
                    } else {
                        decode_l2_epilogue_i8_blk256_8k<16>(
                            acc, qs_p, w2s_p, peers_c, l1_meta, l_comb_sc_ptr,
                            rbase, tile_n, vm, tid, warp_id, lane_id, l2_bands, smem_a, H, topk);
                    }
                } else if (vm <= 32) {
                    vec4_int acc[2][4];
                    mls_4wave_kloop_ob_p3<32>(q_p, w2_p, vm, warp_id, lane_id, l2_bands, smem_a, acc, IH);
                    if constexpr (kBf16Combine) {
                        decode_l2_epilogue_bf16_p2p_coalesced<2>(
                            acc, qs_p, w2s_p, l1_meta, peers_c, rbase,
                            tile_n, vm, tid, lane_id, l2_bands[0], l2_bands[1], smem_a, H, topk);
                    } else {
                        decode_l2_epilogue_i8_blk256_8k<32>(
                            acc, qs_p, w2s_p, peers_c, l1_meta, l_comb_sc_ptr,
                            rbase, tile_n, vm, tid, warp_id, lane_id, l2_bands, smem_a, H, topk);
                    }
                } else {
                    vec4_int acc[4][4];
                    mls_4wave_kloop_ob_p3<64>(q_p, w2_p, vm, warp_id, lane_id, l2_bands, smem_a, acc, IH);
                    if constexpr (kBf16Combine) {
                        decode_l2_epilogue_bf16_p2p_coalesced<4>(
                            acc, qs_p, w2s_p, l1_meta, peers_c, rbase,
                            tile_n, vm, tid, lane_id, l2_bands[0], l2_bands[1], smem_a, H, topk);
                    } else {
                        decode_l2_epilogue_i8_blk256_8k<64>(
                            acc, qs_p, w2s_p, peers_c, l1_meta, l_comb_sc_ptr,
                            rbase, tile_n, vm, tid, warp_id, lane_id, l2_bands, smem_a, H, topk);
                    }
                }
                if (r0 + 64 < valid_m) __syncthreads();
            }
            ++l2_done_here;
        }
        if (tid == 0) {
            mls_prof_ts(P.prof_buf, 4);
            mls_prof_val(P.prof_buf, 11, uint64_t(prof_l2_cnt));
        }

        if (l2_done_here > 0u) {
            hf_fence_system();
            __syncthreads();
            if (tid == 0) {
                __hip_atomic_fetch_add(&loc->hf_words[HF_L2_DONE], l2_done_here,
                                       __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
            }
        }
        if constexpr (kBf16Combine) {
            if (sm_idx == 0u) {
                if (tid == 0) {
                    while (__hip_atomic_load(&loc->hf_words[HF_L2_DONE],
                                             __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) < tot_tasks) {
                        __builtin_amdgcn_s_sleep(1);
                    }
                }
                __syncthreads();
                rank_barrier_wave0(peers_u, rank, num_ranks, 1);
                __syncthreads();
                if (tid == 0) {
                    __hip_atomic_store(&loc->hf_words[HF_COMB_READY], 1u,
                                       __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
                }
            }
            if (tid == 0) {
                while (__hip_atomic_load(&loc->hf_words[HF_COMB_READY],
                                         __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) == 0u) {
                    __builtin_amdgcn_s_sleep(1);
                }
            }
            __syncthreads();
            asm volatile("buffer_wbinvl1_vol\n" ::: "memory");
        } else {
            if (tid == 0) {
                while (__hip_atomic_load(&loc->hf_words[HF_L2_DONE],
                                         __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) < tot_tasks) {
                    __builtin_amdgcn_s_sleep(2);
                }
            }
            __syncthreads();
            asm volatile("buffer_wbinvl1_vol\n" ::: "memory");
        }
        if constexpr (kBf16Combine) {
            if (tid == 0) mls_prof_ts(P.prof_buf, 5);
        }
    }

    // Phase 4 (ONLY for kBf16Combine == false: PD-colocated INT8-Blk256 comb_sc Push)
    if constexpr (!kBf16Combine) {
        LocalWorkHeader* loc = loc_g;
        uint8_t* const* peers_u = reinterpret_cast<uint8_t* const*>(ld_u64_smem(&loc->phase_args[4]));
        uint8_t* const* peers_c = reinterpret_cast<uint8_t* const*>(ld_u64_smem(&loc->phase_args[5]));
        const uint64_t rnr = ld_u64_smem(&loc->phase_args[9]);
        const int rank = int(uint32_t(rnr));
        const int num_ranks = int(uint32_t(rnr >> 32));
        const uint64_t epr_tk = ld_u64_smem(&loc->phase_args[13]);
        const int epr = int(uint32_t(epr_tk));
        const int topk = int(uint32_t(epr_tk >> 32));
        const int H = int(uint32_t(ld_u64_smem(&loc->phase_args[15])));
        const int n_blk_l2 = H >> 8;
        const uint64_t comb_sc_off = ld_u64_smem(&loc->phase_args[14]);
        const uint32_t* l1_meta_ptr = reinterpret_cast<const uint32_t*>(ld_u64_smem(&loc->l1_meta));
        const float* l_comb_sc_ptr = reinterpret_cast<const float*>(ld_u64_smem(&loc->local_comb_sc));
        uint64_t* s_peers_c = reinterpret_cast<uint64_t*>(smem_a);
        if (tid < num_ranks) s_peers_c[tid] = reinterpret_cast<uint64_t>(peers_c[tid]) + comb_sc_off;
        __syncthreads();

        const int half_id = tid >> 5, lane32 = tid & 31;
        uint32_t sc_done_here = 0u;
        while (true) {
            if (tid == 0) {
                sm_ctl[0] = __hip_atomic_fetch_add(&loc->hf_words[HF_SC_TICKET], 1u,
                                                   __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            }
            __syncthreads();
            const uint32_t pb = __builtin_hcu_readfirstlane(sm_ctl[0]);
            __syncthreads();
            if (pb >= tot_blks) break;

            const uint32_t e = binsearch_epr_smem(loc->exp_blk_pref, pb, epr);
            uint32_t ep0, ep1, ec_u, er_u;
            ld_4_smem(loc->exp_blk_pref + e, loc->exp_blk_pref + e + 1,
                      loc->exp_cnt + e, loc->exp_row128 + e, ep0, ep1, ec_u, er_u);
            const uint32_t m_blk  = __builtin_hcu_readfirstlane(pb - ep0);
            const int32_t valid_m = __builtin_hcu_readfirstlane(min(128, int32_t(ec_u) - int32_t(m_blk) * 128));
            const int32_t row0    = int32_t(er_u + m_blk * 128u);
            for (int r = half_id; r < valid_m; r += 8) {
                const int prow = row0 + r;
                const uint32_t meta = l1_meta_ptr[prow];
                const int dst_r   = int(meta >> kMetaRankShift);
                const int dst_tok = int((meta >> kMetaTokShift) & kMetaTokMask);
                const int dst_k   = int(meta & kMetaKMask);
                for (int blk = lane32; blk < n_blk_l2; blk += 32) {
                    float sc = gld_f32(l_comb_sc_ptr + int64_t(prow) * n_blk_l2 + blk);
                    __builtin_amdgcn_sched_barrier(0);
                    asm volatile("s_waitcnt vmcnt(0)\n" : "+v"(sc) :: "memory");
                    __builtin_amdgcn_sched_barrier(0);
                    const uint64_t addr = s_peers_c[dst_r] +
                        uint64_t((int64_t(dst_tok) * topk + dst_k) * n_blk_l2 + blk) * 4ull;
                    asm volatile("global_store_dword %0, %1, off glc slc\n"
                                 :: "v"(addr), "v"(sc) : "memory");
                }
            }
            ++sc_done_here;
        }
        if (sc_done_here > 0u) {
            hf_fence_system();
            __syncthreads();
            if (tid == 0) {
                __hip_atomic_fetch_add(&loc->hf_words[HF_SC_DONE], sc_done_here,
                                       __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
            }
        }
        if (sm_idx == 0u) {
            if (tid == 0) {
                while (__hip_atomic_load(&loc->hf_words[HF_SC_DONE],
                                         __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) < tot_blks) {
                    __builtin_amdgcn_s_sleep(2);
                }
            }
            __syncthreads();
            rank_barrier_wave0(peers_u, rank, num_ranks, 1);
            __syncthreads();
            if (tid == 0) {
                __hip_atomic_store(&loc->hf_words[HF_COMB_READY], 1u,
                                   __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
            }
        }
        if (tid == 0) {
            while (__hip_atomic_load(&loc->hf_words[HF_COMB_READY],
                                     __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) == 0u) {
                __builtin_amdgcn_s_sleep(2);
            }
        }
        __syncthreads();
        asm volatile("buffer_wbinvl1_vol\n" ::: "memory");
        if constexpr (!kBf16Combine) {
            if (tid == 0) mls_prof_ts(P.prof_buf, 5);
        }
    }

    // Phase 5: TopK-Sum + Non-Blocking Slot Retirement
    {
        LocalWorkHeader* loc = loc_g;
        const uint8_t* my_c      = reinterpret_cast<const uint8_t*>(ld_u64_smem(&loc->phase_args[6]));
        const float*   topk_w    = reinterpret_cast<const float*>(ld_u64_smem(&loc->phase_args[7]));
        uint16_t*      out_y     = reinterpret_cast<uint16_t*>(ld_u64_smem(&loc->phase_args[8]));
        const int      T         = int(uint32_t(ld_u64_smem(&loc->phase_args[10])));
        const int      topk      = int(uint32_t(ld_u64_smem(&loc->phase_args[13]) >> 32));
        const uint64_t comb_sc_off = ld_u64_smem(&loc->phase_args[14]);
        const int      H         = int(uint32_t(ld_u64_smem(&loc->phase_args[15])));
        const FastDivU32 div_l2  = FastDivU32::unpack_u64(ld_u64_smem(&loc->phase_args[17]));
        if constexpr (kBf16Combine) {
            decode_phase5_bf16_topksum_wave(loc, my_c, topk_w, out_y, T, H, topk, div_l2, lane_id);
        } else {
            const int8_t*  my_comb_i8 = reinterpret_cast<const int8_t*>(my_c);
            const float*   my_comb_sc = reinterpret_cast<const float*>(my_c + comb_sc_off);
            const int      n_blk_l2   = H >> 8;
            const int      n_chunks   = H >> 4;
            constexpr uint32_t kK3Chunk = 256u;
            const uint32_t tot = uint32_t(T) * uint32_t(n_chunks);
            const uint32_t n_k3_chunks = (tot + kK3Chunk - 1u) / kK3Chunk;
            const int last_k = topk - 1;

            while (true) {
                if (tid == 0) {
                    sm_ctl[0] = __hip_atomic_fetch_add(&loc->hf_words[HF_K3_TICKET], 1u,
                                                       __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                }
                __syncthreads();
                const uint32_t ck = __builtin_hcu_readfirstlane(sm_ctl[0]);
                __syncthreads();
                if (ck >= n_k3_chunks) break;

                const uint32_t i0 = ck * kK3Chunk;
                const uint32_t i1 = min(tot, i0 + kK3Chunk);
                for (uint32_t idx = i0 + uint32_t(tid); idx < i1; idx += 256u) {
                    const uint32_t q16 = idx >> 4;
                    const uint32_t r16 = idx & 15u;
                    const int tok = int(div_l2.div(q16));
                    const int blk = int(q16) - tok * n_blk_l2;
                    const int col = ((blk << 4) | int(r16)) * 16;
                    const int64_t tok_k_base = int64_t(tok) * topk;

                    f32x2_t acc[8];
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) acc[i] = {0.0f, 0.0f};

                    float scA[4], scB[4], wA[4], wB[4];
                    intx4 qA[4], qB[4];
                    auto load_grp = [&](int k_start, float (&sc)[4], float (&ww)[4], intx4 (&qq)[4]) {
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            const int64_t tk_i = tok_k_base + min(k_start + i, last_k);
                            sc[i] = gld_f32(my_comb_sc + tk_i * n_blk_l2 + blk);
                            ww[i] = gld_f32(topk_w + tk_i);
                            qq[i] = gld_i32x4(my_comb_i8 + tk_i * H + col);
                        }
                    };
                    auto acc_grp = [&](int n_cur, const float (&sc)[4], const float (&ww)[4], const intx4 (&qq)[4]) {
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            if (i < n_cur) {
                                const float s = sc[i] * ww[i];
                                const f32x2_t sv = {s, s};
                                #pragma unroll
                                for (int j = 0; j < 4; ++j) {
                                    const int32_t v = qq[i][j];
                                    acc[2 * j + 0] = pk_fma_f32(f32x2_t{cvt_i8_b0(v), cvt_i8_b1(v)}, sv, acc[2 * j + 0]);
                                    acc[2 * j + 1] = pk_fma_f32(f32x2_t{cvt_i8_b2(v), cvt_i8_b3(v)}, sv, acc[2 * j + 1]);
                                }
                            }
                        }
                    };
                    for (int k0 = 0; k0 < topk; k0 += 8) {
                        const int n_a = min(4, topk - k0);
                        const int n_b = (k0 + 4 < topk) ? min(4, topk - (k0 + 4)) : 0;
                        if (n_b > 0) {
                            load_grp(k0, scA, wA, qA);
                            __builtin_amdgcn_sched_barrier(0);
                            load_grp(k0 + 4, scB, wB, qB);
                            __builtin_amdgcn_sched_barrier(0);
                            asm volatile("s_waitcnt vmcnt(12)\n"
                                         : "+v"(scA[0]), "+v"(scA[1]), "+v"(scA[2]), "+v"(scA[3]),
                                           "+v"(wA[0]),  "+v"(wA[1]),  "+v"(wA[2]),  "+v"(wA[3]),
                                           "+v"(qA[0]),  "+v"(qA[1]),  "+v"(qA[2]),  "+v"(qA[3]) :: "memory");
                            __builtin_amdgcn_sched_barrier(0);
                            acc_grp(n_a, scA, wA, qA);
                            asm volatile("s_waitcnt vmcnt(0)\n"
                                         : "+v"(scB[0]), "+v"(scB[1]), "+v"(scB[2]), "+v"(scB[3]),
                                           "+v"(wB[0]),  "+v"(wB[1]),  "+v"(wB[2]),  "+v"(wB[3]),
                                           "+v"(qB[0]),  "+v"(qB[1]),  "+v"(qB[2]),  "+v"(qB[3]) :: "memory");
                            __builtin_amdgcn_sched_barrier(0);
                            acc_grp(n_b, scB, wB, qB);
                        } else {
                            load_grp(k0, scA, wA, qA);
                            __builtin_amdgcn_sched_barrier(0);
                            asm volatile("s_waitcnt vmcnt(0)\n"
                                         : "+v"(scA[0]), "+v"(scA[1]), "+v"(scA[2]), "+v"(scA[3]),
                                           "+v"(wA[0]),  "+v"(wA[1]),  "+v"(wA[2]),  "+v"(wA[3]),
                                           "+v"(qA[0]),  "+v"(qA[1]),  "+v"(qA[2]),  "+v"(qA[3]) :: "memory");
                            __builtin_amdgcn_sched_barrier(0);
                            acc_grp(n_a, scA, wA, qA);
                        }
                    }
                    u32x4_t o0, o1;
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        o0[j] = cvt_pk_bf16(acc[j][0], acc[j][1]);
                        o1[j] = cvt_pk_bf16(acc[4 + j][0], acc[4 + j][1]);
                    }
                    gst_u32x4(out_y + int64_t(tok) * H + col,     o0);
                    gst_u32x4(out_y + int64_t(tok) * H + col + 8, o1);
                }
            }
        }

        if (tid == 0) mls_prof_ts(P.prof_buf, 6);
        hf_fence_system();
        __syncthreads();
        if (tid == 0) {
            const uint32_t prev = __hip_atomic_fetch_add(&loc->hf_words[HF_EXITED], 1u,
                                                         __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
            if (prev == uint32_t(nblks - 1)) {
                auto* my_mb = reinterpret_cast<HangFixMailbox*>(loc->phase_args[11]);
                const uint64_t ep = loc->phase_args[12];
                loc->device_epoch    = ep;
                loc->prep_arrive     = 0u;
                loc->prep_quant_done = 0u;
                __threadfence();
                __hip_atomic_store(&my_mb->retired_epoch, ep,
                                   __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
            }
            mls_prof_ts(P.prof_buf, 7);
        }
    }
    (void)prof_l1_cnt;
    (void)prof_l2_cnt;
}

}  // namespace deep_gemm::mega::w4a8_mls
