// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT

#pragma once

// Unified gfx938 W4A8 INT8 Prefill MegaMoE kernel (zero-grid-sync hang_fix):
//   - U1_OFFSET_BIN 2-VALU/N16 MLS GEMM (<=192 VGPR, 0 Spill, 16384B LDS, Occ=4)
//   - Zero grid_sync_all(): deadlock-free under partial-CU overlap down to 1 CTA
//   - 2-slot P2P ring (slot = (epoch - 1) & 1) + HangFixMailbox::retired_epoch
//   - Single-buffered local work pool (saves ~1.6-5 GB/GPU vs dual local buffer)
//   - Unified support for:
//       * Compile-time fast paths:
//           - V4.1 (H=5120, IH=2304, topk=6|3) across EP1-32 (epr <= 128)
//           - V4.2 (H=6144, IH=2048, topk=8)   across EP1-32 (epr <= 128)
//       * Generic runtime path (<0, 0, 0>):
//           - ANY H >= 256 (H % 256 == 0), IH >= 256 (IH % 256 == 0),
//             topk in [1, 32], EP1-32, epr <= 128, E <= 1024
//       * Dynamic T (including T=0 zero_token & tot_blks=0 empty_dest)
//       * HIP IPC (single-node) and HIP Fabric/RPC (multi-node supernode)

#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <cstdint>

#include "mls_gemm_core.cuh"
#include "buffer_layout_w4a8_mls.cuh"

namespace deep_gemm::mega::w4a8_mls {

struct MlsFusedParams {
    uint16_t*        out_y;
    const int8_t*    w13_ob_tmaj;
    const float*     w13s_tmaj;
    const int8_t*    w2_ob_tmaj;
    const float*     w2s_ob;
    LocalWorkHeader* loc;         // single-buffered local work header + 2-slot ring table
    UncachedIpcOffsets u_off;
    uint64_t comb_sc_off;
    uint64_t div_l1_pk;           // packed FastDivU32 for IH / 128
    uint64_t div_l2_pk;           // packed FastDivU32 for H / 256
    uint64_t div_topk_pk;         // packed FastDivU32 for topk
    uint64_t div_l1w_pk;          // packed FastDivU32 for IH / 32 (Decode 1-wave L1)
    uint64_t div_l2w_pk;          // packed FastDivU32 for H / 64  (Decode 1-wave L2)
    uint64_t div_nr_pk;           // packed FastDivU32 for num_ranks (Decode Pull)
    int   rank;
    int   num_ranks;
    int   epr;
    int   T;
    int   H;
    int   IH;
    int   topk;
    int   P_arg;
    int   P_hot;
    float clamp_val;
    uint64_t* prof_buf;           // optional [gridDim*16] phase timestamps (DG_W4A8_MLS_PROF)
    // D-A2 fused preprocess inputs (used only when prep_inline != 0, decode kernels)
    const uint16_t* prep_x;
    const void*     prep_topk_idx;
    const void*     prep_topk_w;
    int   prep_flags;             // bit0: topk_idx int64, bit1: topk_weights bf16
    int   prep_inline;            // 1: decode kernel performs prepare + row quantize inline
};

// Optional per-CTA phase profiling: P.prof_buf[cta*16 + slot] = s_memrealtime() (25 MHz, 40 ns
// resolution, GPU-global so timestamps from different CTAs are directly comparable).
// Slots per kernel are documented at each kernel's first record call.
__device__ __forceinline__ uint64_t mls_prof_now() { return __builtin_amdgcn_s_memrealtime(); }
__device__ __forceinline__ void mls_prof_ts(uint64_t* buf, int slot) {
    if (buf != nullptr) buf[int(blockIdx.x) * 16 + slot] = mls_prof_now();
}
__device__ __forceinline__ void mls_prof_val(uint64_t* buf, int slot, uint64_t v) {
    if (buf != nullptr) buf[int(blockIdx.x) * 16 + slot] = v;
}

// General branch-free scalar binary search over exp_blk_pref[0..epr] (epr <= 128).
__device__ __forceinline__ uint32_t binsearch_epr_smem(
    const int32_t* pref, uint32_t key, int epr)
{
    int lo = 0, hi = epr;
    #pragma unroll
    for (int step = 0; step < 7; ++step) {
        const int mid = (lo + hi) >> 1;
        if (ld_u32_smem(pref + mid) <= key) lo = mid;
        else                                hi = mid;
    }
    return static_cast<uint32_t>(__builtin_hcu_readfirstlane(uint32_t(lo)));
}

// System-scope wave-0 cross-rank barrier supporting up to kMaxRanks (32) ranks.
__device__ __forceinline__ void rank_barrier_wave0(
    uint8_t* const* peers_u, int rank, int num_ranks, int phase)
{
    const int tid = int(threadIdx.x);
    if (tid >= 64) return;
    int32_t* my_sig = reinterpret_cast<int32_t*>(peers_u[rank]) + phase * kMaxRanks;
    hf_fence_system();
    if (tid < num_ranks) {
        int32_t* peer_sig = reinterpret_cast<int32_t*>(peers_u[tid]) + phase * kMaxRanks;
        atomicAdd_system(my_sig + tid, kBarrierTag);
        atomicSub_system(peer_sig + rank, kBarrierTag);
    }
    // Entry i of my_sig is kTag * ([rank i arrived] - [I arrived]); the barrier is complete iff
    // every entry is exactly 0. Use an OR-reduction of (val != 0) over the 64-lane wave: a max
    // reduction would treat a stale negative (-kTag, read before my own arrive) as <= 0 and could
    // release the barrier early. Arrive atomics and spin loads are relaxed (the acquire load per
    // iteration costs ~5 us); the system-scope fences before and after provide the release/acquire
    // edges (fence-atomic synchronization).
    while (true) {
        int32_t val = 0;
        if (tid < num_ranks) {
            val = __hip_atomic_load(my_sig + tid, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
        }
        uint32_t nz = (val != 0) ? 1u : 0u;
        nz |= uint32_t(__shfl_xor(nz, 32));
        nz |= uint32_t(__shfl_xor(nz, 16));
        nz |= uint32_t(__shfl_xor(nz, 8));
        nz |= uint32_t(__shfl_xor(nz, 4));
        nz |= uint32_t(__shfl_xor(nz, 2));
        nz |= uint32_t(__shfl_xor(nz, 1));
        if (nz == 0u) break;
        __builtin_amdgcn_s_sleep(1);
    }
    hf_fence_system();
}

// ============================================================================
// Inline full-row BF16 -> INT8 + packed {float scale, int32_t rsum}
//   - Compile-time fast path (kIH > 0): 1-pass double-buffered (IH=2048/2304)
//   - Generic runtime path  (kIH == 0):
//       * IH <= 2560: 1-pass double-buffered with static_for<5> (0 spill)
//       * IH >  2560: 2-pass streaming (4 VGPR, supports arbitrary IH % 256 == 0)
// ============================================================================
template <int kIH>
__device__ __forceinline__ void fast_fullrow_bf16_to_i8_sfrsum(
    const uint16_t* __restrict__ bf16_in,
    int8_t* __restrict__ i8_out,
    uint64_t* __restrict__ qs_sfrsum_out,
    int r_begin, int r_end, int warp_id, int lane_id,
    int runtime_ih = kIH)
{
    bf16_in = uniform_ptr(bf16_in);
    i8_out = uniform_ptr(i8_out);
    qs_sfrsum_out = uniform_ptr(qs_sfrsum_out);

    const uint32_t sp0 = __builtin_amdgcn_readfirstlane(0x0c0c0400u);
    const uint32_t sp1 = __builtin_amdgcn_readfirstlane(0x05040100u);
    const uint32_t mask7f = __builtin_hcu_readfirstlane(0x7fff7fffu);
    const int row0 = r_begin + warp_id;
    if (row0 >= r_end) return;

    if constexpr (kIH > 0) {
        constexpr int kIters = (kIH + 511) / 512;  // 4 (IH=2048), 5 (IH=2304)
        constexpr bool kExact512 = (kIH % 512 == 0);

        auto ld_row = [&](int r, u32x4_t (&dst)[kIters]) {
            const uint64_t base = reinterpret_cast<uint64_t>(bf16_in + int64_t(r) * kIH);
            #pragma unroll
            for (int it = 0; it < kIters; ++it) {
                const int col = it * 512 + lane_id * 8;
                if (kExact512 || col < kIH) {
                    const uint64_t addr = base + uint64_t(col) * 2ull;
                    asm volatile("global_load_dwordx4 %0, %1, off glc\n" : "=&v"(dst[it]) : "v"(addr) : "memory");
                } else {
                    dst[it] = {0, 0, 0, 0};
                }
            }
        };

        auto wait_row = [&](u32x4_t (&buf)[kIters]) {
            if constexpr (kIters == 4) {
                asm volatile("s_waitcnt vmcnt(0)\n"
                             : "+v"(buf[0]), "+v"(buf[1]), "+v"(buf[2]), "+v"(buf[3]) :: "memory");
            } else {
                asm volatile("s_waitcnt vmcnt(0)\n"
                             : "+v"(buf[0]), "+v"(buf[1]), "+v"(buf[2]), "+v"(buf[3]), "+v"(buf[4]) :: "memory");
            }
            __builtin_amdgcn_sched_barrier(0);
        };

        u32x4_t cur[kIters], nxt[kIters];
        ld_row(row0, cur);
        wait_row(cur);

        for (int row = row0; row < r_end; row += 4) {
            const int next_row = row + 4;
            if (next_row < r_end) ld_row(next_row, nxt);

            uint32_t max_pk = 0u;
            #pragma unroll
            for (int it = 0; it < kIters; ++it) {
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
            int8_t* r_out = i8_out + int64_t(row) * kIH;
            #pragma unroll
            for (int it = 0; it < kIters; ++it) {
                const int col = it * 512 + lane_id * 8;
                if (kExact512 || col < kIH) {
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
            if (next_row < r_end) {
                wait_row(nxt);
                #pragma unroll
                for (int it = 0; it < kIters; ++it) cur[it] = nxt[it];
            }
        }
    } else {
        const int ih = int(__builtin_hcu_readfirstlane(uint32_t(runtime_ih)));
        if (ih <= 2560) {
            auto ld_row = [&](int r, u32x4_t (&dst)[5]) {
                const uint64_t base = reinterpret_cast<uint64_t>(bf16_in + int64_t(r) * ih);
                #pragma unroll
                for (int it = 0; it < 5; ++it) {
                    dst[it] = {0u, 0u, 0u, 0u};
                    const int col = it * 512 + lane_id * 8;
                    if (col < ih) {
                        const uint64_t addr = base + uint64_t(col) * 2ull;
                        // Wait inside the asm so register copies and address reuse cannot race the load.
                        asm volatile("global_load_dwordx4 %0, %1, off glc\n\ts_waitcnt vmcnt(0)\n"
                                     : "=&v"(dst[it]) : "v"(addr) : "memory");
                    }
                }
            };
            auto wait_row = [&](u32x4_t (&buf)[5]) {
                __builtin_amdgcn_sched_barrier(0);
                asm volatile("s_waitcnt vmcnt(0)\n"
                             : "+v"(buf[0]), "+v"(buf[1]), "+v"(buf[2]), "+v"(buf[3]), "+v"(buf[4])
                             :: "memory");
                __builtin_amdgcn_sched_barrier(0);
            };

            u32x4_t cur[5], nxt[5];
            ld_row(row0, cur);
            wait_row(cur);

            for (int row = row0; row < r_end; row += 4) {
                const int next_row = row + 4;
                if (next_row < r_end) ld_row(next_row, nxt);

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
                if (next_row < r_end) {
                    wait_row(nxt);
                    #pragma unroll
                    for (int it = 0; it < 5; ++it) cur[it] = nxt[it];
                }
            }
        } else {
            // Two-pass streaming path for IH > 2560 (zero VGPR spill, hits L2 on pass 2)
            for (int row = row0; row < r_end; row += 4) {
                const uint64_t base = reinterpret_cast<uint64_t>(bf16_in + int64_t(row) * ih);
                uint32_t max_pk = 0u;
                for (int blk = 0; blk < ih; blk += 512) {
                    const int col = blk + lane_id * 8;
                    if (col < ih) {
                        u32x4_t v;
                        const uint64_t addr = base + uint64_t(col) * 2ull;
                        asm volatile("global_load_dwordx4 %0, %1, off glc\n\ts_waitcnt vmcnt(0)\n"
                                     : "=&v"(v) : "v"(addr) : "memory");
                        #pragma unroll
                        for (int k = 0; k < 4; ++k) {
                            uint32_t m = v[k] & mask7f;
                            asm volatile("v_pk_max_u16 %0, %0, %1\n" : "+v"(max_pk) : "v"(m));
                        }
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
                for (int blk = 0; blk < ih; blk += 512) {
                    const int col = blk + lane_id * 8;
                    if (col < ih) {
                        u32x4_t v;
                        const uint64_t addr = base + uint64_t(col) * 2ull;
                        asm volatile("global_load_dwordx4 %0, %1, off glc\n\ts_waitcnt vmcnt(0)\n"
                                     : "=&v"(v) : "v"(addr) : "memory");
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
}

// ============================================================================
// L1 U1_OFFSET_BIN MLS GEMM + SwiGLU Epilogue (256-col gate|up tile -> 128 BF16)
// ============================================================================
template <int BM, int kH, int kIH, bool kFastMath>
__device__ __forceinline__ void l1_mls_256t_tile_ob(
    const int8_t* __restrict__ matA,
    const uint64_t* __restrict__ matAS_rsum,
    const int8_t* __restrict__ matB_tile,
    const float* __restrict__ matBS_tile,
    int32_t valid_m,
    int32_t out_col_base,
    int warp_id,
    int lane_id,
    char* smem_a,
    uint16_t* bf16_out,
    float clamp_val,
    int runtime_h = kH,
    int runtime_ih = kIH)
{
    constexpr int M_TILES = BM / 16;
    const int H = (kH > 0) ? kH : runtime_h;
    const int IH = (kIH > 0) ? kIH : runtime_ih;
    const int bands[2] = {warp_id, 4 + warp_id};
    vec4_int acc[M_TILES][4];
    mls_gemm_kloop_ob<BM, kH>(matA, matB_tile, valid_m, warp_id, lane_id, bands, smem_a, acc, H);

    int r_ep = lane_id & 15, cg_ep = lane_id >> 4;
    asm volatile("" : "+v"(r_ep), "+v"(cg_ep) :: "memory");
    const int tid_ep = (warp_id << 6) | lane_id;
    float bs_tmp = gld_f32(matBS_tile + tid_ep);
    uint64_t as_rs = 0ull;
    if (tid_ep < valid_m) as_rs = gld_u64(matAS_rsum + tid_ep);
    __builtin_amdgcn_sched_barrier(0);
    asm volatile("s_waitcnt vmcnt(0)\n" : "+v"(bs_tmp), "+v"(as_rs) :: "memory");
    __builtin_amdgcn_sched_barrier(0);

    float*   sm_as = reinterpret_cast<float*>(smem_a);
    float*   sm_bs = reinterpret_cast<float*>(smem_a + 512);
    int32_t* sm_b8 = reinterpret_cast<int32_t*>(smem_a + 1536);
    sm_bs[tid_ep] = bs_tmp;
    if (tid_ep < BM) {
        sm_as[tid_ep] = __uint_as_float(uint32_t(as_rs));
        sm_b8[tid_ep] = int32_t(uint32_t(as_rs >> 32)) << 3;
    }
    s_bar_lgkm();

    f32x2_t bs_g[4], bs_u[4];
    const int cg_col = bands[0] * 32 + cg_ep * 8;
    const int cu_col = bands[1] * 32 + cg_ep * 8;
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        bs_g[r] = {sm_bs[cg_col + 2 * r], sm_bs[cg_col + 2 * r + 1]};
        bs_u[r] = {sm_bs[cu_col + 2 * r], sm_bs[cu_col + 2 * r + 1]};
    }
    const rsrc_t dr = make_buf_rsrc(bf16_out, uint32_t(valid_m) * uint32_t(IH) * 2u);
    const int out_col = out_col_base + warp_id * 32 + cg_ep * 8;
    #pragma unroll
    for (int mi = 0; mi < M_TILES; ++mi) {
        const int row = mi * 16 + r_ep;
        if (row < valid_m) {
            const float as = sm_as[row];
            const f32x2_t as2 = {as, as};
            const int32_t bias8 = sm_b8[row];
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
            const uint32_t doff = (uint32_t(row) * uint32_t(IH) + uint32_t(out_col)) * 2u;
            asm volatile("buffer_store_dwordx4 %0, %1, %2, 0 offen\n"
                         :: "v"(pk), "v"(doff), "s"(dr) : "memory");
        }
    }
}

// ============================================================================
// L2 U1_OFFSET_BIN MLS GEMM + Direct BF16 P2P Combine Writeback (ZERO LDS, ZERO Phase 4)
//   Used when t_max <= 256 (CombineIpcOffsets sized for BF16).
// ============================================================================
template <int BM, int kH, int kIH, int kTopk>
__device__ __forceinline__ void l2_mls_256t_bf16_tile_ob(
    const int8_t* __restrict__ q_tile,
    const uint64_t* __restrict__ qs_rsum_ptr,
    const int8_t* __restrict__ w2_tile,
    const float* __restrict__ w2s_tile,
    uint8_t* const* __restrict__ peers_c,
    const uint32_t* __restrict__ l1_meta_ptr,
    uint64_t row0,
    uint32_t tile_n,
    int32_t valid_m,
    int warp_id,
    int lane_id,
    const int (&l2_bands)[2],
    char* smem_a,
    int runtime_h = kH,
    int runtime_ih = kIH,
    int runtime_topk = kTopk)
{
    constexpr int M_TILES = BM / 16;
    const int H = (kH > 0) ? kH : runtime_h;
    const int IH = (kIH > 0) ? kIH : runtime_ih;
    const int topk = (kTopk > 0) ? kTopk : runtime_topk;
    vec4_int acc[M_TILES][4];
    mls_gemm_kloop_ob<BM, kIH>(q_tile, w2_tile, valid_m, warp_id, lane_id, l2_bands, smem_a, acc, IH);

    int r_ep = lane_id & 15, cg_ep = lane_id >> 4;
    asm volatile("" : "+v"(r_ep), "+v"(cg_ep) :: "memory");
    const int c0 = l2_bands[0] * 32 + cg_ep * 8;
    const int c1 = l2_bands[1] * 32 + cg_ep * 8;
    const int gcol0 = int(tile_n) * 256 + c0;
    const int gcol1 = int(tile_n) * 256 + c1;
    f32x2_t bs0[4], bs1[4];
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        bs0[r] = {w2s_tile[c0 + 2 * r], w2s_tile[c0 + 2 * r + 1]};
        bs1[r] = {w2s_tile[c1 + 2 * r], w2s_tile[c1 + 2 * r + 1]};
    }
    #pragma unroll
    for (int mi = 0; mi < M_TILES; ++mi) {
        const int row = mi * 16 + r_ep;
        if (row < valid_m) {
            uint64_t as_rs = gld_u64(qs_rsum_ptr + row);
            uint32_t meta  = gld_u32(l1_meta_ptr + row0 + uint64_t(row));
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
            const int64_t row_elem  = (int64_t(dst_tok) * topk + dst_k) * H;
            u32x4_t pk0, pk1;
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                int32_t v0 = acc[mi][0][r], v1 = acc[mi][1][r];
                int32_t w0 = acc[mi][2][r], w1 = acc[mi][3][r];
                v0 = v0 - v1; v1 = v1 - bias8;
                w0 = w0 - w1; w1 = w1 - bias8;
                f32x2_t fv0 = pk_mul_f32(pk_mul_f32(f32x2_t{float(v0), float(v1)}, as2), bs0[r]);
                f32x2_t fv1 = pk_mul_f32(pk_mul_f32(f32x2_t{float(w0), float(w1)}, as2), bs1[r]);
                pk0[r] = cvt_pk_bf16(fv0[0], fv0[1]);
                pk1[r] = cvt_pk_bf16(fv1[0], fv1[1]);
            }
            const uint64_t addr0 = dst_peer + uint64_t(row_elem + gcol0) * 2ull;
            const uint64_t addr1 = dst_peer + uint64_t(row_elem + gcol1) * 2ull;
            asm volatile("global_store_dwordx4 %0, %1, off glc slc\n" :: "v"(addr0), "v"(pk0) : "memory");
            asm volatile("global_store_dwordx4 %0, %1, off glc slc\n" :: "v"(addr1), "v"(pk1) : "memory");
        }
    }
}

// ============================================================================
// L2 U1_OFFSET_BIN MLS GEMM + per-256-col INT8 P2P Combine Writeback
// ============================================================================
template <int BM, int kH, int kIH, int kTopk>
__device__ __forceinline__ void l2_mls_256t_blk256_tile_ob(
    const int8_t* __restrict__ q_tile,
    const uint64_t* __restrict__ qs_rsum_ptr,
    const int8_t* __restrict__ w2_tile,
    const float* __restrict__ w2s_tile,
    uint64_t cached_peer_comb_i8,
    const uint32_t* __restrict__ l1_meta_ptr,
    float* __restrict__ local_comb_sc_ptr,
    uint64_t row0,
    uint32_t tile_n,
    int32_t valid_m,
    int num_ranks,
    int tid,
    int warp_id,
    int lane_id,
    const int (&l2_bands)[2],
    char* smem_a,
    int runtime_h = kH,
    int runtime_ih = kIH,
    int runtime_topk = kTopk)
{
    constexpr int M_TILES = BM / 16;
    constexpr int N_CHUNKS = BM / 32;
    const int H = (kH > 0) ? kH : runtime_h;
    const int IH = (kIH > 0) ? kIH : runtime_ih;
    const int topk = (kTopk > 0) ? kTopk : runtime_topk;
    const int n_blk_l2 = (kH > 0) ? (kH / 256) : (H >> 8);
    vec4_int acc[M_TILES][4];
    mls_gemm_kloop_ob<BM, kIH>(q_tile, w2_tile, valid_m, warp_id, lane_id, l2_bands, smem_a, acc, IH);

    int r_ep = lane_id & 15, cg_ep = lane_id >> 4, tid_ep = tid;
    asm volatile("" : "+v"(r_ep), "+v"(cg_ep), "+v"(tid_ep) :: "memory");
    float bs_tmp = gld_f32(w2s_tile + tid_ep);
    uint64_t as_rs = 0ull;
    if (tid_ep < valid_m) as_rs = gld_u64(qs_rsum_ptr + tid_ep);
    __builtin_amdgcn_sched_barrier(0);
    asm volatile("s_waitcnt vmcnt(0)\n" : "+v"(bs_tmp), "+v"(as_rs) :: "memory");
    __builtin_amdgcn_sched_barrier(0);

    float*   sm_as = reinterpret_cast<float*>(smem_a);
    float*   sm_bs = reinterpret_cast<float*>(smem_a + 512);
    int32_t* sm_b8 = reinterpret_cast<int32_t*>(smem_a + 1536);
    sm_bs[tid_ep] = bs_tmp;
    if (tid_ep < BM) {
        sm_as[tid_ep] = __uint_as_float(uint32_t(as_rs));
        sm_b8[tid_ep] = int32_t(uint32_t(as_rs >> 32)) << 3;
    }
    s_bar_lgkm();

    uint32_t meta_pref = 0u;
    if (tid_ep < valid_m) meta_pref = gld_u32(l1_meta_ptr + row0 + tid_ep);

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

    float*    sm_amax    = reinterpret_cast<float*>(smem_a + 12288);
    float*    sm_inv     = reinterpret_cast<float*>(smem_a + 14336);
    uint32_t* sm_meta    = reinterpret_cast<uint32_t*>(smem_a + 14848);
    uint64_t* sm_peers_c = reinterpret_cast<uint64_t*>(smem_a + 15360);

    if (lane_id < 16) {
        #pragma unroll
        for (int mi = 0; mi < M_TILES; ++mi) sm_amax[warp_id * 128 + mi * 16 + r_ep] = w_amax[mi];
    }
    if (tid_ep < num_ranks) sm_peers_c[tid_ep] = cached_peer_comb_i8;
    __builtin_amdgcn_sched_barrier(0);
    if (tid_ep < valid_m) asm volatile("s_waitcnt vmcnt(0)\n" : "+v"(meta_pref) :: "memory");
    __builtin_amdgcn_sched_barrier(0);
    s_bar_lgkm();

    if (tid_ep < BM) {
        if (tid_ep < valid_m) {
            float rm = fmaxf(fmaxf(sm_amax[tid_ep], sm_amax[128 + tid_ep]),
                             fmaxf(sm_amax[256 + tid_ep], sm_amax[384 + tid_ep]));
            float sc = fmaxf(rm, 1.0e-10f) * (1.0f / 127.0f);
            sm_inv[tid_ep] = __frcp_rn(sc);
            sm_meta[tid_ep] = meta_pref;
            gst_f32(local_comb_sc_ptr + (row0 + tid_ep) * uint64_t(n_blk_l2) + tile_n, sc);
        } else {
            sm_inv[tid_ep] = 0.0f;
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

    #pragma unroll
    for (int ch = 0; ch < N_CHUNKS; ++ch) {
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int mi = ch * 2 + i;
            const int lrow = i * 16 + r_ep;
            const int flip8 = (lrow >> 3) & 1;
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
                const int swiz_byte = (((c16 ^ (lrow & 15)) << 1) | (lc_sub8 ^ flip8)) << 3;
                *reinterpret_cast<uint64_t*>(smem_a + lrow * 256 + swiz_byte) =
                    uint64_t(lo) | (uint64_t(hi) << 32);
            }
        }
        s_bar_lgkm();
        #pragma unroll
        for (int sp = 0; sp < 2; ++sp) {
            const int lrow = sp * 16 + s_row_h;
            const int r_out = ch * 32 + lrow;
            if (r_out < valid_m) {
                const uint32_t meta = sm_meta[r_out];
                const int dst_r   = int(meta >> kMetaRankShift);
                const int dst_tok = int((meta >> kMetaTokShift) & kMetaTokMask);
                const int dst_k   = int(meta & kMetaKMask);
                intx4 v16 = *reinterpret_cast<const intx4*>(
                    smem_a + lrow * 256 + (s_c16 ^ (lrow & 15)) * 16);
                if ((lrow >> 3) & 1) {
                    int t0 = v16[0], t1 = v16[1];
                    v16[0] = v16[2]; v16[1] = v16[3];
                    v16[2] = t0;     v16[3] = t1;
                }
                const uint64_t addr = sm_peers_c[dst_r] +
                    uint64_t((int64_t(dst_tok) * topk + dst_k) * H + int64_t(tile_n) * 256 + s_c16 * 16);
                asm volatile("global_store_dwordx4 %0, %1, off glc slc\n"
                             :: "v"(addr), "v"(v16) : "memory");
            }
        }
        if (ch < N_CHUNKS - 1) s_bar_lgkm();
    }
}

// ============================================================================
// Dynamic 4-token-chunk 1.00-RTT Overlapped Pull (deadlock-free down to 1 CTA)
//   - Compile-time fast path (kH > 0): 5 or 6 x 1024B chunks (H=5120 / 6144)
//   - Generic runtime path  (kH == 0): 6-chunk (6144B) stripe-pipelined pull
//     supporting arbitrary H >= 256 (H % 256 == 0) with 0 scratch spill and
//     exact 1.00-RTT for all H <= 6144.
// ============================================================================
template <int kH>
__device__ __forceinline__ void run_pull_dyn_1rtt(
    const uint64_t* s_peers_u,
    const uint32_t* smem_rcnt,
    const uint32_t* smem_roff,
    const int32_t* s_cnt,
    const int32_t* s_blk_pref,
    LocalWorkHeader* __restrict__ loc,
    const UncachedIpcOffsets& u_off,
    int num_ranks,
    int epr,
    uint32_t recv_total_u,
    int lane_id,
    int runtime_h = kH)
{
    if (recv_total_u == 0u) return;
    const uint32_t nr_u = static_cast<uint32_t>(num_ranks);
    const uint32_t epr_u = static_cast<uint32_t>(epr);
    constexpr uint32_t kPullChunk = 4u;

    int8_t*   const l1_a_i8_ptr     = reinterpret_cast<int8_t*>(ld_u64_smem(&loc->l1_a_i8));
    uint64_t* const l1_a_sfrsum_ptr = reinterpret_cast<uint64_t*>(ld_u64_smem(&loc->l1_a_sfrsum));
    uint32_t* const l1_meta_ptr     = reinterpret_cast<uint32_t*>(ld_u64_smem(&loc->l1_meta));
    uint32_t* const blk_arrived_ptr = reinterpret_cast<uint32_t*>(ld_u64_smem(&loc->blk_arrived));

    int cur_e = -1, cur_blk_base = 0, cached_e = -1;
    uint32_t e_start = 0u, e_stop = 0u, stored_rcnt = 0u;

    auto claim_chunk = [&](uint32_t& out_tok, uint32_t& out_end) -> bool {
        uint32_t c0 = 0u;
        if (lane_id == 0) {
            c0 = __hip_atomic_fetch_add(&loc->hf_words[HF_PULL_TICKET], kPullChunk,
                                        __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        }
        c0 = __builtin_hcu_readfirstlane(c0);
        if (c0 >= recv_total_u) return false;
        out_tok = c0;
        out_end = min(recv_total_u, c0 + kPullChunk);
        return true;
    };

    auto resolve_tok = [&](uint32_t tok_idx, int& out_pool_row, uint32_t& out_gblk,
                           const uint8_t*& out_peer, uint32_t& out_pack_idx) -> bool {
        if (tok_idx >= recv_total_u) return false;
        while (tok_idx >= e_stop) {
            if (++cur_e >= epr) return false;
            cur_blk_base = s_blk_pref[cur_e];
            e_start = e_stop;
            e_stop += static_cast<uint32_t>(s_cnt[cur_e]);
        }
        const uint32_t tok_in_e = tok_idx - e_start;
        out_pool_row = cur_blk_base * 128 + static_cast<int>(tok_in_e);
        out_gblk = static_cast<uint32_t>(cur_blk_base) + (tok_in_e >> 7);
        if (cached_e != cur_e) {
            cached_e = cur_e;
            stored_rcnt = (lane_id < static_cast<int>(nr_u))
                ? smem_rcnt[lane_id * epr_u + static_cast<uint32_t>(cur_e)]
                : 0u;
        }
        uint32_t rem_c = stored_rcnt, off_in_r = 0u, slot = tok_in_e, cur_r = 0u, idx_in_r = 0u;
        while (true) {
            const uint32_t act = (rem_c > 0u) ? 1u : 0u;
            const uint32_t minv = (rem_c > 0u) ? rem_c : 0xffffffffu;
            const uint32_t nact = wave_reduce_sum_u32(act);
            const uint32_t len = wave_reduce_min_u32(minv);
            const uint32_t nrd = len * nact;
            if (slot < nrd) {
                const uint32_t rnd = slot / nact;
                const uint32_t sir = (slot + rnd) % nact;
                uint64_t m = __ballot(rem_c > 0u);
                for (uint32_t s = 0; s < sir; ++s) m &= (m - 1ull);
                cur_r = static_cast<uint32_t>(__ffsll(static_cast<long long>(m)) - 1);
                idx_in_r = off_in_r + rnd;
                break;
            }
            slot -= nrd;
            off_in_r += len;
            rem_c = (rem_c > len) ? (rem_c - len) : 0u;
        }
        out_peer = reinterpret_cast<const uint8_t*>(s_peers_u[cur_r]);
        out_pack_idx = smem_roff[cur_r * epr_u + static_cast<uint32_t>(cur_e)] + idx_in_r;
        return true;
    };

    uint32_t tok_idx = 0u, chunk_end = 0u;
    if (!claim_chunk(tok_idx, chunk_end)) return;

    int pool_row = 0;
    uint32_t gblk = 0u, pack_idx = 0u;
    const uint8_t* peer = nullptr;
    if (!resolve_tok(tok_idx, pool_row, gblk, peer, pack_idx)) return;

    uint32_t packed = 0u;
    {
        const uint64_t p_addr = reinterpret_cast<uint64_t>(peer + u_off.off_send_packed) + uint64_t(pack_idx) * 4ull;
        asm volatile("global_load_dword %0, %1, off glc slc\n\ts_waitcnt vmcnt(0)\n"
                     : "=&v"(packed) : "v"(p_addr) : "memory");
    }

    if constexpr (kH > 0) {
        constexpr int kChunks1024 = kH / 1024;  // 5 (H=5120) or 6 (H=6144)
        bool has_pend = false;
        uint32_t pend_gblk = 0u, pend_meta = 0u;
        int pend_pool_row = 0;
        uint64_t pend_sfrsum = 0ull, pend_dst_base = 0ull;
        intx4 pend_buf[kChunks1024];

        auto store_pend = [&]() {
            if (!has_pend) return;
            #pragma unroll
            for (int c = 0; c < kChunks1024; ++c) {
                const uint64_t d = pend_dst_base + uint64_t(c) * 1024ull;
                asm volatile("global_store_dwordx4 %0, %1, off slc\n" :: "v"(d), "v"(pend_buf[c]) : "memory");
            }
            if (lane_id == 0) {
                const uint64_t sf_d = reinterpret_cast<uint64_t>(l1_a_sfrsum_ptr + pend_pool_row);
                const uint64_t mt_d = reinterpret_cast<uint64_t>(l1_meta_ptr + pend_pool_row);
                asm volatile("global_store_dwordx2 %0, %1, off slc\n" :: "v"(sf_d), "v"(pend_sfrsum) : "memory");
                asm volatile("global_store_dword %0, %1, off slc\n"   :: "v"(mt_d), "v"(pend_meta)   : "memory");
            }
        };
        auto release_pend = [&]() {
            if (has_pend && lane_id == 0) {
                __hip_atomic_fetch_add(blk_arrived_ptr + pend_gblk, 1u,
                                       __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
            }
            has_pend = false;
        };

        while (true) {
            uint32_t nxt_tok_idx = tok_idx + 1u;
            bool has_next = (nxt_tok_idx < chunk_end);
            if (!has_next) has_next = claim_chunk(nxt_tok_idx, chunk_end);

            int nxt_pool_row = 0;
            uint32_t nxt_gblk = 0u, nxt_pack_idx = 0u, nxt_packed = 0u;
            const uint8_t* nxt_peer = nullptr;
            if (has_next) {
                has_next = resolve_tok(nxt_tok_idx, nxt_pool_row, nxt_gblk, nxt_peer, nxt_pack_idx);
            }

            const uint32_t src_tok = (packed >> kMetaTokShift) & kMetaTokMask;
            store_pend();
            __builtin_amdgcn_sched_barrier(0);
            const uint64_t src_base = reinterpret_cast<uint64_t>(peer + u_off.off_in_i8)
                                    + int64_t(src_tok) * kH + lane_id * 16;
            intx4 next_buf[kChunks1024];
            #pragma unroll
            for (int c = 0; c < kChunks1024; ++c) {
                const uint64_t a = src_base + uint64_t(c) * 1024ull;
                asm volatile("global_load_dwordx4 %0, %1, off glc slc\n"
                             : "=&v"(next_buf[c]) : "v"(a) : "memory");
            }
            uint64_t next_sfrsum = 0ull;
            if (lane_id == 0) {
                const uint64_t sf_a = reinterpret_cast<uint64_t>(peer + u_off.off_in_sfrsum)
                                    + uint64_t(src_tok) * 8ull;
                asm volatile("global_load_dwordx2 %0, %1, off glc slc\n"
                             : "=&v"(next_sfrsum) : "v"(sf_a) : "memory");
            }
            if (has_next) {
                const uint64_t np_addr = reinterpret_cast<uint64_t>(nxt_peer + u_off.off_send_packed)
                                       + uint64_t(nxt_pack_idx) * 4ull;
                asm volatile("global_load_dword %0, %1, off glc slc\n"
                             : "=&v"(nxt_packed) : "v"(np_addr) : "memory");
            }
            __builtin_amdgcn_sched_barrier(0);
            if constexpr (kChunks1024 == 5) {
                asm volatile("s_waitcnt vmcnt(0)\n"
                             : "+v"(next_buf[0]), "+v"(next_buf[1]), "+v"(next_buf[2]),
                               "+v"(next_buf[3]), "+v"(next_buf[4]),
                               "+v"(next_sfrsum), "+v"(nxt_packed) :: "memory");
            } else {
                asm volatile("s_waitcnt vmcnt(0)\n"
                             : "+v"(next_buf[0]), "+v"(next_buf[1]), "+v"(next_buf[2]),
                               "+v"(next_buf[3]), "+v"(next_buf[4]), "+v"(next_buf[5]),
                               "+v"(next_sfrsum), "+v"(nxt_packed) :: "memory");
            }
            __builtin_amdgcn_sched_barrier(0);
            release_pend();

            pend_dst_base = reinterpret_cast<uint64_t>(l1_a_i8_ptr + int64_t(pool_row) * kH + lane_id * 16);
            #pragma unroll
            for (int c = 0; c < kChunks1024; ++c) pend_buf[c] = next_buf[c];
            pend_sfrsum = next_sfrsum;
            pend_meta = packed;
            pend_pool_row = pool_row;
            pend_gblk = gblk;
            has_pend = true;
            if (!has_next) break;
            tok_idx = nxt_tok_idx;
            pool_row = nxt_pool_row;
            gblk = nxt_gblk;
            peer = nxt_peer;
            packed = nxt_packed;
        }

        store_pend();
        __builtin_amdgcn_sched_barrier(0);
        asm volatile("s_waitcnt vmcnt(0)\n" ::: "memory");
        __builtin_amdgcn_sched_barrier(0);
        release_pend();
    } else {
        const int H = int(__builtin_hcu_readfirstlane(uint32_t(runtime_h)));
        const int n_chunks = (H + 1023) >> 10;

        bool has_pend = false, pend_is_last = false;
        int pend_stripe = 0, pend_pool_row = 0;
        uint32_t pend_gblk = 0u, pend_meta = 0u;
        uint64_t pend_sfrsum = 0ull, pend_dst_base = 0ull;
        intx4 pend_buf[6];

        auto store_pend = [&]() {
            if (!has_pend) return;
            #pragma unroll
            for (int c = 0; c < 6; ++c) {
                const int byte_off = (pend_stripe + c) * 1024 + lane_id * 16;
                if (byte_off < H) {
                    const uint64_t d = pend_dst_base + uint64_t(c) * 1024ull;
                    asm volatile("global_store_dwordx4 %0, %1, off slc\n"
                                 :: "v"(d), "v"(pend_buf[c]) : "memory");
                }
            }
            if (pend_is_last && lane_id == 0) {
                const uint64_t sf_d = reinterpret_cast<uint64_t>(l1_a_sfrsum_ptr + pend_pool_row);
                const uint64_t mt_d = reinterpret_cast<uint64_t>(l1_meta_ptr + pend_pool_row);
                asm volatile("global_store_dwordx2 %0, %1, off slc\n" :: "v"(sf_d), "v"(pend_sfrsum) : "memory");
                asm volatile("global_store_dword %0, %1, off slc\n"   :: "v"(mt_d), "v"(pend_meta)   : "memory");
            }
        };
        auto release_pend = [&]() {
            if (has_pend && pend_is_last && lane_id == 0) {
                __hip_atomic_fetch_add(blk_arrived_ptr + pend_gblk, 1u,
                                       __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
            }
            has_pend = false;
        };

        while (true) {
            uint32_t nxt_tok_idx = tok_idx + 1u;
            bool has_next = (nxt_tok_idx < chunk_end);
            if (!has_next) has_next = claim_chunk(nxt_tok_idx, chunk_end);

            int nxt_pool_row = 0;
            uint32_t nxt_gblk = 0u, nxt_pack_idx = 0u, nxt_packed = 0u;
            const uint8_t* nxt_peer = nullptr;
            if (has_next) {
                has_next = resolve_tok(nxt_tok_idx, nxt_pool_row, nxt_gblk, nxt_peer, nxt_pack_idx);
            }

            const uint32_t src_tok = (packed >> kMetaTokShift) & kMetaTokMask;
            const uint64_t src_row_base = reinterpret_cast<uint64_t>(peer + u_off.off_in_i8)
                                        + int64_t(src_tok) * H + lane_id * 16;
            const uint64_t dst_row_base = reinterpret_cast<uint64_t>(l1_a_i8_ptr + int64_t(pool_row) * H + lane_id * 16);

            for (int stripe = 0; stripe < n_chunks; stripe += 6) {
                const bool is_last = (stripe + 6 >= n_chunks);
                store_pend();
                __builtin_amdgcn_sched_barrier(0);

                intx4 next_buf[6];
                #pragma unroll
                for (int c = 0; c < 6; ++c) {
                    next_buf[c] = {0, 0, 0, 0};
                    const int byte_off = (stripe + c) * 1024 + lane_id * 16;
                    if (byte_off < H) {
                        const uint64_t a = src_row_base + uint64_t(stripe + c) * 1024ull;
                        asm volatile("global_load_dwordx4 %0, %1, off glc slc\n"
                                     : "+v"(next_buf[c]) : "v"(a) : "memory");
                    }
                }
                uint64_t next_sfrsum = 0ull;
                if (is_last && lane_id == 0) {
                    const uint64_t sf_a = reinterpret_cast<uint64_t>(peer + u_off.off_in_sfrsum)
                                        + uint64_t(src_tok) * 8ull;
                    asm volatile("global_load_dwordx2 %0, %1, off glc slc\n"
                                 : "+v"(next_sfrsum) : "v"(sf_a) : "memory");
                }
                if (is_last && has_next) {
                    const uint64_t np_addr = reinterpret_cast<uint64_t>(nxt_peer + u_off.off_send_packed)
                                           + uint64_t(nxt_pack_idx) * 4ull;
                    asm volatile("global_load_dword %0, %1, off glc slc\n"
                                 : "+v"(nxt_packed) : "v"(np_addr) : "memory");
                }
                __builtin_amdgcn_sched_barrier(0);
                asm volatile("s_waitcnt vmcnt(0)\n"
                             : "+v"(next_buf[0]), "+v"(next_buf[1]), "+v"(next_buf[2]),
                               "+v"(next_buf[3]), "+v"(next_buf[4]), "+v"(next_buf[5]),
                               "+v"(next_sfrsum), "+v"(nxt_packed) :: "memory");
                __builtin_amdgcn_sched_barrier(0);
                release_pend();

                pend_dst_base = dst_row_base + uint64_t(stripe) * 1024ull;
                pend_stripe = stripe;
                pend_is_last = is_last;
                #pragma unroll
                for (int c = 0; c < 6; ++c) pend_buf[c] = next_buf[c];
                if (is_last) {
                    pend_sfrsum = next_sfrsum;
                    pend_meta = packed;
                    pend_pool_row = pool_row;
                    pend_gblk = gblk;
                }
                has_pend = true;
            }
            if (!has_next) break;
            tok_idx = nxt_tok_idx;
            pool_row = nxt_pool_row;
            gblk = nxt_gblk;
            peer = nxt_peer;
            packed = nxt_packed;
        }

        store_pend();
        __builtin_amdgcn_sched_barrier(0);
        asm volatile("s_waitcnt vmcnt(0)\n" ::: "memory");
        __builtin_amdgcn_sched_barrier(0);
        release_pend();
    }
}

// ============================================================================
// 1-CTA Pre-Preprocess Prepare Kernel:
//   Waits peers_mb[r]->retired_epoch >= epoch - 2 before preprocess overwrites
//   this slot's P2P inputs, and clears single-buffered local control arrays.
// ============================================================================
__launch_bounds__(256, 1)
__global__ void w4a8_mls_prepare_kernel(
    LocalWorkHeader* loc,
    int num_ranks,
    int num_experts)
{
    const int tid = int(threadIdx.x);
    const uint64_t ep = loc->device_epoch + 1ull;
    if (ep > 2ull && tid < num_ranks) {
        const uint64_t need = ep - 2ull;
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
    for (int i = tid; i < num_experts; i += 256) {
        loc->send_cnt[i] = 0u;
    }
    if (tid < 16) loc->hf_words[tid] = 0u;
    if (tid == 0) {
        loc->device_epoch = ep;
        loc->ticket_l1    = 0u;
        loc->ticket_l2    = 0u;
        loc->req_head     = 0u;
        loc->q_all_done   = 0u;
    }
}

// ============================================================================
// Unified Zero-grid-sync Fused W4A8 MLS Kernel
// ============================================================================
template <int kH, int kIH, int kTopk, int L1_SCHED, bool ENABLE_BM96, bool kFastMath, bool kBf16Combine = false>
__launch_bounds__(256, 4)
__global__ void w4a8_mls_fused_kernel(const MlsFusedParams P)
{
    constexpr bool kGeneric = (kH == 0);
    static_assert(
        (kH == 0 && kIH == 0 && kTopk == 0) ||
        (kH > 0 && kIH > 0 && (kTopk == 3 || kTopk == 6 || kTopk == 8)),
        "Instantiate either specialized (kH,kIH,kTopk in {3,6,8}) or generic <0,0,0>");

    __shared__ __align__(256) char smem_a[16384];
    const int tid = int(threadIdx.x);
    const int nblks = int(gridDim.x);
    const int warp_id = __builtin_hcu_readfirstlane(tid >> 6);
    const int lane_id = tid & 63;
    LocalWorkHeader* const loc_g = P.loc;

    // Logical CTA admission ID (reuses smem_a[16368] — 0 extra LDS, 0 extra VGPR)
    uint32_t* sm_ctl_top = reinterpret_cast<uint32_t*>(smem_a + 16368);
    uint32_t sm_idx = 0u;
    uint64_t ep_cur = 0ull;
    if constexpr (kBf16Combine) {
        if (P.prep_inline) {
            asm volatile("s_dcache_inv\n\ts_waitcnt lgkmcnt(0)\n" ::: "memory");
            sm_idx = uint32_t(blockIdx.x);
            ep_cur = ld_u64_smem(&loc_g->device_epoch) + 1ull;
        } else {
            if (tid == 0) {
                sm_ctl_top[0] = __hip_atomic_fetch_add(&loc_g->hf_words[HF_ENTRY_ID], 1u,
                                                       __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            }
            __syncthreads();
            sm_idx = __builtin_hcu_readfirstlane(sm_ctl_top[0]);
            asm volatile("s_dcache_inv\n\ts_waitcnt lgkmcnt(0)\n" ::: "memory");
            ep_cur = ld_u64_smem(&loc_g->device_epoch);
        }
    } else {
        if (tid == 0) {
            sm_ctl_top[0] = __hip_atomic_fetch_add(&loc_g->hf_words[HF_ENTRY_ID], 1u,
                                                   __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        }
        __syncthreads();
        sm_idx = __builtin_hcu_readfirstlane(sm_ctl_top[0]);
        asm volatile("s_dcache_inv\n\ts_waitcnt lgkmcnt(0)\n" ::: "memory");
        ep_cur = ld_u64_smem(&loc_g->device_epoch);
    }

    // =================== PHASE 0-1 + PHASE 2B (ZERO grid_sync_all!) ===================
    uint32_t tot_blks = 0u;
    {
        LocalWorkHeader* loc = loc_g;
        const uint64_t ep = ep_cur;
        const uint32_t slot = uint32_t((ep - 1ull) & 1ull);
        uint8_t* const* peers_u = reinterpret_cast<uint8_t* const*>(ld_u64_smem(&loc->slot_peers_u[slot]));
        uint8_t* const* peers_c = reinterpret_cast<uint8_t* const*>(ld_u64_smem(&loc->slot_peers_c[slot]));
        const uint8_t*  my_c    = reinterpret_cast<const uint8_t*>(ld_u64_smem(&loc->slot_my_c[slot]));
        HangFixMailbox* my_mb   = reinterpret_cast<HangFixMailbox*>(ld_u64_smem(&loc->my_mb));
        const int rank = P.rank;
        const int num_ranks = P.num_ranks;
        const int epr = P.epr;
        const int T = P.T;
        const int H = kGeneric ? P.H : kH;
        const int IH = kGeneric ? P.IH : kIH;
        const int topk = kGeneric ? P.topk : kTopk;
        const int active_etot = num_ranks * epr;
        uint8_t* my_u = peers_u[rank];
        const int64_t* in_topk_idx = reinterpret_cast<const int64_t*>(my_u + P.u_off.off_in_topk_idx);
        uint32_t* my_send_packed = reinterpret_cast<uint32_t*>(my_u + P.u_off.off_send_packed);

        if constexpr (kBf16Combine) {
            if (P.prep_inline) {
                if (sm_idx == 0u) {
                    if (ep > 2ull && tid < num_ranks) {
                        const uint64_t need = ep - 2ull;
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
                    for (int i = tid; i < active_etot; i += 256) loc->send_cnt[i] = 0u;
                    if (tid < 16 && tid != HF_PULL_READY) loc->hf_words[tid] = 0u;
                    if (tid == 0) {
                        loc->ticket_l1  = 0u;
                        loc->ticket_l2  = 0u;
                        loc->req_head   = 0u;
                        loc->q_all_done = 0u;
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
                    }
                    uint32_t* s_hist = reinterpret_cast<uint32_t*>(smem_a);
                    for (int i = tid; i < active_etot; i += 256) s_hist[i] = 0u;
                    __syncthreads();

                    const uint32_t tot_pairs = uint32_t(T) * uint32_t(topk);
                    const bool ti_i64 = (P.prep_flags & 1) != 0;
                    const int64_t* prep_ti64 = reinterpret_cast<const int64_t*>(P.prep_topk_idx);
                    const int32_t* prep_ti32 = reinterpret_cast<const int32_t*>(P.prep_topk_idx);
                    for (uint32_t p = uint32_t(tid); p < tot_pairs; p += 256u) {
                        const int64_t e64 = ti_i64 ? prep_ti64[p] : int64_t(prep_ti32[p]);
                        if (e64 >= 0 && e64 < active_etot) atomicAdd(&s_hist[int(e64)], 1u);
                    }
                    __syncthreads();

                    uint32_t* s_wsum = reinterpret_cast<uint32_t*>(smem_a + 4096);
                    uint32_t running_tot = 0u;
                    for (int base = 0; base < active_etot; base += 256) {
                        const int idx = base + tid;
                        const uint32_t c = (idx < active_etot) ? s_hist[idx] : 0u;
                        uint32_t inc = c;
                        #pragma unroll
                        for (int d = 1; d < 64; d <<= 1) {
                            const uint32_t pv = __shfl_up(inc, d, 64);
                            if (lane_id >= d) inc += pv;
                        }
                        if (lane_id == 63) s_wsum[warp_id] = inc;
                        __syncthreads();
                        uint32_t wbase = running_tot;
                        for (int w = 0; w < warp_id; ++w) wbase += s_wsum[w];
                        const uint32_t exc = wbase + inc - c;
                        if (idx < active_etot) {
                            loc->send_off[idx] = exc;
                            loc->send_cur[idx] = exc;
                            const int dst_r = idx / epr;
                            const int le = idx - dst_r * epr;
                            uint32_t* peer_roff = reinterpret_cast<uint32_t*>(peers_u[dst_r] + P.u_off.off_recv_src_off);
                            uint32_t* peer_rcnt = reinterpret_cast<uint32_t*>(peers_u[dst_r] + P.u_off.off_recv_cnt);
                            peer_roff[rank * epr + le] = exc;
                            peer_rcnt[rank * epr + le] = c;
                        }
                        running_tot += s_wsum[0] + s_wsum[1] + s_wsum[2] + s_wsum[3];
                        __syncthreads();
                    }
                    if (tid == 0) loc->send_off[active_etot] = running_tot;
                    __syncthreads();

                    const FastDivU32 div_topk = FastDivU32::unpack_u64(P.div_topk_pk);
                    for (uint32_t p = uint32_t(tid); p < tot_pairs; p += 256u) {
                        const uint32_t tok = (kTopk == 8) ? (p >> 3)
                                           : (!kGeneric ? (p / uint32_t(kTopk)) : div_topk.div(p));
                        const uint32_t k   = (kTopk == 8) ? (p & 7u) : (p - tok * uint32_t(topk));
                        const int64_t e64  = ti_i64 ? prep_ti64[p] : int64_t(prep_ti32[p]);
                        if (e64 >= 0 && e64 < active_etot) {
                            const uint32_t pos = atomicAdd(&loc->send_cur[int(e64)], 1u);
                            my_send_packed[pos] = (uint32_t(rank) << kMetaRankShift) | (tok << kMetaTokShift) | k;
                        }
                    }
                    asm volatile("s_waitcnt vmcnt(0)\n" ::: "memory");
                    __syncthreads();
                    // Partial-CU-safe dynamic row-stealing: if other CTAs could not be
                    // scheduled (partial-CU overlap), sm_idx==0 steals and quantizes any
                    // remaining rows itself so prep_quant_done is guaranteed to reach T.
                    {
                        uint8_t* slot_base = reinterpret_cast<uint8_t*>(ld_u64_smem(&loc->slot_my_u[slot]));
                        int8_t*   out_i8   = reinterpret_cast<int8_t*>(slot_base + P.u_off.off_in_i8);
                        uint64_t* out_sfr  = reinterpret_cast<uint64_t*>(slot_base + P.u_off.off_in_sfrsum);
                        float*    out_sc   = reinterpret_cast<float*>(slot_base + P.u_off.off_in_sf);
                        int64_t*  out_ti   = reinterpret_cast<int64_t*>(slot_base + P.u_off.off_in_topk_idx);
                        float*    out_tw   = reinterpret_cast<float*>(slot_base + P.u_off.off_in_topk_w);
                        float (&sm_wmax)[4] = *reinterpret_cast<float (*)[4]>(smem_a);
                        int32_t (&sm_wsum)[4] = *reinterpret_cast<int32_t (*)[4]>(smem_a + 16);
                        float&    sm_rscale = *reinterpret_cast<float*>(smem_a + 32);
                        const bool i64 = (P.prep_flags & 1) != 0;
                        const bool wbf = (P.prep_flags & 2) != 0;
                        uint32_t rows_done = 0u;
                        while (true) {
                            if (tid == 0) {
                                sm_ctl_top[0] = (__hip_atomic_load(&loc->prep_arrive, __ATOMIC_RELAXED,
                                                                   __HIP_MEMORY_SCOPE_AGENT) < uint32_t(T))
                                              ? atomicAdd(&loc->prep_arrive, 1u) : uint32_t(T);
                            }
                            __syncthreads();
                            const uint32_t row = __builtin_hcu_readfirstlane(sm_ctl_top[0]);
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
                    if (tid == 0) {
                        while (__hip_atomic_load(&loc->prep_quant_done, __ATOMIC_ACQUIRE,
                                                 __HIP_MEMORY_SCOPE_AGENT) < uint32_t(T)) {
                            __builtin_amdgcn_s_sleep(1);
                        }
                    }
                    __syncthreads();
                } else {
                    if (T > 0) {
                        uint8_t* slot_base = reinterpret_cast<uint8_t*>(ld_u64_smem(&loc->slot_my_u[slot]));
                        int8_t*   out_i8   = reinterpret_cast<int8_t*>(slot_base + P.u_off.off_in_i8);
                        uint64_t* out_sfr  = reinterpret_cast<uint64_t*>(slot_base + P.u_off.off_in_sfrsum);
                        float*    out_sc   = reinterpret_cast<float*>(slot_base + P.u_off.off_in_sf);
                        int64_t*  out_ti   = reinterpret_cast<int64_t*>(slot_base + P.u_off.off_in_topk_idx);
                        float*    out_tw   = reinterpret_cast<float*>(slot_base + P.u_off.off_in_topk_w);
                        float (&sm_wmax)[4] = *reinterpret_cast<float (*)[4]>(smem_a);
                        int32_t (&sm_wsum)[4] = *reinterpret_cast<int32_t (*)[4]>(smem_a + 16);
                        float&    sm_rscale = *reinterpret_cast<float*>(smem_a + 32);
                        const bool i64 = (P.prep_flags & 1) != 0;
                        const bool wbf = (P.prep_flags & 2) != 0;
                        uint32_t rows_done = 0u;
                        while (true) {
                            if (tid == 0) {
                                sm_ctl_top[0] = (__hip_atomic_load(&loc->prep_arrive, __ATOMIC_RELAXED,
                                                                   __HIP_MEMORY_SCOPE_AGENT) < uint32_t(T))
                                              ? atomicAdd(&loc->prep_arrive, 1u) : uint32_t(T);
                            }
                            __syncthreads();
                            const uint32_t row = __builtin_hcu_readfirstlane(sm_ctl_top[0]);
                            __syncthreads();
                            if (row >= uint32_t(T)) break;
                            if (rows_done == 0u) {
                                if (ep > 2ull && tid < num_ranks) {
                                    const uint64_t need = ep - 2ull;
                                    while (__hip_atomic_load(&loc->peers_mb[tid]->retired_epoch,
                                                             __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) < need) {
                                        __builtin_amdgcn_s_sleep(1);
                                    }
                                }
                                __syncthreads();
                            }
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
            }
        }

        // --- Phase 0: Dynamic-chunk send_cnt histogram (in_tok_i8 & sfrsum already staged by preprocess) ---
        if (!kBf16Combine || !P.prep_inline) {
        constexpr uint32_t kP0Chunk = 1024u;
        const uint32_t tot_pairs = uint32_t(T) * uint32_t(topk);
        const uint32_t n_p0_chunks = (tot_pairs + kP0Chunk - 1u) / kP0Chunk;
        uint32_t* s_hist = reinterpret_cast<uint32_t*>(smem_a);
        for (int i = tid; i < active_etot; i += 256) s_hist[i] = 0u;
        __syncthreads();

        uint32_t p0_done_here = 0u;
        while (true) {
            if (tid == 0) {
                sm_ctl_top[0] = __hip_atomic_fetch_add(&loc->hf_words[HF_P0_TICKET], 1u,
                                                       __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            }
            __syncthreads();
            const uint32_t ck = __builtin_hcu_readfirstlane(sm_ctl_top[0]);
            __syncthreads();
            if (ck >= n_p0_chunks) break;
            const uint32_t p0 = ck * kP0Chunk;
            const uint32_t p1 = min(tot_pairs, p0 + kP0Chunk);
            for (uint32_t p = p0 + uint32_t(tid); p < p1; p += 256u) {
                const int64_t e64 = in_topk_idx[p];
                if (e64 >= 0 && e64 < active_etot) {
                    atomicAdd(&s_hist[int(e64)], 1u);
                }
            }
            ++p0_done_here;
        }
        __syncthreads();
        if (p0_done_here > 0u) {
            for (int i = tid; i < active_etot; i += 256) {
                const uint32_t c = s_hist[i];
                if (c) atomicAdd(&loc->send_cnt[i], c);
            }
            __threadfence();
            __syncthreads();
            if (tid == 0) {
                __hip_atomic_fetch_add(&loc->hf_words[HF_P0_DONE], p0_done_here,
                                       __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
            }
        }

        // --- Phase 1A: sm_idx == 0 waits HF_P0_DONE, builds prefix sum, publishes phase_args & recv_cnt ---
        if (sm_idx == 0u) {
            if (tid == 0) {
                while (__hip_atomic_load(&loc->hf_words[HF_P0_DONE],
                                         __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) < n_p0_chunks) {
                    __builtin_amdgcn_s_sleep(2);
                }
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
            }
            __syncthreads();

            uint32_t* s_wsum = reinterpret_cast<uint32_t*>(smem_a);
            uint32_t running_tot = 0u;
            for (int base = 0; base < active_etot; base += 256) {
                const int idx = base + tid;
                const uint32_t c = (idx < active_etot) ? loc->send_cnt[idx] : 0u;
                uint32_t inc = c;
                #pragma unroll
                for (int d = 1; d < 64; d <<= 1) {
                    const uint32_t p = __shfl_up(inc, d, 64);
                    if (lane_id >= d) inc += p;
                }
                if (lane_id == 63) s_wsum[warp_id] = inc;
                __syncthreads();
                uint32_t wbase = running_tot;
                for (int w = 0; w < warp_id; ++w) wbase += s_wsum[w];
                const uint32_t exc = wbase + inc - c;
                if (idx < active_etot) {
                    loc->send_off[idx] = exc;
                    loc->send_cur[idx] = exc;
                    const int dst_r = idx / epr;
                    const int le = idx - dst_r * epr;
                    uint32_t* peer_roff = reinterpret_cast<uint32_t*>(peers_u[dst_r] + P.u_off.off_recv_src_off);
                    uint32_t* peer_rcnt = reinterpret_cast<uint32_t*>(peers_u[dst_r] + P.u_off.off_recv_cnt);
                    peer_roff[rank * epr + le] = exc;
                    peer_rcnt[rank * epr + le] = c;
                }
                running_tot += s_wsum[0] + s_wsum[1] + s_wsum[2] + s_wsum[3];
                __syncthreads();
            }
            if (tid == 0) loc->send_off[active_etot] = running_tot;
            hf_fence_system();
            __syncthreads();
            if (tid == 0) {
                __hip_atomic_store(&loc->hf_words[HF_P1_READY], 1u,
                                   __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
            }
        }
        if (tid == 0) {
            while (__hip_atomic_load(&loc->hf_words[HF_P1_READY],
                                     __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) == 0u) {
                __builtin_amdgcn_s_sleep(2);
            }
        }
        __syncthreads();

        // --- Phase 1B: Dynamic-chunk send_packed scatter + sm_idx==0 rank_barrier(0) + exp_blk_pref ---
        constexpr uint32_t kSpChunk = 512u;
        const uint32_t n_sp_chunks = (tot_pairs + kSpChunk - 1u) / kSpChunk;
        const FastDivU32 div_topk = FastDivU32::unpack_u64(P.div_topk_pk);
        uint32_t sp_done_here = 0u;
        while (true) {
            if (tid == 0) {
                sm_ctl_top[0] = __hip_atomic_fetch_add(&loc->hf_words[HF_SP_TICKET], 1u,
                                                       __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            }
            __syncthreads();
            const uint32_t ck = __builtin_hcu_readfirstlane(sm_ctl_top[0]);
            __syncthreads();
            if (ck >= n_sp_chunks) break;
            const uint32_t p0 = ck * kSpChunk;
            const uint32_t p1 = min(tot_pairs, p0 + kSpChunk);
            for (uint32_t p = p0 + uint32_t(tid); p < p1; p += 256u) {
                const uint32_t tok = (kTopk == 8) ? (p >> 3)
                                   : (!kGeneric ? (p / uint32_t(kTopk)) : div_topk.div(p));
                const uint32_t k   = (kTopk == 8) ? (p & 7u) : (p - tok * uint32_t(topk));
                const int64_t e64  = in_topk_idx[p];
                if (e64 >= 0 && e64 < active_etot) {
                    const uint32_t pos = atomicAdd(&loc->send_cur[int(e64)], 1u);
                    my_send_packed[pos] = (uint32_t(rank) << kMetaRankShift) | (tok << kMetaTokShift) | k;
                }
            }
            ++sp_done_here;
        }
        if (sp_done_here > 0u) {
            hf_fence_system();
            __syncthreads();
            if (tid == 0) {
                __hip_atomic_fetch_add(&loc->hf_words[HF_SP_DONE], sp_done_here,
                                       __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
            }
        }

        if (sm_idx == 0u) {
            if (tid == 0) {
                while (__hip_atomic_load(&loc->hf_words[HF_SP_DONE],
                                         __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) < n_sp_chunks) {
                    __builtin_amdgcn_s_sleep(2);
                }
            }
            __syncthreads();
        }
        } // end if (!kBf16Combine || !P.prep_inline)

        if (sm_idx == 0u) {
            rank_barrier_wave0(peers_u, rank, num_ranks, 0);
            __syncthreads();

            uint32_t* s_rc = reinterpret_cast<uint32_t*>(smem_a);
            const uint32_t* my_rcnt = reinterpret_cast<const uint32_t*>(my_u + P.u_off.off_recv_cnt);
            for (int i = tid; i < active_etot; i += 256) {
                s_rc[i] = my_rcnt[i];
            }
            __syncthreads();

            if (tid < 64) {
                int c0 = 0;
                if (tid < epr) {
                    for (int r = 0; r < num_ranks; ++r) c0 += int(s_rc[r * epr + tid]);
                }
                const int nb0 = (tid < epr) ? ((c0 + 127) >> 7) : 0;
                int inc0 = nb0, c_inc0 = c0;
                #pragma unroll
                for (int d = 1; d < 64; d <<= 1) {
                    const int p = __shfl_up(inc0, d, 64);   if (lane_id >= d) inc0 += p;
                    const int cp = __shfl_up(c_inc0, d, 64); if (lane_id >= d) c_inc0 += cp;
                }
                const int exc0 = inc0 - nb0;
                if (tid < epr) {
                    loc->exp_cnt[tid] = c0;
                    loc->exp_row128[tid] = exc0 * 128;
                    loc->exp_blk_pref[tid] = exc0;
                }
                const int tot_b0 = __shfl(inc0, 63, 64);
                const int tot_c0 = __shfl(c_inc0, 63, 64);
                if (epr <= 64) {
                    if (tid == epr - 1) {
                        loc->exp_blk_pref[epr] = inc0;
                        loc->hf_words[HF_TOT_BLKS] = uint32_t(inc0);
                        loc->hf_words[HF_RECV_TOT] = uint32_t(c_inc0);
                    }
                } else {
                    const int e1 = 64 + tid;
                    int c1 = 0;
                    if (e1 < epr) {
                        for (int r = 0; r < num_ranks; ++r) c1 += int(s_rc[r * epr + e1]);
                    }
                    const int nb1 = (e1 < epr) ? ((c1 + 127) >> 7) : 0;
                    int inc1 = nb1, c_inc1 = c1;
                    #pragma unroll
                    for (int d = 1; d < 64; d <<= 1) {
                        const int p = __shfl_up(inc1, d, 64);   if (lane_id >= d) inc1 += p;
                        const int cp = __shfl_up(c_inc1, d, 64); if (lane_id >= d) c_inc1 += cp;
                    }
                    const int exc1 = tot_b0 + inc1 - nb1;
                    if (e1 < epr) {
                        loc->exp_cnt[e1] = c1;
                        loc->exp_row128[e1] = exc1 * 128;
                        loc->exp_blk_pref[e1] = exc1;
                    }
                    if (e1 == epr - 1) {
                        loc->exp_blk_pref[epr] = tot_b0 + inc1;
                        loc->hf_words[HF_TOT_BLKS] = uint32_t(tot_b0 + inc1);
                        loc->hf_words[HF_RECV_TOT] = uint32_t(tot_c0 + c_inc1);
                    }
                }
            }
            __threadfence();
            __syncthreads();
            if (tid == 0) {
                __hip_atomic_store(&loc->hf_words[HF_PULL_READY], uint32_t(ep),
                                   __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
            }
        }
        if (tid == 0) {
            while (__hip_atomic_load(&loc->hf_words[HF_PULL_READY],
                                     __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) < uint32_t(ep)) {
                __builtin_amdgcn_s_sleep(4);
            }
        }
        __syncthreads();
        asm volatile("s_dcache_inv\n\ts_waitcnt lgkmcnt(0)\n" ::: "memory");

        tot_blks = ld_u32_smem(&loc->hf_words[HF_TOT_BLKS]);
        const uint32_t recv_total_u = ld_u32_smem(&loc->hf_words[HF_RECV_TOT]);
        const int P_raw = (P.P_hot > P.P_arg && int64_t(recv_total_u) * 100ll > int64_t(T) * topk * 115ll)
                        ? P.P_hot : P.P_arg;
        const uint32_t P_eff = (recv_total_u > 0u) ? uint32_t(max(1, min(P_raw, nblks))) : 0u;

        // --- Phase 2B: Logical-ID Dynamic Pull (sm_idx < P_eff) -> seamless Pull-then-Join ---
        if (sm_idx < P_eff) {
            uint64_t* s_peers_u  = reinterpret_cast<uint64_t*>(smem_a);
            uint32_t* smem_rcnt  = reinterpret_cast<uint32_t*>(smem_a + 256);
            uint32_t* smem_roff  = reinterpret_cast<uint32_t*>(smem_a + 4352);
            int32_t*  s_cnt      = reinterpret_cast<int32_t*>(smem_a + 8448);
            int32_t*  s_blk_pref = reinterpret_cast<int32_t*>(smem_a + 8960);
            if (tid < num_ranks) s_peers_u[tid] = reinterpret_cast<uint64_t>(peers_u[tid]);
            const uint32_t* my_rcnt = reinterpret_cast<const uint32_t*>(my_u + P.u_off.off_recv_cnt);
            const uint32_t* my_roff = reinterpret_cast<const uint32_t*>(my_u + P.u_off.off_recv_src_off);
            for (int i = tid; i < active_etot; i += 256) {
                smem_rcnt[i] = my_rcnt[i];
                smem_roff[i] = my_roff[i];
            }
            if (tid < epr) {
                s_cnt[tid] = loc->exp_cnt[tid];
                s_blk_pref[tid] = loc->exp_blk_pref[tid];
            }
            if (tid == epr) s_blk_pref[epr] = int32_t(tot_blks);
            __syncthreads();
            run_pull_dyn_1rtt<kH>(s_peers_u, smem_rcnt, smem_roff, s_cnt, s_blk_pref,
                                  loc, P.u_off, num_ranks, epr, recv_total_u, lane_id, H);
        }
        __syncthreads();
        asm volatile("buffer_wbinvl1_vol\n" ::: "memory");
    }

    // =================== PHASE 2C-2D: Offset-Binary MLS L1 + Zero-Spin Inline Quant ===================
    {
        LocalWorkHeader* loc = loc_g;
        const int8_t*   w13_ob      = reinterpret_cast<const int8_t*>(ld_u64_smem(&loc->phase_args[0]));
        const float*    w13s_tmaj   = reinterpret_cast<const float*>(ld_u64_smem(&loc->phase_args[1]));
        const float     clamp_val   = __uint_as_float(uint32_t(ld_u64_smem(&loc->phase_args[10]) >> 32));
        const int       epr         = int(uint32_t(ld_u64_smem(&loc->phase_args[13])));
        const uint64_t  h_ih        = kGeneric ? ld_u64_smem(&loc->phase_args[15]) : 0ull;
        const int       H           = kGeneric ? int(uint32_t(h_ih))       : kH;
        const int       IH          = kGeneric ? int(uint32_t(h_ih >> 32)) : kIH;
        const int       n_blk_l1    = kGeneric ? (IH >> 7) : (kIH / 128);
        const int       k1_stg      = kGeneric ? (H >> 6)  : (kH / 64);
        const FastDivU32 div_l1     = kGeneric ? FastDivU32::unpack_u64(ld_u64_smem(&loc->phase_args[16]))
                                               : FastDivU32{0u, 0u};
        const int8_t*   l1_a_i8     = reinterpret_cast<const int8_t*>(ld_u64_smem(&loc->l1_a_i8));
        const uint64_t* l1_a_sfrsum = reinterpret_cast<const uint64_t*>(ld_u64_smem(&loc->l1_a_sfrsum));
        uint16_t*       bf16_buf    = reinterpret_cast<uint16_t*>(ld_u64_smem(&loc->bf16_buf));
        int8_t*         q_buf       = reinterpret_cast<int8_t*>(ld_u64_smem(&loc->q_buf));
        uint64_t*       qs_sfrsum   = reinterpret_cast<uint64_t*>(ld_u64_smem(&loc->qs_sfrsum));
        uint32_t*       blk_arrived = reinterpret_cast<uint32_t*>(ld_u64_smem(&loc->blk_arrived));
        uint32_t*       l1_done     = reinterpret_cast<uint32_t*>(ld_u64_smem(&loc->l1_done));
        uint32_t*       q_done      = reinterpret_cast<uint32_t*>(ld_u64_smem(&loc->q_done));
        uint32_t* sm_ctl = reinterpret_cast<uint32_t*>(smem_a + 16368);
        const uint32_t tot_tasks = tot_blks * uint32_t(n_blk_l1);

        while (true) {
            if (tid == 0) sm_ctl[0] = atomicAdd(&loc->ticket_l1, 1u);
            __syncthreads();
            const uint32_t tk = __builtin_hcu_readfirstlane(sm_ctl[0]);
            if (tk >= tot_tasks) break;

            uint32_t e = 0u, pb = 0u, n_blk = 0u, m_blk = 0u, ec_u = 0u, er_u = 0u;
            if constexpr (L1_SCHED == 0) {
                pb = kGeneric ? div_l1.div(tk) : (tk / uint32_t(kIH / 128));
                n_blk = tk - pb * uint32_t(n_blk_l1);
                e = binsearch_epr_smem(loc->exp_blk_pref, pb, epr);
                uint32_t ep0_u, ep1_u;
                ld_4_smem(loc->exp_blk_pref + e, loc->exp_blk_pref + e + 1,
                          loc->exp_cnt + e, loc->exp_row128 + e, ep0_u, ep1_u, ec_u, er_u);
                m_blk = __builtin_hcu_readfirstlane(pb - ep0_u);
            } else {
                const uint32_t gapprox = kGeneric ? div_l1.div(tk) : (tk / uint32_t(kIH / 128));
                e = binsearch_epr_smem(loc->exp_blk_pref, gapprox, epr);
                uint32_t ep0_u, ep1_u;
                ld_4_smem(loc->exp_blk_pref + e, loc->exp_blk_pref + e + 1,
                          loc->exp_cnt + e, loc->exp_row128 + e, ep0_u, ep1_u, ec_u, er_u);
                const uint32_t nm = __builtin_hcu_readfirstlane(ep1_u - ep0_u);
                const uint32_t rem = tk - ep0_u * uint32_t(n_blk_l1);
                constexpr uint32_t GM_SZ = 4u;
                const uint32_t m0 = (kGeneric ? (div_l1.div(rem) >> 2)
                                              : (rem / (uint32_t(kIH / 128) * GM_SZ))) * GM_SZ;
                const uint32_t gm = min(GM_SZ, nm - m0);
                const uint32_t sub = rem - m0 * uint32_t(n_blk_l1);
                n_blk = __builtin_hcu_readfirstlane(sub / gm);
                m_blk = __builtin_hcu_readfirstlane(m0 + (sub - n_blk * gm));
                pb = __builtin_hcu_readfirstlane(ep0_u + m_blk);
            }
            const int32_t valid_m = __builtin_hcu_readfirstlane(min(128, int32_t(ec_u) - int32_t(m_blk) * 128));
            const uint64_t row0 = uint64_t(er_u) + uint64_t(m_blk) * 128ull;

            if (tid == 0) {
                while (ld_u32_glc(blk_arrived + pb) < uint32_t(valid_m)) __builtin_amdgcn_s_sleep(4);
            }
            __syncthreads();

            const int8_t*   a_p   = l1_a_i8 + row0 * uint64_t(H);
            const uint64_t* as_p  = l1_a_sfrsum + row0;
            const int8_t*   wb_p  = w13_ob + (int64_t(e) * n_blk_l1 + n_blk) * (int64_t(k1_stg) * 8ll * 1024ll);
            const float*    wbs_p = w13s_tmaj + (int64_t(e) * n_blk_l1 + n_blk) * 256ll;
            uint16_t*       out_p = bf16_buf + row0 * uint64_t(IH);

            if (valid_m <= 32) {
                l1_mls_256t_tile_ob<32, kH, kIH, kFastMath>(
                    a_p, as_p, wb_p, wbs_p, valid_m, int32_t(n_blk) * 128, warp_id, lane_id, smem_a, out_p, clamp_val, H, IH);
            } else if (valid_m <= 64) {
                l1_mls_256t_tile_ob<64, kH, kIH, kFastMath>(
                    a_p, as_p, wb_p, wbs_p, valid_m, int32_t(n_blk) * 128, warp_id, lane_id, smem_a, out_p, clamp_val, H, IH);
            } else if constexpr (ENABLE_BM96) {
                if (valid_m <= 96) {
                    l1_mls_256t_tile_ob<96, kH, kIH, kFastMath>(
                        a_p, as_p, wb_p, wbs_p, valid_m, int32_t(n_blk) * 128, warp_id, lane_id, smem_a, out_p, clamp_val, H, IH);
                } else {
                    l1_mls_256t_tile_ob<128, kH, kIH, kFastMath>(
                        a_p, as_p, wb_p, wbs_p, valid_m, int32_t(n_blk) * 128, warp_id, lane_id, smem_a, out_p, clamp_val, H, IH);
                }
            } else {
                l1_mls_256t_tile_ob<128, kH, kIH, kFastMath>(
                    a_p, as_p, wb_p, wbs_p, valid_m, int32_t(n_blk) * 128, warp_id, lane_id, smem_a, out_p, clamp_val, H, IH);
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
                fast_fullrow_bf16_to_i8_sfrsum<kIH>(
                    bf16_buf + row0 * uint64_t(IH), q_buf + row0 * uint64_t(IH), qs_sfrsum + row0,
                    0, valid_m, warp_id, lane_id, IH);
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

    // =================== PHASE 3: Offset-Binary MLS L2 + Task-Count Completion ===================
    {
        LocalWorkHeader* loc = loc_g;
        const int8_t*   w2_ob         = reinterpret_cast<const int8_t*>(ld_u64_smem(&loc->phase_args[2]));
        const float*    w2s_ob        = reinterpret_cast<const float*>(ld_u64_smem(&loc->phase_args[3]));
        uint8_t* const* peers_c       = reinterpret_cast<uint8_t* const*>(ld_u64_smem(&loc->phase_args[5]));
        const uint64_t  rnr           = ld_u64_smem(&loc->phase_args[9]);
        const int       num_ranks     = int(uint32_t(rnr >> 32));
        const uint64_t  epr_tk        = ld_u64_smem(&loc->phase_args[13]);
        const int       epr           = int(uint32_t(epr_tk));
        const int       topk          = kGeneric ? int(uint32_t(epr_tk >> 32)) : kTopk;
        const uint64_t  h_ih          = kGeneric ? ld_u64_smem(&loc->phase_args[15]) : 0ull;
        const int       H             = kGeneric ? int(uint32_t(h_ih))       : kH;
        const int       IH            = kGeneric ? int(uint32_t(h_ih >> 32)) : kIH;
        const int       n_blk_l2      = kGeneric ? (H >> 8)  : (kH / 256);
        const int       k2_stg        = kGeneric ? (IH >> 6) : (kIH / 64);
        const FastDivU32 div_l2       = kGeneric ? FastDivU32::unpack_u64(ld_u64_smem(&loc->phase_args[17]))
                                                 : FastDivU32{0u, 0u};
        const int8_t*   q_buf         = reinterpret_cast<const int8_t*>(ld_u64_smem(&loc->q_buf));
        const uint64_t* qs_sfrsum     = reinterpret_cast<const uint64_t*>(ld_u64_smem(&loc->qs_sfrsum));
        const uint32_t* l1_meta_ptr   = reinterpret_cast<const uint32_t*>(ld_u64_smem(&loc->l1_meta));
        float*          l_comb_sc_ptr = reinterpret_cast<float*>(ld_u64_smem(&loc->local_comb_sc));
        uint32_t*       q_done        = reinterpret_cast<uint32_t*>(ld_u64_smem(&loc->q_done));
        uint32_t* sm_ctl = reinterpret_cast<uint32_t*>(smem_a + 16368);
        const int l2_bands[2] = {2 * warp_id, 2 * warp_id + 1};
        const uint32_t tot_tasks = tot_blks * uint32_t(n_blk_l2);

        uint64_t cached_peer_comb_i8 = 0ull;
        if (tid < num_ranks) cached_peer_comb_i8 = reinterpret_cast<uint64_t>(peers_c[tid]);
        asm volatile("buffer_wbinvl1_vol\n" ::: "memory");
        bool all_q_ready = false;
        uint32_t l2_done_here = 0u;

        while (true) {
            if (tid == 0) sm_ctl[0] = atomicAdd(&loc->ticket_l2, 1u);
            s_bar_lgkm();
            const uint32_t tk = __builtin_hcu_readfirstlane(sm_ctl[0]);
            if (tk >= tot_tasks) break;

            const uint32_t gapprox = kGeneric ? div_l2.div(tk) : (tk / uint32_t(kH / 256));
            const uint32_t e = binsearch_epr_smem(loc->exp_blk_pref, gapprox, epr);
            uint32_t ep0, ep1, ec_u, er_u;
            ld_4_smem(loc->exp_blk_pref + e, loc->exp_blk_pref + e + 1,
                      loc->exp_cnt + e, loc->exp_row128 + e, ep0, ep1, ec_u, er_u);
            const uint32_t nm = __builtin_hcu_readfirstlane(ep1 - ep0);
            const uint32_t rem = tk - ep0 * uint32_t(n_blk_l2);
            const uint32_t tile_n = __builtin_hcu_readfirstlane(rem / nm);
            const uint32_t m_blk  = __builtin_hcu_readfirstlane(rem - tile_n * nm);
            const uint32_t pb = __builtin_hcu_readfirstlane(ep0 + m_blk);
            const int32_t valid_m = __builtin_hcu_readfirstlane(min(128, int32_t(ec_u) - int32_t(m_blk) * 128));
            const uint64_t row0 = uint64_t(er_u) + uint64_t(m_blk) * 128ull;

            if (!all_q_ready) {
                if (tid == 0) {
                    uint32_t flg = 0u;
                    if (__hip_atomic_load(&loc->q_all_done, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) >= tot_blks) {
                        flg = 2u;
                    } else {
                        while (__hip_atomic_load(q_done + pb, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) < 4u) {
                            flg = 1u;
                            __builtin_amdgcn_s_sleep(4);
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

            const int8_t*   q_p   = q_buf + row0 * uint64_t(IH);
            const uint64_t* qs_p  = qs_sfrsum + row0;
            const int8_t*   w2_p  = w2_ob + (int64_t(e) * n_blk_l2 + tile_n) * (int64_t(k2_stg) * 8ll * 1024ll);
            const float*    w2s_p = w2s_ob + int64_t(e) * H + int64_t(tile_n) * 256;

            if constexpr (kBf16Combine) {
                uint8_t* const* peers_c = reinterpret_cast<uint8_t* const*>(ld_u64_smem(&loc->phase_args[5]));
                if (valid_m <= 32) {
                    l2_mls_256t_bf16_tile_ob<32, kH, kIH, kTopk>(
                        q_p, qs_p, w2_p, w2s_p, peers_c, l1_meta_ptr,
                        row0, tile_n, valid_m, warp_id, lane_id, l2_bands, smem_a, H, IH, topk);
                } else if (valid_m <= 64) {
                    l2_mls_256t_bf16_tile_ob<64, kH, kIH, kTopk>(
                        q_p, qs_p, w2_p, w2s_p, peers_c, l1_meta_ptr,
                        row0, tile_n, valid_m, warp_id, lane_id, l2_bands, smem_a, H, IH, topk);
                } else if constexpr (ENABLE_BM96) {
                    if (valid_m <= 96) {
                        l2_mls_256t_bf16_tile_ob<96, kH, kIH, kTopk>(
                            q_p, qs_p, w2_p, w2s_p, peers_c, l1_meta_ptr,
                            row0, tile_n, valid_m, warp_id, lane_id, l2_bands, smem_a, H, IH, topk);
                    } else {
                        l2_mls_256t_bf16_tile_ob<128, kH, kIH, kTopk>(
                            q_p, qs_p, w2_p, w2s_p, peers_c, l1_meta_ptr,
                            row0, tile_n, valid_m, warp_id, lane_id, l2_bands, smem_a, H, IH, topk);
                    }
                } else {
                    l2_mls_256t_bf16_tile_ob<128, kH, kIH, kTopk>(
                        q_p, qs_p, w2_p, w2s_p, peers_c, l1_meta_ptr,
                        row0, tile_n, valid_m, warp_id, lane_id, l2_bands, smem_a, H, IH, topk);
                }
            } else {
                if (valid_m <= 32) {
                    l2_mls_256t_blk256_tile_ob<32, kH, kIH, kTopk>(
                        q_p, qs_p, w2_p, w2s_p, cached_peer_comb_i8, l1_meta_ptr, l_comb_sc_ptr,
                        row0, tile_n, valid_m, num_ranks, tid, warp_id, lane_id, l2_bands, smem_a, H, IH, topk);
                } else if (valid_m <= 64) {
                    l2_mls_256t_blk256_tile_ob<64, kH, kIH, kTopk>(
                        q_p, qs_p, w2_p, w2s_p, cached_peer_comb_i8, l1_meta_ptr, l_comb_sc_ptr,
                        row0, tile_n, valid_m, num_ranks, tid, warp_id, lane_id, l2_bands, smem_a, H, IH, topk);
                } else if constexpr (ENABLE_BM96) {
                    if (valid_m <= 96) {
                        l2_mls_256t_blk256_tile_ob<96, kH, kIH, kTopk>(
                            q_p, qs_p, w2_p, w2s_p, cached_peer_comb_i8, l1_meta_ptr, l_comb_sc_ptr,
                            row0, tile_n, valid_m, num_ranks, tid, warp_id, lane_id, l2_bands, smem_a, H, IH, topk);
                    } else {
                        l2_mls_256t_blk256_tile_ob<128, kH, kIH, kTopk>(
                            q_p, qs_p, w2_p, w2s_p, cached_peer_comb_i8, l1_meta_ptr, l_comb_sc_ptr,
                            row0, tile_n, valid_m, num_ranks, tid, warp_id, lane_id, l2_bands, smem_a, H, IH, topk);
                    }
                } else {
                    l2_mls_256t_blk256_tile_ob<128, kH, kIH, kTopk>(
                        q_p, qs_p, w2_p, w2s_p, cached_peer_comb_i8, l1_meta_ptr, l_comb_sc_ptr,
                        row0, tile_n, valid_m, num_ranks, tid, warp_id, lane_id, l2_bands, smem_a, H, IH, topk);
                }
            }
            ++l2_done_here;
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
            uint8_t* const* peers_u = reinterpret_cast<uint8_t* const*>(ld_u64_smem(&loc->phase_args[4]));
            const uint64_t rnr      = ld_u64_smem(&loc->phase_args[9]);
            const int rank          = int(uint32_t(rnr));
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
    }

    // =================== PHASE 4: Dynamic-Block comb_sc Push + sm_idx==0 Barrier(1) ===================
    if constexpr (!kBf16Combine) {
        LocalWorkHeader* loc = loc_g;
        uint8_t* const* peers_u       = reinterpret_cast<uint8_t* const*>(ld_u64_smem(&loc->phase_args[4]));
        uint8_t* const* peers_c       = reinterpret_cast<uint8_t* const*>(ld_u64_smem(&loc->phase_args[5]));
        const uint64_t  rnr           = ld_u64_smem(&loc->phase_args[9]);
        const int       rank          = int(uint32_t(rnr));
        const int       num_ranks     = int(uint32_t(rnr >> 32));
        const uint64_t  epr_tk        = ld_u64_smem(&loc->phase_args[13]);
        const int       epr           = int(uint32_t(epr_tk));
        const int       topk          = kGeneric ? int(uint32_t(epr_tk >> 32)) : kTopk;
        const int       H             = kGeneric ? int(uint32_t(ld_u64_smem(&loc->phase_args[15]))) : kH;
        const int       n_blk_l2      = kGeneric ? (H >> 8) : (kH / 256);
        const uint64_t  comb_sc_off   = ld_u64_smem(&loc->phase_args[14]);
        const uint32_t* l1_meta_ptr   = reinterpret_cast<const uint32_t*>(ld_u64_smem(&loc->l1_meta));
        const float*    l_comb_sc_ptr = reinterpret_cast<const float*>(ld_u64_smem(&loc->local_comb_sc));
        uint64_t* s_peers_c = reinterpret_cast<uint64_t*>(smem_a);
        uint32_t* sm_ctl = reinterpret_cast<uint32_t*>(smem_a + 16368);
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
            const uint32_t m_blk = __builtin_hcu_readfirstlane(pb - ep0);
            const int32_t valid_m = __builtin_hcu_readfirstlane(min(128, int32_t(ec_u) - int32_t(m_blk) * 128));
            const int32_t row0 = int32_t(er_u + m_blk * 128u);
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
    }

    // =================== PHASE 5: Dynamic-Chunk TopK-Sum + Non-Blocking Slot Retire ===================
    {
        LocalWorkHeader* loc = loc_g;
        const uint8_t* my_c_base   = reinterpret_cast<const uint8_t*>(ld_u64_smem(&loc->phase_args[6]));
        const uint64_t comb_sc_off = ld_u64_smem(&loc->phase_args[14]);
        const int8_t*  my_comb_i8  = reinterpret_cast<const int8_t*>(my_c_base);
        const float*   my_comb_sc  = reinterpret_cast<const float*>(my_c_base + comb_sc_off);
        const float*   topk_w      = reinterpret_cast<const float*>(ld_u64_smem(&loc->phase_args[7]));
        uint16_t*      out_y       = reinterpret_cast<uint16_t*>(ld_u64_smem(&loc->phase_args[8]));
        const int      T           = int(uint32_t(ld_u64_smem(&loc->phase_args[10])));
        const int      topk        = kGeneric ? int(uint32_t(ld_u64_smem(&loc->phase_args[13]) >> 32)) : kTopk;
        const int      H           = kGeneric ? int(uint32_t(ld_u64_smem(&loc->phase_args[15]))) : kH;
        const int      n_blk_l2    = kGeneric ? (H >> 8) : (kH / 256);
        const int      n_chunks    = kGeneric ? (H >> 4) : (kH / 16);
        const FastDivU32 div_l2    = kGeneric ? FastDivU32::unpack_u64(ld_u64_smem(&loc->phase_args[17]))
                                              : FastDivU32{0u, 0u};
        uint32_t* sm_ctl = reinterpret_cast<uint32_t*>(smem_a + 16368);
        if constexpr (kBf16Combine) {
            const uint16_t* my_comb_bf16 = reinterpret_cast<const uint16_t*>(my_c_base);
            constexpr uint32_t kK3Chunk = 1024u;
            const int n_bf_chunks = kGeneric ? (H >> 3) : (kH / 8);
            const uint32_t tot = uint32_t(T) * uint32_t(n_bf_chunks);
            const uint32_t n_k3_chunks = (tot + kK3Chunk - 1u) / kK3Chunk;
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
                    const int tok = int(idx) / n_bf_chunks;
                    const int col = (int(idx) - tok * n_bf_chunks) * 8;
                    f32x2_t acc[4] = {{0.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f}};
                    const int64_t tok_k_base = int64_t(tok) * topk;
                    if constexpr (kTopk == 8) {
                        float wA[4], wB[4];
                        intx4 qA[4], qB[4];
                        #pragma unroll
                        for (int k = 0; k < 4; ++k) {
                            wA[k] = gld_f32(topk_w + tok_k_base + k);
                            qA[k] = gld_i32x4(my_comb_bf16 + (tok_k_base + k) * kH + col);
                        }
                        __builtin_amdgcn_sched_barrier(0);
                        #pragma unroll
                        for (int k = 0; k < 4; ++k) {
                            wB[k] = gld_f32(topk_w + tok_k_base + 4 + k);
                            qB[k] = gld_i32x4(my_comb_bf16 + (tok_k_base + 4 + k) * kH + col);
                        }
                        __builtin_amdgcn_sched_barrier(0);
                        asm volatile("s_waitcnt vmcnt(8)\n"
                                     : "+v"(wA[0]), "+v"(wA[1]), "+v"(wA[2]), "+v"(wA[3]),
                                       "+v"(qA[0]), "+v"(qA[1]), "+v"(qA[2]), "+v"(qA[3]) :: "memory");
                        __builtin_amdgcn_sched_barrier(0);
                        #pragma unroll
                        for (int k = 0; k < 4; ++k) {
                            const f32x2_t wv = {wA[k], wA[k]};
                            #pragma unroll
                            for (int j = 0; j < 4; ++j) {
                                const uint32_t u = uint32_t(qA[k][j]);
                                const f32x2_t bv = {__uint_as_float(u << 16), __uint_as_float(u & 0xffff0000u)};
                                acc[j] = pk_fma_f32(bv, wv, acc[j]);
                            }
                        }
                        asm volatile("s_waitcnt vmcnt(0)\n"
                                     : "+v"(wB[0]), "+v"(wB[1]), "+v"(wB[2]), "+v"(wB[3]),
                                       "+v"(qB[0]), "+v"(qB[1]), "+v"(qB[2]), "+v"(qB[3]) :: "memory");
                        __builtin_amdgcn_sched_barrier(0);
                        #pragma unroll
                        for (int k = 0; k < 4; ++k) {
                            const f32x2_t wv = {wB[k], wB[k]};
                            #pragma unroll
                            for (int j = 0; j < 4; ++j) {
                                const uint32_t u = uint32_t(qB[k][j]);
                                const f32x2_t bv = {__uint_as_float(u << 16), __uint_as_float(u & 0xffff0000u)};
                                acc[j] = pk_fma_f32(bv, wv, acc[j]);
                            }
                        }
                    } else {
                        for (int k = 0; k < topk; ++k) {
                            const float w = gld_f32(topk_w + tok_k_base + k);
                            const intx4 q = gld_i32x4(my_comb_bf16 + (tok_k_base + k) * H + col);
                            const f32x2_t wv = {w, w};
                            #pragma unroll
                            for (int j = 0; j < 4; ++j) {
                                const uint32_t u = uint32_t(q[j]);
                                const f32x2_t bv = {__uint_as_float(u << 16), __uint_as_float(u & 0xffff0000u)};
                                acc[j] = pk_fma_f32(bv, wv, acc[j]);
                            }
                        }
                    }
                    u32x4_t out;
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) out[j] = cvt_pk_bf16(acc[j][0], acc[j][1]);
                    gst_u32x4(out_y + int64_t(tok) * H + col, out);
                }
            }
        } else {
        constexpr uint32_t kK3Chunk = 1024u;
        const uint32_t tot = uint32_t(T) * uint32_t(n_chunks);
        const uint32_t n_k3_chunks = (tot + kK3Chunk - 1u) / kK3Chunk;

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
                int tok, col, blk;
                if constexpr (!kGeneric) {
                    constexpr int kChunks = kH / 16;
                    tok = int(idx) / kChunks;
                    col = (int(idx) - tok * kChunks) * 16;
                    blk = col >> 8;
                } else {
                    const uint32_t q16 = idx >> 4;
                    const uint32_t r16 = idx & 15u;
                    tok = int(div_l2.div(q16));
                    blk = int(q16) - tok * n_blk_l2;
                    col = ((blk << 4) | int(r16)) * 16;
                }
                f32x2_t acc[8];
                #pragma unroll
                for (int i = 0; i < 8; ++i) acc[i] = {0.0f, 0.0f};
                if constexpr (kTopk == 3) {
                    constexpr int kNBlkL2 = kH / 256;
                    float scA[3], wA[3];
                    intx4 qA[3];
                    #pragma unroll
                    for (int k = 0; k < 3; ++k) {
                        scA[k] = gld_f32(my_comb_sc + (int64_t(tok) * 3 + k) * kNBlkL2 + blk);
                        wA[k]  = gld_f32(topk_w + int64_t(tok) * 3 + k);
                        qA[k]  = gld_i32x4(my_comb_i8 + (int64_t(tok) * 3 + k) * kH + col);
                    }
                    __builtin_amdgcn_sched_barrier(0);
                    asm volatile("s_waitcnt vmcnt(0)\n"
                                 : "+v"(scA[0]), "+v"(scA[1]), "+v"(scA[2]),
                                   "+v"(wA[0]),  "+v"(wA[1]),  "+v"(wA[2]),
                                   "+v"(qA[0]),  "+v"(qA[1]),  "+v"(qA[2]) :: "memory");
                    __builtin_amdgcn_sched_barrier(0);
                    #pragma unroll
                    for (int k = 0; k < 3; ++k) {
                        const float s = scA[k] * wA[k];
                        const f32x2_t sv = {s, s};
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const int32_t v = qA[k][j];
                            acc[2 * j + 0] = pk_fma_f32(f32x2_t{cvt_i8_b0(v), cvt_i8_b1(v)}, sv, acc[2 * j + 0]);
                            acc[2 * j + 1] = pk_fma_f32(f32x2_t{cvt_i8_b2(v), cvt_i8_b3(v)}, sv, acc[2 * j + 1]);
                        }
                    }
                } else if constexpr (kTopk == 6 || kTopk == 8) {
                    constexpr int kNBlkL2 = kH / 256;
                    constexpr int kHalfK = kTopk / 2;
                    float scA[kHalfK], scB[kHalfK], wA[kHalfK], wB[kHalfK];
                    intx4 qA[kHalfK], qB[kHalfK];

                    #pragma unroll
                    for (int k = 0; k < kHalfK; ++k) {
                        scA[k] = gld_f32(my_comb_sc + (int64_t(tok) * kTopk + k) * kNBlkL2 + blk);
                        wA[k]  = gld_f32(topk_w + int64_t(tok) * kTopk + k);
                        qA[k]  = gld_i32x4(my_comb_i8 + (int64_t(tok) * kTopk + k) * kH + col);
                    }
                    __builtin_amdgcn_sched_barrier(0);
                    #pragma unroll
                    for (int k = 0; k < kHalfK; ++k) {
                        const int kk = kHalfK + k;
                        scB[k] = gld_f32(my_comb_sc + (int64_t(tok) * kTopk + kk) * kNBlkL2 + blk);
                        wB[k]  = gld_f32(topk_w + int64_t(tok) * kTopk + kk);
                        qB[k]  = gld_i32x4(my_comb_i8 + (int64_t(tok) * kTopk + kk) * kH + col);
                    }
                    __builtin_amdgcn_sched_barrier(0);
                    if constexpr (kHalfK == 3) {
                        asm volatile("s_waitcnt vmcnt(9)\n"
                                     : "+v"(scA[0]), "+v"(scA[1]), "+v"(scA[2]),
                                       "+v"(wA[0]),  "+v"(wA[1]),  "+v"(wA[2]),
                                       "+v"(qA[0]),  "+v"(qA[1]),  "+v"(qA[2]) :: "memory");
                    } else {
                        asm volatile("s_waitcnt vmcnt(12)\n"
                                     : "+v"(scA[0]), "+v"(scA[1]), "+v"(scA[2]), "+v"(scA[3]),
                                       "+v"(wA[0]),  "+v"(wA[1]),  "+v"(wA[2]),  "+v"(wA[3]),
                                       "+v"(qA[0]),  "+v"(qA[1]),  "+v"(qA[2]),  "+v"(qA[3]) :: "memory");
                    }
                    __builtin_amdgcn_sched_barrier(0);
                    #pragma unroll
                    for (int k = 0; k < kHalfK; ++k) {
                        const float s = scA[k] * wA[k];
                        const f32x2_t sv = {s, s};
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const int32_t v = qA[k][j];
                            acc[2 * j + 0] = pk_fma_f32(f32x2_t{cvt_i8_b0(v), cvt_i8_b1(v)}, sv, acc[2 * j + 0]);
                            acc[2 * j + 1] = pk_fma_f32(f32x2_t{cvt_i8_b2(v), cvt_i8_b3(v)}, sv, acc[2 * j + 1]);
                        }
                    }
                    if constexpr (kHalfK == 3) {
                        asm volatile("s_waitcnt vmcnt(0)\n"
                                     : "+v"(scB[0]), "+v"(scB[1]), "+v"(scB[2]),
                                       "+v"(wB[0]),  "+v"(wB[1]),  "+v"(wB[2]),
                                       "+v"(qB[0]),  "+v"(qB[1]),  "+v"(qB[2]) :: "memory");
                    } else {
                        asm volatile("s_waitcnt vmcnt(0)\n"
                                     : "+v"(scB[0]), "+v"(scB[1]), "+v"(scB[2]), "+v"(scB[3]),
                                       "+v"(wB[0]),  "+v"(wB[1]),  "+v"(wB[2]),  "+v"(wB[3]),
                                       "+v"(qB[0]),  "+v"(qB[1]),  "+v"(qB[2]),  "+v"(qB[3]) :: "memory");
                    }
                    __builtin_amdgcn_sched_barrier(0);
                    #pragma unroll
                    for (int k = 0; k < kHalfK; ++k) {
                        const float s = scB[k] * wB[k];
                        const f32x2_t sv = {s, s};
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const int32_t v = qB[k][j];
                            acc[2 * j + 0] = pk_fma_f32(f32x2_t{cvt_i8_b0(v), cvt_i8_b1(v)}, sv, acc[2 * j + 0]);
                            acc[2 * j + 1] = pk_fma_f32(f32x2_t{cvt_i8_b2(v), cvt_i8_b3(v)}, sv, acc[2 * j + 1]);
                        }
                    }
                } else {
                    // Generic branchless 4+4 pipelined TopK-Sum supporting any topk in [1, 32] (0 spill, 0 PHI hazard).
                    // Out-of-range lanes clamp to (topk - 1) (already L1-hot) so all loads are unconditional
                    // and no un-waited load crosses a loop backedge.
                    float scA[4], scB[4], wA[4], wB[4];
                    intx4 qA[4], qB[4];
                    const int64_t tok_k_base = int64_t(tok) * topk;
                    const int last_k = topk - 1;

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
        } // end else (!kBf16Combine)

        // Non-blocking slot retirement: last exiting CTA publishes retired_epoch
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
        }
    }
}

}  // namespace deep_gemm::mega::w4a8_mls
