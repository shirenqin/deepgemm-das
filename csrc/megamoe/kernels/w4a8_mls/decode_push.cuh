// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT

// OPT-1 + OPT-2: Generic Direct Peer Push Decode for gfx938 W4A8 MLS.
// Absorbs:
//   - Fused BF16 pre-quantization + direct P2P push into expert inbox (from wfp4a8_ours)
//   - Independent M<=64 work units + dynamic BM=16/32/64 + hot-expert-first order (from 67ce9a54)
// Generic across EP1..EP32, V4.1 (H=5120, IH=2304, TK=6) & V4.2 (H=6144, IH=2048, TK=8),
// and any H in [256, 8192] divisible by 1024, IH % 256 == 0, topk in [1, 32], t_max <= 256.
// Zero-grid-sync 2-slot HangFixMailbox ring, 100% HIP Graph & partial-CU (GRID=1..288) safe.

#pragma once

#include "mega_moe_decode_w4a8_mls.cuh"
#include "decode_gemm_k128.cuh"

namespace deep_gemm::mega::w4a8_mls {

struct alignas(16) PushWorkDesc {
    int32_t  expert;
    int32_t  valid;    // 1..64
    uint32_t in_row;   // offset into my_push_data / my_push_meta
    uint32_t out_row;  // offset into local bf16_buf / q_buf / qs_sfrsum
};

// Direct BF16 P2P coalesced epilogue reading meta.w straight from push_meta (zero l1_meta copy).
template <int M_TILES>
__device__ __forceinline__ void decode_l2_epilogue_bf16_p2p_push(
    vec4_int (&acc)[M_TILES][4],
    const uint64_t* __restrict__ qs_rsum_ptr,
    const float* __restrict__ w2s_tile,
    const uint4* __restrict__ push_meta_base,
    uint8_t* const* __restrict__ peers_c,
    uint64_t in_row_base,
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
    s_bar_lgkm();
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
                const uint32_t meta = push_meta_base[in_row_base + uint64_t(r_base_mi + r_in)].w;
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

// Quantize one BF16 row into smem_a (int8_t[H]) and immediately push via all 4 waves in parallel.
// Single HBM read of x_bf16 when H <= 8192 (4 passes * 2048 elems max = 8192).
template <bool TopkIdxI64, bool TopkWeightsBf16, bool kUseAgg>
__device__ __forceinline__ void push_quant_and_send_one_row(
    const uint16_t* __restrict__ prep_x,
    const void* __restrict__ prep_ti,
    const void* __restrict__ prep_tw,
    float* __restrict__ my_topk_w_out,
    uint8_t* const* __restrict__ peers_u,
    const UncachedIpcOffsets& u_off,
    int row,
    int rank,
    int num_ranks,
    int epr,
    int H,
    int topk,
    const FastDivU32& div_epr,
    char* smem_a,
    float (&sm_wmax)[4],
    int32_t (&sm_wsum)[4],
    float& sm_rscale,
    int32_t& sm_rsum,
    int32_t (&sm_topk_e)[kMaxTopk],
    uint32_t (&sm_topk_w)[kMaxTopk],
    uint32_t* __restrict__ agg_ws,
    uint32_t e_tot_pad,
    uint32_t n_pushers,
    uint32_t sm_idx,
    uint32_t ep_cur,
    int tid,
    int warp_id,
    int lane_id)
{
    const int active_etot = num_ranks * epr;
    const int64_t x_row_off = int64_t(row) * H;
    const int64_t tk_row_off = int64_t(row) * topk;

    // 1. Load topk_idx & topk_weights into LDS and mirror topk_weights for Phase 5 Combine
    if (tid < topk) {
        const int64_t roff = tk_row_off + tid;
        const int64_t e64 = TopkIdxI64
            ? static_cast<const int64_t*>(prep_ti)[roff]
            : int64_t(static_cast<const int32_t*>(prep_ti)[roff]);
        const float w = TopkWeightsBf16
            ? mls_bf16_to_f32(static_cast<const uint16_t*>(prep_tw)[roff])
            : static_cast<const float*>(prep_tw)[roff];
        sm_topk_e[tid] = (e64 >= 0 && e64 < active_etot) ? int32_t(e64) : -1;
        sm_topk_w[tid] = __float_as_uint(w);
        my_topk_w_out[roff] = w;
    }

    // 2. Single-pass BF16 load -> amax (supports H <= 8192 with 256 threads * 8 BF16/iter)
    const uint4* x_vec = reinterpret_cast<const uint4*>(prep_x + x_row_off);
    const int n_vec = H >> 3;  // H / 8
    uint4 xv[4];
    float local_max = 0.0f;
    #pragma unroll
    for (int it = 0; it < 4; ++it) {
        const int idx = tid + it * 256;
        if (idx < n_vec) {
            xv[it] = x_vec[idx];
            const uint16_t* h = reinterpret_cast<const uint16_t*>(&xv[it]);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                local_max = fmaxf(local_max, fabsf(mls_bf16_to_f32(h[j])));
            }
        }
    }
    const float wmax = mls_wave_reduce_max_64(local_max);
    if (lane_id == 0) sm_wmax[warp_id] = wmax;
    __syncthreads();
    if (tid == 0) {
        float amax = fmaxf(fmaxf(sm_wmax[0], sm_wmax[1]), fmaxf(sm_wmax[2], sm_wmax[3]));
        sm_rscale = fmaxf(amax, 1.0e-4f) * (1.0f / 127.0f);
    }

    // Rank-Aggregated Local Atomic + Reserve: count locally in L2 right after sm_topk_e is synced,
    // then immediately run agg_done barrier & issue 1 remote atomicAdd_system per (rank, expert)
    // so remote reservations overlap with local BF16 quantization (Steps 3-4)!
    const int wk0 = (warp_id + (rank & 3)) & 3;
    uint32_t* const sm_loc_ord = kUseAgg ? reinterpret_cast<uint32_t*>(smem_a + 16000) : nullptr;
    if constexpr (kUseAgg) {
        uint32_t* const agg_cnt   = agg_ws;
        uint32_t* const agg_base  = agg_ws + e_tot_pad;
        uint32_t* const agg_done  = agg_base + e_tot_pad;
        uint32_t* const agg_ready = agg_done + 16u;
        if (lane_id == 0) {
            #pragma unroll
            for (int ki = 0; ki < 4; ++ki) {
                const int k = wk0 + ki * 4;
                if (k < topk) {
                    const int e = sm_topk_e[k];
                    if (e >= 0) {
                        sm_loc_ord[warp_id * 4 + ki] = __hip_atomic_fetch_add(
                            agg_cnt + e, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                    }
                }
            }
        }
        __threadfence();
        __syncthreads();
        if (tid == 0) {
            const uint32_t prev = __hip_atomic_fetch_add(agg_done, 1u,
                                                         __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
            if (prev == (n_pushers - 1u)) {
                __hip_atomic_store(agg_ready, ep_cur, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
            } else {
                while (__hip_atomic_load(agg_ready, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) < ep_cur) {
                    __builtin_amdgcn_s_sleep(1);
                }
            }
        }
        __syncthreads();
        const uint32_t e_tot = uint32_t(active_etot);
        const uint32_t gtid = sm_idx * 256u + uint32_t(tid);
        const uint32_t gstr = n_pushers * 256u;
        for (uint32_t e = gtid; e < e_tot; e += gstr) {
            const uint32_t c = agg_cnt[e];
            if (c > 0u) {
                const uint32_t dst_r = div_epr.div(e);
                const uint32_t loc_e = e - dst_r * uint32_t(epr);
                uint32_t* cnt_p = reinterpret_cast<uint32_t*>(peers_u[dst_r] + u_off.off_push_cnt) + loc_e;
                const uint32_t base = __hip_atomic_fetch_add(cnt_p, c, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
                __hip_atomic_store(agg_base + e, base, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
            }
        }
    } else {
        __syncthreads();
    }

    const float scale = sm_rscale;
    const float inv_scale = 1.0f / scale;
    const uint32_t sf_bits = __float_as_uint(scale);

    // 3. Quantize from VGPRs directly into smem_a[0..H-1] + row_sum reduction
    int32_t local_sum = 0;
    uint2* sm_i8_v = reinterpret_cast<uint2*>(smem_a);
    #pragma unroll
    for (int it = 0; it < 4; ++it) {
        const int idx = tid + it * 256;
        if (idx < n_vec) {
            const uint16_t* h = reinterpret_cast<const uint16_t*>(&xv[it]);
            uint64_t packed = 0ull;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int8_t q = mls_quantize_i8(mls_bf16_to_f32(h[j]) * inv_scale);
                local_sum += int32_t(q);
                packed |= (uint64_t(uint8_t(q)) << (j * 8));
            }
            sm_i8_v[idx] = make_uint2(uint32_t(packed), uint32_t(packed >> 32));
        }
    }
    const int32_t wsum = mls_wave_reduce_sum_64(local_sum);
    if (lane_id == 0) sm_wsum[warp_id] = wsum;
    __syncthreads();
    if (tid == 0) {
        sm_rsum = sm_wsum[0] + sm_wsum[1] + sm_wsum[2] + sm_wsum[3];
    }
    __syncthreads();
    const uint32_t rsum_bits = uint32_t(sm_rsum);

    // 4. Load quantized row from smem_a into wave VGPRs ONCE (1024 B/chunk across 64 lanes)
    typedef uint32_t u32x4_p __attribute__((ext_vector_type(4)));
    const int n_chunks = H >> 10;  // H / 1024 (5 for V4.1, 6 for V4.2)
    u32x4_p part[8];
    const uint8_t* sm_u8 = reinterpret_cast<const uint8_t*>(smem_a);
    #pragma unroll
    for (int c = 0; c < 8; ++c) {
        if (c < n_chunks) {
            part[c] = *reinterpret_cast<const u32x4_p*>(sm_u8 + c * 1024 + lane_id * 16);
        }
    }

    // 5. All 4 waves push topk destinations in parallel (ring-staggered by rank & 3)!
    const uint32_t push_max = u_off.push_max_recv;
    const uint32_t lane_off = uint32_t(lane_id) * 16u;
    auto push_one = [&](int k, uint32_t loc_ord) {
        const int expert = sm_topk_e[k];
        if (expert < 0) return;
        const int dst_r = int(div_epr.div(uint32_t(expert)));
        const int local_e = expert - dst_r * epr;
        uint8_t* dst_base = peers_u[dst_r];
        uint32_t ordinal = 0u;
        if (lane_id == 0) {
            if constexpr (kUseAgg) {
                uint32_t* const agg_base = agg_ws + e_tot_pad;
                uint32_t base;
                while ((base = __hip_atomic_load(agg_base + expert, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT)) == 0xffffffffu) {
                    __builtin_amdgcn_s_sleep(1);
                }
                ordinal = base + loc_ord;
            } else {
                uint32_t* cnt_p = reinterpret_cast<uint32_t*>(dst_base + u_off.off_push_cnt) + local_e;
                ordinal = __hip_atomic_fetch_add(cnt_p, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
            }
        }
        ordinal = __builtin_hcu_readfirstlane(ordinal);
        if (ordinal >= push_max) return;

        const uint64_t dst_row = uint64_t(local_e) * uint64_t(push_max) + uint64_t(ordinal);
        if (lane_id == 0) {
            uint4* dst_meta = reinterpret_cast<uint4*>(dst_base + u_off.off_push_meta) + dst_row;
            const uint32_t meta_w = (uint32_t(rank) << kMetaRankShift)
                                  | (uint32_t(row) << kMetaTokShift)
                                  | uint32_t(k);
            *dst_meta = make_uint4(sf_bits, rsum_bits, sm_topk_w[k], meta_w);
        }
        uint64_t dst_ptr = reinterpret_cast<uint64_t>(dst_base + u_off.off_push_data)
                         + dst_row * uint64_t(H) + uint64_t(lane_off);
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            if (c < n_chunks) {
                const uint64_t addr = dst_ptr + uint64_t(c) * 1024ull;
                asm volatile("global_store_dwordx4 %0, %1, off glc slc\n"
                             :: "v"(addr), "v"(part[c]) : "memory");
            }
        }
    };
    if constexpr (kUseAgg) {
        #pragma unroll 1
        for (int ki = 0; ki < 4; ++ki) {
            const int k = wk0 + ki * 4;
            if (k >= topk) break;
            const uint32_t loc_ord = (lane_id == 0) ? sm_loc_ord[warp_id * 4 + ki] : 0u;
            push_one(k, loc_ord);
        }
    } else {
        #pragma unroll 1
        for (int k = wk0; k < topk; k += 4) {
            push_one(k, 0u);
        }
    }
    __syncthreads();
}

template <bool kFastMath, bool kUseK128 = false, bool kUseAgg = false>
__launch_bounds__(256, 4)
__global__ void w4a8_mls_decode_4w_push_kernel(const MlsFusedParams P)
{
    static_assert(!kUseAgg || kUseK128, "kUseAgg requires kUseK128 (16384 B LDS)");
    // Share smem_a with Phase 1 control vars (Phase 1 never overlaps with GEMM)
    // so K128 kernel LDS is EXACTLY 16384 B -> 4 CTA/CU (288 CTAs) on gfx938!
    __shared__ __align__(256) char smem_a[kUseK128 ? 16384 : 8192];
    __shared__ uint32_t sm_ctl_k64[kUseK128 ? 1 : 4];
    __shared__ float    sm_wmax_k64[kUseK128 ? 1 : 4];
    __shared__ int32_t  sm_wsum_k64[kUseK128 ? 1 : 4];
    __shared__ float    sm_rscale_k64;
    __shared__ int32_t  sm_rsum_k64;
    __shared__ int32_t  sm_topk_e_k64[kUseK128 ? 1 : kMaxTopk];
    __shared__ uint32_t sm_topk_w_k64[kUseK128 ? 1 : kMaxTopk];
    uint32_t* const sm_ctl = kUseK128 ? reinterpret_cast<uint32_t*>(smem_a + 16368) : sm_ctl_k64;
    auto& sm_wmax   = kUseK128 ? *reinterpret_cast<float (*)[4]>(smem_a + 16352)          : *reinterpret_cast<float (*)[4]>(sm_wmax_k64);
    auto& sm_wsum   = kUseK128 ? *reinterpret_cast<int32_t (*)[4]>(smem_a + 16336)        : *reinterpret_cast<int32_t (*)[4]>(sm_wsum_k64);
    float& sm_rscale = kUseK128 ? *reinterpret_cast<float*>(smem_a + 16332)               : sm_rscale_k64;
    int32_t& sm_rsum = kUseK128 ? *reinterpret_cast<int32_t*>(smem_a + 16328)             : sm_rsum_k64;
    auto& sm_topk_e = kUseK128 ? *reinterpret_cast<int32_t (*)[kMaxTopk]>(smem_a + 16192) : *reinterpret_cast<int32_t (*)[kMaxTopk]>(sm_topk_e_k64);
    auto& sm_topk_w = kUseK128 ? *reinterpret_cast<uint32_t (*)[kMaxTopk]>(smem_a + 16064): *reinterpret_cast<uint32_t (*)[kMaxTopk]>(sm_topk_w_k64);

    const int tid = int(threadIdx.x);
    const int nblks = int(gridDim.x);
    const int warp_id = __builtin_hcu_readfirstlane(tid >> 6);
    const int lane_id = tid & 63;
    LocalWorkHeader* const loc_g = P.loc;

    if (tid == 0) mls_prof_ts(P.prof_buf, 0);

    asm volatile("s_dcache_inv\n\ts_waitcnt lgkmcnt(0)\n" ::: "memory");
    const uint32_t sm_idx = uint32_t(blockIdx.x);
    const uint64_t ep_cur = ld_u64_smem(&loc_g->device_epoch) + 1ull;
    const uint32_t slot   = uint32_t((ep_cur - 1ull) & 1ull);
    uint8_t* const* peers_u = reinterpret_cast<uint8_t* const*>(ld_u64_smem(&loc_g->slot_peers_u[slot]));
    uint8_t* const* peers_c = reinterpret_cast<uint8_t* const*>(ld_u64_smem(&loc_g->slot_peers_c[slot]));
    uint8_t*        my_u    = reinterpret_cast<uint8_t*>(ld_u64_smem(&loc_g->slot_my_u[slot]));
    const uint8_t*  my_c    = reinterpret_cast<const uint8_t*>(ld_u64_smem(&loc_g->slot_my_c[slot]));
    HangFixMailbox* my_mb   = reinterpret_cast<HangFixMailbox*>(ld_u64_smem(&loc_g->my_mb));

    // Reuse unused l1_a_i8 (L2-cached) for M<=64 work descriptors and per-unit counters.
    // Max possible units <= epr + max_pool / 64.
    const uint32_t max_units = uint32_t(P.epr) + (loc_g->max_pool / 64u) + 16u;
    uint8_t* const ws_base     = reinterpret_cast<uint8_t*>(ld_u64_smem(&loc_g->l1_a_i8));
    PushWorkDesc* const w_desc = reinterpret_cast<PushWorkDesc*>(ws_base);
    uint32_t* const w_l1_done  = reinterpret_cast<uint32_t*>(ws_base + align256_u64(uint64_t(max_units) * sizeof(PushWorkDesc)));
    uint32_t* const w_q_done   = w_l1_done + ((max_units + 63u) & ~63u);

    // Phase 0: ONLY sm_idx==0 polls peers_mb[0..num_ranks-1]->retired_epoch (8 PCIe reads total,
    // NEVER 288*8=2304!). Then publishes L2-cached HF_P1_READY=ep_cur for pushing CTAs.
    // Only n_pushers CTAs participate in HF_P0_DONE (eliminates 288-way atomic contention at small T!).
    const uint32_t e_tot = uint32_t(P.num_ranks * P.epr);
    const uint32_t e_tot_pad = (e_tot + 63u) & ~63u;
    uint32_t* const agg_cnt   = kUseAgg ? reinterpret_cast<uint32_t*>(ws_base) : nullptr;
    uint32_t* const agg_base  = kUseAgg ? (agg_cnt + e_tot_pad) : nullptr;
    uint32_t* const agg_done  = kUseAgg ? (agg_base + e_tot_pad) : nullptr;
    uint32_t* const agg_ready = kUseAgg ? (agg_done + 16u) : nullptr;

    const uint32_t n_pushers = (P.T > 0) ? min(uint32_t(P.T), uint32_t(nblks)) : 1u;
    const bool will_push = (sm_idx < uint32_t(P.T));
    const bool is_pusher_slot = (sm_idx < n_pushers);
    if (sm_idx == 0u) {
        if (ep_cur > 2ull && tid < P.num_ranks) {
            const uint64_t need = ep_cur - 2ull;
            while (__hip_atomic_load(&loc_g->peers_mb[tid]->retired_epoch,
                                     __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) < need) {
                __builtin_amdgcn_s_sleep(1);
            }
        }
        if constexpr (kUseAgg) {
            for (uint32_t e = uint32_t(tid); e < e_tot; e += 256u) {
                agg_cnt[e]  = 0u;
                agg_base[e] = 0xffffffffu;
            }
            if (tid == 0) {
                *agg_done  = 0u;
                *agg_ready = 0u;
            }
        }
        __syncthreads();
        if (tid == 0) {
            loc_g->ticket_l1  = 0u;
            loc_g->ticket_l2  = 0u;
            loc_g->req_head   = 0u;
            loc_g->q_all_done = 0u;
            loc_g->hf_words[HF_L2_DONE] = 0u;
            __threadfence();
            __hip_atomic_store(&loc_g->hf_words[HF_P1_READY], uint32_t(ep_cur),
                               __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        }
    }

    // Phase 1: Fused BF16 pre-quant + Rank-Aggregated 4-wave Peer Push (zero prep_arrive atomic!)
    uint32_t rows_pushed = 0u;
    if (will_push) {
        if (sm_idx != 0u) {
            if (tid == 0) {
                while (__hip_atomic_load(&loc_g->hf_words[HF_P1_READY],
                                         __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) < uint32_t(ep_cur)) {
                    __builtin_amdgcn_s_sleep(1);
                }
            }
            __syncthreads();
        }

        const int Tq = P.T;
        const bool i64 = (P.prep_flags & 1) != 0;
        const bool wbf = (P.prep_flags & 2) != 0;
        const FastDivU32 div_epr = FastDivU32::make(uint32_t(P.epr));
        float* my_topk_w = reinterpret_cast<float*>(my_u + P.u_off.off_in_topk_w);

        auto dispatch_row = [&](int row_i) {
            if constexpr (kUseAgg) {
                uint32_t* const agg_ws = reinterpret_cast<uint32_t*>(ws_base);
                if (i64) {
                    if (wbf) push_quant_and_send_one_row<true, true, true>(
                        P.prep_x, P.prep_topk_idx, P.prep_topk_w, my_topk_w, peers_u, P.u_off,
                        row_i, P.rank, P.num_ranks, P.epr, P.H, P.topk, div_epr,
                        smem_a, sm_wmax, sm_wsum, sm_rscale, sm_rsum, sm_topk_e, sm_topk_w,
                        agg_ws, e_tot_pad, n_pushers, sm_idx, uint32_t(ep_cur),
                        tid, warp_id, lane_id);
                    else push_quant_and_send_one_row<true, false, true>(
                        P.prep_x, P.prep_topk_idx, P.prep_topk_w, my_topk_w, peers_u, P.u_off,
                        row_i, P.rank, P.num_ranks, P.epr, P.H, P.topk, div_epr,
                        smem_a, sm_wmax, sm_wsum, sm_rscale, sm_rsum, sm_topk_e, sm_topk_w,
                        agg_ws, e_tot_pad, n_pushers, sm_idx, uint32_t(ep_cur),
                        tid, warp_id, lane_id);
                } else {
                    if (wbf) push_quant_and_send_one_row<false, true, true>(
                        P.prep_x, P.prep_topk_idx, P.prep_topk_w, my_topk_w, peers_u, P.u_off,
                        row_i, P.rank, P.num_ranks, P.epr, P.H, P.topk, div_epr,
                        smem_a, sm_wmax, sm_wsum, sm_rscale, sm_rsum, sm_topk_e, sm_topk_w,
                        agg_ws, e_tot_pad, n_pushers, sm_idx, uint32_t(ep_cur),
                        tid, warp_id, lane_id);
                    else push_quant_and_send_one_row<false, false, true>(
                        P.prep_x, P.prep_topk_idx, P.prep_topk_w, my_topk_w, peers_u, P.u_off,
                        row_i, P.rank, P.num_ranks, P.epr, P.H, P.topk, div_epr,
                        smem_a, sm_wmax, sm_wsum, sm_rscale, sm_rsum, sm_topk_e, sm_topk_w,
                        agg_ws, e_tot_pad, n_pushers, sm_idx, uint32_t(ep_cur),
                        tid, warp_id, lane_id);
                }
            } else {
                if (i64) {
                    if (wbf) push_quant_and_send_one_row<true, true, false>(
                        P.prep_x, P.prep_topk_idx, P.prep_topk_w, my_topk_w, peers_u, P.u_off,
                        row_i, P.rank, P.num_ranks, P.epr, P.H, P.topk, div_epr,
                        smem_a, sm_wmax, sm_wsum, sm_rscale, sm_rsum, sm_topk_e, sm_topk_w,
                        nullptr, 0u, n_pushers, sm_idx, uint32_t(ep_cur),
                        tid, warp_id, lane_id);
                    else push_quant_and_send_one_row<true, false, false>(
                        P.prep_x, P.prep_topk_idx, P.prep_topk_w, my_topk_w, peers_u, P.u_off,
                        row_i, P.rank, P.num_ranks, P.epr, P.H, P.topk, div_epr,
                        smem_a, sm_wmax, sm_wsum, sm_rscale, sm_rsum, sm_topk_e, sm_topk_w,
                        nullptr, 0u, n_pushers, sm_idx, uint32_t(ep_cur),
                        tid, warp_id, lane_id);
                } else {
                    if (wbf) push_quant_and_send_one_row<false, true, false>(
                        P.prep_x, P.prep_topk_idx, P.prep_topk_w, my_topk_w, peers_u, P.u_off,
                        row_i, P.rank, P.num_ranks, P.epr, P.H, P.topk, div_epr,
                        smem_a, sm_wmax, sm_wsum, sm_rscale, sm_rsum, sm_topk_e, sm_topk_w,
                        nullptr, 0u, n_pushers, sm_idx, uint32_t(ep_cur),
                        tid, warp_id, lane_id);
                    else push_quant_and_send_one_row<false, false, false>(
                        P.prep_x, P.prep_topk_idx, P.prep_topk_w, my_topk_w, peers_u, P.u_off,
                        row_i, P.rank, P.num_ranks, P.epr, P.H, P.topk, div_epr,
                        smem_a, sm_wmax, sm_wsum, sm_rscale, sm_rsum, sm_topk_e, sm_topk_w,
                        nullptr, 0u, n_pushers, sm_idx, uint32_t(ep_cur),
                        tid, warp_id, lane_id);
                }
            }
        };

        for (uint32_t row = sm_idx; row < uint32_t(Tq); row += uint32_t(nblks)) {
            dispatch_row(int(row));
            ++rows_pushed;
        }
    }

    // Phase 1.5: Drain all P2P stores + n_pushers-only barrier (zero idle-CTA atomic contention!)
    uint32_t is_plan_leader = 0u;
    if (is_pusher_slot) {
        if (rows_pushed > 0u) {
            asm volatile("s_waitcnt vmcnt(0) lgkmcnt(0)\n" ::: "memory");
            hf_fence_system();
        } else {
            __threadfence();
        }
        __syncthreads();
        if (tid == 0) {
            const uint32_t prev = __hip_atomic_fetch_add(&loc_g->hf_words[HF_P0_DONE], 1u,
                                                         __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
            sm_ctl[0] = (prev == (n_pushers - 1u)) ? 1u : 0u;
        }
        __syncthreads();
        is_plan_leader = __builtin_hcu_readfirstlane(sm_ctl[0]);
    }
    if (is_plan_leader) {
        if (tid == 0) mls_prof_ts(P.prof_buf, 1);
        rank_barrier_wave0(peers_u, P.rank, P.num_ranks, 0);
        // Coalesced wave-0 read & zero of my_cnt[0..epr-1] + parallel prefix-sum w_desc build!
        // Full 64-row chunks occupy [0..tot_full-1]; partial tails occupy [tot_full..tot_units-1].
        // Completely eliminates the 15.2 us serial tid==0 w_desc loop (now ~1 us)!
        if (tid < 64) {
            const bool use_gw = (P.prep_flags & 4) != 0;
            volatile uint32_t* my_cnt = reinterpret_cast<volatile uint32_t*>(my_u + P.u_off.off_push_cnt);
            const uint32_t pmax = P.u_off.push_max_recv;
            uint32_t run_hot = 0u, run_sgl = 0u, run_part = 0u, run_row = 0u;
            // First pass: load counts into c_reg[0..1], zero my_cnt, accumulate hot/single/tail totals
            // Hot multi-block experts (nf >= 2) are placed FIRST so all CTAs align on shared L2 N-tiles!
            uint32_t tot_hot = 0u, tot_sgl = 0u, tot_part = 0u;
            uint32_t c_reg[2] = {0u, 0u};
            #pragma unroll
            for (int it = 0; it < 2; ++it) {
                const int e = it * 64 + lane_id;
                if (e < P.epr) {
                    uint32_t c = my_cnt[e];
                    if (c > pmax) c = pmax;
                    c_reg[it] = c;
                    my_cnt[e] = 0u;
                }
                const uint32_t nf = c_reg[it] >> 6;
                const uint32_t nh = (use_gw && nf >= 2u) ? nf : 0u;
                const uint32_t ns = (use_gw ? (nf == 1u ? 1u : 0u) : nf);
                const uint32_t ht = (c_reg[it] & 63u) ? 1u : 0u;
                uint32_t sh = nh, ss = ns, sp = ht;
                #pragma unroll
                for (int d = 1; d < 64; d <<= 1) {
                    const uint32_t ph = __shfl_up(sh, d, 64);
                    const uint32_t ps = __shfl_up(ss, d, 64);
                    const uint32_t pp = __shfl_up(sp, d, 64);
                    if (lane_id >= d) { sh += ph; ss += ps; sp += pp; }
                }
                tot_hot  += __shfl(sh, 63, 64);
                tot_sgl  += __shfl(ss, 63, 64);
                tot_part += __shfl(sp, 63, 64);
            }
            const uint32_t tot_full = tot_hot + tot_sgl;
            // Second pass: emit w_desc, w_l1_done=0, w_q_done=0 strictly in parallel from VGPRs!
            #pragma unroll
            for (int it = 0; it < 2; ++it) {
                const int e = it * 64 + lane_id;
                if (it == 1 && P.epr <= 64) break;
                const uint32_t c  = c_reg[it];
                const uint32_t nf = c >> 6;
                const uint32_t nh = (use_gw && nf >= 2u) ? nf : 0u;
                const uint32_t ns = (use_gw ? (nf == 1u ? 1u : 0u) : nf);
                const uint32_t rm = c & 63u;
                const uint32_t ht = rm ? 1u : 0u;
                uint32_t sh = nh, ss = ns, sp = ht, sr = c;
                #pragma unroll
                for (int d = 1; d < 64; d <<= 1) {
                    const uint32_t ph = __shfl_up(sh, d, 64);
                    const uint32_t ps = __shfl_up(ss, d, 64);
                    const uint32_t pp = __shfl_up(sp, d, 64);
                    const uint32_t pr = __shfl_up(sr, d, 64);
                    if (lane_id >= d) { sh += ph; ss += ps; sp += pp; sr += pr; }
                }
                const uint32_t exc_h = run_hot  + sh - nh;
                const uint32_t exc_s = run_sgl  + ss - ns;
                const uint32_t exc_p = run_part + sp - ht;
                const uint32_t exc_r = run_row  + sr - c;
                run_hot  += __shfl(sh, 63, 64);
                run_sgl  += __shfl(ss, 63, 64);
                run_part += __shfl(sp, 63, 64);
                run_row  += __shfl(sr, 63, 64);
                if (e < P.epr) {
                    const uint32_t base_in = uint32_t(e) * pmax;
                    for (uint32_t b = 0u; b < nf; ++b) {
                        uint32_t u = 0u;
                        uint32_t tag = 0u;
                        if (use_gw && nf >= 2u) {
                            u = exc_h + b;
                            const uint32_t blk_start = b & ~7u;
                            const uint32_t blk_w = min(8u, nf - blk_start);
                            if (blk_w >= 2u) {
                                tag = (blk_w << 4) | ((b - blk_start) + 1u);
                            }
                        } else {
                            u = tot_hot + exc_s + (use_gw ? 0u : b);
                        }
                        PushWorkDesc d{e, int32_t((tag << 8) | 64u), base_in + b * 64u, exc_r + b * 64u};
                        w_desc[u] = d;
                        w_l1_done[u] = 0u;
                        w_q_done[u]  = 0u;
                    }
                    if (rm > 0u) {
                        const uint32_t u = tot_full + exc_p;
                        PushWorkDesc d{e, int32_t(rm), base_in + nf * 64u, exc_r + nf * 64u};
                        w_desc[u] = d;
                        w_l1_done[u] = 0u;
                        w_q_done[u]  = 0u;
                    }
                }
            }
            if (lane_id == 0) {
                __hip_atomic_store(&loc_g->hf_words[HF_P0_DONE], 0u,
                                   __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                loc_g->hf_words[HF_TOT_BLKS] = tot_full + tot_part;
                __threadfence();
                __hip_atomic_store(&loc_g->hf_words[HF_PULL_READY], uint32_t(ep_cur),
                                   __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
            }
        }
    }
    if (tid == 0) {
        while (__hip_atomic_load(&loc_g->hf_words[HF_PULL_READY],
                                 __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) < uint32_t(ep_cur)) {
            __builtin_amdgcn_s_sleep(1);
        }
    }
    __syncthreads();
    asm volatile("buffer_wbinvl1_vol\n\ts_dcache_inv\n\ts_waitcnt lgkmcnt(0)\n" ::: "memory");

    if (tid == 0) {
        mls_prof_ts(P.prof_buf, 2);
        mls_prof_val(P.prof_buf, 8, uint64_t(sm_idx));
        mls_prof_val(P.prof_buf, 9, uint64_t(loc_g->hf_words[HF_TOT_BLKS]));
    }

    const uint32_t tot_units = ld_u32_smem(&loc_g->hf_words[HF_TOT_BLKS]);
    const int8_t* const push_data = reinterpret_cast<const int8_t*>(my_u + P.u_off.off_push_data);
    const uint4*  const push_meta = reinterpret_cast<const uint4*>(my_u + P.u_off.off_push_meta);
    uint16_t* const bf16_buf = reinterpret_cast<uint16_t*>(ld_u64_smem(&loc_g->bf16_buf));
    int8_t*   const q_buf    = reinterpret_cast<int8_t*>(ld_u64_smem(&loc_g->q_buf));
    uint64_t* const qs_sfr   = reinterpret_cast<uint64_t*>(ld_u64_smem(&loc_g->qs_sfrsum));

    // Phase 2: Independent M<=64 L1 GEMM (BM=16/32/48/64) + Inline Quant
    uint32_t prof_l1_cnt = 0u, prof_l2_cnt = 0u;
    {
        const int H  = P.H;
        const int IH = P.IH;
        const int n_blk_l1 = IH >> 7;
        const int k1_stg   = H >> 6;
        const FastDivU32 div_l1 = FastDivU32::unpack_u64(P.div_l1_pk);
        const int l1_bands[2] = {warp_id, 4 + warp_id};
        const uint32_t tot_tasks = tot_units * uint32_t(n_blk_l1);
        const float clamp_val = P.clamp_val;

        while (true) {
            if (tid == 0) {
                const uint32_t tk = atomicAdd(&loc_g->ticket_l1, 1u);
                if (tk < tot_tasks) {
                    uint32_t u0 = div_l1.div(tk);
                    uint32_t nb = tk - u0 * uint32_t(n_blk_l1);
                    // Adaptive same-expert Group-W (2 <= W <= 8) N-tile L2 transpose:
                    // maps logical (sub, nb) bijectively to physical (u_phys, col) within the SAME expert
                    // so W CTAs simultaneously hit the same 655 KB W13 N-tile inside the 8 MB L2.
                    const uint32_t gw_tag = uint32_t(w_desc[u0].valid) >> 8;
                    if (gw_tag) {
                        const uint32_t blk_w = gw_tag >> 4;
                        const uint32_t sub   = (gw_tag & 0xfu) - 1u;
                        const uint32_t lin   = sub * uint32_t(n_blk_l1) + nb;
                        constexpr uint32_t kGwMul[7] = {
                            32768u, 21846u, 16384u, 13108u, 10923u, 9363u, 8192u
                        };
                        const uint32_t col = (lin * kGwMul[blk_w - 2u]) >> 16;
                        u0 = u0 - sub + (lin - col * blk_w);
                        nb = col;
                    }
                    sm_ctl[0] = (nb << 16) | u0;
                } else {
                    sm_ctl[0] = 0xffffffffu;
                }
            }
            __syncthreads();
            const uint32_t pk = __builtin_hcu_readfirstlane(sm_ctl[0]);
            if (pk == 0xffffffffu) break;
            ++prof_l1_cnt;

            const uint32_t u      = pk & 0xffffu;
            const uint32_t n_blk  = pk >> 16;
            const PushWorkDesc wd = w_desc[u];
            const int32_t e       = wd.expert;
            const int32_t vm      = wd.valid & 0xff;
            const uint64_t in_r0  = uint64_t(wd.in_row);
            const uint64_t out_r0 = uint64_t(wd.out_row);

            const int8_t* a_p   = push_data + in_r0 * uint64_t(H);
            const int8_t* wb_p  = P.w13_ob_tmaj + (int64_t(e) * n_blk_l1 + n_blk) * (int64_t(k1_stg) * 8ll * 1024ll);
            const float*  wbs_p = P.w13s_tmaj   + (int64_t(e) * n_blk_l1 + n_blk) * 256ll;
            if constexpr (kUseK128) __syncthreads();  // all waves done reading sm_ctl overlay in smem_a+16368

            auto l1_store = [&](auto& acc) {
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
                        const uint2 sf_rs = *reinterpret_cast<const uint2*>(push_meta + in_r0 + uint64_t(row));
                        const float as = __uint_as_float(sf_rs.x);
                        const f32x2_t as2 = {as, as};
                        const int32_t bias8 = int32_t(sf_rs.y) << 3;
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
                        gst_u32x4(bf16_buf + (out_r0 + uint64_t(row)) * uint64_t(IH) + uint64_t(out_col), pk);
                    }
                }
            };

            if (vm <= 16) {
                vec4_int acc[1][4];
                if constexpr (kUseK128) mls_4wave_kloop128<16, 2>(a_p, wb_p, vm, warp_id, lane_id, l1_bands, smem_a, acc, H);
                else                    mls_4wave_kloop_ob_p3<16>(a_p, wb_p, vm, warp_id, lane_id, l1_bands, smem_a, acc, H);
                l1_store(acc);
            } else if (vm <= 32) {
                vec4_int acc[2][4];
                if constexpr (kUseK128) mls_4wave_kloop128<32, 2>(a_p, wb_p, vm, warp_id, lane_id, l1_bands, smem_a, acc, H);
                else                    mls_4wave_kloop_ob_p3<32>(a_p, wb_p, vm, warp_id, lane_id, l1_bands, smem_a, acc, H);
                l1_store(acc);
            } else if (kUseK128 && vm <= 48) {
                vec4_int acc[3][4];
                mls_4wave_kloop128<48, 2>(a_p, wb_p, vm, warp_id, lane_id, l1_bands, smem_a, acc, H);
                l1_store(acc);
            } else {
                vec4_int acc[4][4];
                if constexpr (kUseK128) mls_4wave_kloop128<64, 2>(a_p, wb_p, vm, warp_id, lane_id, l1_bands, smem_a, acc, H);
                else                    mls_4wave_kloop_ob_p3<64>(a_p, wb_p, vm, warp_id, lane_id, l1_bands, smem_a, acc, H);
                l1_store(acc);
            }

            asm volatile("s_waitcnt vmcnt(0)\n" ::: "memory");
            __syncthreads();
            if (tid == 0) {
                const uint32_t prev = atomicAdd(w_l1_done + u, 1u);
                sm_ctl[1] = (prev == uint32_t(n_blk_l1 - 1)) ? 1u : 0u;
            }
            __syncthreads();
            const uint32_t do_q = __builtin_hcu_readfirstlane(sm_ctl[1]);
            if (do_q) {
                decode_fullrow_bf16_to_i8_sfrsum<4>(
                    bf16_buf + out_r0 * uint64_t(IH), q_buf + out_r0 * uint64_t(IH),
                    qs_sfr + out_r0, vm, warp_id, lane_id, IH);
                asm volatile("s_waitcnt vmcnt(0) lgkmcnt(0)\n" ::: "memory");
            }
            __syncthreads();
            if (do_q && tid == 0) {
                __threadfence();
                __hip_atomic_store(w_q_done + u, 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
                __hip_atomic_fetch_add(&loc_g->q_all_done, 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
            }
        }
    }
    if (tid == 0) {
        mls_prof_ts(P.prof_buf, 3);
        mls_prof_val(P.prof_buf, 10, uint64_t(prof_l1_cnt));
    }

    // Phase 3: Independent M<=64 L2 GEMM (BM=16/32/64) + Coalesced BF16 P2P Combine
    {
        const int H  = P.H;
        const int IH = P.IH;
        const int n_blk_l2 = H >> 8;
        const int k2_stg   = IH >> 6;
        const FastDivU32 div_l2 = FastDivU32::unpack_u64(P.div_l2_pk);
        const int l2_bands[2] = {2 * warp_id, 2 * warp_id + 1};
        const uint32_t tot_tasks = tot_units * uint32_t(n_blk_l2);

        asm volatile("buffer_wbinvl1_vol\n" ::: "memory");
        bool all_q_ready = false;
        uint32_t l2_done_here = 0u;

        while (true) {
            if (tid == 0) sm_ctl[0] = atomicAdd(&loc_g->ticket_l2, 1u);
            s_bar_lgkm();
            const uint32_t tk = __builtin_hcu_readfirstlane(sm_ctl[0]);
            if (tk >= tot_tasks) break;
            ++prof_l2_cnt;

            const uint32_t u      = __builtin_hcu_readfirstlane(div_l2.div(tk));
            const uint32_t tile_n = __builtin_hcu_readfirstlane(tk - u * uint32_t(n_blk_l2));
            const PushWorkDesc wd = w_desc[u];
            const int32_t e       = wd.expert;
            const int32_t vm      = wd.valid & 0xff;
            const uint64_t in_r0  = uint64_t(wd.in_row);
            const uint64_t out_r0 = uint64_t(wd.out_row);

            if (!all_q_ready) {
                if (tid == 0) {
                    uint32_t flg = 0u;
                    if (__hip_atomic_load(&loc_g->q_all_done, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) >= tot_units) {
                        flg = 2u;
                    } else {
                        while (__hip_atomic_load(w_q_done + u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) == 0u) {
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

            const int8_t* w2_p  = P.w2_ob_tmaj + (int64_t(e) * n_blk_l2 + tile_n) * (int64_t(k2_stg) * 8ll * 1024ll);
            const float*  w2s_p = P.w2s_ob     + int64_t(e) * H + int64_t(tile_n) * 256;
            const int8_t* q_p   = q_buf + out_r0 * uint64_t(IH);
            const uint64_t* qs_p = qs_sfr + out_r0;
            if constexpr (kUseK128) __syncthreads();  // all waves done reading sm_ctl overlay in smem_a+16368

            if (vm <= 16) {
                vec4_int acc[1][4];
                if constexpr (kUseK128) mls_4wave_kloop128<16, 2>(q_p, w2_p, vm, warp_id, lane_id, l2_bands, smem_a, acc, IH);
                else                    mls_4wave_kloop_ob_p3<16>(q_p, w2_p, vm, warp_id, lane_id, l2_bands, smem_a, acc, IH);
                decode_l2_epilogue_bf16_p2p_push<1>(
                    acc, qs_p, w2s_p, push_meta, peers_c, in_r0,
                    tile_n, vm, tid, lane_id, l2_bands[0], l2_bands[1], smem_a, H, P.topk);
            } else if (vm <= 32) {
                vec4_int acc[2][4];
                if constexpr (kUseK128) mls_4wave_kloop128<32, 2>(q_p, w2_p, vm, warp_id, lane_id, l2_bands, smem_a, acc, IH);
                else                    mls_4wave_kloop_ob_p3<32>(q_p, w2_p, vm, warp_id, lane_id, l2_bands, smem_a, acc, IH);
                decode_l2_epilogue_bf16_p2p_push<2>(
                    acc, qs_p, w2s_p, push_meta, peers_c, in_r0,
                    tile_n, vm, tid, lane_id, l2_bands[0], l2_bands[1], smem_a, H, P.topk);
            } else if (kUseK128 && vm <= 48) {
                vec4_int acc[3][4];
                mls_4wave_kloop128<48, 2>(q_p, w2_p, vm, warp_id, lane_id, l2_bands, smem_a, acc, IH);
                decode_l2_epilogue_bf16_p2p_push<3>(
                    acc, qs_p, w2s_p, push_meta, peers_c, in_r0,
                    tile_n, vm, tid, lane_id, l2_bands[0], l2_bands[1], smem_a, H, P.topk);
            } else {
                vec4_int acc[4][4];
                if constexpr (kUseK128) mls_4wave_kloop128<64, 2>(q_p, w2_p, vm, warp_id, lane_id, l2_bands, smem_a, acc, IH);
                else                    mls_4wave_kloop_ob_p3<64>(q_p, w2_p, vm, warp_id, lane_id, l2_bands, smem_a, acc, IH);
                decode_l2_epilogue_bf16_p2p_push<4>(
                    acc, qs_p, w2s_p, push_meta, peers_c, in_r0,
                    tile_n, vm, tid, lane_id, l2_bands[0], l2_bands[1], smem_a, H, P.topk);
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
                __hip_atomic_fetch_add(&loc_g->hf_words[HF_L2_DONE], l2_done_here,
                                       __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
            }
        }
        if (sm_idx == 0u) {
            if (tid == 0) {
                while (__hip_atomic_load(&loc_g->hf_words[HF_L2_DONE],
                                         __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) < tot_tasks) {
                    __builtin_amdgcn_s_sleep(1);
                }
            }
            __syncthreads();
            rank_barrier_wave0(peers_u, P.rank, P.num_ranks, 1);
            __syncthreads();
            if (tid == 0) {
                __hip_atomic_store(&loc_g->hf_words[HF_COMB_READY], uint32_t(ep_cur),
                                   __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
            }
        }
        if (tid == 0) {
            while (__hip_atomic_load(&loc_g->hf_words[HF_COMB_READY],
                                     __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) < uint32_t(ep_cur)) {
                __builtin_amdgcn_s_sleep(1);
            }
        }
        __syncthreads();
        asm volatile("buffer_wbinvl1_vol\n" ::: "memory");
        if (tid == 0) mls_prof_ts(P.prof_buf, 5);
    }

    // Phase 4: BF16 TopK Combine + Mailbox Retire
    const float* in_topk_w = reinterpret_cast<const float*>(my_u + P.u_off.off_in_topk_w);
    decode_phase5_bf16_topksum_wave(
        loc_g, my_c, in_topk_w, P.out_y, P.T, P.H, P.topk,
        FastDivU32::unpack_u64(P.div_l2_pk), lane_id);

    if (tid == 0) mls_prof_ts(P.prof_buf, 6);
    hf_fence_system();
    __syncthreads();
    if (tid == 0) {
        const uint32_t prev = __hip_atomic_fetch_add(&loc_g->hf_words[HF_EXITED], 1u,
                                                     __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
        if (prev == uint32_t(nblks - 1)) {
            __hip_atomic_store(&loc_g->prep_arrive, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            __hip_atomic_store(&loc_g->hf_words[HF_EXITED], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            __hip_atomic_store(&loc_g->hf_words[HF_L2_DONE], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            __hip_atomic_store(&loc_g->ticket_l1, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            __hip_atomic_store(&loc_g->ticket_l2, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            __hip_atomic_store(&loc_g->q_all_done, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            __hip_atomic_store(&loc_g->device_epoch, ep_cur, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
            __hip_atomic_store(&my_mb->retired_epoch, ep_cur, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        }
        mls_prof_ts(P.prof_buf, 7);
    }
}

}  // namespace deep_gemm::mega::w4a8_mls
