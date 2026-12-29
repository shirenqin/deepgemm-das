#pragma once
// Standalone lightweight T<=2 W4A8-MLS Decode Push + K128 Ahead=2 + L1 Split-K=2 (BM=16 ONLY).
// Separate __global__ symbol so the main BM=16/32/48/64 kernel keeps zero extra register pressure.
// Generic over num_ranks, epr, topk, H, IH (requires T<=2, num_ranks*T<=16, H<=8192, H%512==0).

#include "decode_push.cuh"

namespace deep_gemm::mega::w4a8_mls {

template <int M, int Ahead = 2>
__device__ __forceinline__ void mls_4wave_kloop128_subk(
    const int8_t* a,
    const int8_t* b,
    int valid,
    int w,
    int lane,
    const int (&bands)[2],
    char* lds,
    vec4_int (&acc)[M / 16][4],
    int size_k,
    int run_k)
{
    static_assert(M == 16);
    static_assert(Ahead == 2);
    const int steps = int(__builtin_hcu_readfirstlane(uint32_t(run_k >> 7)));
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
    if (steps > 1) prefetch_b128(bank[1], br, lane, lo + 16384, hi + 16384);

    #pragma unroll
    for (int j = 0; j < 4; ++j) acc[0][j] = {0, 0, 0, 0};

    #pragma unroll 1
    for (int block = 0; block < steps; block += banks) {
        static_for<banks>([&](auto slot) {
            constexpr int i = decltype(slot)::value;
            constexpr int ping = i % 2;
            const int stage = block + i;
            if (stage < steps) {
                auto& cur = bank[i];
                if (stage + 1 == steps) asm volatile("s_waitcnt vmcnt(0)\n" ::: "memory");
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

template <bool kFastMath>
__launch_bounds__(256, 4)
__global__ void w4a8_mls_decode_t1_splitk_kernel(const MlsFusedParams P)
{
    __shared__ __align__(256) char smem_a[8192];
    __shared__ uint32_t sm_ctl[4];
    __shared__ float    sm_wmax[4];
    __shared__ int32_t  sm_wsum[4];
    __shared__ float    sm_rscale;
    __shared__ int32_t  sm_rsum;
    __shared__ int32_t  sm_topk_e[kMaxTopk];
    __shared__ uint32_t sm_topk_w[kMaxTopk];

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

    const uint32_t max_units = uint32_t(P.epr) + 16u;
    const int n_blk_l1 = P.IH >> 7;
    const uint32_t max_sp_tasks = uint32_t(P.epr) * uint32_t(n_blk_l1) + 64u;
    uint8_t* const ws_base     = reinterpret_cast<uint8_t*>(ld_u64_smem(&loc_g->l1_a_i8));
    PushWorkDesc* const w_desc = reinterpret_cast<PushWorkDesc*>(ws_base);
    uint32_t* const w_l1_done  = reinterpret_cast<uint32_t*>(ws_base + align256_u64(uint64_t(max_units) * sizeof(PushWorkDesc)));
    uint32_t* const w_q_done   = w_l1_done + ((max_units + 63u) & ~63u);
    uint32_t* const sp_cnt     = w_q_done  + ((max_units + 63u) & ~63u);
    int32_t*  const sp_buf     = reinterpret_cast<int32_t*>(
        ws_base + align256_u64(uint64_t(reinterpret_cast<uint8_t*>(sp_cnt + ((max_sp_tasks + 63u) & ~63u)) - ws_base)));

    // Phase 0: CTA 0 polls retired_epoch (8 PCIe reads) & clears local counters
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

    // Phase 1: Fused BF16 pre-quant + direct 4-wave Peer Push (T<=2, zero agg barrier)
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
        for (uint32_t row = sm_idx; row < uint32_t(Tq); row += uint32_t(nblks)) {
            if (i64) {
                if (wbf) push_quant_and_send_one_row<true, true, false>(
                    P.prep_x, P.prep_topk_idx, P.prep_topk_w, my_topk_w, peers_u, P.u_off,
                    int(row), P.rank, P.num_ranks, P.epr, P.H, P.topk, div_epr,
                    smem_a, sm_wmax, sm_wsum, sm_rscale, sm_rsum, sm_topk_e, sm_topk_w,
                    nullptr, nullptr, nullptr, nullptr, n_pushers, sm_idx, uint32_t(ep_cur),
                    tid, warp_id, lane_id);
                else push_quant_and_send_one_row<true, false, false>(
                    P.prep_x, P.prep_topk_idx, P.prep_topk_w, my_topk_w, peers_u, P.u_off,
                    int(row), P.rank, P.num_ranks, P.epr, P.H, P.topk, div_epr,
                    smem_a, sm_wmax, sm_wsum, sm_rscale, sm_rsum, sm_topk_e, sm_topk_w,
                    nullptr, nullptr, nullptr, nullptr, n_pushers, sm_idx, uint32_t(ep_cur),
                    tid, warp_id, lane_id);
            } else {
                if (wbf) push_quant_and_send_one_row<false, true, false>(
                    P.prep_x, P.prep_topk_idx, P.prep_topk_w, my_topk_w, peers_u, P.u_off,
                    int(row), P.rank, P.num_ranks, P.epr, P.H, P.topk, div_epr,
                    smem_a, sm_wmax, sm_wsum, sm_rscale, sm_rsum, sm_topk_e, sm_topk_w,
                    nullptr, nullptr, nullptr, nullptr, n_pushers, sm_idx, uint32_t(ep_cur),
                    tid, warp_id, lane_id);
                else push_quant_and_send_one_row<false, false, false>(
                    P.prep_x, P.prep_topk_idx, P.prep_topk_w, my_topk_w, peers_u, P.u_off,
                    int(row), P.rank, P.num_ranks, P.epr, P.H, P.topk, div_epr,
                    smem_a, sm_wmax, sm_wsum, sm_rscale, sm_rsum, sm_topk_e, sm_topk_w,
                    nullptr, nullptr, nullptr, nullptr, n_pushers, sm_idx, uint32_t(ep_cur),
                    tid, warp_id, lane_id);
            }
            ++rows_pushed;
        }
    }

    // Phase 1.5: n_pushers barrier + rank_barrier_wave0 + single-unit w_desc + sp_cnt zero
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
        if (tid < 64) {
            volatile uint32_t* my_cnt = reinterpret_cast<volatile uint32_t*>(my_u + P.u_off.off_push_cnt);
            const uint32_t pmax = P.u_off.push_max_recv;
            uint32_t run_u = 0u, run_r = 0u;
            #pragma unroll
            for (int it = 0; it < 2; ++it) {
                const int e = it * 64 + lane_id;
                if (it == 1 && P.epr <= 64) break;
                uint32_t c = 0u;
                if (e < P.epr) {
                    c = my_cnt[e];
                    if (c > 16u) c = 16u;
                    my_cnt[e] = 0u;
                }
                const uint32_t hu = (c > 0u) ? 1u : 0u;
                uint32_t su = hu, sr = c;
                #pragma unroll
                for (int d = 1; d < 64; d <<= 1) {
                    const uint32_t pu = __shfl_up(su, d, 64);
                    const uint32_t pr = __shfl_up(sr, d, 64);
                    if (lane_id >= d) { su += pu; sr += pr; }
                }
                const uint32_t exc_u = run_u + su - hu;
                const uint32_t exc_r = run_r + sr - c;
                run_u += __shfl(su, 63, 64);
                run_r += __shfl(sr, 63, 64);
                if (e < P.epr && c > 0u) {
                    w_desc[exc_u] = PushWorkDesc{e, int32_t(c), uint32_t(e) * pmax, exc_r};
                    w_l1_done[exc_u] = 0u;
                    w_q_done[exc_u]  = 0u;
                }
            }
            const uint32_t sp_n = run_u * uint32_t(n_blk_l1);
            for (uint32_t i = uint32_t(lane_id); i < sp_n; i += 64u) sp_cnt[i] = 0u;
            if (lane_id == 0) {
                __hip_atomic_store(&loc_g->hf_words[HF_P0_DONE], 0u,
                                   __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                loc_g->hf_words[HF_TOT_BLKS] = run_u;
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

    // Phase 2: BM=16 ONLY L1 Split-K=2 GEMM (doubles active CTAs at T=1!)
    uint32_t prof_l1_cnt = 0u, prof_l2_cnt = 0u;
    {
        const int H  = P.H;
        const int IH = P.IH;
        const int half_k = H >> 1;
        const int k1_half_stg = half_k >> 6;
        const FastDivU32 div_l1 = FastDivU32::unpack_u64(P.div_l1_pk);
        const int l1_bands[2] = {warp_id, 4 + warp_id};
        const uint32_t tot_tasks = tot_units * uint32_t(n_blk_l1) * 2u;
        const float clamp_val = P.clamp_val;

        while (true) {
            if (tid == 0) sm_ctl[0] = atomicAdd(&loc_g->ticket_l1, 1u);
            __syncthreads();
            const uint32_t tk = __builtin_hcu_readfirstlane(sm_ctl[0]);
            if (tk >= tot_tasks) break;
            ++prof_l1_cnt;

            const uint32_t base_tk = tk >> 1;
            const uint32_t k_half  = tk & 1u;
            const uint32_t u     = __builtin_hcu_readfirstlane(div_l1.div(base_tk));
            const uint32_t n_blk = __builtin_hcu_readfirstlane(base_tk - u * uint32_t(n_blk_l1));
            const PushWorkDesc wd = w_desc[u];
            const int32_t e       = wd.expert;
            const int32_t vm      = wd.valid;
            const uint64_t in_r0  = uint64_t(wd.in_row);
            const uint64_t out_r0 = uint64_t(wd.out_row);

            const int8_t* a_p   = push_data + in_r0 * uint64_t(H) + int64_t(k_half) * half_k;
            const int8_t* wb_p  = P.w13_ob_tmaj
                                + (int64_t(e) * n_blk_l1 + n_blk) * (int64_t(H >> 6) * 8ll * 1024ll)
                                + int64_t(k_half) * int64_t(k1_half_stg) * 8ll * 1024ll;
            const float*  wbs_p = P.w13s_tmaj + (int64_t(e) * n_blk_l1 + n_blk) * 256ll;

            vec4_int acc[1][4];
            mls_4wave_kloop128_subk<16, 2>(a_p, wb_p, vm, warp_id, lane_id, l1_bands, smem_a, acc, H, half_k);

            // Exact int32 accumulator reduction: stride = 256 threads * 16 ints = 4096 ints (16 KB/task)
            int32_t* my_sp = sp_buf + uint64_t(base_tk) * 4096ull + uint64_t(tid) * 16ull;
            if (k_half == 0u) {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    *reinterpret_cast<vec4_int*>(my_sp + j * 4) = acc[0][j];
                }
                asm volatile("s_waitcnt vmcnt(0)\n" ::: "memory");
                __syncthreads();
                if (tid == 0) {
                    __threadfence();
                    __hip_atomic_fetch_add(sp_cnt + base_tk, 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
                }
                continue;
            }

            // Half 1 waits for Half 0, adds partial int32, writes SwiGLU BF16
            if (tid == 0) {
                while (__hip_atomic_load(sp_cnt + base_tk, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) == 0u) {
                    __builtin_amdgcn_s_sleep(1);
                }
            }
            __syncthreads();
            asm volatile("buffer_wbinvl1_vol\n" ::: "memory");
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const vec4_int o = *reinterpret_cast<const vec4_int*>(my_sp + j * 4);
                #pragma unroll
                for (int r = 0; r < 4; ++r) acc[0][j][r] += o[r];
            }

            int r_ep = lane_id & 15, cg_ep = lane_id >> 4;
            asm volatile("" : "+v"(r_ep), "+v"(cg_ep) :: "memory");
            if (r_ep < vm) {
                const int cg_col  = warp_id * 32 + cg_ep * 8;
                const int cu_col  = (4 + warp_id) * 32 + cg_ep * 8;
                const int out_col = int(n_blk) * 128 + warp_id * 32 + cg_ep * 8;
                const uint2 sf_rs = *reinterpret_cast<const uint2*>(push_meta + in_r0 + uint64_t(r_ep));
                const float as = __uint_as_float(sf_rs.x);
                const f32x2_t as2 = {as, as};
                const int32_t bias8 = int32_t(sf_rs.y) << 3;
                u32x4_t pk;
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const f32x2_t bs_g = {wbs_p[cg_col + 2 * r], wbs_p[cg_col + 2 * r + 1]};
                    const f32x2_t bs_u = {wbs_p[cu_col + 2 * r], wbs_p[cu_col + 2 * r + 1]};
                    int32_t g0 = acc[0][0][r], g1 = acc[0][1][r];
                    int32_t u0 = acc[0][2][r], u1 = acc[0][3][r];
                    g0 = g0 - g1; g1 = g1 - bias8;
                    u0 = u0 - u1; u1 = u1 - bias8;
                    f32x2_t gv = pk_mul_f32(pk_mul_f32(f32x2_t{float(g0), float(g1)}, as2), bs_g);
                    f32x2_t uv = pk_mul_f32(pk_mul_f32(f32x2_t{float(u0), float(u1)}, as2), bs_u);
                    pk[r] = cvt_pk_bf16(
                        swiglu_hw_t<kFastMath>(gv[0], uv[0], clamp_val),
                        swiglu_hw_t<kFastMath>(gv[1], uv[1], clamp_val));
                }
                gst_u32x4(bf16_buf + (out_r0 + uint64_t(r_ep)) * uint64_t(IH) + uint64_t(out_col), pk);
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

    // Phase 3: BM=16 ONLY L2 GEMM + Coalesced BF16 P2P Combine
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

            const uint32_t u     = __builtin_hcu_readfirstlane(div_l2.div(tk));
            const uint32_t n_blk = __builtin_hcu_readfirstlane(tk - u * uint32_t(n_blk_l2));
            const PushWorkDesc wd = w_desc[u];
            const int32_t e       = wd.expert;
            const int32_t vm      = wd.valid;
            const uint64_t in_r0  = uint64_t(wd.in_row);
            const uint64_t out_r0 = uint64_t(wd.out_row);

            if (!all_q_ready) {
                if (tid == 0) {
                    uint32_t qd = __hip_atomic_load(w_q_done + u, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
                    uint32_t ad = 0u;
                    while (qd == 0u) {
                        ad = __hip_atomic_load(&loc_g->q_all_done, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
                        if (ad >= tot_units) break;
                        __builtin_amdgcn_s_sleep(1);
                        qd = __hip_atomic_load(w_q_done + u, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
                    }
                    sm_ctl[1] = (ad >= tot_units) ? 1u : 0u;
                }
                s_bar_lgkm();
                all_q_ready = (__builtin_hcu_readfirstlane(sm_ctl[1]) != 0u);
                asm volatile("buffer_wbinvl1_vol\n" ::: "memory");
            }

            const int8_t* a_p   = q_buf + out_r0 * uint64_t(IH);
            const int8_t* wb_p  = P.w2_ob_tmaj + (int64_t(e) * n_blk_l2 + n_blk) * (int64_t(k2_stg) * 8ll * 1024ll);
            const float*  wbs_p = P.w2s_ob     + (int64_t(e) * n_blk_l2 + n_blk) * 256ll;

            vec4_int acc[1][4];
            mls_4wave_kloop128<16, 2>(a_p, wb_p, vm, warp_id, lane_id, l2_bands, smem_a, acc, IH);
            decode_l2_epilogue_bf16_p2p_push<1>(
                acc, qs_sfr + out_r0, wbs_p, push_meta, peers_c, in_r0,
                int(n_blk), vm, tid, lane_id, l2_bands[0], l2_bands[1],
                smem_a, H, P.topk);
            ++l2_done_here;
        }
        if (l2_done_here > 0u) {
            asm volatile("s_waitcnt vmcnt(0)\n" ::: "memory");
            hf_fence_system();
        } else {
            __threadfence();
        }
        __syncthreads();
        if (tid == 0) {
            __hip_atomic_fetch_add(&loc_g->hf_words[HF_L2_DONE], l2_done_here,
                                   __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
        }
        if (tid == 0) {
            mls_prof_ts(P.prof_buf, 4);
            mls_prof_val(P.prof_buf, 11, uint64_t(prof_l2_cnt));
        }

        // Phase 4: Combine Barrier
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
        if (tid == 0) mls_prof_ts(P.prof_buf, 5);

        // Phase 5: BF16 TopK Reduce
        decode_phase5_bf16_topksum_wave(
            loc_g, my_c, reinterpret_cast<const float*>(my_u + P.u_off.off_in_topk_w),
            P.out_y, P.T, H, P.topk, div_l2, lane_id);
        if (tid == 0) mls_prof_ts(P.prof_buf, 6);

        hf_fence_system();
        __syncthreads();
        if (tid == 0) {
            const uint32_t prev = __hip_atomic_fetch_add(&loc_g->hf_words[HF_EXITED], 1u,
                                                         __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
            if (prev == uint32_t(nblks - 1)) {
                loc_g->hf_words[HF_EXITED] = 0u;
                loc_g->device_epoch = ep_cur;
                __threadfence_system();
                __hip_atomic_store(&my_mb->retired_epoch, ep_cur,
                                   __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
            }
        }
        if (tid == 0) mls_prof_ts(P.prof_buf, 7);
    }
}

}  // namespace deep_gemm::mega::w4a8_mls
