#pragma once

// Decode (small-token) Push-based WFP4A8 channelwise MegaMoE kernel for HCU gfx938.
//
// Refactored Push Architecture (merges legacy Phase 0 + Phase 1 + Phase 2):
//   * Local-only L2-cached input buffers (input_token, input_sf, input_topk_idx, input_topk_weights)
//     populated by preprocess -> zero remote P2P pulls, L2 hits on local Push reads.
//   * Merged Push Phase: every CTA reads local tokens & topk_idx, claims per-expert
//     slots on destination ranks via atomicAdd_system(dst.exp_recv_count[e], 1) in
//     uncached IPC memory, and issues posted nontemporal P2P stores directly into
//     contiguous per-expert rows (dst.l1_token[e * max_recv + ordinal]).
//   * Eliminates legacy Phase 0 rank barrier, Phase 0 grid barrier, Phase 1 remote
//     topk_idx scan + route table + grid barrier, Phase 2 pull + grid barrier, and
//     the overlap_pull_blocks / ready_groups split.
//   * Single fused Push-Done barrier (local grid arrival + rank_barrier_epoch slot 1).
//   * 100% of CTAs immediately enter barrier-free dynamic L1 GEMM -> in-place Quant ->
//     L2 GEMM + Direct PeerStore -> fused Completion Barrier (resets exp_recv_count
//     before rank_barrier_epoch slot 3) -> Phase 6 Combine.

#include "core/mega_moe_contract.h"
#include "../params.h"
#include "../buffer_layout.cuh"
#include "../comm.cuh"
#include "buffer_layout_wfp4a8_decode.cuh"
#include "decode_tile_wfp4a8.cuh"

namespace deep_gemm::mega::wfp4a8_decode {

using wfp4a8::kWfp4a8DecodeMaxRanks;
using wfp4a8::kWfp4a8DecodeMaxExpertsPerRank;

__device__ __forceinline__ uint32_t phase_inclusive_sum(uint32_t value) {
    const uint32_t lane = threadIdx.x % hcu::kWarpSize;
    #pragma unroll
    for (uint32_t offset = 1; offset < hcu::kWarpSize; offset *= 2) {
        const uint32_t prior = __shfl_up(value, offset, hcu::kWarpSize);
        if (lane >= offset) value += prior;
    }
    return value;
}

// Fused Push-Done barrier: waits for all local CTAs to finish pushing + __threadfence_system(),
// then the last arriving CTA runs rank_barrier_epoch(slot=1) and releases the local grid.
// The arrival counter packs the arrival count in the low 16 bits and the epoch in the upper
// 16 bits, so num_blocks must stay <= 65535 (enforced by supports_runtime's grid check).
// CTAs that did not push only publish local_buffer zeroing; a device fence + ACQ_REL arrival
// atomic is sufficient because they never write remote/peer memory.
__device__ __forceinline__ void phase_sync_push_done(
    uint32_t* counter,
    int** signal_buffers,
    uint32_t rank,
    uint32_t num_blocks,
    uint32_t ranks,
    const uint32_t* epoch_scratch,
    bool did_push) {
    __shared__ uint32_t arrival;
    __syncthreads();
    if (did_push) {
        __threadfence_system();
    } else {
        __threadfence();
    }
    __syncthreads();
    if (threadIdx.x == 0)
        arrival = __hip_atomic_fetch_add(counter, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
    __syncthreads();
    if ((arrival & 0xffffu) == num_blocks - 1u) {
        const uint32_t ep = __hip_atomic_load(
            const_cast<uint32_t*>(epoch_scratch), __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
        hcu::rank_barrier_epoch(signal_buffers, static_cast<int>(rank), static_cast<int>(ranks),
                                1, ep);
        __syncthreads();
        if (threadIdx.x == 0)
            __hip_atomic_fetch_add(counter, 0x10000u - num_blocks,
                                   __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
    } else if (threadIdx.x == 0) {
        const uint32_t epoch = arrival & ~0xffffu;
        while ((__hip_atomic_load(counter, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) & ~0xffffu) == epoch)
            __builtin_amdgcn_s_sleep(4);
    }
    __syncthreads();
}

// Fused Completion barrier: drains peer combine stores, resets local IPC exp_recv_count[] to 0
// BEFORE releasing rank_barrier_epoch(slot=3) so the next iteration can Push immediately.
// Same 16-bit arrival / 16-bit epoch packing as phase_sync_push_done (num_blocks <= 65535).
// The exp_recv_count reset is ordered before the rank barrier release, and the next kernel
// launch (same stream / graph replay) is stream-ordered after this kernel completes, so the
// reset cannot race with the next launch's Push atomics.
__device__ __forceinline__ void phase_complete_ranks(
    uint32_t* counter,
    uint32_t* push_exp_recv_count,
    int** signal_buffers,
    uint32_t rank,
    uint32_t num_blocks,
    uint32_t experts_per_rank,
    uint32_t ranks,
    uint32_t barrier_epoch,
    bool did_peer_store) {
    __shared__ uint32_t arrival;
    __syncthreads();
    if (did_peer_store) {
        __threadfence_system();
    } else {
        __threadfence();
    }
    __syncthreads();
    if (threadIdx.x == 0)
        arrival = __hip_atomic_fetch_add(counter, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
    __syncthreads();
    if ((arrival & 0xffffu) == num_blocks - 1u) {
        for (uint32_t e = threadIdx.x; e < experts_per_rank; e += blockDim.x) {
            __hip_atomic_store(push_exp_recv_count + e, 0u,
                               __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
        }
        __syncthreads();
        __threadfence_system();
        __syncthreads();
        hcu::rank_barrier_epoch(signal_buffers, static_cast<int>(rank), static_cast<int>(ranks),
                                3, barrier_epoch);
        __syncthreads();
        if (threadIdx.x == 0)
            __hip_atomic_fetch_add(counter, 0x10000u - num_blocks,
                                   __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
    } else if (threadIdx.x == 0) {
        const uint32_t epoch = arrival & ~0xffffu;
        while ((__hip_atomic_load(counter, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) & ~0xffffu) == epoch)
            __builtin_amdgcn_s_sleep(1);
    }
    __syncthreads();
}

struct PhaseGemmTile {
    uint32_t expert;
    uint32_t push_row;      // expert * max_recv_per_expert + m * Rows (contiguous in IPC push buf)
    uint32_t compact_row;   // expert_pool_start + m * Rows (compact in local L1->L2 buf)
    uint32_t valid_rows;
    uint32_t column;
    uint32_t group_id;
};

// Fast unsigned 32-bit division by a runtime positive divisor (precomputed once per CTA).
struct FastDivU32 {
    uint32_t d;
    uint32_t mul;
    uint32_t shift;
};

__device__ __forceinline__ FastDivU32 make_fast_div_u32(uint32_t d) {
    // Power-of-2 fast path + general Barrett/Granlund-Montgomery for d >= 1.
    if (d <= 1u) return {1u, 0u, 0u};
    if ((d & (d - 1u)) == 0u) {
        return {d, 0u, static_cast<uint32_t>(__ffs(static_cast<int>(d)) - 1)};
    }
    const uint32_t l = 32u - static_cast<uint32_t>(__clz(d - 1u));
    const uint64_t m = ((1ULL << (32u + l)) + d - 1ULL) / d;
    return {d, static_cast<uint32_t>(m - (1ULL << 32)), l};
}

__device__ __forceinline__ uint32_t fast_div_u32(uint32_t n, const FastDivU32& fd) {
    if (fd.d <= 1u) return n;
    if (fd.mul == 0u) return n >> fd.shift;
    const uint32_t t = __umulhi(fd.mul, n);
    return (t + ((n - t) >> 1)) >> (fd.shift - 1u);
}

// Group-major multi-slot (up to 128 local experts = 2 wave64 slots) tile lookup.
template <uint32_t Rows, uint32_t Columns, uint32_t Width>
__device__ __forceinline__ PhaseGemmTile phase_gemm_tile_group_major(
    uint32_t index,
    uint32_t experts_per_rank,
    uint32_t max_recv_per_expert,
    const uint32_t (&count)[2],
    const uint32_t (&pool_start)[2],
    const uint32_t (&group_start)[2],
    uint32_t slot0_groups,
    const FastDivU32& col_div = {1u, 0u, 0u}) {
    const uint32_t tile_columns = (Width > 0u) ? (Width / Columns) : col_div.d;
    const uint32_t lane = threadIdx.x % hcu::kWarpSize;
    const uint32_t group_id = (Width > 0u) ? (index / (Width / Columns)) : fast_div_u32(index, col_div);
    const uint32_t col_tile = index - group_id * tile_columns;
    uint32_t expert = 0;
    uint32_t expert_count = 0;
    uint32_t expert_pool_start = 0;
    uint32_t expert_group_start = 0;
    if (experts_per_rank <= 64u) {
        const uint32_t groups = hcu::ceil_div_u32(count[0], Rows);
        const uint64_t selected = __ballot(lane < experts_per_rank &&
                                           group_id >= group_start[0] &&
                                           group_id < group_start[0] + groups);
        expert = __builtin_amdgcn_readfirstlane(__builtin_ctzll(selected));
        expert_count = __shfl(count[0], expert, hcu::kWarpSize);
        expert_pool_start = __shfl(pool_start[0], expert, hcu::kWarpSize);
        expert_group_start = __shfl(group_start[0], expert, hcu::kWarpSize);
    } else {
        if (group_id < slot0_groups) {
            const uint32_t groups = hcu::ceil_div_u32(count[0], Rows);
            const uint64_t selected = __ballot(group_id >= group_start[0] &&
                                               group_id < group_start[0] + groups);
            expert = __builtin_amdgcn_readfirstlane(__builtin_ctzll(selected));
            expert_count = __shfl(count[0], expert, hcu::kWarpSize);
            expert_pool_start = __shfl(pool_start[0], expert, hcu::kWarpSize);
            expert_group_start = __shfl(group_start[0], expert, hcu::kWarpSize);
        } else {
            const uint32_t groups = hcu::ceil_div_u32(count[1], Rows);
            const uint64_t selected = __ballot((64u + lane) < experts_per_rank &&
                                               group_id >= group_start[1] &&
                                               group_id < group_start[1] + groups);
            const uint32_t sub = __builtin_amdgcn_readfirstlane(__builtin_ctzll(selected));
            expert = 64u + sub;
            expert_count = __shfl(count[1], sub, hcu::kWarpSize);
            expert_pool_start = __shfl(pool_start[1], sub, hcu::kWarpSize);
            expert_group_start = __shfl(group_start[1], sub, hcu::kWarpSize);
        }
    }
    const uint32_t m = group_id - expert_group_start;
    return {expert,
            expert * max_recv_per_expert + m * Rows,
            expert_pool_start + m * Rows,
            hcu::constexpr_min(Rows, expert_count - m * Rows),
            col_tile * Columns,
            group_id};
}


using PushVec4 = int32_t __attribute__((vector_size(16)));

__device__ __forceinline__ float fused_bf16_to_f32(uint16_t bits) {
#if defined(__gfx938__)
    return __builtin_hcu_cvt_f32_bf16(bits, false, 0, false);
#else
    return __uint_as_float(static_cast<uint32_t>(bits) << 16);
#endif
}

__device__ __forceinline__ uint32_t fused_pk_max_u16(uint32_t a, uint32_t b) {
    uint32_t m;
    asm("v_pk_max_u16 %0, %1, %2" : "=v"(m) : "v"(a), "v"(b));
    return m;
}

__device__ __forceinline__ float fused_wave_reduce_max_64(float v) {
    #pragma unroll
    for (int offset = 32; offset > 0; offset >>= 1) {
        v = fmaxf(v, __shfl_xor(v, offset, hcu::kWarpSize));
    }
    return v;
}

__device__ __forceinline__ uint32_t fused_wave_reduce_max_u32_64(uint32_t v) {
    #pragma unroll
    for (int offset = 32; offset > 0; offset >>= 1) {
        const uint32_t remote = __shfl_xor(v, offset, hcu::kWarpSize);
        v = v > remote ? v : remote;
    }
    return v;
}

__device__ __forceinline__ uint32_t fused_pack4_fp8(float x0, float x1, float x2, float x3) {
    auto clip = [](float v) -> float { return fminf(fmaxf(v, -448.0f), 448.0f); };
    uint32_t packed = 0u;
#ifdef __HIP_DEVICE_COMPILE__
    packed = __builtin_hcu_cvt_pk_fp8_f32(clip(x0), clip(x1), packed, false);
    packed = __builtin_hcu_cvt_pk_fp8_f32(clip(x2), clip(x3), packed, true);
#else
    const auto p0 = __hip_cvt_float2_to_fp8x2(make_float2(clip(x0), clip(x1)), __HIP_SATFINITE, __HIP_E4M3);
    const auto p1 = __hip_cvt_float2_to_fp8x2(make_float2(clip(x2), clip(x3)), __HIP_SATFINITE, __HIP_E4M3);
    packed = static_cast<uint32_t>(__builtin_bit_cast(uint16_t, p0)) |
             (static_cast<uint32_t>(__builtin_bit_cast(uint16_t, p1)) << 16);
#endif
    return packed;
}

// Each expert has at most one slot per source token. Reuse its output for repeated IDs.
template <uint32_t TopK>
__device__ __forceinline__ uint32_t first_route(const int64_t* ids, uint32_t k) {
    uint32_t first = k;
    #pragma unroll
    for (uint32_t i = 0; i < TopK - 1; ++i) {
        if (i < first && ids[i] == ids[k]) first = i;
    }
    return first;
}

__device__ __forceinline__ uint32_t first_route_rt(const int64_t* ids, uint32_t k) {
    uint32_t first = k;
    for (uint32_t i = 0; i < k; ++i) {
        if (ids[i] == ids[k]) {
            first = i;
            break;
        }
    }
    return first;
}

// Runtime-generic helper: streams FP8 token from LDS or local L2-cached buffer to peer
// with K8 permutation and 16B nontemporal stores. Supports any hidden % 256 == 0.
__device__ __forceinline__ void push_token_to_peer_generic(
    const uint8_t* src_fp8,
    uint32_t hidden,
    float scale,
    uint32_t src_rank,
    uint32_t src_tok,
    uint32_t topk_k,
    uint32_t local_expert,
    int64_t dst_peer_delta,
    const Wfp4a8PushIpcSlices& push,
    uint32_t lane) {
    auto* dst_exp_cnt = reinterpret_cast<uint32_t*>(
        reinterpret_cast<uint8_t*>(push.exp_recv_count) + dst_peer_delta);
    uint32_t ordinal = 0u;
    if (lane == 0) {
        ordinal = __hip_atomic_fetch_add(
            dst_exp_cnt + local_expert, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
    }
    ordinal = __shfl(ordinal, 0, hcu::kWarpSize);

    const uint64_t slot = static_cast<uint64_t>(local_expert) * push.max_recv_per_expert + ordinal;
    uint8_t* dst_tok_row = push.l1_token_base + dst_peer_delta + slot * hidden;
    const auto* src_vec = reinterpret_cast<const PushVec4*>(src_fp8);
    const uint32_t odd = lane & 1u;
    const uint32_t chunk16 = ((lane & 1u) << 1) | ((lane >> 1) & 1u);
    uint8_t* out_base = dst_tok_row + static_cast<uint64_t>(lane >> 2) * 64u + chunk16 * 16u;

    const uint32_t full_chunks = hidden >> 10;  // 1024 B per full wave64 chunk
    for (uint32_t i = 0; i < full_chunks; ++i) {
        const PushVec4 v = src_vec[lane + i * hcu::kWarpSize];
        const int32_t send0 = odd ? v[0] : v[2];
        const int32_t send1 = odd ? v[1] : v[3];
        const int32_t r0 = __shfl_xor(send0, 1, hcu::kWarpSize);
        const int32_t r1 = __shfl_xor(send1, 1, hcu::kWarpSize);
        const PushVec4 out = odd ? PushVec4{r0, r1, v[2], v[3]}
                                 : PushVec4{v[0], v[1], r0, r1};
        __builtin_nontemporal_store(out, reinterpret_cast<PushVec4*>(out_base + i * 1024u));
    }
    const uint32_t rem_bytes = hidden & 1023u;
    if (rem_bytes != 0u) {
        // rem_bytes is 256, 512, or 768 => rem_lanes is 16, 32, or 48 (always a multiple of 4).
        const uint32_t rem_lanes = rem_bytes >> 4;
        const PushVec4 v = (lane < rem_lanes)
            ? src_vec[lane + full_chunks * hcu::kWarpSize]
            : PushVec4{0, 0, 0, 0};
        const int32_t send0 = odd ? v[0] : v[2];
        const int32_t send1 = odd ? v[1] : v[3];
        const int32_t r0 = __shfl_xor(send0, 1, hcu::kWarpSize);
        const int32_t r1 = __shfl_xor(send1, 1, hcu::kWarpSize);
        if (lane < rem_lanes) {
            const PushVec4 out = odd ? PushVec4{r0, r1, v[2], v[3]}
                                     : PushVec4{v[0], v[1], r0, r1};
            __builtin_nontemporal_store(
                out, reinterpret_cast<PushVec4*>(out_base + full_chunks * 1024u));
        }
    }
    if (lane == 0) {
        auto* dst_sf = reinterpret_cast<float*>(
            reinterpret_cast<uint8_t*>(push.l1_sf_base) + dst_peer_delta);
        auto* dst_meta = reinterpret_cast<uint64_t*>(
            reinterpret_cast<uint8_t*>(push.meta_base) + dst_peer_delta);
        __builtin_nontemporal_store(scale, dst_sf + slot);
        const uint64_t packed =
            static_cast<uint64_t>(src_tok) |
            (static_cast<uint64_t>(src_rank) << 32) |
            (static_cast<uint64_t>(topk_k) << 40);
        __builtin_nontemporal_store(packed, dst_meta + slot);
    }
}

// Helper: push one token vector (already in registers) to destination (dst_rank, local_expert).
template <uint32_t Hidden>
__device__ __forceinline__ void push_token_to_peer(
    const PushVec4 (&values)[Hidden / (16 * hcu::kWarpSize)],
    float scale,
    uint32_t src_rank,
    uint32_t src_tok,
    uint32_t topk_k,
    uint32_t local_expert,
    int64_t dst_peer_delta,
    const Wfp4a8PushIpcSlices& push,
    uint32_t lane) {
    auto* dst_exp_cnt = reinterpret_cast<uint32_t*>(
        reinterpret_cast<uint8_t*>(push.exp_recv_count) + dst_peer_delta);
    uint32_t ordinal = 0u;
    if (lane == 0) {
        ordinal = __hip_atomic_fetch_add(
            dst_exp_cnt + local_expert, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
    }
    ordinal = __shfl(ordinal, 0, hcu::kWarpSize);

    const uint64_t slot = static_cast<uint64_t>(local_expert) * push.max_recv_per_expert + ordinal;
    uint8_t* dst_tok_row = push.l1_token_base + dst_peer_delta + slot * Hidden;
    // All senders use K8 permutation. Peers may independently select different BM.
    // P1.1: merge the two 8B stores into one aligned 16B nontemporal store per vector.
    // Original 64B block (8B slots across lanes 4g..4g+3):
    //   [l0.lo l1.lo l2.lo l3.lo l0.hi l1.hi l2.hi l3.hi]
    // Adjacent lanes (lane^1) swap halves via shuffle so each lane stores one 16B chunk:
    //   lane 4g+0 -> {l0.lo,l1.lo} (+0), 4g+1 -> {l0.hi,l1.hi} (+32),
    //   lane 4g+2 -> {l2.lo,l3.lo} (+16), 4g+3 -> {l2.hi,l3.hi} (+48).
    {
        const uint32_t odd = lane & 1u;
        const uint32_t chunk16 = ((lane & 1u) << 1) | ((lane >> 1) & 1u);
        uint8_t* out_base = dst_tok_row + static_cast<uint64_t>(lane >> 2) * 64u + chunk16 * 16u;
        #pragma unroll
        for (uint32_t i = 0; i < Hidden / (16 * hcu::kWarpSize); ++i) {
            const auto v = values[i];
            const int32_t send0 = odd ? v[0] : v[2];
            const int32_t send1 = odd ? v[1] : v[3];
            const int32_t r0 = __shfl_xor(send0, 1, hcu::kWarpSize);
            const int32_t r1 = __shfl_xor(send1, 1, hcu::kWarpSize);
            const PushVec4 out = odd ? PushVec4{r0, r1, v[2], v[3]}
                                     : PushVec4{v[0], v[1], r0, r1};
            __builtin_nontemporal_store(out, reinterpret_cast<PushVec4*>(out_base + i * 1024u));
        }
    }
    if (lane == 0) {
        auto* dst_sf = reinterpret_cast<float*>(
            reinterpret_cast<uint8_t*>(push.l1_sf_base) + dst_peer_delta);
        auto* dst_meta = reinterpret_cast<uint64_t*>(
            reinterpret_cast<uint8_t*>(push.meta_base) + dst_peer_delta);
        __builtin_nontemporal_store(scale, dst_sf + slot);
        const uint64_t packed =
            static_cast<uint64_t>(src_tok) |
            (static_cast<uint64_t>(src_rank) << 32) |
            (static_cast<uint64_t>(topk_k) << 40);
        __builtin_nontemporal_store(packed, dst_meta + slot);
    }
}

// Persistent Push-based MegaMoE kernel for WFP4A8 channelwise decode.
template <typename Problem, typename Tile>
__global__ __launch_bounds__(Tile::kNumThreads, Tile::kCTAsPerCU)
void wfp4a8_decode(
    hip_bfloat16* y,
    const uint8_t* l1_weights,
    const uint8_t* l2_weights,
    const float* l1_scales,
    const float* l2_scales,
    uint8_t* sym_buffer,
    uint8_t* local_buffer,
    int** signal_buffers,
    int rank_idx,
    int num_experts_per_rank,
    int num_ranks,
    int num_tokens,
    int num_max_tokens_per_rank,
    float activation_clamp,
    bool fast_math,
    const uint16_t* x_bf16,
    const void* topk_idx,
    const void* topk_weights,
    bool topk_idx_i64,
    bool topk_weights_bf16,
    int split_k_threshold,
    int runtime_topk = 0,
    int runtime_hidden = 0,
    int runtime_ih = 0) {
#if defined(__gfx938__)
    static_assert(std::is_base_of_v<TileSpecTag, Tile>,
                  "Tile must derive from BaseGemmTileSpec");
    static_assert((Tile::kBM == 16 || Tile::kBM == 32 || Tile::kBM == 48 || Tile::kBM == 64) &&
                      Tile::kBK == 128 &&
                      (Tile::kTotalWarps == 2 || Tile::kTotalWarps == 4 || Tile::kTotalWarps == 8),
                  "WFP4A8 decode requires BM in {16,32,48,64}, BK=128, TotalWarps in {2,4,8}");
    static_assert((Problem::kTopK == 0 && Problem::kHidden == 0 && Problem::kIH == 0) ||
                      (Problem::kTopK > 0 && Problem::kHidden > 0 && Problem::kIH > 0),
                  "ProblemSpec must be either all-0 (generic) or all-positive (specialized)");

    constexpr bool kGenericShape    = (Problem::kHidden == 0);
    const uint32_t hidden           = kGenericShape ? static_cast<uint32_t>(runtime_hidden) : Problem::kHidden;
    const uint32_t intermediate     = kGenericShape ? static_cast<uint32_t>(runtime_ih) : Problem::kIH;
    const uint32_t topk             = kGenericShape ? static_cast<uint32_t>(runtime_topk) : Problem::kTopK;
    constexpr uint32_t rows         = Tile::kBM;
    constexpr uint32_t Waves        = Tile::kTotalWarps;
    constexpr uint32_t kG1Columns   = Tile::kL1BN;
    constexpr uint32_t kG2Columns   = Tile::kL2BN;
    const uint32_t combine_chunks   = kGenericShape
        ? ((hidden + (hcu::kWarpSize * 8u - 1u)) / (hcu::kWarpSize * 8u))
        : (Problem::kHidden / (hcu::kWarpSize * 8u));

    static_assert(kGenericShape || (Problem::kHidden % (16 * hcu::kWarpSize) == 0),
                  "specialized hidden must be divisible by 1024");
    static_assert(kGenericShape || (Problem::kHidden % (hcu::kWarpSize * 8) == 0),
                  "specialized hidden must be divisible by 512");
    static_assert(kGenericShape || (Problem::kIH % 256 == 0),
                  "specialized intermediate_hidden must be divisible by 256");

    const uint32_t lane             = threadIdx.x % hcu::kWarpSize;
    const uint32_t wave             = threadIdx.x / hcu::kWarpSize;
    const uint32_t block            = blockIdx.x;
    const uint32_t num_blocks       = gridDim.x;
    const uint32_t experts_per_rank = static_cast<uint32_t>(num_experts_per_rank);
    const uint32_t ranks            = static_cast<uint32_t>(num_ranks);
    const uint32_t self_rank        = static_cast<uint32_t>(rank_idx);
    const bool     two_slot         = (experts_per_rank > 64u);

    __shared__ __align__(16) uint8_t slices_storage[sizeof(hcu::BufferSlices)];
    __shared__ Wfp4a8PushIpcSlices push;
    __shared__ int64_t peer_delta[kWfp4a8DecodeMaxRanks];

    extern __shared__ __align__(1024) uint8_t smem_buffer[];
    auto* scratch = reinterpret_cast<hip_bfloat16*>(smem_buffer);
    auto& slices = *reinterpret_cast<hcu::BufferSlices*>(slices_storage);

    if (threadIdx.x == 0) {
        slices = slice_wfp4a8_decode_buffers(
            sym_buffer, local_buffer, ranks, ranks * experts_per_rank,
            static_cast<uint32_t>(num_max_tokens_per_rank), topk, hidden, intermediate, &push);
    }
    if (threadIdx.x < ranks) {
        auto** peers = hcu::get_peer_buffer_ptrs(sym_buffer);
        peer_delta[threadIdx.x] = reinterpret_cast<intptr_t>(peers[threadIdx.x]) -
                                  reinterpret_cast<intptr_t>(peers[self_rank]);
    }
    __syncthreads();

    auto map_peer = [&](void* pointer, uint32_t rank) {
        return static_cast<uint8_t*>(pointer) + peer_delta[rank];
    };

    // Local grid sync counters (128B isolated slots at local_buffer + 0 / 128 / 256)
    constexpr uint32_t kSyncStride = hcu::HCUMegaMoeWorkspace<>::kAtomicSlotStrideU32;
    auto* grid_sync_0   = reinterpret_cast<uint32_t*>(local_buffer);
    auto* l1_ticket_ptr = grid_sync_0 + kSyncStride;
    auto* l2_ticket_ptr = grid_sync_0 + 2u * kSyncStride;

    // Compact local sync arrays (l1_done_cnt, l2_group_ready, epoch_scratch, l1_split_cnt, l1_split_ready)
    const uint32_t max_groups_cap = get_compact_max_groups(
        ranks, ranks * experts_per_rank, static_cast<uint32_t>(num_max_tokens_per_rank), topk);
    auto* l1_done_cnt    = slices.l2_sf_buffer.get_data_buffer<uint32_t>(0);
    auto* l2_group_ready = l1_done_cnt + max_groups_cap;
    auto* epoch_scratch  = l2_group_ready + max_groups_cap;
    auto* l1_split_cnt   = epoch_scratch + 16u;
    auto* l1_split_ready = l1_split_cnt + kMaxSplitL1Tiles;
    auto* l1_split_buf   = slices.l2_output_buffer.get_data_buffer<float>(0);

    // =========================================================================
    // Merged Phase 0 + 1 + 2: Local init + Direct P2P Push + Single Fused Barrier
    // =========================================================================
    // 1. Cooperatively zero l1_done_cnt + l2_group_ready + split-K sync words across all CTAs
    const uint32_t total_zero_words = max_groups_cap * 2u;
    for (uint32_t g = block * blockDim.x + threadIdx.x;
         g < total_zero_words;
         g += num_blocks * blockDim.x) {
        l1_done_cnt[g] = 0u;
    }
    if constexpr (rows == 16u && kG1Columns == 512u && Tile::kCTAsPerCU <= 2u) {
        // Clear split-K counters every launch. Gating below (total_l1 <= eff_splitk_cap)
        // disables the split-K path entirely when the launch exceeds the cap, so stale
        // counters can never be observed by a role0/role1 consumer. The zeroing stores are
        // completed and fenced (phase_sync_push_done) before any Stage A CTA reads them.
        constexpr uint32_t kSplitSyncWords = 2u * kMaxSplitL1Tiles;
        for (uint32_t s = block * blockDim.x + threadIdx.x;
             s < kSplitSyncWords;
             s += num_blocks * blockDim.x) {
            l1_split_cnt[s] = 0u;
        }
    }
    if (block == 0 && threadIdx.x == 0) {
        *l1_ticket_ptr = num_blocks;
        *l2_ticket_ptr = num_blocks;
        auto* epoch_ptr = reinterpret_cast<uint32_t*>(signal_buffers[self_rank]);
        uint32_t ep = *epoch_ptr + 1u;
        if (ep == 0u) ep = 1u;
        *epoch_ptr = ep;
        __hip_atomic_store(epoch_scratch, ep, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
    }

    // 2. Direct Push from local inputs to destination ranks' IPC buffers.
    //    When x_bf16 != nullptr, fuse BF16 -> FP8 per-token quantization in registers
    //    (exact match to mega_moe_preprocess_fp8_wave) and fan out directly to all topk peers.
    const uint32_t local_tokens = static_cast<uint32_t>(num_tokens);
    const uint32_t total_waves = num_blocks * Waves;
    const uint32_t global_wave = block * Waves + wave;
    const uint32_t total_experts = ranks * experts_per_rank;
    const bool fused_preprocess = (x_bf16 != nullptr);

    // P1.2: For tiny local token counts, split one token's quant + topk Push across several CTAs
    // so all topk destinations are pushed concurrently from different CUs. Pick the largest
    // CTA fan-out up to topk that evenly divides the grid (keeps the token->slot mapping exact).
    uint32_t fused_cpta = 1u;
    uint32_t fused_token_slots = num_blocks;
    if (fused_preprocess && local_tokens > 0u && local_tokens <= 8u) {
        const uint32_t max_fan = num_blocks / local_tokens;
        const uint32_t fan_cap = max_fan < topk ? max_fan : topk;
        for (uint32_t d = fan_cap; d > 1u; --d) {
            if (num_blocks % d == 0u) {
                fused_cpta = d;
                break;
            }
        }
        fused_token_slots = num_blocks / fused_cpta;
    }

    if (local_tokens > 0u) {
        using Vector = PushVec4;
        if (fused_preprocess) {
            auto* smem_fp8 = reinterpret_cast<uint8_t*>(scratch);
            __shared__ uint32_t s_wave_max_bits[Waves];
            __shared__ int64_t s_route_ids[kGenericShape ? wfp4a8::kWfp4a8DecodeMaxTopK : Problem::kTopK];

            const uint32_t route_base = block % fused_cpta;
            for (uint32_t t = block / fused_cpta; t < local_tokens; t += fused_token_slots) {
                const uint16_t* row_bf16 = x_bf16 + static_cast<uint64_t>(t) * hidden;
                int64_t* dst_topk_ids = slices.input_topk_idx_buffer.get_data_buffer<int64_t>(t);
                float* dst_topk_w = slices.input_topk_weights_buffer.get_data_buffer<float>(t);

                if (threadIdx.x < topk) {
                    const uint64_t r_off = static_cast<uint64_t>(t) * topk + threadIdx.x;
                    const int64_t ge = topk_idx_i64
                        ? static_cast<const int64_t*>(topk_idx)[r_off]
                        : static_cast<int64_t>(static_cast<const int32_t*>(topk_idx)[r_off]);
                    const float w_val = topk_weights_bf16
                        ? fused_bf16_to_f32(static_cast<const uint16_t*>(topk_weights)[r_off])
                        : static_cast<const float*>(topk_weights)[r_off];
                    if (route_base == 0u) {
                        dst_topk_ids[threadIdx.x] = ge;
                        dst_topk_w[threadIdx.x] = w_val;
                    }
                    s_route_ids[threadIdx.x] = ge;
                }

                if constexpr (!kGenericShape) {
                    // Specialized path: cache BF16 row slice in registers for zero-reread quant.
                    constexpr uint32_t kVecs = Problem::kHidden / (16 * hcu::kWarpSize);
                    constexpr uint32_t kBf16Vec8Count = Problem::kHidden / 8u;
                    constexpr uint32_t kMaxCacheIters =
                        (kBf16Vec8Count + Waves * hcu::kWarpSize - 1u) / (Waves * hcu::kWarpSize);

                    uint4 cached[kMaxCacheIters];
                    uint32_t pk_max = 0u;
                    #pragma unroll
                    for (uint32_t it = 0; it < kMaxCacheIters; ++it) {
                        const uint32_t v_idx = threadIdx.x + it * (Waves * hcu::kWarpSize);
                        uint4 x{0u, 0u, 0u, 0u};
                        if (v_idx < kBf16Vec8Count) x = reinterpret_cast<const uint4*>(row_bf16)[v_idx];
                        cached[it] = x;
                        pk_max = fused_pk_max_u16(pk_max, x.x & 0x7fff7fffu);
                        pk_max = fused_pk_max_u16(pk_max, x.y & 0x7fff7fffu);
                        pk_max = fused_pk_max_u16(pk_max, x.z & 0x7fff7fffu);
                        pk_max = fused_pk_max_u16(pk_max, x.w & 0x7fff7fffu);
                    }
                    const uint32_t local_bits =
                        fused_pk_max_u16(pk_max, pk_max >> 16) & 0xffffu;
                    const uint32_t w_bits = fused_wave_reduce_max_u32_64(local_bits);
                    if (lane == 0) s_wave_max_bits[wave] = w_bits;
                    __syncthreads();

                    uint32_t block_bits = s_wave_max_bits[0];
                    #pragma unroll
                    for (uint32_t w = 1; w < Waves; ++w)
                        block_bits = block_bits > s_wave_max_bits[w] ? block_bits : s_wave_max_bits[w];
                    float b_max;
                    if (block_bits > 0x7f80u) {
                        __syncthreads();
                        float local_max = 0.0f;
                        #pragma unroll
                        for (uint32_t it = 0; it < kMaxCacheIters; ++it) {
                            const uint4 x = cached[it];
                            const float f0 = fabsf(fused_bf16_to_f32(static_cast<uint16_t>(x.x)));
                            const float f1 = fabsf(fused_bf16_to_f32(static_cast<uint16_t>(x.x >> 16)));
                            const float f2 = fabsf(fused_bf16_to_f32(static_cast<uint16_t>(x.y)));
                            const float f3 = fabsf(fused_bf16_to_f32(static_cast<uint16_t>(x.y >> 16)));
                            const float f4 = fabsf(fused_bf16_to_f32(static_cast<uint16_t>(x.z)));
                            const float f5 = fabsf(fused_bf16_to_f32(static_cast<uint16_t>(x.z >> 16)));
                            const float f6 = fabsf(fused_bf16_to_f32(static_cast<uint16_t>(x.w)));
                            const float f7 = fabsf(fused_bf16_to_f32(static_cast<uint16_t>(x.w >> 16)));
                            local_max = fmaxf(local_max,
                                              fmaxf(fmaxf(fmaxf(f0, f1), fmaxf(f2, f3)),
                                                    fmaxf(fmaxf(f4, f5), fmaxf(f6, f7))));
                        }
                        const float w_max = fused_wave_reduce_max_64(local_max);
                        if (lane == 0) s_wave_max_bits[wave] = __float_as_uint(w_max);
                        __syncthreads();
                        float b_fmax = __uint_as_float(s_wave_max_bits[0]);
                        #pragma unroll
                        for (uint32_t w = 1; w < Waves; ++w)
                            b_fmax = fmaxf(b_fmax, __uint_as_float(s_wave_max_bits[w]));
                        b_max = b_fmax;
                    } else {
                        b_max = fused_bf16_to_f32(static_cast<uint16_t>(block_bits));
                    }

                    float scale = fmaxf(b_max, 1.0e-4f) / 448.0f;
                    asm volatile("" : "+v"(scale));
                    const float inv_scale = 1.0f / scale;

                    #pragma unroll
                    for (uint32_t it = 0; it < kMaxCacheIters; ++it) {
                        const uint32_t v_idx = threadIdx.x + it * (Waves * hcu::kWarpSize);
                        if (v_idx < kBf16Vec8Count) {
                            const uint4 x = cached[it];
                            const float f0 = fused_bf16_to_f32(static_cast<uint16_t>(x.x)) * inv_scale;
                            const float f1 = fused_bf16_to_f32(static_cast<uint16_t>(x.x >> 16)) * inv_scale;
                            const float f2 = fused_bf16_to_f32(static_cast<uint16_t>(x.y)) * inv_scale;
                            const float f3 = fused_bf16_to_f32(static_cast<uint16_t>(x.y >> 16)) * inv_scale;
                            const float f4 = fused_bf16_to_f32(static_cast<uint16_t>(x.z)) * inv_scale;
                            const float f5 = fused_bf16_to_f32(static_cast<uint16_t>(x.z >> 16)) * inv_scale;
                            const float f6 = fused_bf16_to_f32(static_cast<uint16_t>(x.w)) * inv_scale;
                            const float f7 = fused_bf16_to_f32(static_cast<uint16_t>(x.w >> 16)) * inv_scale;
                            reinterpret_cast<uint2*>(smem_fp8)[v_idx] = make_uint2(
                                fused_pack4_fp8(f0, f1, f2, f3),
                                fused_pack4_fp8(f4, f5, f6, f7));
                        }
                    }
                    __syncthreads();

                    for (uint32_t s = route_base + wave * fused_cpta;
                         s < topk;
                         s += Waves * fused_cpta) {
                        const uint32_t k = (s + self_rank) % topk;
                        const int64_t ge = s_route_ids[k];
                        if (ge < 0 || ge >= static_cast<int64_t>(total_experts) ||
                            first_route<Problem::kTopK>(s_route_ids, k) != k) continue;
                        const uint32_t dst_rank = static_cast<uint32_t>(ge) / experts_per_rank;
                        const uint32_t local_expert = static_cast<uint32_t>(ge) - dst_rank * experts_per_rank;
                        Vector values[kVecs];
                        #pragma unroll
                        for (uint32_t i = 0; i < kVecs; ++i)
                            values[i] = reinterpret_cast<const Vector*>(smem_fp8)[lane + i * hcu::kWarpSize];
                        push_token_to_peer<Problem::kHidden>(
                            values, scale, self_rank, t, k, local_expert, peer_delta[dst_rank], push, lane);
                    }
                } else {
                    // Runtime-generic path: 2-pass L2-cached BF16 amax + quant to smem_fp8[hidden]
                    // (0 extra VGPR cache array -> safe up to hidden=16384 within <=192 VGPR).
                    const uint32_t bf16_vec8_count = hidden >> 3;
                    uint32_t pk_max = 0u;
                    for (uint32_t v_idx = threadIdx.x; v_idx < bf16_vec8_count; v_idx += Waves * hcu::kWarpSize) {
                        const uint4 x = reinterpret_cast<const uint4*>(row_bf16)[v_idx];
                        pk_max = fused_pk_max_u16(pk_max, x.x & 0x7fff7fffu);
                        pk_max = fused_pk_max_u16(pk_max, x.y & 0x7fff7fffu);
                        pk_max = fused_pk_max_u16(pk_max, x.z & 0x7fff7fffu);
                        pk_max = fused_pk_max_u16(pk_max, x.w & 0x7fff7fffu);
                    }
                    const uint32_t local_bits =
                        fused_pk_max_u16(pk_max, pk_max >> 16) & 0xffffu;
                    const uint32_t w_bits = fused_wave_reduce_max_u32_64(local_bits);
                    if (lane == 0) s_wave_max_bits[wave] = w_bits;
                    __syncthreads();

                    uint32_t block_bits = s_wave_max_bits[0];
                    #pragma unroll
                    for (uint32_t w = 1; w < Waves; ++w)
                        block_bits = block_bits > s_wave_max_bits[w] ? block_bits : s_wave_max_bits[w];
                    float b_max;
                    if (block_bits > 0x7f80u) {
                        __syncthreads();
                        float local_max = 0.0f;
                        for (uint32_t v_idx = threadIdx.x; v_idx < bf16_vec8_count; v_idx += Waves * hcu::kWarpSize) {
                            const uint4 x = reinterpret_cast<const uint4*>(row_bf16)[v_idx];
                            const float f0 = fabsf(fused_bf16_to_f32(static_cast<uint16_t>(x.x)));
                            const float f1 = fabsf(fused_bf16_to_f32(static_cast<uint16_t>(x.x >> 16)));
                            const float f2 = fabsf(fused_bf16_to_f32(static_cast<uint16_t>(x.y)));
                            const float f3 = fabsf(fused_bf16_to_f32(static_cast<uint16_t>(x.y >> 16)));
                            const float f4 = fabsf(fused_bf16_to_f32(static_cast<uint16_t>(x.z)));
                            const float f5 = fabsf(fused_bf16_to_f32(static_cast<uint16_t>(x.z >> 16)));
                            const float f6 = fabsf(fused_bf16_to_f32(static_cast<uint16_t>(x.w)));
                            const float f7 = fabsf(fused_bf16_to_f32(static_cast<uint16_t>(x.w >> 16)));
                            local_max = fmaxf(local_max,
                                              fmaxf(fmaxf(fmaxf(f0, f1), fmaxf(f2, f3)),
                                                    fmaxf(fmaxf(f4, f5), fmaxf(f6, f7))));
                        }
                        const float w_max = fused_wave_reduce_max_64(local_max);
                        if (lane == 0) s_wave_max_bits[wave] = __float_as_uint(w_max);
                        __syncthreads();
                        float b_fmax = __uint_as_float(s_wave_max_bits[0]);
                        #pragma unroll
                        for (uint32_t w = 1; w < Waves; ++w)
                            b_fmax = fmaxf(b_fmax, __uint_as_float(s_wave_max_bits[w]));
                        b_max = b_fmax;
                    } else {
                        b_max = fused_bf16_to_f32(static_cast<uint16_t>(block_bits));
                    }

                    float scale = fmaxf(b_max, 1.0e-4f) / 448.0f;
                    asm volatile("" : "+v"(scale));
                    const float inv_scale = 1.0f / scale;

                    for (uint32_t v_idx = threadIdx.x; v_idx < bf16_vec8_count; v_idx += Waves * hcu::kWarpSize) {
                        const uint4 x = reinterpret_cast<const uint4*>(row_bf16)[v_idx];
                        const float f0 = fused_bf16_to_f32(static_cast<uint16_t>(x.x)) * inv_scale;
                        const float f1 = fused_bf16_to_f32(static_cast<uint16_t>(x.x >> 16)) * inv_scale;
                        const float f2 = fused_bf16_to_f32(static_cast<uint16_t>(x.y)) * inv_scale;
                        const float f3 = fused_bf16_to_f32(static_cast<uint16_t>(x.y >> 16)) * inv_scale;
                        const float f4 = fused_bf16_to_f32(static_cast<uint16_t>(x.z)) * inv_scale;
                        const float f5 = fused_bf16_to_f32(static_cast<uint16_t>(x.z >> 16)) * inv_scale;
                        const float f6 = fused_bf16_to_f32(static_cast<uint16_t>(x.w)) * inv_scale;
                        const float f7 = fused_bf16_to_f32(static_cast<uint16_t>(x.w >> 16)) * inv_scale;
                        reinterpret_cast<uint2*>(smem_fp8)[v_idx] = make_uint2(
                            fused_pack4_fp8(f0, f1, f2, f3),
                            fused_pack4_fp8(f4, f5, f6, f7));
                    }
                    __syncthreads();

                    for (uint32_t s = route_base + wave * fused_cpta;
                         s < topk;
                         s += Waves * fused_cpta) {
                        const uint32_t k = (s + self_rank) % topk;
                        const int64_t ge = s_route_ids[k];
                        if (ge < 0 || ge >= static_cast<int64_t>(total_experts) ||
                            first_route_rt(s_route_ids, k) != k) continue;
                        const uint32_t dst_rank = static_cast<uint32_t>(ge) / experts_per_rank;
                        const uint32_t local_expert = static_cast<uint32_t>(ge) - dst_rank * experts_per_rank;
                        push_token_to_peer_generic(
                            smem_fp8, hidden, scale, self_rank, t, k, local_expert, peer_delta[dst_rank], push, lane);
                    }
                }
                if (t + fused_token_slots < local_tokens) __syncthreads();
            }
        } else if (local_tokens * topk <= total_waves) {
            // Small/medium T: parallelize directly over (token, topk) pairs so all topk
            // destinations of a single token are pushed simultaneously in parallel!
            for (uint32_t job = global_wave; job < local_tokens * topk; job += total_waves) {
                const uint32_t t = job / topk;
                const uint32_t k = job - t * topk;
                const auto* topk_ids = slices.input_topk_idx_buffer.get_data_buffer<int64_t>(t);
                const int64_t ge = topk_ids[k];
                const uint32_t first_k = kGenericShape ? first_route_rt(topk_ids, k) : first_route<Problem::kTopK>(topk_ids, k);
                if (ge < 0 || ge >= static_cast<int64_t>(total_experts) || first_k != k) continue;

                const uint32_t dst_rank = static_cast<uint32_t>(ge) / experts_per_rank;
                const uint32_t local_expert = static_cast<uint32_t>(ge) - dst_rank * experts_per_rank;
                const float scale = (lane == 0)
                    ? *slices.input_sf_buffer.get_data_buffer<float>(t)
                    : 0.0f;
                if constexpr (!kGenericShape) {
                    const auto* input = reinterpret_cast<const Vector*>(
                        slices.input_token_buffer.get_data_buffer(t));
                    Vector values[Problem::kHidden / (16 * hcu::kWarpSize)];
                    #pragma unroll
                    for (uint32_t i = 0; i < Problem::kHidden / (16 * hcu::kWarpSize); ++i)
                        values[i] = input[lane + i * hcu::kWarpSize];
                    push_token_to_peer<Problem::kHidden>(
                        values, scale, self_rank, t, k, local_expert, peer_delta[dst_rank], push, lane);
                } else {
                    const auto* input_u8 = slices.input_token_buffer.get_data_buffer<uint8_t>(t);
                    push_token_to_peer_generic(
                        input_u8, hidden, scale, self_rank, t, k, local_expert, peer_delta[dst_rank], push, lane);
                }
            }
        } else {
            // Large T: load each local token ONCE into registers (specialized) or stream from L2 (generic).
            for (uint32_t t = global_wave; t < local_tokens; t += total_waves) {
                const auto* topk_ids = slices.input_topk_idx_buffer.get_data_buffer<int64_t>(t);
                const float scale = (lane == 0)
                    ? *slices.input_sf_buffer.get_data_buffer<float>(t)
                    : 0.0f;
                if constexpr (!kGenericShape) {
                    const auto* input = reinterpret_cast<const Vector*>(
                        slices.input_token_buffer.get_data_buffer(t));
                    Vector values[Problem::kHidden / (16 * hcu::kWarpSize)];
                    #pragma unroll
                    for (uint32_t i = 0; i < Problem::kHidden / (16 * hcu::kWarpSize); ++i)
                        values[i] = input[lane + i * hcu::kWarpSize];

                    #pragma unroll
                    for (uint32_t s = 0; s < Problem::kTopK; ++s) {
                        const uint32_t k = (s + self_rank) % Problem::kTopK;
                        const int64_t ge = topk_ids[k];
                        if (ge < 0 || ge >= static_cast<int64_t>(total_experts) ||
                            first_route<Problem::kTopK>(topk_ids, k) != k) continue;
                        const uint32_t dst_rank = static_cast<uint32_t>(ge) / experts_per_rank;
                        const uint32_t local_expert = static_cast<uint32_t>(ge) - dst_rank * experts_per_rank;
                        push_token_to_peer<Problem::kHidden>(
                            values, scale, self_rank, t, k, local_expert, peer_delta[dst_rank], push, lane);
                    }
                } else {
                    // Large T generic: pre-claim ordinals for all valid topk destinations using
                    // scratch LDS (0 extra static LDS), precomputing dst_row pointers once, then
                    // read each 1024B input chunk ONCE from L2 and fan out to all destinations.
                    const auto* input_vec = reinterpret_cast<const Vector*>(
                        slices.input_token_buffer.get_data_buffer<uint8_t>(t));
                    auto* s_dst_row_base = reinterpret_cast<uint8_t**>(scratch);
                    uint8_t** wave_dst_row = s_dst_row_base + wave * wfp4a8::kWfp4a8DecodeMaxTopK;
                    uint32_t n_valid = 0u;
                    for (uint32_t s = 0; s < topk; ++s) {
                        const uint32_t k = (s + self_rank) % topk;
                        const int64_t ge = topk_ids[k];
                        if (ge < 0 || ge >= static_cast<int64_t>(total_experts) ||
                            first_route_rt(topk_ids, k) != k) continue;
                        const uint32_t dst_rank = static_cast<uint32_t>(ge) / experts_per_rank;
                        const uint32_t local_expert = static_cast<uint32_t>(ge) - dst_rank * experts_per_rank;
                        const int64_t d_delta = peer_delta[dst_rank];
                        uint32_t ordinal = 0u;
                        if (lane == 0) {
                            auto* dst_exp_cnt = reinterpret_cast<uint32_t*>(
                                reinterpret_cast<uint8_t*>(push.exp_recv_count) + d_delta);
                            ordinal = __hip_atomic_fetch_add(
                                dst_exp_cnt + local_expert, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
                            const uint64_t slot = static_cast<uint64_t>(local_expert) * push.max_recv_per_expert + ordinal;
                            wave_dst_row[n_valid] = push.l1_token_base + d_delta + slot * hidden;
                            auto* dst_sf = reinterpret_cast<float*>(
                                reinterpret_cast<uint8_t*>(push.l1_sf_base) + d_delta);
                            auto* dst_meta = reinterpret_cast<uint64_t*>(
                                reinterpret_cast<uint8_t*>(push.meta_base) + d_delta);
                            __builtin_nontemporal_store(scale, dst_sf + slot);
                            const uint64_t packed =
                                static_cast<uint64_t>(t) |
                                (static_cast<uint64_t>(self_rank) << 32) |
                                (static_cast<uint64_t>(k) << 40);
                            __builtin_nontemporal_store(packed, dst_meta + slot);
                        }
                        ++n_valid;
                    }
                    if (n_valid > 0u) {
                        const uint32_t odd = lane & 1u;
                        const uint32_t chunk16 = ((lane & 1u) << 1) | ((lane >> 1) & 1u);
                        const uint64_t lane_byte_off = static_cast<uint64_t>(lane >> 2) * 64u + chunk16 * 16u;
                        const uint32_t full_chunks = hidden >> 10;
                        for (uint32_t i = 0; i < full_chunks; ++i) {
                            const Vector v = input_vec[lane + i * hcu::kWarpSize];
                            const int32_t send0 = odd ? v[0] : v[2];
                            const int32_t send1 = odd ? v[1] : v[3];
                            const int32_t r0 = __shfl_xor(send0, 1, hcu::kWarpSize);
                            const int32_t r1 = __shfl_xor(send1, 1, hcu::kWarpSize);
                            const Vector out = odd ? Vector{r0, r1, v[2], v[3]}
                                                   : Vector{v[0], v[1], r0, r1};
                            for (uint32_t d = 0; d < n_valid; ++d) {
                                __builtin_nontemporal_store(
                                    out, reinterpret_cast<Vector*>(wave_dst_row[d] + lane_byte_off + i * 1024u));
                            }
                        }
                        const uint32_t rem_bytes = hidden & 1023u;
                        if (rem_bytes != 0u) {
                            const uint32_t rem_lanes = rem_bytes >> 4;
                            const Vector v = (lane < rem_lanes)
                                ? input_vec[lane + full_chunks * hcu::kWarpSize]
                                : Vector{0, 0, 0, 0};
                            const int32_t send0 = odd ? v[0] : v[2];
                            const int32_t send1 = odd ? v[1] : v[3];
                            const int32_t r0 = __shfl_xor(send0, 1, hcu::kWarpSize);
                            const int32_t r1 = __shfl_xor(send1, 1, hcu::kWarpSize);
                            if (lane < rem_lanes) {
                                const Vector out = odd ? Vector{r0, r1, v[2], v[3]}
                                                       : Vector{v[0], v[1], r0, r1};
                                for (uint32_t d = 0; d < n_valid; ++d) {
                                    __builtin_nontemporal_store(
                                        out, reinterpret_cast<Vector*>(wave_dst_row[d] + lane_byte_off + full_chunks * 1024u));
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // 3. Single fused Push-Done barrier (replaces all legacy Phase 0/1/2 barriers)
    const bool did_push = (local_tokens > 0u) &&
        (fused_preprocess
             ? ((block / fused_cpta) < local_tokens && (block / fused_cpta) < fused_token_slots)
             : ((local_tokens * topk <= total_waves) ? (block * Waves < local_tokens * topk)
                                                     : (block * Waves < local_tokens)));
    phase_sync_push_done(grid_sync_0, signal_buffers, self_rank, num_blocks, ranks, epoch_scratch, did_push);

    // Invalidate TCP L1 so every CU observes fresh remote-pushed counts, tokens, scales, and metadata.
    // (The peer stores are nontemporal/system-scope; the acquire/release barrier does not
    // invalidate TCP L1, so this CU-scoped invalidate is required before reading any peer data.)
    asm volatile("buffer_wbinvl1_vol" ::: "memory");

    __shared__ uint32_t s_barrier_epoch;
    // P1.3: read the peer-pushed per-expert counts once in wave 0 and broadcast through LDS
    // instead of issuing (Waves x 64) system-scope atomic loads across all warps.
    __shared__ uint32_t s_exp_count[2][hcu::kWarpSize];
    if (wave == 0u) {
        s_exp_count[0][lane] = lane < experts_per_rank
                                   ? __hip_atomic_load(push.exp_recv_count + lane,
                                                       __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM)
                                   : 0u;
        if (two_slot) {
            s_exp_count[1][lane] = (64u + lane) < experts_per_rank
                                       ? __hip_atomic_load(push.exp_recv_count + 64u + lane,
                                                           __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM)
                                       : 0u;
        }
    }
    if (threadIdx.x == 0) s_barrier_epoch = *epoch_scratch;
    __syncthreads();

    uint32_t exp_count[2]{0, 0};
    exp_count[0] = s_exp_count[0][lane];
    if (two_slot) {
        exp_count[1] = s_exp_count[1][lane];
    }

    uint32_t exp_groups[2]{0, 0};
    uint32_t exp_pool_start[2]{0, 0};
    uint32_t exp_group_start[2]{0, 0};
    exp_groups[0] = hcu::ceil_div_u32(exp_count[0], rows);
    const uint32_t p_inc0 = phase_inclusive_sum(exp_count[0]);
    exp_pool_start[0] = p_inc0 - exp_count[0];
    const uint32_t g_inc0 = phase_inclusive_sum(exp_groups[0]);
    exp_group_start[0] = g_inc0 - exp_groups[0];
    const uint32_t p_total0 = __shfl(p_inc0, hcu::kWarpSize - 1, hcu::kWarpSize);
    const uint32_t slot0_groups = __shfl(g_inc0, hcu::kWarpSize - 1, hcu::kWarpSize);
    uint32_t total_groups = slot0_groups;
    if (two_slot) {
        exp_groups[1] = hcu::ceil_div_u32(exp_count[1], rows);
        const uint32_t p_inc1 = phase_inclusive_sum(exp_count[1]);
        exp_pool_start[1] = p_total0 + p_inc1 - exp_count[1];
        const uint32_t g_inc1 = phase_inclusive_sum(exp_groups[1]);
        exp_group_start[1] = slot0_groups + g_inc1 - exp_groups[1];
        total_groups = slot0_groups + __shfl(g_inc1, hcu::kWarpSize - 1, hcu::kWarpSize);
    }

    // =========================================================================
    // Phase 3 + 4 + 5: Unified barrier-free dynamic L1 -> Quant -> L2 pipeline
    // All num_blocks CTAs participate immediately (no pull/compute partition).
    // =========================================================================
    if (total_groups > 0u) {
        __shared__ uint32_t s_l1_ticket;
        __shared__ uint32_t s_l2_ticket;
        __shared__ uint16_t* peer_row_ptrs[2][rows];
        constexpr uint32_t kQuantGroup = kG1Columns / 2;
        constexpr uint32_t kMaxL2Groups = kGenericShape
            ? (wfp4a8::kWfp4a8DecodeMaxIH / kQuantGroup)
            : (Problem::kIH / kQuantGroup);
        __shared__ float l2_ratios[kMaxL2Groups * rows];

        const uint32_t l1_col_tiles = (2u * intermediate) / kG1Columns;
        const uint32_t l2_col_tiles = hidden / kG2Columns;
        const FastDivU32 l1_col_div = kGenericShape ? make_fast_div_u32(l1_col_tiles) : FastDivU32{1u, 0u, 0u};
        const FastDivU32 l2_col_div = kGenericShape ? make_fast_div_u32(l2_col_tiles) : FastDivU32{1u, 0u, 0u};
        const uint64_t l1_expert_bytes = static_cast<uint64_t>(2u * intermediate) * (hidden >> 1);
        const uint64_t l2_expert_bytes = static_cast<uint64_t>(hidden) * (intermediate >> 1);
        const uint32_t total_l1 = total_groups * l1_col_tiles;
        const uint32_t total_l2 = total_groups * l2_col_tiles;

        // Post-Push Dynamic L1 Split-K=2 gate (BM == 16, L1BN == 512, c<=2 only; zero D2H, 100% HIP Graph safe).
        // split_k_threshold: <0 disables; 0 uses default auto threshold (144); >0 uses explicit cap.
        constexpr bool kTileSupportsSplitK = (rows == 16u && kG1Columns == 512u && Tile::kCTAsPerCU <= 2u);
        const uint32_t eff_splitk_cap = (split_k_threshold < 0)
            ? 0u
            : ((split_k_threshold > 0)
                   ? hcu::constexpr_min(static_cast<uint32_t>(split_k_threshold), kMaxSplitL1Tiles)
                   : 144u);
        const int l1_stages = static_cast<int>(hidden / kStepK);
        // K-loop advances by 2 stages per iteration; keep split midpoint even so both halves are even.
        const int l1_half_stages = (l1_stages >> 2) << 1;
        const bool use_l1_splitk = kTileSupportsSplitK && (l1_half_stages >= 2) &&
                                   (total_l1 > 0u) && (total_l1 <= eff_splitk_cap);
        const uint32_t total_l1_tasks = use_l1_splitk ? (total_l1 * 2u) : total_l1;

        // Stage A: Dynamic L1 GEMM + in-place quantization by last col tile of each group.
        bool first_l1 = true;
        while (true) {
            uint32_t index;
            if (first_l1) {
                index = block;
                first_l1 = false;
            } else {
                if (threadIdx.x == 0)
                    s_l1_ticket = __hip_atomic_fetch_add(l1_ticket_ptr, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                __syncthreads();
                index = s_l1_ticket;
            }
            if (index >= total_l1_tasks) break;

            const uint32_t base_idx = use_l1_splitk ? (index >> 1) : index;
            const uint32_t k_part   = use_l1_splitk ? (index & 1u) : 0u;
            const auto gemm_tile = phase_gemm_tile_group_major<rows, kG1Columns, 2 * Problem::kIH>(
                base_idx, experts_per_rank, push.max_recv_per_expert,
                exp_count, exp_pool_start, exp_group_start, slot0_groups,
                l1_col_div);
            const int st_begin = use_l1_splitk ? (k_part ? l1_half_stages : 0) : 0;
            const int st_end   = use_l1_splitk ? (k_part ? l1_stages : l1_half_stages) : l1_stages;
            float* tile_split_buf = use_l1_splitk
                ? (l1_split_buf + static_cast<uint64_t>(base_idx) * kSplitL1TileFloats)
                : nullptr;
            const bool epilogue_done = wfp4a8_decode_tile<rows, 2 * Problem::kIH, Problem::kHidden, kG1Columns, true, Waves, 1, kQuantGroup>(
                reinterpret_cast<const char*>(push.l1_token_base + static_cast<uint64_t>(gemm_tile.push_row) * hidden),
                push.l1_sf_base + gemm_tile.push_row,
                l1_weights + static_cast<uint64_t>(gemm_tile.expert) * l1_expert_bytes,
                l1_scales + static_cast<uint64_t>(gemm_tile.expert) * (2u * intermediate),
                static_cast<int>(gemm_tile.column),
                static_cast<int>(gemm_tile.valid_rows),
                scratch,
                slices.l2_token_buffer.get_data_buffer<uint8_t>(gemm_tile.compact_row),
                slices.decode_l2_sf_buffer.get_data_buffer<float>(gemm_tile.compact_row),
                nullptr,
                nullptr,
                activation_clamp,
                fast_math,
                st_begin,
                st_end,
                tile_split_buf,
                use_l1_splitk ? (l1_split_cnt + base_idx) : nullptr,
                use_l1_splitk ? (l1_split_ready + base_idx) : nullptr,
                static_cast<int>(2u * intermediate),
                static_cast<int>(hidden));
            if (epilogue_done) {
                __syncthreads();
                __threadfence();
                __syncthreads();
                if (threadIdx.x == 0) {
                    const uint32_t prev = __hip_atomic_fetch_add(
                        l1_done_cnt + gemm_tile.group_id, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
                    if (prev + 1u == l1_col_tiles) {
                        __hip_atomic_store(
                            l2_group_ready + gemm_tile.group_id, 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
                    }
                }
            }
            __syncthreads();
        }
        __syncthreads();

        // Stage B: Dynamic L2 GEMM + Direct PeerStore (immediately enters once L1 tickets drain).
        uint32_t iter = 0;
        bool first_l2 = true;
        while (true) {
            uint32_t index;
            if (first_l2) {
                index = block;
                first_l2 = false;
            } else {
                if (threadIdx.x == 0)
                    s_l2_ticket = __hip_atomic_fetch_add(l2_ticket_ptr, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                __syncthreads();
                index = s_l2_ticket;
            }
            if (index >= total_l2) break;

            const auto gemm_tile = phase_gemm_tile_group_major<rows, kG2Columns, Problem::kHidden>(
                index, experts_per_rank, push.max_recv_per_expert,
                exp_count, exp_pool_start, exp_group_start, slot0_groups,
                l2_col_div);

            // Wave 0 warms the first K128 weight packet only on a pending group.
            uint32_t prefetch_wave = wave;
            asm volatile("" : "+s"(prefetch_wave));
            if (prefetch_wave == 0) {
                const auto* ready_ptr = l2_group_ready + gemm_tile.group_id;
                const uint32_t ready = __builtin_amdgcn_readfirstlane(__hip_atomic_load(
                    ready_ptr, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT));
                if (ready == 0u) {
                    const auto weights = make_buffer_resource(
                        l2_weights + static_cast<uint64_t>(gemm_tile.expert) * l2_expert_bytes,
                        static_cast<uint32_t>(l2_expert_bytes));
                    uint32_t lane_offset = lane * 16;
                    asm volatile("" : "+v"(lane_offset));
                    #pragma unroll
                    for (uint32_t stripe = 0; stripe < 2; ++stripe) {
                        #pragma unroll
                        for (uint32_t n = 0; n < kG2Columns / 32; ++n) {
                            const uint32_t offset =
                                __builtin_amdgcn_readfirstlane(
                                    (stripe * (hidden >> 5) + (gemm_tile.column >> 5) + n) * 1024u);
                            __builtin_amdgcn_raw_buffer_load_lds(
                                weights, (__attribute__((address_space(3))) int*)scratch,
                                16, lane_offset, offset, 0, 0);
                        }
                    }
                    if (threadIdx.x == 0) {
                        uint32_t observed;
                        do {
                            __builtin_amdgcn_s_sleep(1);
                            asm volatile("s_load_dword %0, %1, 0 glc\n\t"
                                         "s_waitcnt lgkmcnt(0)"
                                         : "=s"(observed)
                                         : "s"(ready_ptr) : "memory");
                        } while (observed == 0u);
                        while (__hip_atomic_load(
                                   ready_ptr, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) == 0u)
                            __builtin_amdgcn_s_sleep(1);
                    }
                    wait_global();
                }
            }
            uint16_t** cur_peer_ptrs = peer_row_ptrs[iter & 1u];
            if (threadIdx.x < gemm_tile.valid_rows) {
                const uint64_t packed = push.meta_base[gemm_tile.push_row + threadIdx.x];
                const uint32_t src_tok  = static_cast<uint32_t>(packed & 0xffffffffu);
                const uint32_t src_rank = static_cast<uint32_t>((packed >> 32) & 0xffu);
                const uint32_t topk_k   = static_cast<uint32_t>((packed >> 40) & 0xffu);
                cur_peer_ptrs[threadIdx.x] = reinterpret_cast<uint16_t*>(map_peer(
                    slices.combine_token_buffer.get_data_buffer(src_tok, topk_k),
                    src_rank));
            }
            __syncthreads();
            asm volatile("buffer_wbinvl1_vol" ::: "memory");

            wfp4a8_decode_tile<rows, Problem::kHidden, Problem::kIH, kG2Columns, false, Waves, 1, kQuantGroup>(
                reinterpret_cast<const char*>(slices.l2_token_buffer.get_data_buffer(gemm_tile.compact_row)),
                slices.decode_l2_sf_buffer.get_data_buffer<float>(gemm_tile.compact_row),
                l2_weights + static_cast<uint64_t>(gemm_tile.expert) * l2_expert_bytes,
                l2_scales + static_cast<uint64_t>(gemm_tile.expert) * hidden,
                static_cast<int>(gemm_tile.column),
                static_cast<int>(gemm_tile.valid_rows),
                scratch,
                nullptr,
                nullptr,
                l2_ratios,
                cur_peer_ptrs,
                activation_clamp,
                fast_math,
                0,
                -1,
                nullptr,
                nullptr,
                nullptr,
                static_cast<int>(hidden),
                static_cast<int>(intermediate));
            __syncthreads();
            ++iter;
        }
    }

    // Fused completion barrier: drain peer stores, reset local push_exp_recv_count, rank handshake.
    phase_complete_ranks(
        grid_sync_0, push.exp_recv_count, signal_buffers, self_rank,
        num_blocks, experts_per_rank, ranks, s_barrier_epoch,
        total_groups > 0u);

    // P0.1: Scope contract for reading combine_token_buffer (written by remote ranks via
    // posted nontemporal P2P stores into uncached IPC memory, then published by
    // phase_complete_ranks' system-scope release/acquire rank barrier). Acquire/release
    // atomics do not invalidate TCP L1, and buffer_wbinvl1_vol is CU-scoped, so each CTA
    // must drain its own stores and invalidate L1 before reading the combine buffer;
    // this makes graph replays and repeated launches safe even if this CU cached lines.
    __syncthreads();
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    asm volatile("buffer_wbinvl1_vol" ::: "memory");
    __syncthreads();

    // Phase 6: Weighted BF16 combine across topk experts.
    for (uint32_t job = block * Waves + wave;
         job < local_tokens * combine_chunks;
         job += num_blocks * Waves) {
        const uint32_t token = job / combine_chunks;
        const uint32_t chunk = job - token * combine_chunks;
        const uint32_t elem_idx = (chunk * hcu::kWarpSize + lane) * 8u;
        if constexpr (kGenericShape) {
            if (elem_idx >= hidden) continue;
        }
        const auto* expert_ids = slices.input_topk_idx_buffer.get_data_buffer<int64_t>(token);
        const auto* token_weights = slices.input_topk_weights_buffer.get_data_buffer<float>(token);
        float values[8]{};
        if constexpr (!kGenericShape) {
            float weights[Problem::kTopK];
            #pragma unroll
            for (uint32_t k = 0; k < Problem::kTopK; ++k)
                weights[k] = token_weights[k];
            #pragma unroll
            for (uint32_t k = 0; k < Problem::kTopK; ++k) {
                if (expert_ids[k] < 0 || expert_ids[k] >= static_cast<int64_t>(total_experts))
                    continue;
                const auto* input = reinterpret_cast<const int4*>(
                    slices.combine_token_buffer.get_data_buffer(token, first_route<Problem::kTopK>(expert_ids, k)));
                const int4 packed = input[chunk * hcu::kWarpSize + lane];
                const auto* elements = reinterpret_cast<const hip_bfloat16*>(&packed);
                #pragma unroll
                for (uint32_t c = 0; c < 8; ++c)
                    values[c] += weights[k] * static_cast<float>(elements[c]);
            }
        } else {
            for (uint32_t k = 0; k < topk; ++k) {
                if (expert_ids[k] < 0 || expert_ids[k] >= static_cast<int64_t>(total_experts))
                    continue;
                const float w = token_weights[k];
                const auto* input = reinterpret_cast<const int4*>(
                    slices.combine_token_buffer.get_data_buffer(token, first_route_rt(expert_ids, k)));
                const int4 packed = input[chunk * hcu::kWarpSize + lane];
                const auto* elements = reinterpret_cast<const hip_bfloat16*>(&packed);
                #pragma unroll
                for (uint32_t c = 0; c < 8; ++c)
                    values[c] += w * static_cast<float>(elements[c]);
            }
        }
        int4 result;
        auto* elements = reinterpret_cast<hip_bfloat16*>(&result);
        #pragma unroll
        for (uint32_t c = 0; c < 8; ++c) elements[c] = hip_bfloat16(values[c]);
        reinterpret_cast<int4*>(y + static_cast<uint64_t>(token) * hidden)[chunk * hcu::kWarpSize + lane] = result;
    }
#endif  // defined(__gfx938__)
}

}  // namespace deep_gemm::mega::wfp4a8_decode
