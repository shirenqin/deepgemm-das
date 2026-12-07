#pragma once

// Decode (small-token) phased MegaMoE kernel for HCU gfx938.
//
// Execution model (structurally different from mega_moe_fp8_kernel_unified):
//   * one persistent grid of 3 CTAs/CU, 256 threads (4 waves) per CTA;
//   * whole-grid phase barriers instead of per-pool-block arrival counters;
//   * source-driven dispatch: build a route table with relaxed ordinals, then
//     read each source token ONCE and fan it out to every matching local
//     expert (the unified path pulls the same row once per (token, expert),
//     up to topk times);
//   * L1 epilogue writes BF16, quantization is a standalone phase;
//   * G2 scatters straight to the peer combine rows with packed 16-byte
//     stores (32 lanes/row, two rows per wave);
//   * completion is a single fused barrier (last CTA zeroes the local
//     ordinal counters and performs the cross-rank handshake).
//
// Preconditions enforced by the host launcher:
//   * FP8 or INT8 weights as selected by kIsInt8, with the instantiated shape;
//   * exact <experts_per_rank, ranks> use specialized decode instances; other
//     compatible topologies use the generic <0,0> instance and read topology
//     from launch arguments;
//   * num_max_tokens_per_rank <= DG_MEGA_DECODE_MAX_CAP (default 64);
//   * the L1 ring buffer is OFF (pool_row addressing assumes a full pool);
//   * the symmetric buffer was created with decode = true and the L1
//     weights/scales use the 7D pair32 layout with SEPARATED gate/up halves.

#include "params.h"
#include "buffer_layout.cuh"
#include "comm.cuh"
#include "decode_tile.cuh"
#include "decode_quant.cuh"

namespace deep_gemm::mega::hcu {

__device__ __forceinline__ uint32_t phase_inclusive_sum(uint32_t value) {
    const uint32_t lane = threadIdx.x % kWarpSize;
    #pragma unroll
    for (uint32_t offset = 1; offset < kWarpSize; offset *= 2) {
        const uint32_t prior = __shfl_up(value, offset, kWarpSize);
        if (lane >= offset) value += prior;
    }
    return value;
}

struct PhaseSourceToken {
    uint32_t rank;
    uint32_t token;
};

__device__ __forceinline__ PhaseSourceToken phase_source_token(
    uint32_t index, uint32_t rank_start, uint32_t rank_count, uint32_t num_ranks) {
    const uint32_t lane = threadIdx.x % kWarpSize;
    const uint64_t selected = __ballot(lane < num_ranks && rank_count != 0 &&
                                      index >= rank_start && index < rank_start + rank_count);
    const uint32_t rank = __builtin_amdgcn_readfirstlane(__builtin_ctzll(selected));
    const uint32_t token = __builtin_amdgcn_readfirstlane(index - __shfl(rank_start, rank, kWarpSize));
    return {rank, token};
}

enum class DecodeG1Schedule { Narrow, Wide, WideWithNarrowTail };

template <uint32_t kBlocks>
__device__ __forceinline__ void phase_grid_barrier(uint32_t* counter) {
    __syncthreads();
    __threadfence();
    grid_sync(counter, kBlocks);
    __syncthreads();
}

__device__ __forceinline__ void phase_profile_stamp(uint64_t* profile, uint32_t slot) {
#ifdef DG_MEGA_PROF
    if (profile != nullptr && threadIdx.x == 0)
        profile[blockIdx.x * 32 + slot] = clock64();
#endif
}

__device__ __forceinline__ uint64_t phase_profile_clock(uint64_t* profile) {
#ifdef DG_MEGA_PROF
    if (profile != nullptr && threadIdx.x == 0) return clock64();
#endif
    return 0;
}

__device__ __forceinline__ void phase_profile_value(
    uint64_t* profile, uint32_t slot, uint64_t value) {
#ifdef DG_MEGA_PROF
    if (profile != nullptr && threadIdx.x == 0) profile[blockIdx.x * 32 + slot] = value;
#endif
}

// Every scatter writer executes its system fence before joining this barrier.
// The last CTA observes all arrivals, completes the rank handshake, and
// releases the local epoch once combine is safe.  Safe here (unlike the
// unified path's send_count) because expert_recv_count_sum lives in the
// rank-local workspace: no peer ever reads it.
template <uint32_t kBlocks, typename Workspace>
__device__ __forceinline__ void phase_complete_ranks(
    uint32_t* counter, Workspace& workspace, int** signal_buffers,
    uint32_t rank, uint32_t experts_per_rank, uint32_t num_ranks,
    uint64_t* profile) {
    __shared__ uint32_t arrival;
    __syncthreads();
    __threadfence();
    if (threadIdx.x == 0)
        arrival = __hip_atomic_fetch_add(counter, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
    __syncthreads();
    phase_profile_stamp(profile, 16);
    if ((arrival & 0xffffu) == kBlocks - 1u) {
        phase_profile_value(profile, 18, 1);
        if (threadIdx.x < experts_per_rank)
            *workspace.get_expert_recv_count_sum_ptr(threadIdx.x) = 0;
        __syncthreads();
        phase_profile_stamp(profile, 14);
        rank_barrier(signal_buffers, rank, num_ranks, 3);
        phase_profile_stamp(profile, 15);
        // Only the first wave polls the rank signals. Join all waves before the
        // leader publishes completion to the remaining local CTAs.
        __syncthreads();
        if (threadIdx.x == 0)
            __hip_atomic_fetch_add(counter, 0x10000u - kBlocks,
                                   __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
    } else if (threadIdx.x == 0) {
        const uint32_t epoch = arrival & ~0xffffu;
        while ((__hip_atomic_load(counter, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) & ~0xffffu) == epoch)
            __builtin_amdgcn_s_sleep(1);
    }
    phase_profile_stamp(profile, 17);
    __syncthreads();
}

struct PhaseGemmTile {
    uint32_t expert;
    uint32_t pool_row;
    uint32_t valid_rows;
    uint32_t column;
};

// Per-expert bookkeeping is a single-wavefront model: lane L (of 64) holds
// expert L's data.  experts_per_rank > 64 needs each lane to fold up to
// kExpertsPerLane = ceil(experts_per_rank/64) experts into slots, where slot
// s of lane L represents expert s*64+L (mirrors scheduler.cuh's
// MegaMoEScheduler::kExpertsPerLane).  At kExpertsPerLane == 1 (every
// specialized <=64-expert instance today) every loop below has exactly one
// iteration with s=0, e=lane, so this folds back to the original single-lane
// arithmetic bit-for-bit.
//
// ExpertRowFold scans a per-expert row COUNT (fan-out's padded pool offset,
// quant's raw token offset); ExpertTileFold scans a per-expert GEMM TILE
// count (G1/G2's dispatch).  Both compute a GLOBAL (across every expert, in
// increasing id order) exclusive prefix sum via a running `carry` that is
// folded in before moving to the next slot, so the per-slot ranges partition
// [0, total) with no gaps or overlaps.

template <uint32_t kExpertsPerLane>
struct ExpertRowFold {
    uint32_t count[kExpertsPerLane];        // this lane's raw count in slot s
    uint32_t token_start[kExpertsPerLane];  // global exclusive prefix of count
    uint32_t pool_start[kExpertsPerLane];   // global exclusive prefix of rows-padded count
    uint32_t total_tokens;                  // grand total of count across all experts
};

template <uint32_t kExpertsPerLane, typename CountFn>
__device__ __forceinline__ ExpertRowFold<kExpertsPerLane> decode_expert_row_fold(
    uint32_t experts_per_rank, uint32_t rows, uint32_t lane, CountFn count_of) {
    ExpertRowFold<kExpertsPerLane> f{};
    uint32_t token_carry = 0, pool_carry = 0;
    #pragma unroll
    for (uint32_t s = 0; s < kExpertsPerLane; ++s) {
        const uint32_t e = s * kWarpSize + lane;
        const uint32_t count = (e < experts_per_rank) ? count_of(e) : 0;
        const uint32_t incl = phase_inclusive_sum(count);
        const uint32_t padded = ceil_div_u32(count, rows) * rows;
        const uint32_t p_incl = phase_inclusive_sum(padded);
        f.count[s] = count;
        f.token_start[s] = token_carry + (incl - count);
        f.pool_start[s] = pool_carry + (p_incl - padded);
        token_carry += __shfl(incl, kWarpSize - 1, kWarpSize);
        pool_carry += __shfl(p_incl, kWarpSize - 1, kWarpSize);
    }
    f.total_tokens = token_carry;
    return f;
}

// Lookup by an ALREADY-KNOWN global expert id (fan-out's output_row).
template <uint32_t kExpertsPerLane>
__device__ __forceinline__ uint32_t expert_fold_lookup(
    const uint32_t (&excl)[kExpertsPerLane], uint32_t expert) {
    uint32_t result = 0;
    #pragma unroll
    for (uint32_t s = 0; s < kExpertsPerLane; ++s)
        if (expert / kWarpSize == s)
            result = __shfl(excl[s], expert % kWarpSize, kWarpSize);
    return result;
}

// Search by a flat global row index to find which expert owns it (quant's
// resolve_row); only the resolved pool row is needed, not the expert id.
template <uint32_t kExpertsPerLane>
__device__ __forceinline__ uint32_t decode_resolve_pool_row(
    const ExpertRowFold<kExpertsPerLane>& f, uint32_t experts_per_rank,
    uint32_t lane, uint32_t index) {
    uint32_t result = 0;
    #pragma unroll
    for (uint32_t s = 0; s < kExpertsPerLane; ++s) {
        const uint32_t e = s * kWarpSize + lane;
        const uint64_t selected = __ballot(e < experts_per_rank && f.count[s] != 0 &&
            index >= f.token_start[s] && index < f.token_start[s] + f.count[s]);
        if (selected != 0) {
            const uint32_t owner = __builtin_amdgcn_readfirstlane(__builtin_ctzll(selected));
            result = __shfl(f.pool_start[s], owner, kWarpSize) + index -
                     __shfl(f.token_start[s], owner, kWarpSize);
        }
    }
    return result;
}

template <uint32_t kExpertsPerLane>
struct ExpertTileFold {
    uint32_t count[kExpertsPerLane];
    uint32_t group_start[kExpertsPerLane];  // global exclusive prefix of groups=ceil(count,rows)
    uint32_t tiles[kExpertsPerLane];        // groups * tile_columns for this slot
    uint32_t tile_start[kExpertsPerLane];   // global exclusive prefix of tiles
    uint32_t total_tiles;                   // grand total of tiles across all experts
};

template <uint32_t kExpertsPerLane, typename CountFn>
__device__ __forceinline__ ExpertTileFold<kExpertsPerLane> decode_expert_tile_fold(
    uint32_t experts_per_rank, uint32_t rows, uint32_t tile_columns, uint32_t lane,
    CountFn count_of) {
    ExpertTileFold<kExpertsPerLane> f{};
    uint32_t group_carry = 0, tile_carry = 0;
    #pragma unroll
    for (uint32_t s = 0; s < kExpertsPerLane; ++s) {
        const uint32_t e = s * kWarpSize + lane;
        const uint32_t count = (e < experts_per_rank) ? count_of(e) : 0;
        const uint32_t groups = ceil_div_u32(count, rows);
        const uint32_t g_incl = phase_inclusive_sum(groups);
        const uint32_t tiles = groups * tile_columns;
        const uint32_t t_incl = phase_inclusive_sum(tiles);
        f.count[s] = count;
        f.group_start[s] = group_carry + (g_incl - groups);
        f.tiles[s] = tiles;
        f.tile_start[s] = tile_carry + (t_incl - tiles);
        group_carry += __shfl(g_incl, kWarpSize - 1, kWarpSize);
        tile_carry += __shfl(t_incl, kWarpSize - 1, kWarpSize);
    }
    f.total_tiles = tile_carry;
    return f;
}

template <uint32_t kExpertsPerLane>
__device__ __forceinline__ PhaseGemmTile phase_gemm_tile(
    uint32_t index, const ExpertTileFold<kExpertsPerLane>& f,
    uint32_t experts_per_rank, uint32_t Columns, uint32_t Rows) {
    const uint32_t lane = threadIdx.x % kWarpSize;
    uint32_t expert = 0, column = 0, pool_row = 0, valid_rows = 0;
    #pragma unroll
    for (uint32_t s = 0; s < kExpertsPerLane; ++s) {
        const uint32_t e = s * kWarpSize + lane;
        const uint64_t selected = __ballot(e < experts_per_rank &&
            index >= f.tile_start[s] && index < f.tile_start[s] + f.tiles[s]);
        if (selected != 0) {
            const uint32_t owner = __builtin_amdgcn_readfirstlane(__builtin_ctzll(selected));
            expert = s * kWarpSize + owner;   // global expert id, not the local lane
            const uint32_t expert_count = __shfl(f.count[s], owner, kWarpSize);
            const uint32_t expert_groups = ceil_div_u32(expert_count, Rows);
            const uint32_t local = index - __shfl(f.tile_start[s], owner, kWarpSize);
            column = local / expert_groups;
            const uint32_t m = local - column * expert_groups;
            pool_row = (__shfl(f.group_start[s], owner, kWarpSize) + m) * Rows;
            valid_rows = constexpr_min(Rows, expert_count - m * Rows);
        }
    }
    return {expert, pool_row, valid_rows, column * Columns};
}

// One persistent kernel with whole-grid phase boundaries.  Every CTA runs
// dispatch, G1+SwiGLU, activation quantization, G2+scatter, and the combine.
template <uint32_t kNumTopk, uint32_t kHidden, uint32_t kIntermediateHidden,
          uint32_t kNumExpertsPerRank, uint32_t kNumRanks, uint32_t kBlocks,
          uint32_t kBlockM,
          DecodeG1Schedule kSchedule = DecodeG1Schedule::Narrow,
          bool kPackScatterRows = true, bool kFuseCompletion = true,
          bool kIsInt8 = false>
__global__ __launch_bounds__((kBlockM == 48 ? 8u : 4u) * kWarpSize,
                              kBlockM == 48 ? kDecodeBM48CTAsPerCU : 3u)
void mega_moe_fp8_kernel_decode_phased(
    hip_bfloat16* y, const char* l1_weights, const char* l2_weights,
    const float* l1_scales, const float* l2_scales,
    uint8_t* sym_buffer, uint8_t* local_buffer, int** signal_buffers,
    int rank_idx, int num_experts_per_rank, int num_ranks,
    int num_tokens, int num_max_tokens_per_rank,
    float activation_clamp, bool fast_math, uint64_t* profile) {
#if defined(__gfx938__)
    constexpr uint32_t hidden = kHidden;
    constexpr uint32_t intermediate = kIntermediateHidden;
    // Topology: 0 = runtime fallback, mirroring the unified kernel.  The
    // generic <0,0> decode instance reads experts-per-rank/rank count from
    // the launch arguments; specialized instances keep constant folding.
    const uint32_t experts_per_rank = (kNumExpertsPerRank != 0)
        ? kNumExpertsPerRank : static_cast<uint32_t>(num_experts_per_rank);
    const uint32_t ranks = (kNumRanks != 0)
        ? kNumRanks : static_cast<uint32_t>(num_ranks);
    constexpr uint32_t topk = kNumTopk;
    constexpr uint32_t rows = kBlockM;
    // BM48's A-stage LDS layout needs 48/8=6 waves of 8-row groups minimum,
    // and the G1/G2 tile width (128/256) must divide evenly by
    // waves_per_partition*32 (decode_tile.cuh's `band_columns`) or columns get
    // silently dropped -- 8 waves is the only value satisfying both (6 would
    // make band_columns=192, which truncates g2's 256-wide tile to 1 band of
    // 192 cols, losing the last 64).
    constexpr uint32_t Waves = (rows == 48) ? 8u : 4u;
    static_assert(rows == 16 || rows == 32 || rows == 48);
    // Per-lane expert fold (mirrors scheduler.cuh's MegaMoEScheduler): slot s
    // of lane L represents expert s*64+L.  Specialized instances fold to the
    // exact count (1 for every <=64-expert topology shipped today); the
    // generic <0,0> fallback caps at kMaxExpertsPerLane, i.e. up to
    // kMaxExpertsPerRank experts/rank.
    constexpr uint32_t kExpertsPerLane =
        (kNumExpertsPerRank != 0)
            ? (kNumExpertsPerRank + kWarpSize - 1) / kWarpSize
            : static_cast<uint32_t>(kMaxExpertsPerLane);
    static_assert(kNumExpertsPerRank == 0 || kNumExpertsPerRank <= kMaxExpertsPerRank,
                  "decode specialized instance exceeds kMaxExpertsPerRank");
    // BM48's dynamic scratch (BM*256*sizeof(bf16) = 24 KB) would need 72 KB
    // across 3 resident CTAs/CU -- over the 64 KB/CU LDS budget that BM16/32
    // fit inside at 3 CTAs/CU.  See kDecodeBM48CTAsPerCU (params.h) for why
    // BM48 runs fewer CTAs/CU; this must track the host launch macro's grid
    // size and occupancy check exactly, or the persistent-grid phase barriers
    // (phase_grid_barrier) deadlock against CTAs that never get scheduled.
    constexpr uint32_t CTAsPerCU = (rows == 48) ? kDecodeBM48CTAsPerCU : 3u;
    // The decode path owns a dedicated single-scale L2 activation buffer, so
    // the group-wise l2_sf_layout used by the unified kernels is untouched.
    constexpr uint32_t kSfStride = 1;
    // Step5 ih=1536 is a multiple of kWarpSize*8; V4.1 ih=2304 is only a
    // multiple of 32*8.  Use the narrower 32-lane half for the latter.
    constexpr uint32_t kQuantLanes =
        (intermediate % (kWarpSize * 8u) == 0) ? kWarpSize : 32u;
    static_assert(intermediate % (kQuantLanes * 8u) == 0);
    static_assert(kBlocks % CTAsPerCU == 0 && kBlocks <= 65535);
    constexpr uint32_t g1_columns = kSchedule == DecodeG1Schedule::Narrow ? 128 : 256;
    constexpr uint32_t g2_columns = 256;
    // The combine loop handles 8 BF16 values per lane per int4 chunk.  Step5
    // hidden=4096 gave 8 chunks; V4.1 hidden=5120 needs 10.
    constexpr uint32_t combine_chunks = hidden / (8 * kWarpSize);
    static_assert(hidden % (8 * kWarpSize) == 0);
    const uint32_t lane = threadIdx.x % kWarpSize;
    const uint32_t wave = threadIdx.x / kWarpSize;
    const uint32_t block = blockIdx.x;
    using Workspace = HCUMegaMoeWorkspace<kNumExpertsPerRank, kNumRanks>;
    auto* ipc_workspace = get_workspace_base(sym_buffer, ranks);
    __shared__ __align__(16) uint8_t workspace_storage[sizeof(Workspace)];
    __shared__ __align__(16) uint8_t slices_storage[sizeof(BufferSlices)];
    __shared__ uint32_t source_counts[kWarpSize];
    __shared__ int64_t peer_delta[kWarpSize];
    // Same declaration form as the unified kernel's dynamic shared buffer
    // (function-local extern: resolves to this kernel's dynamic smem base).
    extern __shared__ __align__(1024) uint8_t smem_buffer[];
    auto* scratch = reinterpret_cast<hip_bfloat16*>(smem_buffer);
    auto& workspace = *reinterpret_cast<Workspace*>(workspace_storage);
    auto& slices = *reinterpret_cast<BufferSlices*>(slices_storage);
    if (threadIdx.x == 0) {
        new (&workspace) Workspace(ipc_workspace, local_buffer, ranks, ranks * experts_per_rank,
                                   num_max_tokens_per_rank, topk, kBlocks / CTAsPerCU, false);
        slices = slice_sym_buffers(ipc_workspace, local_buffer, ranks, ranks * experts_per_rank,
                                   num_max_tokens_per_rank, topk, hidden, intermediate,
                                   kBlocks / CTAsPerCU, false, true);
    }
    __syncthreads();
    auto map_peer = [&](void* pointer, uint32_t rank) {
        return static_cast<uint8_t*>(pointer) + peer_delta[rank];
    };
    // Dedicated decode-only scratch.  For <=8 ranks the offsets are the
    // historical [0,64) counts / [64,128) deltas / [128,..) routes; generic
    // rank counts size the count/delta regions from the runtime rank count.
    const uint64_t route_count_bytes = ranks <= 8
        ? 64u : align_u64(static_cast<uint64_t>(ranks) * sizeof(uint32_t), 16);
    auto* source_count_cache = slices.decode_route_buffer.get_data_buffer<uint32_t>(0);
    auto* peer_delta_cache = reinterpret_cast<int64_t*>(
        reinterpret_cast<uint8_t*>(source_count_cache) + route_count_bytes);
    auto* routes = reinterpret_cast<uint64_t*>(reinterpret_cast<uint8_t*>(peer_delta_cache) +
                                              align_u64(static_cast<uint64_t>(ranks) * sizeof(int64_t), 16));
    phase_profile_stamp(profile, 0);
    if (block == 0) {
        if (threadIdx.x < experts_per_rank)
            *workspace.get_expert_recv_count_sum_ptr(threadIdx.x) = 0;
        if (threadIdx.x == 0)
            *get_runtime_num_tokens_ptr(sym_buffer, ranks) = num_tokens;
        __syncthreads();
        rank_barrier(signal_buffers, rank_idx, ranks, 1);
        if (threadIdx.x < ranks) {
            auto** peers = get_peer_buffer_ptrs(sym_buffer);
            auto* peer = peers[threadIdx.x];
            source_count_cache[threadIdx.x] = *get_runtime_num_tokens_ptr(peer, ranks);
            peer_delta_cache[threadIdx.x] = reinterpret_cast<intptr_t>(peer) -
                                           reinterpret_cast<intptr_t>(peers[rank_idx]);
        }
    }
    phase_grid_barrier<kBlocks>(workspace.template get_grid_sync_count_ptr<0>());
    if (threadIdx.x < ranks) {
        source_counts[threadIdx.x] = source_count_cache[threadIdx.x];
        peer_delta[threadIdx.x] = peer_delta_cache[threadIdx.x];
    }
    __syncthreads();
    const uint32_t source_count = lane < ranks ? source_counts[lane] : 0;
    const uint32_t source_inclusive = phase_inclusive_sum(source_count);
    const uint32_t source_start = source_inclusive - source_count;
    const uint32_t total_source_tokens = __shfl(source_inclusive, kWarpSize - 1, kWarpSize);

    // Reserve compact expert rows. The route table only holds each source
    // token's local expert and ordinal, so no per-source expert histograms,
    // arrival counters or ready queues are produced.
    for (uint32_t index = block + wave * kBlocks; index < total_source_tokens; index += kBlocks * Waves) {
        const auto source = phase_source_token(index, source_start, source_count, ranks);
        const uint64_t route_base =
            (static_cast<uint64_t>(source.rank) * num_max_tokens_per_rank + source.token) * topk;
        if (lane < topk) {
            auto* source_ids = reinterpret_cast<const int64_t*>(map_peer(
                slices.input_topk_idx_buffer.get_data_buffer(source.token), source.rank));
            const int64_t expert = source_ids[lane] - static_cast<int64_t>(rank_idx) * experts_per_rank;
            uint64_t descriptor = UINT64_MAX;
            if (expert >= 0 && expert < experts_per_rank) {
                auto* count = reinterpret_cast<uint32_t*>(workspace.get_expert_recv_count_sum_ptr(expert));
                const uint32_t ordinal = __hip_atomic_fetch_add(count, 1u,
                    __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                descriptor = (static_cast<uint64_t>(expert) << 32) | ordinal;
            }
            routes[route_base + lane] = descriptor;
        }
    }
    phase_grid_barrier<kBlocks>(workspace.template get_grid_sync_count_ptr<0>());
    phase_profile_stamp(profile, 1);

    // Read a token once for this destination rank, then fan it out to all
    // matching local experts. Source metadata follows the compact row.
    {
        const auto fan_out_fold = decode_expert_row_fold<kExpertsPerLane>(
            experts_per_rank, rows, lane,
            [&](uint32_t e) {
                return static_cast<uint32_t>(*workspace.get_expert_recv_count_sum_ptr(e));
            });
        using Vector = int32_t __attribute__((vector_size(16)));
        for (uint32_t index = block + wave * kBlocks; index < total_source_tokens; index += kBlocks * Waves) {
            const auto source = phase_source_token(index, source_start, source_count, ranks);
            const uint64_t route_base =
                (static_cast<uint64_t>(source.rank) * num_max_tokens_per_rank + source.token) * topk;
            const uint64_t destination_route = lane < topk ? routes[route_base + lane] : UINT64_MAX;
            const bool has_local_expert = __ballot(lane < topk && destination_route != UINT64_MAX) != 0;
            if (!has_local_expert) continue;
            const auto* input = reinterpret_cast<const Vector*>(map_peer(
                slices.input_token_buffer.get_data_buffer(source.token), source.rank));
            const auto* input_scale = reinterpret_cast<const float*>(map_peer(
                slices.input_sf_buffer.get_data_buffer(source.token), source.rank));
            Vector values[hidden / (16 * kWarpSize)];
            float scale = 0.0f;
            if (lane == 0) scale = __builtin_nontemporal_load(input_scale);
            #pragma unroll
            for (uint32_t i = 0; i < hidden / (16 * kWarpSize); ++i)
                values[i] = __builtin_nontemporal_load(input + lane + i * kWarpSize);
            #pragma unroll
            for (uint32_t k = 0; k < topk; ++k) {
                const uint32_t lower = __shfl(static_cast<uint32_t>(destination_route), k, kWarpSize);
                const uint32_t upper = __shfl(static_cast<uint32_t>(destination_route >> 32), k, kWarpSize);
                const uint64_t destination = (static_cast<uint64_t>(upper) << 32) | lower;
                if (destination == UINT64_MAX) continue;
                const uint32_t expert = destination >> 32;
                const uint32_t ordinal = static_cast<uint32_t>(destination);
                const uint32_t output_row =
                    expert_fold_lookup<kExpertsPerLane>(fan_out_fold.pool_start, expert) + ordinal;
                auto* output = reinterpret_cast<Vector*>(slices.l1_token_buffer.get_data_buffer(output_row));
                #pragma unroll
                for (uint32_t i = 0; i < hidden / (16 * kWarpSize); ++i)
                    __builtin_nontemporal_store(values[i], output + lane + i * kWarpSize);
                if (lane == 0) {
                    *slices.l1_sf_buffer.get_data_buffer<float>(output_row) = scale;
                    auto* metadata = workspace.get_token_src_metadata_ptr(output_row);
                    metadata->rank_idx = source.rank;
                    metadata->token_idx = source.token;
                    metadata->topk_idx = k;
                }
            }
        }
    }
    phase_grid_barrier<kBlocks>(workspace.template get_grid_sync_count_ptr<0>());
    phase_profile_stamp(profile, 2);

    const uint64_t g1_begin = phase_profile_clock(profile);
    {
        const auto g1_fold = decode_expert_tile_fold<kExpertsPerLane>(
            experts_per_rank, rows, 2 * intermediate / g1_columns, lane,
            [&](uint32_t e) {
                return static_cast<uint32_t>(*workspace.get_expert_recv_count_sum_ptr(e));
            });
        const uint32_t total = g1_fold.total_tiles;
        auto run_tile = [&](auto columns_tag, const PhaseGemmTile& tile, uint32_t column) {
            constexpr uint32_t columns = decltype(columns_tag)::value;
            decode_pair32::tile<2 * intermediate, hidden, columns, true, false, Waves,
                                false, false, false, kSfStride, rows, kIsInt8>(
                    reinterpret_cast<const char*>(slices.l1_token_buffer.get_data_buffer(tile.pool_row)),
                    slices.l1_sf_buffer.get_data_buffer<float>(tile.pool_row),
                    l1_weights + static_cast<uint64_t>(tile.expert) * 2 * intermediate * hidden,
                    l1_scales + tile.expert * 2 * intermediate,
                    column, tile.valid_rows, scratch,
                    slices.decode_l1_activation_buffer.get_data_buffer<uint16_t>(tile.pool_row),
                    nullptr, activation_clamp, fast_math);
            // Narrow tiles exchange gate/up through LDS. Wide tiles pair
            // gate and up inside each wave's registers.
            if constexpr (columns < 2 * Waves * 32) __syncthreads();
        };
        const uint32_t remaining = total % kBlocks;
        const uint32_t wide_tasks = kSchedule == DecodeG1Schedule::WideWithNarrowTail && remaining <= kBlocks / 2
            ? total - remaining : total;
        for (uint32_t index = block; index < wide_tasks; index += kBlocks) {
            const auto gemm_tile = phase_gemm_tile<kExpertsPerLane>(
                index, g1_fold, experts_per_rank, g1_columns, rows);
            run_tile(std::integral_constant<uint32_t, g1_columns>{}, gemm_tile, gemm_tile.column);
        }
        if constexpr (kSchedule == DecodeG1Schedule::WideWithNarrowTail) {
            if (block < 2 * (total - wide_tasks)) {
                const auto gemm_tile = phase_gemm_tile<kExpertsPerLane>(
                    wide_tasks + block / 2, g1_fold, experts_per_rank, g1_columns, rows);
                constexpr uint32_t tail_columns = g1_columns / 2;
                run_tile(std::integral_constant<uint32_t, tail_columns>{}, gemm_tile,
                         gemm_tile.column + block % 2 * tail_columns);
            }
        }
    }
    const uint64_t g1_finish = phase_profile_clock(profile);
    phase_profile_value(profile, 8, g1_finish - g1_begin);
    phase_grid_barrier<kBlocks>(workspace.template get_grid_sync_count_ptr<0>());
    phase_profile_value(profile, 9, phase_profile_clock(profile) - g1_finish);
    phase_profile_stamp(profile, 3);

    {
        const auto quant_fold = decode_expert_row_fold<kExpertsPerLane>(
            experts_per_rank, rows, lane,
            [&](uint32_t e) {
                return static_cast<uint32_t>(*workspace.get_expert_recv_count_sum_ptr(e));
            });
        const uint32_t total = quant_fold.total_tokens;
        // One quant unit is kQuantLanes lanes.  A 64-lane wave carries one unit
        // for Step5 (ih % 512 == 0) and two for V4.1 (ih % 512 != 0), so the
        // loop must stride by units, not waves.  Gating on `wave` here would
        // drop the pool rows assigned to waves 1/2/3 once total > kBlocks.
        constexpr uint32_t kQuantRowsPerWave = kWarpSize / kQuantLanes;
        const uint32_t quant_half = lane / kQuantLanes;
        auto resolve_row = [&](uint32_t index) {
            return decode_resolve_pool_row<kExpertsPerLane>(quant_fold, experts_per_rank, lane, index);
        };
        for (uint32_t base = (block + wave * kBlocks) * kQuantRowsPerWave;
             base < total; base += kBlocks * Waves * kQuantRowsPerWave) {
            uint32_t my_row = 0;
            bool active = false;
            #pragma unroll
            for (uint32_t h = 0; h < kQuantRowsPerWave; ++h) {
                const uint32_t index = base + h;
                if (index >= total) break;             // wave-uniform
                const uint32_t resolved = resolve_row(index);   // wave-wide ballot
                if (h == quant_half) { my_row = resolved; active = true; }
            }
            if (!active) continue;                     // 32-lane half granularity
            decode_pair32::quantize_decode_l1_rows<intermediate, 1, 3, kSfStride, kQuantLanes, kIsInt8>(
                slices.decode_l1_activation_buffer.get_data_buffer<uint16_t>(my_row),
                slices.l2_token_buffer.get_data_buffer<uint8_t>(my_row),
                slices.decode_l2_sf_buffer.get_data_buffer<float>(my_row), 1, 0);
        }
    }
    phase_grid_barrier<kBlocks>(workspace.template get_grid_sync_count_ptr<0>());
    phase_profile_stamp(profile, 4);

    {
        const auto g2_fold = decode_expert_tile_fold<kExpertsPerLane>(
            experts_per_rank, rows, hidden / g2_columns, lane,
            [&](uint32_t e) {
                return static_cast<uint32_t>(*workspace.get_expert_recv_count_sum_ptr(e));
            });
        const uint32_t total = g2_fold.total_tiles;
        uint64_t compute_ticks = 0, scatter_ticks = 0;
        for (uint32_t index = block; index < total; index += kBlocks) {
            const auto gemm_tile = phase_gemm_tile<kExpertsPerLane>(
                index, g2_fold, experts_per_rank, g2_columns, rows);
            const uint64_t compute_begin = phase_profile_clock(profile);
            constexpr uint32_t math_waves = g2_columns / 32 < Waves ? g2_columns / 32 : Waves;
            decode_pair32::tile<hidden, intermediate, g2_columns, false, false, math_waves,
                                false, false, false, kSfStride, rows, kIsInt8>(
                reinterpret_cast<const char*>(slices.l2_token_buffer.get_data_buffer(gemm_tile.pool_row)),
                slices.decode_l2_sf_buffer.get_data_buffer<float>(gemm_tile.pool_row),
                l2_weights + static_cast<uint64_t>(gemm_tile.expert) * hidden * intermediate,
                l2_scales + gemm_tile.expert * hidden, gemm_tile.column, gemm_tile.valid_rows,
                scratch, nullptr, nullptr, activation_clamp, fast_math);
            __syncthreads();
            const uint64_t scatter_begin = phase_profile_clock(profile);
            compute_ticks += scatter_begin - compute_begin;
            constexpr uint32_t row_lanes = g2_columns / 8;
            constexpr uint32_t rows_per_wave = kPackScatterRows ? kWarpSize / row_lanes : 1;
            const uint32_t writer_lane = kPackScatterRows ? lane % row_lanes : lane;
            const uint32_t first_row = wave * rows_per_wave + (kPackScatterRows ? lane / row_lanes : 0);
            for (uint32_t row = first_row; row < gemm_tile.valid_rows; row += Waves * rows_per_wave) {
                const auto metadata = *workspace.get_token_src_metadata_ptr(gemm_tile.pool_row + row);
                const auto* input = reinterpret_cast<const int4*>(scratch + row * g2_columns);
                auto* output = reinterpret_cast<int4*>(map_peer(
                    slices.combine_token_buffer.get_data_buffer(metadata.token_idx, metadata.topk_idx),
                    metadata.rank_idx));
                if (writer_lane < row_lanes)
                    output[gemm_tile.column / 8 + writer_lane] = input[writer_lane];
            }
            __syncthreads();
            scatter_ticks += phase_profile_clock(profile) - scatter_begin;
        }
        phase_profile_value(profile, 10, compute_ticks);
        phase_profile_value(profile, 11, scatter_ticks);
    }
    // Each scatter writer drains its own peer stores before joining the
    // agent-scope completion barrier. The selected CTA publishes rank completion.
    phase_profile_stamp(profile, 12);
    __threadfence_system();
    phase_profile_stamp(profile, 13);
    if constexpr (kFuseCompletion) {
        phase_complete_ranks<kBlocks>(
            workspace.template get_grid_sync_count_ptr<0>(), workspace, signal_buffers,
            rank_idx, experts_per_rank, ranks, profile);
        phase_profile_stamp(profile, 5);
    } else {
        phase_grid_barrier<kBlocks>(workspace.template get_grid_sync_count_ptr<0>());
        phase_profile_stamp(profile, 5);
        if (block == 0) {
            if (threadIdx.x < experts_per_rank)
                *workspace.get_expert_recv_count_sum_ptr(threadIdx.x) = 0;
            __syncthreads();
            phase_profile_stamp(profile, 14);
            rank_barrier(signal_buffers, rank_idx, ranks, 3);
            phase_profile_stamp(profile, 15);
        }
        phase_grid_barrier<kBlocks>(workspace.template get_grid_sync_count_ptr<0>());
    }
    phase_profile_stamp(profile, 6);

    // Weighted BF16 combine; the chunk count follows the instantiated hidden.
    for (uint32_t job = block * Waves + wave;
         job < static_cast<uint32_t>(num_tokens) * combine_chunks;
         job += kBlocks * Waves) {
        const uint32_t token = job / combine_chunks;
        const uint32_t chunk = job % combine_chunks;
        const uint32_t elem = chunk * kWarpSize + lane;
        // A negative top-k id means the token was never dispatched to that slot,
        // so combine_token_buffer[token][k] still holds bytes from an earlier
        // launch (or is uninitialized): the slot must contribute nothing, and
        // its bytes must not even reach an FMA because a stale NaN would
        // survive the zero weight. One warp-uniform pass builds the validity
        // mask that both the early-out and the selects below reuse.
        const int64_t* topk_idx =
            slices.input_topk_idx_buffer.get_data_buffer<int64_t>(token);
        uint32_t valid_mask = 0u;
        #pragma unroll
        for (uint32_t k = 0; k < topk; ++k)
            valid_mask |= static_cast<uint32_t>(topk_idx[k] >= 0) << k;
        float values[8]{};
        // Fully unrouted token (the common case for graph-padded batches): the
        // weighted sum is exactly zero, so store zeros without issuing a load.
        if (valid_mask != 0u) {
            // Unrouted slots take weight 0 and borrow the lowest routed slot's
            // row, which is guaranteed to hold real finite data. Keeping the
            // slot count fixed lets all topk loads issue back-to-back instead of
            // serializing behind per-slot branches. ctz is a single scalar op,
            // replacing the serial first-valid search.
            const float* weights =
                slices.input_topk_weights_buffer.get_data_buffer<float>(token);
            const auto* fallback_row = reinterpret_cast<const int4*>(
                slices.combine_token_buffer.get_data_buffer(
                    token, __builtin_ctz(valid_mask)));
            #pragma unroll
            for (uint32_t k = 0; k < topk; ++k) {
                const bool is_valid = ((valid_mask >> k) & 1u) != 0u;
                const float weight = is_valid ? weights[k] : 0.0f;
                const auto* row = is_valid
                    ? reinterpret_cast<const int4*>(
                          slices.combine_token_buffer.get_data_buffer(token, k))
                    : fallback_row;
                const int4 packed = row[elem];
                const auto* elements = reinterpret_cast<const hip_bfloat16*>(&packed);
                #pragma unroll
                for (uint32_t c = 0; c < 8; ++c)
                    values[c] += weight * static_cast<float>(elements[c]);
            }
        }
        int4 result;
        auto* elements = reinterpret_cast<hip_bfloat16*>(&result);
        #pragma unroll
        for (uint32_t c = 0; c < 8; ++c) elements[c] = hip_bfloat16(values[c]);
        reinterpret_cast<int4*>(y + token * hidden)[elem] = result;
    }
    phase_profile_stamp(profile, 7);
#endif
}

} // namespace deep_gemm::mega::hcu
