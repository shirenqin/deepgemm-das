#pragma once

// Dual-arch INT4/INT8 decode: dispatch, Q256 ticket pipeline, peer store, combine.
#include "../buffer_layout.cuh"
#include "../comm.cuh"
#include "../params.h"
#include "core/mega_moe_contract.h"
#include "core/mega_moe_pdl.cuh"
#include "decode_tile_w4a8.cuh"

namespace deep_gemm::mega::w4a8_decode {

#if defined(__gfx936__) || defined(__gfx938__)
__device__ __forceinline__ uint32_t phase_inclusive_sum(uint32_t value) {
    const uint32_t lane = threadIdx.x % hcu::kWarpSize;
#pragma unroll
    for (uint32_t offset = 1; offset < hcu::kWarpSize; offset *= 2) {
        const uint32_t prior = __shfl_up(value, offset, hcu::kWarpSize);
        if (lane >= offset)
            value += prior;
    }
    return value;
}

struct PhaseSourceToken {
    uint32_t rank;
    uint32_t token;
};

__device__ __forceinline__ PhaseSourceToken phase_source_token(uint32_t index, uint32_t rank_start,
                                                               uint32_t rank_count, uint32_t ranks) {
    const uint32_t lane = threadIdx.x % hcu::kWarpSize;
    const uint64_t selected =
        __ballot(lane < ranks && rank_count != 0 && index >= rank_start && index < rank_start + rank_count);
    const uint32_t rank = __builtin_amdgcn_readfirstlane(__builtin_ctzll(selected));
    const uint32_t token = __builtin_amdgcn_readfirstlane(index - __shfl(rank_start, rank, hcu::kWarpSize));
    return {rank, token};
}

__device__ __forceinline__ void phase_grid_barrier(uint32_t *counter, uint32_t num_blocks) {
    // Each stage passes its own gridDim.x. grid_sync atomically clears the low
    // arrival bits when advancing the epoch, so the next stage can change grids.
    __syncthreads();
    __threadfence();
    hcu::grid_sync(counter, static_cast<int>(num_blocks));
    __syncthreads();
    invalidate_l1();
}

template <typename Workspace>
__device__ __forceinline__ void phase_complete_ranks(uint32_t *counter, Workspace &workspace,
                                                     int **signal_buffers, uint32_t rank, uint32_t num_blocks,
                                                     uint32_t experts_per_rank, uint32_t ranks) {
    __shared__ uint32_t arrival;
    __syncthreads();
    __threadfence();
    if (threadIdx.x == 0)
        arrival = __hip_atomic_fetch_add(counter, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
    __syncthreads();
    if ((arrival & 0xffffu) == num_blocks - 1u) {
        for (uint32_t e = threadIdx.x; e < experts_per_rank; e += blockDim.x)
            *workspace.get_expert_recv_count_sum_ptr(e) = 0;
        __syncthreads();
        hcu::rank_barrier(signal_buffers, static_cast<int>(rank), static_cast<int>(ranks), 3);
        __syncthreads();
        if (threadIdx.x == 0)
            __hip_atomic_fetch_add(counter, 0x10000u - num_blocks, __ATOMIC_RELEASE,
                                   __HIP_MEMORY_SCOPE_AGENT);
    } else if (threadIdx.x == 0) {
        const uint32_t epoch = arrival & ~0xffffu;
        while ((__hip_atomic_load(counter, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) & ~0xffffu) == epoch)
            __builtin_amdgcn_s_sleep(1);
    }
    __syncthreads();
}

struct PhaseGemmTile {
    uint32_t expert;
    uint32_t pool_row;
    uint32_t valid_rows;
    uint32_t column;
    uint32_t group_id;
};

// Group-major multi-slot (up to 128 local experts = 2 wave64 slots) tile lookup.
// Ticket space is ordered by group_id = index / tile_columns, col_tile = index % tile_columns,
// so all column tiles of a group finish together and immediately unlock in-place quantization & L2.
template <uint32_t Rows, uint32_t Columns, uint32_t Width>
__device__ __forceinline__ PhaseGemmTile phase_gemm_tile_group_major(
    uint32_t index, uint32_t experts_per_rank, const uint32_t (&count)[2], const uint32_t (&pool_start)[2],
    const uint32_t (&group_start)[2], uint32_t slot0_groups) {
    constexpr uint32_t tile_columns = Width / Columns;
    const uint32_t lane = threadIdx.x % hcu::kWarpSize;
    const uint32_t group_id = index / tile_columns;
    const uint32_t col_tile = index - group_id * tile_columns;
    uint32_t expert = 0;
    uint32_t expert_count = 0;
    uint32_t expert_pool_start = 0;
    uint32_t expert_group_start = 0;
    if (experts_per_rank <= 64u) {
        const uint32_t groups = hcu::ceil_div_u32(count[0], Rows);
        const uint64_t selected = __ballot(lane < experts_per_rank && group_id >= group_start[0] &&
                                           group_id < group_start[0] + groups);
        expert = __builtin_amdgcn_readfirstlane(__builtin_ctzll(selected));
        expert_count = __shfl(count[0], expert, hcu::kWarpSize);
        expert_pool_start = __shfl(pool_start[0], expert, hcu::kWarpSize);
        expert_group_start = __shfl(group_start[0], expert, hcu::kWarpSize);
    } else {
        if (group_id < slot0_groups) {
            const uint32_t groups = hcu::ceil_div_u32(count[0], Rows);
            const uint64_t selected =
                __ballot(group_id >= group_start[0] && group_id < group_start[0] + groups);
            expert = __builtin_amdgcn_readfirstlane(__builtin_ctzll(selected));
            expert_count = __shfl(count[0], expert, hcu::kWarpSize);
            expert_pool_start = __shfl(pool_start[0], expert, hcu::kWarpSize);
            expert_group_start = __shfl(group_start[0], expert, hcu::kWarpSize);
        } else {
            const uint32_t groups = hcu::ceil_div_u32(count[1], Rows);
            const uint64_t selected =
                __ballot((64u + lane) < experts_per_rank && group_id >= group_start[1] &&
                         group_id < group_start[1] + groups);
            const uint32_t sub = __builtin_amdgcn_readfirstlane(__builtin_ctzll(selected));
            expert = 64u + sub;
            expert_count = __shfl(count[1], sub, hcu::kWarpSize);
            expert_pool_start = __shfl(pool_start[1], sub, hcu::kWarpSize);
            expert_group_start = __shfl(group_start[1], sub, hcu::kWarpSize);
        }
    }
    const uint32_t m = group_id - expert_group_start;
    return {expert, expert_pool_start + m * Rows, hcu::constexpr_min(Rows, expert_count - m * Rows),
            col_tile * Columns, group_id};
}

// One Q256 group per row, 32 lanes holding eight FP32 channels each.
#pragma float_control(precise, on, push)
__device__ __forceinline__ void quantize_q256(const float *input, int8_t *output, float *scale_out) {
    const uint32_t lane = threadIdx.x & 31u;
    F32x4 v0 = *reinterpret_cast<const F32x4 *>(input + lane * 8);
    F32x4 v1 = *reinterpret_cast<const F32x4 *>(input + lane * 8 + 4);
    float amax = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        amax = fmaxf(amax, fabsf(v0[j]));
        amax = fmaxf(amax, fabsf(v1[j]));
    }
#pragma unroll
    for (int mask = 16; mask; mask >>= 1)
        amax = fmaxf(amax, __shfl_xor(amax, mask, 32));
    const float scale = fmaxf(amax, 1.0e-10f) / 127.0f;
    if (lane == 0)
        *scale_out = scale;
    reinterpret_cast<uint2 *>(output)[lane] = make_uint2(pack_i8x4(v0, scale), pack_i8x4(v1, scale));
}
#pragma float_control(pop)
#endif

template <typename Problem, typename Tile, int Stage>
__device__ __forceinline__ void
w4a8_decode_body(hip_bfloat16 *y, const uint8_t *l1_weights, const uint8_t *l2_weights,
                 const float *l1_scales, const float *l2_scales, uint8_t *sym_buffer, uint8_t *local_buffer,
                 int **signal_buffers, int rank_idx, int num_experts_per_rank, int num_ranks, int num_tokens,
                 int num_max_tokens_per_rank, float activation_clamp, bool fast_math,
                 uint32_t physical_cus = 0, uint32_t preproc_wait_tokens = 0) {
#if defined(__gfx936__) || defined(__gfx938__)
    // Decode always follows the FP32 expf/division numerical contract.
    (void)fast_math;
    static_assert(std::is_base_of_v<TileSpecTag, Tile>, "Tile must derive from BaseGemmTileSpec");
    static_assert((Tile::kBM == 16 || Tile::kBM == 32 || Tile::kBM == 48 || Tile::kBM == 64) &&
                      Tile::kBK == 128 &&
                      (Tile::kTotalWarps == 2 || Tile::kTotalWarps == 4 || Tile::kTotalWarps == 8),
                  "Decode requires BM16/32/48/64, BK128 and two/four/eight waves");

    constexpr uint32_t hidden = Problem::kHidden;
    constexpr uint32_t intermediate = Problem::kIH;
    constexpr uint32_t topk = Problem::kTopK;
    constexpr uint32_t rows = Tile::kBM;
    constexpr uint32_t Waves = Tile::kTotalWarps;
    constexpr uint32_t CTAsPerCU = Tile::kCTAsPerCU;
    constexpr uint32_t kG1Columns = Tile::kL1BN;
    constexpr uint32_t kG2Columns = Tile::kL2BN;
    constexpr uint32_t kCombineChunks = hidden / (hcu::kWarpSize * 4);

    static_assert(hidden % (16 * hcu::kWarpSize) == 0, "hidden must be divisible by 1024");
    static_assert(hidden % (hcu::kWarpSize * 8) == 0, "hidden must be divisible by 512");
    static_assert(intermediate % 256 == 0, "intermediate_hidden must be divisible by 256");

    const uint32_t lane = threadIdx.x % hcu::kWarpSize;
    const uint32_t wave = threadIdx.x / hcu::kWarpSize;
    const uint32_t block = blockIdx.x;
    const uint32_t num_blocks = gridDim.x;
    const uint32_t experts_per_rank = static_cast<uint32_t>(num_experts_per_rank);
    const uint32_t ranks = static_cast<uint32_t>(num_ranks);
    const bool two_slot = (experts_per_rank > 64u);

    using Workspace = hcu::HCUMegaMoeWorkspace<Problem::kEPR, Problem::kNR>;
    auto *ipc_workspace = hcu::get_workspace_base(sym_buffer, ranks);
    __shared__ __align__(16) uint8_t workspace_storage[sizeof(Workspace)];
    __shared__ __align__(16) uint8_t slices_storage[sizeof(DecodeSlices)];
    __shared__ uint32_t source_counts[kMaxRanks];
    __shared__ int64_t peer_delta[kMaxRanks];

    extern __shared__ __align__(1024) uint8_t smem_buffer[];
    auto *scratch = reinterpret_cast<hip_bfloat16 *>(smem_buffer);
    auto &workspace = *reinterpret_cast<Workspace *>(workspace_storage);
    auto &slices = *reinterpret_cast<DecodeSlices *>(slices_storage);

    if (threadIdx.x == 0) {
        // The unused base per-CU L2 scratch still shifts every later slice.
        // Split grids can differ and be occupancy-clamped, so use the host's
        // physical CU count for both stages instead of inferring it from a grid.
        const uint32_t num_cus = Stage == 0 ? num_blocks / CTAsPerCU : physical_cus;
        new (&workspace) Workspace(ipc_workspace, local_buffer, ranks, ranks * experts_per_rank,
                                   num_max_tokens_per_rank, topk, num_cus, false);
        new (&slices) DecodeSlices(ipc_workspace, local_buffer, ranks, ranks * experts_per_rank,
                                   num_max_tokens_per_rank, topk, hidden, intermediate, num_cus);
    }
    __syncthreads();

    auto map_peer = [&](void *pointer, uint32_t rank) {
        return static_cast<uint8_t *>(pointer) + peer_delta[rank];
    };

    // Dedicated decode-only scratch: [0,64) source token counts, [64,128)
    // peer pointer deltas, [128,..) the route table.
    auto *source_count_cache = slices.decode_route_buffer.get_data_buffer<uint32_t>(0);
    auto *peer_delta_cache = reinterpret_cast<int64_t *>(source_count_cache + 16);
    auto *routes = reinterpret_cast<uint64_t *>(reinterpret_cast<uint8_t *>(source_count_cache) + 128);

    if constexpr (Stage == 2) {
        // Static descriptor/offset setup only. One read-only 16B packet per
        // wave warms the first expert's L2 weights; no producer data is read.
        if (lane == 0) {
            const auto *packet = reinterpret_cast<const U32x4 *>(l2_weights) + wave;
            const U32x4 first = *packet;
            asm volatile("" ::"v"(first) : "memory");
        }
        pdl_wait();
        if (threadIdx.x == 0)
            invalidate_l1();
        __syncthreads();
    }

    if constexpr (Stage == 4) {
        // Hygon PDL Stage B: wait only for Stage A Phase 2 (metadata + zeroed ready ring),
        // NOT for all of Stage A's L1 GEMM to finish.
        if (threadIdx.x == 0) {
            const uint32_t *p2_ptr = slices.pdl_phase2_ready;
            uint32_t obs = 0u;
            do {
                asm volatile("s_load_dword %0, %1, 0 glc\n\t"
                             "s_waitcnt lgkmcnt(0)"
                             : "=s"(obs)
                             : "s"(p2_ptr)
                             : "memory");
                if (obs != 0u)
                    break;
                __builtin_amdgcn_s_sleep(1);
            } while (true);
            while (__hip_atomic_load(p2_ptr, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) == 0u)
                __builtin_amdgcn_s_sleep(1);
            invalidate_l1();
        }
        __syncthreads();
    }

    if constexpr (Stage != 2 && Stage != 4) {
        // Phase 0: Publish runtime token count + cross-rank handshake + reset atomic tickets.
        if (block == 0) {
            for (uint32_t e = threadIdx.x; e < experts_per_rank; e += blockDim.x)
                *workspace.get_expert_recv_count_sum_ptr(e) = 0;
            if (threadIdx.x == 0) {
                *hcu::get_runtime_num_tokens_ptr(sym_buffer, ranks) = num_tokens;
                *slices.l1_ticket = 0u;
                *slices.l2_ready_tail = 0u;
                *slices.l2_avail_tiles = 0u;
                *slices.l2_claim_cursor = 0u;
                if constexpr (Stage == 3) {
                    if (preproc_wait_tokens > 0u) {
                        const uint32_t *pp_ptr = slices.pdl_preproc_done;
                        while (__hip_atomic_load(pp_ptr, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) <
                               preproc_wait_tokens) {
                            __builtin_amdgcn_s_sleep(1);
                        }
                        *slices.pdl_preproc_done = 0u;
                        invalidate_l1();
                    }
                }
            }
            __syncthreads();
            hcu::rank_barrier(signal_buffers, rank_idx, static_cast<int>(ranks), 1);
            if (threadIdx.x < ranks) {
                auto **peers = hcu::get_peer_buffer_ptrs(sym_buffer);
                auto *peer = peers[threadIdx.x];
                source_count_cache[threadIdx.x] = *hcu::get_runtime_num_tokens_ptr(peer, ranks);
                peer_delta_cache[threadIdx.x] =
                    reinterpret_cast<intptr_t>(peer) - reinterpret_cast<intptr_t>(peers[rank_idx]);
            }
        }
        phase_grid_barrier(workspace.template get_grid_sync_count_ptr<0>(), num_blocks);

    } // Stage A/monolithic entry barrier precedes every trigger.

    if (threadIdx.x < ranks) {
        source_counts[threadIdx.x] = source_count_cache[threadIdx.x];
        peer_delta[threadIdx.x] = peer_delta_cache[threadIdx.x];
    }
    __syncthreads();

    const uint32_t source_count = lane < ranks ? source_counts[lane] : 0;
    const uint32_t source_inclusive = phase_inclusive_sum(source_count);
    const uint32_t source_start = source_inclusive - source_count;
    const uint32_t total_source_tokens = __shfl(source_inclusive, hcu::kWarpSize - 1, hcu::kWarpSize);

    if constexpr (Stage != 2 && Stage != 4) {
        // Phase 1: Build route table with relaxed per-expert ordinals.
        for (uint32_t index = block + wave * num_blocks; index < total_source_tokens;
             index += num_blocks * Waves) {
            const auto source = phase_source_token(index, source_start, source_count, ranks);
            const uint64_t route_base =
                (static_cast<uint64_t>(source.rank) * num_max_tokens_per_rank + source.token) * topk;
            if (lane < topk) {
                auto *source_ids = reinterpret_cast<const int64_t *>(
                    map_peer(slices.input_topk_idx_buffer.get_data_buffer(source.token), source.rank));
                const int64_t expert = source_ids[lane] - static_cast<int64_t>(rank_idx) * experts_per_rank;
                uint64_t descriptor = UINT64_MAX;
                if (expert >= 0 && expert < static_cast<int64_t>(experts_per_rank)) {
                    auto *count =
                        reinterpret_cast<uint32_t *>(workspace.get_expert_recv_count_sum_ptr(expert));
                    const uint32_t ordinal =
                        __hip_atomic_fetch_add(count, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                    descriptor = (static_cast<uint64_t>(expert) << 32) | ordinal;
                }
                routes[route_base + lane] = descriptor;
            }
        }
        phase_grid_barrier(workspace.template get_grid_sync_count_ptr<0>(), num_blocks);
    }

    // Stage B reconstructs these descriptors only after pdl_wait + invalidate.
    // Load per-expert counts into 1 or 2 warp64 slots (reused across Phases 2..5).
    uint32_t exp_count[2]{0, 0};
    exp_count[0] =
        lane < experts_per_rank ? static_cast<uint32_t>(*workspace.get_expert_recv_count_sum_ptr(lane)) : 0;
    if (two_slot) {
        exp_count[1] = (64u + lane) < experts_per_rank
                           ? static_cast<uint32_t>(*workspace.get_expert_recv_count_sum_ptr(64u + lane))
                           : 0;
    }

    uint32_t exp_groups[2]{0, 0};
    uint32_t exp_pool_start[2]{0, 0};
    uint32_t exp_group_start[2]{0, 0};
    exp_groups[0] = hcu::ceil_div_u32(exp_count[0], rows);
    const uint32_t p_inc0 = phase_inclusive_sum(exp_count[0]);
    exp_pool_start[0] = p_inc0 - exp_count[0];
    const uint32_t g_inc0 = phase_inclusive_sum(exp_groups[0]);
    exp_group_start[0] = g_inc0 - exp_groups[0];
    const uint32_t slot0_groups = __shfl(g_inc0, hcu::kWarpSize - 1, hcu::kWarpSize);
    uint32_t total_groups = slot0_groups;
    if (two_slot) {
        const uint32_t p_total0 = __shfl(p_inc0, hcu::kWarpSize - 1, hcu::kWarpSize);
        exp_groups[1] = hcu::ceil_div_u32(exp_count[1], rows);
        const uint32_t p_inc1 = phase_inclusive_sum(exp_count[1]);
        exp_pool_start[1] = p_total0 + p_inc1 - exp_count[1];
        const uint32_t g_inc1 = phase_inclusive_sum(exp_groups[1]);
        exp_group_start[1] = slot0_groups + g_inc1 - exp_groups[1];
        total_groups = slot0_groups + __shfl(g_inc1, hcu::kWarpSize - 1, hcu::kWarpSize);
    }

    constexpr uint32_t kQGroups = intermediate / 256;
    static_assert(kQGroups < 32);
    constexpr uint32_t kFullMask = (1u << kQGroups) - 1u;
    auto *q256_arrival = slices.q256_arrival;
    auto *l2_group_ready = slices.l2_group_ready_mask;
    auto *l2_ready_ring = slices.l2_ready_ring;
    if constexpr (Stage != 2 && Stage != 4) {
        // The Phase 2 grid barrier publishes these sentinels and the Phase 0
        // counter resets before any scheduler/producer runs, including graph replay.
        if constexpr (Stage == 0 || Stage == 3 || kG1Columns < 512) {
            for (uint32_t g = block * blockDim.x + threadIdx.x; g < total_groups; g += num_blocks * blockDim.x) {
                if constexpr (Stage == 0 || Stage == 3) {
                    l2_group_ready[g] = 0u;
                    l2_ready_ring[g] = UINT32_MAX;
                }
                if constexpr (kG1Columns < 512) {
                    for (uint32_t q = 0; q < kQGroups; ++q)
                        q256_arrival[g * kQGroups + q] = 0u;
                }
            }
        }

        auto get_pool_start = [&](uint32_t expert) -> uint32_t {
            if (!two_slot) {
                return __shfl(exp_pool_start[0], expert, hcu::kWarpSize);
            }
            return expert < 64u ? __shfl(exp_pool_start[0], expert, hcu::kWarpSize)
                                : __shfl(exp_pool_start[1], expert - 64u, hcu::kWarpSize);
        };

        // Phase 2: Source-driven FP8 token pull & fan-out to local experts.
        {
            using Vector = int32_t __attribute__((vector_size(16)));
            for (uint32_t index = block + wave * num_blocks; index < total_source_tokens;
                 index += num_blocks * Waves) {
                const auto source = phase_source_token(index, source_start, source_count, ranks);
                const uint64_t route_base =
                    (static_cast<uint64_t>(source.rank) * num_max_tokens_per_rank + source.token) * topk;
                const uint64_t destination_route = lane < topk ? routes[route_base + lane] : UINT64_MAX;
                const bool has_local_expert = __ballot(lane < topk && destination_route != UINT64_MAX) != 0;
                if (!has_local_expert)
                    continue;

                const auto *input = reinterpret_cast<const Vector *>(
                    map_peer(slices.input_token_buffer.get_data_buffer(source.token), source.rank));
                const auto *input_scale = reinterpret_cast<const float *>(
                    map_peer(slices.input_sf_buffer.get_data_buffer(source.token), source.rank));
                Vector values[hidden / (16 * hcu::kWarpSize)];
                float scale = 0.0f;
                if (lane == 0)
                    scale = __builtin_nontemporal_load(input_scale);
#pragma unroll
                for (uint32_t i = 0; i < hidden / (16 * hcu::kWarpSize); ++i)
                    values[i] = __builtin_nontemporal_load(input + lane + i * hcu::kWarpSize);

#pragma unroll
                for (uint32_t k = 0; k < topk; ++k) {
                    const uint32_t lower =
                        __shfl(static_cast<uint32_t>(destination_route), k, hcu::kWarpSize);
                    const uint32_t upper =
                        __shfl(static_cast<uint32_t>(destination_route >> 32), k, hcu::kWarpSize);
                    const uint64_t destination = (static_cast<uint64_t>(upper) << 32) | lower;
                    if (destination == UINT64_MAX)
                        continue;
                    const uint32_t expert = static_cast<uint32_t>(destination >> 32);
                    const uint32_t ordinal = static_cast<uint32_t>(destination);
                    const uint32_t output_row = get_pool_start(expert) + ordinal;
                    auto *output =
                        reinterpret_cast<Vector *>(slices.l1_token_buffer.get_data_buffer(output_row));
#pragma unroll
                    for (uint32_t i = 0; i < hidden / (16 * hcu::kWarpSize); ++i)
                        __builtin_nontemporal_store(values[i], output + lane + i * hcu::kWarpSize);
                    if (lane == 0) {
                        *slices.l1_sf_buffer.get_data_buffer<float>(output_row) = scale;
                        auto *metadata = workspace.get_token_src_metadata_ptr(output_row);
                        metadata->rank_idx = source.rank;
                        metadata->token_idx = source.token;
                        metadata->topk_idx = k;
                    }
                }
            }
        }
        phase_grid_barrier(workspace.template get_grid_sync_count_ptr<0>(), num_blocks);
        if constexpr (Stage == 3) {
            if (block == 0 && threadIdx.x == 0) {
                __hip_atomic_store(slices.pdl_phase2_ready, 1u, __ATOMIC_RELEASE,
                                   __HIP_MEMORY_SCOPE_AGENT);
            }
        }

    } // Last Stage A grid barrier. No grid barrier is reachable after trigger.

    // Phases 3..5: O(1) ready-queue lookup, then L1 work, then retry.
    // Slots are single-use within a launch; the sentinel handles out-of-order
    // producers (availability counts publications, not a contiguous prefix).
    {
        __shared__ uint32_t s_l1_ticket;
        __shared__ uint32_t s_l2_ticket;
        __shared__ uint32_t s_job;
        __shared__ uint32_t s_quant_last;
        __shared__ uint32_t s_ready_group;
        __shared__ uint16_t *peer_row_ptrs[2][rows];
        constexpr uint32_t kL1ColTiles = (2 * intermediate) / kG1Columns;
        constexpr uint32_t kL2ColTiles = hidden / kG2Columns;
        constexpr uint64_t kL1ExpertBytes = static_cast<uint64_t>(2 * intermediate) * (hidden / 2);
        constexpr uint64_t kL2ExpertBytes = static_cast<uint64_t>(hidden) * (intermediate / 2);
        const uint32_t total_l1 = total_groups * kL1ColTiles;
        const uint32_t total_l2 = total_groups * kL2ColTiles;
        uint32_t iter = 0;
        uint32_t last_l2_group = UINT32_MAX;
        while (true) {
            if (threadIdx.x == 0) {
                if constexpr (Stage == 1 || Stage == 3) {
                    s_l1_ticket = __hip_atomic_fetch_add(slices.l1_ticket, 1u, __ATOMIC_RELAXED,
                                                         __HIP_MEMORY_SCOPE_AGENT);
                    s_job = s_l1_ticket < total_l1 ? 1 : 0;
                } else if constexpr (Stage == 2 || Stage == 4) {
                    // Stage 2: flat tickets after full Stage A completion.
                    // Stage 4: flat claim index into O(1) l2_ready_ring[slot].
                    s_l2_ticket = __hip_atomic_fetch_add(slices.l2_claim_cursor, 1u, __ATOMIC_RELAXED,
                                                         __HIP_MEMORY_SCOPE_AGENT);
                    s_job = s_l2_ticket < total_l2 ? 2 : 0;
                } else {
                    s_job = 3;
                    uint32_t claim =
                        __hip_atomic_load(slices.l2_claim_cursor, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                    const uint32_t avail =
                        __hip_atomic_load(slices.l2_avail_tiles, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
                    while (claim < avail) {
                        uint32_t expected = claim;
                        if (__hip_atomic_compare_exchange_strong(
                                slices.l2_claim_cursor, &expected, claim + 1u, __ATOMIC_RELAXED,
                                __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT)) {
                            const uint32_t slot = claim / kL2ColTiles;
                            uint32_t g;
                            while ((g = __hip_atomic_load(l2_ready_ring + slot, __ATOMIC_ACQUIRE,
                                                          __HIP_MEMORY_SCOPE_AGENT)) == UINT32_MAX)
                                __builtin_amdgcn_s_sleep(1);
                            s_l2_ticket = g * kL2ColTiles + claim % kL2ColTiles;
                            s_job = 2;
                            // TCP is CU-wide: invalidate once after acquiring the
                            // slot, before broadcasting the job to every wave.
                            invalidate_l1();
                            break;
                        }
                        claim = expected;
                    }
                    if (s_job != 2) {
                        const uint32_t l1 =
                            __hip_atomic_load(slices.l1_ticket, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                        if (l1 < total_l1) {
                            s_l1_ticket = __hip_atomic_fetch_add(slices.l1_ticket, 1u, __ATOMIC_RELAXED,
                                                                 __HIP_MEMORY_SCOPE_AGENT);
                            if (s_l1_ticket < total_l1)
                                s_job = 1;
                        } else if (claim >= total_l2) {
                            s_job = 0;
                        }
                    }
                }
            } // Monolithic work-conserving scheduler.
            __syncthreads();
            const uint32_t job = s_job;
            __syncthreads();
            if (job == 0)
                break;
            if constexpr (Stage == 0) {
                if (job == 3) {
                    __builtin_amdgcn_s_sleep(1);
                    continue;
                }
            }
            if constexpr (Stage != 2 && Stage != 4) {
                if (job == 1) {
                    const auto tile = phase_gemm_tile_group_major<rows, kG1Columns, 2 * intermediate>(
                        s_l1_ticket, experts_per_rank, exp_count, exp_pool_start, exp_group_start,
                        slot0_groups);
                    w4a8_decode_tile<rows, 2 * intermediate, hidden, kG1Columns, true, Waves>(
                        reinterpret_cast<const char *>(slices.l1_token_buffer.get_data_buffer(tile.pool_row)),
                        slices.l1_sf_buffer.get_data_buffer<float>(tile.pool_row),
                        l1_weights + static_cast<uint64_t>(tile.expert) * kL1ExpertBytes,
                        l1_scales + static_cast<uint64_t>(tile.expert) * (2 * intermediate), tile.column,
                        tile.valid_rows, scratch,
                        slices.l1_swiglu_staging + static_cast<uint64_t>(tile.pool_row) * intermediate,
                        slices.l2_token_buffer.get_data_buffer<int8_t>(tile.pool_row),
                        slices.l2_sf_buffer.get_data_buffer<float>(tile.pool_row), nullptr, activation_clamp);
                    __syncthreads();
                    const uint32_t q = tile.column / 512;
                    if constexpr (kG1Columns < 512) {
                        wait_global();
                        __threadfence();
                        __syncthreads();
                        static_assert(512 % kG1Columns == 0);
                        if (threadIdx.x == 0) {
                            s_quant_last =
                                __hip_atomic_fetch_add(q256_arrival + tile.group_id * kQGroups + q, 1u,
                                                       __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) +
                                    1u ==
                                512 / kG1Columns;
                            if (s_quant_last)
                                invalidate_l1();
                        }
                        __syncthreads();
                        if (s_quant_last) {
                            for (uint32_t r = threadIdx.x / 32; r < tile.valid_rows; r += Waves * 2) {
                                const uint32_t pr = tile.pool_row + r;
                                quantize_q256(slices.l1_swiglu_staging +
                                                  static_cast<uint64_t>(pr) * intermediate + q * 256,
                                              slices.l2_token_buffer.get_data_buffer<int8_t>(pr) + q * 256,
                                              slices.l2_sf_buffer.get_data_buffer<float>(pr) + q);
                            }
                        }
                    } else if constexpr (Stage == 0 || Stage == 3) {
                        static_assert(kG1Columns == 512);
                        if (threadIdx.x == 0)
                            s_quant_last = 1;
                    }
                    if constexpr (Stage == 0 || Stage == 3) {
                        __syncthreads();
                        if (s_quant_last) {
                            wait_global();
                            __threadfence();
                            __syncthreads();
                            if (threadIdx.x == 0) {
                                // Acquire the other Q256 producers before publishing
                                // the group's slot: their stores must precede L2 reads.
                                const uint32_t prior =
                                    __hip_atomic_fetch_or(l2_group_ready + tile.group_id, 1u << q,
                                                          __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
                                if ((prior | (1u << q)) == kFullMask) {
                                    const uint32_t slot = __hip_atomic_fetch_add(
                                        slices.l2_ready_tail, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                                    __hip_atomic_store(l2_ready_ring + slot, tile.group_id, __ATOMIC_RELEASE,
                                                       __HIP_MEMORY_SCOPE_AGENT);
                                    if constexpr (Stage == 0) {
                                        __hip_atomic_fetch_add(slices.l2_avail_tiles, kL2ColTiles,
                                                               __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
                                    }
                                }
                            }
                        }
                    } // Monolithic & Hygon-PDL Stage A publish ready-queue entries.
                }
            }
            if constexpr (Stage != 1 && Stage != 3) {
                if (job == 2) {
                    uint32_t effective_l2_ticket = s_l2_ticket;
                    if constexpr (Stage == 4) {
                        const uint32_t slot = s_l2_ticket / kL2ColTiles;
                        const uint32_t col_idx = s_l2_ticket - slot * kL2ColTiles;
                        if (threadIdx.x == 0) {
                            s_ready_group = __hip_atomic_load(l2_ready_ring + slot, __ATOMIC_ACQUIRE,
                                                              __HIP_MEMORY_SCOPE_AGENT);
                        }
                        __syncthreads();
                        uint32_t ready_g = s_ready_group;
                        if (ready_g == UINT32_MAX) {
                            // Pending-only Astra P3: Wave 0 warms first K128 L2 weights into
                            // retired LDS scratch while Thread 0 polls via LGKM s_load_dword glc.
                            uint32_t prefetch_wave = wave;
                            asm volatile("" : "+s"(prefetch_wave));
                            if (prefetch_wave == 0) {
                                const uint32_t hint_g = slot < total_groups ? slot : (total_groups - 1u);
                                const auto hint_tile = phase_gemm_tile_group_major<rows, kG2Columns, hidden>(
                                    hint_g * kL2ColTiles + col_idx, experts_per_rank, exp_count,
                                    exp_pool_start, exp_group_start, slot0_groups);
                                const auto w_rsrc = make_buffer_resource(
                                    l2_weights + static_cast<uint64_t>(hint_tile.expert) * kL2ExpertBytes,
                                    kL2ExpertBytes);
                                uint32_t lane_off = lane * 16;
                                asm volatile("" : "+v"(lane_off));
#pragma unroll
                                for (uint32_t stripe = 0; stripe < 2; ++stripe) {
#pragma unroll
                                    for (uint32_t n = 0; n < kG2Columns / 32; ++n) {
                                        const uint32_t soff = __builtin_amdgcn_readfirstlane(
                                            (stripe * (hidden / 32) + hint_tile.column / 32 + n) * 1024);
                                        __builtin_amdgcn_raw_buffer_load_lds(
                                            w_rsrc, (__attribute__((address_space(3))) int *)scratch,
                                            16, lane_off, soff, 0, 0);
                                    }
                                }
                                if (threadIdx.x == 0) {
                                    const uint32_t *slot_ptr = l2_ready_ring + slot;
                                    uint32_t obs;
                                    do {
                                        __builtin_amdgcn_s_sleep(1);
                                        asm volatile("s_load_dword %0, %1, 0 glc\n\t"
                                                     "s_waitcnt lgkmcnt(0)"
                                                     : "=s"(obs)
                                                     : "s"(slot_ptr)
                                                     : "memory");
                                    } while (obs == UINT32_MAX);
                                    while ((obs = __hip_atomic_load(slot_ptr, __ATOMIC_ACQUIRE,
                                                                    __HIP_MEMORY_SCOPE_AGENT)) == UINT32_MAX)
                                        __builtin_amdgcn_s_sleep(1);
                                    s_ready_group = obs;
                                }
                                wait_global();
                            }
                            __syncthreads();
                            ready_g = s_ready_group;
                        }
                        if (ready_g != last_l2_group) {
                            if (threadIdx.x == 0)
                                invalidate_l1();
                            __syncthreads();
                            last_l2_group = ready_g;
                        }
                        effective_l2_ticket = ready_g * kL2ColTiles + col_idx;
                    }
                    const auto tile = phase_gemm_tile_group_major<rows, kG2Columns, hidden>(
                        effective_l2_ticket, experts_per_rank, exp_count, exp_pool_start, exp_group_start,
                        slot0_groups);
                    auto **cur_peer_ptrs = peer_row_ptrs[iter & 1u];
                    if (threadIdx.x < tile.valid_rows) {
                        const auto metadata =
                            *workspace.get_token_src_metadata_ptr(tile.pool_row + threadIdx.x);
                        cur_peer_ptrs[threadIdx.x] =
                            reinterpret_cast<uint16_t *>(map_peer(slices.combine_token_buffer.get_data_buffer(
                                                                      metadata.token_idx, metadata.topk_idx),
                                                                  metadata.rank_idx));
                    }
                    __syncthreads();
                    w4a8_decode_tile<rows, hidden, intermediate, kG2Columns, false, Waves>(
                        reinterpret_cast<const char *>(slices.l2_token_buffer.get_data_buffer(tile.pool_row)),
                        slices.l2_sf_buffer.get_data_buffer<float>(tile.pool_row),
                        l2_weights + static_cast<uint64_t>(tile.expert) * kL2ExpertBytes,
                        l2_scales + static_cast<uint64_t>(tile.expert) * hidden, tile.column, tile.valid_rows,
                        scratch, nullptr, nullptr, nullptr, cur_peer_ptrs, activation_clamp);
                    ++iter;
                }
            }
            // Never reuse shared tickets/pointers until every wave has retired.
            __syncthreads();
        }
    }

    if constexpr (Stage == 1 || Stage == 3) {
        // Every lane releases its own stores. The cursor was cleared at entry,
        // before the final grid barrier; no Stage A CTA can reset it after B starts.
        pdl_trigger_secondary();
        wait_global();
        __threadfence();
        if constexpr (Stage == 3) {
            __syncthreads();
            if (threadIdx.x == 0) {
                __hip_atomic_fetch_add(slices.pdl_stage_a_done, 1u, __ATOMIC_RELEASE,
                                       __HIP_MEMORY_SCOPE_AGENT);
            }
        }
        return; // Only final writeback drain/release follows the trigger; zero grid_sync.
    }

    if constexpr (Stage == 4) {
        // Pure L2 Stage B exits immediately with zero grid_sync; Stage C handles
        // rank handshake, local cleanup, and TopK combine.
        wait_global();
        __threadfence_system();
        __syncthreads();
        if (threadIdx.x == 0) {
            __hip_atomic_fetch_add(slices.pdl_stage_b_done, 1u, __ATOMIC_RELEASE,
                                   __HIP_MEMORY_SCOPE_AGENT);
        }
        return;
    }

    if constexpr (Stage == 0 || Stage == 2) {
        if constexpr (Stage == 2) {
            // Stage A has terminated at pdl_wait. Stage B now owns the device.
            phase_grid_barrier(workspace.template get_grid_sync_count_ptr<0>(), num_blocks);
        }
        // Fused completion barrier: drain peer stores, reset local counts, rank handshake.
        __threadfence_system();
        phase_complete_ranks(workspace.template get_grid_sync_count_ptr<0>(), workspace, signal_buffers,
                             static_cast<uint32_t>(rank_idx), num_blocks, experts_per_rank, ranks);

        // Phase 6 cleanup: all producers and consumers have exited. Tickets
        // are scalar and arrivals are per-group, never indexed by Stage A CTA.
        // Stage B's grid partitions all cleanup, regardless of Stage A's grid.
        // Also reset at entry for zero-token calls, tile changes and graph replay.
        if constexpr (Stage == 0 || kG1Columns < 512) {
            for (uint32_t g = block * blockDim.x + threadIdx.x; g < total_groups; g += num_blocks * blockDim.x) {
                if constexpr (Stage == 0) {
                    l2_group_ready[g] = 0;
                    l2_ready_ring[g] = UINT32_MAX;
                }
                if constexpr (kG1Columns < 512) {
                    for (uint32_t q = 0; q < kQGroups; ++q)
                        q256_arrival[g * kQGroups + q] = 0;
                }
            }
        }
        if (block == 0 && threadIdx.x == 0) {
            *slices.l1_ticket = 0;
            *slices.l2_ready_tail = 0;
            *slices.l2_avail_tiles = 0;
            *slices.l2_claim_cursor = 0;
        }
        // Explicit 64-bit vectors avoid gfx936's 128-bit struct scalarization.
        for (uint32_t job = block * Waves + wave; job < static_cast<uint32_t>(num_tokens) * kCombineChunks;
             job += num_blocks * Waves) {
            const uint32_t token = job / kCombineChunks;
            const uint32_t chunk = job % kCombineChunks;
            const auto *expert_ids = slices.input_topk_idx_buffer.get_data_buffer<int64_t>(token);
            float values[4]{};
#pragma unroll
            for (uint32_t k = 0; k < topk; ++k) {
                if (expert_ids[k] < 0 || expert_ids[k] >= ranks * experts_per_rank)
                    continue;
                const float weight = slices.input_topk_weights_buffer.get_data_buffer<float>(token)[k];
                const auto *input =
                    reinterpret_cast<const uint2 *>(slices.combine_token_buffer.get_data_buffer(token, k));
                const uint2 packed = input[chunk * 64 + lane];
                values[0] += weight * from_bf16(static_cast<uint16_t>(packed.x));
                values[1] += weight * from_bf16(static_cast<uint16_t>(packed.x >> 16));
                values[2] += weight * from_bf16(static_cast<uint16_t>(packed.y));
                values[3] += weight * from_bf16(static_cast<uint16_t>(packed.y >> 16));
            }
            const uint2 result = make_uint2(pack_bf16(values[0], values[1]), pack_bf16(values[2], values[3]));
            reinterpret_cast<uint2 *>(y + token * hidden)[chunk * 64 + lane] = result;
        }
        if constexpr (Stage == 2) {
            wait_global();
            __threadfence();
            pdl_trigger_secondary();
        }
    } // Stage B/monolithic completion + cleanup + uint2 combine.
#endif
}

template <typename Problem, typename Tile>
__global__ __launch_bounds__(Tile::kNumThreads, Tile::kCTAsPerCU) void w4a8_decode(
    hip_bfloat16 *y, const uint8_t *l1_weights, const uint8_t *l2_weights, const float *l1_scales,
    const float *l2_scales, uint8_t *sym_buffer, uint8_t *local_buffer, int **signal_buffers, int rank_idx,
    int num_experts_per_rank, int num_ranks, int num_tokens, int num_max_tokens_per_rank,
    float activation_clamp, bool fast_math) {
    w4a8_decode_body<Problem, Tile, 0>(
        y, l1_weights, l2_weights, l1_scales, l2_scales, sym_buffer, local_buffer, signal_buffers, rank_idx,
        num_experts_per_rank, num_ranks, num_tokens, num_max_tokens_per_rank, activation_clamp, fast_math);
}

template <typename Problem, typename Tile, uint32_t StageACtasPerCu = Tile::kCTAsPerCU>
__global__ __launch_bounds__(Tile::kNumThreads, StageACtasPerCu) void w4a8_decode_pdl_stage_a(
    hip_bfloat16 *y, const uint8_t *l1_weights, const uint8_t *l2_weights, const float *l1_scales,
    const float *l2_scales, uint8_t *sym_buffer, uint8_t *local_buffer, int **signal_buffers, int rank_idx,
    int num_experts_per_rank, int num_ranks, int num_tokens, int num_max_tokens_per_rank,
    float activation_clamp, bool fast_math, uint32_t num_cus) {
    w4a8_decode_body<Problem, Tile, 1>(
        y, l1_weights, l2_weights, l1_scales, l2_scales, sym_buffer, local_buffer, signal_buffers, rank_idx,
        num_experts_per_rank, num_ranks, num_tokens, num_max_tokens_per_rank, activation_clamp, fast_math, num_cus);
}

template <typename Problem, typename Tile, uint32_t StageBCtasPerCu = Tile::kCTAsPerCU>
__global__ __launch_bounds__(Tile::kNumThreads, StageBCtasPerCu) void w4a8_decode_pdl_stage_b(
    hip_bfloat16 *y, const uint8_t *l1_weights, const uint8_t *l2_weights, const float *l1_scales,
    const float *l2_scales, uint8_t *sym_buffer, uint8_t *local_buffer, int **signal_buffers, int rank_idx,
    int num_experts_per_rank, int num_ranks, int num_tokens, int num_max_tokens_per_rank,
    float activation_clamp, bool fast_math, uint32_t num_cus) {
    w4a8_decode_body<Problem, Tile, 2>(
        y, l1_weights, l2_weights, l1_scales, l2_scales, sym_buffer, local_buffer, signal_buffers, rank_idx,
        num_experts_per_rank, num_ranks, num_tokens, num_max_tokens_per_rank, activation_clamp, fast_math, num_cus);
}

template <typename Problem, typename Tile, uint32_t StageACtasPerCu = Tile::kCTAsPerCU>
__global__ __launch_bounds__(Tile::kNumThreads, StageACtasPerCu) void w4a8_decode_hygon_pdl_stage_a(
    hip_bfloat16 *y, const uint8_t *l1_weights, const uint8_t *l2_weights, const float *l1_scales,
    const float *l2_scales, uint8_t *sym_buffer, uint8_t *local_buffer, int **signal_buffers, int rank_idx,
    int num_experts_per_rank, int num_ranks, int num_tokens, int num_max_tokens_per_rank,
    float activation_clamp, bool fast_math, uint32_t num_cus, uint32_t preproc_wait_tokens) {
    w4a8_decode_body<Problem, Tile, 3>(
        y, l1_weights, l2_weights, l1_scales, l2_scales, sym_buffer, local_buffer, signal_buffers, rank_idx,
        num_experts_per_rank, num_ranks, num_tokens, num_max_tokens_per_rank, activation_clamp, fast_math,
        num_cus, preproc_wait_tokens);
}

template <typename Problem, typename Tile, uint32_t StageBCtasPerCu = Tile::kCTAsPerCU>
__global__ __launch_bounds__(Tile::kNumThreads, StageBCtasPerCu) void w4a8_decode_hygon_pdl_stage_b(
    hip_bfloat16 *y, const uint8_t *l1_weights, const uint8_t *l2_weights, const float *l1_scales,
    const float *l2_scales, uint8_t *sym_buffer, uint8_t *local_buffer, int **signal_buffers, int rank_idx,
    int num_experts_per_rank, int num_ranks, int num_tokens, int num_max_tokens_per_rank,
    float activation_clamp, bool fast_math, uint32_t num_cus) {
    w4a8_decode_body<Problem, Tile, 4>(
        y, l1_weights, l2_weights, l1_scales, l2_scales, sym_buffer, local_buffer, signal_buffers, rank_idx,
        num_experts_per_rank, num_ranks, num_tokens, num_max_tokens_per_rank, activation_clamp, fast_math,
        num_cus, 0u);
}

// Lightweight Stage C: local state cleanup + cross-rank handshake + vectorized TopK combine.
// Launched via ordinary <<<>>> so it acts as a hard stream-tail barrier for external callers & HIP Graphs.
template <typename Problem>
__global__ __launch_bounds__(256) void w4a8_decode_hygon_pdl_stage_c(
    hip_bfloat16 *y, uint8_t *sym_buffer, uint8_t *local_buffer, int **signal_buffers, int rank_idx,
    int num_experts_per_rank, int num_ranks, int num_tokens, int num_max_tokens_per_rank,
    uint32_t physical_cus, uint32_t grid_a, uint32_t grid_b) {
#if defined(__gfx936__) || defined(__gfx938__)
    constexpr uint32_t hidden = Problem::kHidden;
    constexpr uint32_t intermediate = Problem::kIH;
    constexpr uint32_t topk = Problem::kTopK;
    constexpr uint32_t kWaves = 4;
    constexpr uint32_t kCombineChunks = hidden / (hcu::kWarpSize * 4);

    const uint32_t lane = threadIdx.x % hcu::kWarpSize;
    const uint32_t wave = threadIdx.x / hcu::kWarpSize;
    const uint32_t block = blockIdx.x;
    const uint32_t num_blocks = gridDim.x;
    const uint32_t experts_per_rank = static_cast<uint32_t>(num_experts_per_rank);
    const uint32_t ranks = static_cast<uint32_t>(num_ranks);

    using Workspace = hcu::HCUMegaMoeWorkspace<Problem::kEPR, Problem::kNR>;
    auto *ipc_workspace = hcu::get_workspace_base(sym_buffer, ranks);
    __shared__ __align__(16) uint8_t workspace_storage[sizeof(Workspace)];
    __shared__ __align__(16) uint8_t slices_storage[sizeof(DecodeSlices)];
    auto &workspace = *reinterpret_cast<Workspace *>(workspace_storage);
    auto &slices = *reinterpret_cast<DecodeSlices *>(slices_storage);

    if (threadIdx.x == 0) {
        new (&workspace) Workspace(ipc_workspace, local_buffer, ranks, ranks * experts_per_rank,
                                   num_max_tokens_per_rank, topk, physical_cus, false);
        new (&slices) DecodeSlices(ipc_workspace, local_buffer, ranks, ranks * experts_per_rank,
                                   num_max_tokens_per_rank, topk, hidden, intermediate, physical_cus);
    }
    __syncthreads();

    // Only Block 0 waits for Stage A & Stage B retirement, resets local counters/expert counts,
    // and performs cross-rank handshake; all other blocks join at phase_grid_barrier below.
    // This eliminates any reset race between Block 0 clearing pdl_stage_a/b_done and other blocks polling it.
    if (block == 0) {
        if (threadIdx.x == 0) {
            while (__hip_atomic_load(slices.pdl_stage_a_done, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) < grid_a)
                __builtin_amdgcn_s_sleep(1);
            while (__hip_atomic_load(slices.pdl_stage_b_done, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) < grid_b)
                __builtin_amdgcn_s_sleep(1);
        }
        __syncthreads();
        for (uint32_t e = threadIdx.x; e < experts_per_rank; e += blockDim.x)
            *workspace.get_expert_recv_count_sum_ptr(e) = 0;
        if (threadIdx.x == 0) {
            *slices.l1_ticket = 0u;
            *slices.l2_ready_tail = 0u;
            *slices.l2_avail_tiles = 0u;
            *slices.l2_claim_cursor = 0u;
            *slices.pdl_phase2_ready = 0u;
            *slices.pdl_stage_a_done = 0u;
            *slices.pdl_stage_b_done = 0u;
        }
        __syncthreads();
        hcu::rank_barrier(signal_buffers, rank_idx, static_cast<int>(ranks), 3);
    }
    if (num_blocks > 1u) {
        phase_grid_barrier(workspace.template get_grid_sync_count_ptr<0>(), num_blocks);
    } else {
        __syncthreads();
        invalidate_l1();
    }

    for (uint32_t job = block * kWaves + wave; job < static_cast<uint32_t>(num_tokens) * kCombineChunks;
         job += num_blocks * kWaves) {
        const uint32_t token = job / kCombineChunks;
        const uint32_t chunk = job % kCombineChunks;
        const auto *expert_ids = slices.input_topk_idx_buffer.get_data_buffer<int64_t>(token);
        float values[4]{};
#pragma unroll
        for (uint32_t k = 0; k < topk; ++k) {
            if (expert_ids[k] < 0 || expert_ids[k] >= ranks * experts_per_rank)
                continue;
            const float weight = slices.input_topk_weights_buffer.get_data_buffer<float>(token)[k];
            const auto *input =
                reinterpret_cast<const uint2 *>(slices.combine_token_buffer.get_data_buffer(token, k));
            const uint2 packed = input[chunk * 64 + lane];
            values[0] += weight * from_bf16(static_cast<uint16_t>(packed.x));
            values[1] += weight * from_bf16(static_cast<uint16_t>(packed.x >> 16));
            values[2] += weight * from_bf16(static_cast<uint16_t>(packed.y));
            values[3] += weight * from_bf16(static_cast<uint16_t>(packed.y >> 16));
        }
        const uint2 result = make_uint2(pack_bf16(values[0], values[1]), pack_bf16(values[2], values[3]));
        reinterpret_cast<uint2 *>(y + token * hidden)[chunk * 64 + lane] = result;
    }
#endif
}

} // namespace deep_gemm::mega::w4a8_decode
