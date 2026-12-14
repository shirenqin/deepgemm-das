#pragma once

// Decode (small-token) phased WFP4A8 channelwise MegaMoE kernel for HCU gfx938.
//
// Minimal template contract:
//   template <typename Problem, typename Tile>
//   - Problem = ProblemSpec<kTopK, kHidden, kIH> (topology-agnostic: epr/nr at runtime)
//   - Tile    = Wfp4a8DecodeTileSpec<kL1BN, kL2BN> (= BaseGemmTileSpec<16, 128, L1BN, L2BN, 4, 2, 3>)
//   - Grid size uses gridDim.x at runtime (CU-count agnostic: 64/72/80+ CU)
//
// Features:
//   * persistent grid of Tile::kCTAsPerCU CTAs/CU, Tile::kNumThreads (256 = 4 waves) per CTA;
//   * whole-grid phase barriers, source-driven dispatch, BM=16 tiles;
//   * FP8 E4M3 activations (per-token float32 scale) + FP4 E2M1 weights
//     (per-channel float32 scale, 7D fp4_pair32 layout);
//   * supports up to 8 ranks and up to 128 local experts per rank (2 wave64 slots per lane),
//     covering DeepSeek V4.1 EP8 (48 epr), EP4 (96 epr), and EPLB redundant experts;
//   * supports intermediate_hidden % 256 == 0 (including IH=2304) in the
//     standalone BF16 -> FP8 per-token quantization phase;
//   * supports any hidden % 1024 == 0 (including H=5120 -> 10 combine chunks).

#include "core/mega_moe_contract.h"
#include "../params.h"
#include "../buffer_layout.cuh"
#include "../comm.cuh"
#include "decode_tile_wfp4a8.cuh"

namespace deep_gemm::mega::wfp4a8 {

__device__ __forceinline__ uint32_t phase_inclusive_sum(uint32_t value) {
    const uint32_t lane = threadIdx.x % hcu::kWarpSize;
    #pragma unroll
    for (uint32_t offset = 1; offset < hcu::kWarpSize; offset *= 2) {
        const uint32_t prior = __shfl_up(value, offset, hcu::kWarpSize);
        if (lane >= offset) value += prior;
    }
    return value;
}

struct PhaseSourceToken {
    uint32_t rank;
    uint32_t token;
};

__device__ __forceinline__ PhaseSourceToken phase_source_token(
    uint32_t index, uint32_t rank_start, uint32_t rank_count, uint32_t ranks) {
    const uint32_t lane = threadIdx.x % hcu::kWarpSize;
    const uint64_t selected = __ballot(lane < ranks && rank_count != 0 &&
                                       index >= rank_start && index < rank_start + rank_count);
    const uint32_t rank = __builtin_amdgcn_readfirstlane(__builtin_ctzll(selected));
    const uint32_t token = __builtin_amdgcn_readfirstlane(index - __shfl(rank_start, rank, hcu::kWarpSize));
    return {rank, token};
}

__device__ __forceinline__ void phase_grid_barrier(uint32_t* counter, uint32_t num_blocks) {
    __syncthreads();
    __threadfence();
    hcu::grid_sync(counter, static_cast<int>(num_blocks));
    __syncthreads();
}

template <typename Workspace>
__device__ __forceinline__ void phase_complete_ranks(
    uint32_t* counter,
    Workspace& workspace,
    int** signal_buffers,
    uint32_t rank,
    uint32_t num_blocks,
    uint32_t experts_per_rank,
    uint32_t ranks) {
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
    uint32_t index,
    uint32_t experts_per_rank,
    const uint32_t (&count)[2],
    const uint32_t (&pool_start)[2],
    const uint32_t (&group_start)[2],
    uint32_t slot0_groups) {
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
    return {expert, expert_pool_start + m * Rows,
            hcu::constexpr_min(Rows, expert_count - m * Rows),
            col_tile * Columns, group_id};
}

// 32-lane subwarp per-token BF16 -> FP8 E4M3FN quantization (Width % 256 == 0).
// Each 64-lane wave processes 2 rows simultaneously using 16B (uint4) loads,
// 5-step __shfl_xor reduction, hardware __builtin_hcu_cvt_pk_fp8_f32, and 8B (uint2) stores.
#pragma float_control(precise, on, push)
template <uint32_t Width>
__device__ __forceinline__ void quantize_decode_l1_row_fp8_32(
    const uint16_t* activation, uint8_t* output, float* scale_out) {
    constexpr uint32_t kLanes = 32;
    constexpr uint32_t kColsPerLane = 8;
    constexpr uint32_t kVecsPerLane = Width / (kLanes * kColsPerLane);
    static_assert(Width % (kLanes * kColsPerLane) == 0,
                  "Width must be divisible by 256 (32 lanes x 8 BF16)");
    using Packed4 = uint32_t __attribute__((vector_size(16)));
    const uint32_t sub_lane = threadIdx.x & 31u;
    const auto* values = reinterpret_cast<const Packed4*>(activation);
    auto* quantized = reinterpret_cast<uint2*>(output);

    Packed4 loaded[kVecsPerLane];
    uint32_t magnitude = 0;
    #pragma unroll
    for (uint32_t i = 0; i < kVecsPerLane; ++i)
        loaded[i] = __builtin_nontemporal_load(values + sub_lane + i * kLanes);
    #pragma unroll
    for (uint32_t i = 0; i < kVecsPerLane; ++i) {
        #pragma unroll
        for (uint32_t j = 0; j < 4; ++j) {
            magnitude = max(magnitude, loaded[i][j] & 0x7fffu);
            magnitude = max(magnitude, (loaded[i][j] >> 16) & 0x7fffu);
        }
    }
    #pragma unroll
    for (uint32_t mask = 16; mask; mask >>= 1)
        magnitude = max(magnitude, __shfl_xor(magnitude, mask, 32));
    const float amax = fmaxf(__uint_as_float(magnitude << 16), 1.0e-10f);
    const float scale = amax * (1.0f / 448.0f);
    const float inv_scale = 448.0f / amax;
    if (sub_lane == 0) *scale_out = scale;

    #pragma unroll
    for (uint32_t i = 0; i < kVecsPerLane; ++i) {
        const uint32_t p0 = loaded[i][0];
        const uint32_t p1 = loaded[i][1];
        const uint32_t p2 = loaded[i][2];
        const uint32_t p3 = loaded[i][3];
        auto q2 = [&](uint32_t pair, uint32_t acc, auto hi_tag) -> uint32_t {
            const float f0 = fminf(fmaxf(__uint_as_float(pair << 16) * inv_scale, -448.0f), 448.0f);
            const float f1 = fminf(fmaxf(__uint_as_float(pair & 0xffff0000u) * inv_scale, -448.0f), 448.0f);
            constexpr bool kHi = decltype(hi_tag)::value;
#ifdef __HIP_DEVICE_COMPILE__
            return __builtin_hcu_cvt_pk_fp8_f32(f0, f1, acc, kHi);
#else
            const auto fp8 = __hip_cvt_float2_to_fp8x2(make_float2(f0, f1), __HIP_SATFINITE, __HIP_E4M3);
            return acc | (static_cast<uint32_t>(__builtin_bit_cast(uint16_t, fp8)) << (kHi ? 16 : 0));
#endif
        };
        uint32_t out0 = q2(p0, 0u, std::false_type{});
        out0 = q2(p1, out0, std::true_type{});
        uint32_t out1 = q2(p2, 0u, std::false_type{});
        out1 = q2(p3, out1, std::true_type{});
        quantized[sub_lane + i * kLanes] = make_uint2(out0, out1);
    }
}
#pragma float_control(pop)

// Persistent phased MegaMoE kernel for WFP4A8 channelwise decode.
// Parameterized strictly by minimal (Problem, Tile) specs; grid size & EP topology are runtime.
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
    bool fast_math) {
#if defined(__gfx938__)
    static_assert(std::is_base_of_v<TileSpecTag, Tile>,
                  "Tile must derive from BaseGemmTileSpec");
    static_assert((Tile::kBM == 16 || Tile::kBM == 32 || Tile::kBM == 48 || Tile::kBM == 64) &&
                      Tile::kBK == 128 &&
                      (Tile::kTotalWarps == 2 || Tile::kTotalWarps == 4 || Tile::kTotalWarps == 8),
                  "WFP4A8 decode_phased requires BM in {16,32,48,64}, BK=128, TotalWarps in {2,4,8}");

    constexpr uint32_t hidden       = Problem::kHidden;
    constexpr uint32_t intermediate = Problem::kIH;
    constexpr uint32_t topk         = Problem::kTopK;
    constexpr uint32_t rows         = Tile::kBM;
    constexpr uint32_t Waves        = Tile::kTotalWarps;
    constexpr uint32_t CTAsPerCU    = Tile::kCTAsPerCU;
    constexpr uint32_t kG1Columns   = Tile::kL1BN;
    constexpr uint32_t kG2Columns   = Tile::kL2BN;
    constexpr uint32_t kCombineChunks = hidden / (hcu::kWarpSize * 8);

    static_assert(hidden % (16 * hcu::kWarpSize) == 0, "hidden must be divisible by 1024");
    static_assert(hidden % (hcu::kWarpSize * 8) == 0, "hidden must be divisible by 512");
    static_assert(intermediate % 256 == 0, "intermediate_hidden must be divisible by 256");

    const uint32_t lane             = threadIdx.x % hcu::kWarpSize;
    const uint32_t wave             = threadIdx.x / hcu::kWarpSize;
    const uint32_t block            = blockIdx.x;
    const uint32_t num_blocks       = gridDim.x;
    const uint32_t experts_per_rank = static_cast<uint32_t>(num_experts_per_rank);
    const uint32_t ranks            = static_cast<uint32_t>(num_ranks);
    const bool     two_slot         = (experts_per_rank > 64u);

    using Workspace = hcu::HCUMegaMoeWorkspace<Problem::kEPR, Problem::kNR>;
    auto* ipc_workspace = hcu::get_workspace_base(sym_buffer, ranks);
    __shared__ __align__(16) uint8_t workspace_storage[sizeof(Workspace)];
    __shared__ __align__(16) uint8_t slices_storage[sizeof(hcu::BufferSlices)];
    __shared__ uint32_t source_counts[kWfp4a8DecodeMaxRanks];
    __shared__ int64_t peer_delta[kWfp4a8DecodeMaxRanks];

    extern __shared__ __align__(1024) uint8_t smem_buffer[];
    auto* scratch = reinterpret_cast<hip_bfloat16*>(smem_buffer);
    auto& workspace = *reinterpret_cast<Workspace*>(workspace_storage);
    auto& slices = *reinterpret_cast<hcu::BufferSlices*>(slices_storage);

    if (threadIdx.x == 0) {
        const uint32_t num_cus = num_blocks / CTAsPerCU;
        new (&workspace) Workspace(ipc_workspace, local_buffer, ranks, ranks * experts_per_rank,
                                   num_max_tokens_per_rank, topk, num_cus, false);
        slices = hcu::slice_sym_buffers(ipc_workspace, local_buffer, ranks, ranks * experts_per_rank,
                                        num_max_tokens_per_rank, topk, hidden, intermediate,
                                        num_cus, false, true);
    }
    __syncthreads();

    auto map_peer = [&](void* pointer, uint32_t rank) {
        return static_cast<uint8_t*>(pointer) + peer_delta[rank];
    };

    // Dedicated decode-only scratch: [0,64) source token counts, [64,128)
    // peer pointer deltas, [128,..) the route table.
    auto* source_count_cache = slices.decode_route_buffer.get_data_buffer<uint32_t>(0);
    auto* peer_delta_cache = reinterpret_cast<int64_t*>(source_count_cache + 16);
    auto* routes = reinterpret_cast<uint64_t*>(reinterpret_cast<uint8_t*>(source_count_cache) + 128);

    // Phase 0: Publish runtime token count + cross-rank handshake + reset atomic tickets.
    if (block == 0) {
        for (uint32_t e = threadIdx.x; e < experts_per_rank; e += blockDim.x)
            *workspace.get_expert_recv_count_sum_ptr(e) = 0;
        if (threadIdx.x == 0) {
            *hcu::get_runtime_num_tokens_ptr(sym_buffer, ranks) = num_tokens;
            *workspace.template get_grid_sync_count_ptr<1>() = 0u;  // l1_ticket
            *workspace.template get_grid_sync_count_ptr<2>() = 0u;  // l2_ticket
        }
        __syncthreads();
        hcu::rank_barrier(signal_buffers, rank_idx, static_cast<int>(ranks), 1);
        if (threadIdx.x < ranks) {
            auto** peers = hcu::get_peer_buffer_ptrs(sym_buffer);
            auto* peer = peers[threadIdx.x];
            source_count_cache[threadIdx.x] = *hcu::get_runtime_num_tokens_ptr(peer, ranks);
            peer_delta_cache[threadIdx.x] = reinterpret_cast<intptr_t>(peer) -
                                            reinterpret_cast<intptr_t>(peers[rank_idx]);
        }
    }
    phase_grid_barrier(workspace.template get_grid_sync_count_ptr<0>(), num_blocks);

    if (threadIdx.x < ranks) {
        source_counts[threadIdx.x] = source_count_cache[threadIdx.x];
        peer_delta[threadIdx.x] = peer_delta_cache[threadIdx.x];
    }
    __syncthreads();

    const uint32_t source_count = lane < ranks ? source_counts[lane] : 0;
    const uint32_t source_inclusive = phase_inclusive_sum(source_count);
    const uint32_t source_start = source_inclusive - source_count;
    const uint32_t total_source_tokens = __shfl(source_inclusive, hcu::kWarpSize - 1, hcu::kWarpSize);

    // Phase 1: Build route table with relaxed per-expert ordinals.
    for (uint32_t index = block + wave * num_blocks; index < total_source_tokens; index += num_blocks * Waves) {
        const auto source = phase_source_token(index, source_start, source_count, ranks);
        const uint64_t route_base =
            (static_cast<uint64_t>(source.rank) * num_max_tokens_per_rank + source.token) * topk;
        if (lane < topk) {
            auto* source_ids = reinterpret_cast<const int64_t*>(map_peer(
                slices.input_topk_idx_buffer.get_data_buffer(source.token), source.rank));
            const int64_t expert = source_ids[lane] - static_cast<int64_t>(rank_idx) * experts_per_rank;
            uint64_t descriptor = UINT64_MAX;
            if (expert >= 0 && expert < static_cast<int64_t>(experts_per_rank)) {
                auto* count = reinterpret_cast<uint32_t*>(workspace.get_expert_recv_count_sum_ptr(expert));
                const uint32_t ordinal = __hip_atomic_fetch_add(
                    count, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                descriptor = (static_cast<uint64_t>(expert) << 32) | ordinal;
            }
            routes[route_base + lane] = descriptor;
        }
    }
    phase_grid_barrier(workspace.template get_grid_sync_count_ptr<0>(), num_blocks);

    // Load per-expert counts into 1 or 2 warp64 slots (reused across Phases 2..5).
    uint32_t exp_count[2]{0, 0};
    exp_count[0] = lane < experts_per_rank
                       ? static_cast<uint32_t>(*workspace.get_expert_recv_count_sum_ptr(lane))
                       : 0;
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

    // L2-cached per-group completion flags (reuses unused slices.l2_sf_buffer).
    auto* l1_done_cnt = slices.l2_sf_buffer.get_data_buffer<uint32_t>(0);
    auto* l2_group_ready = l1_done_cnt + total_groups;
    if (block == 0) {
        for (uint32_t g = threadIdx.x; g < total_groups * 2u; g += blockDim.x)
            l1_done_cnt[g] = 0u;
    }

    auto get_pool_start = [&](uint32_t expert) -> uint32_t {
        if (!two_slot) {
            return __shfl(exp_pool_start[0], expert, hcu::kWarpSize);
        }
        return expert < 64u
                   ? __shfl(exp_pool_start[0], expert, hcu::kWarpSize)
                   : __shfl(exp_pool_start[1], expert - 64u, hcu::kWarpSize);
    };

    // Phase 2: Source-driven FP8 token pull & fan-out to local experts.
    {
        using Vector = int32_t __attribute__((vector_size(16)));
        for (uint32_t index = block + wave * num_blocks; index < total_source_tokens; index += num_blocks * Waves) {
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
            Vector values[hidden / (16 * hcu::kWarpSize)];
            float scale = 0.0f;
            if (lane == 0) scale = __builtin_nontemporal_load(input_scale);
            #pragma unroll
            for (uint32_t i = 0; i < hidden / (16 * hcu::kWarpSize); ++i)
                values[i] = __builtin_nontemporal_load(input + lane + i * hcu::kWarpSize);

            #pragma unroll
            for (uint32_t k = 0; k < topk; ++k) {
                const uint32_t lower = __shfl(static_cast<uint32_t>(destination_route), k, hcu::kWarpSize);
                const uint32_t upper = __shfl(static_cast<uint32_t>(destination_route >> 32), k, hcu::kWarpSize);
                const uint64_t destination = (static_cast<uint64_t>(upper) << 32) | lower;
                if (destination == UINT64_MAX) continue;
                const uint32_t expert = static_cast<uint32_t>(destination >> 32);
                const uint32_t ordinal = static_cast<uint32_t>(destination);
                const uint32_t output_row = get_pool_start(expert) + ordinal;
                auto* output = reinterpret_cast<Vector*>(slices.l1_token_buffer.get_data_buffer(output_row));
                #pragma unroll
                for (uint32_t i = 0; i < hidden / (16 * hcu::kWarpSize); ++i)
                    __builtin_nontemporal_store(values[i], output + lane + i * hcu::kWarpSize);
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
    phase_grid_barrier(workspace.template get_grid_sync_count_ptr<0>(), num_blocks);

    // Phase 3 + 4 + 5: Barrier-free dynamic atomic ticket pipeline
    //   L1 GEMM (group-major) -> last col tile of group quantizes in-place (hot L2) -> L2 GEMM + Direct PeerStore.
    // Eliminates BOTH whole-grid barriers between L1, Quant, and L2, and eliminates static skew stragglers.
    {
        __shared__ uint32_t s_l1_ticket;
        __shared__ uint32_t s_l2_ticket;
        __shared__ uint32_t s_group_done;
        __shared__ uint16_t* peer_row_ptrs[2][rows];

        constexpr uint32_t kL1ColTiles = (2 * intermediate) / kG1Columns;
        constexpr uint32_t kL2ColTiles = hidden / kG2Columns;
        constexpr uint64_t kL1ExpertBytes = static_cast<uint64_t>(2 * intermediate) * (hidden / 2);
        constexpr uint64_t kL2ExpertBytes = static_cast<uint64_t>(hidden) * (intermediate / 2);
        const uint32_t total_l1 = total_groups * kL1ColTiles;
        const uint32_t total_l2 = total_groups * kL2ColTiles;
        uint32_t* l1_ticket_ptr = workspace.template get_grid_sync_count_ptr<1>();
        uint32_t* l2_ticket_ptr = workspace.template get_grid_sync_count_ptr<2>();

        // Stage A: Dynamic L1 GEMM + in-place 32-lane subwarp quantization by the group's tail CTA.
        while (true) {
            if (threadIdx.x == 0)
                s_l1_ticket = __hip_atomic_fetch_add(l1_ticket_ptr, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            __syncthreads();
            const uint32_t index = s_l1_ticket;
            if (index >= total_l1) break;

            const auto gemm_tile = phase_gemm_tile_group_major<rows, kG1Columns, 2 * intermediate>(
                index, experts_per_rank, exp_count, exp_pool_start, exp_group_start, slot0_groups);
            wfp4a8_decode_tile<rows, 2 * intermediate, hidden, kG1Columns, true, Waves, 1>(
                reinterpret_cast<const char*>(slices.l1_token_buffer.get_data_buffer(gemm_tile.pool_row)),
                slices.l1_sf_buffer.get_data_buffer<float>(gemm_tile.pool_row),
                l1_weights + static_cast<uint64_t>(gemm_tile.expert) * kL1ExpertBytes,
                l1_scales + static_cast<uint64_t>(gemm_tile.expert) * (2 * intermediate),
                static_cast<int>(gemm_tile.column),
                static_cast<int>(gemm_tile.valid_rows),
                scratch,
                slices.decode_l1_activation_buffer.get_data_buffer<uint16_t>(gemm_tile.pool_row),
                nullptr,
                activation_clamp,
                fast_math);

            __syncthreads();
            __threadfence();
            if (threadIdx.x == 0) {
                s_group_done = __hip_atomic_fetch_add(
                    l1_done_cnt + gemm_tile.group_id, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) + 1u;
            }
            __syncthreads();

            if (s_group_done == kL1ColTiles) {
                // Invalidate TCP L1 so all waves read fresh L1 BF16 outputs written by other CUs.
                asm volatile("buffer_wbinvl1_vol" ::: "memory");
                const uint32_t subwarp = threadIdx.x >> 5;
                constexpr uint32_t kSubwarps = Waves * 2u;
                for (uint32_t r = subwarp; r < gemm_tile.valid_rows; r += kSubwarps) {
                    const uint32_t row_idx = gemm_tile.pool_row + r;
                    quantize_decode_l1_row_fp8_32<intermediate>(
                        slices.decode_l1_activation_buffer.get_data_buffer<uint16_t>(row_idx),
                        slices.l2_token_buffer.get_data_buffer<uint8_t>(row_idx),
                        slices.decode_l2_sf_buffer.get_data_buffer<float>(row_idx));
                }
                __syncthreads();
                __threadfence();
                if (threadIdx.x == 0) {
                    __hip_atomic_store(
                        l2_group_ready + gemm_tile.group_id, 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
                }
                __syncthreads();
            }
        }
        __syncthreads();

        // Stage B: Dynamic L2 GEMM + Direct PeerStore (immediately enters once L1 tickets drain).
        uint32_t iter = 0;
        while (true) {
            if (threadIdx.x == 0)
                s_l2_ticket = __hip_atomic_fetch_add(l2_ticket_ptr, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            __syncthreads();
            const uint32_t index = s_l2_ticket;
            if (index >= total_l2) break;

            const auto gemm_tile = phase_gemm_tile_group_major<rows, kG2Columns, hidden>(
                index, experts_per_rank, exp_count, exp_pool_start, exp_group_start, slot0_groups);

            // Wave 0 warms the first K128 weight packet only on a pending
            // group. DMA targets retired scratch: no weight-result VGPRs.
            // Keep this predicate out of the register-heavy L1 live range.
            uint32_t prefetch_wave = wave;
            asm volatile("" : "+s"(prefetch_wave));
            if (prefetch_wave == 0) {
                const auto* ready_ptr = l2_group_ready + gemm_tile.group_id;
                const uint32_t ready = __builtin_amdgcn_readfirstlane(__hip_atomic_load(
                    ready_ptr, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT));
                if (ready == 0u) {
                    const auto weights = make_buffer_resource(
                        l2_weights + static_cast<uint64_t>(gemm_tile.expert) * kL2ExpertBytes,
                        kL2ExpertBytes);
                    // Keep address temporaries inside the pending branch.
                    uint32_t lane_offset = lane * 16;
                    asm volatile("" : "+v"(lane_offset));
                    #pragma unroll
                    for (uint32_t stripe = 0; stripe < 2; ++stripe) {
                        #pragma unroll
                        for (uint32_t n = 0; n < kG2Columns / 32; ++n) {
                            const uint32_t offset =
                                __builtin_amdgcn_readfirstlane(
                                    (stripe * (hidden / 32) + gemm_tile.column / 32 + n) * 1024);
                            __builtin_amdgcn_raw_buffer_load_lds(
                                weights, (__attribute__((address_space(3))) int*)scratch,
                                16, lane_offset, offset, 0, 0);
                        }
                    }
                    // Scalar polling has an independent LGKM counter, so it
                    // cannot drain the outstanding VMEM prefetches. The final
                    // acquire retains the producer/consumer ordering contract.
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
                    // Drain only after readiness, before scratch can be reused.
                    wait_global();
                }
            }
            uint16_t** cur_peer_ptrs = peer_row_ptrs[iter & 1u];
            if (threadIdx.x < gemm_tile.valid_rows) {
                const auto metadata = *workspace.get_token_src_metadata_ptr(gemm_tile.pool_row + threadIdx.x);
                cur_peer_ptrs[threadIdx.x] = reinterpret_cast<uint16_t*>(map_peer(
                    slices.combine_token_buffer.get_data_buffer(metadata.token_idx, metadata.topk_idx),
                    metadata.rank_idx));
            }
            __syncthreads();
            asm volatile("buffer_wbinvl1_vol" ::: "memory");

            wfp4a8_decode_tile<rows, hidden, intermediate, kG2Columns, false, Waves, 1>(
                reinterpret_cast<const char*>(slices.l2_token_buffer.get_data_buffer(gemm_tile.pool_row)),
                slices.decode_l2_sf_buffer.get_data_buffer<float>(gemm_tile.pool_row),
                l2_weights + static_cast<uint64_t>(gemm_tile.expert) * kL2ExpertBytes,
                l2_scales + static_cast<uint64_t>(gemm_tile.expert) * hidden,
                static_cast<int>(gemm_tile.column),
                static_cast<int>(gemm_tile.valid_rows),
                scratch,
                nullptr,
                cur_peer_ptrs,
                activation_clamp,
                fast_math);
            __syncthreads();
            ++iter;
        }
    }

    // Fused completion barrier: drain peer stores, reset local counts, rank handshake.
    __threadfence_system();
    phase_complete_ranks(
        workspace.template get_grid_sync_count_ptr<0>(),
        workspace, signal_buffers, static_cast<uint32_t>(rank_idx),
        num_blocks, experts_per_rank, ranks);

    // Phase 6: Weighted BF16 combine across topk experts.
    for (uint32_t job = block * Waves + wave;
         job < static_cast<uint32_t>(num_tokens) * kCombineChunks;
         job += num_blocks * Waves) {
        const uint32_t token = job / kCombineChunks;
        const uint32_t chunk = job % kCombineChunks;
        const auto* expert_ids = slices.input_topk_idx_buffer.get_data_buffer<int64_t>(token);
        float weights[topk];
        #pragma unroll
        for (uint32_t k = 0; k < topk; ++k)
            weights[k] = slices.input_topk_weights_buffer.get_data_buffer<float>(token)[k];
        float values[8]{};
        #pragma unroll
        for (uint32_t k = 0; k < topk; ++k) {
            if (expert_ids[k] < 0 || expert_ids[k] >= ranks * experts_per_rank)
                continue;
            const auto* input = reinterpret_cast<const int4*>(
                slices.combine_token_buffer.get_data_buffer(token, k));
            const int4 packed = input[chunk * hcu::kWarpSize + lane];
            const auto* elements = reinterpret_cast<const hip_bfloat16*>(&packed);
            #pragma unroll
            for (uint32_t c = 0; c < 8; ++c)
                values[c] += weights[k] * static_cast<float>(elements[c]);
        }
        int4 result;
        auto* elements = reinterpret_cast<hip_bfloat16*>(&result);
        #pragma unroll
        for (uint32_t c = 0; c < 8; ++c) elements[c] = hip_bfloat16(values[c]);
        reinterpret_cast<int4*>(y + token * hidden)[chunk * hcu::kWarpSize + lane] = result;
    }
#endif  // defined(__gfx938__)
}

}  // namespace deep_gemm::mega::wfp4a8
