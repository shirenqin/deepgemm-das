// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT

#pragma once

// Push-based compact buffer layout dedicated to WFP4A8 Decode.
//
// Compared to the legacy Pull layout:
//   1. Input buffers (input_token, input_sf, input_topk_idx, input_topk_weights)
//      are LOCAL-ONLY (L2-cached hipMalloc) — no remote rank ever pulls them.
//      Preprocess writes to L2-cached memory and the Push phase reads with L2 hits.
//   2. IPC (sym_buffer, uncached) holds only true cross-rank write targets:
//        - push_exp_recv_count[kMaxEPR]: per-expert atomic receive counters
//        - push_l1_token_buffer[epr * max_recv_per_expert, hidden]: contiguous per-expert FP8 rows
//        - push_l1_sf_buffer[epr * max_recv_per_expert]: per-row FP32 activation scales
//        - push_meta_buffer[epr * max_recv_per_expert]: packed u64 {src_tok, src_rank, topk_k}
//        - combine_token_buffer[num_topk, num_max_tokens_per_rank, hidden]: BF16 L2 peer outputs
//   3. Local L1->L2 intermediate buffers (l2_token, decode_l2_sf)
//      remain compact (pool_tokens = align64(R * T_max * min(topk, epr))) in L2-cached memory.
//   4. Eliminates decode_route_buffer, matched_jobs, group_arrived, and ready_groups.

#include <cstdint>
#include "../buffer_layout.cuh"

namespace deep_gemm::mega::wfp4a8_decode {

static constexpr int kDecodeMaxTokens = 512;
static constexpr uint32_t kPushMaxExpertsPerRank = 128u;
static constexpr uint32_t kMaxSplitL1Tiles = 256u;
// Max FP32 partial bytes per BM=16 L1 tile (16 rows * 512 cols * 4 B = 32 KiB).
static constexpr uint64_t kSplitL1TileFloats = 16u * 512u;
static constexpr uint64_t kSplitL1BufBytes =
    static_cast<uint64_t>(kMaxSplitL1Tiles) * kSplitL1TileFloats * sizeof(float);
static constexpr uint64_t kPushGridSyncBytes =
    hcu::HCUMegaMoeWorkspace<>::kNumGridSyncBytes;

__host__ __device__ static inline
uint32_t get_compact_pool_tokens(
    const uint32_t num_ranks,
    const uint32_t num_experts,
    const uint32_t num_max_tokens_per_rank,
    const uint32_t num_topk) {
    const uint32_t epr = (num_ranks > 0u) ? (num_experts / num_ranks) : num_experts;
    const uint32_t eff_topk = (num_topk < epr) ? num_topk : epr;
    const uint64_t max_routed =
        static_cast<uint64_t>(num_ranks) * num_max_tokens_per_rank * eff_topk;
    const uint64_t clamped = max_routed > 0u ? max_routed : 64u;
    return static_cast<uint32_t>(hcu::align_u64(clamped, 64u));
}

__host__ __device__ static inline
uint32_t get_push_max_recv_per_expert(
    const uint32_t num_ranks,
    const uint32_t num_max_tokens_per_rank) {
    const uint64_t n = static_cast<uint64_t>(num_ranks) * num_max_tokens_per_rank;
    return static_cast<uint32_t>(n > 0u ? n : 1u);
}

__host__ __device__ static inline
uint32_t get_compact_max_groups(
    const uint32_t num_ranks,
    const uint32_t num_experts,
    const uint32_t num_max_tokens_per_rank,
    const uint32_t num_topk) {
    const uint32_t epr = (num_ranks > 0u) ? (num_experts / num_ranks) : num_experts;
    const uint32_t pool_tokens =
        get_compact_pool_tokens(num_ranks, num_experts, num_max_tokens_per_rank, num_topk);
    // Worst-case groups at minimum BM=16.
    return epr + ((pool_tokens + 15u) / 16u);
}

__host__ __device__ static inline
uint64_t get_compact_sync_bytes(
    const uint32_t num_ranks,
    const uint32_t num_experts,
    const uint32_t num_max_tokens_per_rank,
    const uint32_t num_topk) {
    const uint64_t max_groups =
        get_compact_max_groups(num_ranks, num_experts, num_max_tokens_per_rank, num_topk);
    // l1_done_cnt[max_groups] + l2_group_ready[max_groups] + epoch_scratch[16]
    // + l1_split_cnt[kMaxSplitL1Tiles] + l1_split_ready[kMaxSplitL1Tiles]
    const uint64_t words = 2u * max_groups + 16u + 2u * kMaxSplitL1Tiles;
    return hcu::align_u64(words * sizeof(uint32_t), 128u);
}

struct Wfp4a8PushIpcSlices {
    uint32_t* exp_recv_count;   // [kPushMaxExpertsPerRank]
    uint8_t*  l1_token_base;    // [epr * max_recv_per_expert, hidden] FP8
    float*    l1_sf_base;       // [epr * max_recv_per_expert] FP32
    uint64_t* meta_base;        // [epr * max_recv_per_expert] packed {tok:32, rank:8, k:8}
    uint32_t  max_recv_per_expert;
};

__host__ __device__ static inline
uint64_t get_wfp4a8_decode_ipc_buffer_total_bytes(
    const uint32_t num_ranks,
    const uint32_t num_experts,
    const uint32_t num_max_tokens_per_rank,
    const uint32_t num_topk,
    const uint32_t hidden,
    const uint32_t /*intermediate_hidden*/) {
    const uint32_t epr = (num_ranks > 0u) ? (num_experts / num_ranks) : num_experts;
    const uint32_t max_recv = get_push_max_recv_per_expert(num_ranks, num_max_tokens_per_rank);
    const uint64_t total_slots = static_cast<uint64_t>(epr) * max_recv;

    uint64_t offset = hcu::ipc_header_bytes(num_ranks);
    offset = hcu::align_u64(offset, 128u);
    offset = hcu::align_u64(offset + static_cast<uint64_t>(kPushMaxExpertsPerRank) * sizeof(uint32_t), 128u);
    offset = hcu::align_u64(offset + total_slots * hidden, 128u);
    offset = hcu::align_u64(offset + total_slots * sizeof(float), 128u);
    offset = hcu::align_u64(offset + total_slots * sizeof(uint64_t), 128u);
    offset = hcu::align_u64(
        offset + static_cast<uint64_t>(num_topk) * num_max_tokens_per_rank * (hidden * 2u), 128u);
    return offset;
}

__host__ __device__ static inline
uint64_t get_wfp4a8_decode_local_buffer_total_bytes(
    const uint32_t num_ranks,
    const uint32_t num_experts,
    const uint32_t num_max_tokens_per_rank,
    const uint32_t num_topk,
    const uint32_t hidden,
    const uint32_t intermediate_hidden,
    const uint32_t /*num_sms*/ = hcu::kNumSMs) {
    const uint32_t pool_tokens =
        get_compact_pool_tokens(num_ranks, num_experts, num_max_tokens_per_rank, num_topk);
    const uint64_t sync_bytes =
        get_compact_sync_bytes(num_ranks, num_experts, num_max_tokens_per_rank, num_topk);

    uint64_t offset = hcu::align_u64(kPushGridSyncBytes, 128u);
    // Local-only input buffers (written by preprocess, read by local Push with L2 hits)
    offset = hcu::align_u64(offset + static_cast<uint64_t>(num_max_tokens_per_rank) * hidden, 128u);
    offset = hcu::align_u64(offset + static_cast<uint64_t>(num_max_tokens_per_rank) * sizeof(float), 128u);
    offset = hcu::align_u64(
        offset + static_cast<uint64_t>(num_max_tokens_per_rank) * num_topk * sizeof(int64_t), 128u);
    offset = hcu::align_u64(
        offset + static_cast<uint64_t>(num_max_tokens_per_rank) * num_topk * sizeof(float), 128u);
    // Compact local L1->L2 intermediate buffers
    offset = hcu::align_u64(offset + static_cast<uint64_t>(pool_tokens) * intermediate_hidden, 128u);
    offset = hcu::align_u64(offset + sync_bytes, 128u);
    const uint64_t l2_groups = (intermediate_hidden + 127u) / 128u;
    offset = hcu::align_u64(offset + static_cast<uint64_t>(pool_tokens) * l2_groups * sizeof(float), 128u);
    // L2-cached scratch for Post-Push Dynamic L1 Split-K=2 FP32 partial accumulators (8 MiB).
    offset = hcu::align_u64(offset + kSplitL1BufBytes, 128u);
    return offset;
}

__host__ __device__ static inline
hcu::BufferSlices slice_wfp4a8_decode_buffers(
    uint8_t* sym_buffer_base,
    uint8_t* local_base,
    const uint32_t num_ranks,
    const uint32_t num_experts,
    const uint32_t num_max_tokens_per_rank,
    const uint32_t num_topk,
    const uint32_t hidden,
    const uint32_t intermediate_hidden,
    Wfp4a8PushIpcSlices* push_out = nullptr) {
    const uint32_t epr = (num_ranks > 0u) ? (num_experts / num_ranks) : num_experts;
    const uint32_t max_recv = get_push_max_recv_per_expert(num_ranks, num_max_tokens_per_rank);
    const uint64_t total_slots = static_cast<uint64_t>(epr) * max_recv;
    const uint32_t pool_tokens =
        get_compact_pool_tokens(num_ranks, num_experts, num_max_tokens_per_rank, num_topk);
    const uint64_t sync_bytes =
        get_compact_sync_bytes(num_ranks, num_experts, num_max_tokens_per_rank, num_topk);

    const hcu::DataLayout fp8_token_layout(hidden);
    const hcu::DataLayout bf16_token_layout(hidden * 2u);
    const hcu::DataLayout fp8_intermediate_token_layout(intermediate_hidden);
    const hcu::DataLayout fp8_sf_layout(sizeof(float), false);
    const hcu::DataLayout input_topk_idx_layout(num_topk * sizeof(int64_t), false);
    const hcu::DataLayout input_topk_weights_layout(num_topk * sizeof(float), false);

    hcu::BufferSlices slices{};

    // --- IPC (P2P uncached) region ---
    uint64_t ipc_offset = hcu::align_u64(hcu::ipc_header_bytes(num_ranks), 128u);

    auto* exp_recv_cnt = reinterpret_cast<uint32_t*>(sym_buffer_base + ipc_offset);
    ipc_offset = hcu::align_u64(ipc_offset + static_cast<uint64_t>(kPushMaxExpertsPerRank) * sizeof(uint32_t), 128u);

    uint8_t* push_l1_tok = sym_buffer_base + ipc_offset;
    slices.l1_token_buffer = hcu::Buffer(
        fp8_token_layout, 1, static_cast<uint32_t>(total_slots), push_l1_tok);
    ipc_offset = hcu::align_u64(ipc_offset + total_slots * hidden, 128u);

    auto* push_l1_sf = reinterpret_cast<float*>(sym_buffer_base + ipc_offset);
    slices.l1_sf_buffer = hcu::Buffer(
        fp8_sf_layout, 1, static_cast<uint32_t>(total_slots), push_l1_sf);
    ipc_offset = hcu::align_u64(ipc_offset + total_slots * sizeof(float), 128u);

    auto* push_meta = reinterpret_cast<uint64_t*>(sym_buffer_base + ipc_offset);
    ipc_offset = hcu::align_u64(ipc_offset + total_slots * sizeof(uint64_t), 128u);

    slices.combine_token_buffer = hcu::Buffer(
        bf16_token_layout, num_topk, num_max_tokens_per_rank, sym_buffer_base + ipc_offset);

    if (push_out != nullptr) {
        push_out->exp_recv_count = exp_recv_cnt;
        push_out->l1_token_base = push_l1_tok;
        push_out->l1_sf_base = push_l1_sf;
        push_out->meta_base = push_meta;
        push_out->max_recv_per_expert = max_recv;
    }

    // --- Local (L2-cached) region ---
    uint64_t local_offset = hcu::align_u64(kPushGridSyncBytes, 128u);

    slices.input_token_buffer = hcu::Buffer(
        fp8_token_layout, 1, num_max_tokens_per_rank, local_base + local_offset);
    local_offset = hcu::align_u64(local_offset + slices.input_token_buffer.get_num_bytes(), 128u);

    slices.input_sf_buffer = hcu::Buffer(
        fp8_sf_layout, 1, num_max_tokens_per_rank, local_base + local_offset);
    local_offset = hcu::align_u64(local_offset + slices.input_sf_buffer.get_num_bytes(), 128u);

    slices.input_topk_idx_buffer = hcu::Buffer(
        input_topk_idx_layout, 1, num_max_tokens_per_rank, local_base + local_offset);
    local_offset = hcu::align_u64(local_offset + slices.input_topk_idx_buffer.get_num_bytes(), 128u);

    slices.input_topk_weights_buffer = hcu::Buffer(
        input_topk_weights_layout, 1, num_max_tokens_per_rank, local_base + local_offset);
    local_offset = hcu::align_u64(local_offset + slices.input_topk_weights_buffer.get_num_bytes(), 128u);

    slices.l2_token_buffer = hcu::Buffer(
        fp8_intermediate_token_layout, 1, pool_tokens, local_base + local_offset);
    local_offset = hcu::align_u64(local_offset + slices.l2_token_buffer.get_num_bytes(), 128u);

    slices.l2_sf_buffer = hcu::Buffer(
        hcu::DataLayout(static_cast<uint32_t>(sync_bytes), false), 1, 1, local_base + local_offset);
    local_offset = hcu::align_u64(local_offset + sync_bytes, 128u);

    slices.l2_output_buffer = hcu::Buffer();
    slices.decode_route_buffer = hcu::Buffer();

    slices.decode_l1_activation_buffer = hcu::Buffer();

    const uint32_t l2_groups = (intermediate_hidden + 127u) / 128u;
    slices.decode_l2_sf_buffer = hcu::Buffer(
        hcu::DataLayout(l2_groups * static_cast<uint32_t>(sizeof(float)), false),
        1, pool_tokens, local_base + local_offset);
    local_offset = hcu::align_u64(local_offset + slices.decode_l2_sf_buffer.get_num_bytes(), 128u);

    // Reuse l2_output_buffer handle to carry L2-cached Split-K=2 FP32 partial scratch base.
    slices.l2_output_buffer = hcu::Buffer(
        hcu::DataLayout(static_cast<uint32_t>(kSplitL1TileFloats * sizeof(float)), false),
        1, kMaxSplitL1Tiles, local_base + local_offset);

    return slices;
}

}  // namespace deep_gemm::mega::wfp4a8_decode
