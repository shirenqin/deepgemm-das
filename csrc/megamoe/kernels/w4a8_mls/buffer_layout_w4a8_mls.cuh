// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT

#pragma once

// Dynamic buffer layouts for gfx938 W4A8 MLS zero-grid-sync MegaMoE:
//   - 2-slot Uncached P2P IPC/Fabric ring (slot = (epoch - 1) & 1)
//   - 2-slot Combine P2P ring (cached IPC on single-node, uncached Fabric on multi-node)
//   - 1 uncached P2P HangFixMailbox per rank (retired_epoch)
//   - 1 single-buffered local work buffer (regular hipMalloc, L2-cached)

#include <cstdint>
#include <hip/hip_runtime.h>

namespace deep_gemm::mega::w4a8_mls {

static constexpr int kMaxRanks   = 32;
static constexpr int kMaxEPR     = 128;
static constexpr int kMaxETot    = 1024;
static constexpr int kMaxTopk    = 32;
static constexpr int kBarrierTag = 1024;

// Bit-packing for send_packed and l1_meta (uint32_t):
//   bits [0..4]   : dst_k   in [0, 31]     (supports topk in [1, 32])
//   bits [5..21]  : dst_tok in [0, 131071] (supports t_max <= 131072)
//   bits [22..31] : dst_r   in [0, 1023]   (supports kMaxRanks = 32)
static constexpr uint32_t kMetaKMask     = 31u;
static constexpr uint32_t kMetaTokShift  = 5u;
static constexpr uint32_t kMetaTokMask   = 0x1ffffu;
static constexpr uint32_t kMetaRankShift = 22u;

__host__ __device__ static inline uint64_t align256_u64(uint64_t v) {
    return (v + 255ull) & ~255ull;
}

__host__ __device__ static inline uint32_t get_mls_max_pool_tokens(
    uint32_t num_ranks,
    uint32_t num_max_tokens_per_rank,
    uint32_t num_topk,
    uint32_t num_experts_per_rank)
{
    const uint32_t max_recv = num_ranks * num_max_tokens_per_rank;
    const uint32_t eff_topk = num_topk < num_experts_per_rank ? num_topk : num_experts_per_rank;
    const uint32_t raw = max_recv * eff_topk + num_experts_per_rank * 127u;
    const uint32_t aligned = ((raw + 127u) / 128u) * 128u;
    return aligned < 128u ? 128u : aligned;
}

struct alignas(256) HangFixMailbox {
    uint64_t retired_epoch;
    uint64_t pad[31];
};

enum HfWord : int {
    HF_ENTRY_ID    = 0,
    HF_P0_TICKET   = 1,
    HF_P0_DONE     = 2,
    HF_P1_READY    = 3,
    HF_SP_TICKET   = 4,
    HF_SP_DONE     = 5,
    HF_PULL_READY  = 6,
    HF_PULL_TICKET = 7,
    HF_L2_DONE     = 8,
    HF_SC_TICKET   = 9,
    HF_SC_DONE     = 10,
    HF_COMB_READY  = 11,
    HF_K3_TICKET   = 12,
    HF_EXITED      = 13,
    HF_TOT_BLKS    = 14,
    HF_RECV_TOT    = 15
};

// Offsets inside each Uncached P2P IPC/Fabric slot (identical on all ranks)
struct UncachedIpcOffsets {
    uint64_t off_signals;       // int32_t[8 * kMaxRanks]
    uint64_t off_recv_src_off;  // uint32_t[num_ranks * epr]
    uint64_t off_recv_cnt;      // uint32_t[num_ranks * epr]
    uint64_t off_send_packed;   // uint32_t[T_max * topk]
    uint64_t off_in_sfrsum;     // uint64_t[T_max] (lo32=float sf, hi32=int32 rsum)
    uint64_t off_in_sf;         // float[T_max] (plain fp32 mirror for SymmBuffer.x_sf)
    uint64_t off_in_i8;         // int8_t[T_max * H]
    uint64_t off_in_topk_idx;   // int64_t[T_max * topk]
    uint64_t off_in_topk_w;     // float[T_max * topk]
    // Optional Direct Peer Push inbox (non-zero when t_max <= 256):
    //   Eliminates local IPC staging, CTA0 histogram/prefix/barrier-0, and P2P pull.
    uint32_t push_max_recv;     // worst-case rows per local expert = num_ranks * t_max
    uint64_t off_push_cnt;      // uint32_t[epr]
    uint64_t off_push_meta;     // uint4[epr * push_max_recv] (sf, rsum, weight, meta_u32)
    uint64_t off_push_data;     // int8_t[epr * push_max_recv * hidden]
    uint64_t total_bytes;

    __host__ __device__ static inline UncachedIpcOffsets compute(
        uint32_t num_ranks, uint32_t epr, uint32_t t_max, uint32_t topk, uint32_t hidden)
    {
        UncachedIpcOffsets o{};
        const uint64_t etot = uint64_t(num_ranks) * uint64_t(epr);
        uint64_t cur = 0;
        o.off_signals = cur;
        cur = align256_u64(cur + uint64_t(8 * kMaxRanks) * sizeof(int32_t));
        o.off_recv_src_off = cur;
        cur = align256_u64(cur + etot * sizeof(uint32_t));
        o.off_recv_cnt = cur;
        cur = align256_u64(cur + etot * sizeof(uint32_t));
        o.off_send_packed = cur;
        cur = align256_u64(cur + uint64_t(t_max) * topk * sizeof(uint32_t));
        o.off_in_sfrsum = cur;
        cur = align256_u64(cur + uint64_t(t_max) * sizeof(uint64_t));
        o.off_in_sf = cur;
        cur = align256_u64(cur + uint64_t(t_max) * sizeof(float));
        o.off_in_i8 = cur;
        cur = align256_u64(cur + uint64_t(t_max) * hidden * sizeof(int8_t));
        o.off_in_topk_idx = cur;
        cur = align256_u64(cur + uint64_t(t_max) * topk * sizeof(int64_t));
        o.off_in_topk_w = cur;
        cur = align256_u64(cur + uint64_t(t_max) * topk * sizeof(float));
        o.push_max_recv = (t_max <= 256u) ? (num_ranks * t_max) : 0u;
        if (o.push_max_recv > 0u) {
            const uint64_t push_rows = uint64_t(epr) * uint64_t(o.push_max_recv);
            o.off_push_cnt = cur;
            cur = align256_u64(cur + uint64_t(epr) * sizeof(uint32_t));
            o.off_push_meta = cur;
            cur = align256_u64(cur + push_rows * sizeof(uint4));
            o.off_push_data = cur;
            cur = align256_u64(cur + push_rows * uint64_t(hidden) * sizeof(int8_t));
        }
        o.total_bytes = cur;
        return o;
    }
};

// Offsets inside each Combine P2P slot (identical on all ranks)
struct CombineIpcOffsets {
    uint64_t off_comb_i8;   // int8_t[T_max * topk * H]
    uint64_t off_comb_sc;   // float[T_max * topk * (H / 256)]
    uint64_t total_bytes;

    __host__ __device__ static inline CombineIpcOffsets compute(
        uint32_t t_max, uint32_t topk, uint32_t hidden)
    {
        CombineIpcOffsets o{};
        const uint64_t n_blk_l2 = hidden / 256u;
        uint64_t cur = 0;
        o.off_comb_i8 = cur;
        cur = align256_u64(cur + uint64_t(t_max) * topk * hidden * sizeof(int8_t));
        o.off_comb_sc = cur;
        cur = align256_u64(cur + uint64_t(t_max) * topk * n_blk_l2 * sizeof(float));
        // Reserve Direct BF16 Combine space for PD-separated Decode capacities (t_max <= 256).
        // For larger t_max (PD-colocated), INT8-Blk256 already occupies >= 2x of any T <= 128 BF16 payload.
        const uint64_t bf16_decode_bytes = (t_max <= 256u)
            ? align256_u64(uint64_t(t_max) * topk * hidden * sizeof(uint16_t))
            : 0ull;
        o.total_bytes = (cur > bf16_decode_bytes) ? cur : bf16_decode_bytes;
        return o;
    }
};

// Fixed-size header placed at offset 0 of the single-buffered local work buffer.
// Dynamically sized arrays follow immediately at 256-byte aligned offsets.
struct alignas(256) LocalWorkHeader {
    uint32_t send_cnt[kMaxETot];
    uint32_t send_off[kMaxETot + 1];
    uint32_t send_cur[kMaxETot];
    alignas(64) int32_t  exp_cnt[kMaxEPR];
    alignas(64) int32_t  exp_row128[kMaxEPR];
    alignas(64) int32_t  exp_blk_pref[kMaxEPR + 1];
    alignas(64) uint64_t phase_args[24];
    alignas(64) uint32_t hf_words[16];
    uint32_t ticket_l1;
    uint32_t ticket_l2;
    uint32_t req_head;
    uint32_t q_all_done;
    uint32_t prep_quant_done;  // D-A2: fused decode inline-preprocess row completion counter
    uint32_t prep_arrive;      // D-A2: fused decode entry role-election ticket (reset at last exit)
    // Dynamic pool pointers (populated once at init from local_base)
    uint32_t* blk_arrived;    // [max_blks]
    uint32_t* l1_done;        // [max_blks]
    uint32_t* q_done;         // [max_blks]
    uint32_t* l1_meta;        // [max_pool]
    uint64_t* l1_a_sfrsum;    // [max_pool]
    int8_t*   l1_a_i8;        // [max_pool * H]
    uint16_t* bf16_buf;       // [max_pool * IH]
    int8_t*   q_buf;          // [max_pool * IH]
    uint64_t* qs_sfrsum;      // [max_pool]
    float*    local_comb_sc;  // [max_pool * (H / 256)]
    uint32_t  max_blks;
    uint32_t  max_pool;
    // Device-managed 2-slot P2P ring table (enables CUDA Graph capture & replay)
    uint64_t               device_epoch;
    uint8_t*               slot_my_u[2];
    uint8_t* const*        slot_peers_u[2];
    uint8_t* const*        slot_peers_c[2];
    const uint8_t*         slot_my_c[2];
    HangFixMailbox* const* peers_mb;
    HangFixMailbox*        my_mb;
};

struct LocalWorkOffsets {
    uint64_t off_blk_arrived;
    uint64_t off_l1_done;
    uint64_t off_q_done;
    uint64_t off_l1_meta;
    uint64_t off_l1_a_sfrsum;
    uint64_t off_l1_a_i8;
    uint64_t off_bf16_buf;
    uint64_t off_q_buf;
    uint64_t off_qs_sfrsum;
    uint64_t off_local_comb_sc;
    uint64_t total_bytes;
    uint32_t max_pool;
    uint32_t max_blks;

    __host__ __device__ static inline LocalWorkOffsets compute(
        uint32_t num_ranks, uint32_t epr, uint32_t t_max,
        uint32_t topk, uint32_t hidden, uint32_t ih)
    {
        LocalWorkOffsets o{};
        o.max_pool = get_mls_max_pool_tokens(num_ranks, t_max, topk, epr);
        o.max_blks = o.max_pool / 128u;
        const uint64_t n_blk_l2 = hidden / 256u;
        uint64_t cur = align256_u64(sizeof(LocalWorkHeader));
        o.off_blk_arrived = cur;
        cur = align256_u64(cur + uint64_t(o.max_blks) * sizeof(uint32_t));
        o.off_l1_done = cur;
        cur = align256_u64(cur + uint64_t(o.max_blks) * sizeof(uint32_t));
        o.off_q_done = cur;
        cur = align256_u64(cur + uint64_t(o.max_blks) * sizeof(uint32_t));
        o.off_l1_meta = cur;
        cur = align256_u64(cur + uint64_t(o.max_pool) * sizeof(uint32_t));
        o.off_l1_a_sfrsum = cur;
        cur = align256_u64(cur + uint64_t(o.max_pool) * sizeof(uint64_t));
        o.off_l1_a_i8 = cur;
        cur = align256_u64(cur + uint64_t(o.max_pool) * hidden * sizeof(int8_t));
        o.off_bf16_buf = cur;
        cur = align256_u64(cur + uint64_t(o.max_pool) * ih * sizeof(uint16_t));
        o.off_q_buf = cur;
        cur = align256_u64(cur + uint64_t(o.max_pool) * ih * sizeof(int8_t));
        o.off_qs_sfrsum = cur;
        cur = align256_u64(cur + uint64_t(o.max_pool) * sizeof(uint64_t));
        o.off_local_comb_sc = cur;
        cur = align256_u64(cur + uint64_t(o.max_pool) * n_blk_l2 * sizeof(float));
        o.total_bytes = cur;
        return o;
    }
};

}  // namespace deep_gemm::mega::w4a8_mls
