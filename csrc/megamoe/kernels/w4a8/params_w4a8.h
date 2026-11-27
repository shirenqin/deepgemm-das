#pragma once

// W4A8 MegaMoE 常量与工具。
//
// 复制自 mega-moe/megamoe/csrc/kernels/params.h（设备命名空间），为与 W8A8
// (namespace hcu, kernels/params.h) 共存做了三处隔离：
//   1. 命名空间改成 deep_gemm::mega::w4a8，与 hcu 版互不可见；
//   2. 去掉 W8A8 侧已有的 __managed__ 调试全局（dg_mega_*），避免跨 TU 重复定义；
//      W4A8 自己的调试级别用 dg_dbug_level_w4a8，只在本 TU 内定义；
//   3. 去掉本树未使用的 MegaMoeParams。
//
// 必须与 W8A8 的 kernels/params.h 保持区分的常量：
//   kMinCandidateBlockM = 8（W8A8 为 16）、kLCMCandidateBlockM = 384（W8A8 为 192）。
//   这两个决定 P_max 与 num_max_pool_blocks，host 分配与 kernel 必须用同一份。

#include <cstdint>
#include <hip/hip_runtime.h>

// ============================================================================
// Debug logging macros with levels.
// Define DG_MEGAMOE_DBUG=1 at compile time to enable diagnostics.
// The debug LEVEL is controlled at RUNTIME via the DG_DBUG_LEVEL env var
// (read by host, copied to a __constant__ symbol):
//   0 → no output
//   1 → TRACE only (stage value tracing for correctness debug)
//   2 → full debug (scheduling, hang detection, all metadata)
// When DG_MEGAMOE_DBUG=0, all printf calls compile to no-ops (release mode).
// ============================================================================
#ifndef DG_MEGAMOE_DBUG
#define DG_MEGAMOE_DBUG 0
#endif

#if DG_MEGAMOE_DBUG
// Runtime debug level for the W4A8 tree only. A separate symbol from the W8A8
// dg_dbug_level because both live in the same .so but in different TUs.
#include <cstdio>
__managed__ int dg_dbug_level_w4a8 = 2;

#define DG_TRACE_PRINTF(...)          do { if (dg_dbug_level_w4a8 >= 1) printf(__VA_ARGS__); } while(0)
#define DG_DBUG_PRINTF(...)           do { if (dg_dbug_level_w4a8 >= 2) printf(__VA_ARGS__); } while(0)
#define DG_DBUG_PRINTF_HOST(...)      do { if (dg_dbug_level_w4a8 >= 2) printf(__VA_ARGS__); } while(0)
#define DG_TRACE_PRINTF_IF(cond, ...) do { if (cond) { if (dg_dbug_level_w4a8 >= 1) printf(__VA_ARGS__); } } while(0)
#define DG_DBUG_PRINTF_IF(cond, ...)  do { if (cond) { if (dg_dbug_level_w4a8 >= 2) printf(__VA_ARGS__); } } while(0)
#else
#define DG_TRACE_PRINTF(...)          ((void)0)
#define DG_DBUG_PRINTF(...)           ((void)0)
#define DG_DBUG_PRINTF_HOST(...)      ((void)0)
#define DG_TRACE_PRINTF_IF(cond, ...) ((void)0)
#define DG_DBUG_PRINTF_IF(cond, ...)  ((void)0)
#endif

namespace deep_gemm::mega::w4a8 {

// Per-token source metadata for combine write-back (matches SM90 layout)
struct TokenSrcMetadata {
    uint32_t rank_idx;
    uint32_t token_idx;
    uint32_t topk_idx;
};

// SM90 candidate BLOCK_M values (kept for pool capacity calc compatibility)
static constexpr int kNumCandidateBlockMs = 7;
static constexpr int kCandidateBlockM[kNumCandidateBlockMs] = {8, 16, 32, 64, 96, 128, 192};
static constexpr int kMaxCandidateBlockM = 192;
static constexpr int kMinCandidateBlockM = 8;
static constexpr int kLCMCandidateBlockM = 384;

// HCU warp size
static constexpr int kWarpSize = 64;

// MFMA tile constants (from V1 gemm_channelwise_stage)
static constexpr int kMfmaM = 16;
static constexpr int kMfmaN = 16;
static constexpr int kMfmaK = 32;  // packed FP8: 32 bytes = 32 FP8 elements

// V1 GEMM config
static constexpr int kBlockM = 32;
static constexpr int kBlockN = 256;
static constexpr int kBlockK = 64;
static constexpr int kNumWarps = 4;
static constexpr int kWarpN = 16;
static constexpr int kNRepeat = kBlockN / (kNumWarps * kWarpN);  // = 4
static constexpr int kPipeStage = 2;

// Grid size: one block per CU (gfx938 has 64 CUs per SIMD, but we use SM count)
// This will be set at launch time.
static constexpr int kNumSMs = 64;  // default for BW1101

// Max bounds for runtime-sized arrays in scheduler/kernel.
// kNumExpertsPerRank and kNumRanks are runtime params (not template params),
// so we use these upper bounds for fixed-size per-lane arrays.
static constexpr int kMaxExpertsPerRank = 256;
static constexpr int kMaxExpertsPerLane  = (kMaxExpertsPerRank + 63) / 64;  // 4

// W4A8 scheduler per-lane expert-count cache cap: 2 slots/lane (<=128
// experts/rank, covering DeepSeek V4.1 EP8 48/rank and EP4 96/rank + EPLB
// 104/rank). Still saves half the static LDS vs kMaxExpertsPerLane=4.
// Host w4a8_mega_moe_launch guards num_experts_per_rank <= 64 * this cap.
static constexpr int kW4A8ExpertsPerLaneCap = 2;
static constexpr int kMaxRanks           = 128;
static constexpr int kMaxRanksPerLane    = (kMaxRanks + 63) / 64;            // 2

// Helper math functions
__host__ __device__ static inline uint32_t ceil_div_u32(uint32_t a, uint32_t b) {
    return (a + b - 1) / b;
}

__host__ __device__ static inline uint32_t align_u32(uint32_t value, uint32_t alignment) {
    return ((value + alignment - 1) / alignment) * alignment;
}

__host__ __device__ static inline uint64_t align_u64(uint64_t value, uint64_t alignment) {
    return ((value + alignment - 1) / alignment) * alignment;
}

__host__ __device__ static inline uint32_t constexpr_min(uint32_t a, uint32_t b) {
    return a < b ? a : b;
}

// Pool capacity (from SM90 layout/mega_moe.cuh:17-25).
// W4A8 variant: kMaxCandidateBlockM - 1 = 191 padding rows over a 384-aligned
// capacity. Do NOT substitute the W8A8 version (192 / 16) -- P_max and
// num_max_pool_blocks would disagree with the kernel.
__host__ __device__ static inline uint32_t get_num_max_pool_tokens(
    uint32_t num_ranks, uint32_t num_max_tokens_per_rank,
    uint32_t num_topk, uint32_t num_experts_per_rank) {
    const auto num_max_recv_tokens = num_ranks * num_max_tokens_per_rank;
    const auto num_max_experts_per_token = constexpr_min(num_topk, num_experts_per_rank);
    return align_u32(
        num_max_recv_tokens * num_max_experts_per_token +
            num_experts_per_rank * (static_cast<uint32_t>(kMaxCandidateBlockM) - 1),
        static_cast<uint32_t>(kLCMCandidateBlockM));
}

} // namespace deep_gemm::mega::w4a8
