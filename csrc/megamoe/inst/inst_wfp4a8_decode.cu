// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT

// WFP4A8 decode template instantiations and tactic registration.

#define DG_MEGA_EXTERN_DEVICE_GLOBALS 1

#include <cstddef>
#include <cstdint>
#include <utility>

#include <hip/hip_runtime.h>

#include "core/mega_moe_aot.h"
#include "core/mega_moe_registry.h"
#include "kernels/wfp4a8_decode/decode_kernel_wfp4a8.cuh"

namespace deep_gemm::mega {

namespace {

template <typename Problem, typename Tile>
struct Wfp4a8DecodeWrapper {
    static constexpr bool   kGenericShape = (Problem::kHidden == 0);
    static constexpr size_t kMinSmemBytes = 2 * Tile::kBM * Tile::kBK;
    static constexpr size_t kDefaultSmemBytes =
        ((kMinSmemBytes >= Problem::kHidden ? kMinSmemBytes : Problem::kHidden) >= 6144)
            ? (kMinSmemBytes >= Problem::kHidden ? kMinSmemBytes : Problem::kHidden)
            : 6144;
    static constexpr int    kBlockThreads = static_cast<int>(Tile::kNumThreads);

    static size_t resolve_smem_bytes(int32_t runtime_hidden) noexcept {
        if constexpr (!kGenericShape) {
            return kDefaultSmemBytes;
        } else {
            const size_t need = (runtime_hidden > 0) ? static_cast<size_t>(runtime_hidden) : 6144u;
            const size_t base = (kMinSmemBytes >= need) ? kMinSmemBytes : need;
            return base >= 6144u ? base : 6144u;
        }
    }

    static constexpr auto kernel_ptr() noexcept {
        return &wfp4a8_decode::wfp4a8_decode<Problem, Tile>;
    }

    static void query_hw_attrs(int num_cus,
                               int /*num_tokens*/,
                               int /*epr*/,
                               const LaunchConfig& rt,
                               HwKernelAttrs* out) {
        const void* sym = reinterpret_cast<const void*>(kernel_ptr());
        hipFuncAttributes attr{};
        hipError_t err = hipFuncGetAttributes(&attr, sym);
        TORCH_CHECK(err == hipSuccess,
                    "hipFuncGetAttributes failed: ", hipGetErrorString(err));
        const size_t smem_bytes = kDefaultSmemBytes;
        int occ = 0;
        err = hipOccupancyMaxActiveBlocksPerMultiprocessor(
            &occ, sym, kBlockThreads, smem_bytes);
        TORCH_CHECK(err == hipSuccess,
                    "hipOccupancyMaxActiveBlocksPerMultiprocessor failed: ",
                    hipGetErrorString(err));
        if (out != nullptr) {
            out->num_regs       = attr.numRegs;
            out->spill_bytes    = attr.localSizeBytes;
            out->smem_bytes     = smem_bytes;
            out->max_occ_per_cu = occ;
            out->resolved_grid  = (rt.grid_size > 0)
                ? rt.grid_size
                : num_cus * static_cast<int>(Tile::kCTAsPerCU);
            out->resolved_ndisp = 0;
        }
    }

    // P0.4: explicit residency guard. Do not rely solely on
    // hipOccupancyMaxActiveBlocksPerMultiprocessor (it can over-report when SGPRs >= 84 or
    // dynamic LDS is used). 2 CTA/CU x 8 waves needs <= 192 VGPR (with -support-768-vgprs)
    // and <= 32 KiB LDS per CTA; any scratch spill indicates the VGPR cliff was crossed.
    static void verify_explicit_residency(size_t smem_bytes) {
        static const bool verified = [] {
            const void* sym = reinterpret_cast<const void*>(kernel_ptr());
            hipFuncAttributes attr{};
            hipError_t err = hipFuncGetAttributes(&attr, sym);
            TORCH_CHECK(err == hipSuccess,
                        "hipFuncGetAttributes failed: ", hipGetErrorString(err));
            TORCH_CHECK(attr.localSizeBytes == 0,
                        "wfp4a8_decode tile spills ", attr.localSizeBytes,
                        " B to scratch (VGPR cliff exceeded)");
            if constexpr (Tile::kCTAsPerCU == 2 && Tile::kTotalWarps == 8) {
                static_assert(kDefaultSmemBytes <= 32768,
                              "2 CTA/CU x 8 waves requires <= 32 KiB LDS per CTA");
                TORCH_CHECK(attr.numRegs <= 192,
                            "wfp4a8_decode 2 CTA/CU x 8 waves requires <= 192 VGPR, got ",
                            attr.numRegs);
            }
            return true;
        }();
        (void)verified;
        if constexpr (Tile::kCTAsPerCU == 2 && Tile::kTotalWarps == 8) {
            TORCH_CHECK(smem_bytes <= 32768,
                        "wfp4a8_decode 2 CTA/CU x 8 waves requires <= 32 KiB dynamic LDS, got ",
                        smem_bytes);
        }
    }

    static bool supports_runtime(const MegaMoeTensorArgs& args,
                                 const LaunchConfig& rt,
                                 int num_cus) {
        if (num_cus <= 0) {
            return false;
        }
        if (args.num_max_tokens_per_rank <= 0 ||
            args.num_max_tokens_per_rank > wfp4a8_decode::kDecodeMaxTokens) {
            return false;
        }
        if (args.num_ranks < 1 ||
            static_cast<uint32_t>(args.num_ranks) > wfp4a8::kWfp4a8DecodeMaxRanks) {
            return false;
        }
        if (args.num_experts_per_rank < 1 ||
            static_cast<uint32_t>(args.num_experts_per_rank) > wfp4a8::kWfp4a8DecodeMaxExpertsPerRank) {
            return false;
        }
        if constexpr (kGenericShape) {
            if (args.num_topk < 1 ||
                static_cast<uint32_t>(args.num_topk) > wfp4a8::kWfp4a8DecodeMaxTopK) {
                return false;
            }
            if (args.hidden < 256 ||
                static_cast<uint32_t>(args.hidden) > wfp4a8::kWfp4a8DecodeMaxHidden ||
                (static_cast<uint32_t>(args.hidden) % Tile::kL2BN != 0u)) {
                return false;
            }
            if (args.intermediate_hidden < 256 ||
                static_cast<uint32_t>(args.intermediate_hidden) > wfp4a8::kWfp4a8DecodeMaxIH ||
                ((2u * static_cast<uint32_t>(args.intermediate_hidden)) % Tile::kL1BN != 0u)) {
                return false;
            }
        }
        if (rt.ctas_per_cu != 0 &&
            rt.ctas_per_cu != static_cast<int32_t>(Tile::kCTAsPerCU)) {
            return false;
        }
        const int expected_grid = num_cus * static_cast<int>(Tile::kCTAsPerCU);
        if (rt.grid_size != 0 && rt.grid_size != expected_grid) {
            return false;
        }
        if (expected_grid <= 0 || expected_grid > 65535) {
            return false;
        }
        if (const auto* wfp = std::get_if<Wfp4a8DecodeExtraLaunch>(&rt.extra)) {
            if (wfp->overlap_threshold != 0 || wfp->pull_blocks != 0) return false;
            if (wfp->split_k_threshold < -1) return false;
        }
        return rt.num_dispatch_ctas == 0;
    }

    static void launch(const MegaMoeTensorArgs& args,
                       const LaunchConfig& rt,
                       int num_cus,
                       hipStream_t stream) {
        const size_t smem_bytes = resolve_smem_bytes(args.hidden);
        verify_explicit_residency(smem_bytes);
        const int grid_blocks = (rt.grid_size > 0)
            ? rt.grid_size
            : num_cus * static_cast<int>(Tile::kCTAsPerCU);
        int split_k_thresh = 0;
        if (const auto* wfp = std::get_if<Wfp4a8DecodeExtraLaunch>(&rt.extra)) {
            split_k_thresh = wfp->split_k_threshold;
        }
        launch_with_residency_check(
            kernel_ptr(),
            grid_blocks,
            kBlockThreads,
            smem_bytes,
            num_cus,
            stream,
            args.y,
            static_cast<const uint8_t*>(args.l1_weights),
            static_cast<const uint8_t*>(args.l2_weights),
            args.l1_weights_scale,
            args.l2_weights_scale,
            args.sym_buffer,
            args.local_buffer,
            args.signal_buffers,
            args.rank_idx,
            args.num_experts_per_rank,
            args.num_ranks,
            args.num_tokens,
            args.num_max_tokens_per_rank,
            args.activation_clamp,
            args.fast_math,
            args.x_bf16,
            args.topk_idx,
            args.topk_weights,
            args.topk_idx_i64,
            args.topk_weights_bf16,
            split_k_thresh,
            args.num_topk,
            args.hidden,
            args.intermediate_hidden);
    }
};

template <typename Problem, uint32_t kBM, uint32_t kL1BN, uint32_t kL2BN,
          uint32_t kTW, uint32_t kCTAs>
void register_one_wfp4a8_tile(KernelRegistry& reg) {
    using Tile = Wfp4a8DecodeTileSpec<kBM, kL1BN, kL2BN, kTW, kCTAs>;
    if constexpr (aot_kernel_enabled(
                      Tile::kSpecHash, Problem::kTopK, Problem::kHidden, Problem::kIH)) {
        using Wrapper = Wfp4a8DecodeWrapper<Problem, Tile>;

        auto meta = make_kernel_meta<Wfp4a8DecodeContract, Problem, Tile>(kCuMask64Or72);
        meta.query_hw_attrs      = &Wrapper::query_hw_attrs;
        meta.suggest_launch_axes = nullptr;  // Push has no runtime pull/compute split.
        meta.supports_runtime    = &Wrapper::supports_runtime;
        meta.launch              = &Wrapper::launch;
        reg.register_kernel(std::move(meta));
    }
}

template <typename Problem>
void register_wfp4a8_problem_tiles(KernelRegistry& reg) {
    // Unified Groupwise-256 Push Decode tile family (all L1BN=512 = 1 SwiGLU 256-col group).
    // Groupwise-128 Push Decode tile family (L1BN=256 = 1 SwiGLU 128-col group):
    register_one_wfp4a8_tile<Problem, 16, 256, 128, 4, 4>(reg);
    register_one_wfp4a8_tile<Problem, 16, 256, 256, 4, 4>(reg);
    register_one_wfp4a8_tile<Problem, 16, 256, 256, 8, 2>(reg);
    register_one_wfp4a8_tile<Problem, 32, 256, 256, 4, 4>(reg);
    register_one_wfp4a8_tile<Problem, 32, 256, 256, 8, 2>(reg);
    register_one_wfp4a8_tile<Problem, 48, 256, 256, 8, 2>(reg);
    // Small T (1..64): BM=16
    register_one_wfp4a8_tile<Problem, 16, 512, 128, 4, 4>(reg);
    register_one_wfp4a8_tile<Problem, 16, 512, 256, 4, 4>(reg);
    register_one_wfp4a8_tile<Problem, 16, 512, 256, 8, 2>(reg);
    register_one_wfp4a8_tile<Problem, 16, 512, 256, 8, 3>(reg);
    // Medium T (64..128): BM=32
    register_one_wfp4a8_tile<Problem, 32, 512, 256, 8, 2>(reg);
    register_one_wfp4a8_tile<Problem, 32, 512, 512, 8, 2>(reg);
    // Medium-Large T (128..512): BM=48 & BM=64
    register_one_wfp4a8_tile<Problem, 48, 512, 256, 8, 2>(reg);
    register_one_wfp4a8_tile<Problem, 48, 512, 512, 8, 2>(reg);
    // BM64 single-buffered weight pipeline targets <=192 VGPR (2 CTAs/CU on gfx938).
    register_one_wfp4a8_tile<Problem, 64, 512, 256, 8, 1>(reg);
    register_one_wfp4a8_tile<Problem, 64, 512, 512, 8, 1>(reg);
    register_one_wfp4a8_tile<Problem, 64, 512, 256, 8, 2>(reg);
    register_one_wfp4a8_tile<Problem, 64, 512, 512, 8, 2>(reg);
}

void register_wfp4a8_generic_tiles(KernelRegistry& reg) {
    using Generic = ProblemSpec<0, 0, 0>;
    // Core runtime-generic fallback tiles (hidden % 256 == 0, ih % 256 == 0, 1 <= topk <= 32).
    // L2BN=256 covers all hidden % 256 == 0; L2BN=512 accelerates hidden % 512 == 0 at large T.
    // Omit c=3 from Generic so large hidden (>6144 B dynamic LDS) never crosses 3-CTA LDS residency.
    register_one_wfp4a8_tile<Generic, 16, 512, 256, 4, 4>(reg);
    register_one_wfp4a8_tile<Generic, 16, 512, 256, 8, 2>(reg);
    register_one_wfp4a8_tile<Generic, 32, 512, 256, 8, 2>(reg);
    register_one_wfp4a8_tile<Generic, 32, 512, 512, 8, 2>(reg);
    register_one_wfp4a8_tile<Generic, 48, 512, 256, 8, 2>(reg);
    register_one_wfp4a8_tile<Generic, 48, 512, 512, 8, 2>(reg);
    register_one_wfp4a8_tile<Generic, 64, 512, 256, 8, 2>(reg);
    register_one_wfp4a8_tile<Generic, 64, 512, 512, 8, 2>(reg);
    register_one_wfp4a8_tile<Generic, 64, 512, 256, 8, 1>(reg);
}

}  // namespace

void register_wfp4a8_decode_kernels(KernelRegistry& reg) {
    // DeepSeek V4.1 (topk=6, hidden=5120, ih=2304), generic across EP & CU counts.
    register_wfp4a8_problem_tiles<ProblemSpec<6, 5120, 2304>>(reg);
    // DeepSeek V4.2 (topk=8, hidden=6144, ih=2048), generic across EP & CU counts.
    register_wfp4a8_problem_tiles<ProblemSpec<8, 6144, 2048>>(reg);
    // Runtime-generic fallback for arbitrary aligned shapes.
    register_wfp4a8_generic_tiles(reg);
}

}  // namespace deep_gemm::mega
