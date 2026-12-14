// W4A8 decode template instantiations and tactic registration.

#define DG_MEGA_EXTERN_DEVICE_GLOBALS 1

#include <cstddef>
#include <cstdint>
#include <utility>

#include <hip/hip_runtime.h>

#include "core/mega_moe_aot.h"
#include "core/mega_moe_registry.h"
#include "kernels/w4a8_decode/decode_kernel_w4a8.cuh"

namespace deep_gemm::mega {

namespace {

template <typename Problem, typename Tile>
struct W4a8DecodeWrapper {
    static constexpr size_t kSmemBytes    = 2 * Tile::kBM * Tile::kBK;
    static constexpr int    kBlockThreads = static_cast<int>(Tile::kNumThreads);

    static constexpr auto kernel_ptr() noexcept {
        return &w4a8_decode::w4a8_decode<Problem, Tile>;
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
        int occ = 0;
        err = hipOccupancyMaxActiveBlocksPerMultiprocessor(
            &occ, sym, kBlockThreads, kSmemBytes);
        TORCH_CHECK(err == hipSuccess,
                    "hipOccupancyMaxActiveBlocksPerMultiprocessor failed: ",
                    hipGetErrorString(err));
        TORCH_CHECK(attr.localSizeBytes == 0, "W4A8 decode forbids VGPR spills: ", attr.localSizeBytes);
        TORCH_CHECK(kSmemBytes + attr.sharedSizeBytes <= 32768, "W4A8 decode LDS exceeds 32 KiB");
        if (out != nullptr) {
            out->num_regs       = attr.numRegs;
            out->spill_bytes    = attr.localSizeBytes;
            out->smem_bytes     = kSmemBytes + attr.sharedSizeBytes;
            out->max_occ_per_cu = occ;
            out->resolved_grid  = (rt.grid_size > 0)
                ? rt.grid_size
                : num_cus * static_cast<int>(Tile::kCTAsPerCU);
            out->resolved_ndisp = 0;
        }
    }

    static bool supports_runtime(const MegaMoeTensorArgs& args,
                                 const LaunchConfig& rt,
                                 int num_cus) {
        if (!cu_mask_matches(kCuMask64Or72Or80, num_cus)) {
            return false;
        }
        if (args.num_max_tokens_per_rank <= 0 || args.num_max_tokens_per_rank >= 1024 ||
            args.num_tokens < 0 || args.num_tokens > args.num_max_tokens_per_rank) {
            return false;
        }
        if (args.num_ranks < 1 ||
            static_cast<uint32_t>(args.num_ranks) > w4a8_decode::kMaxRanks) {
            return false;
        }
        if (args.num_experts_per_rank < 1 ||
            static_cast<uint32_t>(args.num_experts_per_rank) > w4a8_decode::kMaxExpertsPerRank) {
            return false;
        }
        if (rt.ctas_per_cu != 0 &&
            rt.ctas_per_cu != static_cast<int32_t>(Tile::kCTAsPerCU)) {
            return false;
        }
        // Decode slices are allocated using physical multiProcessorCount; the
        // device kernel derives num_cus = gridDim.x / CTAsPerCU. Therefore
        // grid_blocks MUST equal num_cus * CTAsPerCU to avoid OOB scratch offsets.
        const int expected_grid = num_cus * static_cast<int>(Tile::kCTAsPerCU);
        if (rt.grid_size != 0 && rt.grid_size != expected_grid) {
            return false;
        }
        if (expected_grid <= 0 || expected_grid > 65535) {
            return false;
        }
        return true;
    }

    static void launch(const MegaMoeTensorArgs& args,
                       const LaunchConfig& rt,
                       int num_cus,
                       hipStream_t stream) {
        const int grid_blocks = (rt.grid_size > 0)
            ? rt.grid_size
            : num_cus * static_cast<int>(Tile::kCTAsPerCU);
        HwKernelAttrs attrs{};
        query_hw_attrs(num_cus, args.num_tokens, args.num_experts_per_rank, rt, &attrs);
        launch_with_residency_check(
            kernel_ptr(),
            grid_blocks,
            kBlockThreads,
            kSmemBytes,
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
            args.fast_math);
    }
};

template <typename Problem, uint32_t kBM, uint32_t kL1BN, uint32_t kL2BN,
          uint32_t kTW, uint32_t kCTAs>
void register_one_w4a8_tile(KernelRegistry& reg) {
    using Tile = W4a8DecodeTileSpec<kBM, kL1BN, kL2BN, kTW, kCTAs>;
    if constexpr (aot_kernel_enabled(
                      Tile::kSpecHash, Problem::kTopK, Problem::kHidden, Problem::kIH)) {
        using Wrapper = W4a8DecodeWrapper<Problem, Tile>;

        auto meta = make_kernel_meta<W4a8DecodeContract, Problem, Tile>(kCuMask64Or72Or80);
        meta.query_hw_attrs      = &Wrapper::query_hw_attrs;
        meta.suggest_launch_axes = nullptr;  // Pure compile-time tile search, no extra runtime axes
        meta.supports_runtime    = &Wrapper::supports_runtime;
        meta.launch              = &Wrapper::launch;
        reg.register_kernel(std::move(meta));
    }
}

template <typename Problem>
void register_w4a8_problem_tiles(KernelRegistry& reg) {
    // Tier 1: T=1..4.
    register_one_w4a8_tile<Problem, 16, 64, 64, 2, 6>(reg);
    // Five CTAs avoid the gfx936 VGPR spill at six CTAs for L2 BN128.
    register_one_w4a8_tile<Problem, 16, 64, 128, 2, 5>(reg);
    register_one_w4a8_tile<Problem, 16, 128, 128, 4, 4>(reg);
    // Tier 2: T=8..32, including BM16 zero-staging Q256.
    register_one_w4a8_tile<Problem, 16, 128, 256, 4, 4>(reg);
    register_one_w4a8_tile<Problem, 16, 256, 256, 4, 4>(reg);
    register_one_w4a8_tile<Problem, 16, 512, 256, 4, 3>(reg);
    register_one_w4a8_tile<Problem, 32, 128, 128, 4, 4>(reg);
    register_one_w4a8_tile<Problem, 32, 256, 256, 4, 3>(reg);
    register_one_w4a8_tile<Problem, 32, 512, 256, 4, 2>(reg);
    // Tier 3: T=64..256.
    register_one_w4a8_tile<Problem, 48, 128, 256, 4, 3>(reg);
    register_one_w4a8_tile<Problem, 48, 256, 256, 4, 3>(reg);
    register_one_w4a8_tile<Problem, 64, 256, 256, 8, 2>(reg);
    // This tile has only one resident CTA/CU on gfx936.
    register_one_w4a8_tile<Problem, 64, 512, 256, 8, 1>(reg);
}

}  // namespace

void register_w4a8_decode_kernels(KernelRegistry& reg) {
    // DeepSeek V4.1 (topk=6/3, hidden=5120, ih=2304), generic across EP & CU counts.
    register_w4a8_problem_tiles<ProblemSpec<6, 5120, 2304>>(reg);
    register_w4a8_problem_tiles<ProblemSpec<3, 5120, 2304>>(reg);
    // DeepSeek V4.2 core matrix.
    using V42 = ProblemSpec<8, 6144, 2048>;
    register_one_w4a8_tile<V42, 16, 128, 128, 4, 4>(reg);
    register_one_w4a8_tile<V42, 16, 512, 256, 4, 3>(reg);
    register_one_w4a8_tile<V42, 32, 512, 256, 4, 2>(reg);
    register_one_w4a8_tile<V42, 64, 512, 256, 8, 1>(reg);
}

}  // namespace deep_gemm::mega
