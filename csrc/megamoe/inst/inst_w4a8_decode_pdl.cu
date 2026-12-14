// Split companions retain the monolithic descriptor and DecodeSlices contract.
#define DG_MEGA_EXTERN_DEVICE_GLOBALS 1

#include "core/mega_moe_aot.h"
#include "core/mega_moe_pdl.cuh"
#include "kernels/w4a8_decode/decode_kernel_w4a8.cuh"
#include <algorithm>

namespace deep_gemm::mega {
namespace {

// Both stages share the allocation's physical CU count, not their launch grids.
// Keep this helper local: other kernel families retain their existing PDL policy.
template <typename Kernel, typename... Args>
void launch_stages(Kernel stage_a, Kernel stage_b, int grid_a, int grid_b, int threads, size_t smem,
                   hipStream_t stream, bool hardware, Args... args) {
    stage_a<<<dim3(grid_a), dim3(threads), smem, stream>>>(args...);
    auto err = hipGetLastError();
    TORCH_CHECK(err == hipSuccess, "PDL Stage A launch failed: ", hipGetErrorString(err));
#if DG_MEGA_HAS_HIP_PDL
    if (hardware) {
        hipLaunchAttribute attribute{};
        attribute.id = hipLaunchAttributeProgrammaticStreamSerialization;
        attribute.val.programmaticStreamSerializationAllowed = 1;
        hipLaunchConfig_t config{};
        config.gridDim = dim3(grid_b);
        config.blockDim = dim3(threads);
        config.dynamicSmemBytes = smem;
        config.stream = stream;
        config.attrs = &attribute;
        config.numAttrs = 1;
        void *parameters[] = {static_cast<void *>(&args)...};
        err = pdl_launch_api()(&config, reinterpret_cast<const void *>(stage_b), parameters);
        TORCH_CHECK(err == hipSuccess, "PDL Stage B launch failed: ", hipGetErrorString(err));
        return;
    }
#else
    (void)hardware;
#endif
    stage_b<<<dim3(grid_b), dim3(threads), smem, stream>>>(args...);
    err = hipGetLastError();
    TORCH_CHECK(err == hipSuccess, "PDL Stage B launch failed: ", hipGetErrorString(err));
}

template <typename Problem, typename Tile, uint32_t StageACtasPerCu, uint32_t StageBCtasPerCu>
void launch_pair(const MegaMoeTensorArgs &args, const LaunchConfig &rt, int num_cus, hipStream_t stream) {
    static_assert(StageACtasPerCu > 0 && StageBCtasPerCu > 0);
    TORCH_CHECK(num_cus > 0, "Invalid PDL CU count");
    // Runtime overrides still describe the monolithic registry entry. Split
    // occupancy is an implementation detail and never changes workspace sizing.
    const int blocks = num_cus * Tile::kCTAsPerCU;
    TORCH_CHECK((rt.grid_size == 0 || rt.grid_size == blocks) &&
                    (rt.ctas_per_cu == 0 || rt.ctas_per_cu == Tile::kCTAsPerCU),
                "W4A8 PDL requires the physical-CU workspace grid");
    const auto stage_a = &w4a8_decode::w4a8_decode_pdl_stage_a<Problem, Tile, StageACtasPerCu>;
    const auto stage_b = &w4a8_decode::w4a8_decode_pdl_stage_b<Problem, Tile, StageBCtasPerCu>;
    constexpr size_t smem = 2 * Tile::kBM * Tile::kBK;
    auto occupancy = [&](auto kernel) {
        hipFuncAttributes attr{};
        auto err = hipFuncGetAttributes(&attr, reinterpret_cast<const void *>(kernel));
        TORCH_CHECK(err == hipSuccess, "PDL function query failed: ", hipGetErrorString(err));
        TORCH_CHECK(attr.localSizeBytes == 0 && attr.sharedSizeBytes + smem <= 32768,
                    "PDL requires zero spills and at most 32 KiB LDS");
        int occ = 0;
        err = hipOccupancyMaxActiveBlocksPerMultiprocessor(
            &occ, reinterpret_cast<const void *>(kernel), Tile::kNumThreads, smem);
        TORCH_CHECK(err == hipSuccess, "PDL occupancy query failed: ", hipGetErrorString(err));
        TORCH_CHECK(occ >= 1, "PDL requires at least one resident CTA/CU");
        return occ;
    };
    // Validate both stages before launching either. Never overfill a persistent
    // grid: tighter resource limits can reduce each stage independently.
    const int occ_a = occupancy(stage_a);
    const int occ_b = occupancy(stage_b);
    const int grid_a = num_cus * std::min(static_cast<int>(StageACtasPerCu), occ_a);
    const int grid_b = num_cus * std::min(static_cast<int>(StageBCtasPerCu), occ_b);
    launch_stages(stage_a, stage_b, grid_a, grid_b, Tile::kNumThreads, smem, stream,
                  hardware_pdl_supported(stream), args.y, static_cast<const uint8_t *>(args.l1_weights),
                  static_cast<const uint8_t *>(args.l2_weights), args.l1_weights_scale,
                  args.l2_weights_scale, args.sym_buffer, args.local_buffer, args.signal_buffers,
                  args.rank_idx, args.num_experts_per_rank, args.num_ranks, args.num_tokens,
                  args.num_max_tokens_per_rank, args.activation_clamp, args.fast_math,
                  static_cast<uint32_t>(num_cus));
}

template <typename Problem, uint32_t BM, uint32_t L1BN, uint32_t L2BN, uint32_t Waves, uint32_t CTAs,
          uint32_t StageACtasPerCu, uint32_t StageBCtasPerCu>
bool try_pair(uint64_t hash, const MegaMoeTensorArgs &args, const LaunchConfig &rt, int cus,
              hipStream_t stream) {
    using Tile = W4a8DecodeTileSpec<BM, L1BN, L2BN, Waves, CTAs>;
    if constexpr (aot_kernel_enabled(Tile::kSpecHash, Problem::kTopK, Problem::kHidden, Problem::kIH)) {
        if (hash == Tile::kSpecHash) {
            launch_pair<Problem, Tile, StageACtasPerCu, StageBCtasPerCu>(args, rt, cus, stream);
            return true;
        }
    }
    return false;
}

template <typename Problem>
bool try_problem(uint64_t hash, const MegaMoeTensorArgs &args, const LaunchConfig &rt, int cus,
                 hipStream_t stream) {
    // BM48/L2BN256 Stage B spills at c4 on gfx936; c3 is safe on both arches.
    return try_pair<Problem, 16, 128, 128, 4, 4, 5, 5>(hash, args, rt, cus, stream) ||
           try_pair<Problem, 16, 128, 256, 4, 4, 5, 4>(hash, args, rt, cus, stream) ||
           try_pair<Problem, 16, 512, 256, 4, 3, 4, 4>(hash, args, rt, cus, stream) ||
           try_pair<Problem, 32, 128, 128, 4, 4, 4, 4>(hash, args, rt, cus, stream) ||
           try_pair<Problem, 32, 256, 256, 4, 3, 4, 4>(hash, args, rt, cus, stream) ||
           try_pair<Problem, 32, 512, 256, 4, 2, 3, 4>(hash, args, rt, cus, stream) ||
           try_pair<Problem, 48, 128, 256, 4, 3, 3, 3>(hash, args, rt, cus, stream) ||
           try_pair<Problem, 48, 256, 256, 4, 3, 3, 3>(hash, args, rt, cus, stream) ||
           try_pair<Problem, 64, 256, 256, 8, 2, 2, 2>(hash, args, rt, cus, stream);
}
} // namespace

bool launch_w4a8_decode_pdl(uint64_t hash, uint32_t topk, const MegaMoeTensorArgs &args,
                            const LaunchConfig &rt, int cus, hipStream_t stream) {
    if (topk == 6)
        return try_problem<ProblemSpec<6, 5120, 2304>>(hash, args, rt, cus, stream);
    if (topk == 3)
        return try_problem<ProblemSpec<3, 5120, 2304>>(hash, args, rt, cus, stream);
    return false; // No matching companion: caller launches monolithic.
}
} // namespace deep_gemm::mega
