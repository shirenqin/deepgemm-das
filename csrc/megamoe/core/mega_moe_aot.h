// Compile-time AOT kernel pruning gate driven by constexpr 64-bit kSpecHash.
//
// Build modes (controlled by setup.py via DG_MEGA_BUILD_MODE):
//   - tune_full (default): DG_MEGA_AOT_PRUNED is unset -> aot_kernel_enabled()
//     returns true for all templates so all candidates are compiled for offline tuning.
//   - release_pruned: DG_MEGA_AOT_PRUNED=1 -> includes build/generated_mega_aot_whitelist.h
//     produced by csrc/megamoe/codegen_aot_whitelist.py from deepgemm/mega/configs/**/*.json.
//     Disabled branches inside `if constexpr (aot_kernel_enabled(...))` are never instantiated.
#pragma once

#include <cstdint>

#if defined(DG_MEGA_AOT_PRUNED) && DG_MEGA_AOT_PRUNED
#include "generated_mega_aot_whitelist.h"
#else
namespace deep_gemm::mega {

constexpr bool aot_kernel_enabled(
    uint64_t /*spec_hash*/,
    uint32_t /*topk*/,
    uint32_t /*hidden*/,
    uint32_t /*ih*/,
    int /*num_cus*/ = 0,
    int /*ndisp*/ = 0) noexcept {
    return true;
}

}  // namespace deep_gemm::mega
#endif
