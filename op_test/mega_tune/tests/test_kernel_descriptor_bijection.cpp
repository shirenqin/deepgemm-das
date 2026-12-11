// Standalone C++17 unit test for MegaMoE Tune KernelDescriptor <-> kernel_id
// bijection and 64-bit FNV-1a kSpecHash uniqueness across representative kernel descriptors.
//
// Compile & run (no GPU required):
//   g++ -std=c++17 -O2 -DDG_MEGA_STANDALONE_TEST -Icsrc/megamoe \
//       csrc/megamoe/core/mega_moe_registry.cpp \
//       op_test/mega_tune/tests/test_kernel_descriptor_bijection.cpp -o /tmp/test_bijection
//   /tmp/test_bijection

#include <cassert>
#include <cstdint>
#include <iostream>
#include <string>
#include <unordered_set>
#include <vector>

#include "core/mega_moe_registry.h"

int main() {
    using namespace deep_gemm::mega;

    const std::vector<KernelDescriptor> specs = {
        // WFP4A8 Decode
        Wfp4a8DecodeTileSpec<16, 64, 64, 2, 6>::kDesc,
        Wfp4a8DecodeTileSpec<16, 256, 256, 4, 4>::kDesc,
        Wfp4a8DecodeTileSpec<64, 256, 256, 8, 2>::kDesc,
        // W8A8 FP8 Decode
        W8a8DecodeTileSpec<16, 128, 256, 4, 3, true,  true>::kDesc,
        W8a8DecodeTileSpec<16, 128, 256, 4, 3, false, false>::kDesc,
        W8a8DecodeTileSpec<32, 128, 256, 4, 3, true,  true>::kDesc,
        W8a8DecodeTileSpec<48, 256, 256, 8, 2, true,  true>::kDesc,
        // W8A8 Unified LL
        W8a8UnifiedTileSpec<ExecSchedule::SPLIT_LL, 16, 64, 256, 256, 12, 8, 8, 4, 4, 0>::kDesc,
        W8a8UnifiedTileSpec<ExecSchedule::SPLIT_LL, 32, 64, 256, 256, 12, 8, 8, 4, 4, 0>::kDesc,
        W8a8UnifiedTileSpec<ExecSchedule::SPLIT_LL, 48, 64, 256, 256, 12, 8, 8, 4, 4, 0>::kDesc,
        // W8A8 Unified HT
        W8a8UnifiedTileSpec<ExecSchedule::SPLIT_HT,  64, 128,  512,  512, 16,  8,  8, 2, 2, 256>::kDesc,
        W8a8UnifiedTileSpec<ExecSchedule::SPLIT_HT,  64,  64,  512,  512, 12,  8,  8, 2, 2, 256>::kDesc,
        W8a8UnifiedTileSpec<ExecSchedule::SPLIT_HT,  64,  64,  768,  512, 12, 12,  8, 2, 2, 384>::kDesc,
        W8a8UnifiedTileSpec<ExecSchedule::SPLIT_HT, 128,  64,  512,  512, 12,  8,  8, 2, 2, 256>::kDesc,
        W8a8UnifiedTileSpec<ExecSchedule::SPLIT_HT, 128,  64,  768,  512, 12, 12,  8, 2, 2, 384>::kDesc,
        W8a8UnifiedTileSpec<ExecSchedule::SPLIT_HT, 128,  64,  768,  768, 12, 12, 12, 2, 2, 384>::kDesc,
        W8a8UnifiedTileSpec<ExecSchedule::SPLIT_HT, 128,  64,  512,  768, 12,  8, 12, 2, 2, 256>::kDesc,
        W8a8UnifiedTileSpec<ExecSchedule::SPLIT_HT, 128,  64,  768,  512, 12, 12,  8, 2, 2, 128, L1TailMode::STANDARD>::kDesc,
        W8a8UnifiedTileSpec<ExecSchedule::SPLIT_HT, 128,  64,  768,  512, 12, 12,  8, 2, 2, 128, L1TailMode::TAIL_ALL_WARP>::kDesc,
        W8a8UnifiedTileSpec<ExecSchedule::SPLIT_HT, 128,  64,  768,  512, 12, 12,  8, 2, 2, 128, L1TailMode::MIX_WIDE4>::kDesc,
        W8a8UnifiedTileSpec<ExecSchedule::SPLIT_HT, 128,  64, 1024,  512, 16, 16,  8, 2, 2, 512>::kDesc,
        W8a8UnifiedTileSpec<ExecSchedule::SPLIT_HT, 128,  64, 1024,  768, 16, 16, 12, 2, 2, 512>::kDesc,
        W8a8UnifiedTileSpec<ExecSchedule::SPLIT_HT, 128,  64, 1024, 1024, 16, 16, 16, 2, 2, 512>::kDesc,
        // W4A8 Small & BM64
        W4a8TileSpec<ExecSchedule::W4A8_SMEM,  16, 8, 1, 0>::kDesc,
        W4a8TileSpec<ExecSchedule::W4A8_SMEM,  32, 8, 1, 0>::kDesc,
        W4a8TileSpec<ExecSchedule::W4A8_LOCAL, 64, 4, 3, 1>::kDesc,
        W4a8TileSpec<ExecSchedule::W4A8_LOCAL, 64, 4, 3, 2>::kDesc,
        W4a8TileSpec<ExecSchedule::W4A8_LOCAL, 64, 4, 3, 3>::kDesc,
        W4a8TileSpec<ExecSchedule::W4A8_LOCAL, 64, 4, 3, 4>::kDesc,
    };

    std::unordered_set<uint64_t> seen_hashes;
    std::unordered_set<std::string> seen_ids;
    for (const auto& d : specs) {
        const uint64_t h = hash_kernel_descriptor(d);
        const std::string id = format_kernel_id(d);
        assert(hash_kernel_descriptor(parse_kernel_id(id)) == h);
        assert(format_kernel_id(parse_kernel_id(id)) == id);
        assert(seen_hashes.insert(h).second && "Duplicate 64-bit kSpecHash!");
        assert(seen_ids.insert(id).second && "Duplicate canonical kernel_id!");
        // Emit <kernel_id> <hex_hash> for cross-language Python parity verification
        std::cout << id << " 0x" << std::hex << h << std::dec << "\n";
    }
    std::cerr << "[PASS] C++ KernelDescriptor uniqueness verified across "
              << specs.size() << " specs\n";
    return 0;
}
