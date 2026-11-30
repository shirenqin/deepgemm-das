// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// Host dispatch types, tile constants and grid validation for ordinary MQA.

#pragma once
#include "mqa_logits/common/params.hpp"
#include <hip/hip_runtime.h>
#include <cstdint>
#include <limits>

namespace deepgemm::mqa::common {
struct LaunchGrid {
    uint32_t x = 0, y = 0;
};

using Kernel = void (*)(MqaParams);

inline constexpr int kM64BlockM = 64;
inline constexpr int kM64BlockN = 256;
inline constexpr int kTiledThreads = 256;

inline bool make_tiled_grid(const MqaParams &p, int block_m, int block_n, uint32_t max_x,
                            uint32_t max_y, LaunchGrid &grid) {
    grid = {};
    if (p.m < 0 || p.n < 0 || p.d != 128 || p.h < 1 || p.h > 128 || (p.h & (p.h - 1)) ||
        p.clean_logits > 1)
        return false;
    if (!p.m || !p.n)
        return true;
    // Divide before rounding up to avoid overflow for int64 dimensions.
    const uint64_t x = p.n / block_n + (p.n % block_n != 0);
    const uint64_t y = p.m / block_m + (p.m % block_m != 0);
    if (x > max_x || y > max_y)
        return false;
    grid = {uint32_t(x), uint32_t(y)};
    return true;
}
} // namespace deepgemm::mqa::common

namespace deepgemm::mqa::bf16 {
inline constexpr int kBlockM = 32;
inline constexpr int kBlockN = 256;
} // namespace deepgemm::mqa::bf16

namespace deepgemm::mqa::int8 {
// M64 issues signed 32-bit byte offsets for up to 64 rows of weights.
inline constexpr int64_t kMaxM64WeightStride = int64_t{1} << 23;
} // namespace deepgemm::mqa::int8
