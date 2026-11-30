// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
#pragma once

#include "mqa_logits/common/output.hpp"
#include <cstdint>
#include <limits>

namespace deepgemm::mqa::common {
inline void check_tensor(const torch::Tensor &t, const torch::Tensor &q,
                         at::ScalarType dtype, const char *name, const char *backend) {
    TORCH_CHECK(t.defined() && t.is_cuda() && t.device() == q.device(), backend, ": ", name,
                " must be on Q's CUDA/HIP device");
    TORCH_CHECK(t.scalar_type() == dtype, backend, ": ", name, " must have dtype ", dtype,
                ", got ", t.scalar_type());
}

template <typename Pointer>
struct CheckedPointer {
    Pointer data;
    ByteRows rows;
};

// Check the span before obtaining a pointer. FP8 compact inputs use the
// CheckSpans=false specialization and retain their combined alignment check.
template <uint64_t Bytes, uint64_t Alignment = 4, bool CheckSpans = true, typename GetPointer>
auto checked_pointer(GetPointer get_pointer, int64_t rows, int64_t stride, int64_t width,
                     const char *name, const char *backend) {
    static_assert(Bytes > 0 && Alignment > 0 && !(Alignment & (Alignment - 1)));
    if constexpr (CheckSpans) {
        const uint64_t limit = uint64_t(std::numeric_limits<int64_t>::max()) / Bytes;
        TORCH_CHECK(rows > 0 && width > 0 && stride >= width && uint64_t(width) <= limit &&
                        uint64_t(rows - 1) <= (limit - width) / uint64_t(stride),
                    backend, ": ", name, " address span exceeds signed 64-bit range");
    }
    auto pointer = get_pointer();
    ByteRows span{};
    if constexpr (CheckSpans) {
        const uint64_t address = reinterpret_cast<uintptr_t>(pointer);
        TORCH_CHECK((address & (Alignment - 1)) == 0, backend, ": ", name,
                    " requires ", Alignment, "-byte pointer alignment");
        span = {address, uint64_t(rows), uint64_t(rows == 1 ? width : stride) * Bytes,
                uint64_t(width) * Bytes};
        TORCH_CHECK(valid_rows(span), backend, ": ", name, " address span overflows");
    }
    return CheckedPointer<decltype(pointer)>{pointer, span};
}

inline void check_disjoint(const ByteRows &out, const ByteRows &input, const char *name,
                           const char *backend) {
    TORCH_CHECK(!rows_overlap(out, input), backend, ": D_out overlaps ", name);
}
} // namespace deepgemm::mqa::common
