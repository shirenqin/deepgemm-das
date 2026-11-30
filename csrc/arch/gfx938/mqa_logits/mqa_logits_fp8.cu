// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.

#include "mqa_logits/common/backend.hpp"
#include "mqa_logits/common/dispatch_config.hpp"
#include "mqa_logits/common/validation.hpp"
#include "mqa_logits_fp8_impl.hpp"
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <algorithm>
#include <cstring>
#include <limits>

namespace deepgemm::mqa::fp8 {
namespace {
using deepgemm::mqa::common::ByteRows;
using common::CheckedPointer;
using common::check_tensor;
using common::checked_pointer;
using common::check_disjoint;
constexpr const char *kBackend = "mqa_logits FP8";

struct CheckedInputs {
    MqaFp8Params params{};
    ByteRows q, k, weights, ks, ke, kv_scale;
};

// Called only after output allocation and the M/N empty return. Preserve the
// compact path's alignment-only input address checks (CheckSpans=false).
template <bool CheckSpans>
CheckedInputs check_inputs(const torch::Tensor &Q, const torch::Tensor &K,
                           const torch::Tensor &weights, const torch::Tensor &ks,
                           const torch::Tensor &ke, int m, int n, int h, int d,
                           const torch::optional<torch::Tensor> &kv_scale, bool scaled) {
    TORCH_CHECK(Q.stride(2) == 1 && Q.stride(1) == 128 && Q.stride(0) == int64_t(h) * 128 &&
                    K.stride(1) == 1 && K.stride(0) == 128,
                "mqa_logits FP8: Q/K require contiguous D=128 layout; got strides ",
                Q.strides(), " and ", K.strides());
    const int64_t weights_stride_m = weights.stride(0);
    TORCH_CHECK(weights.stride(1) == 1 && weights_stride_m >= h,
                "mqa_logits FP8: weights need contiguous columns and nonoverlapping rows; ",
                "got strides ", weights.strides());
    const auto q = checked_pointer<1, 4, CheckSpans>(
        [&] { return static_cast<const uint8_t *>(Q.data_ptr()); }, m, int64_t(h) * 128,
        int64_t(h) * 128, "Q", kBackend);
    const auto k = checked_pointer<1, 4, CheckSpans>(
        [&] { return static_cast<const uint8_t *>(K.data_ptr()); }, n, 128, 128, "K", kBackend);
    const auto w = checked_pointer<4, 4, CheckSpans>(
        [&] { return weights.data_ptr<float>(); }, m, weights_stride_m, h, "weights", kBackend);
    const auto ks_data = checked_pointer<4, 4, CheckSpans>(
        [&] { return ks.data_ptr<int32_t>(); }, 1, m, m, "ks", kBackend);
    const auto ke_data = checked_pointer<4, 4, CheckSpans>(
        [&] { return ke.data_ptr<int32_t>(); }, 1, m, m, "ke", kBackend);
    CheckedPointer<float *> scale{};
    if (scaled) {
        scale = checked_pointer<4, 4, CheckSpans>(
            [&] { return kv_scale->data_ptr<float>(); }, 1, n, n, "kv_scale", kBackend);
    }
    if constexpr (!CheckSpans) {
        // Library-owned compact output needs no alias checks. Retain the
        // original combined 4-byte alignment check for sliced input storage.
        uintptr_t input_addresses = reinterpret_cast<uintptr_t>(q.data) |
            reinterpret_cast<uintptr_t>(k.data) | reinterpret_cast<uintptr_t>(w.data) |
            reinterpret_cast<uintptr_t>(ks_data.data) | reinterpret_cast<uintptr_t>(ke_data.data);
        if (scaled)
            input_addresses |= reinterpret_cast<uintptr_t>(scale.data);
        TORCH_CHECK((input_addresses & 3) == 0,
                    "mqa_logits FP8: inputs require 4-byte pointer alignment");
    }
    // M64 rebases weights per CTA and uses a 32-bit buffer byte offset.
    const int64_t weight_rows = std::min(m, 64);
    TORCH_CHECK(weight_rows <= 1 ||
                    weights_stride_m <= (int64_t(UINT32_MAX) / 4 - h) / (weight_rows - 1),
                "mqa_logits FP8: weights CTA span must fit the 32-bit buffer offset");

    CheckedInputs inputs{{}, q.rows, k.rows, w.rows, ks_data.rows, ke_data.rows, scale.rows};
    auto &p = inputs.params;
    p.q = q.data;
    p.kv = k.data;
    p.weights = w.data;
    p.kv_scale = scale.data;
    p.m = m;
    p.n = n;
    p.h = h;
    p.d = d;
    p.q_stride_m = Q.stride(0);
    p.q_stride_h = Q.stride(1);
    p.kv_stride_n = K.stride(0);
    p.weights_stride_m = weights_stride_m;
    p.ks = ks_data.data;
    p.ke = ke_data.data;
    return inputs;
}

#if !defined(__HIP_DEVICE_COMPILE__) || defined(__gfx938__)
using common::Kernel;

template <bool Compact, bool EvenM, bool EvenN, int AlignN, bool CleanLogits>
Kernel select_scale(const MqaFp8Params &p) {
    if (p.kv_scale)
        return mqa_fp8_64x256_kernel<Compact, EvenM, EvenN, AlignN, CleanLogits, false>;
    return mqa_fp8_64x256_kernel<Compact, EvenM, EvenN, AlignN, CleanLogits, true>;
}

template <bool Compact, bool EvenM, bool EvenN, int AlignN>
Kernel select_store(const MqaFp8Params &p) {
    if constexpr (!Compact) {
        if (p.clean_logits)
            return select_scale<false, EvenM, EvenN, AlignN, true>(p);
    }
    return select_scale<Compact, EvenM, EvenN, AlignN, false>(p);
}

template <bool Compact, bool EvenM>
Kernel select_n(const MqaFp8Params &p) {
    if (p.n % common::kM64BlockN == 0)
        return select_store<Compact, EvenM, true, 4>(p);
    if (p.n % 4 == 0)
        return select_store<Compact, EvenM, false, 4>(p);
    if (p.n % 2 == 0)
        return select_store<Compact, EvenM, false, 2>(p);
    return select_store<Compact, EvenM, false, 1>(p);
}

template <bool Compact>
Kernel select_m64(const MqaFp8Params &p) {
    return p.m % common::kM64BlockM == 0 ? select_n<Compact, true>(p) : select_n<Compact, false>(p);
}
#endif

hipError_t launch_mqa_logits_fp8(const MqaFp8Params &p, hipStream_t stream, uint32_t max_grid_x,
                                 uint32_t max_grid_y) {
    common::LaunchGrid grid;
    if (!common::make_tiled_grid(p, common::kM64BlockM, common::kM64BlockN, max_grid_x,
                                 max_grid_y, grid))
        return hipErrorInvalidValue;
    if (!grid.x || !grid.y)
        return hipSuccess;
#if !defined(__HIP_DEVICE_COMPILE__) || defined(__gfx938__)
    const Kernel kernel = p.output_compressed ? select_m64<true>(p) : select_m64<false>(p);
    hipLaunchKernelGGL(kernel, dim3(grid.x, grid.y), dim3(common::kTiledThreads), 0, stream, p);
    return hipGetLastError();
#else
    return hipErrorInvalidDeviceFunction;
#endif
}

template <class DeviceProps>
torch::Tensor compute_dense_output(const torch::Tensor &Q, const torch::Tensor &K,
                                   const torch::Tensor &weights, const torch::Tensor &ks,
                                   const torch::Tensor &ke, int m, int n, int h, int d,
                                   const torch::optional<torch::Tensor> &kv_scale, bool scaled,
                                   bool clean_logits, const torch::optional<torch::Tensor> &out,
                                   const DeviceProps *prop) {
    torch::Tensor result;
    if (out.has_value() && out->defined()) {
        check_tensor(*out, Q, at::kFloat, "D_out", kBackend);
        TORCH_CHECK(out->dim() == 2 && out->size(0) >= m && out->size(1) >= n,
                    "mqa_logits FP8: D_out must cover [M,N]");
        result =
            (out->size(0) == m && out->size(1) == n) ? *out : out->slice(0, 0, m).slice(1, 0, n);
    } else {
        result = torch::empty({m, n}, Q.options().dtype(at::kFloat));
    }
    if (!m || !n)
        return result;
    auto inputs = check_inputs<true>(Q, K, weights, ks, ke, m, n, h, d, kv_scale, scaled);
    const int64_t out_stride_m = result.stride(0);
    TORCH_CHECK(result.stride(1) == 1 && out_stride_m >= n,
                "mqa_logits FP8: D_out needs contiguous columns and nonoverlapping rows; ",
                "got strides ", result.strides());
    const auto output = checked_pointer<4, 4, true>(
        [&] { return result.data_ptr<float>(); }, m, out_stride_m, n, "D_out", kBackend);
    check_disjoint(output.rows, inputs.q, "Q", kBackend);
    check_disjoint(output.rows, inputs.k, "K", kBackend);
    check_disjoint(output.rows, inputs.weights, "weights", kBackend);
    check_disjoint(output.rows, inputs.ks, "ks", kBackend);
    check_disjoint(output.rows, inputs.ke, "ke", kBackend);
    if (scaled)
        check_disjoint(output.rows, inputs.kv_scale, "kv_scale", kBackend);
    auto &p = inputs.params;
    p.out = output.data;
    p.out_stride_m = out_stride_m;
    p.clean_logits = clean_logits;
    const auto stream = at::cuda::getCurrentCUDAStream(Q.get_device());
    auto status = launch_mqa_logits_fp8(p, stream, prop->maxGridSize[0], prop->maxGridSize[1]);
    TORCH_CHECK(status == hipSuccess,
                "mqa_logits FP8 launch/configuration failed: ", hipGetErrorString(status));
    return result;
}

// Compact [M,W] output has align(W,256) row stride and no padding fill.
template <class DeviceProps>
torch::Tensor compute_packed_output(const torch::Tensor &Q, const torch::Tensor &K,
                                    const torch::Tensor &weights, const torch::Tensor &ks,
                                    const torch::Tensor &ke, int m, int n, int h, int d,
                                    const torch::optional<torch::Tensor> &kv_scale, bool scaled,
                                    int64_t max_seqlen_k, const DeviceProps *prop) {
    const int64_t width = deepgemm::mqa::common::checked_output_width(true, max_seqlen_k, n);
    auto result = deepgemm::mqa::common::allocate_compact_output(Q, m, width);
    if (!m || !n)
        return result;
    auto inputs = check_inputs<false>(Q, K, weights, ks, ke, m, n, h, d, kv_scale, scaled);
    auto &p = inputs.params;
    p.out = result.data_ptr<float>();
    p.out_stride_m = result.stride(0);
    p.clean_logits = 0;
    p.output_compressed = 1;
    p.output_width = uint32_t(width);
    const auto stream = at::cuda::getCurrentCUDAStream(Q.get_device());
    auto status = launch_mqa_logits_fp8(p, stream, prop->maxGridSize[0], prop->maxGridSize[1]);
    TORCH_CHECK(status == hipSuccess,
                "mqa_logits FP8 launch/configuration failed: ", hipGetErrorString(status));
    return result;
}
} // namespace

// FP8 Tensor adapter for dense and compact output. Shared checks run once;
// max_seqlen_k selects compact output (no D_out), otherwise dense output.
torch::Tensor mqa_logits_fp8(const torch::Tensor &Q, const torch::Tensor &K,
                             const torch::Tensor &weights, const torch::Tensor &ks,
                             const torch::Tensor &ke, int m, int n, int h, int d,
                             const torch::optional<torch::Tensor> &kv_scale, bool clean_logits,
                             const torch::optional<torch::Tensor> &out,
                             const torch::optional<int64_t> &max_seqlen_k) {
    TORCH_CHECK(Q.defined() && Q.is_cuda(), "mqa_logits FP8 requires CUDA/HIP Q");
    TORCH_CHECK(Q.scalar_type() == at::ScalarType::Float8_e4m3fn,
                "mqa_logits FP8 supports FP8 E4M3FN only");
    check_tensor(K, Q, at::ScalarType::Float8_e4m3fn, "K", kBackend);
    check_tensor(weights, Q, at::kFloat, "weights", kBackend);
    check_tensor(ks, Q, at::kInt, "ks", kBackend);
    check_tensor(ke, Q, at::kInt, "ke", kBackend);
    TORCH_CHECK(m >= 0 && n >= 0 && h >= 1 && h <= 128 && !(h & (h - 1)) && d == 128,
                "mqa_logits FP8 requires M,N>=0, D=128 and power-of-two H in [1,128]");
    TORCH_CHECK(Q.dim() == 3 && Q.size(0) == m && Q.size(1) == h && Q.size(2) == d &&
                    K.dim() == 2 && K.size(0) == n && K.size(1) == d,
                "mqa_logits FP8: explicit M/N/H/D must match Q and K shapes");
    TORCH_CHECK(weights.dim() == 2 && weights.size(0) == m && weights.size(1) == h,
                "mqa_logits FP8: weights must have shape [M,H]");
    TORCH_CHECK(
        ks.dim() == 1 && ke.dim() == 1 && ks.numel() >= m && ke.numel() >= m &&
            ks.is_contiguous() && ke.is_contiguous(),
        "mqa_logits FP8: ks/ke must be contiguous int32 vectors with at least M elements");
    const bool scaled = kv_scale.has_value() && kv_scale->defined();
    if (scaled) {
        check_tensor(*kv_scale, Q, at::kFloat, "kv_scale", kBackend);
        TORCH_CHECK(kv_scale->is_contiguous() && kv_scale->numel() >= n,
                    "mqa_logits FP8: kv_scale must be contiguous with at least N elements");
    }
    const c10::cuda::CUDAGuard guard(Q.device());
    // Both output modes use ATen's cached device properties.
    const auto *prop = at::cuda::getDeviceProperties(Q.get_device());
    TORCH_CHECK(std::strncmp(prop->gcnArchName, "gfx938", 6) == 0 && prop->warpSize == 64,
                "mqa_logits FP8 requires gfx938/wave64");
    if (!max_seqlen_k.has_value())
        return compute_dense_output(Q, K, weights, ks, ke, m, n, h, d, kv_scale, scaled,
                                    clean_logits, out, prop);
    return compute_packed_output(Q, K, weights, ks, ke, m, n, h, d, kv_scale, scaled,
                                 *max_seqlen_k, prop);
}
} // namespace deepgemm::mqa::fp8
