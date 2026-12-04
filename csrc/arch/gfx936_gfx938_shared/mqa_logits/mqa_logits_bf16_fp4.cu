// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.

#include "mqa_logits/common/backend.hpp"
#include "mqa_logits/common/output.hpp"
#include "mqa_logits_bf16_fp4_impl.hpp"

#include <ATen/hip/HIPContext.h>
#include <ATen/hip/impl/HIPGuardImplMasqueradingAsCUDA.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <climits>
#include <cstdint>
#include <string>

namespace deepgemm::mqa::bf16_fp4 {
namespace {

template <bool MTail, bool NTail>
void launch(const bf16_t* q, const uint8_t* k_payload, const int32_t* k_scale,
            const float* weights, const int32_t* ks, const int32_t* ke,
            float* out,
            int t, int l, int h, int width, int64_t out_stride, int num_cus, hipStream_t stream) {
    const int q_tiles = (t + Tile32x128::M - 1) / Tile32x128::M;
    const int64_t k_tiles = (l + Tile32x128::N - 1) / Tile32x128::N;
    int q_splits = 1;
    while (q_splits < Tile32x128::QSplits &&
           k_tiles * q_splits < static_cast<int64_t>(Tile32x128::TargetCtasPerCU) * num_cus)
        q_splits *= 2;
    q_splits = std::min(q_splits, q_tiles);
    const dim3 grid(static_cast<uint32_t>(k_tiles * q_splits));
    bf16_fp4_persistent128_q16_kernel<MTail, NTail><<<grid, 256, 0, stream>>>(
        q, k_payload, k_scale, weights, ks, ke, out, t, l, h, width, out_stride, q_splits);
}

// Picks the tail instantiations of a launch whose other parameters are fixed.
void launch_tails(const bf16_t* q, const uint8_t* k_payload, const int32_t* k_scale,
                  const float* weights, const int32_t* ks, const int32_t* ke,
                  float* out, int t, int l, int h, int width, int64_t out_stride, int num_cus,
                  hipStream_t stream) {
    const bool mtail = t % Tile32x128::M != 0;
    const bool ntail = l % Tile32x128::N != 0;
    if (mtail && ntail)
        launch<true, true>(q, k_payload, k_scale, weights, ks, ke, out, t, l, h,
                           width, out_stride, num_cus, stream);
    else if (mtail)
        launch<true, false>(q, k_payload, k_scale, weights, ks, ke, out, t, l, h,
                            width, out_stride, num_cus, stream);
    else if (ntail)
        launch<false, true>(q, k_payload, k_scale, weights, ks, ke, out, t, l, h,
                            width, out_stride, num_cus, stream);
    else
        launch<false, false>(q, k_payload, k_scale, weights, ks, ke, out, t, l, h,
                             width, out_stride, num_cus, stream);
}

}  // namespace

torch::Tensor mqa_logits_bf16_fp4(
    const torch::Tensor& q_data, const torch::Tensor& k_data,
    const torch::Tensor& weights, const torch::Tensor& ks,
    const torch::Tensor& ke, const torch::Tensor& k_scale,
    int64_t max_seqlen_k) {
    TORCH_CHECK(q_data.scalar_type() == at::kBFloat16,
                "mqa_logits_bf16_fp4: Q must be BF16");
    TORCH_CHECK(q_data.is_cuda() && q_data.dim() == 3 && q_data.size(2) == 128 &&
                q_data.is_contiguous(), "q must be contiguous BF16 [T,H,128] on HIP");
    TORCH_CHECK(reinterpret_cast<uintptr_t>(q_data.data_ptr()) % 4 == 0,
                "q data pointer must be 4-byte aligned for buffer_load_dwordx4");
    const int64_t t = q_data.size(0), h = q_data.size(1);
    TORCH_CHECK(h > 0 && h <= INT_MAX / 256,
                "head count must be positive and fit BF16 Q buffer offset limits");
    TORCH_CHECK(k_data.is_cuda() && k_data.device() == q_data.device() &&
                k_data.scalar_type() == at::kChar && k_data.dim() == 2 &&
                k_data.size(1) == 64 && k_data.is_contiguous(),
                "K must be contiguous packed E2M1 FP4 int8 [L,64]");
    TORCH_CHECK(reinterpret_cast<uintptr_t>(k_data.data_ptr()) % 4 == 0,
                "K data pointer must be 4-byte aligned for buffer_load_dwordx4");
    const int64_t l = k_data.size(0);
    TORCH_CHECK(k_scale.is_cuda() && k_scale.device() == q_data.device() &&
                k_scale.scalar_type() == at::kInt && k_scale.dim() == 1 &&
                k_scale.size(0) == l && k_scale.is_contiguous(),
                "K scale must be packed UE8M0 int32 [L]");
    TORCH_CHECK(weights.is_cuda() && weights.device() == q_data.device() &&
                weights.scalar_type() == at::kFloat && weights.dim() == 2 &&
                weights.size(0) == t && weights.size(1) == h &&
                weights.is_contiguous(), "weights must be contiguous FP32 [T,H]");
    TORCH_CHECK(ks.is_cuda() && ke.is_cuda() && ks.device() == q_data.device() &&
                ke.device() == q_data.device() && ks.scalar_type() == at::kInt &&
                ke.scalar_type() == at::kInt && ks.dim() == 1 && ke.dim() == 1 &&
                ks.size(0) == t && ke.size(0) == t && ks.is_contiguous() &&
                ke.is_contiguous(), "ks/ke must be contiguous int32 [T]");
    TORCH_CHECK(max_seqlen_k > 0 &&
                max_seqlen_k <= INT_MAX, "max_seqlen_k must be positive and int32-sized");
    TORCH_CHECK(l <= INT_MAX / 64 && t <= INT_MAX / (h * 256),
                "shape exceeds buffer offset limits");

    const at::hip::OptionalHIPGuardMasqueradingAsCUDA guard(q_data.device());
    hipDeviceProp_t properties{};
    int device = 0;
    TORCH_CHECK(hipGetDevice(&device) == hipSuccess &&
                hipGetDeviceProperties(&properties, device) == hipSuccess,
                "cannot query HIP device");
    const std::string arch(properties.gcnArchName);
    TORCH_CHECK(arch.rfind("gfx936", 0) == 0 || arch.rfind("gfx938", 0) == 0,
                "mqa_logits_bf16_fp4 requires gfx936 or gfx938, got ", arch);

    auto out = common::allocate_compact_output(q_data, t, max_seqlen_k);
    if (t == 0 || l == 0) return out;
    const int64_t out_stride = out.stride(0);
    const auto stream = at::hip::getCurrentHIPStream();
    const auto* q_ptr = reinterpret_cast<const bf16_t*>(q_data.data_ptr());
    const auto* k_ptr = reinterpret_cast<const uint8_t*>(k_data.data_ptr());
    const auto* sf_ptr = k_scale.data_ptr<int32_t>();
    const auto* w_ptr = weights.data_ptr<float>();
    const auto* ks_ptr = ks.data_ptr<int32_t>();
    const auto* ke_ptr = ke.data_ptr<int32_t>();
    auto* out_ptr = out.data_ptr<float>();

    const int num_cus = properties.multiProcessorCount;
    launch_tails(q_ptr, k_ptr, sf_ptr, w_ptr, ks_ptr, ke_ptr,
                 out_ptr, t, l, h, max_seqlen_k, out_stride, num_cus, stream);
    TORCH_CHECK(hipGetLastError() == hipSuccess, "BF16/FP4 MQA kernel launch failed");
    return out;
}

}  // namespace deepgemm::mqa::bf16_fp4
