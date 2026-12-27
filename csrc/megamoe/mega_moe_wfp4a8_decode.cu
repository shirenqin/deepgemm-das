// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT

// Host launcher + torch bindings for HCU gfx938 MegaMoE WFP4A8 Decode.
//
// Consumes the unified Prefill/Decode weight contract:
//   * HIPC N32 + TILE256 + BF8 Packed8 weights ([E, N, K/2, 1, 1] or [E, K/64, N/32, 4, 32, 8, 1, 1])
//   * Raw per-output-channel FP32 weight scales (TILE256 order for L1, contiguous for L2)
//   * decode_phased SymmBuffer (decode=true, num_max_tokens_per_rank <= 512)

#define DG_MEGA_EXTERN_DEVICE_GLOBALS 1

#include <cstdint>
#include <string>
#include <vector>

#include <torch/python.h>
#include <ATen/cuda/CUDAContext.h>
#include <hip/hip_runtime.h>

#include "core/mega_moe_registry.h"
#include "core/wfp4a8_validation.h"
#include "kernels/buffer_layout.cuh"
#include "kernels/wfp4a8_decode/buffer_layout_wfp4a8_decode.cuh"

namespace deep_gemm::mega::wfp4a8_decode {

static void wfp4a8_decode_check_arch() {
    const auto* props = at::cuda::getCurrentDeviceProperties();
    const std::string arch =
        props && props->gcnArchName ? props->gcnArchName : "";
    TORCH_CHECK(arch.rfind("gfx938", 0) == 0,
                "WFP4A8 MegaMoE decode is only supported on HCU gfx938, got '",
                arch.empty() ? "<unknown>" : arch, "'");
}

static void wfp4a8_decode_mega_moe_launch(
    const torch::Tensor& y,
    const torch::Tensor& l1_weights,
    const torch::Tensor& l2_weights,
    const torch::Tensor& l1_weights_sf,
    const torch::Tensor& l2_weights_sf,
    const torch::Tensor& sym_buffer,
    const torch::Tensor& local_buffer,
    const std::vector<int64_t>& sym_buffer_ptrs,
    const std::vector<int64_t>& signal_ptrs,
    int rank_idx,
    int num_max_tokens_per_rank,
    int num_experts,
    int num_topk,
    float activation_clamp,
    bool fast_math,
    KernelHandle kernel_handle,
    const LaunchConfig& launch_config,
    const c10::optional<torch::Tensor>& x_bf16 = c10::nullopt,
    const c10::optional<torch::Tensor>& topk_idx = c10::nullopt,
    const c10::optional<torch::Tensor>& topk_weights = c10::nullopt) {
    wfp4a8_decode_check_arch();

    TORCH_CHECK(y.is_cuda() && l1_weights.is_cuda() && l2_weights.is_cuda() &&
                    l1_weights_sf.is_cuda() && l2_weights_sf.is_cuda() &&
                    sym_buffer.is_cuda() && local_buffer.is_cuda(),
                "WFP4A8 MegaMoE decode: all tensors and buffers must be on CUDA/HIP device");
    const auto dev = y.device();
    TORCH_CHECK(l1_weights.device() == dev && l2_weights.device() == dev &&
                    l1_weights_sf.device() == dev && l2_weights_sf.device() == dev &&
                    sym_buffer.device() == dev && local_buffer.device() == dev,
                "WFP4A8 MegaMoE decode: all tensors and buffers must reside on the same device");
    TORCH_CHECK(y.dim() == 2, "WFP4A8 MegaMoE decode: y must be 2D [num_tokens, hidden], got dim=", y.dim());
    TORCH_CHECK(y.scalar_type() == torch::kBFloat16, "WFP4A8 MegaMoE decode: y must be BF16");
    TORCH_CHECK(y.is_contiguous(), "WFP4A8 MegaMoE decode: y must be contiguous");
    TORCH_CHECK(l1_weights_sf.scalar_type() == torch::kFloat32 &&
                    l2_weights_sf.scalar_type() == torch::kFloat32,
                "WFP4A8 MegaMoE decode: weight scales must be FP32");
    TORCH_CHECK(l1_weights_sf.is_contiguous() && l2_weights_sf.is_contiguous(),
                "WFP4A8 MegaMoE decode: weight scales must be contiguous");
    TORCH_CHECK(activation_clamp >= 0.0f, "WFP4A8 MegaMoE decode: activation_clamp must be >= 0");

    const int num_tokens = static_cast<int>(y.size(0));
    const int hidden = static_cast<int>(y.size(1));
    const int num_ranks = static_cast<int>(sym_buffer_ptrs.size());
    TORCH_CHECK(num_ranks >= 1 && num_ranks <= static_cast<int>(wfp4a8::kWfp4a8DecodeMaxRanks),
                "WFP4A8 MegaMoE decode supports 1 <= num_ranks <= 8, got ", num_ranks);
    TORCH_CHECK(rank_idx >= 0 && rank_idx < num_ranks,
                "WFP4A8 MegaMoE decode: rank_idx=", rank_idx, " out of range [0, ", num_ranks, ")");
    TORCH_CHECK(num_tokens >= 0 && num_tokens <= num_max_tokens_per_rank,
                "WFP4A8 MegaMoE decode: output rows exceed the buffer capacity");
    TORCH_CHECK(num_experts > 0 && num_experts % num_ranks == 0,
                "WFP4A8 MegaMoE decode: num_experts must be positive and divisible by num_ranks");
    const int num_experts_per_rank = num_experts / num_ranks;

    // Validate unified Prefill/Decode BF8 Packed8 weight format via shared validator.
    const auto w1_info = wfp4a8_common::parse_bf8_packed8_weight(l1_weights, "l1");
    const auto w2_info = wfp4a8_common::parse_bf8_packed8_weight(l2_weights, "l2");
    const int64_t ep_r1 = w1_info.experts, ih2 = w1_info.n, hid1 = w1_info.k;
    const int64_t ep_r2 = w2_info.experts, hid2 = w2_info.n, ih = w2_info.k;

    const int intermediate_hidden = static_cast<int>(ih);
    TORCH_CHECK(ep_r1 == num_experts_per_rank && ep_r2 == num_experts_per_rank,
                "WFP4A8 MegaMoE decode: expert count mismatch");
    TORCH_CHECK(hid1 == hidden && hid2 == hidden && ih2 == 2 * ih,
                "WFP4A8 MegaMoE decode: weight shape mismatch");
    TORCH_CHECK(num_topk >= 1 && num_topk <= static_cast<int>(wfp4a8::kWfp4a8DecodeMaxTopK),
                "WFP4A8 MegaMoE decode supports 1 <= num_topk <= ",
                wfp4a8::kWfp4a8DecodeMaxTopK, ", got ", num_topk);
    TORCH_CHECK(hidden >= 256 && hidden <= static_cast<int>(wfp4a8::kWfp4a8DecodeMaxHidden) &&
                    (hidden % 256 == 0),
                "WFP4A8 MegaMoE decode requires hidden % 256 == 0 in [256, ",
                wfp4a8::kWfp4a8DecodeMaxHidden, "], got ", hidden);
    TORCH_CHECK(intermediate_hidden >= 256 &&
                    intermediate_hidden <= static_cast<int>(wfp4a8::kWfp4a8DecodeMaxIH) &&
                    (intermediate_hidden % 256 == 0),
                "WFP4A8 MegaMoE decode requires intermediate_hidden % 256 == 0 in [256, ",
                wfp4a8::kWfp4a8DecodeMaxIH, "], got ", intermediate_hidden);

    TORCH_CHECK(l1_weights_sf.dim() == 2 &&
                    l1_weights_sf.size(0) == num_experts_per_rank &&
                    l1_weights_sf.size(1) == 2 * intermediate_hidden,
                "WFP4A8 MegaMoE decode: l1_weights_sf shape mismatch");
    TORCH_CHECK(l2_weights_sf.dim() == 2 &&
                    l2_weights_sf.size(0) == num_experts_per_rank &&
                    l2_weights_sf.size(1) == hidden,
                "WFP4A8 MegaMoE decode: l2_weights_sf shape mismatch");

    TORCH_CHECK(num_max_tokens_per_rank > 0 && num_max_tokens_per_rank <= kDecodeMaxTokens,
                "WFP4A8 MegaMoE decode requires 1 <= num_max_tokens_per_rank <= 512, got ",
                num_max_tokens_per_rank);

    const int num_sms = at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
    TORCH_CHECK(num_sms > 0, "WFP4A8 MegaMoE decode: invalid CU count ", num_sms);
    TORCH_CHECK(num_experts_per_rank >= 1 &&
                    num_experts_per_rank <= static_cast<int>(wfp4a8::kWfp4a8DecodeMaxExpertsPerRank),
                "WFP4A8 MegaMoE decode supports 1 <= experts_per_rank <= 128, got ",
                num_experts_per_rank);

    const uint64_t req_ipc = get_wfp4a8_decode_ipc_buffer_total_bytes(
        num_ranks, num_experts, num_max_tokens_per_rank, num_topk, hidden, intermediate_hidden);
    const uint64_t req_local = get_wfp4a8_decode_local_buffer_total_bytes(
        num_ranks, num_experts, num_max_tokens_per_rank, num_topk, hidden, intermediate_hidden,
        static_cast<uint32_t>(num_sms));
    wfp4a8_common::validate_buffer_bytes(sym_buffer, local_buffer, req_ipc, req_local);

    int** d_signal_ptrs = hcu::get_peer_signal_ptrs(
        static_cast<uint8_t*>(sym_buffer.data_ptr()), num_ranks);
    (void)signal_ptrs;

    auto stream = at::cuda::getCurrentCUDAStream().stream();
    auto& registry = KernelRegistry::instance();

    KernelHandle handle = kernel_handle;
    if (handle == kInvalidKernelHandle) {
        // Expected-tokens-per-expert-aware table-free dispatch (works for V4.1, V4.2, and generic shapes).
        using SmallC2   = Wfp4a8DecodeTileSpec<16, 512, 256, 8, 2>;
        using SmallC4   = Wfp4a8DecodeTileSpec<16, 512, 256, 4, 4>;
        using SmallC3   = Wfp4a8DecodeTileSpec<16, 512, 256, 8, 3>;
        using Med256    = Wfp4a8DecodeTileSpec<32, 512, 256, 8, 2>;
        using Large256  = Wfp4a8DecodeTileSpec<48, 512, 256, 8, 2>;
        using Large512  = Wfp4a8DecodeTileSpec<48, 512, 512, 8, 2>;
        using XLarge256 = Wfp4a8DecodeTileSpec<64, 512, 256, 8, 2>;
        using XLarge512 = Wfp4a8DecodeTileSpec<64, 512, 512, 8, 2>;

        const double exp_tok = (num_experts > 0)
            ? (static_cast<double>(num_ranks) * num_tokens * num_topk / static_cast<double>(num_experts))
            : static_cast<double>(num_tokens);
        const bool can_l2_512 = (hidden % 512 == 0);

        uint64_t preferred_hash = SmallC2::kSpecHash;
        if (exp_tok <= 0.75) {
            preferred_hash = (hidden <= 6144) ? SmallC3::kSpecHash : SmallC2::kSpecHash;
        } else if (exp_tok <= 4.5) {
            preferred_hash = (hidden <= 6144) ? SmallC4::kSpecHash : SmallC2::kSpecHash;
        } else if (exp_tok <= 10.0) {
            preferred_hash = (hidden <= 6144) ? SmallC3::kSpecHash : SmallC2::kSpecHash;
        } else if (exp_tok <= 22.0) {
            preferred_hash = Med256::kSpecHash;
        } else if (exp_tok <= 42.0) {
            preferred_hash = can_l2_512 ? Large512::kSpecHash : Large256::kSpecHash;
        } else {
            preferred_hash = can_l2_512 ? XLarge512::kSpecHash : XLarge256::kSpecHash;
        }

        handle = registry.resolve_by_hash(
            preferred_hash,
            BufferLayout::DECODE_PHASED,
            static_cast<uint32_t>(num_topk),
            static_cast<uint32_t>(hidden),
            static_cast<uint32_t>(intermediate_hidden),
            static_cast<uint32_t>(num_experts_per_rank),
            static_cast<uint32_t>(num_ranks));
        if (handle == kInvalidKernelHandle) {
            handle = registry.resolve_by_hash(
                SmallC2::kSpecHash,
                BufferLayout::DECODE_PHASED,
                static_cast<uint32_t>(num_topk),
                static_cast<uint32_t>(hidden),
                static_cast<uint32_t>(intermediate_hidden),
                static_cast<uint32_t>(num_experts_per_rank),
                static_cast<uint32_t>(num_ranks));
        }
        TORCH_CHECK(handle != kInvalidKernelHandle,
                    "WFP4A8 MegaMoE decode: unsupported instance "
                    "(topk, hidden, ih, experts_per_rank, num_ranks) = (",
                    num_topk, ", ", hidden, ", ", intermediate_hidden, ", ",
                    num_experts_per_rank, ", ", num_ranks,
                    "). Supported: specialized V4.1 (6,5120,2304), V4.2 (8,6144,2048), "
                    "and generic aligned shapes (hidden%256==0, ih%256==0, 1<=topk<=32).");
    }

    MegaMoeTensorArgs args{};
    args.y                       = reinterpret_cast<hip_bfloat16*>(y.data_ptr());
    args.l1_weights              = static_cast<const uint8_t*>(l1_weights.data_ptr());
    args.l2_weights              = static_cast<const uint8_t*>(l2_weights.data_ptr());
    args.l1_weights_scale        = l1_weights_sf.data_ptr<float>();
    args.l2_weights_scale        = l2_weights_sf.data_ptr<float>();
    args.sym_buffer              = static_cast<uint8_t*>(sym_buffer.data_ptr());
    args.local_buffer            = static_cast<uint8_t*>(local_buffer.data_ptr());
    args.signal_buffers          = d_signal_ptrs;
    args.rank_idx                = rank_idx;
    args.num_experts_per_rank    = num_experts_per_rank;
    args.num_ranks               = num_ranks;
    args.num_tokens              = num_tokens;
    args.num_max_tokens_per_rank = num_max_tokens_per_rank;
    args.num_topk                = num_topk;
    args.hidden                  = hidden;
    args.intermediate_hidden     = intermediate_hidden;
    args.activation_clamp        = activation_clamp;
    args.fast_math               = fast_math;

    const bool has_any_fused = x_bf16.has_value() || topk_idx.has_value() || topk_weights.has_value();
    if (has_any_fused) {
        TORCH_CHECK(x_bf16.has_value() && topk_idx.has_value() && topk_weights.has_value(),
                    "WFP4A8 MegaMoE decode fused preprocess requires all of (x_bf16, topk_idx, topk_weights)");
        const auto& xb = *x_bf16;
        const auto& ti = *topk_idx;
        const auto& tw = *topk_weights;
        TORCH_CHECK(xb.is_cuda() && ti.is_cuda() && tw.is_cuda() &&
                        xb.device() == dev && ti.device() == dev && tw.device() == dev,
                    "WFP4A8 MegaMoE decode fused inputs must reside on the same device as y");
        TORCH_CHECK(xb.scalar_type() == torch::kBFloat16 && xb.is_contiguous() &&
                        xb.dim() == 2 && xb.size(0) == num_tokens && xb.size(1) == hidden,
                    "WFP4A8 MegaMoE decode fused x_bf16 must be contiguous BF16 [num_tokens, hidden]");
        TORCH_CHECK(reinterpret_cast<uintptr_t>(xb.data_ptr()) % 16 == 0,
                    "WFP4A8 MegaMoE decode fused x_bf16 must be 16-byte aligned");
        TORCH_CHECK((ti.scalar_type() == torch::kInt64 || ti.scalar_type() == torch::kInt32) &&
                        ti.is_contiguous() && ti.dim() == 2 &&
                        ti.size(0) == num_tokens && ti.size(1) == num_topk,
                    "WFP4A8 MegaMoE decode fused topk_idx must be contiguous int64/int32 [num_tokens, num_topk]");
        TORCH_CHECK((tw.scalar_type() == torch::kFloat32 || tw.scalar_type() == torch::kBFloat16) &&
                        tw.is_contiguous() && tw.dim() == 2 &&
                        tw.size(0) == num_tokens && tw.size(1) == num_topk,
                    "WFP4A8 MegaMoE decode fused topk_weights must be contiguous float32/bf16 [num_tokens, num_topk]");
        args.x_bf16            = reinterpret_cast<const uint16_t*>(xb.data_ptr());
        args.topk_idx          = ti.data_ptr();
        args.topk_weights      = tw.data_ptr();
        args.topk_idx_i64      = (ti.scalar_type() == torch::kInt64);
        args.topk_weights_bf16 = (tw.scalar_type() == torch::kBFloat16);
    }

    registry.launch(handle, args, launch_config, num_sms, stream);
}

static pybind11::tuple get_symm_buffer_size_for_wfp4a8_decode(
    int num_ranks,
    int num_experts,
    int num_max_tokens_per_rank,
    int num_topk,
    int hidden,
    int intermediate_hidden) {
    TORCH_CHECK(num_max_tokens_per_rank > 0 && num_max_tokens_per_rank <= kDecodeMaxTokens,
                "WFP4A8 MegaMoE decode requires capacity in [1, 512]");
    const int num_sms = at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
    const uint64_t ipc_bytes = get_wfp4a8_decode_ipc_buffer_total_bytes(
        num_ranks, num_experts, num_max_tokens_per_rank, num_topk, hidden, intermediate_hidden);
    const uint64_t local_bytes = get_wfp4a8_decode_local_buffer_total_bytes(
        num_ranks, num_experts, num_max_tokens_per_rank, num_topk, hidden, intermediate_hidden,
        static_cast<uint32_t>(num_sms));
    const uint32_t pool_tokens = get_compact_pool_tokens(
        num_ranks, num_experts, num_max_tokens_per_rank, num_topk);
    const uint32_t epr = (num_ranks > 0) ? (num_experts / num_ranks) : num_experts;
    const int64_t push_total_slots =
        static_cast<int64_t>(epr) * get_push_max_recv_per_expert(num_ranks, num_max_tokens_per_rank);

    auto slice_fn = pybind11::cpp_function(
        [num_ranks, num_experts, num_max_tokens_per_rank, num_topk,
         hidden, intermediate_hidden, pool_tokens, push_total_slots](
            const torch::Tensor& ipc_buf, const torch::Tensor& local_buf) {
            auto* sym_ptr = static_cast<uint8_t*>(ipc_buf.data_ptr());
            auto* local_ptr = static_cast<uint8_t*>(local_buf.data_ptr());
            const auto slices = slice_wfp4a8_decode_buffers(
                sym_ptr, local_ptr, num_ranks, num_experts, num_max_tokens_per_rank,
                num_topk, hidden, intermediate_hidden);
            const auto dev = ipc_buf.device();
            auto mk = [&](void* ptr, std::vector<int64_t> shape, torch::ScalarType dt) {
                return torch::from_blob(ptr, shape, torch::TensorOptions().dtype(dt).device(dev));
            };
            return pybind11::make_tuple(
                mk(slices.input_token_buffer.base, {num_max_tokens_per_rank, hidden}, torch::kInt8),
                mk(slices.input_sf_buffer.base, {num_max_tokens_per_rank}, torch::kFloat32),
                mk(slices.input_topk_idx_buffer.base, {num_max_tokens_per_rank, num_topk}, torch::kInt64),
                mk(slices.input_topk_weights_buffer.base, {num_max_tokens_per_rank, num_topk}, torch::kFloat32),
                mk(slices.l1_token_buffer.base, {push_total_slots, hidden}, torch::kInt8),
                mk(slices.l1_sf_buffer.base, {push_total_slots}, torch::kFloat32),
                mk(slices.l2_token_buffer.base, {static_cast<int64_t>(pool_tokens), intermediate_hidden}, torch::kInt8),
                mk(slices.decode_l2_sf_buffer.base, {static_cast<int64_t>(pool_tokens), static_cast<int64_t>(intermediate_hidden / 256)}, torch::kFloat32));
        });
    return pybind11::make_tuple(ipc_bytes, local_bytes, slice_fn);
}

void register_wfp4a8_decode_bindings(pybind11::module& m) {
    m.def("get_symm_buffer_size_for_wfp4a8_decode", &get_symm_buffer_size_for_wfp4a8_decode,
          pybind11::arg("num_ranks"), pybind11::arg("num_experts"),
          pybind11::arg("num_max_tokens_per_rank"), pybind11::arg("num_topk"),
          pybind11::arg("hidden"), pybind11::arg("intermediate_hidden"));
    m.def("wfp4a8_decode_mega_moe", &wfp4a8_decode_mega_moe_launch,
          pybind11::arg("y"),
          pybind11::arg("l1_weights"), pybind11::arg("l2_weights"),
          pybind11::arg("l1_weights_sf"), pybind11::arg("l2_weights_sf"),
          pybind11::arg("sym_buffer"), pybind11::arg("local_buffer"),
          pybind11::arg("sym_buffer_ptrs"), pybind11::arg("signal_ptrs"),
          pybind11::arg("rank_idx"), pybind11::arg("num_max_tokens_per_rank"),
          pybind11::arg("num_experts"), pybind11::arg("num_topk"),
          pybind11::arg("activation_clamp"), pybind11::arg("fast_math"),
          pybind11::arg("kernel_handle") = kInvalidKernelHandle,
          pybind11::arg("launch_config") = LaunchConfig{},
          pybind11::arg("x_bf16") = c10::nullopt,
          pybind11::arg("topk_idx") = c10::nullopt,
          pybind11::arg("topk_weights") = c10::nullopt,
          pybind11::call_guard<pybind11::gil_scoped_release>());
}

}  // namespace deep_gemm::mega::wfp4a8_decode
