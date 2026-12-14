// Host launcher, workspace sizing and torch bindings for gfx936/gfx938
// INT4 FAST3 decode with INT8 dispatch and FP32 Q256 SwiGLU quantization.

#define DG_MEGA_EXTERN_DEVICE_GLOBALS 1

#include <cstdint>
#include <string>
#include <vector>

#include <torch/python.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <hip/hip_runtime.h>

#include "core/mega_moe_registry.h"
#include "core/mega_moe_pdl.cuh"
#include "kernels/w4a8_decode/w4a8_arch_traits.cuh"

namespace deep_gemm::mega { void register_w4a8_decode_kernels(KernelRegistry&); }

namespace deep_gemm::mega::w4a8_decode {

static void w4a8_decode_check_arch() {
    const auto* props = at::cuda::getCurrentDeviceProperties();
    const std::string arch =
        props && props->gcnArchName ? props->gcnArchName : "";
    TORCH_CHECK(arch.rfind("gfx938", 0) == 0 || arch.rfind("gfx936", 0) == 0,
                "W4A8 MegaMoE decode is only supported on HCU gfx936/gfx938, got '",
                arch.empty() ? "<unknown>" : arch, "'");
}

static void w4a8_decode_mega_moe_launch(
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
    const LaunchConfig& launch_config) {
    w4a8_decode_check_arch();

    TORCH_CHECK(y.is_cuda() && l1_weights.is_cuda() && l2_weights.is_cuda() &&
                    l1_weights_sf.is_cuda() && l2_weights_sf.is_cuda() &&
                    sym_buffer.is_cuda() && local_buffer.is_cuda(),
                "W4A8 MegaMoE: all tensors and buffers must be on CUDA/HIP device");
    const auto dev = y.device();
    TORCH_CHECK(l1_weights.device() == dev && l2_weights.device() == dev &&
                    l1_weights_sf.device() == dev && l2_weights_sf.device() == dev &&
                    sym_buffer.device() == dev && local_buffer.device() == dev,
                "W4A8 MegaMoE: all tensors and buffers must reside on the same device");
    TORCH_CHECK(y.scalar_type() == torch::kBFloat16, "W4A8 MegaMoE: y must be BF16");
    TORCH_CHECK(y.is_contiguous(), "W4A8 MegaMoE: y must be contiguous");
    TORCH_CHECK(l1_weights.scalar_type() == torch::kUInt8,
                "W4A8 MegaMoE: l1_weights must be packed INT4 uint8");
    TORCH_CHECK(l2_weights.scalar_type() == torch::kUInt8,
                "W4A8 MegaMoE: l2_weights must be packed INT4 uint8");
    TORCH_CHECK(l1_weights_sf.scalar_type() == torch::kFloat32 &&
                    l2_weights_sf.scalar_type() == torch::kFloat32,
                "W4A8 MegaMoE: weight scales must be FP32");
    TORCH_CHECK(l1_weights.is_contiguous() && l2_weights.is_contiguous(),
                "W4A8 MegaMoE: weights must be contiguous");
    TORCH_CHECK(l1_weights_sf.is_contiguous() && l2_weights_sf.is_contiguous(),
                "W4A8 MegaMoE: weight scales must be contiguous");
    TORCH_CHECK(activation_clamp >= 0.0f, "W4A8 MegaMoE: activation_clamp must be >= 0");

    TORCH_CHECK(y.dim() == 2, "W4A8 decode: y must be 2D");
    const int num_tokens = static_cast<int>(y.size(0));
    const int hidden = static_cast<int>(y.size(1));
    const int num_ranks = static_cast<int>(sym_buffer_ptrs.size());
    TORCH_CHECK(num_ranks >= 1 && num_ranks <= kMaxRanks,
                "W4A8 MegaMoE decode supports 1 <= num_ranks <= 8, got ", num_ranks);
    TORCH_CHECK(num_tokens <= num_max_tokens_per_rank,
                "W4A8 MegaMoE: output rows exceed the buffer capacity");
    TORCH_CHECK(num_experts > 0 && num_experts % num_ranks == 0,
                "W4A8 MegaMoE: num_experts must be divisible by num_ranks");
    const int num_experts_per_rank = num_experts / num_ranks;

    // Validate 7D int4_pair32_gupair_fast3 weight layout: [E, K/64, N/32, 4, 16, 2, 8].
    TORCH_CHECK(l1_weights.dim() == 7 && l2_weights.dim() == 7,
                "W4A8 MegaMoE: weights must be 7D int4_pair32_gupair_fast3 [E, K/64, N/32, 4, 16, 2, 8]");
    const int intermediate_hidden = static_cast<int>(l1_weights.size(2) * 32 / 2);
    TORCH_CHECK(((num_topk == 6 || num_topk == 3) && hidden == 5120 && intermediate_hidden == 2304) ||
                    (num_topk == 8 && hidden == 6144 && intermediate_hidden == 2048),
                "W4A8 MegaMoE decode supports (TopK, H, IH) = (6/3, 5120, 2304) or (8, 6144, 2048)");

    auto check_int4_pair32_gupair_fast3 = [](const torch::Tensor& w, const char* tag,
                               int64_t experts, int64_t n, int64_t k) {
        const auto s = w.sizes();
        TORCH_CHECK(s[0] == experts && s[1] == k / 64 && s[2] == n / 32 &&
                        s[3] == 4 && s[4] == 16 && s[5] == 2 && s[6] == 8,
                    "W4A8 MegaMoE: ", tag,
                    " weights must have shape [E, K/64, N/32, 4, 16, 2, 8] = [",
                    experts, ",", k / 64, ",", n / 32, ",4,16,2,8], got [",
                    s[0], ",", s[1], ",", s[2], ",", s[3], ",", s[4], ",",
                    s[5], ",", s[6], "]");
    };
    check_int4_pair32_gupair_fast3(l1_weights, "l1", num_experts_per_rank, 2 * intermediate_hidden, hidden);
    check_int4_pair32_gupair_fast3(l2_weights, "l2", num_experts_per_rank, hidden, intermediate_hidden);

    TORCH_CHECK(l1_weights_sf.dim() == 2 &&
                    l1_weights_sf.size(0) == num_experts_per_rank &&
                    l1_weights_sf.size(1) == 2 * intermediate_hidden,
                "W4A8 MegaMoE: l1_weights_sf shape mismatch");
    TORCH_CHECK(l2_weights_sf.dim() == 2 &&
                    l2_weights_sf.size(0) == num_experts_per_rank &&
                    l2_weights_sf.size(1) == hidden,
                "W4A8 MegaMoE: l2_weights_sf shape mismatch");

    TORCH_CHECK(y.dim() == 2 && sym_buffer.element_size() == 1 &&
                    local_buffer.element_size() == 1 &&
                    sym_buffer.is_contiguous() && local_buffer.is_contiguous(),
                "W4A8 decode: output must be 2D and buffers contiguous uint8");
    TORCH_CHECK(rank_idx >= 0 && rank_idx < num_ranks && num_tokens >= 0,
                "W4A8 decode: invalid rank or token count");
    const at::cuda::CUDAGuard device_guard(y.device());
    // Decode uses a full L1 pool; require 4-token alignment so IPC float/int64/16B regions stay 16B-aligned.
    TORCH_CHECK(num_max_tokens_per_rank > 0 && num_max_tokens_per_rank < 1024 &&
                    (num_max_tokens_per_rank % 4) == 0,
                "W4A8 MegaMoE decode requires 4-aligned num_max_tokens_per_rank in [4, 1020], got ",
                num_max_tokens_per_rank);

    const int num_sms = at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
    TORCH_CHECK(num_sms > 0, "W4A8 MegaMoE: invalid CU count ", num_sms);
    TORCH_CHECK(num_experts_per_rank >= 1 && num_experts_per_rank <= kMaxExpertsPerRank,
                "W4A8 MegaMoE decode supports 1 <= experts_per_rank <= 128, got ",
                num_experts_per_rank);

    const DecodeSlices expected(nullptr, nullptr, num_ranks, num_experts, num_max_tokens_per_rank,
                                num_topk, hidden, intermediate_hidden, num_sms);
    TORCH_CHECK(static_cast<uint64_t>(local_buffer.nbytes()) >= expected.local_bytes &&
                    static_cast<uint64_t>(sym_buffer.nbytes()) >= hcu::get_total_ipc_buffer_bytes(
                        num_ranks, num_experts, num_max_tokens_per_rank, num_topk, hidden, intermediate_hidden),
                "W4A8 decode: buffer allocation is too small; use the decode allocator");
    int** d_signal_ptrs = hcu::get_peer_signal_ptrs(
        static_cast<uint8_t*>(sym_buffer.data_ptr()), num_ranks);
    (void)signal_ptrs;

    auto stream = at::cuda::getCurrentCUDAStream().stream();
    auto& registry = KernelRegistry::instance();

    KernelHandle handle = kernel_handle;
    if (handle == kInvalidKernelHandle) {
        // Prefer the smallest split companion when explicitly/automatically
        // enabled; retain the existing monolithic fallback if AOT pruned it.
        if (w4a8_use_split(at::cuda::getCurrentDeviceProperties()->gcnArchName, stream)) {
            handle = registry.resolve_by_hash(
                W4a8DecodeTileSpec<16, 128, 256, 4, 4>::kSpecHash,
                BufferLayout::W4A8_DECODE_PHASED, num_topk, hidden, intermediate_hidden,
                num_experts_per_rank, num_ranks);
        }
        if (handle == kInvalidKernelHandle) handle = registry.resolve_by_hash(
            W4a8DecodeTileSpec<16, 128, 128, 4, 4>::kSpecHash,
            BufferLayout::W4A8_DECODE_PHASED,
            static_cast<uint32_t>(num_topk),
            static_cast<uint32_t>(hidden),
            static_cast<uint32_t>(intermediate_hidden),
            static_cast<uint32_t>(num_experts_per_rank),
            static_cast<uint32_t>(num_ranks));
        TORCH_CHECK(handle != kInvalidKernelHandle,
                    "W4A8 MegaMoE decode: unsupported instance "
                    "(topk, hidden, ih, experts_per_rank, num_ranks) = (",
                    num_topk, ", ", hidden, ", ", intermediate_hidden, ", ",
                    num_experts_per_rank, ", ", num_ranks,
                    "). Supported: V4.1 (topk=6/3, hidden=5120, ih=2304) and V4.2 (topk=8, hidden=6144, ih=2048).");
    }

    MegaMoeTensorArgs args{};
    args.y                       = reinterpret_cast<hip_bfloat16*>(y.data_ptr());
    args.l1_weights              = l1_weights.data_ptr<uint8_t>();
    args.l2_weights              = l2_weights.data_ptr<uint8_t>();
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
    args.activation_clamp        = activation_clamp;
    args.fast_math               = fast_math;

    const auto* meta = registry.get_meta(handle);
    TORCH_CHECK(meta && meta->buffer_layout == BufferLayout::W4A8_DECODE_PHASED &&
                    meta->act_dtype == DType::INT8 && meta->weight_layout == WeightLayout::INT4_PAIR32_GUPAIR_FAST3 &&
                    meta->topk == static_cast<uint32_t>(num_topk) &&
                    meta->hidden == static_cast<uint32_t>(hidden) && meta->ih == static_cast<uint32_t>(intermediate_hidden),
                "W4A8 decode: kernel_handle does not match the decode contract/shape");
    TORCH_CHECK(meta->supports_runtime && meta->supports_runtime(args, launch_config, num_sms),
                "W4A8 decode: unsupported runtime launch configuration");
    if (w4a8_use_split(at::cuda::getCurrentDeviceProperties()->gcnArchName, stream) &&
        launch_w4a8_decode_pdl(meta->spec_hash, meta->topk, args, launch_config, num_sms, stream))
        return;
    registry.launch(handle, args, launch_config, num_sms, stream);
}

static std::tuple<int64_t, int64_t, pybind11::object> get_decode_buffer_size(
    int ranks, int experts, int capacity, int topk, int hidden, int ih) {
    w4a8_decode_check_arch();
    TORCH_CHECK(ranks >= 1 && ranks <= static_cast<int>(kMaxRanks) && experts > 0 && experts % ranks == 0,
                "W4A8 decode: requires 1..8 ranks with evenly partitioned experts");
    TORCH_CHECK(experts / ranks <= static_cast<int>(kMaxExpertsPerRank) && capacity > 0 && capacity < 1024,
                "W4A8 decode: requires 1..128 experts/rank and capacity in [1, 1023]");
    TORCH_CHECK(((topk == 6 || topk == 3) && hidden == 5120 && ih == 2304) ||
                    (topk == 8 && hidden == 6144 && ih == 2048),
                "W4A8 decode supports (6/3, 5120, 2304) or (8, 6144, 2048)");
    const int cus = at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
    TORCH_CHECK(cu_mask_matches(kCuMask64Or72Or80, cus), "W4A8 decode: unsupported CU count ", cus);
    const DecodeSlices sizing(nullptr, nullptr, ranks, experts, capacity, topk, hidden, ih, cus);
    const uint64_t ipc_bytes = hcu::get_total_ipc_buffer_bytes(ranks, experts, capacity, topk, hidden, ih);
    auto slice_fn = pybind11::cpp_function([=](const torch::Tensor& ipc, const torch::Tensor& local) {
        TORCH_CHECK(ipc.is_cuda() && local.is_cuda() && ipc.device() == local.device() &&
                        ipc.element_size() == 1 && local.element_size() == 1 &&
                        ipc.is_contiguous() && local.is_contiguous() &&
                        static_cast<uint64_t>(ipc.nbytes()) >= ipc_bytes &&
                        static_cast<uint64_t>(local.nbytes()) >= sizing.local_bytes,
                    "W4A8 decode: invalid IPC/local allocation");
        auto* ipc_base = static_cast<uint8_t*>(ipc.data_ptr());
        const DecodeSlices b(hcu::get_workspace_base(ipc_base, ranks), static_cast<uint8_t*>(local.data_ptr()),
                             ranks, experts, capacity, topk, hidden, ih, cus);
        const int64_t pool = b.l1_token_buffer.num_max_tokens;
        const auto i8 = torch::TensorOptions().dtype(torch::kInt8).device(ipc.device());
        const auto f32 = i8.dtype(torch::kFloat32);
        const auto i64 = i8.dtype(torch::kInt64);
        return pybind11::make_tuple(
            torch::from_blob(b.input_token_buffer.base, {capacity, hidden}, i8),
            torch::from_blob(b.input_sf_buffer.base, {capacity}, f32),
            torch::from_blob(b.input_topk_idx_buffer.base, {capacity, topk}, i64),
            torch::from_blob(b.input_topk_weights_buffer.base, {capacity, topk}, f32),
            torch::from_blob(b.l1_token_buffer.base, {pool, hidden}, i8),
            torch::from_blob(b.l1_sf_buffer.base, {pool}, f32),
            torch::from_blob(b.l2_token_buffer.base, {pool, ih}, i8),
            torch::from_blob(b.l2_sf_buffer.base, {pool, ih / 256}, f32));
    });
    return {static_cast<int64_t>(ipc_bytes), static_cast<int64_t>(sizing.local_bytes), slice_fn};
}

void register_w4a8_decode_bindings(pybind11::module& m) {
    // Module initialization precedes Python queries. Keep registration in this
    // optional translation unit without changing the existing registry tree.
    register_w4a8_decode_kernels(KernelRegistry::instance());
    m.def("get_symm_buffer_size_for_w4a8_decode", &get_decode_buffer_size,
          pybind11::arg("num_ranks"), pybind11::arg("num_experts"),
          pybind11::arg("num_max_tokens_per_rank"), pybind11::arg("num_topk"),
          pybind11::arg("hidden"), pybind11::arg("intermediate_hidden"));
    m.def("get_w4a8_decode_pdl_preproc_flag", [](
              const torch::Tensor& local, int ranks, int experts, int capacity, int topk, int hidden, int ih) {
        const int cus = at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
        const DecodeSlices b(nullptr, static_cast<uint8_t*>(local.data_ptr()),
                             ranks, experts, capacity, topk, hidden, ih, cus);
        auto opts = torch::TensorOptions().dtype(torch::kInt32).device(local.device());
        return torch::from_blob(b.pdl_preproc_done, {1}, opts);
    });
    m.def("w4a8_hygon_pdl_preproc_active", [](int num_tokens) {
        if (num_tokens <= 0)
            return false;
        const auto* props = at::cuda::getCurrentDeviceProperties();
        const char* arch = props && props->gcnArchName ? props->gcnArchName : "";
        auto stream = at::cuda::getCurrentCUDAStream().stream();
        return w4a8_use_split(arch, stream) && hygon_hw_pdl_enabled(stream) &&
               hygon_pdl_preproc_enabled() && num_tokens <= hygon_pdl_max_tokens();
    });
    m.def("w4a8_decode", &w4a8_decode_mega_moe_launch,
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
          pybind11::call_guard<pybind11::gil_scoped_release>());
}

}  // namespace deep_gemm::mega::w4a8_decode
