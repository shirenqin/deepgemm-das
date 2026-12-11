// Host launcher + torch bindings for HCU gfx938 MegaMoE WFP4A8 (channelwise decode).
//
// Uses the same SymmBuffer (with decode=true) and FP8 activation preprocess as
// the FP8 decode_phased path, paired with 7D fp4_pair32 packed FP4 E2M1 weights
// and per-channel FP32 weight scales.

#define DG_MEGA_EXTERN_DEVICE_GLOBALS 1

#include <cstdint>
#include <string>
#include <vector>

#include <torch/python.h>
#include <ATen/cuda/CUDAContext.h>
#include <hip/hip_runtime.h>

#include "core/mega_moe_registry.h"
#include "kernels/buffer_layout.cuh"

namespace deep_gemm::mega::wfp4a8 {

static void wfp4a8_check_arch() {
    const auto* props = at::cuda::getCurrentDeviceProperties();
    const std::string arch =
        props && props->gcnArchName ? props->gcnArchName : "";
    TORCH_CHECK(arch.rfind("gfx938", 0) == 0,
                "WFP4A8 MegaMoE decode is only supported on HCU gfx938, got '",
                arch.empty() ? "<unknown>" : arch, "'");
}

static void wfp4a8_mega_moe_launch(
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
    wfp4a8_check_arch();

    TORCH_CHECK(y.is_cuda() && l1_weights.is_cuda() && l2_weights.is_cuda() &&
                    l1_weights_sf.is_cuda() && l2_weights_sf.is_cuda() &&
                    sym_buffer.is_cuda() && local_buffer.is_cuda(),
                "WFP4A8 MegaMoE: all tensors and buffers must be on CUDA/HIP device");
    const auto dev = y.device();
    TORCH_CHECK(l1_weights.device() == dev && l2_weights.device() == dev &&
                    l1_weights_sf.device() == dev && l2_weights_sf.device() == dev &&
                    sym_buffer.device() == dev && local_buffer.device() == dev,
                "WFP4A8 MegaMoE: all tensors and buffers must reside on the same device");
    TORCH_CHECK(y.scalar_type() == torch::kBFloat16, "WFP4A8 MegaMoE: y must be BF16");
    TORCH_CHECK(y.is_contiguous(), "WFP4A8 MegaMoE: y must be contiguous");
    TORCH_CHECK(l1_weights.scalar_type() == torch::kUInt8,
                "WFP4A8 MegaMoE: l1_weights must be packed FP4 uint8");
    TORCH_CHECK(l2_weights.scalar_type() == torch::kUInt8,
                "WFP4A8 MegaMoE: l2_weights must be packed FP4 uint8");
    TORCH_CHECK(l1_weights_sf.scalar_type() == torch::kFloat32 &&
                    l2_weights_sf.scalar_type() == torch::kFloat32,
                "WFP4A8 MegaMoE: weight scales must be FP32");
    TORCH_CHECK(l1_weights.is_contiguous() && l2_weights.is_contiguous(),
                "WFP4A8 MegaMoE: weights must be contiguous");
    TORCH_CHECK(l1_weights_sf.is_contiguous() && l2_weights_sf.is_contiguous(),
                "WFP4A8 MegaMoE: weight scales must be contiguous");
    TORCH_CHECK(activation_clamp >= 0.0f, "WFP4A8 MegaMoE: activation_clamp must be >= 0");

    const int num_tokens = static_cast<int>(y.size(0));
    const int hidden = static_cast<int>(y.size(1));
    const int num_ranks = static_cast<int>(sym_buffer_ptrs.size());
    TORCH_CHECK(num_ranks >= 1 && num_ranks <= kWfp4a8DecodeMaxRanks,
                "WFP4A8 MegaMoE decode supports 1 <= num_ranks <= 8, got ", num_ranks);
    TORCH_CHECK(num_tokens <= num_max_tokens_per_rank,
                "WFP4A8 MegaMoE: output rows exceed the buffer capacity");
    TORCH_CHECK(num_experts % num_ranks == 0,
                "WFP4A8 MegaMoE: num_experts must be divisible by num_ranks");
    const int num_experts_per_rank = num_experts / num_ranks;

    // Validate 7D fp4_pair32 weight layout: [E, K/64, N/32, 4, 16, 2, 8].
    TORCH_CHECK(l1_weights.dim() == 7 && l2_weights.dim() == 7,
                "WFP4A8 MegaMoE: weights must be 7D fp4_pair32 [E, K/64, N/32, 4, 16, 2, 8]");
    const int intermediate_hidden = static_cast<int>(l1_weights.size(2) * 32 / 2);
    TORCH_CHECK(num_topk == 6 && hidden == 5120 && intermediate_hidden == 2304,
                "WFP4A8 MegaMoE decode supports (TopK, H, IH) = (6, 5120, 2304)");

    auto check_fp4_pair32 = [](const torch::Tensor& w, const char* tag,
                               int64_t experts, int64_t n, int64_t k) {
        const auto s = w.sizes();
        TORCH_CHECK(s[0] == experts && s[1] == k / 64 && s[2] == n / 32 &&
                        s[3] == 4 && s[4] == 16 && s[5] == 2 && s[6] == 8,
                    "WFP4A8 MegaMoE: ", tag,
                    " weights must have shape [E, K/64, N/32, 4, 16, 2, 8] = [",
                    experts, ",", k / 64, ",", n / 32, ",4,16,2,8], got [",
                    s[0], ",", s[1], ",", s[2], ",", s[3], ",", s[4], ",",
                    s[5], ",", s[6], "]");
    };
    check_fp4_pair32(l1_weights, "l1", num_experts_per_rank, 2 * intermediate_hidden, hidden);
    check_fp4_pair32(l2_weights, "l2", num_experts_per_rank, hidden, intermediate_hidden);

    TORCH_CHECK(l1_weights_sf.dim() == 2 &&
                    l1_weights_sf.size(0) == num_experts_per_rank &&
                    l1_weights_sf.size(1) == 2 * intermediate_hidden,
                "WFP4A8 MegaMoE: l1_weights_sf shape mismatch");
    TORCH_CHECK(l2_weights_sf.dim() == 2 &&
                    l2_weights_sf.size(0) == num_experts_per_rank &&
                    l2_weights_sf.size(1) == hidden,
                "WFP4A8 MegaMoE: l2_weights_sf shape mismatch");

    // The WFP4A8 buffer is allocated with a full L1 pool.
    TORCH_CHECK(num_max_tokens_per_rank < 1024,
                "WFP4A8 MegaMoE decode requires num_max_tokens_per_rank < 1024 (non-ring pool), got ",
                num_max_tokens_per_rank);

    const int num_sms = at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
    TORCH_CHECK(num_sms > 0, "WFP4A8 MegaMoE: invalid CU count ", num_sms);
    TORCH_CHECK(num_experts_per_rank >= 1 && num_experts_per_rank <= kWfp4a8DecodeMaxExpertsPerRank,
                "WFP4A8 MegaMoE decode supports 1 <= experts_per_rank <= 128, got ",
                num_experts_per_rank);

    int** d_signal_ptrs = hcu::get_peer_signal_ptrs(
        static_cast<uint8_t*>(sym_buffer.data_ptr()), num_ranks);
    (void)signal_ptrs;

    auto stream = at::cuda::getCurrentCUDAStream().stream();
    auto& registry = KernelRegistry::instance();

    KernelHandle handle = kernel_handle;
    if (handle == kInvalidKernelHandle) {
        // Default fallback: BM=16, G1=256, G2=256, 4w, c4 resolved via compile-time kSpecHash.
        handle = registry.resolve_by_hash(
            Wfp4a8DecodeTileSpec<16, 256, 256, 4, 4>::kSpecHash,
            BufferLayout::DECODE_PHASED,
            static_cast<uint32_t>(num_topk),
            static_cast<uint32_t>(hidden),
            static_cast<uint32_t>(intermediate_hidden),
            static_cast<uint32_t>(num_experts_per_rank),
            static_cast<uint32_t>(num_ranks));
        TORCH_CHECK(handle != kInvalidKernelHandle,
                    "WFP4A8 MegaMoE decode: unsupported instance "
                    "(topk, hidden, ih, experts_per_rank, num_ranks) = (",
                    num_topk, ", ", hidden, ", ", intermediate_hidden, ", ",
                    num_experts_per_rank, ", ", num_ranks,
                    "). Supported: DeepSeek V4.1 (topk=6, hidden=5120, ih=2304).");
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

    registry.launch(handle, args, launch_config, num_sms, stream);
}

void register_wfp4a8_bindings(pybind11::module& m) {
    m.def("wfp4a8_mega_moe", &wfp4a8_mega_moe_launch,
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

}  // namespace deep_gemm::mega::wfp4a8
