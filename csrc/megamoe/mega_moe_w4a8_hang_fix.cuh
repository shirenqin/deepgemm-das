#pragma once

// Separate host/device entry for the opt-in W4A8_HANG_FIX path. No changes to
// the default launcher's BM, NGROUP, occupancy or synchronization policy.
#include "kernels/w4a8/mega_moe_kernel_hang_fix_w4a8_bm64.cuh"

namespace deep_gemm::mega::w4a8 {

__global__ void w4a8_hang_fix_prepare_kernel(
    uint8_t* sym, uint8_t* local, W4A8HangFixMailbox* box,
    uint64_t epoch, int ranks, int capacity, int experts_per_rank,
    int topk, int hidden, int intermediate_hidden) {
    // Each of the two slots is reused every other call. Wait before touching
    // ANY input or workspace: peers may still read the preceding generation.
    if (threadIdx.x == 0 && epoch > 2)
        for (int peer = 0; peer < ranks; ++peer)
            while (__hip_atomic_load(&box->peers[peer]->retired_epoch,
                       __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) < epoch - 2)
                __builtin_amdgcn_s_sleep(1);
    __syncthreads();
    auto* base = get_workspace_base(sym, ranks);
    const int experts = ranks * experts_per_rank;
    HCUMegaMoeWorkspace workspace(base, ranks, experts, capacity, topk);
    auto slices = slice_sym_buffers(base, local, ranks, experts,
                                   capacity, topk, hidden, intermediate_hidden);
    const auto* end = reinterpret_cast<const uint8_t*>(slices.l2_output_buffer.get_end_ptr());
    W4A8LocalControl cached(local + w4a8_bm64_control_offset(end - local),
                           workspace.num_max_pool_blocks);
    for (uint32_t e = threadIdx.x; e < uint32_t(experts); e += blockDim.x) {
        *workspace.get_expert_send_count_ptr(e) = 0;
        workspace.get_expert_recv_count_ptr()[e] = 0;
    }
    for (uint32_t e = threadIdx.x; e < uint32_t(experts_per_rank); e += blockDim.x)
        *workspace.get_expert_recv_count_sum_ptr(e) = 0;
    for (uint32_t m = threadIdx.x; m < workspace.num_max_pool_blocks; m += blockDim.x) {
        cached.l1_arrival()[m] = 0;
        cached.l2_mask()[m] = 0;
    }
    if (threadIdx.x < kW4A8HangFixWords) box->local[threadIdx.x] = 0;
    if (threadIdx.x == 0) {
        *cached.l1_ticket() = 0;
        *cached.l2_ticket() = 0;
    }
}

static void w4a8_hang_fix_check(hipError_t error) {
    TORCH_CHECK(error == hipSuccess, "W4A8 hang-fix: ", hipGetErrorString(error));
}

static int w4a8_hang_fix_env(const char* name, int fallback) {
    const char* value = std::getenv(name);
    return value && value[0] ? std::atoi(value) : fallback;
}

static bool w4a8_hang_fix_check_config(int ranks, int experts_per_rank,
                                      int topk, int hidden, int ih) {
    const bool v41 = hidden == 5120 && ih == 2304 && topk == 6 &&
        ((ranks == 4 && experts_per_rank == 48) ||
         (ranks == 8 && (experts_per_rank == 48 || experts_per_rank == 52 ||
                         experts_per_rank == 56)) ||
         (ranks == 16 && experts_per_rank == 24));
    const bool v42 = ranks == 16 &&
        (experts_per_rank == 16 || experts_per_rank == 17) &&
        hidden == 6144 && ih == 2048 && topk == 8;
    TORCH_CHECK(v41 || v42,
                "W4A8_HANG_FIX supports H5120/IH2304/topk6 with EP4 48, "
                "EP8 48, 52, or 56, or EP16 24 experts/rank, and "
                "H6144/IH2048/topk8 with EP16 16 or 17 experts/rank");
    return v42;
}

static void w4a8_hang_fix_check_buffers(const torch::Tensor& sym,
                                        const torch::Tensor& local,
                                        int ranks, int experts_per_rank,
                                        int capacity, int topk,
                                        int hidden, int ih) {
    const uint64_t need_sym = get_total_ipc_buffer_bytes(
        ranks, ranks * experts_per_rank, capacity, topk, hidden, ih);
    const uint64_t need_local = get_local_buffer_total_bytes(
        ranks, ranks * experts_per_rank, capacity, topk, hidden, ih);
    TORCH_CHECK(static_cast<uint64_t>(sym.numel()) * static_cast<uint64_t>(sym.element_size()) == need_sym &&
                static_cast<uint64_t>(local.numel()) * static_cast<uint64_t>(local.element_size()) == need_local,
                "W4A8_HANG_FIX buffer dimensions do not match the model");
}

static void w4a8_hang_fix_check_tensor(const torch::Tensor& t,
                                      const torch::Tensor& ref) {
    TORCH_CHECK(t.is_cuda() && t.device() == ref.device() && t.is_contiguous(),
                "W4A8 hang-fix tensors must be contiguous on the current GPU");
}

static void w4a8_hang_fix_check_stream(hipStream_t stream) {
    hipStreamCaptureStatus status;
    w4a8_hang_fix_check(hipStreamIsCapturing(stream, &status));
    TORCH_CHECK(status == hipStreamCaptureStatusNone,
                "W4A8_HANG_FIX supports eager execution only; disable it for graph capture");
}

static void w4a8_hang_fix_init(torch::Tensor mailbox, torch::Tensor words,
                               const std::vector<uint64_t>& peers) {
    TORCH_CHECK(peers.size() == 4 || peers.size() == 8 || peers.size() == 16,
                "W4A8_HANG_FIX supports EP4/EP8/EP16");
    w4a8_hang_fix_check_tensor(mailbox, words);
    TORCH_CHECK(mailbox.scalar_type() == torch::kInt8 &&
                mailbox.numel() >= sizeof(W4A8HangFixMailbox) &&
                words.scalar_type() == torch::kInt32 && words.is_contiguous() &&
                words.numel() == kW4A8HangFixWords, "invalid hang-fix control storage");
    W4A8HangFixMailbox box{};
    for (size_t i = 0; i < peers.size(); ++i) {
        TORCH_CHECK(peers[i], "null hang-fix peer mailbox");
        box.peers[i] = reinterpret_cast<W4A8HangFixMailbox*>(peers[i]);
    }
    box.local = reinterpret_cast<uint32_t*>(words.data_ptr());
    w4a8_hang_fix_check(hipMemcpy(mailbox.data_ptr(), &box, sizeof(box), hipMemcpyHostToDevice));
}

static void w4a8_hang_fix_prepare(torch::Tensor sym, torch::Tensor local,
    torch::Tensor mailbox, uint64_t epoch, int ranks, int capacity,
    int experts_per_rank, int topk, int hidden, int intermediate_hidden) {
    TORCH_CHECK(epoch > 0 && capacity > 0, "invalid hang-fix epoch/capacity");
    w4a8_hang_fix_check_config(ranks, experts_per_rank, topk, hidden, intermediate_hidden);
    w4a8_hang_fix_check_tensor(sym, local);
    w4a8_hang_fix_check_tensor(mailbox, local);
    w4a8_hang_fix_check_buffers(sym, local, ranks, experts_per_rank, capacity,
                                topk, hidden, intermediate_hidden);
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    w4a8_hang_fix_check_stream(stream);
    w4a8_hang_fix_prepare_kernel<<<1, 256, 0, stream>>>(
        static_cast<uint8_t*>(sym.data_ptr()), static_cast<uint8_t*>(local.data_ptr()),
        reinterpret_cast<W4A8HangFixMailbox*>(mailbox.data_ptr()), epoch, ranks, capacity,
        experts_per_rank, topk, hidden, intermediate_hidden);
    w4a8_hang_fix_check(hipGetLastError());
}

static void w4a8_hang_fix_launch(torch::Tensor y, torch::Tensor w1, torch::Tensor w2,
    torch::Tensor sf1_div16, torch::Tensor sf2_div16, torch::Tensor sym,
    torch::Tensor local, torch::Tensor mailbox, torch::Tensor words,
    uint64_t epoch, int rank, int ranks, int capacity, int topk, float clamp, bool fast_math) {
    TORCH_CHECK(rank >= 0 && rank < ranks && epoch > 0 && capacity > 0,
                "W4A8_HANG_FIX requires a valid rank and a prepared slot");
    TORCH_CHECK(y.dim() == 2 && y.size(0) <= capacity &&
                y.scalar_type() == torch::kBFloat16, "invalid hang-fix output");
    for (const auto& t : {y, w1, w2, sf1_div16, sf2_div16, sym, local, mailbox, words})
        w4a8_hang_fix_check_tensor(t, y);
    TORCH_CHECK(w1.dim() == 3 && w2.dim() == 3 &&
                w1.scalar_type() == torch::kInt8 && w2.scalar_type() == torch::kInt8,
                "W4A8_HANG_FIX requires 3D packed INT8 weights");
    const int hidden = y.size(1);
    const int ih = w2.size(2) * 2;
    const int epr = w1.size(0);
    const bool v42 = w4a8_hang_fix_check_config(ranks, epr, topk, hidden, ih);
    TORCH_CHECK(w1.sizes() == torch::IntArrayRef({epr, 2 * ih, hidden / 2}) &&
                w2.sizes() == torch::IntArrayRef({epr, hidden, ih / 2}),
                "W4A8_HANG_FIX weight dimensions do not match the model");
    TORCH_CHECK(sf1_div16.scalar_type() == torch::kFloat32 && sf1_div16.numel() == epr * 2 * ih &&
                sf2_div16.scalar_type() == torch::kFloat32 && sf2_div16.numel() == epr * hidden,
                "W4A8_HANG_FIX requires pre-divided FP32 per-channel scales");
    w4a8_hang_fix_check_buffers(sym, local, ranks, epr, capacity, topk, hidden, ih);
    // Keep the existing EP4/EP8 policy. EP16 follows the original launcher's
    // CU-based grid and shape-dependent NGROUP/prepull policy.
    const auto* props = at::cuda::getCurrentDeviceProperties();
    TORCH_CHECK(props != nullptr, "W4A8_HANG_FIX: device properties unavailable");
    const int default_grid = ranks == 16
        ? std::min(int(kW4A8Bm64L2TileCtas), int(props->multiProcessorCount) * 3) : 240;
    const int grid = w4a8_hang_fix_env("W4A8_GRID", default_grid);
    const int ngroup = w4a8_hang_fix_env("W4A8_L1_NGROUP",
                                       v42 ? (y.size(0) >= 2048 ? 4 : 1) : 3);
    TORCH_CHECK((v42 && (ngroup == 1 || ngroup == 2 || ngroup == 4)) ||
                (!v42 && ngroup == 3), "invalid W4A8_HANG_FIX L1 quant group");
    TORCH_CHECK(grid > 48 && grid <= kW4A8Bm64L2TileCtas,
                "W4A8_HANG_FIX grid must be in [49, ", kW4A8Bm64L2TileCtas, "]");
    TORCH_CHECK(w4a8_hang_fix_env("W4A8_BM", 64) == 64 &&
                w4a8_hang_fix_env("W4A8_NDISP", 48) == 48 &&
                w4a8_hang_fix_env("W4A8_LOCAL_CONTROL_CACHED", 1) == 1 &&
                w4a8_hang_fix_env("W4A8_BLOCK_TIMER", 0) == 0 &&
                w4a8_hang_fix_env("W4A8_SPIN_TRAP", 0) == 0 &&
                w4a8_hang_fix_env("W4A8_L2_PREEMPT_TAIL", 48) == 48,
                "W4A8_HANG_FIX requires BM64/dispatch48/cached control, timers off");
    const char* layout = std::getenv("W4A8_L1_LAYOUT");
    TORCH_CHECK(!layout || !layout[0] || std::string(layout) == "tile256",
                "W4A8_HANG_FIX requires W4A8_L1_LAYOUT=tile256");
    const int default_e = v42 ? (y.size(0) >= 256 ? std::min(2, epr) : 0) : 8;
    const int default_p = v42
        ? (y.size(0) >= 256 ? std::max(8, grid / (y.size(0) <= 1024 ? 12 : 6)) : 0) : 16;
    const int pre_e = w4a8_hang_fix_env("W4A8_L1_PREPULL_EXPERTS", default_e);
    const int pre_p = w4a8_hang_fix_env("W4A8_L1_PULL_SMS", default_p);
    TORCH_CHECK((pre_e == 0 && pre_p == 0) ||
                (pre_e > 0 && pre_e <= epr && pre_p > 0 && pre_p < 48),
                "W4A8_HANG_FIX needs E/P=0/0 or 1<=E<=experts/rank, 1<=P<48");
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    w4a8_hang_fix_check_stream(stream);
    const size_t smem = ((size_t(ranks) * epr * sizeof(uint32_t) + 255) / 256) * 256;
    // Preserve the measured variant: no watchdog, clocks or artificial LDS.
#define W4A8_HANG_FIX_LAUNCH(TOPK, H, IH, NGROUP)                                  \
    mega_moe_w4a8_kernel_hang_fix_bm64<                                            \
        TOPK, H, IH, 64, 4, 4, 2, 2, 512, 4, 48, 0, NGROUP, false>               \
        <<<grid, 256, smem, stream>>>(                                            \
            reinterpret_cast<hip_bfloat16*>(y.data_ptr()),                         \
            static_cast<const uint8_t*>(w1.data_ptr()),                            \
            static_cast<const uint8_t*>(w2.data_ptr()),                            \
            sf1_div16.data_ptr<float>(), sf2_div16.data_ptr<float>(),               \
            static_cast<uint8_t*>(sym.data_ptr()), static_cast<uint8_t*>(local.data_ptr()), \
            get_peer_signal_ptrs(static_cast<uint8_t*>(sym.data_ptr()), ranks),    \
            rank, epr, ranks, y.size(0), capacity, clamp, fast_math,               \
            nullptr, 0, nullptr, nullptr, pre_e, pre_p, 48, true,                   \
            reinterpret_cast<uint32_t*>(words.data_ptr()),                        \
            reinterpret_cast<W4A8HangFixMailbox*>(mailbox.data_ptr()), epoch, 16)
    if (!v42) {
        W4A8_HANG_FIX_LAUNCH(6, 5120, 2304, 3);
    } else {
        switch (ngroup) {
            case 2: W4A8_HANG_FIX_LAUNCH(8, 6144, 2048, 2); break;
            case 4: W4A8_HANG_FIX_LAUNCH(8, 6144, 2048, 4); break;
            default: W4A8_HANG_FIX_LAUNCH(8, 6144, 2048, 1); break;
        }
    }
#undef W4A8_HANG_FIX_LAUNCH
    w4a8_hang_fix_check(hipGetLastError());
}

static void register_w4a8_hang_fix_bindings(pybind11::module& m) {
    m.def("w4a8_hang_fix_context_size", []() { return sizeof(W4A8HangFixMailbox); });
    m.def("w4a8_hang_fix_control_words", []() { return uint32_t(kW4A8HangFixWords); });
    m.def("w4a8_hang_fix_init", &w4a8_hang_fix_init);
    m.def("w4a8_hang_fix_prepare", &w4a8_hang_fix_prepare);
    m.def("w4a8_mega_moe_hang_fix", &w4a8_hang_fix_launch,
          pybind11::call_guard<pybind11::gil_scoped_release>());
}

} // namespace deep_gemm::mega::w4a8
