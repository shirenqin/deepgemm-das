// Host launcher + torch bindings for HCU MegaMoE W4A8.
//
// 与 W8A8 的 csrc/megamoe/mega_moe.cu 并列，互不引用：
//   - W4A8 kernel 树在 kernels/w4a8/，命名空间 deep_gemm::mega::w4a8；
//   - buffer 尺寸/slice 走本文件的 get_symm_buffer_size_for_w4a8_mega_moe，
//     IPC 头（peer buffer ptrs / signal ptrs / runtime_num_tokens）与 W8A8
//     完全一致，所以 SymmBuffer 的 peer 指针安装与销毁逻辑不需要分支；
//   - V4.1 EP8/384 experts uses BM16 for local T<=96, BM64 otherwise.
//     W4A8_BM=16/32/64 explicitly overrides the heuristic. Each small BM
//     has plain and TILE256 L1 weight layouts (four additional instances).
//     Grid and dispatch CTA count are runtime values; spin trap is disabled.
//   - BM64 uses runtime grid sizes; BM16/32 use grid=64/dispatch=2.
//     All BMs share the count-pull and CTA0 rank-barrier protocol.
//     Scratch capacity and full-grid residency are checked on the host.
//   - E/P pre-pull split remains a runtime parameter for both shapes.
//
// 默认值策略（host 内部选，env 只做覆盖；调用方无需设任何环境变量）：
//   W4A8_BM               不设置：V4.1 EP8/384 experts 且 T<=96 用16，否则64
//                          手动16/32/64优先；小BM固定grid=64/dispatch=2
//   W4A8_L1_LAYOUT        默认 tile256；BM16/32 也可选择 plain，权重/scale须匹配
//                          以下 grid/NGROUP/pre-pull 配置仅适用于 BM64
//   W4A8_L2_PREEMPT_TAIL   只允许 48
//   W4A8_SPIN_TRAP         仅允许 0
//   W4A8_L1_NGROUP         V4.1 默认 1；IH=2048 且 T>=2048 默认 4，否则 1
//   W4A8_L1_PREPULL_EXPERTS / W4A8_L1_PULL_SMS: 显式设置优先（0/0关闭）。
//     V4.1 EP8 NG3 cached/grid240 且 T>=1024：T<4096用16/24，否则8/16。
//     其余V4.1默认0/0；V4.2保留原启发式。范围1..epr、1..grid-1。
//                          两者必须同时为 0 或同时 > 0
//   W4A8_LOCAL_CONTROL_CACHED BM64 cached ticket/arrival/mask，默认1；0作IPC对照
//   W4A8_HOST_LOG          默认打印一行 [HOST] W4A8 launch …
//   W4A8_HOST_SYNC         默认 0：设 1 后 launch 后 hipStreamSynchronize
//   W4A8_GRID              默认 3 x CU，最多 240，且全 grid 必须可同时驻留
//   W4A8_NDISP             默认 48，必须满足 0 < dispatch < grid
//
// B scale：所有 W4A8 kernel 以 DIV_ACC16=false 存结果，host 把 L1/L2 的
// per-channel scale 各复制一份并除以 16 后传入，不改调用方的 tensor。

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <tuple>
#include <type_traits>
#include <vector>

#include <torch/python.h>
#include <ATen/cuda/CUDAContext.h>
#include <hip/hip_runtime.h>

#include "kernels/w4a8/params_w4a8.h"
#include "kernels/w4a8/workspace_w4a8.cuh"
#include "kernels/w4a8/buffer_layout_w4a8.cuh"
#include "kernels/w4a8/mega_moe_kernel_split_w4a8_bm64.cuh"
#include "kernels/w4a8/mega_moe_preprocess_int8.cuh"
#include "mega_moe_w4a8_hang_fix.cuh"

namespace deep_gemm::mega::w4a8 {

#ifndef DG_W4A8_WATCHDOG
#define DG_W4A8_WATCHDOG 1
#endif
static constexpr bool kW4A8Watchdog = DG_W4A8_WATCHDOG != 0;

// Grid and dispatch are runtime launch parameters. Scratch is sized for
// the largest supported grid; occupancy is checked for the selected kernel.
static constexpr int kW4A8CtasPerCu = 3;
static constexpr int kW4A8MaxNumSMs = kW4A8Bm64L2TileCtas;
static constexpr int kW4A8L2PreemptTail = 48;
// KA-W4A8-L1-PREPULL: E (pre-pull segment boundary) and P (pull-group CTA
// count) are runtime kernel arguments, so no compile-time value or instance
// whitelist lives here. See w4a8_prepull_from_env().

static int w4a8_env_int(const char* name, int def) {
    if (const char* env = std::getenv(name)) {
        if (env[0] != '\0') return std::atoi(env);
    }
    return def;
}

// Cached control is the BM64 default. The legacy live CPU watchdog
// directly dereferences IPC state, so retain its IPC mode while sampling.
static bool w4a8_cached_control_enabled() {
    const char* sampler=std::getenv("DG_HANG_WATCHDOG_S");
    if (sampler && std::atof(sampler)>0.0) return false;
    return w4a8_env_int("W4A8_LOCAL_CONTROL_CACHED",1)!=0;
}

static int w4a8_num_dispatch_sms() {
    return w4a8_env_int("W4A8_NDISP", 48);
}

// Default to three CTAs per CU; W4A8_GRID permits a runtime grid sweep.
struct W4A8GridPlan {
    int grid;
    int num_cus;
    int ctas_per_cu;
};

static W4A8GridPlan w4a8_grid_plan() {
    const auto* props = at::cuda::getCurrentDeviceProperties();
    TORCH_CHECK(props != nullptr, "W4A8: device properties unavailable");
    const int num_cus = static_cast<int>(props->multiProcessorCount);
    TORCH_CHECK(num_cus > 0, "W4A8: invalid device CU count");
    const int grid = w4a8_env_int("W4A8_GRID", num_cus * kW4A8CtasPerCu);
    TORCH_CHECK(grid > 0 && grid <= kW4A8MaxNumSMs,
                "W4A8_GRID must be in [1, ", kW4A8MaxNumSMs,
                "] to fit the per-CTA scratch, got ", grid);
    return {grid, num_cus, (grid + num_cus - 1) / num_cus};
}

// Returns (E, P). Both zero = legacy full pull. E/P are runtime kernel args,
// so any valid value is accepted and no template instance is needed. The
// shape/grid dependent upper bounds are checked in w4a8_mega_moe_launch().
static void w4a8_prepull_from_env(int* out_e, int* out_p, int num_tokens,
                                  int grid, int experts_per_rank,
                                  bool shape_v41, int num_ranks,
                                  int l1_ngroup) {
    const char* e_env = std::getenv("W4A8_L1_PREPULL_EXPERTS");
    const char* p_env = std::getenv("W4A8_L1_PULL_SMS");
    const bool e_set = (e_env != nullptr && e_env[0] != '\0');
    const bool p_set = (p_env != nullptr && p_env[0] != '\0');
    int e = 0, p = 0;
    if (e_set || p_set) {
        e = e_set ? w4a8_env_int("W4A8_L1_PREPULL_EXPERTS", 0) : 0;
        p = p_set ? w4a8_env_int("W4A8_L1_PULL_SMS", 0) : 0;
    } else if (shape_v41 && num_ranks == 8 && experts_per_rank == 48 &&
               l1_ngroup == 3 && grid == 240 && num_tokens >= 1024 &&
               w4a8_cached_control_enabled()) {
        // Measured cached-control NG3 prefill policy: two fixed buckets.
        // Explicit E/P (including 0/0) above always takes precedence.
        e = num_tokens >= 4096 ? 8 : 16;
        p = num_tokens >= 4096 ? 16 : 24;
    } else if (!shape_v41 && num_tokens >= 256) {
        // Heuristic default (no env vars). Every CTA pulls the first E experts,
        // then P CTAs keep pulling while the rest go straight to L1 GEMM, which
        // is what creates the pull/L1 overlap.
        // The split width is token dependent (16 rank, 192-CTA grid, random
        // routing, 12-config sweep at 512/1024 plus the earlier 512..8192 sweep):
        //   <= 1024 tokens: P = grid/12 = 16 (512: 3.90 vs 4.43 ms for P=32,
        //                   1024: 5.17 vs 5.34; both NG1)
        //   >= 2048 tokens: P = grid/6  = 32 (2048: 7.65 vs 8.47 ms for P=16)
        // E=2 wins or ties everywhere, so it stays constant.
        e = std::min(2, experts_per_rank);
        const int p_div = (num_tokens <= 1024) ? 12 : 6;
        p = std::max(8, std::min(48, grid / p_div));
        p = std::min(p, grid - 1);
    }
    TORCH_CHECK(e >= 0 && p >= 0,
                "W4A8_L1_PREPULL_EXPERTS and W4A8_L1_PULL_SMS must be >= 0, "
                "got E=", e, " P=", p);
    TORCH_CHECK((e == 0) == (p == 0),
                "W4A8_L1_PREPULL_EXPERTS and W4A8_L1_PULL_SMS must both be 0 "
                "or both be > 0, got E=", e, " P=", p);
    *out_e = e;
    *out_p = p;
}

// ============================================================================
// Runtime debug level — set from DG_DBUG_LEVEL env var (W4A8 tree only)
// ============================================================================
#if DG_MEGAMOE_DBUG
static void init_dbug_level_from_env() {
    const char* env = std::getenv("DG_DBUG_LEVEL");
    dg_dbug_level_w4a8 = env ? static_cast<int>(std::atoi(env)) : 2;
    printf("[HOST] W4A8 DG_DBUG_LEVEL=%d\n", dg_dbug_level_w4a8);
    fflush(stdout);
}
#else
static void init_dbug_level_from_env() {}
#endif

// ============================================================================
// Buffer size calculation + slicing
//
// 与 W8A8 版本的区别（见 kernels/w4a8/buffer_layout_w4a8.cuh）：
//   - workspace 是单段（grid sync / send / recv / recv_sum / l1_arrival /
//     l2_mask / quant_done / src_idx / metadata / L2 ticket 全在 IPC 区）；
//   - local 区多 l1_topk_weights、l1_output，末尾多每 CTA 的 L2 tile 区与
//     L1 g768 park 区；
//   - P_max 用 W4A8 的 191/384 对齐。
// ============================================================================
static std::tuple<int64_t, int64_t, pybind11::object>
get_symm_buffer_size_for_w4a8_mega_moe(
    int num_ranks, int num_experts,
    int num_max_tokens_per_rank, int num_topk,
    int hidden, int intermediate_hidden) {
    TORCH_CHECK(num_experts % num_ranks == 0, "num_experts must be divisible by num_ranks");
    const bool shape_v41 = (hidden == 5120 && intermediate_hidden == 2304);
    const bool shape_v42 = (hidden == 6144 && intermediate_hidden == 2048);
    TORCH_CHECK(shape_v41 || shape_v42,
                "W4A8 supports (H=5120, IH=2304) and (H=6144, IH=2048), got hidden=",
                hidden, " intermediate_hidden=", intermediate_hidden);
    // Fail at buffer-allocation time (model load) rather than on the first
    // forward if this device's grid has no instantiation.
    (void)w4a8_grid_plan();

    const auto ipc_bytes = get_total_ipc_buffer_bytes(
        num_ranks, num_experts, num_max_tokens_per_rank, num_topk,
        hidden, intermediate_hidden);
    const auto local_bytes = get_local_buffer_total_bytes(
        num_ranks, num_experts, num_max_tokens_per_rank, num_topk,
        hidden, intermediate_hidden);

    auto slice_fn = pybind11::cpp_function([=](const torch::Tensor& ipc_buffer,
                                               const torch::Tensor& local_buffer) {
        auto* ipc_base = static_cast<uint8_t*>(ipc_buffer.data_ptr());
        auto* local_base = static_cast<uint8_t*>(local_buffer.data_ptr());
        uint8_t* workspace_base = get_workspace_base(ipc_base, num_ranks);
        auto slices = slice_sym_buffers(workspace_base, local_base, num_ranks, num_experts,
                                        num_max_tokens_per_rank, num_topk,
                                        hidden, intermediate_hidden);

        auto device = ipc_buffer.device();
        auto i8_opts = torch::TensorOptions().dtype(torch::kInt8).device(device);
        auto f32_opts = torch::TensorOptions().dtype(torch::kFloat32).device(device);
        auto i64_opts = torch::TensorOptions().dtype(torch::kInt64).device(device);
        auto bf16_opts = torch::TensorOptions().dtype(torch::kBFloat16).device(device);

        auto x = torch::from_blob(slices.input_token_buffer.base,
                                  {num_max_tokens_per_rank, hidden}, i8_opts);
        auto x_sf = torch::from_blob(slices.input_sf_buffer.base,
                                     {num_max_tokens_per_rank}, f32_opts);
        auto topk_idx = torch::from_blob(slices.input_topk_idx_buffer.base,
                                         {num_max_tokens_per_rank, num_topk}, i64_opts);
        auto topk_weights = torch::from_blob(slices.input_topk_weights_buffer.base,
                                             {num_max_tokens_per_rank, num_topk}, f32_opts);

        const uint32_t num_max_pool_tokens = get_num_max_pool_tokens(
            num_ranks, num_max_tokens_per_rank, num_topk, num_experts / num_ranks);

        auto l1_acts = torch::from_blob(slices.l1_token_buffer.base,
                                        {static_cast<int64_t>(num_max_pool_tokens), hidden}, i8_opts);
        auto l1_acts_sf = torch::from_blob(slices.l1_sf_buffer.base,
                                           {static_cast<int64_t>(num_max_pool_tokens)}, f32_opts);
        auto l2_acts = torch::from_blob(slices.l2_token_buffer.base,
                                        {static_cast<int64_t>(num_max_pool_tokens),
                                         intermediate_hidden}, i8_opts);
        // W4A8 的 L2 A scale 是每行 IH/256 个（g768 时 IH/768 个），但按
        // 每 token IH/128 个 f32 预留（与 W8A8 同尺寸），首尾一致、够用。
        const int64_t l2_sf_cols = static_cast<int64_t>(intermediate_hidden / 128);
        auto l2_acts_sf = torch::from_blob(slices.l2_sf_buffer.base,
                                           {static_cast<int64_t>(num_max_pool_tokens),
                                            l2_sf_cols}, f32_opts);
        auto l1_topk_weights = torch::from_blob(slices.l1_topk_weights_buffer.base,
                                                {static_cast<int64_t>(num_max_pool_tokens)}, f32_opts);
        auto l1_output = torch::from_blob(slices.l1_output_buffer.base,
                                          {static_cast<int64_t>(num_max_pool_tokens),
                                           2 * intermediate_hidden}, bf16_opts);
        auto l2_output = torch::from_blob(slices.l2_output_buffer.base,
                                          {static_cast<int64_t>(num_max_pool_tokens), hidden},
                                          bf16_opts);

        // 前 8 片与 W8A8 的 get_symm_buffer_size_for_mega_moe 同序，方便
        // SymmBuffer 用同一段解包代码；W4A8 独有三片追加在尾部。
        return pybind11::make_tuple(x, x_sf, topk_idx, topk_weights,
                                    l1_acts, l1_acts_sf, l2_acts, l2_acts_sf,
                                    l1_topk_weights, l1_output, l2_output);
    });

    return {static_cast<int64_t>(ipc_bytes), static_cast<int64_t>(local_bytes), slice_fn};
}

// ============================================================================
// Preprocess: bf16 -> INT8 per-token quant + topk copy
// ============================================================================
static void mega_moe_preprocess_int8_launch(
    torch::Tensor x_bf16,
    torch::Tensor topk_idx,
    torch::Tensor topk_weights,
    torch::Tensor out_int8,
    torch::Tensor out_scale,
    torch::Tensor out_topk_idx,
    torch::Tensor out_topk_weights,
    int64_t rows,
    c10::optional<torch::Tensor> pdl_done_flag = c10::nullopt) {
    TORCH_CHECK(x_bf16.dim() == 2, "x_bf16 must be 2D");
    const int hidden = static_cast<int>(x_bf16.size(1));
    const int topk = static_cast<int>(topk_idx.size(1));
    const int n_rows = static_cast<int>(rows);

    const bool topk_idx_i64 = (topk_idx.scalar_type() == torch::kInt64);
    const bool topk_weights_bf16 = (topk_weights.scalar_type() == torch::kBFloat16);
    uint32_t* pdl_flag_ptr = nullptr;
    if (pdl_done_flag.has_value() && pdl_done_flag->defined()) {
        pdl_flag_ptr = reinterpret_cast<uint32_t*>(pdl_done_flag->data_ptr());
    }

    launch_mega_moe_preprocess_int8(
        x_bf16.data_ptr(),
        topk_idx.data_ptr(),
        topk_weights.data_ptr(),
        out_int8.data_ptr(),
        out_scale.data_ptr<float>(),
        out_topk_idx.data_ptr<int64_t>(),
        out_topk_weights.data_ptr<float>(),
        n_rows, hidden, topk,
        topk_idx_i64, topk_weights_bf16,
        pdl_flag_ptr);
    // A failed launch leaves the stream empty and the buffers untouched, which
    // downstream reads as "all zeros". Surface it here instead.
    {
        const hipError_t err = hipGetLastError();
        TORCH_CHECK(err == hipSuccess, "W4A8 preprocess launch failed: ",
                    hipGetErrorString(err));
    }
}

// ============================================================================
// Fused launch
// ============================================================================
template <int TOPK, int BM, bool Tile256>
static void w4a8_small_launch(
    torch::Tensor y, torch::Tensor w1, torch::Tensor w2,
    const float* sf1, const float* sf2, uint8_t* sym, uint8_t* local,
    int** signals, int rank, int experts_per_rank, int ranks, int capacity,
    float clamp, bool fast_math, hipStream_t stream) {
    constexpr int grid = 64, dispatch = 2, threads = 512;
    const size_t count_bytes = experts_per_rank * ranks * sizeof(uint32_t);
    const size_t smem = ((count_bytes + 255) / 256) * 256
                      + BM * 512 * sizeof(hip_bfloat16);
    // Layout changes only the gate/up lookup, not per-token quantization.
    auto kernel = mega_moe_w4a8_kernel_split<TOPK, 5120, 2304, BM, grid, dispatch,
                                            8, 8, 2, 2, 512, 8, Tile256, kW4A8Watchdog>;
    int occupancy = 0;
    const auto error = hipOccupancyMaxActiveBlocksPerMultiprocessor(
        &occupancy, reinterpret_cast<const void*>(kernel), threads, smem);
    TORCH_CHECK(error == hipSuccess, "W4A8 small-BM occupancy query: ",
                hipGetErrorString(error));
    const int cus = at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
    TORCH_CHECK(occupancy * cus >= grid,
                "W4A8 small-BM grid_sync requires all 64 CTAs resident");
    const int log_mode = w4a8_env_int("W4A8_HOST_LOG", 2);
    static bool logged = false;
    if (log_mode == 1 || (log_mode == 2 && !logged)) {
        logged = true;
        printf("[HOST] W4A8 launch BM=%d BN=512 grid=64 ndisp=2 warps=8 "
               "smem=%zu occupancy=%d rank=%d tokens=%ld L1=%s quant=per-token\n",
               BM, smem, occupancy, rank, static_cast<long>(y.size(0)),
               Tile256 ? "tile256" : "plain");
        fflush(stdout);
    }
    kernel<<<grid, threads, smem, stream>>>(
        reinterpret_cast<hip_bfloat16*>(y.data_ptr()),
        reinterpret_cast<const uint8_t*>(w1.data_ptr()),
        reinterpret_cast<const uint8_t*>(w2.data_ptr()), sf1, sf2, sym, local,
        signals, rank, experts_per_rank, ranks, y.size(0), capacity, clamp, fast_math);
    const auto launch_error = hipGetLastError();
    TORCH_CHECK(launch_error == hipSuccess, "W4A8 small-BM launch: ",
                hipGetErrorString(launch_error));
}

static void w4a8_mega_moe_launch(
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
    const c10::optional<torch::Tensor>& l1_weights_sf_div16,
    const c10::optional<torch::Tensor>& l2_weights_sf_div16) {
    init_dbug_level_from_env();
    TORCH_CHECK(y.is_cuda() && l1_weights.is_cuda() && l2_weights.is_cuda(),
                "Tensors must be CUDA");
    TORCH_CHECK(y.scalar_type() == torch::kBFloat16, "y must be BF16");
    TORCH_CHECK(activation_clamp >= 0.0f, "activation_clamp must be >= 0");
    TORCH_CHECK(l1_weights.scalar_type() == torch::kInt8, "l1_weights must be INT8 packed W4");
    TORCH_CHECK(l2_weights.scalar_type() == torch::kInt8, "l2_weights must be INT8 packed W4");
    TORCH_CHECK(l1_weights_sf.scalar_type() == torch::kFloat32, "l1_weights_sf must be FP32");
    TORCH_CHECK(l2_weights_sf.scalar_type() == torch::kFloat32, "l2_weights_sf must be FP32");

    const int num_tokens = static_cast<int>(y.size(0));
    const int hidden = static_cast<int>(y.size(1));
    const int num_ranks = static_cast<int>(sym_buffer_ptrs.size());
    TORCH_CHECK(num_experts % num_ranks == 0, "num_experts must be divisible by num_ranks");
    const int num_experts_per_rank = num_experts / num_ranks;
    TORCH_CHECK(num_tokens <= num_max_tokens_per_rank,
                "num_tokens=", num_tokens, " exceeds num_max_tokens_per_rank=",
                num_max_tokens_per_rank);

    // Weights: [E, 2*IH, H/2] int8 (HIPC N32 pack), or the 6D view of the same
    // storage [E, K/64, N/32, 4, 32, 8].
    const auto l1_sizes = l1_weights.sizes();
    const auto l2_sizes = l2_weights.sizes();
    const int l1_dim = static_cast<int>(l1_sizes.size());
    const int l2_dim = static_cast<int>(l2_sizes.size());

    int ep_r1, ih2, hid1, ep_r2, hid2, ih;
    if (l1_dim == 3) {
        ep_r1 = static_cast<int>(l1_sizes[0]);
        ih2 = static_cast<int>(l1_sizes[1]);
        hid1 = static_cast<int>(l1_sizes[2]) * 2;
    } else if (l1_dim == 6) {
        ep_r1 = static_cast<int>(l1_sizes[0]);
        const int l1_total = static_cast<int>(l1_weights.numel()) / ep_r1;
        ih2 = l1_total * 2 / hidden;
        hid1 = hidden;
    } else {
        TORCH_CHECK(false, "l1_weights must be 3D packed or 6D HIPC, got ", l1_dim, "D");
    }

    if (l2_dim == 3) {
        ep_r2 = static_cast<int>(l2_sizes[0]);
        hid2 = static_cast<int>(l2_sizes[1]);
        ih = static_cast<int>(l2_sizes[2]) * 2;
    } else if (l2_dim == 6) {
        ep_r2 = static_cast<int>(l2_sizes[0]);
        const int l2_total = static_cast<int>(l2_weights.numel()) / ep_r2;
        ih = l2_total * 2 / hidden;
        hid2 = hidden;
    } else {
        TORCH_CHECK(false, "l2_weights must be 3D packed or 6D HIPC, got ", l2_dim, "D");
    }

    const int intermediate_hidden = ih;
    // Shape A: V4.1 main MoE (topk=6, H=5120, IH=2304; EP8 48/rank or EP4 96/rank).
    // Shape A2: V4.1 DSpark MoE (topk=3, H=5120, IH=2304; EP8 16/rank or EP4 32/rank).
    // Shape B: 16 ranks, 16 experts/rank, topk 8, H=6144, IH=2048.
    const bool shape_v41 = (hidden == 5120 && intermediate_hidden == 2304 &&
                            num_topk == 6);
    const bool shape_v41_dspark = (hidden == 5120 && intermediate_hidden == 2304 &&
                                   num_topk == 3);
    const bool shape_v41_any = shape_v41 || shape_v41_dspark;
    const bool shape_v42 = (hidden == 6144 && intermediate_hidden == 2048 &&
                            num_topk == 8);
    TORCH_CHECK(shape_v41_any || shape_v42,
                "W4A8 supports (topk=6/3, H=5120, IH=2304) and "
                "(topk=8, H=6144, IH=2048), got topk=", num_topk,
                " hidden=", hidden, " intermediate_hidden=", intermediate_hidden);
    // Measured on V4.1 EP8: BM16 wins through T=96; BM64 wins at 128/256.
    // On V4.1 EP4 (96 experts/rank), BM64 (grid=216, 3 CTA/CU) beats BM16
    // (grid=64, 1 CTA/CU) even at T=32/128 (1.35 vs 1.87 ms, 1.51 vs 2.30 ms),
    // so EP4 stays on BM64 by default (W4A8_BM=16/32 still overrides).
    // Use actual local rows, not the (often 4096-row) buffer capacity. Empty
    // ranks still launch the communication kernel. Mixed BMs share its protocol.
    const int default_block_m =
        (shape_v41 && num_ranks == 8 && num_experts == 384 && num_tokens <= 96) ? 16 : 64;
    const int block_m = w4a8_env_int("W4A8_BM", default_block_m);
    TORCH_CHECK(block_m == 16 || block_m == 32 || block_m == 64,
                "W4A8_BM must be 16, 32 or 64, got ", block_m);
    TORCH_CHECK(block_m == 64 || shape_v41_any,
                "W4A8_BM=16/32 currently supports only H=5120/IH=2304/topk=6|3");
    const char* layout_env = std::getenv("W4A8_L1_LAYOUT");
    const std::string layout = layout_env && layout_env[0] ? layout_env : "tile256";
    TORCH_CHECK(layout == "plain" || layout == "tile256",
                "W4A8_L1_LAYOUT must be plain or tile256, got ", layout);
    TORCH_CHECK(block_m != 64 || layout == "tile256",
                "W4A8_BM=64 requires W4A8_L1_LAYOUT=tile256");
    TORCH_CHECK(hid1 == hidden, "l1 hidden mismatch");
    TORCH_CHECK(ih2 == 2 * intermediate_hidden, "l1 intermediate mismatch");
    TORCH_CHECK(hid2 == hidden, "l2 hidden mismatch");
    TORCH_CHECK(ep_r1 == num_experts_per_rank, "l1 expert count mismatch");
    TORCH_CHECK(ep_r2 == num_experts_per_rank, "l2 expert count mismatch");
    TORCH_CHECK(num_experts_per_rank <= 64 * kW4A8ExpertsPerLaneCap,
                "W4A8: num_experts_per_rank must be <= ", 64 * kW4A8ExpertsPerLaneCap,
                " (LDS-capped scheduler expert cache), got ", num_experts_per_rank);

    // L2 preempt tail: V4.1 only instantiates 48 (the static schedule, tail=0,
    // is not compiled for this shape).
    int preempt_tail = 48;
    if (const char* tail_env = std::getenv("W4A8_L2_PREEMPT_TAIL")) {
        if (tail_env[0] != '\0') preempt_tail = std::atoi(tail_env);
    }
    TORCH_CHECK(preempt_tail == 48,
                "W4A8 V4.1 subset only instantiates W4A8_L2_PREEMPT_TAIL=48, got ",
                preempt_tail);

    // Watchdog is selected at build time; spin-trap termination stays disabled.
    int spin_trap = 0;
    if (const char* trap_env = std::getenv("W4A8_SPIN_TRAP")) {
        if (trap_env[0] != '\0') spin_trap = std::atoi(trap_env);
    }
    TORCH_CHECK(spin_trap == 0,
                "This W4A8 build disables spin trap; set W4A8_SPIN_TRAP=0");

    // L1 INT8 quant group width in n_blk units: N -> one scale per 256*N
    // columns, and L2 groupwise switches to GROUP_SIZE = 256*N. It must divide
    // the L1 N tiles (2*IH/512); pick the widest valid group by tile count so
    // the choice follows the shape instead of a hand-maintained shape flag:
    //   IH=2048 -> 8 tiles -> 4 (1/2/4 valid), but only from 2048 tokens up:
    //   at 512/1024 the wide group makes each L1 tile 4x wider, so the L1 ->
    //   L2 arrival mask fills only at the end and the consumer spins
    //   (512: NG1 3.90 vs NG4 4.32 ms, 1024: 5.17 vs 5.49).
    //   anything else (e.g. IH=2304 -> 9 tiles) -> stay at 1: the NG3 instance
    //   of some HCU builds drops the first two L2 K groups, so 3 is only ever
    //   selected through an explicit W4A8_L1_NGROUP=3.
    const int l1_n_tiles_pre = (2 * intermediate_hidden) / 512;
    int l1_ngroup = 1;
    if (l1_n_tiles_pre % 4 == 0 && num_tokens >= 2048) {
        l1_ngroup = 4;
    }
    if (const char* ngroup_env = block_m == 64 ? std::getenv("W4A8_L1_NGROUP") : nullptr) {
        if (ngroup_env[0] != '\0') l1_ngroup = std::atoi(ngroup_env);
    }
    TORCH_CHECK(l1_ngroup >= 1 && l1_ngroup <= 4,
                "W4A8_L1_NGROUP must be 1, 2, 3 or 4, got ", l1_ngroup);
    const int l1_n_tiles = (2 * intermediate_hidden) / 512;
    TORCH_CHECK(l1_n_tiles % l1_ngroup == 0,
                "W4A8_L1_NGROUP=", l1_ngroup, " needs 2*IH/512 divisible, got ",
                l1_n_tiles, " L1 N tiles for IH=", intermediate_hidden);

    // Signal pointers are already installed in the sym_buffer IPC header by
    // set_mega_moe_peer_ptrs at SymmBuffer init -- no per-launch H2D copy.
    int** d_signal_ptrs = reinterpret_cast<int**>(
        get_peer_signal_ptrs(static_cast<uint8_t*>(sym_buffer.data_ptr()), num_ranks));
    (void)signal_ptrs;

    auto stream = at::cuda::getCurrentCUDAStream().stream();
    auto* sym_buf_ptr = static_cast<uint8_t*>(sym_buffer.data_ptr());
    auto* local_buf_ptr = static_cast<uint8_t*>(local_buffer.data_ptr());

    // Dynamic smem: the dispatch blocks stage per-expert counts here.
    // BM=64 L2 output staging is NOT in smem (it lives in the local buffer's
    // per-CTA L2 tile region), so there is no BM x BN bf16 term.
    const size_t expert_count_bytes = static_cast<size_t>(num_experts) * sizeof(uint32_t);
    const size_t smem_bytes = ((expert_count_bytes + 255) / 256) * 256;

    // Every W4A8 kernel stores with DIV_ACC16=false, so it needs the scales
    // pre-divided by 16. The caller (deepgemm/mega/mega_moe.py) builds those
    // copies once at init and passes them in; only fall back to dividing here
    // (two elementwise kernels + two allocations per launch) when they are
    // absent, e.g. for an older caller.
    torch::Tensor l1_sf_div, l2_sf_div;
    const float* l1_sf_ptr;
    const float* l2_sf_ptr;
    if (l1_weights_sf_div16.has_value() && l2_weights_sf_div16.has_value()) {
        const auto& sf1 = *l1_weights_sf_div16;
        const auto& sf2 = *l2_weights_sf_div16;
        TORCH_CHECK(sf1.is_cuda() && sf2.is_cuda(),
                    "pre-divided weight scales must be CUDA tensors");
        TORCH_CHECK(sf1.scalar_type() == torch::kFloat32 &&
                    sf2.scalar_type() == torch::kFloat32,
                    "pre-divided weight scales must be FP32");
        TORCH_CHECK(sf1.numel() == l1_weights_sf.numel() &&
                    sf2.numel() == l2_weights_sf.numel(),
                    "pre-divided weight scales size mismatch: got ",
                    sf1.numel(), "/", sf2.numel(), " expected ",
                    l1_weights_sf.numel(), "/", l2_weights_sf.numel());
        l1_sf_ptr = sf1.data_ptr<float>();
        l2_sf_ptr = sf2.data_ptr<float>();
    } else {
        l1_sf_div = l1_weights_sf.div(16.0).contiguous();
        l2_sf_div = l2_weights_sf.div(16.0).contiguous();
        l1_sf_ptr = l1_sf_div.data_ptr<float>();
        l2_sf_ptr = l2_sf_div.data_ptr<float>();
    }

    const float expected_tokens_per_expert =
        static_cast<float>(num_tokens) * num_ranks * num_topk / num_experts;

    if (block_m != 64) {
        TORCH_CHECK(w4a8_env_int("W4A8_BLOCK_TIMER", 0) == 0,
                    "W4A8_BLOCK_TIMER is only supported for BM64");
#define SMALL_LAUNCH(TOPK, BM, TILED) w4a8_small_launch<TOPK, BM, TILED>(y, l1_weights, l2_weights, \
            l1_sf_ptr, l2_sf_ptr, sym_buf_ptr, local_buf_ptr, d_signal_ptrs, \
            rank_idx, num_experts_per_rank, num_ranks, num_max_tokens_per_rank, \
            activation_clamp, fast_math, stream)
        if (shape_v41) {
            if (block_m == 16) {
                if (layout == "tile256") { SMALL_LAUNCH(6, 16, true); }
                else { SMALL_LAUNCH(6, 16, false); }
            } else {
                if (layout == "tile256") { SMALL_LAUNCH(6, 32, true); }
                else { SMALL_LAUNCH(6, 32, false); }
            }
        } else {
            if (block_m == 16) {
                if (layout == "tile256") { SMALL_LAUNCH(3, 16, true); }
                else { SMALL_LAUNCH(3, 16, false); }
            } else {
                if (layout == "tile256") { SMALL_LAUNCH(3, 32, true); }
                else { SMALL_LAUNCH(3, 32, false); }
            }
        }
#undef SMALL_LAUNCH
        if (l1_sf_div.defined() || w4a8_env_int("W4A8_HOST_SYNC", 0) != 0) {
            const auto err = hipStreamSynchronize(stream);
            TORCH_CHECK(err == hipSuccess, "W4A8 small-BM synchronize: ",
                        hipGetErrorString(err));
        }
        return;
    }

    const int ndisp = w4a8_num_dispatch_sms();

    // Grid and dispatch are runtime values, shared by every CTA in the launch.
    const W4A8GridPlan plan = w4a8_grid_plan();
    TORCH_CHECK(ndisp > 0 && ndisp < plan.grid,
                "W4A8_NDISP must satisfy 0 < ndisp < grid=", plan.grid,
                ", got ", ndisp);

    int pre_e = 0, pre_p = 0;
    w4a8_prepull_from_env(&pre_e, &pre_p, num_tokens, plan.grid,
                          num_experts_per_rank, shape_v41_any, num_ranks, l1_ngroup);
    // Pre-pull is available for both shapes. Shape/grid dependent upper
    // bounds are checked here because E/P are runtime kernel arguments.
    if (pre_e > 0) {
        TORCH_CHECK(pre_e <= num_experts_per_rank,
                    "W4A8_L1_PREPULL_EXPERTS=", pre_e,
                    " exceeds experts per rank (", num_experts_per_rank, ")");
        TORCH_CHECK(pre_p < plan.grid,
                    "W4A8_L1_PULL_SMS=", pre_p,
                    " must be < grid=", plan.grid,
                    " (at least one CTA must stay in the L1 group)");
    }

    // W4A8_HOST_LOG: unset/2 -> log the first launch only (this is a serving
    // path, so a per-call printf is not an acceptable default),
    // 1 -> every launch, 0 -> silent.
    const char* host_log_env = std::getenv("W4A8_HOST_LOG");
    const int host_log_mode = host_log_env ? std::atoi(host_log_env) : 2;
    static bool launch_logged = false;
    const bool host_log =
        (host_log_mode == 1) || (host_log_mode == 2 && !launch_logged);
    if (host_log) {
        launch_logged = true;
        printf("[HOST] W4A8 launch BM=64 BN=512 grid=%d cus=%d ctas/cu=%d ndisp=%d "
               "epi=%d warps=4/4 pin=4 pipe=2/2 smem=%zu rank=%d tokens=%d "
               "expected_tok/e=%.2f l2_tail=%d spin_trap=%d l1_ngroup=%d prepull=%d/%d\n",
               plan.grid, plan.num_cus, plan.ctas_per_cu, ndisp, plan.grid - ndisp,
               smem_bytes, rank_idx, num_tokens, expected_tokens_per_expert,
               preempt_tail, spin_trap, l1_ngroup, pre_e, pre_p);
        fflush(stdout);
    }

    // Per-CTA phase stamps: W4A8_BLOCK_TIMER=1 allocates one W4A8BlockSpan per
    // CTA. The kernel only stamps when gemm_time != nullptr, so pass a dummy
    // (cap=0 turns the per-tile records off). Costs one extra allocation and
    // five clock64() per CTA.
    torch::Tensor span_buf;
    torch::Tensor dummy_buf;
    uint32_t* expert_tokens_ptr = nullptr;
    const bool block_timer = []() {
        const char* e = std::getenv("W4A8_BLOCK_TIMER");
        return e != nullptr && std::atoi(e) == 1;
    }();
    if (block_timer) {
        const auto u8 = torch::TensorOptions().dtype(torch::kUInt8).device(y.device());
        span_buf = torch::empty(
            {static_cast<int64_t>(plan.grid) *
             static_cast<int64_t>(sizeof(W4A8BlockSpan))}, u8);
        dummy_buf = torch::empty({8}, u8);
    }
    W4A8GemmTimeRec* gemm_time_ptr = block_timer
        ? reinterpret_cast<W4A8GemmTimeRec*>(dummy_buf.data_ptr()) : nullptr;
    const uint32_t gemm_time_cap = 0;
    W4A8BlockSpan* block_span_ptr = block_timer
        ? reinterpret_cast<W4A8BlockSpan*>(span_buf.data_ptr()) : nullptr;

    // Only (shape, NGROUP) is specialized: 2 V4.1 + 3 V4.2 instances.
    // Every grid participant must be resident before any software barrier.
    int occ = 0;
    const int needed_ctas_per_cu = plan.ctas_per_cu;
#define BMZ_W4A8_LAUNCH(TOPK, H, IH, NGROUP)                                     \
    do {                                                                         \
        auto kernel = mega_moe_w4a8_kernel_bm64<                                 \
            TOPK, H, IH, 64, 4, 4, 2, 2, 512, 4, kW4A8L2PreemptTail, 0, NGROUP, kW4A8Watchdog>; \
        const hipError_t occupancy_error =                                       \
            hipOccupancyMaxActiveBlocksPerMultiprocessor(                        \
                &occ, reinterpret_cast<const void*>(kernel), 4 * 64, smem_bytes); \
        TORCH_CHECK(occupancy_error == hipSuccess,                               \
                    "W4A8 occupancy query failed: ",                            \
                    hipGetErrorString(occupancy_error));                         \
        TORCH_CHECK(occ >= needed_ctas_per_cu,                                   \
                    "W4A8: grid_sync needs ", needed_ctas_per_cu,                \
                    " resident CTAs/CU for grid=", plan.grid,                    \
                    " on ", plan.num_cus, " CUs, but only ", occ, " fit");       \
        kernel<<<plan.grid, 4 * 64, smem_bytes, stream>>>(                        \
            reinterpret_cast<hip_bfloat16*>(y.data_ptr()),                        \
            reinterpret_cast<const uint8_t*>(l1_weights.data_ptr()),              \
            reinterpret_cast<const uint8_t*>(l2_weights.data_ptr()),              \
            l1_sf_ptr, l2_sf_ptr, sym_buf_ptr, local_buf_ptr, d_signal_ptrs,       \
            rank_idx, num_experts_per_rank, num_ranks, num_tokens,                \
            num_max_tokens_per_rank, activation_clamp, fast_math, gemm_time_ptr,  \
            gemm_time_cap, block_span_ptr, expert_tokens_ptr, pre_e, pre_p, ndisp, w4a8_cached_control_enabled()); \
    } while (0)

    if (shape_v41) {
        if (l1_ngroup == 3) { BMZ_W4A8_LAUNCH(6, 5120, 2304, 3); }
        else { BMZ_W4A8_LAUNCH(6, 5120, 2304, 1); }
    } else if (shape_v41_dspark) {
        if (l1_ngroup == 3) { BMZ_W4A8_LAUNCH(3, 5120, 2304, 3); }
        else { BMZ_W4A8_LAUNCH(3, 5120, 2304, 1); }
    } else {
        switch (l1_ngroup) {
            case 2: BMZ_W4A8_LAUNCH(8, 6144, 2048, 2); break;
            case 4: BMZ_W4A8_LAUNCH(8, 6144, 2048, 4); break;
            default: BMZ_W4A8_LAUNCH(8, 6144, 2048, 1); break;
        }
    }
#undef BMZ_W4A8_LAUNCH

    // Same silent-failure trap as the preprocess: a launch that cannot find a
    // code object returns hipErrorNoBinaryForGpu from hipGetLastError.
    {
        const hipError_t err = hipGetLastError();
        TORCH_CHECK(err == hipSuccess, "W4A8 fused launch failed: ",
                    hipGetErrorString(err));
    }

    if (host_log) {
        printf("[HOST] W4A8 occupancy=%d CTAs/CU (need %d for grid=%d), "
               "smem_dyn=%zu l1_ngroup=%d\n",
               occ, needed_ctas_per_cu, plan.grid, smem_bytes, l1_ngroup);
        fflush(stdout);
    }

    // Default OFF: an async launch lets the host run ahead, so back-to-back
    // iterations keep the GPU busy (W8A8 does the same, DG_MEGA_HOST_SYNC
    // defaults off). The old "on" default existed to keep the /16 temporary
    // scales alive; those are now owned by the Python side (cached copies), so
    // only the in-place fallback below still needs the sync to avoid a
    // use-after-free of l1_sf_div/l2_sf_div.
    const char* sync_env = std::getenv("W4A8_HOST_SYNC");
    bool host_sync = (sync_env != nullptr) && (std::atoi(sync_env) != 0);
    if (l1_sf_div.defined()) {  // legacy in-place /16 path: locals must live
        host_sync = true;
    }
    if (host_sync) {
        hipStreamSynchronize(stream);
    }

    // Phase breakdown in cycles (med / max over all CTAs). "pull" is
    // t_l1_enter - t_pull_go (S3 -> the CTA's first L1 tile), "total" is
    // t_l2_exit - t_enter. Only meaningful when the launch was synchronized.
    if (block_timer && host_log && host_sync) {
        const auto spans_cpu = span_buf.cpu();
        const auto* sp =
            reinterpret_cast<const W4A8BlockSpan*>(spans_cpu.data_ptr());
        auto med = [](std::vector<uint64_t>& v) -> double {
            if (v.empty()) return 0.0;
            std::sort(v.begin(), v.end());
            return static_cast<double>(v[v.size() / 2]);
        };
        auto mx = [](std::vector<uint64_t>& v) -> double {
            if (v.empty()) return 0.0;
            return static_cast<double>(*std::max_element(v.begin(), v.end()));
        };
        // pre_p > 0: report the two groups separately. The pull group skips L1,
        // so its "pull" spans both segments and its L1 is ~0; the L1 group's
        // "pull" is the shared first segment only.
        auto summarize = [&](int begin, int end, const char* tag) {
            std::vector<uint64_t> pull, l1, l2, tot;
            pull.reserve(end - begin);
            l1.reserve(end - begin);
            l2.reserve(end - begin);
            tot.reserve(end - begin);
            for (int i = begin; i < end; ++i) {
                if (sp[i].t_enter == 0 || sp[i].t_l2_exit == 0) continue;
                pull.push_back(sp[i].t_l1_enter - sp[i].t_pull_go);
                l1.push_back(sp[i].t_l1_exit - sp[i].t_l1_enter);
                l2.push_back(sp[i].t_l2_exit - sp[i].t_l1_exit);
                tot.push_back(sp[i].t_l2_exit - sp[i].t_enter);
            }
            printf("[TIMER] rank=%d ndisp=%d ng=%d E=%d P=%d | %s n=%zu | "
                   "pull %.0f/%.0f | L1 %.0f/%.0f | L2 %.0f/%.0f | "
                   "total %.0f/%.0f (kcyc med/max)\n",
                   rank_idx, ndisp, l1_ngroup, pre_e, pre_p, tag, tot.size(),
                   med(pull) / 1e3, mx(pull) / 1e3, med(l1) / 1e3, mx(l1) / 1e3,
                   med(l2) / 1e3, mx(l2) / 1e3, med(tot) / 1e3, mx(tot) / 1e3);
            fflush(stdout);
        };
        if (pre_p > 0) {
            summarize(0, pre_p, "pullgrp");
            summarize(pre_p, plan.grid, "L1grp");
        } else {
            summarize(0, plan.grid, "all");
        }
    }
}

// ============================================================================
// Python bindings
// ============================================================================
// Export offsets from the compiled layout, never duplicate pool alignment in Python.
static pybind11::dict get_w4a8_watchdog_layout(
    uint64_t ipc_ptr, int nr, int experts, int capacity, int topk) {
    TORCH_CHECK(ipc_ptr && nr > 0 && experts > 0 && experts % nr == 0 &&
                capacity > 0 && topk > 0, "invalid W4A8 watchdog dimensions");
    auto* base = get_workspace_base(reinterpret_cast<uint8_t*>(ipc_ptr), nr);
    HCUMegaMoeWorkspace ws(base, nr, experts, capacity, topk);
    const uint64_t npb = ws.num_max_pool_blocks;
    pybind11::dict d;
    d["workspace_ptr"] = reinterpret_cast<uint64_t>(base);
    d["record_ptr"] = reinterpret_cast<uint64_t>(ws.get_watchdog_ptr());
    d["record_bytes"] = kWatchdogBytes;
    d["record_words"] = kWatchdogWords;
    d["max_blocks"] = kWatchdogBlocks;
    d["max_warps"] = kWatchdogWarps;
    d["pool_blocks"] = npb;
    d["send_offset"] = ws.kNumGridSyncBytes;
    d["recv_offset"] = ws.kNumGridSyncBytes + experts * 8ull;
    d["sum_offset"] = ws.kNumGridSyncBytes + experts * 16ull;
    const uint64_t l1 = ws.kNumGridSyncBytes + experts * 16ull + experts / nr * 8ull;
    const uint64_t l2 = l1 + align_u32(npb, 2u) * 4ull;
    d["l1_offset"] = l1;
    d["l2_offset"] = l2;
    d["quant_offset"] = l2 + npb * 8ull;
    d["prefix_bytes"] = l2 + npb * 12ull;
    d["ticket_ptr"] = reinterpret_cast<uint64_t>(base) + ws.get_num_bytes() - 16;
    return d;
}

static pybind11::dict get_w4a8_control_layout(
    uint64_t ipc_ptr,uint64_t local_ptr,int nr,int experts,int capacity,int topk,int hidden,int ih) {
    TORCH_CHECK(ipc_ptr && local_ptr,"non-null buffers required");
    const auto ipc=get_w4a8_watchdog_layout(ipc_ptr,nr,experts,capacity,topk);
    auto* base=get_workspace_base(reinterpret_cast<uint8_t*>(ipc_ptr),nr);
    HCUMegaMoeWorkspace ws(base,nr,experts,capacity,topk);
    const auto slices=slice_sym_buffers(base,reinterpret_cast<uint8_t*>(local_ptr),nr,experts,capacity,topk,hidden,ih);
    const auto out_end=static_cast<uint8_t*>(slices.l2_output_buffer.get_end_ptr());
    const uint64_t off=w4a8_bm64_control_offset(out_end-reinterpret_cast<uint8_t*>(local_ptr));
    W4A8LocalControl cached(reinterpret_cast<uint8_t*>(local_ptr)+off,ws.num_max_pool_blocks);
    const bool enabled=w4a8_cached_control_enabled();
    const uint64_t wb=reinterpret_cast<uint64_t>(base);
    pybind11::dict d;
    d["cached"]=enabled;d["local_offset"]=off;d["num_bytes"]=cached.num_bytes(ws.num_max_pool_blocks);
    d["pool_blocks"]=ws.num_max_pool_blocks;
    d["local_base"]=local_ptr+off;d["ipc_workspace"]=wb;
    d["l1_arrival_ptr"]=enabled?reinterpret_cast<uint64_t>(cached.l1_arrival()):wb+ipc["l1_offset"].cast<uint64_t>();
    d["l2_mask_ptr"]=enabled?reinterpret_cast<uint64_t>(cached.l2_mask()):wb+ipc["l2_offset"].cast<uint64_t>();
    d["l2_ticket_ptr"]=enabled?reinterpret_cast<uint64_t>(cached.l2_ticket()):ipc["ticket_ptr"].cast<uint64_t>();
    d["l1_ticket_ptr"]=enabled?reinterpret_cast<uint64_t>(cached.l1_ticket()):ipc["ticket_ptr"].cast<uint64_t>()+8;
    d["recv_sum_ptr"]=wb+ipc["sum_offset"].cast<uint64_t>();
    return d;
}

void register_w4a8_bindings(pybind11::module& m) {
    register_w4a8_hang_fix_bindings(m);
    m.def("get_w4a8_build_config", []() {
        pybind11::dict d;
        d["l1_opt"] = DG_W4A8_L1_OPT;
        d["l2_opt"] = DG_W4A8_L2_OPT;
        d["l2_ng1"] = DG_W4A8_L2_OPT < 0 ? 20 : DG_W4A8_L2_OPT;
        d["l2_ng3"] = DG_W4A8_L2_OPT < 0 ? 35 : DG_W4A8_L2_OPT;
        d["runtime_opt"] = DG_W4A8_RUNTIME_OPT;
        d["sched_opt"] = DG_W4A8_SCHED_OPT;
        d["watchdog"] = kW4A8Watchdog;
        return d;
    });
    m.def("get_w4a8_prepull_config", [](int t, int ranks, int epr, int ng, int grid, bool v41) {
        int e=0,p=0;
        w4a8_prepull_from_env(&e,&p,t,grid,epr,v41,ranks,ng);
        return std::make_pair(e,p);
    });
    m.def("get_w4a8_watchdog_layout", &get_w4a8_watchdog_layout);
    m.def("get_w4a8_control_layout", &get_w4a8_control_layout);
    m.def("get_symm_buffer_size_for_w4a8_mega_moe",
          &get_symm_buffer_size_for_w4a8_mega_moe,
          pybind11::arg("num_ranks"), pybind11::arg("num_experts"),
          pybind11::arg("num_max_tokens_per_rank"), pybind11::arg("num_topk"),
          pybind11::arg("hidden"), pybind11::arg("intermediate_hidden"));

    m.def("mega_moe_preprocess_int8", &mega_moe_preprocess_int8_launch,
          pybind11::arg("x_bf16"),
          pybind11::arg("topk_idx"), pybind11::arg("topk_weights"),
          pybind11::arg("out_int8"), pybind11::arg("out_scale"),
          pybind11::arg("out_topk_idx"), pybind11::arg("out_topk_weights"),
          pybind11::arg("rows"),
          pybind11::arg("pdl_done_flag") = c10::nullopt);

    m.def("w4a8_mega_moe", &w4a8_mega_moe_launch,
          pybind11::arg("y"),
          pybind11::arg("l1_weights"), pybind11::arg("l2_weights"),
          pybind11::arg("l1_weights_sf"), pybind11::arg("l2_weights_sf"),
          pybind11::arg("sym_buffer"),
          pybind11::arg("local_buffer"),
          pybind11::arg("sym_buffer_ptrs"), pybind11::arg("signal_ptrs"),
          pybind11::arg("rank_idx"), pybind11::arg("num_max_tokens_per_rank"),
          pybind11::arg("num_experts"), pybind11::arg("num_topk"),
          pybind11::arg("activation_clamp") = 10.0f, pybind11::arg("fast_math") = true,
          pybind11::arg("l1_weights_sf_div16") = pybind11::none(),
          pybind11::arg("l2_weights_sf_div16") = pybind11::none(),
          pybind11::call_guard<pybind11::gil_scoped_release>());
}

} // namespace deep_gemm::mega::w4a8
