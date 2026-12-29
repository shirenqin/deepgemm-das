// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT

// Host launch, GPU weight repack, and Python bindings for gfx938 W4A8 MLS
// (zero-grid-sync hang_fix) MegaMoE Prefill.

#if defined(__HIP_DEVICE_COMPILE__) && !defined(__gfx938__)
#error "W4A8 MLS MegaMoE requires the gfx938 device target"
#endif

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string_view>
#include <tuple>
#include <vector>

#include <torch/python.h>
#include <ATen/cuda/CUDAContext.h>
#include <hip/hip_runtime.h>

#include "kernels/w4a8_mls/buffer_layout_w4a8_mls.cuh"
#include "kernels/w4a8_mls/repack_w4a8_mls_ob.cuh"
#include "kernels/w4a8_mls/mega_moe_preprocess_w4a8_mls.cuh"
#include "kernels/w4a8_mls/mega_moe_kernel_w4a8_mls.cuh"
#include "kernels/w4a8_mls/mega_moe_decode_w4a8_mls.cuh"
#include "kernels/w4a8_mls/decode_push.cuh"
#include "kernels/w4a8_mls/decode_push_t1.cuh"

namespace deep_gemm::mega::w4a8_mls {

static inline void mls_hip_check(hipError_t err) {
    TORCH_CHECK(err == hipSuccess, "W4A8 MLS HIP error: ", hipGetErrorString(err));
}

static inline int mls_env_int(const char* name, int fallback) {
    const char* v = std::getenv(name);
    return (v && v[0]) ? std::atoi(v) : fallback;
}

static void require_mls_gfx938() {
    const auto* props = at::cuda::getCurrentDeviceProperties();
    const std::string_view arch = props ? props->gcnArchName : "";
    TORCH_CHECK(arch.substr(0, arch.find(':')) == "gfx938",
                "W4A8 MLS MegaMoE requires gfx938, got ", arch);
}

static void check_mls_topology_and_hidden(
    int num_ranks, int num_experts, int t_max, int num_topk, int hidden)
{
    TORCH_CHECK(num_ranks >= 1 && num_ranks <= kMaxRanks,
                "W4A8 MLS supports 1..", kMaxRanks, " ranks, got ", num_ranks);
    TORCH_CHECK(num_experts > 0 && (num_experts % num_ranks) == 0,
                "num_experts must be positive and divisible by num_ranks");
    const int epr = num_experts / num_ranks;
    TORCH_CHECK(epr >= 1 && epr <= kMaxEPR,
                "W4A8 MLS supports 1..", kMaxEPR, " experts/rank, got ", epr);
    TORCH_CHECK(num_experts <= kMaxETot,
                "W4A8 MLS supports up to ", kMaxETot, " total experts, got ", num_experts);
    TORCH_CHECK(t_max >= 1 && t_max <= 131072,
                "W4A8 MLS supports num_max_tokens_per_rank in [1, 131072], got ", t_max);
    TORCH_CHECK(num_topk >= 1 && num_topk <= kMaxTopk,
                "W4A8 MLS supports topk in [1, ", kMaxTopk, "], got ", num_topk);
    TORCH_CHECK(hidden >= 256 && (hidden % 256) == 0,
                "W4A8 MLS requires hidden >= 256 and hidden % 256 == 0, got ", hidden);
}

static void check_mls_shape_and_topology(
    int num_ranks, int num_experts, int t_max, int num_topk, int hidden, int ih)
{
    check_mls_topology_and_hidden(num_ranks, num_experts, t_max, num_topk, hidden);
    TORCH_CHECK(ih >= 256 && (ih % 256) == 0,
                "W4A8 MLS requires intermediate_hidden >= 256 and intermediate_hidden % 256 == 0, got ", ih);
}

static pybind11::dict w4a8_mls_layout_sizes(
    int num_ranks, int num_experts, int t_max, int num_topk, int hidden, int ih)
{
    check_mls_shape_and_topology(num_ranks, num_experts, t_max, num_topk, hidden, ih);
    const uint32_t epr = static_cast<uint32_t>(num_experts / num_ranks);
    const auto u_off = UncachedIpcOffsets::compute(num_ranks, epr, t_max, num_topk, hidden);
    const auto c_off = CombineIpcOffsets::compute(t_max, num_topk, hidden);
    const auto l_off = LocalWorkOffsets::compute(num_ranks, epr, t_max, num_topk, hidden, ih);

    pybind11::dict d;
    d["uncached_bytes"]  = static_cast<int64_t>(u_off.total_bytes);
    d["combine_bytes"]   = static_cast<int64_t>(c_off.total_bytes);
    d["local_bytes"]     = static_cast<int64_t>(l_off.total_bytes);
    d["mailbox_bytes"]   = static_cast<int64_t>(sizeof(HangFixMailbox));
    d["max_pool_tokens"] = static_cast<int64_t>(l_off.max_pool);
    d["max_blks"]        = static_cast<int64_t>(l_off.max_blks);
    return d;
}

// Single-node IPC cached buffer (regular hipMalloc + HIP IPC handle).
// Remote P2P writes bypass writer caches with glc/slc; local Phase 5 reads hit L2.
// Freed via free_hip_ipc_buffer and closed via close_hip_ipc_handles.
static std::tuple<torch::Tensor, int64_t, pybind11::bytes>
w4a8_mls_allocate_cached_ipc_buffer(int64_t num_bytes)
{
    TORCH_CHECK(num_bytes > 0, "num_bytes must be positive");
    struct HipPtrGuard {
        void* ptr = nullptr;
        ~HipPtrGuard() { if (ptr) (void)hipFree(ptr); }
        void release() { ptr = nullptr; }
    };

    void* ptr = nullptr;
    mls_hip_check(hipMalloc(&ptr, static_cast<size_t>(num_bytes)));
    HipPtrGuard guard{ptr};
    mls_hip_check(hipMemset(ptr, 0, static_cast<size_t>(num_bytes)));
    mls_hip_check(hipDeviceSynchronize());

    hipIpcMemHandle_t handle{};
    mls_hip_check(hipIpcGetMemHandle(&handle, ptr));
    auto tensor = torch::from_blob(
        ptr, {num_bytes},
        torch::TensorOptions().dtype(torch::kInt8).device(torch::kCUDA));
    pybind11::bytes handle_bytes(handle.reserved, HIP_IPC_HANDLE_SIZE);
    guard.release();
    return {std::move(tensor), reinterpret_cast<int64_t>(ptr), std::move(handle_bytes)};
}

static pybind11::dict w4a8_mls_init_local_work(
    torch::Tensor local_buf,
    int64_t slot0_my_u_ptr, int64_t slot1_my_u_ptr,
    torch::Tensor slot0_peers_u_ptrs, torch::Tensor slot1_peers_u_ptrs,
    torch::Tensor slot0_peers_c_ptrs, torch::Tensor slot1_peers_c_ptrs,
    int64_t slot0_my_c_ptr, int64_t slot1_my_c_ptr,
    torch::Tensor peers_mb_ptrs, int64_t my_mb_ptr,
    int num_ranks, int num_experts, int t_max, int num_topk, int hidden, int ih)
{
    check_mls_shape_and_topology(num_ranks, num_experts, t_max, num_topk, hidden, ih);
    TORCH_CHECK(local_buf.is_cuda() && local_buf.is_contiguous(),
                "local_buf must be a contiguous CUDA tensor");
    TORCH_CHECK(slot0_peers_u_ptrs.is_cuda() && slot1_peers_u_ptrs.is_cuda() &&
                slot0_peers_c_ptrs.is_cuda() && slot1_peers_c_ptrs.is_cuda() &&
                peers_mb_ptrs.is_cuda(),
                "W4A8 MLS peer pointer tables must be on CUDA");
    const uint32_t epr = static_cast<uint32_t>(num_experts / num_ranks);
    const auto l_off = LocalWorkOffsets::compute(num_ranks, epr, t_max, num_topk, hidden, ih);
    const uint64_t avail = static_cast<uint64_t>(local_buf.numel()) *
                           static_cast<uint64_t>(local_buf.element_size());
    TORCH_CHECK(avail >= l_off.total_bytes,
                "local_buf too small: need ", l_off.total_bytes, " bytes, got ", avail);

    auto* base = static_cast<uint8_t*>(local_buf.data_ptr());
    LocalWorkHeader hdr{};
    hdr.blk_arrived       = reinterpret_cast<uint32_t*>(base + l_off.off_blk_arrived);
    hdr.l1_done           = reinterpret_cast<uint32_t*>(base + l_off.off_l1_done);
    hdr.q_done            = reinterpret_cast<uint32_t*>(base + l_off.off_q_done);
    hdr.l1_meta           = reinterpret_cast<uint32_t*>(base + l_off.off_l1_meta);
    hdr.l1_a_sfrsum       = reinterpret_cast<uint64_t*>(base + l_off.off_l1_a_sfrsum);
    hdr.l1_a_i8           = reinterpret_cast<int8_t*>(base + l_off.off_l1_a_i8);
    hdr.bf16_buf          = reinterpret_cast<uint16_t*>(base + l_off.off_bf16_buf);
    hdr.q_buf             = reinterpret_cast<int8_t*>(base + l_off.off_q_buf);
    hdr.qs_sfrsum         = reinterpret_cast<uint64_t*>(base + l_off.off_qs_sfrsum);
    hdr.local_comb_sc     = reinterpret_cast<float*>(base + l_off.off_local_comb_sc);
    hdr.max_blks          = l_off.max_blks;
    hdr.max_pool          = l_off.max_pool;
    hdr.device_epoch      = 0ull;
    hdr.slot_my_u[0]      = reinterpret_cast<uint8_t*>(slot0_my_u_ptr);
    hdr.slot_my_u[1]      = reinterpret_cast<uint8_t*>(slot1_my_u_ptr);
    hdr.slot_peers_u[0]   = reinterpret_cast<uint8_t* const*>(slot0_peers_u_ptrs.data_ptr());
    hdr.slot_peers_u[1]   = reinterpret_cast<uint8_t* const*>(slot1_peers_u_ptrs.data_ptr());
    hdr.slot_peers_c[0]   = reinterpret_cast<uint8_t* const*>(slot0_peers_c_ptrs.data_ptr());
    hdr.slot_peers_c[1]   = reinterpret_cast<uint8_t* const*>(slot1_peers_c_ptrs.data_ptr());
    hdr.slot_my_c[0]      = reinterpret_cast<const uint8_t*>(slot0_my_c_ptr);
    hdr.slot_my_c[1]      = reinterpret_cast<const uint8_t*>(slot1_my_c_ptr);
    hdr.peers_mb          = reinterpret_cast<HangFixMailbox* const*>(peers_mb_ptrs.data_ptr());
    hdr.my_mb             = reinterpret_cast<HangFixMailbox*>(my_mb_ptr);
    mls_hip_check(hipMemcpy(base, &hdr, sizeof(hdr), hipMemcpyHostToDevice));
    {
        const auto u_off = UncachedIpcOffsets::compute(num_ranks, epr, t_max, num_topk, hidden);
        if (u_off.push_max_recv > 0u) {
            const size_t cnt_bytes = size_t(epr) * sizeof(uint32_t);
            mls_hip_check(hipMemset(reinterpret_cast<uint8_t*>(slot0_my_u_ptr) + u_off.off_push_cnt, 0, cnt_bytes));
            mls_hip_check(hipMemset(reinterpret_cast<uint8_t*>(slot1_my_u_ptr) + u_off.off_push_cnt, 0, cnt_bytes));
        }
    }

    auto dev = local_buf.device();
    auto i8_opts = torch::TensorOptions().dtype(torch::kInt8).device(dev);
    pybind11::dict out;
    out["l1_acts"] = torch::from_blob(
        hdr.l1_a_i8, {static_cast<int64_t>(l_off.max_pool), hidden}, i8_opts);
    out["l2_acts"] = torch::from_blob(
        hdr.q_buf, {static_cast<int64_t>(l_off.max_pool), ih}, i8_opts);
    return out;
}

static std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
w4a8_mls_slice_uncached_slot(
    torch::Tensor slot_buf,
    int num_ranks, int num_experts, int t_max, int num_topk, int hidden)
{
    TORCH_CHECK(slot_buf.is_cuda() && slot_buf.is_contiguous(),
                "slot_buf must be a contiguous CUDA tensor");
    const uint32_t epr = static_cast<uint32_t>(num_experts / num_ranks);
    const auto u_off = UncachedIpcOffsets::compute(num_ranks, epr, t_max, num_topk, hidden);
    const uint64_t avail = static_cast<uint64_t>(slot_buf.numel()) *
                           static_cast<uint64_t>(slot_buf.element_size());
    TORCH_CHECK(avail >= u_off.total_bytes, "slot_buf too small");

    auto* base = static_cast<uint8_t*>(slot_buf.data_ptr());
    auto dev = slot_buf.device();
    auto x = torch::from_blob(
        base + u_off.off_in_i8, {t_max, hidden},
        torch::TensorOptions().dtype(torch::kInt8).device(dev));
    auto x_sf = torch::from_blob(
        base + u_off.off_in_sf, {t_max},
        torch::TensorOptions().dtype(torch::kFloat32).device(dev));
    auto topk_idx = torch::from_blob(
        base + u_off.off_in_topk_idx, {t_max, num_topk},
        torch::TensorOptions().dtype(torch::kInt64).device(dev));
    auto topk_w = torch::from_blob(
        base + u_off.off_in_topk_w, {t_max, num_topk},
        torch::TensorOptions().dtype(torch::kFloat32).device(dev));
    return {x, x_sf, topk_idx, topk_w};
}

// Repack canonical 3D HIPC N32 weights (+ tile256 L1) & raw per-channel FP32 scales
// into U1_OFFSET_BIN Tile-Major 5D-tagged tensors + odd-column 16x folded scales.
static std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
w4a8_mls_repack_weights(
    torch::Tensor w13_v1, torch::Tensor w13s_v1,
    torch::Tensor w2_v1,  torch::Tensor w2s_v1)
{
    require_mls_gfx938();
    TORCH_CHECK(w13_v1.is_cuda() && w13s_v1.is_cuda() && w2_v1.is_cuda() && w2s_v1.is_cuda(),
                "W4A8 MLS repack requires CUDA tensors");
    TORCH_CHECK(w13_v1.dim() == 3 && w2_v1.dim() == 3,
                "W4A8 MLS repack expects 3D HIPC N32 weights [E, N, K/2]");
    TORCH_CHECK(w13_v1.scalar_type() == torch::kInt8 && w2_v1.scalar_type() == torch::kInt8,
                "W4A8 MLS repack expects int8 packed weights");
    TORCH_CHECK(w13s_v1.scalar_type() == torch::kFloat32 && w2s_v1.scalar_type() == torch::kFloat32,
                "W4A8 MLS repack expects float32 per-channel scales");

    w13_v1  = w13_v1.contiguous();
    w13s_v1 = w13s_v1.contiguous();
    w2_v1   = w2_v1.contiguous();
    w2s_v1  = w2s_v1.contiguous();

    const int epr = static_cast<int>(w13_v1.size(0));
    const int l1_n = static_cast<int>(w13_v1.size(1));
    const int hidden = static_cast<int>(w13_v1.size(2)) * 2;
    TORCH_CHECK((l1_n % 2) == 0, "L1 N must be even (2 * IH), got ", l1_n);
    const int ih = l1_n / 2;
    TORCH_CHECK(hidden >= 256 && (hidden % 256) == 0 && ih >= 256 && (ih % 256) == 0,
                "W4A8 MLS repack requires H, IH >= 256 and divisible by 256, got H=", hidden, " IH=", ih);
    TORCH_CHECK(w2_v1.sizes() == torch::IntArrayRef({epr, hidden, ih / 2}),
                "L2 weight shape mismatch");
    TORCH_CHECK(w13s_v1.numel() == static_cast<int64_t>(epr) * l1_n &&
                w2s_v1.numel() == static_cast<int64_t>(epr) * hidden,
                "Weight scale element count mismatch");

    auto w13_ob   = torch::empty_like(w13_v1);
    auto w13s_ob  = torch::empty_like(w13s_v1);
    auto w2_ob    = torch::empty_like(w2_v1);
    auto w2s_ob   = torch::empty_like(w2s_v1);

    const int n_blk_l1 = ih / 128;
    const int k1_stg   = hidden / 64;
    const int l1_n32   = l1_n / 32;
    const int n_blk_l2 = hidden / 256;
    const int k2_stg   = ih / 64;
    const int l2_n32   = hidden / 32;

    auto stream = at::cuda::getCurrentCUDAStream().stream();
    repack_w13_mls_ob_kernel<<<dim3(epr, n_blk_l1, k1_stg), 256, 0, stream>>>(
        w13_v1.data_ptr<int8_t>(), w13s_v1.data_ptr<float>(),
        w13_ob.data_ptr<int8_t>(), w13s_ob.data_ptr<float>(),
        n_blk_l1, k1_stg, l1_n32, l1_n, 1.0f / 16.0f);
    mls_hip_check(hipGetLastError());

    repack_w2_mls_ob_kernel<<<dim3(epr, n_blk_l2, k2_stg), 256, 0, stream>>>(
        w2_v1.data_ptr<int8_t>(), w2s_v1.data_ptr<float>(),
        w2_ob.data_ptr<int8_t>(), w2s_ob.data_ptr<float>(),
        n_blk_l2, k2_stg, l2_n32, hidden, 1.0f / 16.0f);
    mls_hip_check(hipGetLastError());

    // Tag U1_OFFSET_BIN layout with two trailing singleton dimensions (matches WFP4A8 Packed8)
    return {w13_ob.unsqueeze(-1).unsqueeze(-1), w13s_ob,
            w2_ob.unsqueeze(-1).unsqueeze(-1),  w2s_ob};
}

// D-A2: deferred host-side preprocess state. When the next launch will use the 4-wave
// decode kernel, w4a8_mls_prepare_and_preprocess() only stashes the input pointers and
// w4a8_mls_launch() runs prepare + row-quantize inline inside the decode kernel.
struct MlsDeferredPrep {
    bool active = false;
    void* local_ptr = nullptr;
    const void* x = nullptr;
    const void* ti = nullptr;
    const void* tw = nullptr;
    int num_tokens = 0, num_ranks = 0, num_experts = 0, t_max = 0, hidden = 0, num_topk = 0;
    bool idx_i64 = false, w_bf16 = false;
};
static std::vector<MlsDeferredPrep> g_deferred_preps;

static MlsDeferredPrep* find_deferred_prep(void* local_ptr) {
    for (auto& e : g_deferred_preps) {
        if (e.active && e.local_ptr == local_ptr) return &e;
    }
    return nullptr;
}
static void clear_deferred_prep(void* local_ptr) {
    for (auto& e : g_deferred_preps) {
        if (e.local_ptr == local_ptr) e.active = false;
    }
}
static bool mls_decode_selection(int decode_mode, int bf16_ovr, int t_max, int T,
                                 int num_topk, int epr, bool& use_bf16, bool& use_decode)
{
    use_bf16   = (decode_mode == 0)
               ? false
               : ((t_max <= 256) && ((bf16_ovr >= 0) ? (bf16_ovr != 0) : true));
    use_decode = (decode_mode > 0) ||
                 ((decode_mode < 0) &&
                  (T <= 128 && int64_t(T) * num_topk < 16ll * epr));
    return use_decode;
}

static void mls_launch_prepare_preprocess_now(
    LocalWorkHeader* loc, const UncachedIpcOffsets& u_off,
    const void* x_bf16, const void* topk_idx, const void* topk_weights,
    int num_ranks, int num_experts, int num_tokens, int hidden, int num_topk,
    bool idx_i64, bool w_bf16, hipStream_t stream)
{
    if (num_tokens <= 2) {
        launch_w4a8_mls_prepare_and_preprocess_small(
            loc, u_off, x_bf16, topk_idx, topk_weights,
            num_ranks, num_experts, num_tokens, hidden, num_topk, idx_i64, w_bf16, stream);
        mls_hip_check(hipGetLastError());
    } else {
        w4a8_mls_prepare_kernel<<<1, 256, 0, stream>>>(loc, num_ranks, num_experts);
        mls_hip_check(hipGetLastError());
        launch_w4a8_mls_preprocess_int8(
            x_bf16, topk_idx, topk_weights,
            loc, u_off, num_tokens, hidden, num_topk, idx_i64, w_bf16, stream);
        mls_hip_check(hipGetLastError());
    }
}

static void w4a8_mls_prepare_and_preprocess(
    torch::Tensor x_bf16,
    torch::Tensor topk_idx,
    torch::Tensor topk_weights,
    torch::Tensor local_buf,
    int num_ranks,
    int num_experts,
    int t_max,
    int hidden,
    int num_topk,
    int num_tokens)
{
    require_mls_gfx938();
    TORCH_CHECK(num_tokens >= 0 && num_tokens <= t_max,
                "num_tokens=", num_tokens, " out of [0, ", t_max, "]");
    check_mls_topology_and_hidden(num_ranks, num_experts, t_max, num_topk, hidden);

    TORCH_CHECK(x_bf16.is_cuda() && x_bf16.is_contiguous() && x_bf16.scalar_type() == torch::kBFloat16,
                "x_bf16 must be contiguous BF16 on CUDA");
    TORCH_CHECK(topk_idx.is_cuda() && topk_idx.is_contiguous() &&
                (topk_idx.scalar_type() == torch::kInt64 || topk_idx.scalar_type() == torch::kInt32),
                "topk_idx must be contiguous int64/int32 on CUDA");
    TORCH_CHECK(topk_weights.is_cuda() && topk_weights.is_contiguous() &&
                (topk_weights.scalar_type() == torch::kFloat32 || topk_weights.scalar_type() == torch::kBFloat16),
                "topk_weights must be contiguous float32/bf16 on CUDA");
    TORCH_CHECK(local_buf.is_cuda(), "W4A8 MLS local_buf must be on CUDA");
    TORCH_CHECK(x_bf16.dim() == 2 && x_bf16.size(0) >= num_tokens && x_bf16.size(1) == hidden,
                "x_bf16 shape mismatch");
    TORCH_CHECK(topk_idx.dim() == 2 && topk_idx.size(0) >= num_tokens && topk_idx.size(1) == num_topk,
                "topk_idx shape mismatch");
    TORCH_CHECK(topk_weights.dim() == 2 && topk_weights.size(0) >= num_tokens && topk_weights.size(1) == num_topk,
                "topk_weights shape mismatch");

    auto stream = at::cuda::getCurrentCUDAStream().stream();
    auto* loc = reinterpret_cast<LocalWorkHeader*>(local_buf.data_ptr());
    const uint32_t epr = static_cast<uint32_t>(num_experts / num_ranks);
    const auto u_off = UncachedIpcOffsets::compute(num_ranks, epr, t_max, num_topk, hidden);
    const bool idx_i64 = (topk_idx.scalar_type() == torch::kInt64);
    const bool w_bf16  = (topk_weights.scalar_type() == torch::kBFloat16);

    // D-A2: defer when the upcoming launch will use the 4-wave decode kernel
    {
        const int decode_mode = mls_env_int("DG_W4A8_MLS_DECODE", -1);
        const int bf16_ovr    = mls_env_int("DG_W4A8_MLS_DECODE_BF16", -1);
        const bool fuse_prep  = (mls_env_int("DG_W4A8_MLS_FUSE_PREP", 1) != 0);
        const int fuse_prep_tmax = mls_env_int("DG_W4A8_MLS_FUSE_PREP_TMAX", 64);
        bool use_bf16 = false, use_decode = false;
        mls_decode_selection(decode_mode, bf16_ovr, t_max, num_tokens, num_topk,
                             static_cast<int>(epr), use_bf16, use_decode);
        const bool want_1w = use_bf16 && (decode_mode == 1);
        const bool want_v42_fused_prep = (!use_decode && use_bf16 && num_tokens <= 128 &&
                                          hidden == 6144 && num_topk == 8);
        if (fuse_prep && ((use_decode && !want_1w && num_tokens <= fuse_prep_tmax) || want_v42_fused_prep)) {
            MlsDeferredPrep* e = find_deferred_prep(local_buf.data_ptr());
            if (!e) {
                g_deferred_preps.emplace_back();
                e = &g_deferred_preps.back();
            }
            e->active = true;
            e->local_ptr = local_buf.data_ptr();
            e->x = x_bf16.data_ptr();
            e->ti = topk_idx.data_ptr();
            e->tw = topk_weights.data_ptr();
            e->num_tokens = num_tokens;
            e->num_ranks = num_ranks;
            e->num_experts = num_experts;
            e->t_max = t_max;
            e->hidden = hidden;
            e->num_topk = num_topk;
            e->idx_i64 = idx_i64;
            e->w_bf16 = w_bf16;
            return;
        }
        clear_deferred_prep(local_buf.data_ptr());
    }

    mls_launch_prepare_preprocess_now(
        loc, u_off, x_bf16.data_ptr(), topk_idx.data_ptr(), topk_weights.data_ptr(),
        num_ranks, num_experts, num_tokens, hidden, num_topk, idx_i64, w_bf16, stream);
}

// Optional per-CTA phase timestamp buffer (DG_W4A8_MLS_PROF=1): [CTAs * 16] uint64 slots
// written by the kernels from __builtin_amdgcn_s_memrealtime().
static torch::Tensor g_w4a8_mls_prof_buf;

static torch::Tensor w4a8_mls_prof_fetch() {
    TORCH_CHECK(g_w4a8_mls_prof_buf.defined(),
                "W4A8 MLS prof buffer is not allocated (set DG_W4A8_MLS_PROF=1)");
    return g_w4a8_mls_prof_buf.cpu().clone();
}

static void w4a8_mls_launch(
    torch::Tensor y,
    torch::Tensor w13_ob,
    torch::Tensor w2_ob,
    torch::Tensor w13s_tmaj,
    torch::Tensor w2s_ob,
    torch::Tensor local_buf,
    int rank,
    int num_ranks,
    int num_experts,
    int t_max,
    int num_topk,
    float activation_clamp,
    bool fast_math)
{
    require_mls_gfx938();
    TORCH_CHECK(activation_clamp >= 0.0f, "activation_clamp must be >= 0");
    TORCH_CHECK(rank >= 0 && rank < num_ranks, "W4A8 MLS invalid rank");
    TORCH_CHECK(y.is_cuda() && y.is_contiguous() && y.dim() == 2 &&
                y.scalar_type() == torch::kBFloat16,
                "y must be contiguous [T, H] BF16 on CUDA");
    const int T = static_cast<int>(y.size(0));
    const int hidden = static_cast<int>(y.size(1));
    TORCH_CHECK(T >= 0 && T <= t_max, "y.size(0)=", T, " exceeds capacity ", t_max);

    TORCH_CHECK(w13_ob.is_cuda() && w13_ob.is_contiguous() && w13_ob.scalar_type() == torch::kInt8 &&
                w2_ob.is_cuda() && w2_ob.is_contiguous() && w2_ob.scalar_type() == torch::kInt8,
                "W4A8 MLS requires contiguous int8 U1_OFFSET_BIN weights on CUDA");
    TORCH_CHECK(w13_ob.dim() == 5 && w2_ob.dim() == 5 &&
                w13_ob.size(3) == 1 && w13_ob.size(4) == 1 &&
                w2_ob.size(3) == 1 && w2_ob.size(4) == 1,
                "W4A8 MLS requires 5D-tagged U1_OFFSET_BIN weights from transform_weights_for_mega_moe");
    TORCH_CHECK(w13s_tmaj.is_cuda() && w13s_tmaj.is_contiguous() && w13s_tmaj.scalar_type() == torch::kFloat32 &&
                w2s_ob.is_cuda() && w2s_ob.is_contiguous() && w2s_ob.scalar_type() == torch::kFloat32,
                "W4A8 MLS requires contiguous float32 scales on CUDA");

    const int epr = num_experts / num_ranks;
    const int ih = static_cast<int>(w13_ob.size(1)) / 2;
    check_mls_shape_and_topology(num_ranks, num_experts, t_max, num_topk, hidden, ih);
    TORCH_CHECK(w13_ob.size(0) == epr && w13_ob.size(1) == 2 * ih && w13_ob.size(2) == hidden / 2 &&
                w2_ob.size(0) == epr && w2_ob.size(1) == hidden && w2_ob.size(2) == ih / 2,
                "W4A8 MLS weight dimensions do not match model shape");
    TORCH_CHECK(w13s_tmaj.numel() == static_cast<int64_t>(epr) * 2 * ih &&
                w2s_ob.numel() == static_cast<int64_t>(epr) * hidden,
                "W4A8 MLS weight scale dimensions do not match model shape");

    auto stream = at::cuda::getCurrentCUDAStream().stream();

    const auto* props = at::cuda::getCurrentDeviceProperties();
    TORCH_CHECK(props != nullptr && props->multiProcessorCount > 0, "device properties unavailable");
    const int num_cu = static_cast<int>(props->multiProcessorCount);

    // Pull CTA count heuristics validated on gfx938 B2B sweeps + small-IH regime scaling
    const bool is_v41 = (hidden == 5120 && ih == 2304 && (num_topk == 6 || num_topk == 3));
    const bool is_v42 = (hidden == 6144 && ih == 2048 && num_topk == 8);
    const int def_p     = is_v41 ? 24
                        : is_v42 ? ((T <= 64) ? 8 : (T <= 128) ? 12 : (T <= 512) ? 16 : 24)
                        : (ih <= 1536 ? ((T <= 512) ? 16 : 32) : ((T <= 512) ? 16 : 24));
    const int def_p_hot = is_v41 ? 48
                        : is_v42 ? ((T <= 512) ? 24 : 48)
                        : (ih <= 1536 ? ((T <= 512) ? 32 : 48) : ((T <= 512) ? 24 : 48));
    const int p_arg        = std::max(1, mls_env_int("DG_W4A8_MLS_PULL_CTAS", def_p));
    const int p_hot        = mls_env_int("DG_W4A8_MLS_PULL_HOT_CTAS", def_p_hot);
    const int grid_ovr     = mls_env_int("DG_W4A8_MLS_GRID", 0);
    const int dec_grid_ovr = mls_env_int("DG_W4A8_MLS_DECODE_GRID", 0);
    const int l1_sched_def = (epr >= 32 && T >= 1024) ? 1 : 0;
    const int l1_sched     = mls_env_int("DG_W4A8_MLS_L1_SCHED", l1_sched_def);
    const bool force_generic = (mls_env_int("DG_W4A8_MLS_FORCE_GENERIC", 0) != 0);

    // Decode mode selection:
    //   DG_W4A8_MLS_DECODE: -1=auto, 0=force prefill, 1=force Decode1W, 4=force Decode4W
    //   DG_W4A8_MLS_DECODE_BF16: -1=auto (true iff t_max <= 256), 0=INT8-Blk256, 1=BF16
    // BF16 combine is only sized by CombineIpcOffsets for t_max <= 256; clamp it so
    // forcing BF16 at larger t_max falls back to INT8-Blk256 instead of overflowing.
    const int decode_mode = mls_env_int("DG_W4A8_MLS_DECODE", -1);
    const int bf16_ovr    = mls_env_int("DG_W4A8_MLS_DECODE_BF16", -1);
    bool use_bf16 = false, use_decode = false;
    mls_decode_selection(decode_mode, bf16_ovr, t_max, T, num_topk, epr, use_bf16, use_decode);

    const auto u_off = UncachedIpcOffsets::compute(num_ranks, epr, t_max, num_topk, hidden);
    const auto c_off = CombineIpcOffsets::compute(t_max, num_topk, hidden);

    MlsFusedParams P{};
    P.out_y       = reinterpret_cast<uint16_t*>(y.data_ptr());
    P.w13_ob_tmaj = w13_ob.data_ptr<int8_t>();
    P.w13s_tmaj   = w13s_tmaj.data_ptr<float>();
    P.w2_ob_tmaj  = w2_ob.data_ptr<int8_t>();
    P.w2s_ob      = w2s_ob.data_ptr<float>();
    P.loc         = reinterpret_cast<LocalWorkHeader*>(local_buf.data_ptr());
    P.u_off       = u_off;
    P.comb_sc_off = c_off.off_comb_sc;
    P.div_l1_pk   = FastDivU32::make(static_cast<uint32_t>(ih / 128)).pack_u64();
    P.div_l2_pk   = FastDivU32::make(static_cast<uint32_t>(hidden / 256)).pack_u64();
    P.div_topk_pk = FastDivU32::make(static_cast<uint32_t>(num_topk)).pack_u64();
    P.div_l1w_pk  = FastDivU32::make(static_cast<uint32_t>(ih / 32)).pack_u64();
    P.div_l2w_pk  = FastDivU32::make(static_cast<uint32_t>(hidden / 64)).pack_u64();
    P.div_nr_pk   = FastDivU32::make(static_cast<uint32_t>(num_ranks)).pack_u64();
    P.rank        = rank;
    P.num_ranks   = num_ranks;
    P.epr         = epr;
    P.T           = T;
    P.H           = hidden;
    P.IH          = ih;
    P.topk        = num_topk;
    P.P_arg       = p_arg;
    P.P_hot       = p_hot;
    P.clamp_val   = activation_clamp;

    // Optional per-CTA phase timestamps (DG_W4A8_MLS_PROF=1): 16 uint64 slots per CTA from
    // __builtin_amdgcn_s_memrealtime() (25 MHz, 40 ns resolution, GPU-global synchronized).
    P.prof_buf = nullptr;
    if (mls_env_int("DG_W4A8_MLS_PROF", 0) != 0) {
        const int64_t n = int64_t(num_cu) * 16 * 16;
        if (!g_w4a8_mls_prof_buf.defined() || g_w4a8_mls_prof_buf.numel() < n) {
            g_w4a8_mls_prof_buf = torch::zeros(
                {n}, torch::TensorOptions().dtype(torch::kInt64).device(torch::kCUDA));
        } else {
            g_w4a8_mls_prof_buf.zero_();
        }
        P.prof_buf = reinterpret_cast<uint64_t*>(g_w4a8_mls_prof_buf.data_ptr<int64_t>());
    }

    if (use_decode) {
        // 4-wave is the default decode kernel for all T; 1-wave only on explicit request
        // (validated faster at T=1..64 by 1.5-19 us, and avoids 1w's per-block task overhead).
        const bool want_1w = use_bf16 && (decode_mode == 1);
        if (!want_1w) {
            // D-A2: consume deferred prepare/preprocess state (fused inline into 4w kernel)
            MlsDeferredPrep* dp = find_deferred_prep(local_buf.data_ptr());
            if (dp != nullptr) {
                if (dp->num_tokens == T) {
                    P.prep_inline   = 1;
                    P.prep_x        = reinterpret_cast<const uint16_t*>(dp->x);
                    P.prep_topk_idx = dp->ti;
                    P.prep_topk_w   = dp->tw;
                    const bool use_gw = (mls_env_int("DG_W4A8_MLS_GROUPW", 1) != 0);
                    P.prep_flags    = (dp->idx_i64 ? 1 : 0) | (dp->w_bf16 ? 2 : 0) | (use_gw ? 4 : 0);
                } else {
                    // Shape mismatch: fall back to the two-kernel path for the stashed inputs
                    mls_launch_prepare_preprocess_now(
                        P.loc, P.u_off, dp->x, dp->ti, dp->tw,
                        dp->num_ranks, dp->num_experts, dp->num_tokens, dp->hidden, dp->num_topk,
                        dp->idx_i64, dp->w_bf16, stream);
                }
                clear_deferred_prep(local_buf.data_ptr());
            }
        } else {
            MlsDeferredPrep* dp = find_deferred_prep(local_buf.data_ptr());
            if (dp != nullptr) {
                mls_launch_prepare_preprocess_now(
                    P.loc, P.u_off, dp->x, dp->ti, dp->tw,
                    dp->num_ranks, dp->num_experts, dp->num_tokens, dp->hidden, dp->num_topk,
                    dp->idx_i64, dp->w_bf16, stream);
                clear_deferred_prep(local_buf.data_ptr());
            }
        }
        if (want_1w) {
            auto launch_dec1w = [&](auto kernel_fn) {
                int occ = 0;
                mls_hip_check(hipOccupancyMaxActiveBlocksPerMultiprocessor(&occ, kernel_fn, 64, 0));
                if (occ < 1) occ = 1;
                // Cap at 8 1-wave CTAs/CU (2 waves/SIMD): saturates HBM BW while avoiding
                // severe L2 atomic contention & retirement tail seen at 28 CTAs/CU (+156us at T=1!).
                const int cap_occ = std::min(occ, 8);
                const int grid = (dec_grid_ovr > 0) ? dec_grid_ovr : (cap_occ * num_cu);
                kernel_fn<<<grid, 64, 0, stream>>>(P);
                mls_hip_check(hipGetLastError());
            };
            if (fast_math) launch_dec1w(w4a8_mls_decode_1w_kernel<true>);
            else           launch_dec1w(w4a8_mls_decode_1w_kernel<false>);
        } else {
            auto launch_dec4w = [&](auto kernel_fn) {
                int occ = 0;
                mls_hip_check(hipOccupancyMaxActiveBlocksPerMultiprocessor(&occ, kernel_fn, 256, 0));
                if (occ < 1) occ = 1;
                // Cap at 4 4-wave CTAs/CU (4 waves/SIMD): saturates HBM BW while avoiding
                // extra L2 atomic contention & cache thrashing at 6 CTAs/CU (+10-28us across T=1..256).
                const int cap_occ = std::min(occ, 4);
                const int grid = (dec_grid_ovr > 0) ? dec_grid_ovr : (cap_occ * num_cu);
                kernel_fn<<<grid, 256, 0, stream>>>(P);
                mls_hip_check(hipGetLastError());
            };
            if (use_bf16) {
                const bool can_push = (P.prep_inline != 0) &&
                                      (u_off.push_max_recv > 0u) &&
                                      (hidden <= 8192) &&
                                      ((hidden % 1024) == 0) &&
                                      (mls_env_int("DG_W4A8_MLS_PUSH", 1) != 0);
                if (can_push) {
                    const bool use_k128 = (mls_env_int("DG_W4A8_MLS_K128", 1) != 0);
                    const bool can_t1_sk = use_k128 && (T >= 1) && (T <= 2) &&
                                           (num_ranks * T <= 16) && ((hidden & 511) == 0) &&
                                           (P.IH <= hidden) && (P.epr <= 128) &&
                                           (mls_env_int("DG_W4A8_MLS_T1_SPLITK", 1) != 0);
                    const int eff_grid = (dec_grid_ovr > 0) ? dec_grid_ovr : (4 * num_cu);
                    const bool can_agg = use_k128 && (T >= 16) && (T <= eff_grid) &&
                                         (P.topk <= 16) && ((num_ranks * P.epr) <= 4096) &&
                                         (mls_env_int("DG_W4A8_MLS_RAGG", 1) != 0);
                    if (can_t1_sk) {
                        if (fast_math) launch_dec4w(w4a8_mls_decode_t1_splitk_kernel<true>);
                        else           launch_dec4w(w4a8_mls_decode_t1_splitk_kernel<false>);
                    } else if (use_k128 && can_agg) {
                        if (fast_math) launch_dec4w(w4a8_mls_decode_4w_push_kernel<true,  true,  true>);
                        else           launch_dec4w(w4a8_mls_decode_4w_push_kernel<false, true,  true>);
                    } else if (use_k128) {
                        if (fast_math) launch_dec4w(w4a8_mls_decode_4w_push_kernel<true,  true,  false>);
                        else           launch_dec4w(w4a8_mls_decode_4w_push_kernel<false, true,  false>);
                    } else {
                        if (fast_math) launch_dec4w(w4a8_mls_decode_4w_push_kernel<true,  false, false>);
                        else           launch_dec4w(w4a8_mls_decode_4w_push_kernel<false, false, false>);
                    }
                } else {
                    if (fast_math) launch_dec4w(w4a8_mls_decode_4w_kernel<true, true>);
                    else           launch_dec4w(w4a8_mls_decode_4w_kernel<true, false>);
                }
            } else {
                if (fast_math) launch_dec4w(w4a8_mls_decode_4w_kernel<false, true>);
                else           launch_dec4w(w4a8_mls_decode_4w_kernel<false, false>);
            }
        }
        return;
    }

    {
        MlsDeferredPrep* dp = find_deferred_prep(local_buf.data_ptr());
        if (dp != nullptr) {
            const bool can_inline_fused = (!force_generic && is_v42 && use_bf16 && fast_math && dp->num_tokens == T);
            if (can_inline_fused) {
                P.prep_inline   = 1;
                P.prep_x        = reinterpret_cast<const uint16_t*>(dp->x);
                P.prep_topk_idx = dp->ti;
                P.prep_topk_w   = dp->tw;
                P.prep_flags    = (dp->idx_i64 ? 1 : 0) | (dp->w_bf16 ? 2 : 0);
            } else {
                mls_launch_prepare_preprocess_now(
                    P.loc, P.u_off, dp->x, dp->ti, dp->tw,
                    dp->num_ranks, dp->num_experts, dp->num_tokens, dp->hidden, dp->num_topk,
                    dp->idx_i64, dp->w_bf16, stream);
            }
            clear_deferred_prep(local_buf.data_ptr());
        }
    }

    auto launch_inst = [&](auto kernel_fn) {
        int occ = 0;
        mls_hip_check(hipOccupancyMaxActiveBlocksPerMultiprocessor(&occ, kernel_fn, 256, 0));
        if (occ < 1) occ = 1;
        const int grid = (grid_ovr > 0) ? grid_ovr : (occ * num_cu);
        kernel_fn<<<grid, 256, 0, stream>>>(P);
        mls_hip_check(hipGetLastError());
    };

    const bool use_bm96 = (T * num_topk >= 48 * epr) && (T * num_topk <= 96 * epr);
    if (!force_generic && is_v41 && num_topk == 6) {
        // V4.1 main MoE fast path: H=5120, IH=2304, topk=6
        if (!fast_math) {
            launch_inst(w4a8_mls_fused_kernel<5120, 2304, 6, 0, false, false>);
        } else if (use_bm96) {
            launch_inst(w4a8_mls_fused_kernel<5120, 2304, 6, 0, true, true>);
        } else if (l1_sched == 1) {
            launch_inst(w4a8_mls_fused_kernel<5120, 2304, 6, 1, false, true>);
        } else {
            launch_inst(w4a8_mls_fused_kernel<5120, 2304, 6, 0, false, true>);
        }
    } else if (!force_generic && is_v41) {
        // V4.1 DSpark MoE fast path: H=5120, IH=2304, topk=3
        if (!fast_math) {
            launch_inst(w4a8_mls_fused_kernel<5120, 2304, 3, 0, false, false>);
        } else if (use_bm96) {
            launch_inst(w4a8_mls_fused_kernel<5120, 2304, 3, 0, true, true>);
        } else if (l1_sched == 1) {
            launch_inst(w4a8_mls_fused_kernel<5120, 2304, 3, 1, false, true>);
        } else {
            launch_inst(w4a8_mls_fused_kernel<5120, 2304, 3, 0, false, true>);
        }
    } else if (!force_generic && is_v42) {
        // V4.2 fast path: H=6144, IH=2048, topk=8 (BF16 direct combine when t_max<=256, else INT8)
        if (!fast_math) {
            launch_inst(w4a8_mls_fused_kernel<6144, 2048, 8, 0, false, false, false>);
        } else if (use_bf16) {
            if (use_bm96) launch_inst(w4a8_mls_fused_kernel<6144, 2048, 8, 0, true, true, true>);
            else          launch_inst(w4a8_mls_fused_kernel<6144, 2048, 8, 0, false, true, true>);
        } else if (use_bm96) {
            launch_inst(w4a8_mls_fused_kernel<6144, 2048, 8, 0, true, true, false>);
        } else {
            launch_inst(w4a8_mls_fused_kernel<6144, 2048, 8, 0, false, true, false>);
        }
    } else {
        // Generic runtime-dimension path: ANY H, IH % 256 == 0, topk in [1, 32]
        if (!fast_math) {
            launch_inst(w4a8_mls_fused_kernel<0, 0, 0, 0, false, false>);
        } else if (use_bm96) {
            launch_inst(w4a8_mls_fused_kernel<0, 0, 0, 0, true, true>);
        } else if (l1_sched == 1) {
            launch_inst(w4a8_mls_fused_kernel<0, 0, 0, 1, false, true>);
        } else {
            launch_inst(w4a8_mls_fused_kernel<0, 0, 0, 0, false, true>);
        }
    }
}

static pybind11::dict w4a8_mls_query_occupancy() {
    require_mls_gfx938();
    pybind11::dict d;
    auto q = [&](const char* name, auto fn, int blk = 256) {
        int occ = 0;
        mls_hip_check(hipOccupancyMaxActiveBlocksPerMultiprocessor(&occ, fn, blk, 0));
        d[name] = occ;
    };
    q("v41_sched0_fm1",       w4a8_mls_fused_kernel<5120, 2304, 6, 0, false, true>);
    q("v41_bm96_fm1",         w4a8_mls_fused_kernel<5120, 2304, 6, 0, true,  true>);
    q("v41_sched1_fm1",       w4a8_mls_fused_kernel<5120, 2304, 6, 1, false, true>);
    q("v41_sched0_fm0",       w4a8_mls_fused_kernel<5120, 2304, 6, 0, false, false>);
    q("v41_topk3_sched0_fm1", w4a8_mls_fused_kernel<5120, 2304, 3, 0, false, true>);
    q("v41_topk3_bm96_fm1",   w4a8_mls_fused_kernel<5120, 2304, 3, 0, true,  true>);
    q("v41_topk3_sched1_fm1", w4a8_mls_fused_kernel<5120, 2304, 3, 1, false, true>);
    q("v41_topk3_sched0_fm0", w4a8_mls_fused_kernel<5120, 2304, 3, 0, false, false>);
    q("v42_bm128_fm1",        w4a8_mls_fused_kernel<6144, 2048, 8, 0, false, true>);
    q("v42_bm96_fm1",         w4a8_mls_fused_kernel<6144, 2048, 8, 0, true,  true>);
    q("v42_bm128_fm0",        w4a8_mls_fused_kernel<6144, 2048, 8, 0, false, false>);
    q("generic_sched0_fm1",   w4a8_mls_fused_kernel<0,    0,    0, 0, false, true>);
    q("generic_bm96_fm1",     w4a8_mls_fused_kernel<0,    0,    0, 0, true,  true>);
    q("generic_sched1_fm1",   w4a8_mls_fused_kernel<0,    0,    0, 1, false, true>);
    q("generic_sched0_fm0",   w4a8_mls_fused_kernel<0,    0,    0, 0, false, false>);
    q("decode_1w_fm1",        w4a8_mls_decode_1w_kernel<true>,  64);
    q("decode_1w_fm0",        w4a8_mls_decode_1w_kernel<false>, 64);
    q("decode_4w_bf16_fm1",   w4a8_mls_decode_4w_kernel<true,  true>,  256);
    q("decode_4w_bf16_fm0",   w4a8_mls_decode_4w_kernel<true,  false>, 256);
    q("decode_4w_push_fm1",      w4a8_mls_decode_4w_push_kernel<true,  false, false>, 256);
    q("decode_4w_push_fm0",      w4a8_mls_decode_4w_push_kernel<false, false, false>, 256);
    q("decode_4w_push_k128_fm1", w4a8_mls_decode_4w_push_kernel<true,  true,  false>, 256);
    q("decode_4w_push_k128_fm0", w4a8_mls_decode_4w_push_kernel<false, true,  false>, 256);
    q("decode_4w_push_agg_fm1",  w4a8_mls_decode_4w_push_kernel<true,  true,  true>,  256);
    q("decode_4w_push_agg_fm0",  w4a8_mls_decode_4w_push_kernel<false, true,  true>,  256);
    q("decode_t1_splitk_fm1",    w4a8_mls_decode_t1_splitk_kernel<true>,       256);
    q("decode_t1_splitk_fm0",    w4a8_mls_decode_t1_splitk_kernel<false>,      256);
    q("decode_4w_i8_fm1",     w4a8_mls_decode_4w_kernel<false, true>,  256);
    q("decode_4w_i8_fm0",     w4a8_mls_decode_4w_kernel<false, false>, 256);
    return d;
}

void register_w4a8_mls_bindings(pybind11::module& m) {
    m.def("w4a8_mls_layout_sizes", &w4a8_mls_layout_sizes);
    m.def("w4a8_mls_allocate_cached_ipc_buffer", &w4a8_mls_allocate_cached_ipc_buffer,
          pybind11::arg("num_bytes"));
    m.def("w4a8_mls_init_local_work", &w4a8_mls_init_local_work);
    m.def("w4a8_mls_slice_uncached_slot", &w4a8_mls_slice_uncached_slot);
    m.def("w4a8_mls_repack_weights", &w4a8_mls_repack_weights);
    m.def("w4a8_mls_prepare_and_preprocess", &w4a8_mls_prepare_and_preprocess);
    m.def("w4a8_mls_launch", &w4a8_mls_launch,
          pybind11::call_guard<pybind11::gil_scoped_release>());
    m.def("w4a8_mls_query_occupancy", &w4a8_mls_query_occupancy);
    m.def("w4a8_mls_prof_fetch", &w4a8_mls_prof_fetch);
}

}  // namespace deep_gemm::mega::w4a8_mls
