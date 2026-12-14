#pragma once

// INT8 twin of mega_moe_preprocess: bf16 -> INT8 per-token quant + topk copy.
// Does not replace mega_moe_preprocess (FP8).
//
// 与 mega-moe 版本的唯一差别：不再 include ../mega_moe_preprocess.cuh，而是把
// 用到的三个设备端帮助函数（bf16_bits_to_float / wave_reduce_max_64 /
// stage_topk_route）在本命名空间内自带一份。原因是 W8A8 的
// kernels/params.h 里定义了 __device__ dg_hang_records 等全局变量，
// 只允许被一个 TU 包含；W4A8 作为第二个 TU 不能间接引入它。
// 三份帮助函数的实现与 ../mega_moe_preprocess.cuh 完全一致。

#include <algorithm>
#include <cstdint>
#include <hip/hip_runtime.h>
#include <ATen/cuda/CUDAContext.h>

#include "params_w4a8.h"
#include "core/mega_moe_pdl.cuh"

namespace deep_gemm::mega::w4a8 {

__device__ static inline float bf16_bits_to_float(const uint16_t x) {
#if defined(__gfx938__)
    return __builtin_hcu_cvt_f32_bf16(x, false, 0, false);
#else
    return __uint_as_float(static_cast<uint32_t>(x) << 16);
#endif
}

__device__ static inline float wave_shuffle_down_float(const float value, const int lane_delta) {
    const int32_t remote = __builtin_amdgcn_ds_bpermute(
        (__lane_id() + lane_delta) << 2,
        __builtin_bit_cast(int32_t, value));
    return __builtin_bit_cast(float, remote);
}

__device__ static inline float wave_broadcast_lane0_float(const float value) {
    const int32_t lane0 = __builtin_amdgcn_readfirstlane(__builtin_bit_cast(int32_t, value));
    return __builtin_bit_cast(float, lane0);
}

__device__ static inline float wave_reduce_max_64(float value) {
#pragma unroll
    for (int offset = 32; offset > 0; offset >>= 1)
        value = fmaxf(value, wave_shuffle_down_float(value, offset));
    return wave_broadcast_lane0_float(value);
}

template <bool TopkIdxI64, bool TopkWeightsBf16>
__device__ static inline void stage_topk_route(
    const void* __restrict__ topk_idx,
    const void* __restrict__ topk_weights,
    int64_t* __restrict__ out_topk_idx,
    float* __restrict__ out_topk_weights,
    const int64_t route_offset) {
    if constexpr (TopkIdxI64) {
        out_topk_idx[route_offset] = static_cast<const int64_t*>(topk_idx)[route_offset];
    } else {
        out_topk_idx[route_offset] =
            static_cast<int64_t>(static_cast<const int32_t*>(topk_idx)[route_offset]);
    }
    if constexpr (TopkWeightsBf16) {
        out_topk_weights[route_offset] =
            bf16_bits_to_float(static_cast<const uint16_t*>(topk_weights)[route_offset]);
    } else {
        out_topk_weights[route_offset] = static_cast<const float*>(topk_weights)[route_offset];
    }
}

__device__ static inline int8_t quantize_int8_from_scaled(float x) {
    float q = nearbyintf(x);
    q = fminf(127.0f, fmaxf(-127.0f, q));
    return static_cast<int8_t>(q);
}

__device__ static __forceinline__ void load_bf16x4_int8_preprocess(
    const uint16_t* src, const int col, const int hidden, float* values) {
    // Native 64-bit uint2 loads avoid gfx936's 128-bit struct scalarization.
    // Odd row strides and partial vectors use bounded scalar loads.
    if (col + 3 < hidden && (reinterpret_cast<uintptr_t>(src + col) & 7u) == 0) {
        const uint2 v = *reinterpret_cast<const uint2*>(src + col);
        values[0] = bf16_bits_to_float(static_cast<uint16_t>(v.x));
        values[1] = bf16_bits_to_float(static_cast<uint16_t>(v.x >> 16));
        values[2] = bf16_bits_to_float(static_cast<uint16_t>(v.y));
        values[3] = bf16_bits_to_float(static_cast<uint16_t>(v.y >> 16));
    } else {
#pragma unroll
        for (int j = 0; j < 4; ++j)
            values[j] = col + j < hidden ? bf16_bits_to_float(src[col + j]) : 0.0f;
    }
}

template <int Threads, bool TopkIdxI64, bool TopkWeightsBf16>
__global__ __launch_bounds__(Threads)
void mega_moe_preprocess_int8_kernel(
    const uint16_t* __restrict__ x_bf16,
    const void* __restrict__ topk_idx,
    const void* __restrict__ topk_weights,
    int8_t* __restrict__ out_int8,
    float* __restrict__ out_scale,
    int64_t* __restrict__ out_topk_idx,
    float* __restrict__ out_topk_weights,
    const int rows,
    const int hidden,
    const int topk,
    uint32_t* __restrict__ pdl_preproc_done = nullptr) {
    static_assert(Threads % 64 == 0, "Threads must tile whole waves");
    __shared__ float wave_maxes[Threads / 64];
    __shared__ float row_scale;

    const int row = static_cast<int>(blockIdx.x);
    if (row >= rows)
        return;

    const int tid = static_cast<int>(threadIdx.x);
    const int64_t x_row_offset = static_cast<int64_t>(row) * hidden;
    const int64_t topk_row_offset = static_cast<int64_t>(row) * topk;

    for (int route = tid; route < topk; route += Threads) {
        const int64_t route_offset = topk_row_offset + route;
        stage_topk_route<TopkIdxI64, TopkWeightsBf16>(
            topk_idx, topk_weights, out_topk_idx, out_topk_weights, route_offset);
    }

    // Up to H=8192 at 256 threads: 32 FP32 values per thread. Compile-time
    // unrolling keeps cache indexing static and quantization reuses these values.
    constexpr int kMaxRegIters = 8;
    const bool use_reg_cache = hidden <= Threads * 4 * kMaxRegIters;
    float cached[kMaxRegIters][4];
    const uint16_t* x_row = x_bf16 + x_row_offset;
    float local_max = 0.0f;
    if (use_reg_cache) {
#pragma unroll
        for (int iter = 0; iter < kMaxRegIters; ++iter) {
            const int col = tid * 4 + iter * (Threads * 4);
            if (col < hidden) {
                load_bf16x4_int8_preprocess(x_row, col, hidden, cached[iter]);
#pragma unroll
                for (int j = 0; j < 4; ++j)
                    local_max = fmaxf(local_max, fabsf(cached[iter][j]));
            }
        }
    } else {
        // Bounded-register two-pass fallback for larger rows.
        for (int col = tid * 4; col < hidden; col += Threads * 4) {
            float values[4];
            load_bf16x4_int8_preprocess(x_row, col, hidden, values);
#pragma unroll
            for (int j = 0; j < 4; ++j)
                local_max = fmaxf(local_max, fabsf(values[j]));
        }
    }

    const float wave_max = wave_reduce_max_64(local_max);
    if ((tid & 63) == 0)
        wave_maxes[tid >> 6] = wave_max;
    __syncthreads();

    float block_max = tid < (Threads / 64) ? wave_maxes[tid] : 0.0f;
    if (tid < 64)
        block_max = wave_reduce_max_64(block_max);
    if (tid == 0) {
        row_scale = fmaxf(block_max, 1.0e-4f) / 127.0f;
        out_scale[row] = row_scale;
    }
    __syncthreads();

    const float inv_scale = 1.0f / row_scale;
    auto quant_write = [&](const int col, const float* values) {
        int8_t* dst = out_int8 + x_row_offset + col;
        if (col + 3 < hidden && (reinterpret_cast<uintptr_t>(dst) & 3u) == 0) {
            uint32_t packed = 0;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint8_t q = static_cast<uint8_t>(
                    quantize_int8_from_scaled(values[j] * inv_scale));
                packed |= static_cast<uint32_t>(q) << (8 * j);
            }
            *reinterpret_cast<uint32_t*>(dst) = packed;
        } else {
#pragma unroll
            for (int j = 0; j < 4; ++j)
                if (col + j < hidden)
                    dst[j] = quantize_int8_from_scaled(values[j] * inv_scale);
        }
    };
    if (use_reg_cache) {
#pragma unroll
        for (int iter = 0; iter < kMaxRegIters; ++iter) {
            const int col = tid * 4 + iter * (Threads * 4);
            if (col < hidden)
                quant_write(col, cached[iter]);
        }
    } else {
        for (int col = tid * 4; col < hidden; col += Threads * 4) {
            float values[4];
            load_bf16x4_int8_preprocess(x_row, col, hidden, values);
            quant_write(col, values);
        }
    }
    if (pdl_preproc_done != nullptr) {
        asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
        __threadfence();
        __syncthreads();
        if (tid == 0) {
            __hip_atomic_fetch_add(pdl_preproc_done, 1u, __ATOMIC_RELEASE,
                                   __HIP_MEMORY_SCOPE_AGENT);
        }
    }
}

static inline void launch_mega_moe_preprocess_int8(
    const void* x_bf16,
    const void* topk_idx,
    const void* topk_weights,
    void* out_int8,
    float* out_scale,
    int64_t* out_topk_idx,
    float* out_topk_weights,
    const int rows,
    const int hidden,
    const int topk,
    const bool topk_idx_i64,
    const bool topk_weights_bf16,
    uint32_t* pdl_preproc_done = nullptr) {
    constexpr int kThreads = 256;
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    const dim3 grid(std::max(1, rows));
    const dim3 block(kThreads);

#define LAUNCH_PREPROCESS_INT8(TOPK_I64, TOPK_W_BF16) \
    do { \
        if (pdl_preproc_done != nullptr && rows > 0) { \
            const auto launch_ex = deep_gemm::mega::pdl_launch_api(); \
            if (launch_ex != nullptr) { \
                hipLaunchAttribute attr{}; \
                attr.id = hipLaunchAttributeProgrammaticStreamSerialization; \
                attr.val.programmaticStreamSerializationAllowed = 1; \
                hipLaunchConfig_t cfg{}; \
                cfg.gridDim = grid; \
                cfg.blockDim = block; \
                cfg.dynamicSmemBytes = 0; \
                cfg.stream = stream; \
                cfg.attrs = &attr; \
                cfg.numAttrs = 1; \
                const uint16_t* a0 = static_cast<const uint16_t*>(x_bf16); \
                const void* a1 = topk_idx; \
                const void* a2 = topk_weights; \
                int8_t* a3 = static_cast<int8_t*>(out_int8); \
                float* a4 = out_scale; \
                int64_t* a5 = out_topk_idx; \
                float* a6 = out_topk_weights; \
                int a7 = rows, a8 = hidden, a9 = topk; \
                uint32_t* a10 = pdl_preproc_done; \
                void* params[] = {&a0, &a1, &a2, &a3, &a4, &a5, &a6, &a7, &a8, &a9, &a10}; \
                auto err = launch_ex( \
                    &cfg, \
                    reinterpret_cast<const void*>(&mega_moe_preprocess_int8_kernel<kThreads, TOPK_I64, TOPK_W_BF16>), \
                    params); \
                TORCH_CHECK(err == hipSuccess, "W4A8 PDL preprocess launch failed: ", hipGetErrorString(err)); \
                deep_gemm::mega::hygon_pdl_preproc_pending() = true; \
                break; \
            } \
        } \
        uint32_t* null_flag = nullptr; \
        hipLaunchKernelGGL( \
            (mega_moe_preprocess_int8_kernel<kThreads, TOPK_I64, TOPK_W_BF16>), \
            grid, block, 0, stream, \
            static_cast<const uint16_t*>(x_bf16), \
            topk_idx, topk_weights, \
            static_cast<int8_t*>(out_int8), \
            out_scale, out_topk_idx, out_topk_weights, \
            rows, hidden, topk, null_flag); \
    } while (0)

    if (topk_idx_i64) {
        if (topk_weights_bf16) {
            LAUNCH_PREPROCESS_INT8(true, true);
        } else {
            LAUNCH_PREPROCESS_INT8(true, false);
        }
    } else {
        if (topk_weights_bf16) {
            LAUNCH_PREPROCESS_INT8(false, true);
        } else {
            LAUNCH_PREPROCESS_INT8(false, false);
        }
    }
#undef LAUNCH_PREPROCESS_INT8
}

}  // namespace deep_gemm::mega::w4a8
