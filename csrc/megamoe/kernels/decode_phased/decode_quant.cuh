#pragma once

// Decode-path L1 activation quantization (full-row single scale).
// The unified LL/HT paths quantize inside the L1 GEMM epilogue with a
// group-128 scale; the decode backend instead writes BF16 from the L1
// epilogue and runs this standalone pass, which is cheaper at 16-row tiles
// because it drops the cross-warp amax reduction from the epilogue.
//
// Key tricks kept from the source:
//   * amax in the integer domain: for bf16 the positive half compares
//     identically as unsigned, so the whole reduction is LOP3/IMAX;
//   * `__uint_as_float(magnitude << 16)` rebuilds the float without any
//     bf16 -> float conversion;
//   * one scale for the whole row.  The scale is stored at
//     `scales[row * ScaleStride]`, i.e. slot 0 of the existing group-wise
//     l2_sf row (ScaleStride = intermediate / kGroupQuantSize), so the
//     unified buffer layout does not change.

#include "params.h"
#include "activation_device.cuh"

namespace deep_gemm::mega::hcu::decode_pair32 {

__device__ __forceinline__ float decode_quant_clamp(float value, float limit) {
    return fminf(fmaxf(value, -limit), limit);
}

#pragma float_control(precise, on, push)
// Width  : row length in elements (== intermediate_hidden)
// Waves  : rows processed in parallel per call
// QuantMode: 0 -> qmax/amax, 1 -> rcpf(scale), 2 -> 1/scale, 3 -> amax/qmax
template <uint32_t Width, uint32_t Waves = 16, uint32_t QuantMode = 0,
          uint32_t ScaleStride = 1, uint32_t Lanes = kWarpSize, bool IsInt8 = false>
__device__ __forceinline__ void quantize_decode_l1_rows(
    const uint16_t* activation, uint8_t* output, float* scales, uint32_t valid_rows,
    uint32_t first_row = UINT32_MAX) {
    using Packed = uint32_t __attribute__((vector_size(16)));
    constexpr uint32_t columns_per_lane = 8;
    constexpr uint32_t vectors_per_lane = Width / (Lanes * columns_per_lane);
    constexpr float qmax = IsInt8 ? 127.0f : 448.0f;
    static_assert(Width % (Lanes * columns_per_lane) == 0);
    const uint32_t lane = threadIdx.x % Lanes;
    const uint32_t initial_row = first_row == UINT32_MAX ? threadIdx.x / Lanes : first_row;
    for (uint32_t row = initial_row; row < valid_rows; row += Waves) {
        auto* values = reinterpret_cast<const Packed*>(activation + row * Width);
        auto* quantized = reinterpret_cast<uint2*>(output + row * Width);
        Packed loaded[vectors_per_lane];
        uint32_t magnitude = 0;
        #pragma unroll
        for (uint32_t i = 0; i < vectors_per_lane; ++i)
            loaded[i] = __builtin_nontemporal_load(values + lane + i * Lanes);
        #pragma unroll
        for (uint32_t i = 0; i < vectors_per_lane; ++i) {
            #pragma unroll
            for (uint32_t j = 0; j < 4; ++j) {
                magnitude = max(magnitude, loaded[i][j] & 0x7fffu);
                magnitude = max(magnitude, (loaded[i][j] >> 16) & 0x7fffu);
            }
        }
        #pragma unroll
        for (uint32_t mask = Lanes / 2; mask; mask /= 2)
            magnitude = max(magnitude, __shfl_xor(magnitude, mask));
        const float amax = fmaxf(__uint_as_float(magnitude << 16), 1.0e-10f);
        const float scale = QuantMode == 3 ? amax / qmax : amax * (1.0f / qmax);
        float inv_scale;
        if constexpr (QuantMode == 1)
            inv_scale = __builtin_amdgcn_rcpf(scale);
        else if constexpr (QuantMode == 2 || QuantMode == 3)
            inv_scale = 1.0f / scale;
        else
            inv_scale = qmax / amax;
        if (lane == 0) scales[row * ScaleStride] = scale;
        #pragma unroll
        for (uint32_t i = 0; i < vectors_per_lane; ++i) {
            uint32_t packed[2]{};
            #pragma unroll
            for (uint32_t j = 0; j < 4; ++j) {
                const uint32_t pair = loaded[i][j];
                if constexpr (IsInt8) {
                    const float lo = __uint_as_float(pair << 16) * inv_scale;
                    const float hi = __uint_as_float(pair & 0xffff0000u) * inv_scale;
                    const uint32_t bytes = static_cast<uint8_t>(fp32_to_int8(lo)) |
                        (static_cast<uint32_t>(static_cast<uint8_t>(fp32_to_int8(hi))) << 8);
                    packed[j / 2] |= bytes << ((j % 2) * 16);
                } else {
                    const float2 values2 = make_float2(
                        decode_quant_clamp(__uint_as_float(pair << 16) * inv_scale, 448.0f),
                        decode_quant_clamp(__uint_as_float(pair & 0xffff0000u) * inv_scale, 448.0f));
                    const auto fp8 = __hip_cvt_float2_to_fp8x2(values2, __HIP_SATFINITE, __HIP_E4M3);
                    packed[j / 2] |= static_cast<uint32_t>(__builtin_bit_cast(uint16_t, fp8)) << ((j % 2) * 16);
                }
            }
            quantized[lane + i * Lanes] = make_uint2(packed[0], packed[1]);
        }
    }
}
#pragma float_control(pop)

} // namespace deep_gemm::mega::hcu::decode_pair32
