#pragma once

// FP4 E2M1 -> FP8 E4M3FN FAST5 register-level dequantization helpers for HCU gfx938.
//
// Mathematical identity (exact for all 16 FP4 E2M1 codes, verified 0/4096 mismatch on gfx938):
//   FP4 E2M1 [s, e1, e0, m0] == FP8_E4M3FN((s << 7) | (e1 << 4) | (e0 << 3) | (m0 << 2)) * 64.0f
//
// Offline packing (_encode_fp4_fast5_bytes) interleaves (n0=k_j, n1=k_{4+j}) into byte j:
//   n0 -> bit 5 = s0, bits [2:0] = [e0_1, e0_0, m0_0] (mask 0x27)
//   n1 -> bit 7 = s1, bit 6 = m1_0, bits [4:3] = [e1_1, e1_0] (mask 0xd8)
// and pre-scales per-channel FP32 weight scales by 64.0f (exact exponent-only shift).
//
// Online dequantization of 8 FP4 -> 8 FP8 takes only 5 VALU instructions (down from 38),
// zero v_perm_b32, and zero LUT SGPRs.

#include <cstdint>
#include <hip/hip_runtime.h>

namespace deep_gemm::mega::wfp4a8 {

using I8x8   = int8_t __attribute__((ext_vector_type(8)));
using I32x2  = int32_t __attribute__((ext_vector_type(2)));
using U32x2  = uint32_t __attribute__((ext_vector_type(2)));
using U32x4  = uint32_t __attribute__((ext_vector_type(4)));
using I32x4  = int32_t __attribute__((ext_vector_type(4)));
using F32x2  = float __attribute__((ext_vector_type(2)));
using F32x4  = float __attribute__((ext_vector_type(4)));
using S16x2  = short __attribute__((ext_vector_type(2)));
using Bf16x4 = uint16_t __attribute__((ext_vector_type(4)));
using Bf16x8 = uint16_t __attribute__((ext_vector_type(8)));

// Convert 8 FAST5-encoded FP4 nibbles (32 bits) into 8 FP8 E4M3FN bytes (I32x2 = 2x4 bytes)
// scaled by 1/64 (compensated by offline weight_scale * 64.0f).
// Compiles to 5 VALUs on gfx938:
//   v_lshlrev_b32 + v_and_b32 + v_and_b32 + v_lshrrev_b32 + v_and_or_b32.
__device__ __forceinline__ I32x2 fp4x8_to_fp8x8(uint32_t w) {
    U32x2 out;
    out[0] = (w << 2) & 0x9c9c9c9cu;
    out[1] = (w & 0x98989898u) | ((w >> 4) & 0x04040404u);
    return __builtin_bit_cast(I32x2, out);
}

__device__ __forceinline__ F32x2 pk_mul_f32(F32x2 a, F32x2 b) {
#ifdef __HIP_DEVICE_COMPILE__
    return __builtin_hcu_pk_mul_f32(a, b);
#else
    return F32x2{a[0] * b[0], a[1] * b[1]};
#endif
}

__device__ __forceinline__ S16x2 cvt_pk_bf16_f32(float a, float b) {
#ifdef __HIP_DEVICE_COMPILE__
    return __builtin_hcu_cvt_pk_bf16_f32(a, b, false);
#else
    return S16x2{
        static_cast<short>(__builtin_bit_cast(uint16_t, hip_bfloat16(a))),
        static_cast<short>(__builtin_bit_cast(uint16_t, hip_bfloat16(b)))};
#endif
}

}  // namespace deep_gemm::mega::wfp4a8
