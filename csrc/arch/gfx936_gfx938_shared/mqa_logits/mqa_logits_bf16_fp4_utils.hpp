// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// Device helpers for BF16/FP4 MQA loads, MMAC fragments and output packing.
#pragma once

#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>

#include <cstdint>
#include <type_traits>

// Even-wrap DirectToLDS layout traits and LDS coordinate mapping:
// 4 wrap amounts {0, 2, 4, 6}.
//
// Geometry (16-bit element):
//   - One issue: 64 lanes x 8 elems = 512 elems = 8 rows x WK (128B)
//   - 4 wraps x 8 rows = M-block of 32
//   - Row map: m = m_block*32 + wrap_id + (lane/8)*4, wrap_id in [0, 4)
//   - wrap_amount = wrap_id * 2
//
// Shape gate (compile-time):
//   - BK * sizeof(E) >= 128 && (BK * sizeof(E)) % 128 == 0
//   - WK * sizeof(E) == 128
//   - BM >= 32 && BM % 32 == 0
//   - kNWarps >= 1 && access_cnt * kNWarps == (BM / 32) * 4
#ifndef WARP_SIZE_GPU
#define WARP_SIZE_GPU 64
#endif

namespace deepgemm::mqa::bf16_fp4::detail::even_wrap {

using uint32x4_t = uint32_t __attribute__((ext_vector_type(4)));

template <typename Element, int BM, int BK, int WK, int kNWarps>
struct Traits {
  static constexpr int kElemBytes = static_cast<int>(sizeof(Element));
  static constexpr int kBkBytes = BK * kElemBytes;
  static constexpr int kWkBytes = WK * kElemBytes;

  static constexpr int kElemsPerAccess = 16 / kElemBytes;
  static constexpr int kNumWraps = 4;
  static constexpr int kRowsPerWrapIssue = 8;
  static constexpr int kMBlock = kNumWraps * kRowsPerWrapIssue;  // 32
  static constexpr int kElemsPerWarpAccess =
      WARP_SIZE_GPU * kElemsPerAccess;  // 512 for 2B

  static constexpr bool kWarpsOk = (kNWarps >= 1);

  // Distinct M-blocks touched by one access when issues are consecutive.
  static constexpr int kMBlocksPerAccess =
      (kNWarps + kNumWraps - 1) / kNumWraps;

  static constexpr bool kBkOk =
      (kBkBytes >= 128) && (kBkBytes % 128 == 0);
  static constexpr bool kWkOk = (kWkBytes == 128);
  static constexpr bool kBmOk =
      (BM >= kMBlock) && (BM % kMBlock == 0) &&
      (BM / kMBlock >= kMBlocksPerAccess);

  static constexpr int kAccessCnt =
      (kNWarps > 0)
          ? ((BM * WK * kElemBytes) / (16 * kNWarps * WARP_SIZE_GPU))
          : 0;

  static constexpr int kIndependentWrapIssues =
      (BM / kMBlock) * kNumWraps;  // BM/8

  static constexpr bool kAccessOk =
      kWarpsOk && (kAccessCnt >= 1) &&
      ((BM * WK * kElemBytes) % (16 * kNWarps * WARP_SIZE_GPU) == 0) &&
      (kAccessCnt * kNWarps == kIndependentWrapIssues);

  static constexpr bool kWrapOk =
      kBmOk && (kIndependentWrapIssues >= kNumWraps) &&
      (kIndependentWrapIssues % kNumWraps == 0);

  static constexpr bool kOk =
      kBkOk && kWkOk && kBmOk && kWarpsOk && kAccessOk && kWrapOk;
};

template <typename Element, int BM, int BK, int WK, int kNWarps>
inline constexpr bool is_supported_v =
    Traits<Element, BM, BK, WK, kNWarps>::kOk;

template <typename Element, int BM, int BK, int WK, int kNWarps>
using EnableIfSupported = std::enable_if_t<
    is_supported_v<Element, BM, BK, WK, kNWarps>, int>;

template <typename Element, int BM, int BK, int WK, int kNWarps,
          EnableIfSupported<Element, BM, BK, WK, kNWarps> = 0>
__device__ __forceinline__ int lds_elem_index_from_mk(int m, int k) {
  using T = Traits<Element, BM, BK, WK, kNWarps>;
  const int m_block = m / T::kMBlock;
  const int wrap = m % T::kNumWraps;
  const int slot = (m % T::kMBlock) / 4;
  const int wrap_amount = wrap * 2;
  const int L = slot * 8 + (k / 8);
  const int phys = (L + wrap_amount) % WARP_SIZE_GPU;
  const int aid = m_block * T::kNumWraps + wrap;
  return aid * T::kElemsPerWarpAccess + phys * 8 + (k % 8);
}

}  // namespace deepgemm::mqa::bf16_fp4::detail::even_wrap

namespace deepgemm::mqa::bf16_fp4::detail {

using bf16_t = __hip_bfloat16;
using floatx4 = float __attribute__((ext_vector_type(4)));
using floatx2 = float __attribute__((ext_vector_type(2)));
using uint32x4_t = even_wrap::uint32x4_t;

__device__ __forceinline__ uint32x4_t make_buffer_rsrc(const void* gmem_base) {
  struct PtrWrapper {
    uint32_t former;
    uint32_t latter;
  };
  PtrWrapper glob_ptr;
  *reinterpret_cast<uint64_t*>(&glob_ptr) =
      reinterpret_cast<uint64_t>(gmem_base);

  uint32x4_t rsrc = {0};
  rsrc[0] = __builtin_amdgcn_readfirstlane(glob_ptr.former);
  rsrc[1] = __builtin_amdgcn_readfirstlane(glob_ptr.latter);
  rsrc[2] = 0x80000000u;
  rsrc[3] = 0x00020000u;
  return rsrc;
}

// Async MUBUF dwordx4 -> VGPR. Ready only after a later s_waitcnt vmcnt.
__device__ __forceinline__ void buffer_load_dwordx4_vgpr(uint32x4_t& dst,
                                                         uint32x4_t rsrc,
                                                         int v_offset_bytes) {
  const int offset_s = 0;
  asm volatile("buffer_load_dwordx4 %0, %1, %2, %3 offen\n"
               : "=v"(dst)
               : "v"(v_offset_bytes), "s"(rsrc), "s"(offset_s)
               : "memory");
}

__device__ __forceinline__ void wait_vmcnt0_dep(float& dep) {
  __builtin_amdgcn_sched_barrier(0);
  asm volatile("s_waitcnt vmcnt(0)\n\t" : "+v"(dep) : : "memory");
  __builtin_amdgcn_sched_barrier(0);
}

template <int BM, bool kMGuard = false>
__device__ __forceinline__ int weight_voff_lane(int lane_id, int num_heads,
                                                 int h, int valid_m = BM) {
  // Only lanes [0, BM) touch gmem; upper lanes use -1 so HW drops the load.
  // kMGuard (M-tail): rows [valid_m, BM) are also OOB -> -1 (avoids reading past
  // the Weights allocation).
  const int limit = kMGuard ? (valid_m < BM ? valid_m : BM) : BM;
  // [M,H]: base is (row0, head 0); neighboring lanes advance by one row.
  const int idx = lane_id * num_heads + h;
  return (lane_id < limit) ? idx * static_cast<int>(sizeof(float)) : -1;
}

// Loop-invariant part of pack_c_contig4: the three ds_bpermute source-lane
// byte-addresses and the lane's quadrant depend only on lane_id, so they are
// computed once instead of in every epilogue accumulator, avoiding per-call
// `__shfl_xor` address arithmetic (mbcnt + and/xor/cmp/cndmask/shift).
struct PackC4Plan {
  int addr16;  // ds_bpermute byte addr of the xor-16 peer
  int addr32;
  int addr48;
  int quad;    // (lane_id >> 4) & 3
};

__device__ __forceinline__ PackC4Plan precompute_pack_c_contig4(int lane_id) {
  return {(lane_id ^ 16) << 2, (lane_id ^ 32) << 2, (lane_id ^ 48) << 2,
          (lane_id >> 4) & 3};
}

__device__ __forceinline__ float bpermute_f32(int addr, float v) {
  return __int_as_float(__builtin_amdgcn_ds_bpermute(addr, __float_as_int(v)));
}

// MFMA C layout -> 4 contiguous cols (same as mika pack_c_contig4).
__device__ __forceinline__ floatx4 pack_c_contig4(floatx4 c, const PackC4Plan& plan) {
  const int a = plan.quad;
  const float c0 = c[0];
  const float c1 = c[1];
  const float c2 = c[2];
  const float c3 = c[3];

  const float send16 = (a == 0) ? c1 : (a == 1) ? c0 : (a == 2) ? c3 : c2;
  const float send32 = (a == 0) ? c2 : (a == 1) ? c3 : (a == 2) ? c0 : c1;
  const float send48 = (a == 0) ? c3 : (a == 1) ? c2 : (a == 2) ? c1 : c0;

  const float recv16 = bpermute_f32(plan.addr16, send16);
  const float recv32 = bpermute_f32(plan.addr32, send32);
  const float recv48 = bpermute_f32(plan.addr48, send48);

  float tmp0, tmp1, tmp2, tmp3;
  if (a == 0) {
    tmp0 = c0;
    tmp1 = recv16;
    tmp2 = recv32;
    tmp3 = recv48;
  } else if (a == 1) {
    tmp0 = recv16;
    tmp1 = c1;
    tmp2 = recv48;
    tmp3 = recv32;
  } else if (a == 2) {
    tmp0 = recv32;
    tmp1 = recv48;
    tmp2 = c2;
    tmp3 = recv16;
  } else {
    tmp0 = recv48;
    tmp1 = recv32;
    tmp2 = recv16;
    tmp3 = c3;
  }
  return floatx4{tmp0, tmp1, tmp2, tmp3};
}

// gfx936 v_max selects zero for NaNs; ordered comparison preserves them.
// gfx938 retains its validated single-instruction ReLU path.
__device__ __forceinline__ float relu0_f32(float x) {
#if defined(__gfx936__)
  return x < 0.0f ? 0.0f : x;
#else
  float y;
  asm volatile("v_max_f32_e32 %0, 0, %1" : "=v"(y) : "v"(x));
  return y;
#endif
}

}  // namespace deepgemm::mqa::bf16_fp4::detail
