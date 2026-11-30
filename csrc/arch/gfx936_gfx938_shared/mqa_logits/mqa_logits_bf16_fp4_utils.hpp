// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// Device helpers for BF16/FP4 MQA loads, MMAC fragments and output packing.
#pragma once

#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>

#include <cstdint>
#include <type_traits>

// Even-wrap DirectToLDS helpers: exactly 4 wrap amounts {0,2,4,6}.
//
// Geometry (16-bit element):
//   - One issue: 64 lanes × 8 elems = 512 elems = 8 rows × WK(K-bytes=128B)
//   - 4 wraps × 8 rows = M-block of 32
//   - Row map: m = m_block*32 + wrap_id + (lane/8)*4 , wrap_id ∈ [0,4)
//   - wrap_amount = wrap_id * 2
//
// Warp scheduling (unified):
//   issue     = access_id * kNWarps + warp_id
//   wrap_id   = issue % 4
//   row_block = issue / 4
//   Covers all (M-block, wrap) when access_cnt * kNWarps == BM/8.
//
// IMPORTANT — swizzle ≠ op_test/demos/gemm_mmac_wrap_128_demo.cu:
//   that demo still uses 8 wrap groups + stride-8 (m%8, row_block*64).
//
// Read path (MMAC 16×32 tile):
//   Call ds_read_mmac_tile(lds, warp_id, m_base, k_base) with m_base%16==0,
//   k_base%32==0 (k_base panel-local in [0, WK)). Component maps lane → (m,k),
//   even-wrap index, and issues ds_read_b128. First/last dwordx2 → mmac K-lo/hi.
//
// Shape gate (compile-time):
//   - BK * sizeof(E) >= 128 && (BK * sizeof(E)) % 128 == 0
//   - WK * sizeof(E) == 128
//   - BM >= 32 && BM % 32 == 0
//   - kNWarps >= 1 && access_cnt * kNWarps == (BM/32)*4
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

// Resolve (wrap_id, row_block) for one access_id / warp.
template <typename Element, int BM, int BK, int WK, int kNWarps>
__device__ __forceinline__ void wrap_coords(int access_id, int warp_id,
                                             int& wrap_id, int& row_block) {
  using T = Traits<Element, BM, BK, WK, kNWarps>;
  const int issue = access_id * kNWarps + warp_id;
  wrap_id = issue % T::kNumWraps;
  row_block = issue / T::kNumWraps;
}

// kRowGuard: when true, rows >= valid_rows load with voffset=-1 so the HW drops
// the (out-of-bounds) gmem access — used for the M-tail (Q) / N-tail (KV) block.
// Contiguous dir (K = head_dim) is always full, so dwordx4 stays valid; only the
// row selection is masked. Default false → bit-identical to the aligned path.
template <typename Element, int BM, int BK, int WK, int kNWarps,
          bool kRowGuard = false,
          EnableIfSupported<Element, BM, BK, WK, kNWarps> = 0>
inline __device__ void prefetch_panel_to_lds(
    Element* lds_base,
    Element* gmem_src,
    int stride_element,
    int k_panel,
    int k_col_offset = 0,
    int valid_rows = 0) {
  using T = Traits<Element, BM, BK, WK, kNWarps>;

  const int warp_id = threadIdx.x / WARP_SIZE_GPU;
  const int lane_id = threadIdx.x % WARP_SIZE_GPU;

  struct PtrWrapper {
    uint32_t former;
    uint32_t latter;
  };
  PtrWrapper glob_ptr;
  *reinterpret_cast<uint64_t*>(&glob_ptr) =
      reinterpret_cast<uint64_t>(gmem_src);

  uint32x4_t global_addr = {0};
  global_addr[0] = __builtin_amdgcn_readfirstlane(glob_ptr.former);
  global_addr[1] = __builtin_amdgcn_readfirstlane(glob_ptr.latter);
  global_addr[2] = 0x80000000u;
  global_addr[3] = 0x00020000u;
  const int offset_s = 0;
  const int k_col_base = k_col_offset + k_panel * WK;

  #pragma unroll
  for (int access_id = 0; access_id < T::kAccessCnt; ++access_id) {
    int wrap_id = 0, row_block = 0;
    wrap_coords<Element, BM, BK, WK, kNWarps>(access_id, warp_id, wrap_id,
                                               row_block);
    const int wrap_amount = wrap_id * 2;
    const int issue = access_id * kNWarps + warp_id;

    const int row =
        row_block * T::kMBlock + wrap_id + (lane_id / 8) * 4;
    const int col = (lane_id % 8) * T::kElemsPerAccess + k_col_base;
    int offset_v =
        (row * stride_element + col) * T::kElemBytes;
    if constexpr (kRowGuard) {
      // OOB row → -1: buffer resource bounds-check drops the load (returns 0),
      // same mechanism as weight_voff_lane. Output for these rows is dropped.
      if (row >= valid_rows) offset_v = -1;
    }

    const int lds_elem = issue * T::kElemsPerWarpAccess;
    const int lds_addr =
        static_cast<int>(reinterpret_cast<uintptr_t>(lds_base)) +
        lds_elem * T::kElemBytes;
    const int target_addr =
        __builtin_amdgcn_readfirstlane(lds_addr + (wrap_amount << 16));

    asm volatile(
        "s_mov_b32 m0, %1 \n\t"
        "buffer_load_dwordx4 %0, %2, %3, offen offset:0, lds \n" ::
            "v"(offset_v),
        "s"(target_addr), "s"(global_addr), "s"(offset_s)
        :);
  }
}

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

// MMAC lane map for one 16×32 tile origin (m_base, k_base).
__device__ __forceinline__ void mmac_lane_mk(int m_base, int k_base, int lane_id,
                                             int& m, int& k) {
  m = m_base + (lane_id % 16);
  k = k_base + (lane_id / 16) * 8;
}

template <typename Element, int BM, int BK, int WK, int kNWarps,
          EnableIfSupported<Element, BM, BK, WK, kNWarps> = 0>
__device__ __forceinline__ int lds_elem_index_mmac_tile(int m_base, int k_base,
                                                        int lane_id) {
  int m = 0, k = 0;
  mmac_lane_mk(m_base, k_base, lane_id, m, k);
  return lds_elem_index_from_mk<Element, BM, BK, WK, kNWarps>(m, k);
}

template <typename Element>
__device__ __forceinline__ uint32x4_t ds_read_b128_at(Element* lds_base,
                                                      int elem_index) {
  return *reinterpret_cast<const uint32x4_t*>(lds_base + elem_index);
}

// Load one MMAC 16×32 tile from even-wrap LDS for warp `warp_id`.
// m_base % 16 == 0, k_base % 32 == 0, k_base in [0, WK). All lanes of that
// warp must call with the same (warp_id, m_base, k_base). Returns b128:
// [0:1]=K-lo mmac, [2:3]=K-hi mmac.
template <typename Element, int BM, int BK, int WK, int kNWarps,
          EnableIfSupported<Element, BM, BK, WK, kNWarps> = 0>
__device__ __forceinline__ uint32x4_t ds_read_mmac_tile(Element* lds_base,
                                                         int warp_id,
                                                         int m_base,
                                                         int k_base) {
  const int lane_id = threadIdx.x - warp_id * WARP_SIZE_GPU;
  const int idx =
      lds_elem_index_mmac_tile<Element, BM, BK, WK, kNWarps>(m_base, k_base,
                                                              lane_id);
  return ds_read_b128_at(lds_base, idx);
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

// MUBUF dword store. A lane whose byte offset is at or past the descriptor's
// record count is dropped by the hardware, so callers can replace an exec mask
// over the store with an out-of-range offset.
__device__ __forceinline__ void buffer_store_dword_vgpr(float src,
                                                        uint32x4_t rsrc,
                                                        int v_offset_bytes) {
  const int offset_s = 0;
  asm volatile("buffer_store_dword %0, %1, %2, %3 offen\n"
               :
               : "v"(src), "v"(v_offset_bytes), "s"(rsrc), "s"(offset_s)
               : "memory");
}

__device__ __forceinline__ void wait_vmcnt0_dep(float& dep) {
  __builtin_amdgcn_sched_barrier(0);
  asm volatile("s_waitcnt vmcnt(0)\n\t" : "+v"(dep) : : "memory");
  __builtin_amdgcn_sched_barrier(0);
}

// Async MUBUF dword -> VGPR (Weights). Ready after a later s_waitcnt.
__device__ __forceinline__ void buffer_load_dword_vgpr(float& dst,
                                                      uint32x4_t rsrc,
                                                      int v_offset_bytes) {
  const int offset_s = 0;
  asm volatile("buffer_load_dword %0, %1, %2, %3 offen\n"
               : "=v"(dst)
               : "v"(v_offset_bytes), "s"(rsrc), "s"(offset_s)
               : "memory");
}

template <int BM, bool kMGuard = false>
__device__ __forceinline__ int weight_voff_lane(int lane_id, int num_heads,
                                                 int h, int valid_m = BM) {
  // Only lanes [0, BM) touch gmem; upper lanes use -1 so HW drops the load.
  // kMGuard (M-tail): rows [valid_m, BM) are also OOB → -1 (avoids reading past
  // the Weights allocation).
  const int limit = kMGuard ? (valid_m < BM ? valid_m : BM) : BM;
  // [M,H]: base is (row0, head 0); neighboring lanes advance by one row.
  const int idx = lane_id * num_heads + h;
  return (lane_id < limit) ? idx * static_cast<int>(sizeof(float)) : -1;
}

// One dword / wave: lane L < BM loads W[L]; lane >= BM issues with voffset=-1.
template <int BM, bool kMGuard = false>
__device__ __forceinline__ void issue_w_head_vgpr(float& w,
                                                  uint32x4_t w_rsrc,
                                                  int num_heads,
                                                  int head,
                                                  int lane_id,
                                                  int valid_m = BM) {
  buffer_load_dword_vgpr(
      w, w_rsrc,
      weight_voff_lane<BM, kMGuard>(lane_id, num_heads, head, valid_m));
}

// Loop-invariant part of unpack_w_shfl_xor16: the two ds_bpermute source-lane
// byte-addresses depend only on lane_id, so precompute once and hoist out of
// the per-head loop. `__shfl`/`__shfl_xor` recompute the lane address (mbcnt +
// and/or/xor/cmp/cndmask, ~13 VALU) on every call; the explicit-bpermute path
// below keeps only the two gathers + the data select in the hot loop.
struct WShflXor16Plan {
  int addr_base;  // ds_bpermute byte addr: pull w from lane (lane%32)
  int addr_peer;  // ds_bpermute byte addr: xor-16 peer of the shuffled value
  bool lo;        // (lane%32) < 16 → row lives in the low half
};

__device__ __forceinline__ WShflXor16Plan precompute_w_shfl_xor16(int lane_id) {
  constexpr int BM = 32;
  const int src = lane_id % BM;           // 0..31
  WShflXor16Plan p;
  p.addr_base = src << 2;                 // ds_bpermute addr = laneIndex * 4
  p.addr_peer = (lane_id ^ 16) << 2;      // xor-16 on the wave lane
  p.lo = src < 16;
  return p;
}

__device__ __forceinline__ void unpack_w_shfl_xor16_pre(float w_loaded,
                                                        const WShflXor16Plan& p,
                                                        float& w0, float& w1) {
  const float w_base = __int_as_float(
      __builtin_amdgcn_ds_bpermute(p.addr_base, __float_as_int(w_loaded)));
  const float w_peer = __int_as_float(
      __builtin_amdgcn_ds_bpermute(p.addr_peer, __float_as_int(w_base)));
  w0 = p.lo ? w_base : w_peer;
  w1 = p.lo ? w_peer : w_base;
}

// Issue one K-panel (WK) of head into q_stage[panel]. Per-wave access count =
// Traits::kAccessCnt (BM128/4w → 4). Callers that split waitcnt by panel MUST
// issue panels in order p=0 then p=1 so FIFO drain matches panel readiness.
template <typename scalar_t, int BM, int BK, int WK, int kNWarps,
          bool kRowGuard = false>
__device__ __forceinline__ void issue_q_panel(scalar_t q_stage[][BM * WK],
                                              scalar_t* q_tile,
                                              int stride_q,
                                              int head,
                                              int panel,
                                              int valid_rows = 0) {
  even_wrap::prefetch_panel_to_lds<scalar_t, BM, BK, WK,
                                                   kNWarps, kRowGuard>(
      q_stage[panel], q_tile, stride_q, panel, /*k_col_offset=*/head * BK,
      valid_rows);
}

template <typename scalar_t, int BM, int BK, int WK, int kNWarps,
          bool kRowGuard = false>
__device__ __forceinline__ void issue_q_head(scalar_t q_stage[][BM * WK],
                                             scalar_t* q_tile,
                                             int stride_q,
                                             int head,
                                             int valid_rows = 0) {
  constexpr int kPanels = BK / WK;
  #pragma unroll
  for (int p = 0; p < kPanels; ++p) {
    issue_q_panel<scalar_t, BM, BK, WK, kNWarps, kRowGuard>(
        q_stage, q_tile, stride_q, head, p, valid_rows);
  }
}

// Loop-invariant part of pack_c_contig4: the three ds_bpermute source-lane
// byte-addresses and the lane's quadrant depend only on lane_id, so they are
// computed once instead of in every epilogue accumulator. As in
// WShflXor16Plan, this is what `__shfl_xor` costs per call (mbcnt + and/xor/
// cmp/cndmask/shift) that the explicit-bpermute path avoids.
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
