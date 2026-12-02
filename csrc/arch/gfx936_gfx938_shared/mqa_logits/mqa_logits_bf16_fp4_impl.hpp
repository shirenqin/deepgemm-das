// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// BF16/FP4 32 x 128 persistent MQA kernel and device helpers.
#pragma once

#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>

#include <cmath>
#include <cstdint>
#include <type_traits>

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

namespace deepgemm::mqa::bf16_fp4 {

using detail::bf16_t;
using detail::floatx4;
using detail::uint32x4_t;
namespace wrap = detail::even_wrap;

// Reuse the lane's row offset across heads; only the scalar head offset changes.
// Invalid lanes retain the OOB sentinel even as the head advances.
__device__ __forceinline__ void issue_w_head_soffset(
    float& dst, const uint32x4_t& rsrc, int row_offset, int head) {
    const int head_offset = head * static_cast<int>(sizeof(float));
    asm volatile("buffer_load_dword %0, %1, %2, %3 offen"
                 : "=&v"(dst)
                 : "v"(row_offset), "s"(rsrc), "s"(head_offset)
                 : "memory");
}

struct Tile32x128 {
    static constexpr int M = 32;
    static constexpr int N = 128;
    static constexpr int KHalfN = 64;
    static constexpr int K = 128;
    static constexpr int PanelK = 64;
    static constexpr int Waves = 4;
    static constexpr int NTilesPerWave = 2;
    static constexpr int MTilesPerWave = 2;
    static constexpr int QSplits = 16;      // Upper bound on Q shards per K tile.
    // Use the fewest Q shards (a power of two) that still launch this many
    // CTAs per CU: each extra shard decodes the K tile again. This balances
    // K reuse for long sequences against parallel work for short sequences.
    static constexpr int TargetCtasPerCU = 48;
};

static_assert(wrap::is_supported_v<bf16_t, Tile32x128::M, Tile32x128::K,
                                   Tile32x128::PanelK, Tile32x128::Waves>);

// K-only LDS layout. A 16B slot holds 8 BF16 values. Rotating the three
// K-slot bits puts the two 16B chunks loaded by adjacent lanes in distinct
// bank quartets; the row-slot parity supplies the other bit needed by the
// MMAC B-read lane groups. All operations are integer coordinate transforms:
// no lane shuffle or data permutation is required.
__device__ __forceinline__ int k_lds_elem_index(int row, int col, int panel) {
    const int row_block = row >> 5;
    const int within = row & 31;
    const int wrap_id = within & 3;
    const int row_slot = within >> 2;
    const int k_slot = col >> 3;
    const int rotated_k = ((k_slot & 3) << 1) | (k_slot >> 2);
    const int bank_slot = (wrap_id << 1) ^ (row_slot & 1) ^ rotated_k ^
                          (panel << 2);
    return (row_block * 4 + wrap_id) * 512 +
           (row_slot * 8 + bank_slot) * 8 + (col & 7);
}

__device__ __forceinline__ uint16_t round_bf16(float x) {
    const uint32_t bits = __float_as_uint(x);
    if ((bits & 0x7fffffffu) > 0x7f800000u) return (bits >> 16) | 0x40u;
    return (bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16;
}

// Same E2M1/UE8M0 bit semantics as paged_mqa_logits_fp4::decode_fp4.
__device__ __forceinline__ uint16_t decode_fp4_bf16(unsigned code, unsigned scale) {
    const unsigned mag = code & 7u;
    const unsigned sign = (code & 8u) << 12;
    const unsigned base = mag >= 2 ? 0x3f00u + (mag << 6)
                                   : (mag == 1 ? 0x3f00u : 0u);
    const int exponent = static_cast<int>(base >> 7) + static_cast<int>(scale) - 127;
    if (scale < 255 && (mag == 0 || (exponent > 0 && exponent < 255)))
        return sign | (mag == 0 ? 0u : (static_cast<unsigned>(exponent) << 7)
                                      | (base & 0x7fu));
    const float factor = scale == 255 ? INFINITY
                                      : ldexpf(1.0f, static_cast<int>(scale) - 127);
    return round_bf16(__uint_as_float((sign | base) << 16) * factor);
}

#if defined(__gfx936__) || defined(__gfx938__)
// Every nonzero E2M1 magnitude stays normal BF16 for scales [2,252]. Build
// the scaled magnitude table once per scale: v_perm selectors 0..3 address
// src1 bytes, 4..7 address src0 bytes, and each byte plane is an eight-entry
// table in two VGPRs.
struct Fp4Lut {
    uint32_t lo0, lo1, hi0, hi1;
};

__device__ __forceinline__ Fp4Lut make_fp4_lut(unsigned scale) {
    const int delta = (static_cast<int>(scale) - 127) * 128;
    const uint32_t delta_pair = static_cast<uint32_t>(delta) * 0x10001u;
    const uint32_t p0 = 0x3f000000u + (static_cast<uint32_t>(delta) << 16);
    const uint32_t p1 = 0x3fc03f80u + delta_pair;
    const uint32_t p2 = 0x40404000u + delta_pair;
    const uint32_t p3 = 0x40c04080u + delta_pair;
    return {__builtin_amdgcn_perm(p1, p0, 0x06040200u),
            __builtin_amdgcn_perm(p3, p2, 0x06040200u),
            __builtin_amdgcn_perm(p1, p0, 0x07050301u),
            __builtin_amdgcn_perm(p3, p2, 0x07050301u)};
}


// Eight E2M1 codes (one dword, even channel low) -> eight adjacent BF16.
// Leave magnitude zero zero and restore signs after lookup, including the
// sign of negative zero.
__device__ __forceinline__ uint32x4_t decode_fp4x8_lut(uint32_t w, const Fp4Lut& lut) {
    // Mask off signs: selectors 8..15 are special v_perm modes.
    const uint32_t sel_even = w & 0x07070707u;
    const uint32_t sel_odd = (w >> 4) & 0x07070707u;
    const uint32_t even_lo = __builtin_amdgcn_perm(lut.lo1, lut.lo0, sel_even);
    const uint32_t odd_lo = __builtin_amdgcn_perm(lut.lo1, lut.lo0, sel_odd);
    const uint32_t even_hi = __builtin_amdgcn_perm(lut.hi1, lut.hi0, sel_even)
                             | ((w << 4) & 0x80808080u);
    const uint32_t odd_hi = __builtin_amdgcn_perm(lut.hi1, lut.hi0, sel_odd)
                            | (w & 0x80808080u);
    const uint32_t lo01 = __builtin_amdgcn_perm(odd_lo, even_lo, 0x05010400u);
    const uint32_t lo23 = __builtin_amdgcn_perm(odd_lo, even_lo, 0x07030602u);
    const uint32_t hi01 = __builtin_amdgcn_perm(odd_hi, even_hi, 0x05010400u);
    const uint32_t hi23 = __builtin_amdgcn_perm(odd_hi, even_hi, 0x07030602u);
    return {
        __builtin_amdgcn_perm(hi01, lo01, 0x05010400u),
        __builtin_amdgcn_perm(hi01, lo01, 0x07030602u),
        __builtin_amdgcn_perm(hi23, lo23, 0x05010400u),
        __builtin_amdgcn_perm(hi23, lo23, 0x07030602u),
    };
}

#endif

// Preserve the original subnormal, overflow and UE8M0=255/NaN behavior.
__device__ __forceinline__ uint32x4_t decode_fp4x8_exact(uint32_t w, unsigned scale) {
    uint32x4_t decoded = {0, 0, 0, 0};
#pragma unroll
    for (int pair = 0; pair < 4; ++pair) {
        const unsigned byte = (w >> (pair * 8)) & 255u;
        const unsigned lo = decode_fp4_bf16(byte & 15u, scale);
        const unsigned hi = decode_fp4_bf16(byte >> 4, scale);
        decoded[pair] = lo | (hi << 16);
    }
    return decoded;
}

// One 16-byte packed load covers exactly one 32-value MXFP4 scale group.
// Each output is 8 adjacent BF16 values, so it can be written as one LDS b128.
__device__ __forceinline__ void decode_group32(
    const uint32x4_t& packed, unsigned scale, uint32x4_t (&out)[4]) {
#if defined(__gfx936__) || defined(__gfx938__)
    if (scale >= 2 && scale <= 252) {
        const Fp4Lut lut = make_fp4_lut(scale);
#pragma unroll
        for (int group8 = 0; group8 < 4; ++group8)
            out[group8] = decode_fp4x8_lut(packed[group8], lut);
        return;
    }
#endif
#pragma unroll
    for (int group8 = 0; group8 < 4; ++group8)
        out[group8] = decode_fp4x8_exact(packed[group8], scale);
}

// Four neighboring lanes load the four 16B chunks of one K row. Every group
// of eight lanes therefore loads two adjacent 64B rows, i.e. a full 128B
// aligned interval across one buffer_load_dwordx4 instruction's lanes.
// This is an address-layout property; cache/DRAM transactions are hardware
// dependent. Each 64-row half of the N tile
// stores both decoded 64-D panels in 16 KiB LDS. B fragments are copied to
// VGPRs before the next half overwrites LDS.
template <bool NTail>
__device__ __forceinline__ void stage_k_half_tile(
    bf16_t (&k_lds)[2][Tile32x128::KHalfN * Tile32x128::PanelK],
    const int32_t* k_scale,
    int tile_n, int num_k_tokens, const uint32x4_t& k_rsrc) {
    const int wave = threadIdx.x / 64;
    const int lane = threadIdx.x % 64;
    const int chunk = lane & 3;
    const int local_n = wave * 16 + (lane >> 2);
    const int abs_n = tile_n + local_n;
    const bool valid = !NTail || abs_n < num_k_tokens;
    const int packed_offset = valid ? abs_n * 64 + chunk * 16 : -1;
    uint32x4_t raw;
    detail::buffer_load_dwordx4_vgpr(raw, k_rsrc, packed_offset);
    const uint32_t sf = valid ? static_cast<uint32_t>(k_scale[abs_n]) : 0x7f7f7f7fu;
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");

    const int panel = chunk >> 1;
    const unsigned scale = (sf >> (chunk * 8)) & 255u;
    uint32x4_t decoded[4];
    decode_group32(raw, scale, decoded);
#pragma unroll
    for (int group8 = 0; group8 < 4; ++group8) {
        const int local_k = (chunk & 1) * 32 + group8 * 8;
        const int lds_index = k_lds_elem_index(local_n, local_k, panel);
        *reinterpret_cast<uint32x4_t*>(k_lds[panel] + lds_index) = decoded[group8];
    }
    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
}

using uint32x2_t = uint32_t __attribute__((ext_vector_type(2)));

// C and D are distinct operands. Passing a loop-invariant zero C to each
// head's first MMAC lets the zero VGPR quartet be initialized before the H
// loop, while every later MMAC consumes the previous D. The BF16 even-wrap
// operand layout uses the unmodified instruction on both gfx936 and gfx938.
__device__ __forceinline__ floatx4 mmac_bf16_inline(
    const uint32_t a01[2], const uint32_t b01[2], floatx4 c) {
#if defined(__gfx936__) || defined(__gfx938__)
    const uint32x2_t a = {a01[0], a01[1]};
    const uint32x2_t b = {b01[0], b01[1]};
    floatx4 d;
    asm volatile("v_mmac_f32_16x16x16_bf16 %0, %1, %2, %3"
                 : "=&v"(d) : "v"(a), "v"(b), "v"(c));
    return d;
#else
    // Multi-architecture builds also emit code for other targets. The host
    // dispatch rejects those devices before launching this kernel.
    return c;
#endif
}

// Preserve the original K32 fragment order. Changing the channels in each
// MMAC changes intermediate FP32 overflow, even when all Q/K values are finite.
__device__ __forceinline__ uint32x4_t ds_read_q_step(
    bf16_t q_stage[][Tile32x128::M * Tile32x128::PanelK], int mu, int t) {
    const int lane = threadIdx.x % 64;
    const int index = wrap::lds_elem_index_from_mk<bf16_t, Tile32x128::M, Tile32x128::K,
                                                   Tile32x128::PanelK, Tile32x128::Waves>(
        mu * 16 + lane % 16, (t & 1) * 32 + (lane / 16) * 8);
    return *reinterpret_cast<const uint32x4_t*>(q_stage[t >> 1] + index);
}

// Keep four independent M16xN16 accumulators in flight. For each step pair,
// issue the first BF16 MMAC for every dot before its dependent second MMAC.
// Independent dots cover MMAC latency while retaining the even-wrap Q stage. `after_first_frag` runs once the first
// fragment's MMACs are issued, so independent VALU work (the previous head's
// epilogue) is not stuck behind this head's MMAC results.
template <typename AfterFirstFrag>
__device__ __forceinline__ void bf16_mmac_head_interleaved(
    bf16_t q_lds[][Tile32x128::M * Tile32x128::PanelK],
    const uint32x4_t* b_reg, floatx4 (&dot)[2][2],
    floatx4 zero_c, const uint32x4_t (&first_a)[2], AfterFirstFrag&& after_first_frag) {
    uint32x4_t a_reg[2][2];
    a_reg[0][0] = first_a[0];
    a_reg[0][1] = first_a[1];
#pragma unroll
    for (int frag = 1; frag < 4; ++frag) {
        const int stage = frag & 1;
#pragma unroll
        for (int mu = 0; mu < 2; ++mu) a_reg[stage][mu] = ds_read_q_step(q_lds, mu, frag);
        const int previous = stage ^ 1;
        const int previous_frag = frag - 1;
        asm volatile("s_setprio 1" ::: "memory");
#pragma unroll
        for (int half = 0; half < 2; ++half) {
#pragma unroll
            for (int nu = 0; nu < 2; ++nu) {
                const uint32x4_t bv = b_reg[previous_frag * 2 + nu];
                const uint32_t b01[2] = {bv[2 * half], bv[2 * half + 1]};
#pragma unroll
                for (int mu = 0; mu < 2; ++mu) {
                    const uint32x4_t av = a_reg[previous][mu];
                    const uint32_t a01[2] = {av[2 * half], av[2 * half + 1]};
                    if (previous_frag == 0 && half == 0)
                        dot[mu][nu] = mmac_bf16_inline(a01, b01, zero_c);
                    else
                        dot[mu][nu] = mmac_bf16_inline(a01, b01, dot[mu][nu]);
                }
            }
        }
        asm volatile("s_setprio 0" ::: "memory");
        if (frag == 1) after_first_frag();
    }

    asm volatile("s_setprio 1" ::: "memory");
#pragma unroll
    for (int half = 0; half < 2; ++half) {
#pragma unroll
        for (int nu = 0; nu < 2; ++nu) {
            const uint32x4_t bv = b_reg[3 * 2 + nu];
            const uint32_t b01[2] = {bv[2 * half], bv[2 * half + 1]};
#pragma unroll
            for (int mu = 0; mu < 2; ++mu) {
                const uint32x4_t av = a_reg[1][mu];
                const uint32_t a01[2] = {av[2 * half], av[2 * half + 1]};
                dot[mu][nu] = mmac_bf16_inline(a01, b01, dot[mu][nu]);
            }
        }
    }
    asm volatile("s_setprio 0" ::: "memory");
}

// Paired epilogue: expose eight independent activation instructions before
// consuming either packet in the weighted sum. The two FP32 lanes share W.
__device__ __forceinline__ void accum_relu_paired(
    floatx4 (&sum)[2][2], const floatx4 (&dot)[2][2], float w0, float w1) {
    const float weights[2] = {w0, w1};
#pragma unroll
    for (int mu = 0; mu < 2; ++mu) {
        const detail::floatx2 weight = {weights[mu], weights[mu]};
#pragma unroll
        for (int nu = 0; nu < 2; nu += 2) {
            floatx4 activated0, activated1;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                activated0[j] = detail::relu0_f32(dot[mu][nu][j]);
                activated1[j] = detail::relu0_f32(dot[mu][nu + 1][j]);
            }
            floatx4 s0 = sum[mu][nu];
            floatx4 s1 = sum[mu][nu + 1];
            s0.xy = activated0.xy * weight + s0.xy;
            s0.zw = activated0.zw * weight + s0.zw;
            s1.xy = activated1.xy * weight + s1.xy;
            s1.zw = activated1.zw * weight + s1.zw;
            sum[mu][nu] = s0;
            sum[mu][nu + 1] = s1;
        }
    }
}

// One head of the Q tile via DirectToLDS in the even-wrap layout, with every
// head-independent part computed once: the
// buffer resource, per-lane row/column offsets and the wave-uniform M0 LDS
// targets. Lane L fills the natural 16B chunk L%8 of its panel row.
// The head offset goes into soffset; rows past the M tail keep
// voffset -1, which stays out of bounds for every head, as in
// issue_w_head_soffset.
struct QHeadIssuer {
    using Traits = wrap::Traits<bf16_t, Tile32x128::M, Tile32x128::K,
                                Tile32x128::PanelK, Tile32x128::Waves>;
    static_assert(Traits::kAccessCnt == 1, "one DirectToLDS access per wave and panel");
    static constexpr int Panels = Tile32x128::K / Tile32x128::PanelK;
    uint32x4_t rsrc;
    int voff[Panels];
    int m0[2][Panels];  // [stage][panel]

    template <bool RowGuard>
    __device__ __forceinline__ void init(
        const bf16_t* q_tile, int stride_q, int valid_rows,
        bf16_t (&q_lds)[2][Panels][Tile32x128::M * Tile32x128::PanelK]) {
        // With one access per wave, the issue index is the wave index.
        const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x / 64);
        const int lane = threadIdx.x % 64;
        const int wrap_id = wave % Traits::kNumWraps;
        const int row = (wave / Traits::kNumWraps) * Traits::kMBlock + wrap_id + (lane / 8) * 4;
        rsrc = detail::make_buffer_rsrc(q_tile);
#pragma unroll
        for (int panel = 0; panel < Panels; ++panel) {
            const int col = (lane % 8) * Traits::kElemsPerAccess +
                            panel * Tile32x128::PanelK;
            voff[panel] = RowGuard && row >= valid_rows
                              ? -1 : (row * stride_q + col) * Traits::kElemBytes;
#pragma unroll
            for (int stage = 0; stage < 2; ++stage)
                m0[stage][panel] = __builtin_amdgcn_readfirstlane(
                    static_cast<int>(reinterpret_cast<uintptr_t>(q_lds[stage][panel])) +
                    wave * Traits::kElemsPerWarpAccess * Traits::kElemBytes +
                    ((wrap_id * 2) << 16));
        }
    }

    __device__ __forceinline__ void issue(int stage, int head) const {
        const int head_offset = head * Tile32x128::K * Traits::kElemBytes;
#pragma unroll
        for (int panel = 0; panel < Panels; ++panel)
            asm volatile(
                "s_mov_b32 m0, %1\n\t"
                "buffer_load_dwordx4 %0, %2, %3 offen offset:0 lds"
                :: "v"(voff[panel]), "s"(m0[stage][panel]), "s"(rsrc), "s"(head_offset)
                : "memory");
    }
};

template <bool MTail, bool NTail>
__global__ __launch_bounds__(256, 1) void bf16_fp4_persistent128_q16_kernel(
    const bf16_t* __restrict__ q, const uint8_t* __restrict__ k_payload,
    const int32_t* __restrict__ k_scale, const float* __restrict__ weights,
    const int32_t* __restrict__ ks, const int32_t* __restrict__ ke,
    float* __restrict__ out, int num_q_tokens, int num_k_tokens,
    int num_heads, int out_width, int64_t out_stride, int q_splits) {
#if defined(__gfx936__) || defined(__gfx938__)
    constexpr int BM = Tile32x128::M;
    constexpr int BN = Tile32x128::N;
    constexpr int BK = Tile32x128::K;
    constexpr int WK = Tile32x128::PanelK;
    constexpr int Waves = Tile32x128::Waves;
    constexpr int MTiles = Tile32x128::MTilesPerWave;
    constexpr int NTiles = Tile32x128::NTilesPerWave;

    // K staging ends before Q staging starts: both K halves are already in
    // b_reg, and the final K-read wait/barrier protects this LDS handoff.
    // Overlay the 16 KiB K panels with the 16 KiB double-buffered Q stages.
    // The two Q stages remain disjoint for next-head DirectToLDS prefetch.
    union alignas(1024) SharedLds {
        bf16_t k[2][Tile32x128::KHalfN * WK];
        bf16_t q[2][2][BM * WK];
    };
    static_assert(sizeof(SharedLds) == 2 * Tile32x128::KHalfN * WK * sizeof(bf16_t));
    __shared__ SharedLds shared_lds;
    auto& k_lds = shared_lds.k;
    auto& q_lds = shared_lds.q;
    const int k_tiles = (num_k_tokens + BN - 1) / BN;
    const int tile_n = (blockIdx.x % k_tiles) * BN;
    const int q_shard = blockIdx.x / k_tiles;
    const int wave = threadIdx.x / 64;
    const int lane = threadIdx.x % 64;
    const int n_block = wave * 16;

    uint32x4_t b_reg[(BK / 32) * NTiles];
    const uint32x4_t k_rsrc = detail::make_buffer_rsrc(k_payload);
    const detail::PackC4Plan pack_plan = detail::precompute_pack_c_contig4(lane);

    // Retain all decoded K fragments in VGPRs across the assigned Q tiles.
    bool k_ready = false;
    // Each wave checks the same 32 row predicates, so skip/load decisions
    // agree across the CTA. Keep EXEC complete whenever a WG barrier runs.
    for (int tile_m = q_shard * BM; tile_m < num_q_tokens; tile_m += q_splits * BM) {
        // Every wave votes on the same 32 Q rows before staging this K tile.
        const int probe_row = tile_m + (lane & 31);
        const bool overlap = probe_row < num_q_tokens &&
            tile_n < ke[probe_row] && tile_n + BN > ks[probe_row];
        if (__ballot(overlap) == 0) continue;

        // Do not decode K for CTAs whose assigned Q tiles are all masked.
        if (!k_ready) {
#pragma unroll
            for (int half = 0; half < BN / Tile32x128::KHalfN; ++half) {
                stage_k_half_tile<NTail>(k_lds, k_scale,
                                         tile_n + half * Tile32x128::KHalfN,
                                         num_k_tokens, k_rsrc);
                // Match ds_read_q_step and the legacy K32 partial sums.
#pragma unroll
                for (int t = 0; t < BK / 32; ++t) {
                    const int panel = t >> 1;
#pragma unroll
                    for (int nu = 0; nu < NTiles / 2; ++nu) {
                        const int row = n_block + nu * 16 + (lane & 15);
                        const int col = (t & 1) * 32 + (lane >> 4) * 8;
                        const int lds_index = k_lds_elem_index(row, col, panel);
                        b_reg[t * NTiles + half * (NTiles / 2) + nu] =
                            *reinterpret_cast<const uint32x4_t*>(k_lds[panel] + lds_index);
                    }
                }
                asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
            }

            k_ready = true;
        }
        const int w_addr0 = (lane & 15) * 4;
        const int w_addr1 = ((lane & 15) + 16) * 4;
        floatx4 zero_c = {0.f, 0.f, 0.f, 0.f};
        // Keep one physical zero quartet live across all heads.
        asm volatile("" : "+v"(zero_c));

        const int valid_m = MTail ? min(BM, num_q_tokens - tile_m) : BM;

        floatx4 c_out[MTiles][NTiles];
#pragma unroll
        for (int mu = 0; mu < MTiles; ++mu)
#pragma unroll
            for (int nu = 0; nu < NTiles; ++nu)
                c_out[mu][nu] = {0.f, 0.f, 0.f, 0.f};

        const uint32x4_t w_rsrc = detail::make_buffer_rsrc(
            weights + static_cast<size_t>(tile_m) * num_heads);
        const int w_row_offset = detail::weight_voff_lane<BM, MTail>(
            lane, num_heads, 0, valid_m);
        // Prime head 0 before the loop. After each head's weight is unpacked,
        // issue the next head's Q and W before the current head's MMAC. The LDS
        // stages are disjoint; wait for current Q reads and pending VMEM writes
        // before the barrier that makes the next stage visible to every wave.
        QHeadIssuer q_issuer;
        q_issuer.init<MTail>(q + static_cast<size_t>(tile_m) * num_heads * BK,
                             num_heads * BK, valid_m, q_lds);
        q_issuer.issue(0, 0);
        float w_raw;
        issue_w_head_soffset(w_raw, w_rsrc, w_row_offset, 0);
        detail::wait_vmcnt0_dep(w_raw);
        asm volatile("s_barrier" ::: "memory");

        // Each head's epilogue is deferred into the next head's MMACs. The
        // first deferred epilogue adds relu(0)*0 = +0 to the +0-initialized
        // sums, which leaves them bitwise unchanged; heads still accumulate in
        // ascending order. Reuse one deferred accumulator set to limit
        // register liveness; actual allocation depends on the compiler.
        floatx4 c_prev[MTiles][NTiles];
#pragma unroll
        for (int mu = 0; mu < MTiles; ++mu)
#pragma unroll
            for (int nu = 0; nu < NTiles; ++nu)
                c_prev[mu][nu] = {0.f, 0.f, 0.f, 0.f};
        float w_prev0 = 0.f, w_prev1 = 0.f;

        // Q remains BF16 throughout the head loop and MMAC schedule.
        auto compute_head = [&](auto prefetch_tag, int head, int stage) {
            constexpr bool prefetch = decltype(prefetch_tag)::value;
            float w0, w1;
            // Independent gathers for the two M16 rows.
            w0 = __int_as_float(__builtin_amdgcn_ds_bpermute(
                w_addr0, __float_as_int(w_raw)));
            w1 = __int_as_float(__builtin_amdgcn_ds_bpermute(
                w_addr1, __float_as_int(w_raw)));
            // Issue current-head DS reads before preparing the next head.
            uint32x4_t first_a[2];
#pragma unroll
            for (int mu = 0; mu < 2; ++mu)
                first_a[mu] = ds_read_q_step(q_lds[stage], mu, 0);
            __builtin_amdgcn_sched_barrier(0);
            float next_w_raw;
            if constexpr (prefetch) {
                q_issuer.issue(stage ^ 1, head + 1);
                issue_w_head_soffset(next_w_raw, w_rsrc, w_row_offset, head + 1);
            }
            floatx4 c_head[MTiles][NTiles];
            bf16_mmac_head_interleaved(q_lds[stage], b_reg, c_head, zero_c, first_a,
                                       [&] { accum_relu_paired(c_out, c_prev, w_prev0, w_prev1); });
#pragma unroll
            for (int mu = 0; mu < MTiles; ++mu)
#pragma unroll
                for (int nu = 0; nu < NTiles; ++nu)
                    c_prev[mu][nu] = c_head[mu][nu];
            w_prev0 = w0;
            w_prev1 = w1;
            if constexpr (prefetch) {
                asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
                detail::wait_vmcnt0_dep(next_w_raw);
                asm volatile("s_barrier" ::: "memory");
                w_raw = next_w_raw;
            }
        };
        int head = 0;
        for (; head + 2 < num_heads; head += 2) {
            compute_head(std::true_type{}, head, 0);
            compute_head(std::true_type{}, head + 1, 1);
        }
        if (head + 1 < num_heads)
            compute_head(std::true_type{}, head, 0);
        compute_head(std::false_type{}, num_heads - 1, (num_heads - 1) & 1);
        accum_relu_paired(c_out, c_prev, w_prev0, w_prev1);

        // Local output columns share absolute K staging across all Q rows.
        // Only valid window values are written; the remaining cells are unspecified.
#pragma unroll
        for (int mu = 0; mu < MTiles; ++mu) {
            const int row = tile_m + mu * 16 + (lane % 16);
            if (row >= num_q_tokens) continue;
            const int start = ks[row];
            const int end = ke[row];
#pragma unroll
            for (int nu = 0; nu < NTiles; ++nu) {
                const floatx4 scores = detail::pack_c_contig4(c_out[mu][nu], pack_plan);
                const int abs_col = tile_n + (nu / (NTiles / 2)) * Tile32x128::KHalfN +
                                    n_block + (nu % (NTiles / 2)) * 16 + (lane / 16) * 4;
                const int local_col = abs_col - start;
                if (abs_col >= start && abs_col + 3 < end && local_col + 3 < out_width &&
                    (local_col & 3) == 0) {
                    *reinterpret_cast<floatx4*>(out + static_cast<size_t>(row) * out_stride +
                                                 local_col) = scores;
                } else {
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const int col = abs_col + j;
                        const int local = col - start;
                        if (col >= start && col < end && local >= 0 && local < out_width)
                            out[static_cast<size_t>(row) * out_stride + local] = scores[j];
                    }
                }
            }
        }
        // The next Q tile can overwrite stage 0, regardless of
        // the last head's parity. Finish every wave's Q/epilogue DS reads.
        asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
    }
#else
    // Even-wrap dwordx4 direct-to-LDS is also architecture-specific.
    // The host rejects unsupported devices; do not emit those instructions
    // into unsupported gfx928 (or older) code objects.
    __builtin_trap();
#endif
}

}  // namespace deepgemm::mqa::bf16_fp4
