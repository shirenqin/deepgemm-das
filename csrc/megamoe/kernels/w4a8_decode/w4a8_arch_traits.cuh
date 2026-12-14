#pragma once

#include <type_traits>
#include "../params.h"
#include "../buffer_layout.cuh"
#include "core/mega_moe_contract.h"

namespace deep_gemm::mega {

using W4a8DecodeContract = QuantContract<
    DType::INT8, DType::UINT4_PACKED, WeightLayout::INT4_PAIR32_GUPAIR_FAST3,
    ScaleMode::CHANNELWISE_FP32_DIV16_L1_GUPAIR_Q256, BufferLayout::W4A8_DECODE_PHASED>;

template <uint32_t BM, uint32_t L1BN, uint32_t L2BN, uint32_t Waves, uint32_t CTAs>
struct W4a8DecodeTileSpec : BaseGemmTileSpec<BM, 128, L1BN, L2BN, Waves, 2, CTAs> {
    static constexpr KernelDescriptor kDesc{
        ExecSchedule::W4A8_DECODE_PHASED, BM, 128, L1BN, L2BN,
        Waves, Waves, Waves, 2, 2, CTAs, 0, 256, L1TailMode::STANDARD, kTraitNone};
    static constexpr uint64_t kSpecHash = hash_kernel_descriptor(kDesc);
};

namespace w4a8_decode {

constexpr uint32_t kMaxRanks = 8;
constexpr uint32_t kMaxExpertsPerRank = 128;
constexpr int kStepK = 128;
using I32x2 = int32_t __attribute__((ext_vector_type(2)));
using I32x4 = int32_t __attribute__((ext_vector_type(4)));
using U32x4 = uint32_t __attribute__((ext_vector_type(4)));
using F32x4 = float __attribute__((ext_vector_type(4)));
// A compiler vector keeps the peer epilogue a single 16B store on both arches.
using Bf16x8 = uint16_t __attribute__((ext_vector_type(8)));

// Reuse standard dispatch/IPC slices, with an independent decode tail.
// All tiles share this allocation so changing tactics never changes offsets.
struct DecodeSlices : hcu::BufferSlices {
    float* l1_swiglu_staging;
    uint32_t* q256_arrival;
    uint32_t* l2_group_ready_mask;
    uint32_t* l2_ready_ring;
    uint32_t* l2_ready_tail;
    uint32_t* l2_avail_tiles;
    uint32_t* l2_claim_cursor;
    uint32_t* l1_ticket;
    uint32_t* pdl_preproc_done;
    uint32_t* pdl_phase2_ready;
    uint32_t* pdl_stage_a_done;
    uint32_t* pdl_stage_b_done;
    uint64_t local_bytes;

    __host__ __device__ DecodeSlices(
        uint8_t* ipc, uint8_t* local, uint32_t ranks, uint32_t experts,
        uint32_t capacity, uint32_t topk, uint32_t hidden, uint32_t ih, uint32_t cus)
        : hcu::BufferSlices(hcu::slice_sym_buffers(
              ipc, local, ranks, experts, capacity, topk, hidden, ih, cus, false, false)) {
        const uint32_t pool = hcu::get_num_max_pool_tokens(ranks, capacity, topk, experts / ranks);
        const uint32_t max_m_blocks = pool / 16;  // conservative for every BM >= 16
        const uint32_t groups = ih / 256;
        uint64_t offset = hcu::get_local_buffer_total_bytes(
            ranks, experts, capacity, topk, hidden, ih, cus, false, false);
        const auto route_bytes = hcu::get_decode_route_bytes(ranks, capacity, topk, true);
        decode_route_buffer = hcu::Buffer(hcu::DataLayout(route_bytes, false), 1, 1, local + offset);
        offset += route_bytes;
        l1_swiglu_staging = reinterpret_cast<float*>(local + offset);
        offset += static_cast<uint64_t>(pool) * ih * sizeof(float);
        q256_arrival = reinterpret_cast<uint32_t*>(local + offset);
        offset += static_cast<uint64_t>(max_m_blocks) * groups * sizeof(uint32_t);
        l2_group_ready_mask = reinterpret_cast<uint32_t*>(local + offset);
        offset += static_cast<uint64_t>(max_m_blocks) * sizeof(uint32_t);
        l2_ready_ring = reinterpret_cast<uint32_t*>(local + offset);
        offset += static_cast<uint64_t>(max_m_blocks) * sizeof(uint32_t);
        offset = hcu::align_u64(offset, 128);
        l1_ticket = reinterpret_cast<uint32_t*>(local + offset);
        l2_ready_tail = reinterpret_cast<uint32_t*>(local + offset + 128);
        l2_avail_tiles = reinterpret_cast<uint32_t*>(local + offset + 256);
        l2_claim_cursor = reinterpret_cast<uint32_t*>(local + offset + 384);
        pdl_preproc_done = reinterpret_cast<uint32_t*>(local + offset + 512);
        pdl_phase2_ready = reinterpret_cast<uint32_t*>(local + offset + 640);
        pdl_stage_a_done = reinterpret_cast<uint32_t*>(local + offset + 768);
        pdl_stage_b_done = reinterpret_cast<uint32_t*>(local + offset + 896);
        local_bytes = offset + 1024;
        // Base allocation reserves Q128 scales. Decode packs Q256 with its
        // own row stride; no state aliases the unused half.
        l2_sf_buffer = hcu::Buffer(hcu::DataLayout(groups * sizeof(float), false),
                                   1, pool, l2_sf_buffer.base);
    }
};

#if defined(__gfx936__) || defined(__gfx938__)
__device__ __forceinline__ I32x2 unpack_int4x8_fast3(uint32_t packed) {
    return I32x2{static_cast<int32_t>(packed & 0xf0f0f0f0u),
                 static_cast<int32_t>((packed << 4) & 0xf0f0f0f0u)};
}

__device__ __forceinline__ I32x4 mmac(I32x2 a, I32x2 b, I32x4 c) {
#ifdef __HIP_DEVICE_COMPILE__
    return __builtin_hcu_mmac_i32_16x16x32_i8(a, b, c);
#else
    return c;
#endif
}

__device__ __forceinline__ void wait_global() {
    __builtin_amdgcn_sched_barrier(0);
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    __builtin_amdgcn_sched_barrier(0);
}

__device__ __forceinline__ void invalidate_l1() {
#ifdef __HIP_DEVICE_COMPILE__
    __builtin_hcu_buffer_wbinvl1_vol();
#endif
}

__device__ __forceinline__ void tile_barrier() {
    __builtin_amdgcn_sched_barrier(0);
    __syncthreads();
    __builtin_amdgcn_sched_barrier(0);
}

__device__ __forceinline__ U32x4 make_buffer_resource(const void* base, uint32_t bytes) {
    const uint64_t address = reinterpret_cast<uint64_t>(base);
    return U32x4{
        static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<uint32_t>(address))),
        static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<uint32_t>(address >> 32))),
        static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(bytes)), 0x00020000u};
}

__device__ __forceinline__ uint16_t bf16_bits(float value) {
    const uint32_t bits = __float_as_uint(value);
    // RTNE, preserving NaNs with payloads too small to survive the shift.
    const uint32_t rounded = (bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16;
    const uint32_t nan = (bits & 0x7fffffffu) > 0x7f800000u;
    return static_cast<uint16_t>(nan ? ((bits >> 16) | 0x40u) : rounded);
}

__device__ __forceinline__ uint32_t pack_bf16(float a, float b) {
#if defined(__gfx938__) && defined(__HIP_DEVICE_COMPILE__)
    return __builtin_bit_cast(uint32_t, __builtin_hcu_cvt_pk_bf16_f32(a, b, false));
#else
    return static_cast<uint32_t>(bf16_bits(a)) | (static_cast<uint32_t>(bf16_bits(b)) << 16);
#endif
}

__device__ __forceinline__ float from_bf16(uint16_t value) {
    return __uint_as_float(static_cast<uint32_t>(value) << 16);
}

#pragma float_control(precise, on, push)
__device__ __forceinline__ int8_t quantize(float value, float scale) {
    return static_cast<int8_t>(fminf(fmaxf(nearbyintf(value / scale), -127.0f), 127.0f));
}

__device__ __forceinline__ float swiglu(float gate, float up, float clamp) {
    gate = fminf(gate, clamp);
    up = fminf(fmaxf(up, -clamp), clamp);
    return gate / (1.0f + expf(-gate)) * up;
}
#pragma float_control(pop)

__device__ __forceinline__ uint32_t pack_i8x4(const F32x4& values, float scale) {
    uint32_t word = 0;
    #pragma unroll
    for (int j = 0; j < 4; ++j)
        word |= static_cast<uint32_t>(static_cast<uint8_t>(quantize(values[j], scale))) << (8 * j);
    return word;
}
#endif

}  // namespace w4a8_decode
}  // namespace deep_gemm::mega
