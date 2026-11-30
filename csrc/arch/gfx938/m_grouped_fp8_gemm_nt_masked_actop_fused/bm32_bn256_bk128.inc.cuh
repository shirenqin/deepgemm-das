#include "activation.inc.cuh"
// pair32_v2 layout: matrix_load A to LDS, ds_read_matrix_trans_format A fragments.
// Standalone GEMM split from bm32_bn256_bk128_swiglu.inc.cuh.
// Output: BF16 [E,M,N], consecutive columns. K%128=0, N%256=0, K>0.
// 由 gfx936_gfx938_shared/m_grouped_int8_gemm_nt_masked_pair32/bm128_bn256_bk64.inc.cuh
// 直接移植为 fp8 版本: 累加器 int32 -> float32, int8 mmac 换 fp8 mmac。
// 权重打包格式不变 ([E, K/64, N/32, 2, 4, 16, 16], K 粒度 64);

#include <torch/extension.h>

#include <ATen/hip/HIPContext.h>
#include <ATen/hip/impl/HIPGuardImplMasqueradingAsCUDA.h>
#include <hip/hip_bf16.h>
#include <hip/hip_runtime.h>
#include <c10/core/DeviceGuard.h>

#include <cstdint>
#include <cstdlib>
#include <string>
#include <type_traits>

// Scalar B loader recovered from deepgemm commit 4d6b11d.


namespace gfx938::actop_fused_bm32_detail {

template <typename Packet, typename Resource>
__device__ __forceinline__ void load_pair32_b_stripes(
    Packet& packet, const Resource& resource, int first_stripe, int half_stride, int lane_id) {
    constexpr int pair_bytes = 4 * 16 * 16;
    const int lane_offset = lane_id * 16;
    #pragma unroll
    for (int half = 0; half < 2; ++half) {
        const int stripe = first_stripe + half * half_stride;
        asm volatile("buffer_load_dwordx4 %0, %1, %2, %3 offen offset:0\n"
                     : "=v"(packet.fragment[half * 2].words)
                     : "v"(lane_offset), "s"(resource), "s"(stripe) : "memory");
        asm volatile("buffer_load_dwordx4 %0, %1, %2, %3 offen offset:%c4\n"
                     : "=v"(packet.fragment[half * 2 + 1].words)
                     : "v"(lane_offset), "s"(resource), "s"(stripe), "n"(pair_bytes) : "memory");
    }
}

template <typename Packet, typename Resource>
__device__ __forceinline__ void load_pair32_b_scalar(
    Packet& packet, const Resource& resource, int stage_id, int size_n,
    int consumer_id, int col_base, int lane_id) {
    // Each K64 stripe and N32 band is common to all lanes.
    constexpr int n32_bytes = 2 * 4 * 16 * 16;
    const int n32_count = size_n / 32;
    const int n32_band = col_base / 32 + consumer_id;
    const int first = (stage_id * 2 * n32_count + n32_band) * n32_bytes;
    load_pair32_b_stripes(packet, resource, first, n32_count * n32_bytes, lane_id);
}

}  // namespace gfx938::actop_fused_bm32_detail


namespace gfx938::actop_fused_bm32 {

using int8x8 = int8_t __attribute__((ext_vector_type(8)));
using int32x4 = int32_t __attribute__((ext_vector_type(4)));
using uint32x4 = uint32_t __attribute__((ext_vector_type(4)));
using floatx4 = float __attribute__((ext_vector_type(4)));
using bf16x8 = uint16_t __attribute__((ext_vector_type(8)));

constexpr int kBlockM = 32;
constexpr int kOverlapBatchM = 64;
static_assert(kOverlapBatchM == 2 * kBlockM);
constexpr int kBlockN = 256;
constexpr int kBlockK = 128;
constexpr int kConsumerWaves = kBlockN / 32;
constexpr int kALoaderWaves = 1;
constexpr int kWaveSize = 64;
constexpr int kThreads = kConsumerWaves * kWaveSize;
constexpr int kProducerRows = kBlockM / kALoaderWaves;
constexpr int kMSubtiles = kBlockM / 16;
constexpr int kAStageBytes = kBlockM * kBlockK;
constexpr int kASlabBytes = kProducerRows * kBlockK;
constexpr int kActivationStages = 2;
constexpr int kScaleOffset = kActivationStages * kAStageBytes;
constexpr int kSharedBytes = kScaleOffset + (kBlockM + kBlockN) * sizeof(float);

static_assert(kALoaderWaves <= kConsumerWaves);
static_assert(kSharedBytes <= 65536);
static_assert((kBlockM + kBlockN) * sizeof(float) <= kAStageBytes);

union Fp8Fragment {
    int8x8 i8[2];
    int32x4 words;
};

struct BPacket {
    Fp8Fragment fragment[4];
};

struct Params {
    const int8_t* inputs;
    const int8_t* weights;
    const float* a_scale;
    const float* b_scale;
    const int32_t* masked_m;
    uint16_t* output;
    int experts;
    int size_m;
    int size_k;
    int size_n;
    int32_t* signal;
    int signal_batches_per_expert;
    bool enable_overlap;
    actop::Params activation;
};

__device__ __forceinline__ void block_barrier() {
    __builtin_amdgcn_sched_barrier(0);
    asm volatile("s_barrier\n" ::: "memory");
    __builtin_amdgcn_sched_barrier(0);
}

__device__ __forceinline__ void wait_global() {
    __builtin_amdgcn_sched_barrier(0);
    asm volatile("s_waitcnt vmcnt(0)\n" ::: "memory");
    __builtin_amdgcn_sched_barrier(0);
}

__device__ __forceinline__ void wait_lds() {
    __builtin_amdgcn_sched_barrier(0);
    asm volatile("s_waitcnt lgkmcnt(0)\n" ::: "memory");
    __builtin_amdgcn_sched_barrier(0);
}

template <int Pending>
__device__ __forceinline__ void wait_lds_pending() {
    __builtin_amdgcn_sched_barrier(0);
    asm volatile("s_waitcnt lgkmcnt(%0)\n" :: "n"(Pending) : "memory");
    __builtin_amdgcn_sched_barrier(0);
}

__device__ __forceinline__ uint32x4 buffer_resource(const void* pointer,
                                                    uint32_t size_bytes) {
    const uint64_t address = reinterpret_cast<uint64_t>(pointer);
    return uint32x4{static_cast<uint32_t>(address),
                    static_cast<uint32_t>(address >> 32),
                    size_bytes, 0x00020000u};
}

__device__ __forceinline__ floatx4 mmac_fp8_16x16x32(
    const int8x8& a, const int8x8& b, floatx4 acc) {
#if defined(__gfx938__)
    return __builtin_hcu_mmac_f32_16x16x32_fp8_fp8_lit_lts(a, b, acc, 0, 0);
#elif defined(__gfx92a__)
    return __builtin_hcu_mmac_f32_16x16x32_fp8_fp8(a, b, acc);
#else
    return acc;
#endif
}

__device__ __forceinline__ void load_a_stage(
    int8_t* shared, const uint32x4& resource, int producer_id,
    int stage_id, int valid_rows) {
    const int stage_offset = (stage_id & 1) * kAStageBytes;
    const int row = producer_id * kProducerRows;
    if (row >= valid_rows) return;
    const uint32_t lds_base = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(shared))
        + stage_offset + row * kBlockK;
    // nm_filter counts invalid trailing rows in each 16-row load.
    // Preserve cache_swizzle_enable and every other descriptor field.
    uint32x4 filtered_resource = resource;
    const uint32_t descriptor_flags = resource[3] & ~0x0000ff00u;
    const uint32_t nm_filter0 = static_cast<uint32_t>(max(0, min(16, row + 16 - valid_rows)));
    filtered_resource[3] = descriptor_flags | (nm_filter0 << 8);
    const uint32_t soffset0 = lds_base | 0x80000000u;
    asm volatile("matrix_load_128x16_b8 %0, %1, moffset:0 t lds\n"
                 :: "s"(filtered_resource), "s"(soffset0) : "memory");
    if (row + 16 < valid_rows) {
        const uint32_t nm_filter1 = static_cast<uint32_t>(max(0, min(16, row + 32 - valid_rows)));
        filtered_resource[3] = descriptor_flags | (nm_filter1 << 8);
        const uint32_t soffset1 = (lds_base + 16 * kBlockK) | 0x80000000u;
        asm volatile("matrix_load_128x16_b8 %0, %1, moffset:16 t lds\n"
                     :: "s"(filtered_resource), "s"(soffset1) : "memory");
    }
}

// template <int StageOffset, int HalfOffset, int kActiveM, int Index = 0>
// __device__ __forceinline__ void read_a_half(uint32_t base, Fp8Fragment (&fragments)[kMSubtiles]) {
//     if constexpr (Index < kActiveM) {
//         const uint32_t address = (base + StageOffset + Index * 2048 + HalfOffset) | 0x80000000u;
//         asm volatile("s_mov_b32 m0, %1\n\t"
//                      "ds_read_matrix_trans_format %0, m0 offset:0 element:0x1 row:0x3 col:0x1 alt:0x0\n"
//                      : "=&v"(fragments[Index].words) : "s"(address) : "memory");
//         read_a_half<StageOffset, HalfOffset, kActiveM, Index + 1>(base, fragments);
//     }
// }

template <int StageOffset, int HalfOffset, int kActiveM>
__device__ __forceinline__ void read_a_half(uint32_t base, Fp8Fragment (&fragments)[kMSubtiles]) {
    static_assert(kActiveM >= 1 && kActiveM <= kMSubtiles);
    const uint32_t address = (base + StageOffset + HalfOffset) | 0x80000000u;
    if constexpr (kActiveM == 1) {
        asm volatile("s_mov_b32 m0, %1\n\t"
                     "ds_read_matrix_trans_format %0, m0 offset:0 element:0x1 row:0x3 col:0x1 alt:0x0\n\t"
                     : "=&v"(fragments[0].words)
                     : "s"(address) : "memory");
    }
    else if constexpr (kActiveM == 2) {
        asm volatile("s_mov_b32 m0, %2\n\t"
                     "ds_read_matrix_trans_format %0, m0 offset:0 element:0x1 row:0x3 col:0x1 alt:0x0\n\t"
                     "ds_read_matrix_trans_format %1, m0 offset:2048 element:0x1 row:0x3 col:0x1 alt:0x0\n\t"
                     : "=&v"(fragments[0].words), "=&v"(fragments[1].words)
                     : "s"(address) : "memory");
    }
    else if constexpr (kActiveM == 3) {
        asm volatile("s_mov_b32 m0, %3\n\t"
                     "ds_read_matrix_trans_format %0, m0 offset:0 element:0x1 row:0x3 col:0x1 alt:0x0\n\t"
                     "ds_read_matrix_trans_format %1, m0 offset:2048 element:0x1 row:0x3 col:0x1 alt:0x0\n\t"
                     "ds_read_matrix_trans_format %2, m0 offset:4096 element:0x1 row:0x3 col:0x1 alt:0x0\n\t"
                     : "=&v"(fragments[0].words), "=&v"(fragments[1].words), "=&v"(fragments[2].words)
                     : "s"(address) : "memory");
    }
    else if constexpr (kActiveM == 4) {
        asm volatile("s_mov_b32 m0, %4\n\t"
                     "ds_read_matrix_trans_format %0, m0 offset:0 element:0x1 row:0x3 col:0x1 alt:0x0\n\t"
                     "ds_read_matrix_trans_format %1, m0 offset:2048 element:0x1 row:0x3 col:0x1 alt:0x0\n\t"
                     "ds_read_matrix_trans_format %2, m0 offset:4096 element:0x1 row:0x3 col:0x1 alt:0x0\n\t"
                     "ds_read_matrix_trans_format %3, m0 offset:6144 element:0x1 row:0x3 col:0x1 alt:0x0\n\t"
                     : "=&v"(fragments[0].words), "=&v"(fragments[1].words), "=&v"(fragments[2].words), "=&v"(fragments[3].words)
                     : "s"(address) : "memory");
    }
    else if constexpr (kActiveM == 5) {
        asm volatile("s_mov_b32 m0, %5\n\t"
                     "ds_read_matrix_trans_format %0, m0 offset:0 element:0x1 row:0x3 col:0x1 alt:0x0\n\t"
                     "ds_read_matrix_trans_format %1, m0 offset:2048 element:0x1 row:0x3 col:0x1 alt:0x0\n\t"
                     "ds_read_matrix_trans_format %2, m0 offset:4096 element:0x1 row:0x3 col:0x1 alt:0x0\n\t"
                     "ds_read_matrix_trans_format %3, m0 offset:6144 element:0x1 row:0x3 col:0x1 alt:0x0\n\t"
                     "ds_read_matrix_trans_format %4, m0 offset:8192 element:0x1 row:0x3 col:0x1 alt:0x0\n\t"
                     : "=&v"(fragments[0].words), "=&v"(fragments[1].words), "=&v"(fragments[2].words), "=&v"(fragments[3].words), "=&v"(fragments[4].words)
                     : "s"(address) : "memory");
    }
    else if constexpr (kActiveM == 6) {
        asm volatile("s_mov_b32 m0, %6\n\t"
                     "ds_read_matrix_trans_format %0, m0 offset:0 element:0x1 row:0x3 col:0x1 alt:0x0\n\t"
                     "ds_read_matrix_trans_format %1, m0 offset:2048 element:0x1 row:0x3 col:0x1 alt:0x0\n\t"
                     "ds_read_matrix_trans_format %2, m0 offset:4096 element:0x1 row:0x3 col:0x1 alt:0x0\n\t"
                     "ds_read_matrix_trans_format %3, m0 offset:6144 element:0x1 row:0x3 col:0x1 alt:0x0\n\t"
                     "ds_read_matrix_trans_format %4, m0 offset:8192 element:0x1 row:0x3 col:0x1 alt:0x0\n\t"
                     "ds_read_matrix_trans_format %5, m0 offset:10240 element:0x1 row:0x3 col:0x1 alt:0x0\n\t"
                     : "=&v"(fragments[0].words), "=&v"(fragments[1].words), "=&v"(fragments[2].words), "=&v"(fragments[3].words), "=&v"(fragments[4].words), "=&v"(fragments[5].words)
                     : "s"(address) : "memory");
    }
    else if constexpr (kActiveM == 7) {
        asm volatile("s_mov_b32 m0, %7\n\t"
                     "ds_read_matrix_trans_format %0, m0 offset:0 element:0x1 row:0x3 col:0x1 alt:0x0\n\t"
                     "ds_read_matrix_trans_format %1, m0 offset:2048 element:0x1 row:0x3 col:0x1 alt:0x0\n\t"
                     "ds_read_matrix_trans_format %2, m0 offset:4096 element:0x1 row:0x3 col:0x1 alt:0x0\n\t"
                     "ds_read_matrix_trans_format %3, m0 offset:6144 element:0x1 row:0x3 col:0x1 alt:0x0\n\t"
                     "ds_read_matrix_trans_format %4, m0 offset:8192 element:0x1 row:0x3 col:0x1 alt:0x0\n\t"
                     "ds_read_matrix_trans_format %5, m0 offset:10240 element:0x1 row:0x3 col:0x1 alt:0x0\n\t"
                     "ds_read_matrix_trans_format %6, m0 offset:12288 element:0x1 row:0x3 col:0x1 alt:0x0\n\t"
                     : "=&v"(fragments[0].words), "=&v"(fragments[1].words), "=&v"(fragments[2].words), "=&v"(fragments[3].words), "=&v"(fragments[4].words), "=&v"(fragments[5].words), "=&v"(fragments[6].words)
                     : "s"(address) : "memory");
    }
    else if constexpr (kActiveM == 8) {
        asm volatile("s_mov_b32 m0, %8\n\t"
                     "ds_read_matrix_trans_format %0, m0 offset:0 element:0x1 row:0x3 col:0x1 alt:0x0\n\t"
                     "ds_read_matrix_trans_format %1, m0 offset:2048 element:0x1 row:0x3 col:0x1 alt:0x0\n\t"
                     "ds_read_matrix_trans_format %2, m0 offset:4096 element:0x1 row:0x3 col:0x1 alt:0x0\n\t"
                     "ds_read_matrix_trans_format %3, m0 offset:6144 element:0x1 row:0x3 col:0x1 alt:0x0\n\t"
                     "ds_read_matrix_trans_format %4, m0 offset:8192 element:0x1 row:0x3 col:0x1 alt:0x0\n\t"
                     "ds_read_matrix_trans_format %5, m0 offset:10240 element:0x1 row:0x3 col:0x1 alt:0x0\n\t"
                     "ds_read_matrix_trans_format %6, m0 offset:12288 element:0x1 row:0x3 col:0x1 alt:0x0\n\t"
                     "ds_read_matrix_trans_format %7, m0 offset:14336 element:0x1 row:0x3 col:0x1 alt:0x0\n\t"
                     : "=&v"(fragments[0].words), "=&v"(fragments[1].words), "=&v"(fragments[2].words), "=&v"(fragments[3].words), "=&v"(fragments[4].words), "=&v"(fragments[5].words), "=&v"(fragments[6].words), "=&v"(fragments[7].words)
                     : "s"(address) : "memory");
    }
}

__device__ __forceinline__ void load_b_packet(
    BPacket& packet, const uint32x4& resource, int stage_id,
    int size_n, int consumer_id, int col_base, int lane_id) {
    actop_fused_bm32_detail::load_pair32_b_scalar(packet, resource, stage_id, size_n,
                                    consumer_id, col_base, lane_id);
}


template <int Begin = 0, int End = kMSubtiles>
__device__ __forceinline__ void accumulate_half(
    floatx4 (&accumulators)[kMSubtiles][2],
    const Fp8Fragment (&a_fragments)[kMSubtiles],
    const BPacket& packet, int half) {
    #pragma unroll
    for (int subtile = Begin; subtile < End; ++subtile) {
        {
            #pragma unroll
            for (int pair = 0; pair < 2; ++pair) {
                const Fp8Fragment& weight = packet.fragment[half * 2 + pair];
                accumulators[subtile][pair] = mmac_fp8_16x16x32(
                    a_fragments[subtile].i8[0], weight.i8[0],
                    accumulators[subtile][pair]);
                accumulators[subtile][pair] = mmac_fp8_16x16x32(
                    a_fragments[subtile].i8[1], weight.i8[1],
                    accumulators[subtile][pair]);
            }
        }
    }
}

__device__ __forceinline__ uint16_t bf16_bits(float value) {
    union FloatBits {
        float floating;
        uint32_t bits;
    } converted;
    converted.floating = value;
    converted.bits += 0x7fffu + ((converted.bits >> 16) & 1u);
    return static_cast<uint16_t>(converted.bits >> 16);
}

template <typename Activation>
__device__ __forceinline__ int output_column(int col_base,int tile_col,int gemm_n) {
    if constexpr (Activation::kGated)
        return col_base/2 + tile_col%128 + (tile_col/128)*(gemm_n/2);
    return col_base+tile_col;
}
__device__ __forceinline__ float from_bf16_bits(uint16_t bits) {
    return __builtin_bit_cast(float, static_cast<uint32_t>(bits)<<16);
}

template <typename Activation, int kActiveM>
__device__ __forceinline__ void consumer_body(
    const Params& params, int8_t* shared, int expert, int row_base,
    int col_base, int valid_m, int consumer_id, int lane_id) {
    const int row_in_tile = lane_id & 15;
    const int col_group = lane_id >> 4;
    const int size_k = params.size_k;
    const int size_n = params.size_n;
    const int stage_count = static_cast<uint32_t>(size_k) / kBlockK;
    const int valid_rows = min(kBlockM, valid_m - row_base);
    floatx4 accumulators[kMSubtiles][2] = {};
    constexpr int weight_packets = 3;
    BPacket b_packets[weight_packets];
    const uint32x4 weight_resource = buffer_resource(
        params.weights + static_cast<int64_t>(expert) * size_n * size_k,
        static_cast<uint32_t>(size_n * size_k));
    auto load_weights = [&](BPacket& packet, int stage) {
        const int weight_column = output_column<Activation>(col_base, consumer_id * 32, size_n);
        load_b_packet(packet, weight_resource, stage, size_n, 0, weight_column, lane_id);
    };
    Fp8Fragment a_fragments[kMSubtiles];
    const uint32_t shared_base = static_cast<uint32_t>(
        reinterpret_cast<uintptr_t>(shared));
    const int64_t a_offset =
        (static_cast<int64_t>(expert) * params.size_m + row_base) * params.size_k;
    const int8_t* a_base = params.inputs + a_offset;
    const uint64_t initial_a_address = reinterpret_cast<uint64_t>(a_base)
        + static_cast<uint64_t>(consumer_id * kProducerRows) * params.size_k;
    uint32x4 a_resource{
        static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<uint32_t>(initial_a_address))),
        static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<uint32_t>(initial_a_address >> 32))),
        static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<uint32_t>(params.size_k))), 1u << 16};
    auto load_next_a = [&](int stage) {
        if (consumer_id * kProducerRows < valid_rows) {
            load_a_stage(shared, a_resource, consumer_id, stage, valid_rows);
            // The two loads share the descriptor; advance its 64-bit base for the next K stage.
            const uint64_t next_address = (static_cast<uint64_t>(a_resource[1]) << 32 | a_resource[0]) + kBlockK;
            a_resource[0] = static_cast<uint32_t>(next_address);
            a_resource[1] = static_cast<uint32_t>(next_address >> 32);
        }
    };
    load_next_a(0);
    load_weights(b_packets[0], 0);
    if (stage_count > 1)
        load_weights(b_packets[1], 1);
    wait_global();
    block_barrier();
    auto stage_cooperative = [&](auto slot, int stage_id) {
        constexpr int Current = decltype(slot)::value;
        constexpr int activation_slot = Current % kActivationStages;
        constexpr int weight_slot = Current % weight_packets;
        if (stage_id + 1 < stage_count) {
            load_next_a(stage_id + 1);
        }
        read_a_half<activation_slot * kAStageBytes, 0, kActiveM>(shared_base, a_fragments);
        wait_lds_pending<(kActiveM > 4 ? kActiveM - 4 : 0)>();
        accumulate_half<0, (kActiveM < 4 ? kActiveM : 4)>(accumulators, a_fragments, b_packets[weight_slot], 0);
        wait_lds();
        accumulate_half<4, kActiveM>(accumulators, a_fragments, b_packets[weight_slot], 0);
        read_a_half<activation_slot * kAStageBytes, 1024, kActiveM>(shared_base, a_fragments);
        wait_lds_pending<(kActiveM > 4 ? kActiveM - 4 : 0)>();
        accumulate_half<0, (kActiveM < 4 ? kActiveM : 4)>(accumulators, a_fragments, b_packets[weight_slot], 1);
        wait_lds();
        accumulate_half<4, kActiveM>(accumulators, a_fragments, b_packets[weight_slot], 1);
        wait_global();
        // The next activation tile is ready for the workgroup barrier.
        // Issue the more distant weight load to overlap the next stage.
        if (stage_id + 2 < stage_count) {
            constexpr int future_slot = (weight_slot + 2) % weight_packets;
            load_weights(b_packets[future_slot], stage_id + 2);
        }
        block_barrier();
    };
    #pragma unroll 1
    for (int stage = 0; stage < stage_count; stage += 6) {
        stage_cooperative(std::integral_constant<int, 0>{}, stage);
        if (stage + 1 < stage_count) stage_cooperative(std::integral_constant<int, 1>{}, stage + 1);
        if (stage + 2 < stage_count) stage_cooperative(std::integral_constant<int, 2>{}, stage + 2);
        if (stage + 3 < stage_count) stage_cooperative(std::integral_constant<int, 3>{}, stage + 3);
        if (stage + 4 < stage_count) stage_cooperative(std::integral_constant<int, 4>{}, stage + 4);
        if (stage + 5 < stage_count) stage_cooperative(std::integral_constant<int, 5>{}, stage + 5);
    }
    float* scale_destination = reinterpret_cast<float*>(
        shared + kScaleOffset);
    const int consumer_thread = consumer_id * kWaveSize + lane_id;
    if (consumer_thread < kBlockM) {
        const int row = row_base + consumer_thread;
        scale_destination[consumer_thread] = row < valid_m
            ? params.a_scale[static_cast<int64_t>(expert) * params.size_m + row]
            : 0.0f;
    }
    if (consumer_thread < kBlockN) {
        scale_destination[kBlockM + consumer_thread] = params.b_scale[
            static_cast<int64_t>(expert) * size_n + output_column<Activation>(col_base, consumer_thread, size_n)];
    }
    wait_global();
    wait_lds();
    block_barrier();
    const float* scales = reinterpret_cast<const float*>(
        shared + kScaleOffset);
    const int local_col = consumer_id * 32 + col_group * 8;
    float weight_scales[8];
    #pragma unroll
    for (int column = 0; column < 8; ++column) {
        weight_scales[column] = scales[kBlockM + local_col + column];
    }
    if constexpr (Activation::kGated) {
    constexpr int half_tile = kBlockN / 2;
    const int half_col = local_col % half_tile;
    auto* up_tiles = reinterpret_cast<uint16_t*>(shared);
    bf16x8 gate_tiles[kMSubtiles]{};
    #pragma unroll
    for (int subtile = 0; subtile < kMSubtiles; ++subtile) {
        const int local_row = subtile * 16 + row_in_tile;
        if (local_row < valid_rows) {
            const float row_scale = scales[local_row];
            bf16x8 result;
            #pragma unroll
            for (int column = 0; column < 4; ++column) {
                result[column * 2] = bf16_bits(
                    accumulators[subtile][0][column] *
                    row_scale * weight_scales[column * 2]);
                result[column * 2 + 1] = bf16_bits(
                    accumulators[subtile][1][column] *
                    row_scale * weight_scales[column * 2 + 1]);
            }
            if (local_col < half_tile) {
                gate_tiles[subtile] = result;
            } else {
                *reinterpret_cast<bf16x8*>(up_tiles + local_row * half_tile + half_col) = result;
            }
        }
    }
    wait_lds();
    block_barrier();
    if (local_col < half_tile) {
        #pragma unroll
        for (int subtile = 0; subtile < kMSubtiles; ++subtile) {
            const int local_row = subtile * 16 + row_in_tile;
            if (local_row < valid_rows) {
                const auto up = *reinterpret_cast<const bf16x8*>(up_tiles + local_row * half_tile + half_col);
                bf16x8 activated;
                #pragma unroll
                for (int column = 0; column < 8; ++column) {
                    activated[column] = bf16_bits(Activation::apply(from_bf16_bits(gate_tiles[subtile][column]), from_bf16_bits(up[column]), params.activation));
                }
                const int64_t output_row = static_cast<int64_t>(expert) * params.size_m + row_base + local_row;
                const int64_t offset = output_row * (params.size_n / 2) + col_base / 2 + half_col;
                *reinterpret_cast<bf16x8*>(params.output + offset) = activated;
            }
        }
    }
    // The next persistent tile reuses these LDS addresses.
    block_barrier();
    } else {
    #pragma unroll
    for (int subtile = 0; subtile < kMSubtiles; ++subtile) {
        const int local_row = subtile * 16 + row_in_tile;
        if (local_row < valid_rows) {
            const float row_scale = scales[local_row];
            bf16x8 result;
            #pragma unroll
            for (int column = 0; column < 4; ++column) {
                result[column * 2] = bf16_bits(
                    accumulators[subtile][0][column] * row_scale * weight_scales[column * 2]);
                result[column * 2 + 1] = bf16_bits(
                    accumulators[subtile][1][column] * row_scale * weight_scales[column * 2 + 1]);
            }
            if constexpr (!Activation::kIdentity) {
                #pragma unroll
                for (int c=0;c<8;++c) result[c]=bf16_bits(Activation::apply(from_bf16_bits(result[c]),0.0f,params.activation));
            }
            const int64_t output_row = static_cast<int64_t>(expert) * params.size_m + row_base + local_row;
            const int64_t offset = output_row * size_n + col_base + local_col;
            *reinterpret_cast<bf16x8*>(params.output + offset) = result;
        }
    }

    }

}

template <typename Activation>
__device__ __forceinline__ void process_tile(
    const Params& params, int8_t* shared, int expert, int valid_m,
    int row_base, int col_base, int wave_id, int lane_id) {
    // Dispatch once per tile, keeping M16 bounds out of the K loop.
    switch ((min(kBlockM, valid_m - row_base) + 15) / 16) {
    case 1:
        consumer_body<Activation, 1>(params, shared, expert, row_base, col_base, valid_m, wave_id, lane_id);
        break;
    case 2:
        consumer_body<Activation, 2>(params, shared, expert, row_base, col_base, valid_m, wave_id, lane_id);
        break;
    }
    block_barrier();
}

template <typename Activation>
__global__ __launch_bounds__(kThreads, 1)
void w8a8_fp8_masked_bm32_bn256_expert_group(Params params) {
    extern __shared__ int8_t shared[];
    const int wave_id = __builtin_amdgcn_readfirstlane(threadIdx.x / kWaveSize);
    const int lane_id = threadIdx.x & (kWaveSize - 1);
    int task_id = blockIdx.x;
    int expert_task_begin = 0;
    const int n_tiles = static_cast<uint32_t>(params.size_n) / kBlockN;
    for (int expert = 0; expert < params.experts; ++expert) {
        int valid_m = __builtin_amdgcn_readfirstlane(params.masked_m[expert]);
        valid_m = max(0, min(valid_m, params.size_m));
        const int m_tiles = valid_m / kBlockM + (valid_m % kBlockM != 0);
        const int expert_task_end = expert_task_begin + m_tiles * n_tiles;
        while (task_id >= expert_task_begin && task_id < expert_task_end) {
            const int local_task = task_id - expert_task_begin;
            const int local_m_tile = local_task / n_tiles;
            const int row_base = local_m_tile * kBlockM;
            const int col_base = (local_task % n_tiles) * kBlockN;
            process_tile<Activation>(params, shared, expert, valid_m,
                         row_base, col_base, wave_id, lane_id);
            if (params.enable_overlap) {
                wait_global();
                block_barrier();
                if (threadIdx.x == 0) {
                    // One M64 notification combines two M32 tiles. If the final
                    // batch contains only its first tile, account for the absent
                    // second tile so every valid batch reaches the same threshold.
                    const bool missing_second = (local_m_tile % 2 == 0) &&
                        valid_m - row_base <= kBlockM;
                    atomicAdd(params.signal + expert * params.signal_batches_per_expert +
                              local_m_tile / 2, missing_second ? 2 : 1);
                }
            }
            task_id += gridDim.x;
        }
        expert_task_begin = expert_task_end;
    }
}

template <typename Activation>
void launch(torch::Tensor inputs, torch::Tensor packed_b,
            torch::Tensor a_scale, torch::Tensor b_scale,
            torch::Tensor masked_m, bool enable_overlap, torch::Tensor signal, torch::Tensor output, actop::Params activation) {
    TORCH_CHECK(inputs.is_cuda(), "inputs must be a HIP tensor");
    const c10::hip::HIPGuardMasqueradingAsCUDA guard(inputs.device());
    for (const auto& tensor : {inputs, packed_b, a_scale, b_scale, masked_m, output}) {
        TORCH_CHECK(tensor.device() == inputs.device(), "all tensors must share inputs device");
        TORCH_CHECK(tensor.is_contiguous(), "all tensors must be contiguous");
    }
    TORCH_CHECK(inputs.scalar_type() == at::kFloat8_e4m3fn &&
                    packed_b.scalar_type() == at::kFloat8_e4m3fn,
                "inputs and packed_b must be float8_e4m3fn");
    TORCH_CHECK(a_scale.scalar_type() == at::kFloat &&
                    b_scale.scalar_type() == at::kFloat, "scales must be float32");
    TORCH_CHECK(masked_m.scalar_type() == at::kInt, "masked_m must be int32");
    TORCH_CHECK(output.scalar_type() == at::kBFloat16, "output must be bfloat16");
    TORCH_CHECK(inputs.dim() == 3, "inputs must be [E,M,K]");
    TORCH_CHECK(packed_b.dim() == 7, "packed_b must be [E,K/64,N/32,2,4,16,16]");
    TORCH_CHECK(a_scale.dim() == 2 || (a_scale.dim() == 3 && a_scale.size(-1) == 1), "a_scale must be [E,M] or [E,M,1]");
    TORCH_CHECK(b_scale.dim() == 2 || (b_scale.dim() == 3 && b_scale.size(-1) == 1), "b_scale must be [E,N] or [E,N,1]");
    TORCH_CHECK(output.dim() == 3, "output must be [E,M,N]");
    TORCH_CHECK(masked_m.dim() == 1, "masked_m must be [E]");
    const int64_t experts = inputs.size(0);
    const int64_t size_m = inputs.size(1);
    const int64_t size_k = inputs.size(2);
    const int64_t size_n = output.size(2) * (Activation::kGated ? 2 : 1);
    TORCH_CHECK(size_k > 0, "K must be positive");
    TORCH_CHECK(size_m <= INT_MAX && size_n <= INT_MAX && size_k <= INT_MAX / kBlockM,
                "dimensions exceed kernel indexing limits");
    TORCH_CHECK(size_k % kBlockK == 0 && size_n % kBlockN == 0,
                "K must be divisible by ", kBlockK, " and N by ", kBlockN);
    TORCH_CHECK(size_n * size_k <= INT_MAX, "one packed expert exceeds buffer range");
    TORCH_CHECK(output.size(0) == experts && output.size(1) == size_m, "output shape mismatch");
    TORCH_CHECK(packed_b.size(0) == experts && packed_b.size(1) == size_k / 64 &&
                    packed_b.size(2) == static_cast<uint32_t>(size_n) / 32 && packed_b.size(3) == 2 &&
                    packed_b.size(4) == 4 && packed_b.size(5) == 16 &&
                    packed_b.size(6) == 16, "packed_b shape mismatch");
    TORCH_CHECK(a_scale.size(0) == experts && a_scale.size(1) == size_m &&
                    b_scale.size(0) == experts && b_scale.size(1) == size_n &&
                    masked_m.numel() == experts, "scale or mask shape mismatch");
    if (experts == 0 || size_m == 0 || size_n == 0) {
        return;
    }
    int device = 0;
    C10_HIP_CHECK(hipGetDevice(&device));
    hipDeviceProp_t properties{};
    C10_HIP_CHECK(hipGetDeviceProperties(&properties, device));
    TORCH_CHECK(std::string(properties.gcnArchName).find("gfx938") == 0,
                "this cooperative kernel is compiled for gfx938");
    int32_t* signal_ptr = nullptr;
    if (enable_overlap) {
        TORCH_CHECK(signal.is_cuda() && signal.device() == inputs.device() &&
                    signal.scalar_type() == at::kInt && signal.is_contiguous(),
                    "signal must be a contiguous device int32 tensor");
        TORCH_CHECK(signal.numel() >= experts * ((size_m + kOverlapBatchM - 1) / kOverlapBatchM),
                    "signal must have at least E * ceil(M/64) elements");
        signal_ptr = signal.data_ptr<int32_t>();
    }
    int blocks_per_cu = 4;
    const char* env = std::getenv("HCU_STEP5_DEEPGEMM_G1_BLOCKS_PER_CU");
    if (!env) env = std::getenv("W8A8_INT8_MASKED_BLOCKS_PER_CU");
    if (env) {
        const int parsed = std::atoi(env);
        if (parsed > 0) {
            blocks_per_cu = parsed;
        }
    }
    TORCH_CHECK(blocks_per_cu > 0 &&
                    blocks_per_cu <= INT_MAX / properties.multiProcessorCount,
                "invalid blocks_per_cu");
    const int64_t max_m_tiles = size_m / kBlockM + (size_m % kBlockM != 0);
    const int64_t grid_blocks =
        static_cast<int64_t>(properties.multiProcessorCount) * blocks_per_cu;
    TORCH_CHECK(experts <= (INT_MAX - grid_blocks) / max_m_tiles / (size_n / kBlockN),
                "persistent task count exceeds int32 indexing range");
    Params params{
        static_cast<const int8_t*>(inputs.data_ptr()),
        static_cast<const int8_t*>(packed_b.data_ptr()),
        a_scale.data_ptr<float>(), b_scale.data_ptr<float>(),
        masked_m.data_ptr<int32_t>(),
        reinterpret_cast<uint16_t*>(output.data_ptr()),
        static_cast<int>(experts), static_cast<int>(size_m), static_cast<int>(size_k), static_cast<int>(size_n), signal_ptr,
        static_cast<int>((size_m + kOverlapBatchM - 1) / kOverlapBatchM), enable_overlap, activation};
    const dim3 grid(grid_blocks);
    const dim3 block(kThreads);
    const hipStream_t stream = at::cuda::getCurrentHIPStream();
    hipLaunchKernelGGL((w8a8_fp8_masked_bm32_bn256_expert_group<Activation>),
                       grid, block, kSharedBytes, stream, params);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace gfx938::actop_fused_bm32
