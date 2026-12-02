// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT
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

namespace gfx936_gfx938_shared::m_grouped_int8_gemm_nt_masked_pair32_bm32_bn256_bk128 {

using int8x8 = int8_t __attribute__((ext_vector_type(8)));
using int32x4 = int32_t __attribute__((ext_vector_type(4)));
using uint32x4 = uint32_t __attribute__((ext_vector_type(4)));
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

union Int8Fragment {
    int8x8 i8[2];
    int32x4 words;
};

struct BPacket {
    Int8Fragment fragment[4];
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
};

// Issue all four packed-pair exchanges; the caller waits before using them.
__device__ __forceinline__ void ds_bpermute_bf16x8(int source_byte_index, bf16x8& bits) {
    using packed_pairs = uint32_t __attribute__((ext_vector_type(4)));
    const packed_pairs input = __builtin_bit_cast(packed_pairs, bits);
    packed_pairs shuffled;
    asm volatile("ds_bpermute_b32 %0, %4, %5\n\t"
                 "ds_bpermute_b32 %1, %4, %6\n\t"
                 "ds_bpermute_b32 %2, %4, %7\n\t"
                 "ds_bpermute_b32 %3, %4, %8\n\t"
                 : "=&v"(shuffled[0]), "=&v"(shuffled[1]),
                   "=&v"(shuffled[2]), "=&v"(shuffled[3])
                 : "v"(source_byte_index), "v"(input[0]), "v"(input[1]),
                   "v"(input[2]), "v"(input[3]));
    bits = __builtin_bit_cast(bf16x8, shuffled);
}

__device__ __forceinline__ void block_barrier() {
    __builtin_hcu_sched_barrier(0);
    asm volatile("s_barrier\n" ::: "memory");
    __builtin_hcu_sched_barrier(0);
}

__device__ __forceinline__ void wait_global() {
    __builtin_hcu_sched_barrier(0);
    asm volatile("s_waitcnt vmcnt(0)\n" ::: "memory");
    __builtin_hcu_sched_barrier(0);
}

__device__ __forceinline__ void wait_lds() {
    __builtin_hcu_sched_barrier(0);
    asm volatile("s_waitcnt lgkmcnt(0)\n" ::: "memory");
    __builtin_hcu_sched_barrier(0);
}

template <int Pending>
__device__ __forceinline__ void wait_lds_pending() {
    __builtin_hcu_sched_barrier(0);
    asm volatile("s_waitcnt lgkmcnt(%0)\n" :: "n"(Pending) : "memory");
    __builtin_hcu_sched_barrier(0);
}

__device__ __forceinline__ uint32x4 buffer_resource(const void* pointer,
                                                    uint32_t size_bytes) {
    const uint64_t address = reinterpret_cast<uint64_t>(pointer);
    return uint32x4{static_cast<uint32_t>(address),
                    static_cast<uint32_t>(address >> 32),
                    size_bytes, 0x00020000u};
}

__device__ __forceinline__ void load_a_stage(
    int8_t* shared, const uint32x4& resource, int producer_id,
    int lane_id, int size_k, int stage_id, int valid_rows) {
  // Materialize loader addresses at the use site, not across the persistent loop.
  asm volatile("" : "+s"(producer_id));
  const int row_group = lane_id >> 3;
  const int k_panel = ((lane_id & 7) ^ row_group) * 16;
  const int stage_offset = (stage_id & 1) * kAStageBytes;
  const int producer_row = producer_id * kProducerRows;
#pragma unroll
  for (int panel = 0; panel < kProducerRows / 8; ++panel) {
    // Uniform per-wave bound: do not issue loads for wholly invalid panels.
    if (producer_row + panel * 8 >= valid_rows) break;
    const int global_offset =
        (producer_row + row_group + panel * 8) * size_k +
        stage_id * kBlockK + k_panel;
    int8_t* destination = shared + stage_offset + producer_id * kASlabBytes +
                          panel * 1024;
    __builtin_hcu_raw_buffer_load_lds(
        resource,
        (__attribute__((address_space(3))) int*)destination,
        16, global_offset, 0, 0, 0);
  }
}

template <int StageOffset, int kActiveM, int Index = 0>
__device__ __forceinline__ void read_a_half(uint32_t base, Int8Fragment (&fragments)[kMSubtiles]) {
  if constexpr (Index < kActiveM) {
    asm volatile("ds_read_b128 %0, %1 offset:%c2\n"
                 : "=&v"(fragments[Index].words)
                 : "v"(base), "n"(StageOffset + Index * 2048)
                 : "memory");
    read_a_half<StageOffset, kActiveM, Index + 1>(base, fragments);
  }
}

__device__ __forceinline__ void load_b_packet(
    BPacket& packet, const uint32x4& resource, int stage_id,
    int size_n, int consumer_id, int col_base, int lane_id) {
  // Keep packet index intermediates local to this load.
  asm volatile("" : "+s"(size_n), "+s"(consumer_id), "+s"(col_base));
  const int n32_count = static_cast<uint32_t>(size_n) / 32;
  const int n32_band = static_cast<uint32_t>(col_base) / 32 + consumer_id;
  const uint32_t lane_offset = lane_id * 16;
#pragma unroll
  for (int half = 0; half < 2; ++half) {
    const uint32_t scalar_offset = ((stage_id*2+half)*n32_count+n32_band)*2048;
    asm volatile("buffer_load_dwordx4 %0, %1, %2, %3 offen offset:0\n"
                 : "=v"(packet.fragment[half*2].words)
                 : "v"(lane_offset), "s"(resource), "s"(scalar_offset) : "memory");
    asm volatile("buffer_load_dwordx4 %0, %1, %2, %3 offen offset:1024\n"
                 : "=v"(packet.fragment[half*2+1].words)
                 : "v"(lane_offset), "s"(resource), "s"(scalar_offset) : "memory");
  }
}

template <int Begin = 0, int End = kMSubtiles>
__device__ __forceinline__ void accumulate_half(
    int32x4 (&accumulators)[kMSubtiles][2],
    const Int8Fragment (&a_fragments)[kMSubtiles],
    const BPacket& packet, int half) {
    #pragma unroll
    for (int subtile = Begin; subtile < End; ++subtile) {
        {
            #pragma unroll
            for (int pair = 0; pair < 2; ++pair) {
                const Int8Fragment& weight = packet.fragment[half * 2 + pair];
                accumulators[subtile][pair] = __builtin_hcu_mmac_i32_16x16x32_i8(
                    a_fragments[subtile].i8[0], weight.i8[0],
                    accumulators[subtile][pair]);
                accumulators[subtile][pair] = __builtin_hcu_mmac_i32_16x16x32_i8(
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

// Standalone GEMM uses consecutive N columns, without gate/up pairing.
__device__ __forceinline__ int output_column(int col_base, int tile_col) {
    return col_base + tile_col;
}

// Scale in accumulator-owner lanes, then permute for contiguous BF16 stores.
// Keep all lanes in the exchange and mask only the original source/store paths.
template <int kActiveM>
__device__ __forceinline__ void pair32_writeback_bf16(
    const Params& params, int expert, int row_base, int col_base,
    int valid_rows, int consumer_id, int lane_id,
    const int32x4 (&accumulators)[kMSubtiles][2], const float* scales) {
    const int row_in_tile = lane_id & 15;
    const int col_group = lane_id >> 4;
    const int local_col = consumer_id * 32 + col_group * 8;
    float weight_scales[8];
    #pragma unroll
    for (int column = 0; column < 8; ++column) {
        weight_scales[column] = scales[kBlockM + local_col + column];
    }
    const int read_row = lane_id >> 2;
    const int read_group = lane_id & 3;
    const int source_byte_index = (read_row + 16 * read_group) * 4;
    #pragma unroll
    for (int subtile = 0; subtile < kActiveM; ++subtile) {
        const int local_row = subtile * 16 + row_in_tile;
        bf16x8 result = {};
        if (local_row < valid_rows) {
            const float row_scale = scales[local_row];
            #pragma unroll
            for (int column = 0; column < 4; ++column) {
                result[column * 2] = bf16_bits(
                    static_cast<float>(accumulators[subtile][0][column]) * row_scale * weight_scales[column * 2]);
                result[column * 2 + 1] = bf16_bits(
                    static_cast<float>(accumulators[subtile][1][column]) * row_scale * weight_scales[column * 2 + 1]);
            }
        }
        // All 64 lanes participate, including zero-filled masked source rows.
        // Keep the exchange outside the valid-row branch; index is in bytes.
        ds_bpermute_bf16x8(source_byte_index, result);
        // lane 0..3 -> first row, lane 4..7 -> second row; eight BF16 per lane.
        const int output_local_row = subtile * 16 + read_row;
        if (output_local_row < valid_rows) {
            const int64_t output_row = static_cast<int64_t>(expert) * params.size_m
                                     + row_base + output_local_row;
            const int64_t offset = output_row * params.size_n + col_base
                                 + consumer_id * 32 + read_group * 8;
            // Wait only when the permuted values are needed by the store.
            wait_lds();
            *reinterpret_cast<bf16x8*>(params.output + offset) = result;
        }
    }
}

template <int kActiveM>
__device__ __forceinline__ void consumer_body(
    const Params& params, int8_t* shared, int expert, int row_base,
    int col_base, int valid_m, int consumer_id, int lane_id) {
    const int row_in_tile = lane_id & 15;
    const int col_group = lane_id >> 4;
    const int size_k = params.size_k;
    const int size_n = params.size_n;
    const int stage_count = static_cast<uint32_t>(size_k) / kBlockK;
    const int valid_rows = min(kBlockM, valid_m - row_base);
    int32x4 accumulators[kMSubtiles][2] = {};
    constexpr int weight_packets = 3;
    BPacket b_packets[weight_packets];
    const uint32x4 weight_resource = buffer_resource(
        params.weights + static_cast<int64_t>(expert) * size_n * size_k,
        static_cast<uint32_t>(size_n * size_k));
    auto load_weights = [&](BPacket& packet, int stage) {
        const int weight_column = output_column(col_base, consumer_id * 32);
        load_b_packet(packet, weight_resource, stage, size_n, 0, weight_column, lane_id);
    };
    Int8Fragment a_fragments[kMSubtiles];
    const uint32_t shared_base = static_cast<uint32_t>(
        reinterpret_cast<uintptr_t>(shared));
    const int64_t a_offset =
        (static_cast<int64_t>(expert) * params.size_m + row_base) * params.size_k;
    const int8_t* a_base = params.inputs + a_offset;
    const uint32_t a_base_first = shared_base + row_in_tile * kBlockK +
        ((col_group ^ (row_in_tile & 7)) * 16);
    const uint32_t a_base_second = shared_base + row_in_tile * kBlockK +
        (((col_group + 4) ^ (row_in_tile & 7)) * 16);
    const uint32x4 a_resource = buffer_resource(a_base,
        static_cast<uint32_t>(valid_rows * params.size_k));
    auto load_next_a = [&](int stage) {
        if (consumer_id < kALoaderWaves) {
            load_a_stage(shared, a_resource, consumer_id, lane_id,
                         params.size_k, stage, valid_rows);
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
        read_a_half<activation_slot * kAStageBytes, kActiveM>(a_base_first, a_fragments);
        wait_lds_pending<(kActiveM > 4 ? kActiveM - 4 : 0)>();
        accumulate_half<0, (kActiveM < 4 ? kActiveM : 4)>(accumulators, a_fragments, b_packets[weight_slot], 0);
        wait_lds();
        accumulate_half<4, kActiveM>(accumulators, a_fragments, b_packets[weight_slot], 0);
        read_a_half<activation_slot * kAStageBytes, kActiveM>(a_base_second, a_fragments);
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
            static_cast<int64_t>(expert) * size_n + output_column(col_base, consumer_thread)];
    }
    wait_global();
    wait_lds();
    block_barrier();
    const float* scales = reinterpret_cast<const float*>(
        shared + kScaleOffset);
    pair32_writeback_bf16<kActiveM>(
        params, expert, row_base, col_base, valid_rows,
        consumer_id, lane_id, accumulators, scales);
    // The next persistent tile reuses these LDS addresses.
    block_barrier();
}

__device__ __forceinline__ void process_tile(
    const Params& params, int8_t* shared, int expert, int valid_m,
    int row_base, int col_base, int wave_id, int lane_id) {
    // Dispatch once per tile, keeping M16 bounds out of the K loop.
    switch ((min(kBlockM, valid_m - row_base) + 15) / 16) {
    case 1:
        consumer_body<1>(params, shared, expert, row_base, col_base, valid_m, wave_id, lane_id);
        break;
    case 2:
        consumer_body<2>(params, shared, expert, row_base, col_base, valid_m, wave_id, lane_id);
        break;
    }
    block_barrier();
}

__global__ __launch_bounds__(kThreads, 1)
void w8a8_int8_masked_bm32_bn256_expert_group(Params params) {
    extern __shared__ int8_t shared[];
    const int wave_id = __builtin_hcu_readfirstlane(threadIdx.x / kWaveSize);
    const int lane_id = threadIdx.x & (kWaveSize - 1);
    int task_id = blockIdx.x;
    int expert_task_begin = 0;
    const int n_tiles = static_cast<uint32_t>(params.size_n) / kBlockN;
    for (int expert = 0; expert < params.experts; ++expert) {
        int valid_m = __builtin_hcu_readfirstlane(params.masked_m[expert]);
        valid_m = max(0, min(valid_m, params.size_m));
        const int m_tiles = valid_m / kBlockM + (valid_m % kBlockM != 0);
        const int expert_task_end = expert_task_begin + m_tiles * n_tiles;
        while (task_id >= expert_task_begin && task_id < expert_task_end) {
            const int local_task = task_id - expert_task_begin;
            const int local_m_tile = local_task / n_tiles;
            const int row_base = local_m_tile * kBlockM;
            const int col_base = (local_task % n_tiles) * kBlockN;
            process_tile(params, shared, expert, valid_m,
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

void launch(torch::Tensor inputs, torch::Tensor packed_b,
            torch::Tensor a_scale, torch::Tensor b_scale,
            torch::Tensor masked_m, bool enable_overlap, torch::Tensor signal, torch::Tensor output) {
    TORCH_CHECK(inputs.is_cuda(), "inputs must be a HIP tensor");
    const c10::hip::HIPGuardMasqueradingAsCUDA guard(inputs.device());
    for (const auto& tensor : {inputs, packed_b, a_scale, b_scale, masked_m, output}) {
        TORCH_CHECK(tensor.device() == inputs.device(), "all tensors must share inputs device");
        TORCH_CHECK(tensor.is_contiguous(), "all tensors must be contiguous");
    }
    TORCH_CHECK(inputs.scalar_type() == at::kChar &&
                    packed_b.scalar_type() == at::kChar,
                "inputs and packed_b must be int8");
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
    const int64_t size_n = output.size(2);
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
    TORCH_CHECK((std::string(properties.gcnArchName).find("gfx938") == 0 || std::string(properties.gcnArchName).find("gfx936") == 0),
                "this cooperative kernel is supports gfx936/gfx938");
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
        static_cast<int>((size_m + kOverlapBatchM - 1) / kOverlapBatchM), enable_overlap};
    const dim3 grid(grid_blocks);
    const dim3 block(kThreads);
    const hipStream_t stream = at::cuda::getCurrentHIPStream();
    hipLaunchKernelGGL(w8a8_int8_masked_bm32_bn256_expert_group,
                       grid, block, kSharedBytes, stream, params);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace gfx936_gfx938_shared::m_grouped_int8_gemm_nt_masked_pair32_bm32_bn256_bk128
