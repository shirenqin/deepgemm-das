// int8 variant of m_grouped_fp8_gemm_nt_contiguous_wasp_pair32/bm256_bn256_nloop4.inc.cuh
// Identical logic (producer/consumer wasp split, pair32 B payload layout, 2-stage
// A pipeline, per-M-row / per-N-col scale dequant); only the mmac instruction and
// accumulator type differ: i32 accumulation via mmac_i32_16x16x32_i8.
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <hip/hip_bf16.h>
#include <ATen/hip/HIPContext.h>
#include <torch/extension.h>
#include <cstdint>
#include <algorithm>
#include <optional>
#include <string>

#include <ATen/hip/impl/HIPGuardImplMasqueradingAsCUDA.h>

namespace gfx936_gfx938_shared::m_grouped_int8_gemm_nt_contiguous_wasp_pair32_bm256_bn256_nloop4{

using bhalf_t   = __hip_bfloat16;

struct DeepGemm_params {
    void* __restrict__ a_ptr;
    void* __restrict__ b_ptr;
    void* __restrict__ d_ptr;
    void* __restrict__ scale_a_ptr;
    void* __restrict__ scale_b_ptr;
    const int32_t* __restrict__ m_indices;
    int m;
    int n;
    int k;
    int a_stride;
    int b_stride;
    int experts;
    float alpha;
    float beta;
};

using vec4_fp32 = __attribute__((__vector_size__(4 * sizeof(float)))) float;
using vec2_fp32 = __attribute__((__vector_size__(2 * sizeof(float)))) float;
using vec4_int8 = __attribute__((__vector_size__(4 * sizeof(int8_t)))) int8_t;
using vec8_int8 = __attribute__((__vector_size__(8 * sizeof(int8_t)))) int8_t;
using vec4_int  = __attribute__((__vector_size__(4 * sizeof(int32_t)))) int32_t;
using vec2_bf16 = __attribute__((__vector_size__(2 * sizeof(unsigned short)))) unsigned short;

union union_vec16_i8 {
    int8_t   i8[16];
    vec8_int8 i8x8[2];
    vec4_int8 i8x4[4];
    vec4_fp32 f32x4;
    vec4_int  i32x4;
    int32_t   i32[4];
};

struct GemmTraitsPC {
    using Element      = int8_t;

    static constexpr int kBlockM = 256;
    static constexpr int kBlockN = 256;
    static constexpr int kStageK = 128;

    static constexpr int kWaveN  = 32;

    static constexpr int kNConsumerWaves = 8;
    static constexpr int kNProducerWaves = 4;
    static constexpr int kNWaves         = kNConsumerWaves + kNProducerWaves;
    static constexpr int kNThreads       = kNWaves * 64;

    static constexpr int kProdSlabM = kBlockM / kNProducerWaves;

    static constexpr int STAGES           = 2;
    static constexpr size_t A_slab_bytes  = kProdSlabM * kStageK;
    static constexpr size_t A_stage_bytes = kNProducerWaves * A_slab_bytes;
    static constexpr int    kSmemSize     = STAGES * A_stage_bytes;
};

__device__ constexpr int ceil_div(int a, int b) { return (a + b - 1) / b; }

__device__ __forceinline__ int pair32_lane_id_after_vgpr_resize() {
    return threadIdx.x & 63;
}

namespace flash {

__forceinline__ __device__ void wait_all_warp_arrived() {
    __builtin_hcu_sched_barrier(0);
    asm volatile("s_barrier\n");
    __builtin_hcu_sched_barrier(0);
}

template<bool Sync>
__forceinline__ __device__ void wait_all_buffer_data_arrived(int wait_count = 0) {
    __builtin_hcu_sched_barrier(0);
    if constexpr (Sync) {
        asm volatile("s_waitcnt vmcnt(%0)\n\ts_barrier\n" :: "n"(wait_count));
    } else {
        asm volatile("s_waitcnt vmcnt(%0)\n" :: "n"(wait_count));
    }
    __builtin_hcu_sched_barrier(0);
}

template<bool Sync>
__forceinline__ __device__ void wait_lds_data_arrived(int wait_count = 0) {
    __builtin_hcu_sched_barrier(0);
    if constexpr (Sync) {
        asm volatile("s_waitcnt lgkmcnt(%0)\n\ts_barrier\n" :: "n"(wait_count));
    } else {
        asm volatile("s_waitcnt lgkmcnt(%0)\n" :: "n"(wait_count));
    }
    __builtin_hcu_sched_barrier(0);
}

}

__device__ __forceinline__ vec4_int mmac_4interleave_i8(
    const vec8_int8& v1, const vec8_int8& v2, const vec4_int& v3
) {
    return __builtin_hcu_mmac_i32_16x16x32_i8(v1, v2, v3);
}

__host__ __device__ __forceinline__ vec2_bf16 DownCastPair_f32_bf16(const vec2_fp32& source) {
#if defined(__gfx92a__) || defined(__gfx938__)
    auto result = __builtin_hcu_cvt_pk_bf16_f32(source[0], source[1], false);
    return *(vec2_bf16*)(&result);
#else
    const __hip_bfloat16 lo_bf16(source[0]);
    const __hip_bfloat16 hi_bf16(source[1]);
    const __hip_bfloat16_raw lo_raw = lo_bf16;
    const __hip_bfloat16_raw hi_raw = hi_bf16;
    uint32_t packed = static_cast<uint32_t>(lo_raw.x) |
                      (static_cast<uint32_t>(hi_raw.x) << 16);
    return *(vec2_bf16*)(&packed);
#endif
}

typedef int32_t dword2_t __attribute__((ext_vector_type(2)));
typedef int32_t dword4_t __attribute__((ext_vector_type(4)));
typedef int32_t buffer_rsrc_t __attribute__((ext_vector_type(4)));

template <bool cache_swizzle_enable = true>
__device__ __forceinline__ buffer_rsrc_t make_buffer_rsrc(const void* ptr, int stride, uint32_t size_bytes) {
    buffer_rsrc_t r;
    uint64_t addr = reinterpret_cast<uint64_t>(ptr);
    r[0] = (int32_t)(addr & 0xffffffff);
    r[1] = (int32_t)(addr >> 32);
    r[2] = (int32_t)size_bytes;
    r[3] = 0x00020000;

    if (cache_swizzle_enable && (((stride ^ (stride - 1)) == 0) || ((stride & 128) == 0))) {
        uint32_t val = 1u << 30;
        val |= (stride & 0x3fff) << 16;
        r[1] |= val;
    }

    return r;
}

__device__ __forceinline__ void buffer_load_dwordx4_x8_to_lds_soff(
    buffer_rsrc_t rsrc,
    uint32_t voff,
    uint32_t lds_m0,
    uint32_t s_soff0, uint32_t s_soff1, uint32_t s_soff2, uint32_t s_soff3,
    uint32_t s_soff4, uint32_t s_soff5, uint32_t s_soff6, uint32_t s_soff7) {
    asm volatile(
        "s_mov_b32 m0, %1\n\t"
        "buffer_load_dwordx4 %0, %2, %3 offen lds\n\t"
        "s_add_u32 m0, m0, 0x400\n\t"
        "buffer_load_dwordx4 %0, %2, %4 offen lds\n\t"
        "s_add_u32 m0, m0, 0x400\n\t"
        "buffer_load_dwordx4 %0, %2, %5 offen lds\n\t"
        "s_add_u32 m0, m0, 0x400\n\t"
        "buffer_load_dwordx4 %0, %2, %6 offen lds\n\t"
        "s_add_u32 m0, m0, 0x400\n\t"
        "buffer_load_dwordx4 %0, %2, %7 offen lds\n\t"
        "s_add_u32 m0, m0, 0x400\n\t"
        "buffer_load_dwordx4 %0, %2, %8 offen lds\n\t"
        "s_add_u32 m0, m0, 0x400\n\t"
        "buffer_load_dwordx4 %0, %2, %9 offen lds\n\t"
        "s_add_u32 m0, m0, 0x400\n\t"
        "buffer_load_dwordx4 %0, %2, %10 offen lds\n"
        :
        : "v"(voff), "s"(lds_m0), "s"(rsrc),
          "s"(s_soff0), "s"(s_soff1), "s"(s_soff2), "s"(s_soff3),
          "s"(s_soff4), "s"(s_soff5), "s"(s_soff6), "s"(s_soff7)
        : "memory", "m0");
}

template<int Offset>
__device__ __forceinline__ void load_b_scalar(dword4_t& value, uint32_t lane,
    const buffer_rsrc_t& resource, uint32_t scalar_offset) {
    asm volatile("buffer_load_dwordx4 %0, %1, %2, %3 offen offset:%c4\n"
                 : "=v"(value) : "v"(lane), "s"(resource), "s"(scalar_offset), "n"(Offset) : "memory");
}

template<int EXTRA = 0>
__device__ __forceinline__ void ds_read_b128_x16_imm(
    uint32_t base,
    dword4_t& o0,  dword4_t& o1,  dword4_t& o2,  dword4_t& o3,
    dword4_t& o4,  dword4_t& o5,  dword4_t& o6,  dword4_t& o7,
    dword4_t& o8,  dword4_t& o9,  dword4_t& o10, dword4_t& o11,
    dword4_t& o12, dword4_t& o13, dword4_t& o14, dword4_t& o15) {
    static_assert(EXTRA >= 0 && EXTRA + 30720 <= 65535,
                  "ds_read_b128 imm offset overflows 16-bit unsigned field");
    asm volatile(
        "ds_read_b128 %0,  %16 offset:%c17\n\t"
        "ds_read_b128 %1,  %16 offset:%c18\n\t"
        "ds_read_b128 %2,  %16 offset:%c19\n\t"
        "ds_read_b128 %3,  %16 offset:%c20\n\t"
        "ds_read_b128 %4,  %16 offset:%c21\n\t"
        "ds_read_b128 %5,  %16 offset:%c22\n\t"
        "ds_read_b128 %6,  %16 offset:%c23\n\t"
        "ds_read_b128 %7,  %16 offset:%c24\n\t"
        "ds_read_b128 %8,  %16 offset:%c25\n\t"
        "ds_read_b128 %9,  %16 offset:%c26\n\t"
        "ds_read_b128 %10, %16 offset:%c27\n\t"
        "ds_read_b128 %11, %16 offset:%c28\n\t"
        "ds_read_b128 %12, %16 offset:%c29\n\t"
        "ds_read_b128 %13, %16 offset:%c30\n\t"
        "ds_read_b128 %14, %16 offset:%c31\n\t"
        "ds_read_b128 %15, %16 offset:%c32\n"
        : "=&v"(o0),  "=&v"(o1),  "=&v"(o2),  "=&v"(o3),
          "=&v"(o4),  "=&v"(o5),  "=&v"(o6),  "=&v"(o7),
          "=&v"(o8),  "=&v"(o9),  "=&v"(o10), "=&v"(o11),
          "=&v"(o12), "=&v"(o13), "=&v"(o14), "=&v"(o15)
        : "v"(base),
          "n"(EXTRA + 0),     "n"(EXTRA + 2048),  "n"(EXTRA + 4096),  "n"(EXTRA + 6144),
          "n"(EXTRA + 8192),  "n"(EXTRA + 10240), "n"(EXTRA + 12288), "n"(EXTRA + 14336),
          "n"(EXTRA + 16384), "n"(EXTRA + 18432), "n"(EXTRA + 20480), "n"(EXTRA + 22528),
          "n"(EXTRA + 24576), "n"(EXTRA + 26624), "n"(EXTRA + 28672), "n"(EXTRA + 30720)
        : "memory");
}

union union_vec16_dword {
    dword4_t   d4[4];
    vec8_int8  v8[8];
    float      f[16];
};

__device__ __forceinline__ void ds_read_scale_pc(
    uint32_t sa_base, uint32_t sb_base,
    float& a0,  float& a1,  float& a2,  float& a3,
    float& a4,  float& a5,  float& a6,  float& a7,
    float& a8,  float& a9,  float& a10, float& a11,
    float& a12, float& a13, float& a14, float& a15,
    dword4_t& b0, dword4_t& b1)
{
    asm volatile(
        "ds_read_b32 %0,  %18 offset:0\n\t"
        "ds_read_b32 %1,  %18 offset:64\n\t"
        "ds_read_b32 %2,  %18 offset:128\n\t"
        "ds_read_b32 %3,  %18 offset:192\n\t"
        "ds_read_b32 %4,  %18 offset:256\n\t"
        "ds_read_b32 %5,  %18 offset:320\n\t"
        "ds_read_b32 %6,  %18 offset:384\n\t"
        "ds_read_b32 %7,  %18 offset:448\n\t"
        "ds_read_b32 %8,  %18 offset:512\n\t"
        "ds_read_b32 %9,  %18 offset:576\n\t"
        "ds_read_b32 %10, %18 offset:640\n\t"
        "ds_read_b32 %11, %18 offset:704\n\t"
        "ds_read_b32 %12, %18 offset:768\n\t"
        "ds_read_b32 %13, %18 offset:832\n\t"
        "ds_read_b32 %14, %18 offset:896\n\t"
        "ds_read_b32 %15, %18 offset:960\n\t"
        "ds_read_b128 %16, %19 offset:0\n\t"
        "ds_read_b128 %17, %19 offset:16\n\t"
        : "=&v"(a0), "=&v"(a1), "=&v"(a2), "=&v"(a3),
          "=&v"(a4), "=&v"(a5), "=&v"(a6), "=&v"(a7),
          "=&v"(a8), "=&v"(a9), "=&v"(a10), "=&v"(a11),
          "=&v"(a12), "=&v"(a13), "=&v"(a14), "=&v"(a15),
          "=&v"(b0), "=&v"(b1)
        : "v"(sa_base), "v"(sb_base)
        : "memory");
}

using bf16x8_bits =
    __attribute__((__vector_size__(8 * sizeof(uint16_t)))) uint16_t;
union bf16x8_pair_bits {
    bf16x8_bits u16x8;
    vec2_bf16 pair[4];
};

__device__ __forceinline__ void ds_bpermute_bf16x8(int source_byte_index, bf16x8_pair_bits& bits) {
    int shuffled0, shuffled1, shuffled2, shuffled3;
    asm volatile("ds_bpermute_b32 %0, %4, %5\n\t"
                 "ds_bpermute_b32 %1, %4, %6\n\t"
                 "ds_bpermute_b32 %2, %4, %7\n\t"
                 "ds_bpermute_b32 %3, %4, %8\n\t"
                 : "=&v"(shuffled0), "=&v"(shuffled1), "=&v"(shuffled2), "=&v"(shuffled3)
                 : "v"(source_byte_index), "v"(__builtin_bit_cast(int, bits.pair[0])),
                   "v"(__builtin_bit_cast(int, bits.pair[1])), "v"(__builtin_bit_cast(int, bits.pair[2])),
                   "v"(__builtin_bit_cast(int, bits.pair[3])));
    bits.pair[0] = __builtin_bit_cast(vec2_bf16, shuffled0);
    bits.pair[1] = __builtin_bit_cast(vec2_bf16, shuffled1);
    bits.pair[2] = __builtin_bit_cast(vec2_bf16, shuffled2);
    bits.pair[3] = __builtin_bit_cast(vec2_bf16, shuffled3);
}

template<typename Element_O>
__device__ __forceinline__ void pair32_writeback_bf16(
    Element_O* output,
    int M,
    int N,
    int row_base,
    int col_base,
    int consumer_id,
    int lane_id,
    const vec4_int* acc_o,
    const union_vec16_dword* scale_regs,
    float alpha) {
    static_assert(sizeof(Element_O) == 2,
                  "pair32 WASP currently writes a 2-byte output");
    (void)M;
    (void)N;
    const int read_row = lane_id >> 2;
    const int read_group = lane_id & 3;
    // Original owner: lane = row + 16 * eight-column group.
    // ds_bpermute takes a byte address, not a lane number.
    const int source_byte_index = (read_row + 16 * read_group) * 4;
    // Contiguous [M, N] output: compute the wave base and lane offset once.
    Element_O* wave_output = output + static_cast<int64_t>(row_base) * N
                            + col_base + consumer_id * GemmTraitsPC::kWaveN;
    const buffer_rsrc_t output_rsrc = make_buffer_rsrc<false>(
        wave_output, 0, 0xffffffffu);
    const uint32_t lane_byte_offset =
        (static_cast<uint32_t>(read_row) * N + read_group * 8) * sizeof(Element_O);
    const uint32_t row_tile_bytes = static_cast<uint32_t>(16) * N * sizeof(Element_O);

#pragma unroll
    for (int m_loop = 0; m_loop < GemmTraitsPC::kBlockM / 16; ++m_loop) {
        const float row_scale = scale_regs[0].f[m_loop];
        bf16x8_pair_bits out_bits;
        const vec2_fp32 row_alpha = {row_scale * alpha, row_scale * alpha};
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            // Old v2 accumulators hold alternating columns: gather the pair.
            const vec2_fp32& acc_pair = vec2_fp32{
                static_cast<float>(acc_o[m_loop * 2][r]),
                static_cast<float>(acc_o[m_loop * 2 + 1][r]),
            };
            const vec2_fp32 col_scale = {scale_regs[1].f[2*r], scale_regs[1].f[2*r+1]};
            vec2_fp32 scaled = acc_pair * row_alpha;
            scaled = scaled * col_scale;
            out_bits.pair[r] = DownCastPair_f32_bf16(scaled);
        }
        // All 64 lanes exchange four packed BF16 pairs within this wave.
        // Scaling/conversion happen in the original owner before permutation.
        ds_bpermute_bf16x8(source_byte_index, out_bits);
        // lane 0..3 -> row 0, lane 4..7 -> row 1, ...; 8 BF16/lane.
        const uint32_t tile_byte_offset = m_loop * row_tile_bytes;
        flash::wait_lds_data_arrived<false>(0);
        const dword4_t packed = __builtin_bit_cast(dword4_t, out_bits.u16x8);
        asm volatile("buffer_store_dwordx4 %0, %1, %2, %3 offen offset:0\n\t"
                     :: "v"(packed), "v"(lane_byte_offset),
                        "s"(output_rsrc), "s"(tile_byte_offset)
                     : "memory");
        __builtin_hcu_sched_barrier(0);
    }
}

__device__ __forceinline__ void producer_body(
    const DeepGemm_params& params,
    int prod_id,
    int8_t* a_lds_all,
    int by, int bx,
    int lane_id
) {
    constexpr int kBlockM    = GemmTraitsPC::kBlockM;
    constexpr int kBlockN    = GemmTraitsPC::kBlockN;
    constexpr int kStageK    = GemmTraitsPC::kStageK;
    constexpr int kProdSlabM = GemmTraitsPC::kProdSlabM;

    const int K   = params.k;
    const int lda = params.a_stride;
    const int a_row_start = by * kBlockM + prod_id * kProdSlabM;

    buffer_rsrc_t a_rsrc = make_buffer_rsrc(
        reinterpret_cast<int8_t*>(params.a_ptr), lda,
        (uint32_t)(params.m * lda));

    const int n_stages = ceil_div(K, kStageK);
    const int row_group = lane_id >> 3;
    const int k_in_panel = ((lane_id & 7) ^ row_group) * 16;

    const uint32_t stride_8rows = (uint32_t)(8 * lda);

    const uint32_t v_off = (uint32_t)((a_row_start + row_group) * lda + k_in_panel);

    uint32_t s_stride[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) s_stride[i] = (uint32_t)i * stride_8rows;

    constexpr uint32_t A_stage_bytes_ct = (uint32_t)GemmTraitsPC::A_stage_bytes;
    const uint32_t prod_slab_off = (uint32_t)(prod_id * (int)GemmTraitsPC::A_slab_bytes);

    const int32_t expert_id =
        __builtin_hcu_readfirstlane(params.m_indices[by * kBlockM]);
    const uint32_t scale_lds_base =
        (uint32_t)((n_stages & 1) * (int)GemmTraitsPC::A_stage_bytes);
    const uint32_t tid4 = ((uint32_t)lane_id << 2) + (uint32_t)(prod_id * 256);
    const uint32_t ga = (uint32_t)(by * kBlockM * 4) + tid4;
    const uint32_t gb = (uint32_t)(bx * kBlockN * 4) + tid4;
    uint32_t la = 0;

    asm volatile("v_add_u32_e32 %0, %1, %2" : "=v"(la) : "v"(tid4), "v"(scale_lds_base));
    buffer_rsrc_t sa_rsrc = make_buffer_rsrc<false>(
        reinterpret_cast<const float*>(params.scale_a_ptr), 4, (uint32_t)(params.m * 4));
    buffer_rsrc_t sb_rsrc = make_buffer_rsrc<false>(
        reinterpret_cast<const float*>(params.scale_b_ptr)
            + static_cast<int64_t>(expert_id) * params.n,
        4, (uint32_t)(params.n * 4));

    const int k_last_stage = n_stages - 1;
    const int k_left_last  = K - k_last_stage * kStageK;
    const int tail_chunk   = k_left_last / 16;
    const int tail_bytes   = k_left_last % 16;
    const uint32_t v_off_tail =
        (k_left_last < kStageK && k_in_panel >= k_left_last)
            ? (v_off | 0x80000000u)
            : v_off;

    auto zero_tail = [&](int s) {
        if (tail_bytes == 0 || k_in_panel != tail_chunk * 16) return;
        const uint32_t stage_base = (uint32_t)reinterpret_cast<size_t>(a_lds_all)
                                   + prod_slab_off + (uint32_t)s * A_stage_bytes_ct;
        const uint32_t zero = 0;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            uint32_t addr = stage_base + i * 1024 + lane_id * 16 + tail_bytes;
            int bytes = 16 - tail_bytes;
            while ((addr & 3) != 0 && bytes > 0) {
                asm volatile("ds_write_b8 %0, %1" :: "v"(addr), "v"(zero)
                             : "memory");
                ++addr;
                --bytes;
            }
            while (bytes >= 4) {
                asm volatile("ds_write_b32 %0, %1" :: "v"(addr), "v"(zero)
                             : "memory");
                addr += 4;
                bytes -= 4;
            }
            while (bytes > 0) {
                asm volatile("ds_write_b8 %0, %1" :: "v"(addr), "v"(zero)
                             : "memory");
                ++addr;
                --bytes;
            }
        }

        asm volatile("s_waitcnt lgkmcnt(0)\n" ::: "memory");
    };

    auto issue_stage = [&](int k_stage, int s, uint32_t v_off_use) {
        const uint32_t s_col_base = (uint32_t)(k_stage * kStageK);
        const uint32_t lds_m0 = prod_slab_off + s * A_stage_bytes_ct;
        buffer_load_dwordx4_x8_to_lds_soff(
            a_rsrc, v_off_use, lds_m0,
            s_col_base + s_stride[0], s_col_base + s_stride[1],
            s_col_base + s_stride[2], s_col_base + s_stride[3],
            s_col_base + s_stride[4], s_col_base + s_stride[5],
            s_col_base + s_stride[6], s_col_base + s_stride[7]);
    };

    if (n_stages == 1) {
        issue_stage(0, 0, v_off_tail);
    } else {
        issue_stage(0, 0, v_off);
    }
    flash::wait_all_warp_arrived();
    flash::wait_all_buffer_data_arrived<false>(0);
    if (n_stages == 1) zero_tail(0);
    flash::wait_all_warp_arrived();

    #pragma unroll 1
    for (int k_stage = 0; k_stage + 2 < n_stages; ++k_stage) {
        const int stage_to_issue = k_stage + 1;
        const int s = stage_to_issue & 1;
        issue_stage(stage_to_issue, s, v_off);
        flash::wait_all_warp_arrived();
        flash::wait_all_buffer_data_arrived<false>(0);
        flash::wait_all_warp_arrived();
    }

    if (n_stages >= 2) {
        const int s = k_last_stage & 1;
        issue_stage(k_last_stage, s, v_off_tail);
        flash::wait_all_warp_arrived();
        flash::wait_all_buffer_data_arrived<false>(0);
        zero_tail(s);
        flash::wait_all_warp_arrived();
    }

    flash::wait_all_warp_arrived();
    float sa, sb;
    const uint32_t zero = 0;
    asm volatile("buffer_load_dword %0, %1, %2, %3 offen offset:0\n\t"
                 : "=&v"(sa) : "v"(ga), "s"(sa_rsrc), "s"(zero) : "memory");
    asm volatile("buffer_load_dword %0, %1, %2, %3 offen offset:0\n\t"
                 : "=&v"(sb) : "v"(gb), "s"(sb_rsrc), "s"(zero) : "memory");
    asm volatile("s_waitcnt vmcnt(0)\n\t" ::: "memory");
    asm volatile("ds_write_b32 %0, %1\n\t" :: "v"(la), "v"(sa) : "memory");
    asm volatile("ds_write_b32 %0, %1 offset:1024\n\t" :: "v"(la), "v"(sb) : "memory");
    asm volatile("s_waitcnt lgkmcnt(0)\n\t" ::: "memory");
    flash::wait_all_warp_arrived();
    flash::wait_all_warp_arrived();
}

template<typename Element_O>
__device__ __forceinline__ void consumer_body(
    const DeepGemm_params& params,
    int consumer_id,
    int8_t* a_lds_all,
    int by, int bx,
    int lane_id
) {
    constexpr int kBlockM     = GemmTraitsPC::kBlockM;
    constexpr int kBlockN     = GemmTraitsPC::kBlockN;
    constexpr int kStageK     = GemmTraitsPC::kStageK;
    constexpr int kWaveN      = GemmTraitsPC::kWaveN;
    constexpr int kMmacM      = 16;
    constexpr int kMmacN      = 16;
    constexpr int kSubTilesM  = kBlockM / kMmacM;
    constexpr int kSubTilesN  = kWaveN / kMmacN;

    const int row_in_tile = lane_id & 15;
    const int col_group   = lane_id >> 4;
    const int n_stages = ceil_div(params.k, kStageK);

    const int M = params.m, N = params.n;
    const int b_col_start = bx * kBlockN;
    const int32_t expert_id =
        __builtin_hcu_readfirstlane(params.m_indices[by * kBlockM]);
    const int b_n32_tiles = N / 32;

    vec4_int acc_o[kSubTilesM * kSubTilesN] = {};

    union_vec16_i8 a_regs[kSubTilesM];

    union_vec16_dword b_regs[2];

    const int r7 = row_in_tile & 7;
    const uint32_t a_base_h0 = (uint32_t)(
        reinterpret_cast<size_t>(a_lds_all)
        + row_in_tile * kStageK
        + (col_group ^ r7) * 16);
    const uint32_t a_base_h1 = (uint32_t)(
        reinterpret_cast<size_t>(a_lds_all)
        + row_in_tile * kStageK
        + ((col_group + 4) ^ r7) * 16);

    auto ds_read_a_half = [&]<int STAGE_OFF>(uint32_t base) {
        ds_read_b128_x16_imm<STAGE_OFF>(
            base,
            reinterpret_cast<dword4_t&>(a_regs[0].i32x4),
            reinterpret_cast<dword4_t&>(a_regs[1].i32x4),
            reinterpret_cast<dword4_t&>(a_regs[2].i32x4),
            reinterpret_cast<dword4_t&>(a_regs[3].i32x4),
            reinterpret_cast<dword4_t&>(a_regs[4].i32x4),
            reinterpret_cast<dword4_t&>(a_regs[5].i32x4),
            reinterpret_cast<dword4_t&>(a_regs[6].i32x4),
            reinterpret_cast<dword4_t&>(a_regs[7].i32x4),
            reinterpret_cast<dword4_t&>(a_regs[8].i32x4),
            reinterpret_cast<dword4_t&>(a_regs[9].i32x4),
            reinterpret_cast<dword4_t&>(a_regs[10].i32x4),
            reinterpret_cast<dword4_t&>(a_regs[11].i32x4),
            reinterpret_cast<dword4_t&>(a_regs[12].i32x4),
            reinterpret_cast<dword4_t&>(a_regs[13].i32x4),
            reinterpret_cast<dword4_t&>(a_regs[14].i32x4),
            reinterpret_cast<dword4_t&>(a_regs[15].i32x4));
    };

    auto mmac_quarter = [&]<int BUF, int QUARTER>(int k_half) {
        const int b_base = k_half * 4;
#pragma unroll
        for (int m = QUARTER * (kSubTilesM / 2); m < (QUARTER + 1) * (kSubTilesM / 2); ++m) {
            acc_o[m * 2] = mmac_4interleave_i8(
                a_regs[m].i8x8[0], b_regs[BUF].v8[b_base + 0],
                acc_o[m * 2]);
            acc_o[m * 2] = mmac_4interleave_i8(
                a_regs[m].i8x8[1], b_regs[BUF].v8[b_base + 1],
                acc_o[m * 2]);
            acc_o[m * 2 + 1] = mmac_4interleave_i8(
                a_regs[m].i8x8[0], b_regs[BUF].v8[b_base + 2],
                acc_o[m * 2 + 1]);
            acc_o[m * 2 + 1] = mmac_4interleave_i8(
                a_regs[m].i8x8[1], b_regs[BUF].v8[b_base + 3],
                acc_o[m * 2 + 1]);
        }
    };

    // Construct once; preserve the original pair32 buffer resource flags.
    buffer_rsrc_t b_resource;
    *reinterpret_cast<uint64_t*>(&b_resource) = reinterpret_cast<uint64_t>(params.b_ptr);
    b_resource[1] += 0x40800000;
    b_resource[2] = 0x80000000;
    b_resource[3] = 0x00020000;
    const uint32_t b_lane_offset = pair32_lane_id_after_vgpr_resize() * 16;
    const int b_band = bx * (kBlockN / 32) + consumer_id;
    const uint32_t b_expert_base = expert_id * (params.k / 64) * b_n32_tiles * 2048;
    auto buffer_load_b = [&]<int BUF>(int stage_id) {
        #pragma unroll
        for (int half=0; half<2; ++half) {
            const uint32_t scalar_offset = b_expert_base
                + ((stage_id*2+half)*b_n32_tiles + b_band)*2048;
            load_b_scalar<0>(b_regs[BUF].d4[half*2], b_lane_offset, b_resource, scalar_offset);
            load_b_scalar<1024>(b_regs[BUF].d4[half*2+1], b_lane_offset, b_resource, scalar_offset);
        }
    };

    auto stage_body_C = [&]<int CUR>(int k_stage) {
        constexpr int NXT = CUR ^ 1;
        constexpr int STAGE_OFF = CUR * (int)GemmTraitsPC::A_stage_bytes;

        ds_read_a_half.template operator()<STAGE_OFF>(a_base_h0);

        flash::wait_lds_data_arrived<false>(8);
        flash::wait_all_buffer_data_arrived<false>(0);
        mmac_quarter.template operator()<CUR, 0>(0);
        flash::wait_lds_data_arrived<false>(0);
        mmac_quarter.template operator()<CUR, 1>(0);
        flash::wait_all_warp_arrived();

        ds_read_a_half.template operator()<STAGE_OFF>(a_base_h1);
        if (k_stage + 1 < n_stages) {
            buffer_load_b.template operator()<NXT>(k_stage + 1);
        }

        flash::wait_lds_data_arrived<false>(8);
        mmac_quarter.template operator()<CUR, 0>(1);
        flash::wait_lds_data_arrived<false>(0);
        mmac_quarter.template operator()<CUR, 1>(1);
        flash::wait_all_warp_arrived();
    };

    auto stage_body_Cp = [&]<int CUR, bool IS_FIRST>(int k_stage) {
        constexpr int NXT = CUR ^ 1;
        constexpr int STAGE_OFF = CUR * (int)GemmTraitsPC::A_stage_bytes;

        if constexpr (!IS_FIRST) {
            flash::wait_lds_data_arrived<false>(8);
            mmac_quarter.template operator()<NXT, 0>(1);
            flash::wait_lds_data_arrived<false>(0);
            mmac_quarter.template operator()<NXT, 1>(1);
        }

        ds_read_a_half.template operator()<STAGE_OFF>(a_base_h0);
        flash::wait_all_warp_arrived();

        flash::wait_lds_data_arrived<false>(8);
        flash::wait_all_buffer_data_arrived<false>(0);
        mmac_quarter.template operator()<CUR, 0>(0);
        flash::wait_lds_data_arrived<false>(0);
        mmac_quarter.template operator()<CUR, 1>(0);

        ds_read_a_half.template operator()<STAGE_OFF>(a_base_h1);
        if (k_stage + 1 < n_stages) {
            buffer_load_b.template operator()<NXT>(k_stage + 1);
        }
        flash::wait_all_warp_arrived();
    };

    buffer_load_b.template operator()<0>(0);
    flash::wait_all_warp_arrived();

    flash::wait_all_buffer_data_arrived<false>(0);
    flash::wait_all_warp_arrived();

    const bool is_C_prime = consumer_id >= 4;

    if (!is_C_prime) {
        #pragma unroll
        for (int k = 0; k < n_stages; k += 2) {
            stage_body_C.template operator()<0>(k);
            if (k + 1 < n_stages) {
                stage_body_C.template operator()<1>(k + 1);
            }
        }
    } else {

        if ((n_stages & 1) != 0) {

            stage_body_Cp.template operator()<0, true>(0);
            #pragma unroll
            for (int k = 1; k < n_stages - 1; k += 2) {
                stage_body_Cp.template operator()<1, false>(k);
                stage_body_Cp.template operator()<0, false>(k + 1);
            }
            flash::wait_lds_data_arrived<false>(8);
            mmac_quarter.template operator()<0, 0>(1);
            flash::wait_lds_data_arrived<false>(0);
            mmac_quarter.template operator()<0, 1>(1);
        } else {

            stage_body_Cp.template operator()<0, true>(0);
            #pragma unroll
            for (int k = 1; k < n_stages - 1; k += 2) {
                stage_body_Cp.template operator()<1, false>(k);
                stage_body_Cp.template operator()<0, false>(k + 1);
            }
            stage_body_Cp.template operator()<1, false>(n_stages - 1);
            flash::wait_lds_data_arrived<false>(8);
            mmac_quarter.template operator()<1, 0>(1);
            flash::wait_lds_data_arrived<false>(0);
            mmac_quarter.template operator()<1, 1>(1);
        }
    }

    const uint32_t scale_lds_base =
        (uint32_t)((n_stages & 1) * (int)GemmTraitsPC::A_stage_bytes);
    const uint32_t sa_base = scale_lds_base + (uint32_t)(row_in_tile * 4);
    const uint32_t sb_base = scale_lds_base + 1024u
                           + (uint32_t)((consumer_id * 32 + col_group * 8) * 4);
    ds_read_scale_pc(
        sa_base, sb_base,
        b_regs[0].f[0],  b_regs[0].f[1],  b_regs[0].f[2],  b_regs[0].f[3],
        b_regs[0].f[4],  b_regs[0].f[5],  b_regs[0].f[6],  b_regs[0].f[7],
        b_regs[0].f[8],  b_regs[0].f[9],  b_regs[0].f[10], b_regs[0].f[11],
        b_regs[0].f[12], b_regs[0].f[13], b_regs[0].f[14], b_regs[0].f[15],
        b_regs[1].d4[0], b_regs[1].d4[1]);
    flash::wait_lds_data_arrived<true>(0);

    Element_O* d_ptr = reinterpret_cast<Element_O*>(params.d_ptr);
    const int writeback_lane_id = pair32_lane_id_after_vgpr_resize();
    pair32_writeback_bf16<Element_O>(
        d_ptr, M, N,
        by * kBlockM,
        b_col_start,
        consumer_id, writeback_lane_id,
        acc_o, b_regs, params.alpha);
}

template<typename Element_O>
__device__ __forceinline__ void compute_int8_pair32_wasp(
    const DeepGemm_params& params, int by, int bx) {
    using Element = GemmTraitsPC::Element;
    const int warp_id = __builtin_hcu_readfirstlane(threadIdx.x / 64);
    const int lane_id = threadIdx.x & 63;

    extern __shared__ Element smem[];
    if (warp_id < GemmTraitsPC::kNProducerWaves) {
        producer_body(params, warp_id, smem, by, bx, lane_id);
    } else {
        consumer_body<Element_O>(
            params, warp_id - GemmTraitsPC::kNProducerWaves,
            smem, by, bx, lane_id);
    }
}

template<typename Element_O>
__global__ __launch_bounds__(GemmTraitsPC::kNThreads, 1)
void int8_pair32_wasp_persistent_kernel(DeepGemm_params params, int64_t num_tasks) {
    const int wave_id = __builtin_hcu_readfirstlane(threadIdx.x / 64);
    if (wave_id < GemmTraitsPC::kNProducerWaves) {
        asm volatile("s_setprio 0\n" ::: "memory");
    } else if (wave_id < GemmTraitsPC::kNProducerWaves + 4) {
        asm volatile("s_setprio 1\n" ::: "memory");
    } else {
        asm volatile("s_setprio 2\n" ::: "memory");
    }
    const int n_tiles = params.n / GemmTraitsPC::kBlockN;
    for (int64_t task = blockIdx.x; task < num_tasks; task += gridDim.x) {
        const int by = static_cast<int>(task / n_tiles);
        const int bx = static_cast<int>(task % n_tiles);
        if (params.m_indices[by * GemmTraitsPC::kBlockM] >= 0) {
            compute_int8_pair32_wasp<Element_O>(params, by, bx);
        }
        // Finish every producer/consumer wave before reusing LDS.
        flash::wait_all_warp_arrived();
    }
}

bool pair32_wasp_is_gfx936_gfx938() {
    int device_id = 0;
    TORCH_CHECK(hipGetDevice(&device_id) == hipSuccess,
                "failed to get HIP device");
    hipDeviceProp_t prop{};
    TORCH_CHECK(hipGetDeviceProperties(&prop, device_id) == hipSuccess,
                "failed to query HIP device properties");
    const std::string arch_name(prop.gcnArchName);
    return arch_name.rfind("gfx936", 0) == 0 ||
           arch_name.rfind("gfx938", 0) == 0;
}

torch::Tensor run(
    torch::Tensor input,
    torch::Tensor packed_weight,
    torch::Tensor output,
    torch::Tensor input_scale,
    torch::Tensor weight_scale,
    torch::Tensor m_indices,
    int64_t block_m,
    int64_t block_n,
    int64_t n_loop_num) {
    const c10::OptionalDeviceGuard device_guard(device_of(input));
    TORCH_CHECK(pair32_wasp_is_gfx936_gfx938(),
                "unsupported GPU architecture");
    TORCH_CHECK(input.is_cuda() && packed_weight.is_cuda() &&
                    output.is_cuda() && input_scale.is_cuda() &&
                    weight_scale.is_cuda() && m_indices.is_cuda(),
                "all tensors must be CUDA/HIP tensors");
    TORCH_CHECK(input.is_contiguous() && packed_weight.is_contiguous() &&
                    output.is_contiguous() && input_scale.is_contiguous() &&
                    weight_scale.is_contiguous() && m_indices.is_contiguous(),
                "all tensors must be contiguous");
    TORCH_CHECK(input.scalar_type() == at::kChar,
                "input must be int8");
    TORCH_CHECK(packed_weight.scalar_type() == at::kChar,
                "packed_weight must be int8");
    TORCH_CHECK(output.scalar_type() == at::kBFloat16,
                "WASP pair32 currently supports BF16 output");
    TORCH_CHECK(input_scale.scalar_type() == at::kFloat &&
                    weight_scale.scalar_type() == at::kFloat,
                "scales must be float32");
    TORCH_CHECK(m_indices.scalar_type() == at::kInt,
                "m_indices must be int32");
    TORCH_CHECK(input.dim() == 2, "input must be 2D [M,K]");
    TORCH_CHECK(packed_weight.dim() == 7,
                "packed_weight must be 7D");
    TORCH_CHECK(output.dim() == 2, "output must be 2D [M,N]");
    TORCH_CHECK(m_indices.dim() == 1, "m_indices must be 1D");
    TORCH_CHECK(input_scale.dim() == 1 ||
                    (input_scale.dim() == 2 && input_scale.size(1) == 1),
                "input_scale must be 1D [M] or 2D [M,1]");
    TORCH_CHECK(weight_scale.dim() == 2 ||
                    (weight_scale.dim() == 3 && weight_scale.size(2) == 1),
                "weight_scale must be 2D [E,N] or 3D [E,N,1]");
    TORCH_CHECK(packed_weight.size(3) == 2 &&
                    packed_weight.size(4) == 4 &&
                    packed_weight.size(5) == 16 &&
                    packed_weight.size(6) == 16,
                "packed weight trailing dimensions must be [2,4,16,16]");
    TORCH_CHECK(block_m == 256 && block_n == 256 &&
                    (n_loop_num == 0 || n_loop_num == 4),
                "WASP pair32 is compiled for BM=256, BN=256, N_LOOP_NUM=4");

    const int M = static_cast<int>(input.size(0));
    const int K = static_cast<int>(input.size(1));
    const int E = static_cast<int>(packed_weight.size(0));
    const int N = static_cast<int>(packed_weight.size(2)) * 32;
    TORCH_CHECK(packed_weight.size(1) * 64 == K,
                "packed K does not match input K");
    TORCH_CHECK(output.size(0) == M && output.size(1) == N,
                "output must be [M,N]");
    TORCH_CHECK(input_scale.size(0) == M &&
                    weight_scale.size(0) == E &&
                    weight_scale.size(1) == N &&
                    m_indices.numel() == M,
                "scale/index dimensions do not match input");
    TORCH_CHECK(M % GemmTraitsPC::kBlockM == 0 &&
                    N % GemmTraitsPC::kBlockN == 0 &&
                    K % GemmTraitsPC::kStageK == 0,
                "WASP pair32 currently requires M/N divisible by 256 and K by 128");

    DeepGemm_params params{};
    params.a_ptr = reinterpret_cast<void*>(input.data_ptr());
    params.b_ptr = reinterpret_cast<void*>(packed_weight.data_ptr());
    params.d_ptr = reinterpret_cast<void*>(output.data_ptr());
    params.scale_a_ptr = reinterpret_cast<void*>(input_scale.data_ptr());
    params.scale_b_ptr = reinterpret_cast<void*>(weight_scale.data_ptr());
    params.m_indices = m_indices.data_ptr<int32_t>();
    params.m = M;
    params.n = N;
    params.k = K;
    params.a_stride = K;
    params.b_stride = 0;
    params.experts = E;
    params.alpha = 1.0f;
    params.beta = 0.0f;

    if (M == 0 || N == 0) return output;
    TORCH_CHECK(K > 0, "WASP pair32 requires K > 0");
    const dim3 block(GemmTraitsPC::kNThreads, 1, 1);
    const hipStream_t stream = at::cuda::getCurrentHIPStream();
    int device_id = 0;
    hipDeviceProp_t properties{};
    TORCH_CHECK(hipGetDevice(&device_id) == hipSuccess &&
                    hipGetDeviceProperties(&properties, device_id) == hipSuccess,
                "failed to query HIP device properties");
    const int64_t tasks = static_cast<int64_t>(N / GemmTraitsPC::kBlockN)
                        * (M / GemmTraitsPC::kBlockM);
    const unsigned int blocks = static_cast<unsigned int>(
        std::min<int64_t>(tasks, properties.multiProcessorCount));
    hipLaunchKernelGGL((int8_pair32_wasp_persistent_kernel<bhalf_t>),
                       dim3(blocks), block, GemmTraitsPC::kSmemSize, stream,
                       params, tasks);
    return output;
}

}
