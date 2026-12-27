#pragma once

#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>

namespace deep_gemm::mega {

constexpr uint32_t kWarpSize = 64;

// CU capability bitmask for KernelKeyMeta::supported_cu_mask.
constexpr uint32_t kCuMask64     = 1u << 0;
constexpr uint32_t kCuMask72     = 1u << 1;
constexpr uint32_t kCuMaskAny    = 1u << 2;
constexpr uint32_t kCuMask80     = 1u << 3;
constexpr uint32_t kCuMask64Or72 = kCuMask64 | kCuMask72;
constexpr uint32_t kCuMask64Or72Or80 = kCuMask64 | kCuMask72 | kCuMask80;

inline bool cu_mask_matches(uint32_t mask, int num_cus) noexcept {
    if (mask & kCuMaskAny) {
        return true;
    }
    if (num_cus == 64 && (mask & kCuMask64)) {
        return true;
    }
    if (num_cus == 72 && (mask & kCuMask72)) {
        return true;
    }
    if (num_cus == 80 && (mask & kCuMask80)) {
        return true;
    }
    return false;
}

// ---------------------------------------------------------------------------
// Layer 0: Immutable initialization contract (weight packing, scale, buffer)
// ---------------------------------------------------------------------------
enum class DType : uint8_t {
    BF16            = 0,
    FP8_E4M3        = 1,
    INT8            = 2,
    UINT4_PACKED    = 3,
    FP4_E2M1_PACKED = 4,
};

enum class WeightLayout : uint8_t {
    W6_INTERLEAVE8   = 0,  // [E, K/64, N/16, 4, 16, 16], gate/up 8-col interleave (W8A8 Unified)
    FP8_PAIR32_SEP   = 1,  // [E, K/64, N/32, 2, 4, 16, 16], gate/up separated (FP8 Decode)
    FP4_PAIR32_GUPAIR_FAST5 = 2,  // 7D FAST5 weights, paired Gate16/Up16 for L1
    HIPC_N32_TILE256 = 3,  // [E, N, K/2], per-512 [gate256|up256] (W4A8 default)
    HIPC_N32_PLAIN   = 4,  // [E, N, K/2], gate/up separated (W4A8 Small-BM baseline)
    INT4_PAIR32_GUPAIR_FAST3 = 5,  // 7D byte-interleaved INT4, offline lit=0 column order
    HIPC_N32_TILE256_BF8 = 6,  // [E, N, K/2, 1, 1] BF8 Packed8 (WFP4A8 unified Prefill + Decode)
};

enum class ScaleMode : uint8_t {
    CHANNELWISE_FP32       = 0,  // W8A8
    CHANNELWISE_FP32_DIV16 = 1,  // W4A8 (Python passes cached sf / 16)
    CHANNELWISE_FP32_X64_L1_GUPAIR = 2,  // WFP4A8 FAST5 compensation and paired L1 channels
    CHANNELWISE_FP32_DIV16_L1_GUPAIR_Q256 = 3,  // FAST3 compensation, paired logical L1 scales, Q256 L2 activations
};

enum class BufferLayout : uint8_t {
    UNIFIED_FULL    = 0,  // W8A8 Unified full L1 staging pool
    UNIFIED_RING    = 1,  // W8A8 Unified L1 ring-buffer staging pool
    DECODE_PHASED   = 2,  // FP8 Decode & WFP4A8 Decode shared phased buffer
    W4A8_LOCAL_TILE = 3,  // W4A8 local tile/park buffer
    W4A8_DECODE_PHASED = 4,  // W4A8 Decode phased buffer with Q256 activation scales
};

inline const char* to_string(DType dt) noexcept {
    switch (dt) {
        case DType::BF16:            return "bf16";
        case DType::FP8_E4M3:        return "fp8_e4m3";
        case DType::INT8:            return "int8";
        case DType::UINT4_PACKED:    return "uint4_packed";
        case DType::FP4_E2M1_PACKED: return "fp4_e2m1_packed";
    }
    return "unknown";
}

inline const char* to_string(WeightLayout wl) noexcept {
    switch (wl) {
        case WeightLayout::W6_INTERLEAVE8:   return "w6_interleave8";
        case WeightLayout::FP8_PAIR32_SEP:   return "fp8_pair32_sep";
        case WeightLayout::FP4_PAIR32_GUPAIR_FAST5:   return "fp4_pair32_gupair_fast5";
        case WeightLayout::HIPC_N32_TILE256: return "hipc_n32_tile256";
        case WeightLayout::HIPC_N32_PLAIN:   return "hipc_n32_plain";
        case WeightLayout::INT4_PAIR32_GUPAIR_FAST3: return "int4_pair32_gupair_fast3";
        case WeightLayout::HIPC_N32_TILE256_BF8: return "hipc_n32_tile256_bf8";
    }
    return "unknown";
}

inline const char* to_string(ScaleMode sm) noexcept {
    switch (sm) {
        case ScaleMode::CHANNELWISE_FP32:       return "channelwise_fp32";
        case ScaleMode::CHANNELWISE_FP32_DIV16: return "channelwise_fp32_div16";
        case ScaleMode::CHANNELWISE_FP32_X64_L1_GUPAIR: return "channelwise_fp32_x64_l1_gupair";
        case ScaleMode::CHANNELWISE_FP32_DIV16_L1_GUPAIR_Q256: return "channelwise_fp32_div16_l1_gupair_q256";
    }
    return "unknown";
}

inline const char* to_string(BufferLayout bl) noexcept {
    switch (bl) {
        case BufferLayout::UNIFIED_FULL:    return "unified_full";
        case BufferLayout::UNIFIED_RING:    return "unified_ring";
        case BufferLayout::DECODE_PHASED:   return "decode_phased";
        case BufferLayout::W4A8_LOCAL_TILE: return "w4a8_local_tile";
        case BufferLayout::W4A8_DECODE_PHASED: return "w4a8_decode_phased";
    }
    return "unknown";
}

inline DType parse_dtype(std::string_view s) {
    if (s == "bf16")            return DType::BF16;
    if (s == "fp8_e4m3")        return DType::FP8_E4M3;
    if (s == "int8")            return DType::INT8;
    if (s == "uint4_packed")    return DType::UINT4_PACKED;
    if (s == "fp4_e2m1_packed") return DType::FP4_E2M1_PACKED;
    throw std::invalid_argument("Unknown MegaMoE DType: " + std::string(s));
}

inline WeightLayout parse_weight_layout(std::string_view s) {
    if (s == "w6_interleave8")   return WeightLayout::W6_INTERLEAVE8;
    if (s == "fp8_pair32_sep")   return WeightLayout::FP8_PAIR32_SEP;
    if (s == "fp4_pair32_gupair_fast5")   return WeightLayout::FP4_PAIR32_GUPAIR_FAST5;
    if (s == "hipc_n32_tile256") return WeightLayout::HIPC_N32_TILE256;
    if (s == "hipc_n32_plain")   return WeightLayout::HIPC_N32_PLAIN;
    if (s == "int4_pair32_gupair_fast3") return WeightLayout::INT4_PAIR32_GUPAIR_FAST3;
    if (s == "hipc_n32_tile256_bf8") return WeightLayout::HIPC_N32_TILE256_BF8;
    throw std::invalid_argument("Unknown MegaMoE WeightLayout: " + std::string(s));
}

inline ScaleMode parse_scale_mode(std::string_view s) {
    if (s == "channelwise_fp32")       return ScaleMode::CHANNELWISE_FP32;
    if (s == "channelwise_fp32_div16") return ScaleMode::CHANNELWISE_FP32_DIV16;
    if (s == "channelwise_fp32_x64_l1_gupair") return ScaleMode::CHANNELWISE_FP32_X64_L1_GUPAIR;
    if (s == "channelwise_fp32_div16_l1_gupair_q256") return ScaleMode::CHANNELWISE_FP32_DIV16_L1_GUPAIR_Q256;
    throw std::invalid_argument("Unknown MegaMoE ScaleMode: " + std::string(s));
}

inline BufferLayout parse_buffer_layout(std::string_view s) {
    if (s == "unified_full")    return BufferLayout::UNIFIED_FULL;
    if (s == "unified_ring")    return BufferLayout::UNIFIED_RING;
    if (s == "decode_phased")   return BufferLayout::DECODE_PHASED;
    if (s == "w4a8_local_tile") return BufferLayout::W4A8_LOCAL_TILE;
    if (s == "w4a8_decode_phased") return BufferLayout::W4A8_DECODE_PHASED;
    throw std::invalid_argument("Unknown MegaMoE BufferLayout: " + std::string(s));
}

template <
    DType        kAct_,
    DType        kWeight_,
    WeightLayout kWLayout_,
    ScaleMode    kScale_,
    BufferLayout kBLayout_
>
struct QuantContract {
    static constexpr DType        kAct     = kAct_;
    static constexpr DType        kWeight  = kWeight_;
    static constexpr WeightLayout kWLayout = kWLayout_;
    static constexpr ScaleMode    kScale   = kScale_;
    static constexpr BufferLayout kBLayout = kBLayout_;
};

// Convenience contract alias for WFP4A8 Decode (unified BF8 Packed8 weight layout with Prefill).
using Wfp4a8DecodeContract = QuantContract<
    DType::FP8_E4M3,
    DType::FP4_E2M1_PACKED,
    WeightLayout::HIPC_N32_TILE256_BF8,
    ScaleMode::CHANNELWISE_FP32,
    BufferLayout::DECODE_PHASED>;

namespace wfp4a8 {
constexpr uint32_t kWfp4a8DecodeMaxRanks = 8;
constexpr uint32_t kWfp4a8DecodeMaxExpertsPerRank = 128;
constexpr uint32_t kWfp4a8DecodeMaxTopK = 32;
constexpr uint32_t kWfp4a8DecodeMaxHidden = 16384;
constexpr uint32_t kWfp4a8DecodeMaxIH = 8192;
}  // namespace wfp4a8

// ---------------------------------------------------------------------------
// Layer 1: Flat ProblemSpec (kEPR=0, kNR=0 => topology-agnostic generic kernel)
// ---------------------------------------------------------------------------
template <uint32_t kTopK_, uint32_t kHidden_, uint32_t kIH_,
          uint32_t kEPR_ = 0, uint32_t kNR_ = 0>
struct ProblemSpec {
    static constexpr uint32_t kTopK   = kTopK_;
    static constexpr uint32_t kHidden = kHidden_;
    static constexpr uint32_t kIH     = kIH_;
    static constexpr uint32_t kEPR    = kEPR_;
    static constexpr uint32_t kNR     = kNR_;

    static_assert((kEPR == 0 && kNR == 0) || (kEPR > 0 && kNR > 0),
                  "ProblemSpec: kEPR and kNR must either both be 0 (generic) or both be positive");
};

// ---------------------------------------------------------------------------
// Layer 2: Structured KernelDescriptor (20-byte constexpr POD)
//   - Single source of truth for compile-time fused-MoE microarchitecture
//   - Deterministic FNV-1a 64-bit kSpecHash for O(1) C++ lookup & AOT pruning
//   - Bijective canonical kernel_id:
//       <schedule>.m<BM>k<BK>_n<L1BN>x<L2BN>_w<WARPS>_s<STAGES>_c<OCC>[_pin<P>][_g<QG>][_<TAIL>][_<TRAITS>]
// ---------------------------------------------------------------------------
enum class ExecSchedule : uint8_t {
    DECODE_PHASED = 0,  // Whole-grid phase barrier + source-driven scatter (W8A8 Decode)
    SPLIT_LL      = 1,  // Persistent warp-specialized pull/math, rowwise L2 quant (W8A8 Unified LL)
    SPLIT_HT      = 2,  // Persistent warp-specialized pull/math, groupwise L2 quant (W8A8 Unified HT)
    W4A8_SMEM     = 3,  // W4A8 small-BM smem L2 staging, rowwise quant
    W4A8_LOCAL    = 4,  // W4A8 high-occupancy local-buffer L2 tile + park staging, groupwise quant
    WFP4A8_DECODE = 5,  // Source-driven dispatch and dynamic L1/quant/L2 pipeline
    W4A8_DECODE_PHASED = 6,  // INT8/FAST3 Decode with Q256 L1-to-L2 readiness
    W4A8_DECODE_PDL = 7,  // W4A8 Decode split across dependent launches
};

enum class L1TailMode : uint8_t {
    STANDARD      = 0,  // Uniform tile loop / default tail
    TAIL_ALL_WARP = 1,  // Non-uniform fragment split across all math warps ("_tail12")
    MIX_WIDE4     = 2,  // 4 wide 768-col tiles + 2 standard 512-col tiles ("_mix4")
};

enum ScheduleTrait : uint32_t {
    kTraitNone           = 0u,
    kTraitPackScatter    = 1u << 0,  // Decode: packed-row scatter ("_ps")
    kTraitFuseCompletion = 1u << 1,  // Decode: fused completion ("_fc")
    kTraitPackFused      = kTraitPackScatter | kTraitFuseCompletion,  // ("_pf")
};

inline const char* to_string(ExecSchedule sched) noexcept {
    switch (sched) {
        case ExecSchedule::DECODE_PHASED: return "decode_phased";
        case ExecSchedule::SPLIT_LL:      return "split_ll";
        case ExecSchedule::SPLIT_HT:      return "split_ht";
        case ExecSchedule::W4A8_SMEM:     return "w4a8_smem";
        case ExecSchedule::W4A8_LOCAL:    return "w4a8_local";
        case ExecSchedule::WFP4A8_DECODE: return "wfp4a8_decode";
        case ExecSchedule::W4A8_DECODE_PHASED: return "w4a8_decode_phased";
        case ExecSchedule::W4A8_DECODE_PDL: return "w4a8_decode_pdl";
    }
    return "unknown";
}

inline ExecSchedule parse_exec_schedule(std::string_view s) {
    if (s == "decode_phased") return ExecSchedule::DECODE_PHASED;
    if (s == "split_ll")      return ExecSchedule::SPLIT_LL;
    if (s == "split_ht")      return ExecSchedule::SPLIT_HT;
    if (s == "w4a8_smem")     return ExecSchedule::W4A8_SMEM;
    if (s == "w4a8_local")    return ExecSchedule::W4A8_LOCAL;
    if (s == "wfp4a8_decode") return ExecSchedule::WFP4A8_DECODE;
    if (s == "w4a8_decode_phased") return ExecSchedule::W4A8_DECODE_PHASED;
    if (s == "w4a8_decode_pdl") return ExecSchedule::W4A8_DECODE_PDL;
    throw std::invalid_argument("Unknown MegaMoE ExecSchedule: " + std::string(s));
}

inline const char* to_string(L1TailMode mode) noexcept {
    switch (mode) {
        case L1TailMode::STANDARD:      return "standard";
        case L1TailMode::TAIL_ALL_WARP: return "tail12";
        case L1TailMode::MIX_WIDE4:     return "mix4";
    }
    return "unknown";
}

struct KernelDescriptor {
    ExecSchedule schedule      = ExecSchedule::SPLIT_HT;
    uint16_t     bm            = 0;
    uint16_t     bk            = 0;
    uint16_t     l1_bn         = 0;
    uint16_t     l2_bn         = 0;
    uint8_t      total_warps   = 0;
    uint8_t      l1_math_warps = 0;
    uint8_t      l2_math_warps = 0;
    uint8_t      l1_stages     = 2;
    uint8_t      l2_stages     = 2;
    uint8_t      ctas_per_cu   = 1;
    uint8_t      pin_warps     = 0;  // 0 => equals total_warps
    uint16_t     quant_group   = 0;  // 0 => per-token rowwise; >0 => groupwise cols
    L1TailMode   l1_tail_mode  = L1TailMode::STANDARD;
    uint32_t     traits        = kTraitNone;

    constexpr uint8_t canonical_pin_warps() const noexcept {
        return (pin_warps == total_warps) ? 0u : pin_warps;
    }

    constexpr bool operator==(const KernelDescriptor& o) const noexcept {
        return schedule == o.schedule &&
               bm == o.bm &&
               bk == o.bk &&
               l1_bn == o.l1_bn &&
               l2_bn == o.l2_bn &&
               total_warps == o.total_warps &&
               l1_math_warps == o.l1_math_warps &&
               l2_math_warps == o.l2_math_warps &&
               l1_stages == o.l1_stages &&
               l2_stages == o.l2_stages &&
               ctas_per_cu == o.ctas_per_cu &&
               canonical_pin_warps() == o.canonical_pin_warps() &&
               quant_group == o.quant_group &&
               l1_tail_mode == o.l1_tail_mode &&
               traits == o.traits;
    }

    constexpr bool operator!=(const KernelDescriptor& o) const noexcept {
        return !(*this == o);
    }
};

constexpr uint64_t hash_kernel_descriptor(const KernelDescriptor& d) noexcept {
    uint64_t h = 14695981039346656037ULL;
    auto mix = [&](uint64_t v) {
        h ^= v;
        h *= 1099511628211ULL;
    };
    mix(static_cast<uint64_t>(d.schedule));
    mix(d.bm);
    mix(d.bk);
    mix(d.l1_bn);
    mix(d.l2_bn);
    mix(d.total_warps);
    mix(d.l1_math_warps);
    mix(d.l2_math_warps);
    mix(d.l1_stages);
    mix(d.l2_stages);
    mix(d.ctas_per_cu);
    mix(d.canonical_pin_warps());
    mix(d.quant_group);
    mix(static_cast<uint64_t>(d.l1_tail_mode));
    mix(d.traits);
    return h;
}

// Deterministic bijective formatting & parsing (implemented in mega_moe_registry.cu).
std::string format_kernel_id(const KernelDescriptor& d);
KernelDescriptor parse_kernel_id(std::string_view kernel_id);

// ---------------------------------------------------------------------------
// Minimal GEMM TileSpec base + precision subclasses (zero-intrusion with .cuh)
// ---------------------------------------------------------------------------
struct TileSpecTag {};

template <
    uint32_t kBM_,
    uint32_t kBK_,
    uint32_t kL1BN_,
    uint32_t kL2BN_,
    uint32_t kTotalWarps_,
    uint32_t kPipeStage_ = 2,
    uint32_t kCTAsPerCU_ = 1
>
struct BaseGemmTileSpec : TileSpecTag {
    static constexpr uint32_t kBM         = kBM_;
    static constexpr uint32_t kBK         = kBK_;
    static constexpr uint32_t kL1BN       = kL1BN_;
    static constexpr uint32_t kL2BN       = kL2BN_;
    static constexpr uint32_t kTotalWarps = kTotalWarps_;
    static constexpr uint32_t kPipeStage  = kPipeStage_;
    static constexpr uint32_t kCTAsPerCU  = kCTAsPerCU_;
    static constexpr uint32_t kNumThreads = kTotalWarps * kWarpSize;

    static_assert(kL1BN % 16 == 0 && kL2BN % 16 == 0,
                  "Tile N must align to 16-col MFMA fragment");
    static_assert(kCTAsPerCU >= 1 && kCTAsPerCU <= 8,
                  "Invalid CTAsPerCU");
};

// WFP4A8 Decode: directly inherits BaseGemmTileSpec & exports canonical kDesc/kSpecHash.
template <uint32_t kBM_, uint32_t kL1BN_, uint32_t kL2BN_,
          uint32_t kTW_ = 4, uint32_t kCTAs_ = 3>
struct Wfp4a8DecodeTileSpec : BaseGemmTileSpec<kBM_, 128, kL1BN_, kL2BN_, kTW_, 2, kCTAs_> {
    static constexpr KernelDescriptor kDesc{
        ExecSchedule::WFP4A8_DECODE,
        static_cast<uint16_t>(kBM_), 128,
        static_cast<uint16_t>(kL1BN_), static_cast<uint16_t>(kL2BN_),
        static_cast<uint8_t>(kTW_), static_cast<uint8_t>(kTW_), static_cast<uint8_t>(kTW_),
        2, 2,
        static_cast<uint8_t>(kCTAs_),
        0,
        0,
        L1TailMode::STANDARD,
        kTraitNone,
    };
    static constexpr uint64_t kSpecHash = hash_kernel_descriptor(kDesc);
};

// W8A8 FP8 Decode subclass.
template <uint32_t kBM_, uint32_t kL1BN_, uint32_t kL2BN_, uint32_t kTW_, uint32_t kCTAs_,
          bool kPackScatter_ = true, bool kFuseCompletion_ = true>
struct W8a8DecodeTileSpec
    : BaseGemmTileSpec<kBM_, 128, kL1BN_, kL2BN_, kTW_, 2, kCTAs_> {
    static constexpr bool kPackScatter    = kPackScatter_;
    static constexpr bool kFuseCompletion = kFuseCompletion_;
    static constexpr uint32_t kTraits =
        (kPackScatter_ ? kTraitPackScatter : 0u) |
        (kFuseCompletion_ ? kTraitFuseCompletion : 0u);
    static constexpr KernelDescriptor kDesc{
        ExecSchedule::DECODE_PHASED,
        static_cast<uint16_t>(kBM_), 128,
        static_cast<uint16_t>(kL1BN_), static_cast<uint16_t>(kL2BN_),
        static_cast<uint8_t>(kTW_), static_cast<uint8_t>(kTW_), static_cast<uint8_t>(kTW_),
        2, 2,
        static_cast<uint8_t>(kCTAs_),
        0,
        0,
        L1TailMode::STANDARD,
        kTraits,
    };
    static constexpr uint64_t kSpecHash = hash_kernel_descriptor(kDesc);
};

// W4A8 subclass: tile256/plain belongs to Layer 0 WeightLayout, not TileSpec.
// kL1NGroup_=0 => rowwise per-token quant (Small-BM); >=1 => groupwise 256*kL1NGroup_.
template <ExecSchedule kSched_, uint32_t kBM_, uint32_t kTW_, uint32_t kCTAs_,
          uint32_t kL1NGroup_ = 0, uint32_t kNWavesPin_ = 0>
struct W4a8TileSpec
    : BaseGemmTileSpec<kBM_, 64, 512, 512, kTW_, 2, kCTAs_> {
    static constexpr uint32_t kL1NGroup  = (kL1NGroup_ == 0) ? 1u : kL1NGroup_;
    static constexpr uint32_t kNWavesPin = (kNWavesPin_ == 0) ? kTW_ : kNWavesPin_;
    static constexpr uint16_t kQGroup    = static_cast<uint16_t>(256u * kL1NGroup_);
    static constexpr KernelDescriptor kDesc{
        kSched_,
        static_cast<uint16_t>(kBM_), 64,
        512, 512,
        static_cast<uint8_t>(kTW_), static_cast<uint8_t>(kTW_), static_cast<uint8_t>(kTW_),
        2, 2,
        static_cast<uint8_t>(kCTAs_),
        static_cast<uint8_t>(kNWavesPin_ == kTW_ ? 0u : kNWavesPin_),
        kQGroup,
        L1TailMode::STANDARD,
        kTraitNone,
    };
    static constexpr uint64_t kSpecHash = hash_kernel_descriptor(kDesc);
};

// W8A8 Unified subclass (shared by FP8 and INT8).
template <ExecSchedule kSched_, uint32_t kBM_, uint32_t kBK_,
          uint32_t kL1BN_, uint32_t kL2BN_,
          uint32_t kTW_, uint32_t kL1MW_, uint32_t kL2MW_,
          uint32_t kL1Pipe_ = 2, uint32_t kL2Pipe_ = 2,
          uint16_t kL2QGroup_ = 0,
          L1TailMode kTailMode_ = L1TailMode::STANDARD>
struct W8a8UnifiedTileSpec
    : BaseGemmTileSpec<kBM_, kBK_, kL1BN_, kL2BN_, kTW_, kL1Pipe_, 1> {
    static constexpr uint32_t   kL1MathWarps = kL1MW_;
    static constexpr uint32_t   kL2MathWarps = kL2MW_;
    static constexpr uint32_t   kL2PipeStage = kL2Pipe_;
    static constexpr uint16_t   kL2QuantGroup = kL2QGroup_;
    static constexpr L1TailMode kTailMode    = kTailMode_;
    static_assert(kL1MathWarps <= kTW_ && kL2MathWarps <= kTW_,
                  "MathWarps must not exceed TotalWarps");
    static constexpr KernelDescriptor kDesc{
        kSched_,
        static_cast<uint16_t>(kBM_), static_cast<uint16_t>(kBK_),
        static_cast<uint16_t>(kL1BN_), static_cast<uint16_t>(kL2BN_),
        static_cast<uint8_t>(kTW_), static_cast<uint8_t>(kL1MW_), static_cast<uint8_t>(kL2MW_),
        static_cast<uint8_t>(kL1Pipe_), static_cast<uint8_t>(kL2Pipe_),
        1,
        0,
        kL2QGroup_,
        kTailMode_,
        kTraitNone,
    };
    static constexpr uint64_t kSpecHash = hash_kernel_descriptor(kDesc);
};

}  // namespace deep_gemm::mega
