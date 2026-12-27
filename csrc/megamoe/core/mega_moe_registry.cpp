#include "mega_moe_registry.h"

#include <charconv>
#include <functional>
#include <sstream>

#ifndef DG_MEGA_STANDALONE_TEST
#include <torch/python.h>
#endif

namespace deep_gemm::mega {

namespace {

inline void hash_combine(size_t& seed, size_t val) noexcept {
    seed ^= val + 0x9e3779b97f4a7c15ULL + (seed << 6) + (seed >> 2);
}

uint32_t parse_u32_strict(std::string_view sv, std::string_view ctx) {
    if (sv.empty()) {
        throw std::invalid_argument("Empty integer token in kernel_id: " + std::string(ctx));
    }
    uint32_t val = 0;
    const auto [ptr, ec] = std::from_chars(sv.data(), sv.data() + sv.size(), val);
    if (ec != std::errc{} || ptr != sv.data() + sv.size()) {
        throw std::invalid_argument("Invalid integer token '" + std::string(sv) +
                                    "' in kernel_id: " + std::string(ctx));
    }
    return val;
}

std::vector<std::string_view> split_sv(std::string_view sv, char delim) {
    std::vector<std::string_view> parts;
    size_t start = 0;
    while (start <= sv.size()) {
        const size_t pos = sv.find(delim, start);
        if (pos == std::string_view::npos) {
            parts.push_back(sv.substr(start));
            break;
        }
        parts.push_back(sv.substr(start, pos - start));
        start = pos + 1;
    }
    return parts;
}

}  // namespace

// ---------------------------------------------------------------------------
// Bijective canonical kernel_id formatting & parsing
// Format:
//   <schedule>.m<BM>k<BK>_n<L1BN>x<L2BN>_w<TW>[m<L1MW>x<L2MW>]_s<L1S>[x<L2S>]_c<OCC>[_pin<P>][_g<QG>][_<TAIL>][_<TRAITS>]
// ---------------------------------------------------------------------------
std::string format_kernel_id(const KernelDescriptor& d) {
    std::ostringstream oss;
    oss << to_string(d.schedule) << ".m" << d.bm << "k" << d.bk
        << "_n" << d.l1_bn << "x" << d.l2_bn
        << "_w" << static_cast<unsigned>(d.total_warps);
    if (d.l1_math_warps != d.total_warps || d.l2_math_warps != d.total_warps) {
        oss << "m" << static_cast<unsigned>(d.l1_math_warps)
            << "x" << static_cast<unsigned>(d.l2_math_warps);
    }
    oss << "_s" << static_cast<unsigned>(d.l1_stages);
    if (d.l1_stages != d.l2_stages) {
        oss << "x" << static_cast<unsigned>(d.l2_stages);
    }
    oss << "_c" << static_cast<unsigned>(d.ctas_per_cu);

    const uint8_t pin = d.canonical_pin_warps();
    if (pin != 0) {
        oss << "_pin" << static_cast<unsigned>(pin);
    }
    if (d.quant_group > 0) {
        oss << "_g" << d.quant_group;
    }
    if (d.l1_tail_mode == L1TailMode::TAIL_ALL_WARP) {
        oss << "_tail12";
    } else if (d.l1_tail_mode == L1TailMode::MIX_WIDE4) {
        oss << "_mix4";
    }
    if ((d.traits & kTraitPackFused) == kTraitPackFused) {
        oss << "_pf";
    } else if (d.traits & kTraitPackScatter) {
        oss << "_ps";
    } else if (d.traits & kTraitFuseCompletion) {
        oss << "_fc";
    }
    return oss.str();
}

KernelDescriptor parse_kernel_id(std::string_view kernel_id) {
    const size_t dot = kernel_id.find('.');
    if (dot == std::string_view::npos || dot == 0 || dot + 1 >= kernel_id.size()) {
        throw std::invalid_argument("Malformed kernel_id (missing '<schedule>.<body>'): " +
                                    std::string(kernel_id));
    }

    KernelDescriptor d{};
    d.schedule = parse_exec_schedule(kernel_id.substr(0, dot));
    const auto tokens = split_sv(kernel_id.substr(dot + 1), '_');
    if (tokens.size() < 5) {
        throw std::invalid_argument("Malformed kernel_id (expected >= 5 core tokens): " +
                                    std::string(kernel_id));
    }

    // Token 0: m<BM>k<BK>
    {
        const auto t = tokens[0];
        const size_t kpos = t.find('k');
        if (t.empty() || t[0] != 'm' || kpos == std::string_view::npos || kpos <= 1) {
            throw std::invalid_argument("Expected 'm<BM>k<BK>' in kernel_id: " +
                                        std::string(kernel_id));
        }
        d.bm = static_cast<uint16_t>(parse_u32_strict(t.substr(1, kpos - 1), kernel_id));
        d.bk = static_cast<uint16_t>(parse_u32_strict(t.substr(kpos + 1), kernel_id));
    }

    // Token 1: n<L1BN>x<L2BN>
    {
        const auto t = tokens[1];
        const size_t xpos = t.find('x');
        if (t.empty() || t[0] != 'n' || xpos == std::string_view::npos || xpos <= 1) {
            throw std::invalid_argument("Expected 'n<L1BN>x<L2BN>' in kernel_id: " +
                                        std::string(kernel_id));
        }
        d.l1_bn = static_cast<uint16_t>(parse_u32_strict(t.substr(1, xpos - 1), kernel_id));
        d.l2_bn = static_cast<uint16_t>(parse_u32_strict(t.substr(xpos + 1), kernel_id));
    }

    // Token 2: w<TW> or w<TW>m<L1MW>x<L2MW>
    {
        const auto t = tokens[2];
        if (t.empty() || t[0] != 'w') {
            throw std::invalid_argument("Expected 'w<TW>[m<L1MW>x<L2MW>]' in kernel_id: " +
                                        std::string(kernel_id));
        }
        const size_t mpos = t.find('m');
        if (mpos == std::string_view::npos) {
            const uint8_t tw = static_cast<uint8_t>(parse_u32_strict(t.substr(1), kernel_id));
            d.total_warps   = tw;
            d.l1_math_warps = tw;
            d.l2_math_warps = tw;
        } else {
            const size_t xpos = t.find('x', mpos + 1);
            if (xpos == std::string_view::npos) {
                throw std::invalid_argument("Expected 'w<TW>m<L1MW>x<L2MW>' in kernel_id: " +
                                            std::string(kernel_id));
            }
            d.total_warps   = static_cast<uint8_t>(parse_u32_strict(t.substr(1, mpos - 1), kernel_id));
            d.l1_math_warps = static_cast<uint8_t>(parse_u32_strict(t.substr(mpos + 1, xpos - mpos - 1), kernel_id));
            d.l2_math_warps = static_cast<uint8_t>(parse_u32_strict(t.substr(xpos + 1), kernel_id));
        }
    }

    // Token 3: s<L1S> or s<L1S>x<L2S>
    {
        const auto t = tokens[3];
        if (t.empty() || t[0] != 's') {
            throw std::invalid_argument("Expected 's<L1S>[x<L2S>]' in kernel_id: " +
                                        std::string(kernel_id));
        }
        const size_t xpos = t.find('x');
        if (xpos == std::string_view::npos) {
            const uint8_t st = static_cast<uint8_t>(parse_u32_strict(t.substr(1), kernel_id));
            d.l1_stages = st;
            d.l2_stages = st;
        } else {
            d.l1_stages = static_cast<uint8_t>(parse_u32_strict(t.substr(1, xpos - 1), kernel_id));
            d.l2_stages = static_cast<uint8_t>(parse_u32_strict(t.substr(xpos + 1), kernel_id));
        }
    }

    // Token 4: c<OCC>
    {
        const auto t = tokens[4];
        if (t.empty() || t[0] != 'c') {
            throw std::invalid_argument("Expected 'c<OCC>' in kernel_id: " +
                                        std::string(kernel_id));
        }
        d.ctas_per_cu = static_cast<uint8_t>(parse_u32_strict(t.substr(1), kernel_id));
    }

    // Optional tail tokens
    for (size_t i = 5; i < tokens.size(); ++i) {
        const auto t = tokens[i];
        if (t.size() > 3 && t.substr(0, 3) == "pin") {
            const uint8_t p = static_cast<uint8_t>(parse_u32_strict(t.substr(3), kernel_id));
            d.pin_warps = (p == d.total_warps) ? 0u : p;
        } else if (t.size() > 1 && t[0] == 'g') {
            d.quant_group = static_cast<uint16_t>(parse_u32_strict(t.substr(1), kernel_id));
        } else if (t == "tail12") {
            d.l1_tail_mode = L1TailMode::TAIL_ALL_WARP;
        } else if (t == "mix4") {
            d.l1_tail_mode = L1TailMode::MIX_WIDE4;
        } else if (t == "pf") {
            d.traits |= kTraitPackFused;
        } else if (t == "ps") {
            d.traits |= kTraitPackScatter;
        } else if (t == "fc") {
            d.traits |= kTraitFuseCompletion;
        } else {
            throw std::invalid_argument("Unknown modifier token '" + std::string(t) +
                                        "' in kernel_id: " + std::string(kernel_id));
        }
    }
    return d;
}

size_t KernelRegistry::NumericEntryKeyHash::operator()(const NumericEntryKey& k) const noexcept {
    size_t seed = static_cast<size_t>(k.spec_hash);
    hash_combine(seed, static_cast<size_t>(k.buffer_layout));
    hash_combine(seed, static_cast<size_t>(k.topk));
    hash_combine(seed, static_cast<size_t>(k.hidden));
    hash_combine(seed, static_cast<size_t>(k.ih));
    hash_combine(seed, static_cast<size_t>(k.epr));
    hash_combine(seed, static_cast<size_t>(k.nr));
    return seed;
}

#if DG_MEGA_MEGAMOE_WFP4A8
void register_wfp4a8_decode_kernels(KernelRegistry& registry);
#endif

KernelRegistry& KernelRegistry::instance() {
#if DG_MEGA_MEGAMOE_WFP4A8
    static KernelRegistry registry = [] {
        KernelRegistry kernels;
        register_wfp4a8_decode_kernels(kernels);
        return kernels;
    }();
#else
    static KernelRegistry registry;
#endif
    return registry;
}

KernelHandle KernelRegistry::register_kernel(KernelKeyMeta meta) {
    TORCH_CHECK(!meta.kernel_id.empty() && meta.spec_hash != 0,
                "KernelRegistry: kernel_id and spec_hash must be initialized via make_kernel_meta");
    TORCH_CHECK(meta.launch != nullptr,
                "KernelRegistry: launch callback must not be null for ", meta.kernel_id);
    TORCH_CHECK(hash_kernel_descriptor(meta.desc) == meta.spec_hash,
                "KernelRegistry: spec_hash mismatch for ", meta.kernel_id);

    NumericEntryKey key{
        meta.spec_hash,
        meta.buffer_layout,
        meta.topk,
        meta.hidden,
        meta.ih,
        meta.epr,
        meta.nr,
    };
    TORCH_CHECK(index_.find(key) == index_.end(),
                "KernelRegistry: duplicate registration for kernel_id=", meta.kernel_id,
                ", buffer_layout=", to_string(meta.buffer_layout),
                ", shape=(", meta.topk, ",", meta.hidden, ",", meta.ih,
                ",", meta.epr, ",", meta.nr, ")");

    const KernelHandle handle = static_cast<KernelHandle>(kernels_.size());
    kernels_.push_back(std::move(meta));
    index_.emplace(key, handle);
    return handle;
}

std::vector<std::pair<KernelHandle, const KernelKeyMeta*>> KernelRegistry::query_candidates(
    DType act, DType weight, WeightLayout wlayout, BufferLayout blayout,
    uint32_t topk, uint32_t hidden, uint32_t ih,
    uint32_t epr, uint32_t nr, int num_cus) const {
    std::vector<std::pair<KernelHandle, const KernelKeyMeta*>> exact_matches;
    std::vector<std::pair<KernelHandle, const KernelKeyMeta*>> generic_topo_matches;
    std::vector<std::pair<KernelHandle, const KernelKeyMeta*>> generic_shape_matches;

    for (size_t i = 0; i < kernels_.size(); ++i) {
        const auto& m = kernels_[i];
        if (m.act_dtype != act ||
            m.weight_dtype != weight ||
            m.weight_layout != wlayout ||
            m.buffer_layout != blayout ||
            !cu_mask_matches(m.supported_cu_mask, num_cus)) {
            continue;
        }
        const KernelHandle handle = static_cast<KernelHandle>(i);
        const bool exact_shape = (m.topk == topk && m.hidden == hidden && m.ih == ih);
        const bool wildcard_shape = (m.topk == 0 && m.hidden == 0 && m.ih == 0);
        if (exact_shape) {
            if (epr > 0 && nr > 0 && m.epr == epr && m.nr == nr) {
                exact_matches.emplace_back(handle, &m);
            } else if (m.epr == 0 && m.nr == 0) {
                generic_topo_matches.emplace_back(handle, &m);
            }
        } else if (wildcard_shape && m.epr == 0 && m.nr == 0) {
            const bool l1_ok = (m.desc.l1_bn == 0 || ih == 0 || ((2u * ih) % m.desc.l1_bn == 0u));
            const bool l2_ok = (m.desc.l2_bn == 0 || hidden == 0 || (hidden % m.desc.l2_bn == 0u));
            if (l1_ok && l2_ok) {
                generic_shape_matches.emplace_back(handle, &m);
            }
        }
    }
    if (!exact_matches.empty()) {
        return exact_matches;
    }
    if (!generic_topo_matches.empty()) {
        return generic_topo_matches;
    }
    return generic_shape_matches;
}

KernelHandle KernelRegistry::resolve_by_hash(
    uint64_t spec_hash, BufferLayout blayout,
    uint32_t topk, uint32_t hidden, uint32_t ih,
    uint32_t epr, uint32_t nr) const noexcept {
    NumericEntryKey exact_key{spec_hash, blayout, topk, hidden, ih, epr, nr};
    auto it = index_.find(exact_key);
    if (it != index_.end()) {
        return it->second;
    }
    if (epr != 0 || nr != 0) {
        NumericEntryKey generic_topo_key{spec_hash, blayout, topk, hidden, ih, 0, 0};
        it = index_.find(generic_topo_key);
        if (it != index_.end()) {
            return it->second;
        }
    }
    if (topk != 0 || hidden != 0 || ih != 0) {
        NumericEntryKey generic_shape_key{spec_hash, blayout, 0, 0, 0, 0, 0};
        it = index_.find(generic_shape_key);
        if (it != index_.end()) {
            return it->second;
        }
    }
    return kInvalidKernelHandle;
}

KernelHandle KernelRegistry::resolve(
    std::string_view kernel_id, BufferLayout blayout,
    uint32_t topk, uint32_t hidden, uint32_t ih,
    uint32_t epr, uint32_t nr) const {
    const KernelDescriptor d = parse_kernel_id(kernel_id);
    return resolve_by_hash(hash_kernel_descriptor(d), blayout, topk, hidden, ih, epr, nr);
}

const KernelKeyMeta* KernelRegistry::get_meta(KernelHandle handle) const noexcept {
    if (handle < 0 || static_cast<size_t>(handle) >= kernels_.size()) {
        return nullptr;
    }
    return &kernels_[static_cast<size_t>(handle)];
}

void KernelRegistry::launch(KernelHandle handle,
                            const MegaMoeTensorArgs& args,
                            const LaunchConfig& rt,
                            int num_cus,
                            hipStream_t stream) const {
    const KernelKeyMeta* meta = get_meta(handle);
    TORCH_CHECK(meta != nullptr, "KernelRegistry: invalid kernel handle ", handle);
    TORCH_CHECK(cu_mask_matches(meta->supported_cu_mask, num_cus),
                "KernelRegistry: kernel ", meta->kernel_id,
                " does not support num_cus=", num_cus);
    if (meta->supports_runtime != nullptr) {
        TORCH_CHECK(meta->supports_runtime(args, rt, num_cus),
                    "KernelRegistry: kernel ", meta->kernel_id,
                    " rejected runtime LaunchConfig");
    }
    meta->launch(args, rt, num_cus, stream);
}

#ifndef DG_MEGA_STANDALONE_TEST
namespace {

LaunchConfig build_launch_config_from_dict(const std::string& quant_mode,
                                           const pybind11::dict& rt_dict) {
    LaunchConfig cfg{};
    if (rt_dict.contains("ctas_per_cu")) {
        cfg.ctas_per_cu = pybind11::cast<int32_t>(rt_dict["ctas_per_cu"]);
    }
    if (rt_dict.contains("grid_size")) {
        cfg.grid_size = pybind11::cast<int32_t>(rt_dict["grid_size"]);
    }
    if (rt_dict.contains("num_dispatch_ctas")) {
        cfg.num_dispatch_ctas = pybind11::cast<int32_t>(rt_dict["num_dispatch_ctas"]);
    }
    if (quant_mode == "w4a8") {
        W4a8ExtraLaunch extra{};
        if (rt_dict.contains("prepull_experts")) {
            extra.prepull_experts = pybind11::cast<int32_t>(rt_dict["prepull_experts"]);
        }
        if (rt_dict.contains("pull_ctas")) {
            extra.pull_ctas = pybind11::cast<int32_t>(rt_dict["pull_ctas"]);
        }
        if (rt_dict.contains("use_cached_control")) {
            extra.use_cached_control = static_cast<int8_t>(
                pybind11::cast<int32_t>(rt_dict["use_cached_control"]));
        }
        cfg.extra = extra;
    } else if (quant_mode == "wfp4a8") {
        Wfp4a8DecodeExtraLaunch extra{};
        if (rt_dict.contains("overlap_threshold")) {
            extra.overlap_threshold = pybind11::cast<int32_t>(rt_dict["overlap_threshold"]);
        }
        if (rt_dict.contains("pull_blocks")) {
            extra.pull_blocks = pybind11::cast<int32_t>(rt_dict["pull_blocks"]);
        }
        if (rt_dict.contains("split_k_threshold")) {
            extra.split_k_threshold = pybind11::cast<int32_t>(rt_dict["split_k_threshold"]);
        }
        cfg.extra = extra;
    } else {
        cfg.extra = NoExtraLaunch{};
    }
    return cfg;
}

pybind11::dict launch_config_to_dict(const LaunchConfig& cfg) {
    pybind11::dict d;
    if (cfg.ctas_per_cu != 0) {
        d["ctas_per_cu"] = cfg.ctas_per_cu;
    }
    if (cfg.grid_size != 0) {
        d["grid_size"] = cfg.grid_size;
    }
    if (cfg.num_dispatch_ctas != 0) {
        d["num_dispatch_ctas"] = cfg.num_dispatch_ctas;
    }
    if (const auto* w4a8 = std::get_if<W4a8ExtraLaunch>(&cfg.extra)) {
        if (w4a8->prepull_experts >= 0) {
            d["prepull_experts"] = w4a8->prepull_experts;
        }
        if (w4a8->pull_ctas >= 0) {
            d["pull_ctas"] = w4a8->pull_ctas;
        }
        if (w4a8->use_cached_control >= 0) {
            d["use_cached_control"] = static_cast<int32_t>(w4a8->use_cached_control);
        }
    } else if (const auto* wfp = std::get_if<Wfp4a8DecodeExtraLaunch>(&cfg.extra)) {
        if (wfp->overlap_threshold > 0) {
            d["overlap_threshold"] = wfp->overlap_threshold;
        }
        if (wfp->pull_blocks > 0) {
            d["pull_blocks"] = wfp->pull_blocks;
        }
        if (wfp->split_k_threshold != 0) {
            d["split_k_threshold"] = wfp->split_k_threshold;
        }
    }
    return d;
}

pybind11::dict descriptor_to_dict(const KernelDescriptor& d) {
    pybind11::dict s;
    s["schedule"]      = to_string(d.schedule);
    s["bm"]            = d.bm;
    s["bk"]            = d.bk;
    s["l1_bn"]         = d.l1_bn;
    s["l2_bn"]         = d.l2_bn;
    s["total_warps"]   = d.total_warps;
    s["l1_math_warps"] = d.l1_math_warps;
    s["l2_math_warps"] = d.l2_math_warps;
    s["l1_stages"]     = d.l1_stages;
    s["l2_stages"]     = d.l2_stages;
    s["ctas_per_cu"]   = d.ctas_per_cu;
    s["pin_warps"]     = d.canonical_pin_warps();
    s["quant_group"]   = d.quant_group;
    s["l1_tail_mode"]  = to_string(d.l1_tail_mode);
    s["traits"]        = d.traits;
    return s;
}

pybind11::dict list_mega_moe_kernels_py(
    const std::string& act_dtype,
    const std::string& weight_dtype,
    const std::string& weight_layout,
    const std::string& buffer_layout,
    uint32_t topk,
    uint32_t hidden,
    uint32_t ih,
    uint32_t epr,
    uint32_t nr,
    int num_cus) {
    const auto candidates = KernelRegistry::instance().query_candidates(
        parse_dtype(act_dtype),
        parse_dtype(weight_dtype),
        parse_weight_layout(weight_layout),
        parse_buffer_layout(buffer_layout),
        topk, hidden, ih, epr, nr, num_cus);

    pybind11::dict result;
    for (const auto& [handle, meta] : candidates) {
        pybind11::dict entry;
        entry["handle"]            = handle;
        entry["spec_hash"]         = meta->spec_hash;
        entry["kernel_id"]         = meta->kernel_id;
        entry["schedule"]          = to_string(meta->desc.schedule);
        entry["spec"]              = descriptor_to_dict(meta->desc);
        entry["act_dtype"]         = to_string(meta->act_dtype);
        entry["weight_dtype"]      = to_string(meta->weight_dtype);
        entry["weight_layout"]     = to_string(meta->weight_layout);
        entry["scale_mode"]        = to_string(meta->scale_mode);
        entry["buffer_layout"]     = to_string(meta->buffer_layout);
        entry["topk"]              = meta->topk;
        entry["hidden"]            = meta->hidden;
        entry["ih"]                = meta->ih;
        entry["epr"]               = meta->epr;
        entry["nr"]                = meta->nr;
        entry["supported_cu_mask"] = meta->supported_cu_mask;
        // Flat convenience copies of core descriptor fields
        entry["bm"]                = meta->desc.bm;
        entry["bk"]                = meta->desc.bk;
        entry["l1_bn"]             = meta->desc.l1_bn;
        entry["l2_bn"]             = meta->desc.l2_bn;
        entry["total_warps"]       = meta->desc.total_warps;
        entry["ctas_per_cu"]       = meta->desc.ctas_per_cu;
        entry["quant_group"]       = meta->desc.quant_group;
        entry["supported_ndisp"]   = meta->supported_ndisp;
        result[pybind11::str(meta->kernel_id)] = std::move(entry);
    }
    return result;
}

KernelHandle resolve_mega_moe_kernel_py(
    const std::string& kernel_id,
    const std::string& buffer_layout,
    uint32_t topk,
    uint32_t hidden,
    uint32_t ih,
    uint32_t epr,
    uint32_t nr) {
    return KernelRegistry::instance().resolve(
        kernel_id, parse_buffer_layout(buffer_layout), topk, hidden, ih, epr, nr);
}

pybind11::dict query_mega_moe_kernel_hw_attrs_py(
    KernelHandle handle,
    int num_cus,
    int num_tokens,
    int epr,
    const LaunchConfig& rt) {
    const KernelKeyMeta* meta = KernelRegistry::instance().get_meta(handle);
    TORCH_CHECK(meta != nullptr, "Invalid MegaMoE kernel handle: ", handle);
    pybind11::dict out;
    if (meta->query_hw_attrs != nullptr) {
        HwKernelAttrs attr{};
        meta->query_hw_attrs(num_cus, num_tokens, epr, rt, &attr);
        out["num_regs"]       = attr.num_regs;
        out["spill_bytes"]    = attr.spill_bytes;
        out["smem_bytes"]     = attr.smem_bytes;
        out["max_occ_per_cu"] = attr.max_occ_per_cu;
        out["resolved_grid"]  = attr.resolved_grid;
        out["resolved_ndisp"] = attr.resolved_ndisp;
    }
    return out;
}

pybind11::list suggest_mega_moe_launch_axes_py(
    KernelHandle handle, int num_cus, int num_tokens, int epr) {
    const KernelKeyMeta* meta = KernelRegistry::instance().get_meta(handle);
    TORCH_CHECK(meta != nullptr, "Invalid MegaMoE kernel handle: ", handle);
    pybind11::list out;
    if (meta->suggest_launch_axes != nullptr) {
        for (const auto& axis : meta->suggest_launch_axes(num_cus, num_tokens, epr)) {
            pybind11::dict item;
            item["axis_name"] = axis.axis_name;
            pybind11::list cands;
            for (const auto& cfg : axis.candidates) {
                cands.append(launch_config_to_dict(cfg));
            }
            item["candidates"] = std::move(cands);
            out.append(std::move(item));
        }
    }
    return out;
}

pybind11::dict parse_mega_moe_kernel_id_py(const std::string& kernel_id) {
    const KernelDescriptor d = parse_kernel_id(kernel_id);
    pybind11::dict out = descriptor_to_dict(d);
    out["spec_hash"] = hash_kernel_descriptor(d);
    out["canonical_id"] = format_kernel_id(d);
    return out;
}

}  // namespace

void register_core_bindings(pybind11::module& m) {
    pybind11::class_<LaunchConfig>(m, "MegaMoeLaunchConfig")
        .def(pybind11::init<>())
        .def_readwrite("ctas_per_cu", &LaunchConfig::ctas_per_cu)
        .def_readwrite("grid_size", &LaunchConfig::grid_size)
        .def_readwrite("num_dispatch_ctas", &LaunchConfig::num_dispatch_ctas);

    m.def("build_mega_moe_launch_config", &build_launch_config_from_dict,
          pybind11::arg("quant_mode"),
          pybind11::arg("launch") = pybind11::dict());

    m.def("list_mega_moe_kernels", &list_mega_moe_kernels_py,
          pybind11::arg("act_dtype"),
          pybind11::arg("weight_dtype"),
          pybind11::arg("weight_layout"),
          pybind11::arg("buffer_layout"),
          pybind11::arg("topk"),
          pybind11::arg("hidden"),
          pybind11::arg("ih"),
          pybind11::arg("epr") = 0,
          pybind11::arg("nr") = 0,
          pybind11::arg("num_cus") = 64);

    m.def("resolve_mega_moe_kernel", &resolve_mega_moe_kernel_py,
          pybind11::arg("kernel_id"),
          pybind11::arg("buffer_layout"),
          pybind11::arg("topk"),
          pybind11::arg("hidden"),
          pybind11::arg("ih"),
          pybind11::arg("epr") = 0,
          pybind11::arg("nr") = 0);

    m.def("query_mega_moe_kernel_hw_attrs", &query_mega_moe_kernel_hw_attrs_py,
          pybind11::arg("handle"),
          pybind11::arg("num_cus"),
          pybind11::arg("num_tokens") = 0,
          pybind11::arg("epr") = 0,
          pybind11::arg("launch_config") = LaunchConfig{});

    m.def("suggest_mega_moe_launch_axes", &suggest_mega_moe_launch_axes_py,
          pybind11::arg("handle"),
          pybind11::arg("num_cus"),
          pybind11::arg("num_tokens"),
          pybind11::arg("epr"));

    m.def("parse_mega_moe_kernel_id", &parse_mega_moe_kernel_id_py,
          pybind11::arg("kernel_id"));
}
#endif

}  // namespace deep_gemm::mega
