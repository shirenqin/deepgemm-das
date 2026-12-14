#pragma once

#include "mega_moe_registry.h"
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <hip/hip_runtime.h>
#include <mutex>
#include <unordered_map>

// setup.py probes the *complete* host/device API. The launch attribute is an
// enum, so #ifdef hipLaunchAttributeProgrammaticStreamSerialization is unsafe.
// DTK releases exposing only that enum must use ordinary stream ordering.
#ifndef DG_MEGA_HAS_HIP_PDL
#define DG_MEGA_HAS_HIP_PDL 0
#endif

#ifndef DG_MEGA_HAS_HYGON_ATTR_PDL
#define DG_MEGA_HAS_HYGON_ATTR_PDL 0
#endif

namespace deep_gemm::mega {

enum class W4a8PdlMode { Auto, Disabled, Enabled };
inline W4a8PdlMode w4a8_pdl_mode() {
    static const auto mode = [] {
        const char *value = std::getenv("DG_MEGA_W4A8_PDL");
        if (!value || std::strcmp(value, "auto") == 0)
            return W4a8PdlMode::Auto;
        if (std::strcmp(value, "0") == 0)
            return W4a8PdlMode::Disabled;
        TORCH_CHECK(std::strcmp(value, "1") == 0, "DG_MEGA_W4A8_PDL must be auto, 0 or 1");
        return W4a8PdlMode::Enabled;
    }();
    return mode;
}

__device__ __forceinline__ void pdl_trigger_secondary() {
#if DG_MEGA_HAS_HIP_PDL && defined(__HIP_DEVICE_COMPILE__)
    hipTriggerProgrammaticLaunchCompletion();
#endif
}

__device__ __forceinline__ void pdl_wait() {
#if DG_MEGA_HAS_HIP_PDL && defined(__HIP_DEVICE_COMPILE__)
    hipGridDependencySynchronize();
#endif
    asm volatile("" ::: "memory");
}

#if DG_MEGA_HAS_HIP_PDL || DG_MEGA_HAS_HYGON_ATTR_PDL
inline auto pdl_launch_api() {
    static const auto api =
        reinterpret_cast<decltype(&hipLaunchKernelExC)>(dlsym(RTLD_DEFAULT, "hipLaunchKernelExC"));
    return api;
}
#endif

#if DG_MEGA_HAS_HIP_PDL
static __global__ void pdl_capability_probe() {
    pdl_wait();
    pdl_trigger_secondary();
}
#endif

inline bool hygon_env_pdl_enabled() {
    static const bool enabled = [] {
        const char *v = std::getenv("HIP_ENABLE_PDL");
        if (!v)
            return false;
        return std::strcmp(v, "1") == 0 || std::strcmp(v, "true") == 0 || std::strcmp(v, "TRUE") == 0;
    }();
    return enabled;
}

inline bool hygon_hw_pdl_enabled(hipStream_t stream) {
#if DG_MEGA_HAS_HYGON_ATTR_PDL
    static const bool opt_in = [] {
        const char *v = std::getenv("DG_MEGA_W4A8_HW_PDL");
        if (v && std::strcmp(v, "0") == 0)
            return false;
        return true;
    }();
    if (!opt_in || !hygon_env_pdl_enabled() || pdl_launch_api() == nullptr)
        return false;
    // DTK 2610 HIP Graph capture/replay does not safely support hipLaunchKernelExC
    // PDL stream serialization attributes; fall back to sequential Split during capture.
    hipStreamCaptureStatus capture{};
    if (hipStreamIsCapturing(stream, &capture) != hipSuccess || capture != hipStreamCaptureStatusNone)
        return false;
    return true;
#else
    (void)stream;
    return false;
#endif
}

// Regime gate: for T <= max_tokens, Stage A+B weights fit well in L2 and tail
// wave-quantization overlap + Astra P3 prefetch beat sequential Split; for larger T,
// sequential Split avoids L2 weight thrashing and CU-wide buffer_wbinvl1_vol contention.
inline int hygon_pdl_max_tokens() {
    static const int max_t = [] {
        const char *v = std::getenv("DG_MEGA_W4A8_PDL_MAX_T");
        if (v && *v)
            return std::atoi(v);
        return 16;
    }();
    return max_t;
}

inline bool hygon_pdl_preproc_enabled() {
    static const bool enabled = [] {
        const char *v = std::getenv("DG_MEGA_W4A8_PDL_PREPROC");
        if (v && std::strcmp(v, "0") == 0)
            return false;
        return true;
    }();
    return enabled;
}

inline bool &hygon_pdl_preproc_pending() {
    static thread_local bool pending = false;
    return pending;
}

// Cache once per device. Never allocate, synchronize or probe on a captured
// stream. A first invocation during capture conservatively uses stream order;
// a warmup outside capture can subsequently discover hardware support.
inline bool hardware_pdl_supported(hipStream_t stream) {
#if DG_MEGA_HAS_HIP_PDL
    const auto launch = pdl_launch_api();
    if (!launch)
        return false;
    int device = 0;
    if (hipGetDevice(&device) != hipSuccess)
        return false;
    static std::mutex mutex;
    static std::unordered_map<int, bool> support;
    std::lock_guard<std::mutex> lock(mutex);
    const auto found = support.find(device);
    if (found != support.end())
        return found->second;
    hipStreamCaptureStatus capture{};
    if (hipStreamIsCapturing(stream, &capture) != hipSuccess || capture != hipStreamCaptureStatusNone)
        return false;
    hipStream_t probe_stream{};
    if (hipStreamCreateWithFlags(&probe_stream, hipStreamNonBlocking) != hipSuccess)
        return false;
    hipLaunchAttribute attribute{};
    attribute.id = hipLaunchAttributeProgrammaticStreamSerialization;
    attribute.val.programmaticStreamSerializationAllowed = 1;
    hipLaunchConfig_t config{};
    config.gridDim = dim3(1);
    config.blockDim = dim3(64);
    config.stream = probe_stream;
    config.attrs = &attribute;
    config.numAttrs = 1;
    const auto err = launch(&config, reinterpret_cast<const void *>(pdl_capability_probe), nullptr);
    const auto sync_err = hipStreamSynchronize(probe_stream);
    hipStreamDestroy(probe_stream);
    const bool ok = err == hipSuccess && sync_err == hipSuccess;
    if (!ok)
        (void)hipGetLastError();
    support.emplace(device, ok);
    return ok;
#else
    (void)stream;
    return false;
#endif
}

inline bool w4a8_use_split(const char *arch, hipStream_t stream) {
    const auto mode = w4a8_pdl_mode();
    if (mode == W4a8PdlMode::Disabled)
        return false;
    if (mode == W4a8PdlMode::Enabled)
        return true;
    // On gfx936, sequential Split consistently beats Monolithic by +15%~34%
    // due to register decoupling and asymmetric CTA occupancy; when Hygon HW
    // PDL (HIP_ENABLE_PDL=true) is active, it upgrades to overlapped pipeline.
    if (arch && std::strncmp(arch, "gfx936", 6) == 0)
        return true;
    return hardware_pdl_supported(stream);
}

// Validate *both* persistent grids before launching either stage. In hardware
// mode only the dependent launch needs the serialization attribute. Stage A's
// ordinary launch also orders it after the existing non-PDL preprocess kernel.
template <typename Kernel, typename... Args>
inline void launch_with_optional_pdl(Kernel stage_a, Kernel stage_b, int blocks, int threads, size_t smem,
                                     int cus, hipStream_t stream, bool hardware, Args... args) {
    TORCH_CHECK(cus > 0 && blocks > 0, "Invalid PDL grid");
    for (Kernel kernel : {stage_a, stage_b}) {
        hipFuncAttributes attr{};
        int occupancy = 0;
        auto err = hipFuncGetAttributes(&attr, reinterpret_cast<const void *>(kernel));
        TORCH_CHECK(err == hipSuccess, "PDL function query failed: ", hipGetErrorString(err));
        err = hipOccupancyMaxActiveBlocksPerMultiprocessor(&occupancy, reinterpret_cast<const void *>(kernel),
                                                           threads, smem);
        TORCH_CHECK(err == hipSuccess, "PDL occupancy query failed: ", hipGetErrorString(err));
        TORCH_CHECK(attr.localSizeBytes == 0 && attr.sharedSizeBytes + smem <= 32768,
                    "PDL requires zero spills and at most 32 KiB LDS");
        TORCH_CHECK(occupancy >= (blocks + cus - 1) / cus, "PDL persistent grid exceeds resident CTAs/CU");
    }
    stage_a<<<dim3(blocks), dim3(threads), smem, stream>>>(args...);
    auto err = hipGetLastError();
    TORCH_CHECK(err == hipSuccess, "PDL Stage A launch failed: ", hipGetErrorString(err));
#if DG_MEGA_HAS_HIP_PDL
    if (hardware) {
        hipLaunchAttribute attribute{};
        attribute.id = hipLaunchAttributeProgrammaticStreamSerialization;
        attribute.val.programmaticStreamSerializationAllowed = 1;
        hipLaunchConfig_t config{};
        config.gridDim = dim3(blocks);
        config.blockDim = dim3(threads);
        config.dynamicSmemBytes = smem;
        config.stream = stream;
        config.attrs = &attribute;
        config.numAttrs = 1;
        void *parameters[] = {static_cast<void *>(&args)...};
        err = pdl_launch_api()(&config, reinterpret_cast<const void *>(stage_b), parameters);
        TORCH_CHECK(err == hipSuccess, "PDL Stage B launch failed: ", hipGetErrorString(err));
        return;
    }
#else
    (void)hardware;
#endif
    stage_b<<<dim3(blocks), dim3(threads), smem, stream>>>(args...);
    err = hipGetLastError();
    TORCH_CHECK(err == hipSuccess, "PDL Stage B launch failed: ", hipGetErrorString(err));
}

// A companion table keyed by the existing descriptor avoids changing the
// allocation contract, tactic IDs or monolithic registry entries.
bool launch_w4a8_decode_pdl(uint64_t spec_hash, uint32_t topk, const MegaMoeTensorArgs &,
                            const LaunchConfig &, int num_cus, hipStream_t);

} // namespace deep_gemm::mega
