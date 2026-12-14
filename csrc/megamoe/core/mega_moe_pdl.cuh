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

#if DG_MEGA_HAS_HIP_PDL
inline auto pdl_launch_api() {
    static const auto api =
        reinterpret_cast<decltype(&hipLaunchKernelExC)>(dlsym(RTLD_DEFAULT, "hipLaunchKernelExC"));
    return api;
}
static __global__ void pdl_capability_probe() {
    pdl_wait();
    pdl_trigger_secondary();
}
#endif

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
    return arch && std::strncmp(arch, "gfx936", 6) == 0 && hardware_pdl_supported(stream);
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
