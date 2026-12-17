// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// tensor/qml_tensor_launch.cuh — kernel launches with programmatic dependent launch (PDL, compute capability 9.0 and
// up): a kernel may be scheduled while the one before it on the stream finishes, and waits at its first statement
// (qml_tensor_griddep_wait) until that one is complete and its writes visible, then lets the kernel after it be scheduled in
// turn (one kernel ahead). A decode step is a chain of short kernels; PDL takes the launch latency off the chain (in a
// CUDA graph too), and a kernel that is scheduled early pulls its weights into L2 before it waits (qml_tensor_prefetch_l2:
// data no earlier kernel of the step writes). Results do not change: every kernel waits before it reads anything an
// earlier kernel writes, and before it writes anything. QML_NK_NO_PDL=1 (diagnosis): plain launches.
#ifndef QML_TENSOR_LAUNCH_CUH
#define QML_TENSOR_LAUNCH_CUH

#include "qml/qml_platform.h"
#include "common/qml_env.h"
#include "qml_device_kind.cuh"           // the build's device kind (src/device/<kind>/)
#include <cuda_runtime.h>
#include <stdint.h>
#include <stdlib.h>
#include <atomic>
#include <utility>

// 0 (build-time diagnosis): no early dependent launch and no prefetch, as before 2026-10-18
#ifndef QML_TENSOR_PDL_EARLY
#define QML_TENSOR_PDL_EARLY 1
#endif

//------------------------------------------------------------
//Func : qml_tensor_griddep_wait
//the first statement of a kernel launched by qml_tensor_launch (after its weight prefetch, if any): waits for the previous
//kernel of the stream, then lets the next one be scheduled (it prefetches, then waits for this one)
//  in: none
// out: none
//------------------------------------------------------------
__device__ __forceinline__ void qml_tensor_griddep_wait()
{
    qml_dk_grid_wait();                                             // the build's device kind (qml_device_kind.cuh)
#if QML_TENSOR_PDL_EARLY
    qml_dk_grid_launch();
#endif
}

// blocks of a launch that prefetch: those that can be resident while the previous kernel runs (the first wave); a later
// block starts after it and would only load its data twice
#define QML_TENSOR_PREFETCH_BLOCKS 2048u

//------------------------------------------------------------
//Func : qml_tensor_prefetch_l2
//pull [p, p + bytes) into L2, the 128-byte lines shared by n threads (thread i takes lines i, i + n, ...)
//  in: p, bytes — memory no earlier kernel of the step writes (weights, KV rows of earlier steps); i, n
// out: none
//------------------------------------------------------------
__device__ __forceinline__ void qml_tensor_prefetch_l2(const void * p, uint64_t bytes, uint32_t i, uint32_t n)
{
#if QML_TENSOR_PDL_EARLY
    const uint64_t a = QML_PTR_CAST(uint64_t, p), b = a & ~QML_CAST(uint64_t, 127), e = a + bytes;
    for (uint64_t o = b + QML_CAST(uint64_t, i) * 128; o < e; o += QML_CAST(uint64_t, n) * 128)
        qml_dk_prefetch_l2(o);                                      // nothing on a kind without it (qml_device_kind.cuh)
#else
    (void)p, (void)bytes, (void)i, (void)n;
#endif
}

//------------------------------------------------------------
//Func : qml_tensor_per_device
//a value computed once per device (the current one) and kept: a setting a CUDA context holds per device (a kernel's dynamic
//shared memory limit by cudaFuncSetAttribute), which a process-wide static made on the first device would leave unset on
//another (qml_serve --gpus). Each call site (its lambda type) keeps its own values; two threads on a device's first call may
//both compute it (the same value)
//  in: f — the computation, run with the device current; T — its value type
// out: the current device's value
//------------------------------------------------------------
template <typename T, typename F> inline T qml_tensor_per_device(F && f)
{
    constexpr int k_devices = 16;
    static T v[k_devices];
    static std::atomic<uint8_t> done[k_devices];
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= k_devices)
        return f();
    if (!done[dev].load(std::memory_order_acquire))
    {
        v[dev] = f();
        done[dev].store(1, std::memory_order_release);
    }
    return v[dev];
}

//------------------------------------------------------------
//Func : qml_tensor_pdl_on
//  in: none
// out: true when the current device runs PDL (compute capability 9.0 and up) and QML_NK_NO_PDL is unset
//------------------------------------------------------------
inline bool qml_tensor_pdl_on()
{
    static const bool on = [] {
        int dev = 0, major = 0;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
        return major >= 9 && !qml_env_flag(QML_ENV_NK_NO_PDL, 0);
    }();
    return on;
}

//------------------------------------------------------------
//Func : qml_tensor_launch
//a kernel launch, with the programmatic stream serialization attribute when PDL is on
//  in: k — kernel; g, b — grid, block; sm — dynamic shared memory; st — stream; args — the kernel's arguments
// out: CUDA status of the launch
//------------------------------------------------------------
template <class... KArgs, class... Args>
inline cudaError_t qml_tensor_launch(void (*k)(KArgs...), dim3 g, dim3 b, size_t sm, cudaStream_t st, Args &&... args)
{
    cudaLaunchConfig_t c{};
    c.gridDim = g, c.blockDim = b, c.dynamicSmemBytes = sm, c.stream = st;
    cudaLaunchAttribute a[1];
    a[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    a[0].val.programmaticStreamSerializationAllowed = 1;
    c.attrs = a, c.numAttrs = qml_tensor_pdl_on() ? 1 : 0;
    return cudaLaunchKernelEx(&c, k, std::forward<Args>(args)...);
}

#endif // QML_TENSOR_LAUNCH_CUH
