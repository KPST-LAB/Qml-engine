// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
// src/device/sm89/qml_device_kind.cuh — the sm89 kind's generation primitives for the common code (RTX 4090 (89), RTX A6000 / RTX 3090 (86), Jetson AGX Orin (87))
//
// The common code (src/tensor, src/engine ...) has no __CUDA_ARCH__ branches; what differs by GPU generation
// is here, one file of this name in each kind folder, and src/CMakeLists.txt puts only the build's kind folder on the include
// path (QML_SM_KIND). Every kind defines every function.
#pragma once
#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_fp4.h>

//------------------------------------------------------------
//Type : qml_dk_has_cluster, qml_dk_has_tcgen05 — what this kind's generation has, for the common code's template kernels
//       that need it: thread block clusters (compute capability 9.0+) and tcgen05 / Tensor Memory (10.x); a kernel body under
//       if constexpr (qml_dk_has_...) is not made on a kind without it (the kernel stays, empty or a trap, as before)
//------------------------------------------------------------
constexpr bool qml_dk_has_cluster = false;
constexpr bool qml_dk_has_tcgen05 = false;

//------------------------------------------------------------
//Func : qml_dk_grid_wait
//programmatic dependent launch: wait for the previous kernel of the stream (none before compute capability 9.0: nothing)
//  in: none
// out: none
//------------------------------------------------------------
__device__ __forceinline__ void qml_dk_grid_wait()
{
    // no programmatic dependent launch before compute capability 9.0
}

//------------------------------------------------------------
//Func : qml_dk_grid_launch
//programmatic dependent launch: let the next kernel of the stream be scheduled (none before compute capability 9.0: nothing)
//  in: none
// out: none
//------------------------------------------------------------
__device__ __forceinline__ void qml_dk_grid_launch()
{
    // no programmatic dependent launch before compute capability 9.0
}

//------------------------------------------------------------
//Func : qml_dk_prefetch_l2
//pull the 128-byte line at a into L2 (only with programmatic dependent launch: nothing here)
//  in: a — global address
// out: none
//------------------------------------------------------------
__device__ __forceinline__ void qml_dk_prefetch_l2(uint64_t a)
{
    (void)a;
}

//------------------------------------------------------------
//Func : qml_dk_mma_s8
//one m16n8k16 int8 tensor-core product added to c (16 rows x 8 input rows x 16 values; exact int32)
//  in: c — this lane's 4 sums; a0, a1 — A rows lane/4 and lane/4 + 8, values 4 (lane % 4) .. + 3; b0 — B column lane/4
// out: none
//------------------------------------------------------------
__device__ __forceinline__ void qml_dk_mma_s8(int c[4], uint32_t a0, uint32_t a1, uint32_t b0)
{
    asm volatile("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                 : "r"(a0), "r"(a1), "r"(b0));
}

//------------------------------------------------------------
//Func : qml_dk_mma_bf16
//one m16n8k16 bf16 tensor-core product added to c (16 rows x 8 input rows x 16 values, fp32 sums)
//  in: c — this lane's 4 sums; a0 .. a3 — A rows lane/4 and lane/4 + 8; b0, b1 — B column lane/4
// out: none
//------------------------------------------------------------
__device__ __forceinline__ void qml_dk_mma_bf16(float c[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1)
{
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

//------------------------------------------------------------
//Func : qml_dk_ld_stream
//16 bytes of a weight read once per kernel (the read-only cache load)
//  in: a — 16-byte aligned global address
// out: the 16 bytes
//------------------------------------------------------------
__device__ __forceinline__ uint4 qml_dk_ld_stream(const uint8_t * a)
{
    return __ldg(reinterpret_cast<const uint4 *>(a));
}

//------------------------------------------------------------
//Func : qml_dk_fp4x2_bits
//an e2m1 pair (low nibble first) as raw half2 bits (no e2m1 conversion instruction: integer operations and an exact multiply)
//  in: v — the byte in its low 8 bits
// out: the half2 bits (low value in the low half)
//------------------------------------------------------------
__device__ __forceinline__ uint32_t qml_dk_fp4x2_bits(uint32_t v)
{
    const uint32_t b = ((v & 0x7u) << 9) | ((v & 0x8u) << 12) | ((v & 0x70u) << 21) | ((v & 0x80u) << 24);
    __half2 h = __hmul2(*(const __half2 *)&b, __half2half2(__ushort_as_half((unsigned short)0x7400)));   // 2^14
    return *(const uint32_t *)&h;
}

//------------------------------------------------------------
//Func : qml_dk_fp4x2_f
//an e2m1 pair (low nibble first) as two floats (no e2m1 conversion instruction: integer operations and an exact multiply)
//  in: v — the byte in its low 8 bits
// out: the two values (x the low nibble)
//------------------------------------------------------------
__device__ __forceinline__ float2 qml_dk_fp4x2_f(uint32_t v)
{
    const float lo = __uint_as_float(((v & 0x7u) << 22) | ((v & 0x8u) << 28)), hi = __uint_as_float(((v & 0x70u) << 18) | ((v & 0x80u) << 24));
    return make_float2(lo * 0x1p126f, hi * 0x1p126f);
}

//------------------------------------------------------------
//Func : qml_dk_mbar_init, qml_dk_mbar_fence, qml_dk_bulk_load, qml_dk_mbar_wait, qml_dk_mbar_arrive
//shared-memory mbarriers and bulk copies (compute capability 9.0 and later): not on this kind (qml_dk_has_cluster false; the
//common code calls them only under if constexpr (qml_dk_has_cluster))
//  in: as the sm100 kind's
// out: none
//------------------------------------------------------------
__device__ __forceinline__ void qml_dk_mbar_init(uint64_t *, uint32_t) {}
__device__ __forceinline__ void qml_dk_mbar_fence() {}
__device__ __forceinline__ void qml_dk_bulk_load(void *, const void *, uint32_t, uint64_t *) {}
__device__ __forceinline__ void qml_dk_mbar_wait(uint64_t *, uint32_t) {}
__device__ __forceinline__ void qml_dk_mbar_arrive(uint64_t *) {}
