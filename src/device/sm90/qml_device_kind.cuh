// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
// src/device/sm90/qml_device_kind.cuh — the sm90 kind's generation primitives for the common code (H100, H200: sm_90a)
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
constexpr bool qml_dk_has_cluster = true;
constexpr bool qml_dk_has_tcgen05 = false;

//------------------------------------------------------------
//Func : qml_dk_grid_wait
//programmatic dependent launch: wait for the previous kernel of the stream (compute capability 9.0 and later)
//  in: none
// out: none
//------------------------------------------------------------
__device__ __forceinline__ void qml_dk_grid_wait()
{
    asm volatile("griddepcontrol.wait;" ::: "memory");
}

//------------------------------------------------------------
//Func : qml_dk_grid_launch
//programmatic dependent launch: let the next kernel of the stream be scheduled (compute capability 9.0 and later)
//  in: none
// out: none
//------------------------------------------------------------
__device__ __forceinline__ void qml_dk_grid_launch()
{
    asm volatile("griddepcontrol.launch_dependents;");
}

//------------------------------------------------------------
//Func : qml_dk_prefetch_l2
//pull the 128-byte line at a into L2 (the PDL prefetch of qml_tensor_prefetch_l2)
//  in: a — global address
// out: none
//------------------------------------------------------------
__device__ __forceinline__ void qml_dk_prefetch_l2(uint64_t a)
{
    asm volatile("prefetch.global.L2 [%0];" ::"l"(a));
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
//16 bytes of a weight read once per kernel (no L1 allocation, 128-byte L2 lines)
//  in: a — 16-byte aligned global address
// out: the 16 bytes
//------------------------------------------------------------
__device__ __forceinline__ uint4 qml_dk_ld_stream(const uint8_t * a)
{
    uint4 v;
    asm volatile("ld.global.nc.L1::no_allocate.L2::128B.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(a));
    return v;
}

//------------------------------------------------------------
//Func : qml_dk_fp4x2_bits
//an e2m1 pair (low nibble first) as raw half2 bits (sm_90 has no e2m1 conversion instruction: integer operations and an exact multiply)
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
//an e2m1 pair (low nibble first) as two floats (sm_90 has no e2m1 conversion instruction: integer operations and an exact multiply)
//  in: v — the byte in its low 8 bits
// out: the two values (x the low nibble)
//------------------------------------------------------------
__device__ __forceinline__ float2 qml_dk_fp4x2_f(uint32_t v)
{
    const float lo = __uint_as_float(((v & 0x7u) << 22) | ((v & 0x8u) << 28)), hi = __uint_as_float(((v & 0x70u) << 18) | ((v & 0x80u) << 24));
    return make_float2(lo * 0x1p126f, hi * 0x1p126f);
}

//------------------------------------------------------------
//Func : qml_dk_mbar_init
//a shared-memory mbarrier for count arrivals (thread 0 before the block's first wait; qml_dk_mbar_fence after the inits)
//  in: b — the barrier (8 bytes of shared memory); count
// out: none
//------------------------------------------------------------
__device__ __forceinline__ void qml_dk_mbar_init(uint64_t * b, uint32_t count)
{
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(static_cast<uint32_t>(__cvta_generic_to_shared(b))), "r"(count));
}

//------------------------------------------------------------
//Func : qml_dk_mbar_fence
//makes the mbarrier inits visible to the bulk copies (after qml_dk_mbar_init, before the first qml_dk_bulk_load)
//  in: none
// out: none
//------------------------------------------------------------
__device__ __forceinline__ void qml_dk_mbar_fence()
{
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
}

//------------------------------------------------------------
//Func : qml_dk_bulk_load
//one arrival on b that expects bytes, then a bulk copy of bytes from global memory into shared memory that completes them
//(dst and src 16-byte aligned, bytes a multiple of 16)
//  in: dst — shared memory; src — global memory; bytes; b — the barrier
// out: none
//------------------------------------------------------------
__device__ __forceinline__ void qml_dk_bulk_load(void * dst, const void * src, uint32_t bytes, uint64_t * b)
{
    const uint32_t bs = static_cast<uint32_t>(__cvta_generic_to_shared(b));
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bs), "r"(bytes) : "memory");
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                 ::"r"(static_cast<uint32_t>(__cvta_generic_to_shared(dst))), "l"(src), "r"(bytes), "r"(bs) : "memory");
}

//------------------------------------------------------------
//Func : qml_dk_mbar_wait
//waits until the barrier's phase of the given parity is complete (the bulk copies of qml_dk_bulk_load arrived)
//  in: b; parity — 0 for the first use of the barrier, then 1, 0, ...
// out: none
//------------------------------------------------------------
__device__ __forceinline__ void qml_dk_mbar_wait(uint64_t * b, uint32_t parity)
{
    asm volatile("{\n .reg .pred p;\n W: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra W;\n}"
                 ::"r"(static_cast<uint32_t>(__cvta_generic_to_shared(b))), "r"(parity) : "memory");
}

//------------------------------------------------------------
//Func : qml_dk_mbar_arrive
//one arrival on the barrier without bytes (a slot of the phase that has no copy)
//  in: b — the barrier
// out: none
//------------------------------------------------------------
__device__ __forceinline__ void qml_dk_mbar_arrive(uint64_t * b)
{
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(static_cast<uint32_t>(__cvta_generic_to_shared(b))) : "memory");
}
