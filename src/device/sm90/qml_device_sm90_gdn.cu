// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// device/qml_device_sm90_gdn.cu — the H200 module's gated delta net of a prefill pass (device/qml_device_sm90.h;
// built for sm_90a only): the whole 64-token chunks of every sequence on Hopper tensor cores (WGMMA) in two kernels, the
// split of FlashLinearAttention's chunk_gated_delta_rule_fwd (intra-chunk part, then the state through the chunks). The math
// is tensor/qml_tensor_gdn.cu's chunk form (W, U, Delta, O, the state update; T = (I + A)^-1):
//   gdn_prep_k   CTA = (chunk, key head), 256 threads: everything of a chunk that does not need the state, written once to a
//                workspace as the fp16 tiles gdn_state_k reads (K, scale Q~ and the masked decayed P = Q~ K^T a key head;
//                V, T diag(beta), -W = -T diag(beta exp G) K and the decays a value head): the Gram products K K^T and
//                Q K^T once a key head, then for each of its value heads A, the inverse on tensor cores (16 x 16 blocks by
//                doubling, then block substitution), T's products. Chunks of every sequence run in parallel.
//   gdn_state_k  the state through each sequence's chunks in order: per chunk Delta^T = V^T T~^T + S (-W)^T, O^T = exp(G_i) S Q~^T +
//                Delta^T P^T, S = bf16(exp(G_C) S + Delta~^T K) with S [sv][sk] in registers (the A operand of the products),
//                the next chunks' tiles copied in by bulk copies while it runs, the output rows through shared memory and
//                TMA stores. Two warpgroups a (sequence, value head), or one a value half when every such CTA gets an SM
//                of its own (few long sequences: the warpgroup has the SM's tensor core alone).
// The state is rounded to bf16 at every chunk end, as the engine's rule for the bf16 pool (a bf16 value is exact in fp16
// inside fp16's range, clamped beyond). The operands are rounded to fp16 (the tensor path's fp32 3xTF32 products are not):
// other bits than qml_tensor_gdn_chunked, within about 0.061% relative RMS of the token loop (bf16 operands gave 0.4% and
// first-token log-probabilities up to 0.9 off; bf16 q / k / v inputs 0.3%). A chunk depends on its own tokens and the state
// before it alone.
// The parts of a sequence before the first and after the last 64-token boundary run token by token (qml_tensor_gdn_recurrent),
// as qml_tensor_gdn_aligned runs them.

#include "qml/qml_platform.h"
#include "tensor/qml_tensor_launch.cuh"
#include "device/sm90/qml_device_sm90.h"
#include "device/common/qml_device_moe.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <cmath>
#include <mutex>
#include <vector>

namespace
{
constexpr int MAXS = 128;      // sequences per launch (more run in groups)

//------------------------------------------------------------
//Type : seqs_t — the sequences of a launch, passed by value (first row, rows, slot)
//------------------------------------------------------------
struct seqs_t
{
    uint32_t tok[MAXS], len[MAXS], slot[MAXS];
    uint32_t c0[MAXS + 1];  // the launch's chunks before sequence s (c0[MAXS]: all of them)
};

//------------------------------------------------------------
//Func : wdesc
//the WGMMA descriptor of a K-major tile in the 128-byte swizzle layout (rows 128 bytes apart, 8-row atoms 1024 bytes apart)
//  in: p — the tile's first row (1024-byte aligned atom base plus the k offset)
// out: descriptor
//------------------------------------------------------------
__device__ __forceinline__ uint64_t wdesc(const void * p)
{
    return QML_CAST(uint64_t, (sa(p) >> 4) & 0x3FFF) | (1ull << 16) | (64ull << 32) | (1ull << 62);
}

//------------------------------------------------------------
//Func : wg_mma
//one wgmma.mma_async m64nNk16 f32 += f16 x f16 (A and B from shared memory, both K-major); scale 0 starts the sum
//  in: d (in/out) — N / 2 accumulators; da, db — descriptors; scale
// out: none
//------------------------------------------------------------
template <int N> __device__ __forceinline__ void wg_mma(float * d, uint64_t da, uint64_t db, uint32_t scale);
template <> __device__ __forceinline__ void wg_mma<64>(float * d, uint64_t da, uint64_t db, uint32_t scale)
{
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %34, 0;\n"
                 "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,"
                 "%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, %32, %33, p, 1, 1, 0, 0;\n}"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]),
                   "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]),
                   "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]),
                   "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
                 : "l"(da), "l"(db), "r"(scale));
#endif
}

//------------------------------------------------------------
//Func : wg_fence / wg_commit / wg_wait
//wgmma.fence before the first MMA on registers / shared memory others wrote; close the issued MMAs as a group; wait until
//at most W groups are pending
//  in: none (W template)
// out: none
//------------------------------------------------------------
__device__ __forceinline__ void wg_fence()
{
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
    asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
#endif
}
__device__ __forceinline__ void wg_commit()
{
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
    asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
#endif
}
template <int W> __device__ __forceinline__ void wg_wait()
{
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
    asm volatile("wgmma.wait_group.sync.aligned %0;" ::"n"(W) : "memory");
#endif
}

//------------------------------------------------------------
//Func : wg_mma_r
//one wgmma.mma_async m64nNk16 f32 += f16 x f16 with A from registers (this thread's 4 registers of the 64 x 16 piece, the
//accumulator layout's pairs) and B from shared memory (K-major); scale 0 starts the sum
//  in: d (in/out) — N / 2 accumulators; a — 4 registers of two fp16 each; db — B descriptor; scale
// out: none
//------------------------------------------------------------
template <int N> __device__ __forceinline__ void wg_mma_r(float * d, const uint32_t * a, uint64_t db, uint32_t scale);
template <> __device__ __forceinline__ void wg_mma_r<64>(float * d, const uint32_t * a, uint64_t db, uint32_t scale)
{
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %37, 0;\n"
                 "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,"
                 "%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%32,%33,%34,%35}, %36, p, 1, 1, 0;\n}"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]),
                   "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]),
                   "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]),
                   "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(scale));
#endif
}

//------------------------------------------------------------
//Func : wdesc_mn
//the WGMMA descriptor of an MN-major tile in the 128-byte swizzle layout (the operand's M or N values contiguous, 64 a
//128-byte row; rows = K values 128 bytes apart, 8-row atoms 1024 bytes apart; the next 64 M / N values lbo bytes on)
//  in: p — the tile's first row (1024-byte aligned atom base; a K step of 16 is 2048 bytes on); lbo — bytes to the next 64
// out: descriptor
//------------------------------------------------------------
__device__ __forceinline__ uint64_t wdesc_mn(const void * p, uint32_t lbo)
{
    return QML_CAST(uint64_t, (sa(p) >> 4) & 0x3FFF) | (QML_CAST(uint64_t, (lbo >> 4) & 0x3FFF) << 16) | (64ull << 32) | (1ull << 62);
}

//------------------------------------------------------------
//Func : wg_mma64_tb / wg_mma64_ta / wg_mma_r128_tb
//wg_mma<64> with B MN-major (its rows of K values as stored: a [K][N] tile), wg_mma<64> with A MN-major ([K][M] tile), and
//wg_mma_r<128> with B MN-major: the inputs' row tiles read as they are (no transposed copies)
//  in: as wg_mma / wg_mma_r (descriptors of MN-major operands from wdesc_mn)
// out: none
//------------------------------------------------------------
__device__ __forceinline__ void wg_mma64_tb(float * d, uint64_t da, uint64_t db, uint32_t scale)
{
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %34, 0;\n"
                 "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,"
                 "%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, %32, %33, p, 1, 1, 0, 1;\n}"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]),
                   "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]),
                   "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]),
                   "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
                 : "l"(da), "l"(db), "r"(scale));
#endif
}
__device__ __forceinline__ void wg_mma64_ta(float * d, uint64_t da, uint64_t db, uint32_t scale)
{
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %34, 0;\n"
                 "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,"
                 "%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, %32, %33, p, 1, 1, 1, 0;\n}"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]),
                   "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]),
                   "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]),
                   "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
                 : "l"(da), "l"(db), "r"(scale));
#endif
}
__device__ __forceinline__ void wg_mma_r128_tb(float * d, const uint32_t * a, uint64_t db, uint32_t scale)
{
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %69, 0;\n"
                 "wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 {"
                 "%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,"
                 "%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,"
                 "%57,%58,%59,%60,%61,%62,%63"
                 "}, {%64,%65,%66,%67}, %68, p, 1, 1, 1;\n}"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]),
                   "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]),
                   "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]),
                   "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]),
                   "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]),
                   "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]),
                   "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]),
                   "+f"(d[63])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(scale));
#endif
}

//------------------------------------------------------------
//Func : reg_fence
//keeps the compiler from moving reads or writes of these registers across the WGMMAs that use them (they run asynchronously)
//  in: d — N registers
// out: none
//------------------------------------------------------------
template <int N> __device__ __forceinline__ void reg_fence(float * d)
{
#pragma unroll
    for (int i = 0; i < N; i++)
        asm volatile("" : "+f"(d[i])::"memory");
}
template <int N> __device__ __forceinline__ void reg_fence(uint32_t * d)
{
#pragma unroll
    for (int i = 0; i < N; i++)
        asm volatile("" : "+r"(d[i])::"memory");
}

//------------------------------------------------------------
//Func : h2_of
//  in: a, b — two values
// out: them as two fp16 in one register (a in the low half)
//------------------------------------------------------------
__device__ __forceinline__ uint32_t h2_of(float a, float b)
{
    const __half2 r = __floats2half2_rn(a, b);
    return *QML_PTR_CAST(const uint32_t *, &r);
}

//------------------------------------------------------------
//Func : ldsm4 / ldsm4t
//the four 8 x 8 fp16 blocks of a 16 x 16 tile (ldmatrix .x4, .trans for a B operand from [k][n] rows): lane l gives the row
//address of row l % 16, columns (l / 16) 8 .. of the tile
//  in: p — this lane's row address; r (out) — 4 registers (an A operand; .trans: B of columns 0 .. 7 in r[0 .. 1], 8 .. 15 in
//      r[2 .. 3])
// out: none
//------------------------------------------------------------
__device__ __forceinline__ void ldsm4(const void * p, uint32_t r[4])
{
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(sa(p)) : "memory");
}
__device__ __forceinline__ void ldsm4t(const void * p, uint32_t r[4])
{
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(sa(p)) : "memory");
}

//------------------------------------------------------------
//Func : mma16 / a_of
//c (16 x 16 as two n8 tiles, fp32) += a (16 x 16 fp16, A operand) b (16 x 16 fp16, B operand as ldsm4t gives it): two
//mma.sync m16n8k16; a_of packs such a sum as the A operand of the next product (the accumulator layout is the A layout)
//  in: c (in/out) — c[n][q]: row lane / 4 (+ 8 for q >= 2), column 8 n + 2 (lane % 4) + q % 2; a; b
// out: none / the A operand (a_of)
//------------------------------------------------------------
__device__ __forceinline__ void mma16(float c[2][4], const uint32_t a[4], const uint32_t b[4])
{
#pragma unroll
    for (int n = 0; n < 2; n++)
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                     : "+f"(c[n][0]), "+f"(c[n][1]), "+f"(c[n][2]), "+f"(c[n][3])
                     : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[2 * n]), "r"(b[2 * n + 1]));
}
__device__ __forceinline__ void a_of(const float c[2][4], uint32_t a[4])
{
    a[0] = h2_of(c[0][0], c[0][1]), a[1] = h2_of(c[0][2], c[0][3]), a[2] = h2_of(c[1][0], c[1][1]), a[3] = h2_of(c[1][2], c[1][3]);
}

// gdn_state_k's warpgroups: 0 and 1 the state (as one 256-thread group), 2 copies the next chunks' prepared tiles in
constexpr int C = 64, D = 128, NT = 384, NC = 256;
constexpr int k_reg_comp = 224, k_reg_load = 56;           // setmaxnreg moves registers inside the CTA's launch share (168 x 384):
                                                           // 2 x 224 + 56 = 504 = 3 x 168, or the raise waits forever
// a prepared chunk of a head (gdn_prep_k's output, gdn_state_k's input buffer as is): fp16 tiles in the 128-byte swizzle —
// K, scale Q, V rows [j][sv] (16 KB each), -W [i][sk] (two sk halves), the masked decayed Q~ K^T and T diag(beta) (8 KB each)
// — then exp(G_i), exp(G_C - G_i) (C floats each) and G_C. U = T diag(beta) V is not prepared: rounded to fp16 it raised the
// error against the token loop from 6.07e-4 to 6.43e-4; gdn_state_k takes it in Delta's fp32 sums
constexpr int k_kq = 0, k_qq = 16384, k_vq = 32768, k_wq = 49152, k_pq = 65536, k_tb = 73728, k_eg = 81920, k_fd = k_eg + 4 * C,
              k_gc = k_fd + 4 * C;
constexpr int k_ws = 82944;                                // bytes a prepared chunk (a multiple of 1024)
constexpr int k_wsk = 32768, k_wsv = k_ws - k_wsk;         // its key head's part (K, Q~: one per key head) and its value head's
constexpr int k_bar_empty = 4, k_empty_n = NC + 32;        // named barrier (0 is __syncthreads) empty + buffer: the state and the copying warp
//------------------------------------------------------------
//Func : te
//  in: base — a K-major tile; r — row; c — value of the row's 64
// out: the element
//------------------------------------------------------------
__device__ __forceinline__ __half * te(uint8_t * base, int r, int c)
{
    return QML_PTR_CAST(__half *, base + r * 128 + ((((c >> 3) ^ (r & 7))) << 4) + (c & 7) * 2);
}
//------------------------------------------------------------
//Func : proxy_fence
//shared memory written by plain stores is read by the WGMMAs after this
//  in: none
// out: none
//------------------------------------------------------------
__device__ __forceinline__ void proxy_fence()
{
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
}

// accumulator j of a warpgroup thread (tid, lane, wr in scope): row 16 warp + lane / 4 (+ 8 for j % 4 >= 2), column 8 (j / 4) + 2 (lane % 4) + j % 2
#define ACC_RC(j, row, col) const int row = wr * 16 + (lane >> 2) + (((j) & 2) ? 8 : 0), col = 8 * ((j) >> 2) + 2 * (lane & 3) + ((j) & 1)
#define ACC_C(j, col) const int col = 8 * ((j) >> 2) + 2 * (lane & 3) + ((j) & 1)

//------------------------------------------------------------
//Func : bulk_in
//one bulk copy of global memory into shared memory that completes on the mbarrier (qml_device_moe.cuh's mbar_expect)
//  in: dst, src — 16-byte aligned; bytes — a multiple of 16; b — mbarrier
// out: none
//------------------------------------------------------------
__device__ __forceinline__ void bulk_in(void * dst, const void * src, uint32_t bytes, uint64_t * b)
{
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(sa(dst)), "l"(src), "r"(bytes), "r"(sa(b))
                 : "memory");
}

//------------------------------------------------------------
//Func : nbar_sync
//waits at named barrier id until n threads arrived (this one included)
//  in: id; n — a multiple of 32
// out: none
//------------------------------------------------------------
__device__ __forceinline__ void nbar_sync(int id, int n)
{
    asm volatile("bar.sync %0, %1;" ::"r"(id), "r"(n) : "memory");
}

//------------------------------------------------------------
//Func : nbar_arrive
//arrives at named barrier id (n threads complete it) without waiting; the writes before it are seen by the threads that wait
//  in: id; n
// out: none
//------------------------------------------------------------
__device__ __forceinline__ void nbar_arrive(int id, int n)
{
    asm volatile("bar.arrive %0, %1;" ::"r"(id), "r"(n) : "memory");
}

//------------------------------------------------------------
//Func : reg_alloc / reg_free
//the warpgroup's registers a thread raised / lowered to N (setmaxnreg; every warp of the warpgroup)
//  in: none
// out: none
//------------------------------------------------------------
template <int N> __device__ __forceinline__ void reg_alloc()
{
    asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" ::"n"(N));
}
template <int N> __device__ __forceinline__ void reg_free()
{
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" ::"n"(N));
}

//------------------------------------------------------------
//Func : lds_h2 / lds_f2 / sts_f / sts_u
//shared memory access on a 32-bit shared address (no generic address arithmetic)
//  in: a — shared address (sa); v — value
// out: the value read
//------------------------------------------------------------
__device__ __forceinline__ float2 lds_h2(uint32_t a)
{
    uint32_t r;
    asm volatile("ld.shared.b32 %0, [%1];" : "=r"(r) : "r"(a));
    return __half22float2(*QML_PTR_CAST(const __half2 *, &r));
}
__device__ __forceinline__ float2 lds_f2(uint32_t a)
{
    float2 r;
    asm volatile("ld.shared.v2.f32 {%0, %1}, [%2];" : "=f"(r.x), "=f"(r.y) : "r"(a));
    return r;
}
__device__ __forceinline__ void sts_f(uint32_t a, float v)
{
    asm volatile("st.shared.f32 [%0], %1;" ::"r"(a), "f"(v) : "memory");
}
__device__ __forceinline__ void sts_u(uint32_t a, uint32_t v)
{
    asm volatile("st.shared.b32 [%0], %1;" ::"r"(a), "r"(v) : "memory");
}

constexpr int k_gb_ahead = 4;   // gdn_prep_k: value heads of a key head whose g / beta are read with the key head's rows

//------------------------------------------------------------
//Func : gdn_prep_k
//the state-free part of a chunk (block = (chunk of the launch, key head), 256 threads): its q / k rows as fp16 tiles (scale Q)
//and the Gram products K K^T, Q~ K^T once for the key head (written once: the key head's part of the prepared chunk); then for
//each value head of the key head: G and the row values, its v rows, A and P from the products (its beta and decay), T =
//(I + A)^-1, T diag(beta exp(G)) and T diag(beta), -W (its part)
//  in: q, k, v, g, beta and strides; Hk, Hv, head_map, scale; tab — the sequences and their chunks; wk, wv (out) — the key
//      heads' parts [chunk][Hk][k_wsk], the value heads' [chunk][Hv][k_wsv]
// out: none
//------------------------------------------------------------
__global__ void __launch_bounds__(256, 2) gdn_prep_k(const float * q, const float * k, const float * v, const float * g, const float * beta, uint64_t q_ts,
                                                    uint64_t k_ts, uint64_t v_ts, uint32_t Hk, uint32_t Hv, uint32_t head_map, float scale,
                                                    const seqs_t tab, uint8_t * wk, uint8_t * wv)
{
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
    extern __shared__ uint8_t dsm[];
    uint8_t * base = QML_PTR_CAST(uint8_t *, (QML_PTR_CAST(uintptr_t, dsm) + 1023) & ~QML_CAST(uintptr_t, 1023));
    // the chunk as gdn_state_k reads it, then this kernel's own tiles (A, T, T diag(beta exp(G)), the inverse's scratch) and
    // G, beta, beta exp(G)
    uint8_t * Kq = base + k_kq, * Qq = base + k_qq, * Wq = base + k_wq, * Pq = base + k_pq;
    float * EG = QML_PTR_CAST(float *, base + k_eg), * FD = QML_PTR_CAST(float *, base + k_fd), * GCp = QML_PTR_CAST(float *, base + k_gc);
    uint8_t * Vr = base + k_vq, * Tbq = base + k_tb, * Aq = base + k_ws, * Tq = Aq + 8192, * Thq = Tq + 8192, * scr = Thq + 8192;   // 1024-byte aligned
    float * G = QML_PTR_CAST(float *, scr + 2048), * B = G + C, * EB = B + C;
    const int tid = threadIdx.x, lane = tid & 31, wg = tid >> 7, wr = (tid >> 5) & 3;
    const uint32_t kh = blockIdx.y, R = Hv / Hk;
    int sq = 0;
    while (blockIdx.x >= tab.c0[sq + 1])
        sq++;
    const int T = QML_CAST(int, tab.len[sq]), tok = QML_CAST(int, blockIdx.x - tab.c0[sq]) * C, len = min(C, T - tok);
    const size_t t0 = tab.tok[sq];
    q += t0 * q_ts + QML_CAST(size_t, kh) * D, k += t0 * k_ts + QML_CAST(size_t, kh) * D;
    // the rows: 8 values a 16-byte store (K-major rows of 64, 128-byte swizzle), four items of a tensor a thread; the loads
    // (rows_in) apart from the stores (rows) so that they are issued ahead of the work before the stores
    auto rows_in = [&](const float * src, uint64_t ts, float4 (&l)[4][2]) {
#pragma unroll
        for (int n = 0; n < 4; n++)
        {
            const int e = tid + n * 256, i = e >> 4, cl = (e & 15) * 8;
#pragma unroll
            for (int a = 0; a < 2; a++)
                l[n][a] = i < len ? __ldg(QML_PTR_CAST(const float4 *, src + QML_CAST(size_t, tok + i) * ts + cl + 4 * a)) : make_float4(0.f, 0.f, 0.f, 0.f);
        }
    };
    auto rows = [&](const float4 (&l)[4][2], uint8_t * dst, float sc) {
#pragma unroll
        for (int n = 0; n < 4; n++)
        {
            const int e = tid + n * 256, i = e >> 4, cl = (e & 15) * 8, off = (cl >> 6) * 8192 + i * 128 + ((((cl & 63) >> 3) ^ (i & 7)) << 4);
            const __half2 p0 = __floats2half2_rn(l[n][0].x * sc, l[n][0].y * sc), p1 = __floats2half2_rn(l[n][0].z * sc, l[n][0].w * sc);
            const __half2 p2 = __floats2half2_rn(l[n][1].x * sc, l[n][1].y * sc), p3 = __floats2half2_rn(l[n][1].z * sc, l[n][1].w * sc);
            uint4 u;
            u.x = *QML_PTR_CAST(const uint32_t *, &p0), u.y = *QML_PTR_CAST(const uint32_t *, &p1), u.z = *QML_PTR_CAST(const uint32_t *, &p2), u.w = *QML_PTR_CAST(const uint32_t *, &p3);
            *QML_PTR_CAST(uint4 *, dst + off) = u;
        }
    };
    float4 lk[4][2], lq[4][2], lv[4][2];
    rows_in(k, k_ts, lk);
    rows_in(q, q_ts, lq);
    // g and beta of value head r (warp 0: rows tid and tid + 32); the first k_gb_ahead value heads' read with K and Q
    auto gb_in = [&](uint32_t r, float (&a)[4]) {
        const uint32_t h = head_map ? kh * R + r : kh + r * Hk;
        const float * gh = g + t0 * Hv + h, * bh = beta + t0 * Hv + h;
        a[0] = tid < len ? gh[QML_CAST(size_t, tok + tid) * Hv] : 0.f, a[1] = tid + 32 < len ? gh[QML_CAST(size_t, tok + tid + 32) * Hv] : 0.f;
        a[2] = tid < len ? bh[QML_CAST(size_t, tok + tid) * Hv] : 0.f, a[3] = tid + 32 < len ? bh[QML_CAST(size_t, tok + tid + 32) * Hv] : 0.f;
    };
    float gba[k_gb_ahead][4];
    if (tid < 32)
#pragma unroll
        for (uint32_t r = 0; r < k_gb_ahead; r++)
            if (r < R)
                gb_in(r, gba[r]);
    rows(lk, Kq, 1.f);
    rows(lq, Qq, scale);
    rows_in(v + t0 * v_ts + QML_CAST(size_t, head_map ? kh * R : kh) * D, v_ts, lv);
    proxy_fence();
    __syncthreads();
    // the key head's products (warpgroup 0: K K^T, 1: Q~ K^T), kept for each value head's A / P
    float acc[32];
    {
        const uint8_t * a = wg ? Qq : Kq;
        wg_fence();
#pragma unroll
        for (int h = 0; h < 2; h++)
#pragma unroll
            for (int ks = 0; ks < 4; ks++)
                wg_mma<64>(acc, wdesc(a + h * 8192 + 32 * ks), wdesc(Kq + h * 8192 + 32 * ks), QML_CAST(uint32_t, (h | ks) != 0));
        wg_commit();
        wg_wait<0>();
    }
    {
        // the key head's part out (K, Q~): 16 bytes a thread a step
        uint8_t * dst = wk + (QML_CAST(size_t, blockIdx.x) * Hk + kh) * k_wsk;
        for (int o = tid * 16; o < k_wsk; o += 256 * 16)
            *QML_PTR_CAST(uint4 *, dst + o) = *QML_PTR_CAST(const uint4 *, base + o);
    }
    for (uint32_t r = 0; r < R; r++)
    {
        const uint32_t h = head_map ? kh * R + r : kh + r * Hk;
        if (tid < 32)
        {
            // warp 0: G as the running sum of g (two halves of 32), then the values of each row from it
            const int pt = tid;
            float gb[4];
            if (r < k_gb_ahead)
#pragma unroll
                for (uint32_t rr = 0; rr < k_gb_ahead; rr++)
                {
                    if (rr == r)
#pragma unroll
                        for (int e = 0; e < 4; e++)
                            gb[e] = gba[rr][e];
                }
            else
                gb_in(r, gb);
            float a0 = gb[0], a1 = gb[1];
            const float b0 = gb[2], b1 = gb[3];
            for (int o = 1; o < 32; o <<= 1)
            {
                const float u0 = __shfl_up_sync(0xffffffffu, a0, o), u1 = __shfl_up_sync(0xffffffffu, a1, o);
                if (pt >= o) a0 += u0, a1 += u1;
            }
            a1 += __shfl_sync(0xffffffffu, a0, 31);
            const float GC = __shfl_sync(0xffffffffu, a1, 31);
            G[pt] = a0, G[pt + 32] = a1, B[pt] = b0, B[pt + 32] = b1;
            EB[pt] = b0 * expf(a0), EG[pt] = expf(a0), FD[pt] = expf(GC - a0);
            EB[pt + 32] = b1 * expf(a1), EG[pt + 32] = expf(a1), FD[pt + 32] = expf(GC - a1);
            if (!pt)
                *GCp = G[C - 1];
        }
        rows(lv, Vr, 1.f);
        if (r + 1 < R)                                          // the next value head's rows on their way during this one
            rows_in(v + t0 * v_ts + QML_CAST(size_t, head_map ? kh * R + r + 1 : kh + (r + 1) * Hk) * D, v_ts, lv);
        __syncthreads();
        {
            // rows i = 16 wr + lane / 4 (+ 8), columns jj = 8 (j / 4) + 2 (lane % 4) (+ 1); the row's swizzle i % 8 = lane / 4 % 8
            const int i0 = wr * 16 + (lane >> 2), xr = (lane >> 2) & 7;
            const uint32_t so = sa(wg ? Pq : Aq) + i0 * 128 + (lane & 3) * 4, sG = sa(G) + (lane & 3) * 8;
            const float gi[2] = { G[i0], G[i0 + 8] }, bi[2] = { wg ? 1.f : B[i0], wg ? 1.f : B[i0 + 8] };
#pragma unroll
            for (int j = 0; j < 32; j += 2)
            {
                const int h8 = (j & 2) ? 1 : 0, i = i0 + 8 * h8, jj = 8 * (j >> 2) + 2 * (lane & 3);
                const float2 gj = lds_f2(sG + (j >> 2) * 32);
                const bool in0 = wg ? jj <= i : jj < i, in1 = wg ? jj + 1 <= i : jj + 1 < i;   // A strictly below, P with the diagonal
                const __half2 hv = __floats2half2_rn(in0 ? bi[h8] * expf(gi[h8] - gj.x) * acc[j] : 0.f, in1 ? bi[h8] * expf(gi[h8] - gj.y) * acc[j + 1] : 0.f);
                sts_u(so + h8 * 1024 + ((((j >> 2) ^ xr)) << 4), *QML_PTR_CAST(const uint32_t *, &hv));
            }
        }
        __syncthreads();
        // T = (I + A)^-1 on tensor cores (fp16 operands, fp32 sums; flash-linear-attention's / FlashInfer's blocked form):
        // the 4 diagonal 16 x 16 blocks by doubling inside the block, warp w < 4 the block w: T_2s = D - D O_s D with D the
        // inverses of the s x s blocks so far (I first) and O_s the part of A between s blocks of the same 2s block; then the
        // blocks below by block substitution, T[bi][bj] = -T[bi][bi] sum_m A[bi][m] T[m][bj] (rounds of 3, 2, 1 warps). A and T
        // are fp16 tiles [i][j] (Aq, Tq); T's blocks above the diagonal are not written (the tiles below skip them)
        {
            const int wp = tid >> 5, g = lane >> 2, t4 = lane & 3;
            if (wp < 4)
            {
                const int b0 = wp * 16;
                uint8_t * sc = scr + wp * 512;   // D as fp16 rows of 32 bytes (a B operand)
                float d[2][4];
#pragma unroll
                for (int n = 0; n < 2; n++)
#pragma unroll
                    for (int q = 0; q < 4; q++)
                        d[n][q] = g + (q >= 2 ? 8 : 0) == 8 * n + 2 * t4 + (q & 1) ? 1.f : 0.f;
                uint32_t ob0[4];
                ldsm4t(te(Aq, b0 + (lane & 15), b0 + (lane >> 4) * 8), ob0);
#pragma unroll
                for (int sz = 1; sz < 16; sz *= 2)
                {
                    // O_s: A[k][n] of the block with k, n in the same 2s block and in different s blocks (k > n); the B registers
                    // hold k = 2 t4 + h (+ 8 for the odd register), n = 8 (register / 2) + g
                    uint32_t ob[4];
#pragma unroll
                    for (int r = 0; r < 4; r++)
                    {
                        const int n = 8 * (r >> 1) + g;
                        uint32_t v = ob0[r];
#pragma unroll
                        for (int h = 0; h < 2; h++)
                        {
                            const int k = 2 * t4 + h + ((r & 1) ? 8 : 0);
                            if (!(k / (2 * sz) == n / (2 * sz) && k / sz > n / sz))
                                v &= h ? 0x0000ffffu : 0xffff0000u;
                        }
                        ob[r] = v;
                    }
                    uint32_t da[4], xa[4], db[4];
                    a_of(d, da);
                    float x[2][4] = {}, y[2][4] = {};
                    mma16(x, da, ob);                                  // X = D O
#pragma unroll
                    for (int n = 0; n < 2; n++)
                    {
                        const int c = 8 * n + 2 * t4;
                        *QML_PTR_CAST(uint32_t *, sc + g * 32 + c * 2) = da[2 * n];
                        *QML_PTR_CAST(uint32_t *, sc + (g + 8) * 32 + c * 2) = da[2 * n + 1];
                    }
                    __syncwarp();
                    ldsm4t(sc + (lane & 15) * 32 + (lane >> 4) * 16, db);
                    a_of(x, xa);
                    mma16(y, xa, db);                                  // Y = X D
#pragma unroll
                    for (int n = 0; n < 2; n++)
#pragma unroll
                        for (int q = 0; q < 4; q++)
                            d[n][q] -= y[n][q];
                    __syncwarp();
                }
#pragma unroll
                for (int n = 0; n < 2; n++)
                {
                    const int c = b0 + 8 * n + 2 * t4;
                    *QML_PTR_CAST(uint32_t *, te(Tq, b0 + g, c)) = h2_of(d[n][0], d[n][1]);
                    *QML_PTR_CAST(uint32_t *, te(Tq, b0 + g + 8, c)) = h2_of(d[n][2], d[n][3]);
                }
            }
            __syncthreads();
#pragma unroll
            for (int r = 1; r < 4; r++)
            {
                if (wp < 4 - r)
                {
                    const int bj = wp, bi = wp + r;
                    uint32_t ta[4];
                    ldsm4(te(Tq, bi * 16 + (lane & 15), bi * 16 + (lane >> 4) * 8), ta);
                    float acc[2][4] = {};
                    for (int m = bj; m < bi; m++)
                    {
                        uint32_t ab[4], za[4], tb[4];
                        ldsm4t(te(Aq, bi * 16 + (lane & 15), m * 16 + (lane >> 4) * 8), ab);
                        float z[2][4] = {};
                        mma16(z, ta, ab);                              // T[bi][bi] A[bi][m]
                        a_of(z, za);
                        ldsm4t(te(Tq, m * 16 + (lane & 15), bj * 16 + (lane >> 4) * 8), tb);
                        mma16(acc, za, tb);                            // ... T[m][bj]
                    }
#pragma unroll
                    for (int n = 0; n < 2; n++)
                    {
                        const int c = bj * 16 + 8 * n + 2 * t4;
                        *QML_PTR_CAST(uint32_t *, te(Tq, bi * 16 + g, c)) = h2_of(-acc[n][0], -acc[n][1]);
                        *QML_PTR_CAST(uint32_t *, te(Tq, bi * 16 + g + 8, c)) = h2_of(-acc[n][2], -acc[n][3]);
                    }
                }
                __syncthreads();
            }
        }
        // T diag(beta exp(G)) and T diag(beta) as tiles [i][j]
        {
            // thread: column pair j = 2 (tid % 32) of rows tid / 32 + 8 n (the same swizzle i % 8 for every n)
            const int j = 2 * (tid & 31), i0 = tid >> 5;
            const uint32_t off = i0 * 128 + ((((j >> 3) ^ i0)) << 4) + (j & 7) * 2, sT = sa(Tq) + off, sH = sa(Thq) + off, sB = sa(Tbq) + off;
            const float2 eb = lds_f2(sa(EB) + j * 4), bb = lds_f2(sa(B) + j * 4);
#pragma unroll
            for (int n = 0; n < 8; n++)
            {
                const int i = i0 + 8 * n;
                const bool up = (j >> 4) > (i >> 4);                // a block above the diagonal: zero
                const float2 tv = up ? make_float2(0.f, 0.f) : lds_h2(sT + n * 1024);
                const __half2 h1 = __floats2half2_rn(tv.x * eb.x, tv.y * eb.y), h2 = __floats2half2_rn(tv.x * bb.x, tv.y * bb.y);
                sts_u(sH + n * 1024, *QML_PTR_CAST(const uint32_t *, &h1));
                sts_u(sB + n * 1024, *QML_PTR_CAST(const uint32_t *, &h2));
            }
        }
        proxy_fence();
        __syncthreads();
        {
            // -W [i][sk]: warpgroup w the sk half w
            float acc[32];
            wg_fence();
#pragma unroll
            for (int ks = 0; ks < 4; ks++)
                wg_mma64_tb(acc, wdesc(Thq + 32 * ks), wdesc_mn(Kq + wg * 8192 + 2048 * ks, 8192), QML_CAST(uint32_t, ks != 0));
            wg_commit();
            wg_wait<0>();
            const uint32_t sW = sa(Wq + wg * 8192) + (wr * 16 + (lane >> 2)) * 128 + (lane & 3) * 4, xw = (lane >> 2) & 7;
#pragma unroll
            for (int j = 0; j < 32; j += 2)                      // row i, columns sk, sk + 1 (as the A / P stores)
            {
                const __half2 hv = __floats2half2_rn(-acc[j], -acc[j + 1]);
                sts_u(sW + ((j & 2) ? 1024 : 0) + ((((j >> 2) ^ xw)) << 4), *QML_PTR_CAST(const uint32_t *, &hv));
            }
        }
        __syncthreads();
        // the value head's part out (V, -W, P, T diag(beta), the row values)
        uint8_t * dst = wv + (QML_CAST(size_t, blockIdx.x) * Hv + h) * k_wsv;
        for (int o = tid * 16; o < k_wsv; o += 256 * 16)
            *QML_PTR_CAST(uint4 *, dst + o) = *QML_PTR_CAST(const uint4 *, base + k_wsk + o);
        __syncthreads();                                         // the tiles read before the next value head writes them
    }
#else
    __trap();
#endif
}

constexpr int k_prep_smem = 1024 + k_ws + 3 * 8192 + 2048 + 3 * C * 4;   // the image, A, T, T diag(beta exp(G)), scratch, G / beta / beta exp(G)
static_assert(k_ws % 1024 == 0, "the tiles after a prepared chunk stay 1024-byte aligned");

//------------------------------------------------------------
//Func : gdn_state_k
//see the file comment; the state through a sequence's chunks prepared by gdn_prep_k. NW 2: CTA = (sequence of the launch,
//value head), warpgroups 0 and 1 the value rows 0 - 63 and 64 - 127, warpgroup 2's thread 0 copies chunk c's k_ws bytes into
//buffer c % 2 (bulk copies, mbarrier full) once the state is done with chunk c - 2 (named barrier empty). NW 1: CTA =
//(sequence, value head, value half blockIdx.z), one warpgroup whose thread 0 copies chunk c + 2 once chunk c's products are
//done (the CTA's tensor core not shared: run_chunks takes it when every such CTA has an SM of its own)
//  in: to — out as a tensor map (fp32 [rows][Hv 128], box 64 rows x 32 values, 128-byte swizzle); Hk, Hv, head_map; tab;
//      wk, wv — the prepared chunks; st_in, st_out — slot pools of bf16 values [slot][Hv][sv][sk]; out (out) — [rows][Hv][128]
//      fp32; a sequence's last chunk may be short (its rows written one by one, a full chunk's by two TMA stores a warpgroup)
// out: none
//------------------------------------------------------------
template <int NW>
__global__ void __launch_bounds__(NW == 2 ? NT : 128, 1) gdn_state_k(const __grid_constant__ CUtensorMap to, uint32_t Hk, uint32_t Hv, uint32_t head_map, const seqs_t tab, const uint8_t * wk, const uint8_t * wv,
                                                    const __nv_bfloat16 * st_in, __nv_bfloat16 * st_out, float * out)
{
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
    extern __shared__ uint8_t dsm[];
    uint8_t * base = QML_PTR_CAST(uint8_t *, (QML_PTR_CAST(uintptr_t, dsm) + 1023) & ~QML_CAST(uintptr_t, 1023));
    __shared__ __align__(8) uint64_t full[2];
    const int tid = threadIdx.x, lane = tid & 31, wg = NW == 2 ? tid >> 7 : QML_CAST(int, blockIdx.z), wr = (tid >> 5) & 3;
    const uint32_t sq = blockIdx.x, h = blockIdx.y, kh = head_map ? h / (Hv / Hk) : h % Hk;
    const int T = QML_CAST(int, tab.len[sq]), nch = (T + C - 1) / C;
    const size_t t0 = tab.tok[sq], sbase = (QML_CAST(size_t, tab.slot[sq]) * Hv + h) * D * D;
    out += (t0 * Hv + h) * D;
    auto issue = [&](int c) {                                   // chunk c's prepared tiles into buffer c % 2
        const int b = c & 1;
        const size_t ci = tab.c0[sq] + c;
        mbar_expect(&full[b], k_ws);
        bulk_in(base + b * k_ws, wk + (ci * Hk + kh) * k_wsk, k_wsk, &full[b]);
        bulk_in(base + b * k_ws + k_wsk, wv + (ci * Hv + h) * k_wsv, k_wsv, &full[b]);
    };
    if (tid == 0)
    {
        mbar_init(&full[0], 1), mbar_init(&full[1], 1);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        if (NW == 1)
            for (int c = 0; c < min(nch, 2); c++)
                issue(c);
    }
    __syncthreads();
    if (NW == 2 && wg == 2)
    {
        reg_free<k_reg_load>();
        if (tid < NC + 32)                                       // warp 0 of the warpgroup (lane 0 copies)
        {
            for (int c = 0; c < nch; c++)
            {
                const int b = c & 1;
                if (c >= 2)
                    nbar_sync(k_bar_empty + b, k_empty_n);
                if (tid == NC)
                    issue(c);
            }
            for (int c = max(nch - 2, 0); c < nch; c++)          // every arrival of the state matched
                nbar_sync(k_bar_empty + (c & 1), k_empty_n);
        }
        return;
    }
    if (NW == 2)
        reg_alloc<k_reg_comp>();
    // the state S[sv][sk] for the whole sequence: warpgroup w the rows sv 64 w .., as WGMMA accumulators (S, fp32 holding bf16
    // values) and as the A operand of the products it takes part in (Sa: fp16 pairs, k pieces of 16 sk)
    float S[64];
    uint32_t Sa[32];
#pragma unroll
    for (int j = 0; j < 64; j += 2)
    {
        ACC_RC(j, r, sk);
        const float2 f = __bfloat1622float2(*QML_PTR_CAST(const __nv_bfloat162 *, st_in + sbase + QML_CAST(size_t, wg * 64 + r) * D + sk));
        S[j] = f.x, S[j + 1] = f.y;
        Sa[j / 2] = h2_of(fminf(fmaxf(f.x, -65504.0f), 65504.0f), fminf(fmaxf(f.y, -65504.0f), 65504.0f));
    }
    for (int c = 0; c < nch; c++)
    {
        const int tok = c * C, len = min(C, T - tok), b = c & 1;
        uint8_t * bb = base + b * k_ws;
        uint8_t * Kq = bb + k_kq, * Qq = bb + k_qq, * Vq = bb + k_vq, * Wq = bb + k_wq, * Pq = bb + k_pq, * Tb = bb + k_tb;
        const float * EG = QML_PTR_CAST(const float *, bb + k_eg), * FD = QML_PTR_CAST(const float *, bb + k_fd);
        mbar_wait(&full[b], (c >> 1) & 1);
        const float GC = *QML_PTR_CAST(const float *, bb + k_gc);
        {
            // warpgroup w, rows sv 64 w ..: Delta^T [sv][i] = V^T T~^T + S (-W)^T in one fp32 sum; then O^T = exp(G_i) S Q~^T +
            // Delta^T P^T, written out; then S = bf16(exp(G_C) S + Delta~^T K) with Delta~ = exp(G_C - G_i) Delta (the A operands
            // from registers)
            float dl[32], o[32];
            reg_fence<64>(S), reg_fence<32>(Sa);
            wg_fence();
#pragma unroll
            for (int ks = 0; ks < 4; ks++)                       // V^T (T diag(beta))^T: V rows read as their tile is (MN-major A)
                wg_mma64_ta(dl, wdesc_mn(Vq + wg * 8192 + 2048 * ks, 8192), wdesc(Tb + 32 * ks), QML_CAST(uint32_t, ks != 0));
#pragma unroll
            for (int ks = 0; ks < 8; ks++)
                wg_mma_r<64>(dl, Sa + 4 * ks, wdesc(Wq + (ks >> 2) * 8192 + 32 * (ks & 3)), 1u);
            wg_commit();
#pragma unroll
            for (int ks = 0; ks < 8; ks++)                       // S Q~^T in its own group: it runs while Delta is converted
                wg_mma_r<64>(o, Sa + 4 * ks, wdesc(Qq + (ks >> 2) * 8192 + 32 * (ks & 3)), QML_CAST(uint32_t, ks != 0));
            wg_commit();
            wg_wait<1>();
            reg_fence<32>(dl);
            uint32_t da[16], ds[16];                            // Delta^T and Delta~^T as A operands (4 k pieces of 16 i)
            const uint32_t sFD = sa(FD) + (lane & 3) * 8, sEG = sa(EG) + (lane & 3) * 8;
#pragma unroll
            for (int j = 0; j < 32; j += 2)
            {
                const float2 f = lds_f2(sFD + (j >> 2) * 32);   // columns i = 8 (j / 4) + 2 (lane % 4), i + 1
                da[j / 2] = h2_of(dl[j], dl[j + 1]);
                ds[j / 2] = h2_of(f.x * dl[j], f.y * dl[j + 1]);
            }
            const float eg = expf(GC);
            wg_wait<0>();
            reg_fence<32>(o);
#pragma unroll
            for (int j = 0; j < 32; j += 2)
            {
                const float2 e = lds_f2(sEG + (j >> 2) * 32);
                o[j] *= e.x, o[j + 1] *= e.y;
            }
#pragma unroll
            for (int j = 0; j < 64; j++)
                S[j] *= eg;
            reg_fence<16>(da), reg_fence<16>(ds), reg_fence<32>(o), reg_fence<64>(S);
            wg_fence();
#pragma unroll
            for (int ks = 0; ks < 4; ks++)
                wg_mma_r<64>(o, da + 4 * ks, wdesc(Pq + 32 * ks), 1u);
            wg_commit();
#pragma unroll
            for (int ks = 0; ks < 4; ks++)                       // the state update: exp(G_C) S + Delta~^T K, its own group
                wg_mma_r128_tb(S, ds + 4 * ks, wdesc_mn(Kq + 2048 * ks, 8192), 1u);
            wg_commit();
            wg_wait<1>();
            reg_fence<32>(o);
            const int wt = tid & 127;
            if (len == C)                                        // written while the state update runs: shared memory, then
            {                                                    // two TMA stores (32 columns each) by the warpgroup's thread 0
                uint8_t * Ost = base + 2 * k_ws + wg * 16384;
                // element (row i, column r) of the 64 x 32 boxes (128-byte swizzle): r = 16 wr + lane / 4 (+ 8), i = 8 (j / 4) +
                // 2 (lane % 4) (+ 1): the box and the 16-byte piece from r, the row's swizzle from i % 8 (fixed by lane and j % 2)
                const int r0 = wr * 16 + (lane >> 2), i0 = 2 * (lane & 3);
                const uint32_t sO = sa(Ost) + (r0 >> 5) * 8192 + i0 * 128 + (r0 & 3) * 4;
                if (wt == 0)                                     // the last chunk's stores have read the buffer (a chunk ago)
                    asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
                nbar_sync(1 + wg, 128);
#pragma unroll
                for (int j = 0; j < 32; j++)
                {
                    const int r = (r0 & 31) + ((j & 2) ? 8 : 0), ii = i0 + (j & 1);
                    sts_f(sO + (j & 1) * 128 + (j >> 2) * 1024 + ((((r >> 2) ^ (ii & 7))) << 4), o[j]);
                }
                proxy_fence();
                nbar_sync(1 + wg, 128);
                if (wt == 0)
                {
#pragma unroll
                    for (int bx = 0; bx < 2; bx++)
                        asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%1, %2}], [%3];" ::"l"(&to),
                                     "r"(QML_CAST(int, h * D + wg * 64 + 32 * bx)), "r"(QML_CAST(int, t0 + tok)), "r"(sa(Ost + bx * 8192)) : "memory");
                    asm volatile("cp.async.bulk.commit_group;" ::: "memory");
                }
            }
            else
            {
#pragma unroll
                for (int j = 0; j < 32; j++)
                {
                    ACC_RC(j, r, i);
                    if (i < len)
                        out[QML_CAST(size_t, tok + i) * Hv * D + wg * 64 + r] = o[j];
                }
            }
            wg_wait<0>();
            if (NW == 2)
                nbar_arrive(k_bar_empty + b, k_empty_n);         // buffer b read
            else if (tid == 0 && c + 2 < nch)                    // buffer b read (the products are the warpgroup's)
                issue(c + 2);
            reg_fence<64>(S);
#pragma unroll
            for (int j = 0; j < 64; j += 2)
            {
                // the pool's bf16 values (one paired rounding), then fp16 pairs; fp16 overflow clamped to its largest finite
                // value (as clamping first: values past 65504 round to 65504 or to inf)
                const __nv_bfloat162 bp = __floats2bfloat162_rn(S[j], S[j + 1]);
                const uint32_t bu = *QML_PTR_CAST(const uint32_t *, &bp);
                S[j] = __uint_as_float(bu << 16), S[j + 1] = __uint_as_float(bu & 0xFFFF0000u);
                __half2 hp = __floats2half2_rn(S[j], S[j + 1]);
                hp = __hmin2(__hmax2(hp, __floats2half2_rn(-65504.0f, -65504.0f)), __floats2half2_rn(65504.0f, 65504.0f));
                Sa[j / 2] = *QML_PTR_CAST(const uint32_t *, &hp);
            }
        }
    }
    if ((tid & 127) == 0)
        asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");     // every store done before the CTA leaves
#pragma unroll
    for (int j = 0; j < 64; j += 2)
    {
        ACC_RC(j, r, sk);
        *QML_PTR_CAST(__nv_bfloat162 *, st_out + sbase + QML_CAST(size_t, wg * 64 + r) * D + sk) = __floats2bfloat162_rn(S[j], S[j + 1]);
    }
#else
    __trap();
#endif
}

constexpr int k_smem = 1024 + 2 * k_ws + 2 * 16384;   // two chunks' prepared tiles, an output buffer a warpgroup

//------------------------------------------------------------
//Func : run_chunks
//the whole chunks of sequences, MAXS a launch: gdn_prep_k over every (chunk, head), then gdn_state_k over (sequence, head);
//the prepared chunks in a workspace kept per process (grown when a launch needs more; one stream at a time, as the prefill
//path and qml_device_sm90_i8.cu's slices)
//  in: p — layer call (state_in read at each sequence's start); seqs, n; st
// out: status
//------------------------------------------------------------
qml_tensor_status_t run_chunks(const qml_tensor_gdn_t * p, const qml_tensor_seq_t * seqs, uint32_t n, cudaStream_t st)
{
    const bool set = qml_tensor_per_device<bool>([&] { return cudaFuncSetAttribute(gdn_state_k<2>, cudaFuncAttributeMaxDynamicSharedMemorySize, k_smem) == cudaSuccess &&
                            cudaFuncSetAttribute(gdn_prep_k, cudaFuncAttributeMaxDynamicSharedMemorySize, k_prep_smem) == cudaSuccess &&
                            cudaFuncSetAttribute(gdn_state_k<1>, cudaFuncAttributeMaxDynamicSharedMemorySize, k_smem) == cudaSuccess; });
    // one buffer a device (qml_serve --gpus: each GPU's launches their own)
    static uint8_t * ws_dev[16] = {};
    static size_t ws_bytes_dev[16] = {};
    int ws_d = 0;
    if (cudaGetDevice(&ws_d) != cudaSuccess || ws_d < 0 || ws_d >= 16)
        return QML_TENSOR_E_CUDA;
    uint8_t *& ws = ws_dev[ws_d];
    size_t & ws_bytes = ws_bytes_dev[ws_d];
    static std::mutex ws_mu;
    if (!set)
        return cudaGetLastError(), QML_TENSOR_E_SPACE;
    const float scale = 1.0f / sqrtf(QML_CAST(float, D));
    static const int n_sm = [] {
        int d = 0, c = 0;
        return cudaGetDevice(&d) == cudaSuccess && cudaDeviceGetAttribute(&c, cudaDevAttrMultiProcessorCount, d) == cudaSuccess ? c : 0;
    }();
    CUtensorMap to;
    if (!encode(&to, CU_TENSOR_MAP_DATA_TYPE_FLOAT32, p->out, QML_CAST(uint64_t, p->Hv) * D, p->n_all, QML_CAST(uint64_t, p->Hv) * D * 4, 32, C, true))
        return QML_TENSOR_E_ARG;
    for (uint32_t s0 = 0; s0 < n; s0 += MAXS)
    {
        const uint32_t m = std::min<uint32_t>(MAXS, n - s0);
        seqs_t tab{};
        uint32_t nc = 0;
        for (uint32_t i = 0; i < m; i++)
        {
            tab.tok[i] = seqs[s0 + i].tok_offset, tab.len[i] = seqs[s0 + i].n_tokens, tab.slot[i] = seqs[s0 + i].slot;
            tab.c0[i] = nc, nc += (tab.len[i] + C - 1) / C;
        }
        for (uint32_t i = m; i <= MAXS; i++)
            tab.c0[i] = nc;
        const size_t need = QML_CAST(size_t, nc) * (QML_CAST(size_t, p->Hk) * k_wsk + QML_CAST(size_t, p->Hv) * k_wsv);
        {
            std::lock_guard<std::mutex> lk(ws_mu);
            if (need > ws_bytes)
            {
                if (ws && (cudaStreamSynchronize(st) != cudaSuccess || cudaFree(ws) != cudaSuccess))
                    return QML_TENSOR_E_CUDA;
                ws = nullptr, ws_bytes = 0;
                if (cudaMalloc(&ws, need) != cudaSuccess)
                    return cudaGetLastError(), QML_TENSOR_E_SPACE;
                ws_bytes = need;
            }
        }
        uint8_t * wk = ws, * wv = ws + QML_CAST(size_t, nc) * p->Hk * k_wsk;
        gdn_prep_k<<<dim3(nc, p->Hk), 256, k_prep_smem, st>>>(p->q, p->k, p->v, p->g, p->beta, p->q_ts, p->k_ts, p->v_ts, p->Hk, p->Hv, p->head_map, scale,
                                                              tab, wk, wv);
        if (m * p->Hv * 2 <= QML_CAST(uint32_t, n_sm))      // every half CTA on its own SM: no tensor core shared by two warpgroups
            gdn_state_k<1><<<dim3(m, p->Hv, 2), 128, k_smem, st>>>(to, p->Hk, p->Hv, p->head_map, tab, wk, wv, QML_PTR_CAST(const __nv_bfloat16 *, p->state_in),
                                                             QML_PTR_CAST(__nv_bfloat16 *, p->state_out), p->out);
        else
            gdn_state_k<2><<<dim3(m, p->Hv), NT, k_smem, st>>>(to, p->Hk, p->Hv, p->head_map, tab, wk, wv, QML_PTR_CAST(const __nv_bfloat16 *, p->state_in),
                                                        QML_PTR_CAST(__nv_bfloat16 *, p->state_out), p->out);
    }
    return cudaGetLastError() == cudaSuccess ? QML_TENSOR_OK : QML_TENSOR_E_CUDA;
}
}   // namespace

//------------------------------------------------------------
//Func : sm90_gdn_supported
//  in: p — layer call
// out: 1 when sm90_gdn takes it: head dims 128, one decay per head, no value scale, fp32 inputs, bf16 state pools, 16-byte aligned rows
//------------------------------------------------------------
int sm90_gdn_supported(const qml_tensor_gdn_t * p)
{
    return p && p->Sk == D && p->Sv == D && !p->g_ch && !p->v_scale && p->in_type == QML_TENSOR_T_F32 && p->state_type == QML_TENSOR_T_BF16 && p->Hk && p->Hv % p->Hk == 0 && p->Hk <= p->Hv &&
           p->q_ts % 4 == 0 && p->k_ts % 4 == 0 && p->v_ts % 4 == 0 &&
           (QML_PTR_CAST(uintptr_t, p->q) | QML_PTR_CAST(uintptr_t, p->k) | QML_PTR_CAST(uintptr_t, p->v) | QML_PTR_CAST(uintptr_t, p->out)) % 16 == 0;
}

//------------------------------------------------------------
//Func : sm90_gdn
//a prefill pass's gated delta net with chunk boundaries at absolute positions (multiples of 64), as qml_tensor_gdn_aligned:
//per sequence the part before the first boundary and the part after the last one token by token (qml_tensor_gdn_recurrent),
//the whole chunks between in run_chunks. state_in is read only where a sequence starts; later parts continue from state_out
//  in: p — layer call (sm90_gdn_supported); seqs, n_seqs — sequences with their first positions; st
// out: status
//------------------------------------------------------------
qml_tensor_status_t sm90_gdn(const qml_tensor_gdn_t * p, const qml_tensor_seq_pos_t * seqs, uint32_t n_seqs, cudaStream_t st)
{
    if (!sm90_gdn_supported(p) || !seqs || !n_seqs)
        return QML_TENSOR_E_ARG;
    std::vector<qml_tensor_seq_t> head, body_first, body_cont, tail_first, tail_cont;
    for (uint32_t i = 0; i < n_seqs; i++)
    {
        const uint64_t p0 = seqs[i].pos0, p1 = p0 + seqs[i].n_tokens;
        // any_order: the tokens past the last boundary stay in the body (gdn_prep_k masks the chunk's missing tokens: no decay, no
        // write, no output row), when the body starts on a boundary
        const uint64_t h = std::min<uint64_t>(p1, (p0 + C - 1) / C * C), b = p->any_order && h < p1 ? p1 : std::max<uint64_t>(h, p1 / C * C);
        const uint32_t t0 = seqs[i].tok_offset, sl = seqs[i].slot;
        if (seqs[i].slot >= p->n_slots || QML_CAST(uint64_t, t0) + seqs[i].n_tokens > p->n_all || !seqs[i].n_tokens)
            return QML_TENSOR_E_ARG;
        if (h > p0)
            head.push_back({ t0, QML_CAST(uint32_t, h - p0), sl });
        if (b > h)
            (h > p0 ? body_cont : body_first).push_back({ t0 + QML_CAST(uint32_t, h - p0), QML_CAST(uint32_t, b - h), sl });
        if (p1 > b)
            (b > p0 ? tail_cont : tail_first).push_back({ t0 + QML_CAST(uint32_t, b - p0), QML_CAST(uint32_t, p1 - b), sl });
    }
    qml_tensor_gdn_t cont = *p;
    cont.state_in = p->state_out;
    qml_tensor_status_t r = QML_TENSOR_OK;
    if (!head.empty())
        r = qml_tensor_gdn_recurrent(p, head.data(), QML_CAST(uint32_t, head.size()), st);
    if (r == QML_TENSOR_OK && !body_first.empty())
        r = run_chunks(p, body_first.data(), QML_CAST(uint32_t, body_first.size()), st);
    if (r == QML_TENSOR_OK && !body_cont.empty())
        r = run_chunks(&cont, body_cont.data(), QML_CAST(uint32_t, body_cont.size()), st);
    if (r == QML_TENSOR_OK && !tail_first.empty())
        r = qml_tensor_gdn_recurrent(p, tail_first.data(), QML_CAST(uint32_t, tail_first.size()), st);
    if (r == QML_TENSOR_OK && !tail_cont.empty())
        r = qml_tensor_gdn_recurrent(&cont, tail_cont.data(), QML_CAST(uint32_t, tail_cont.size()), st);
    return r;
}
