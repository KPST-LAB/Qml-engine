// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// tensor/qml_tensor_moe_mma.cu — the expert block of a short pass with BF16 expert weights on mma.sync tensor cores
// (tensor/qml_tensor.h, qml_tensor_moe_mma_ffn; sm_80 and later). The pass's (token, slot) entries are sorted by expert into
// chunks of NP gathered rows (route_k, which also writes each token's row as bf16 once: the gate-up kernel reads a chunk's
// rows through the tokens of its gathered rows, no row is copied per entry), then:
//   mma_k<GU>  CTA = (chunk, MR weight rows), warps of 16 rows each: weight tiles (MR rows x BK values) and the chunk's
//              gathered rows (NP x BK) go through an ST-stage cp.async ring in shared memory (16-byte chunks swizzled by row),
//              ldmatrix to fragments, mma m16n8k16 bf16 with fp32 sums. GU: gate and up of the chunk's expert, silu(g) u ->
//              act bf16; down: the expert's down rows over act -> y fp32. MR 64, BK 64, ST 4; gate-up of chunks of up to 32
//              rows with K a multiple of 128: MR 32, BK 128, ST 3 (3 CTAs per SM on H200 where NP 32 had 2, and a launch
//              whose CTAs are not all resident ends later by about one CTA's time: 8 tokens x 8 slots, gate-up us per launch
//              at 32 / 36 / 40 distinct experts 51.8 / 65.8 / 67.9, with MR 64 53.9 / 74.1 / 78.1; a stage of 32 values is
//              slower by half). Chunks of 64 rows keep MR 64: every CTA reads the chunk's gathered rows again
//   mmaq_k<GU> mma_k for quantized experts (block types of 32 or 256 values): whole blocks of the weight tile go through the ring
//              as they are and are decoded in shared memory to the bf16 values of qml_tensor_dequant_bf16_experts, so the results
//              are mma_k's on the expanded weights without writing and reading them in global memory
//              A device kind may take both products of a pass of few rows an expert (qml_tensor_moe_ffn_t.products: B200)
//   wsum_k     a token's slots added in order (each product rounded)
// A gathered row's results depend only on its own column: the same bits for any routing or pass size.
// Every kernel waits first (qml_tensor_griddep_wait; mma_k's down on sm_100 after its first weight loads) and is launched by qml_tensor_launch (PDL, tensor/qml_tensor_launch.cuh).

#include "qml/qml_platform.h"
#include "tensor/qml_tensor.h"
#include "tensor/qml_tensor_decode.cuh"
#include "tensor/qml_tensor_launch.cuh"

#include <cuda_bf16.h>

#include <mutex>
#include <new>
#include <type_traits>

namespace
{
// weight rows per CTA, values per stage and stages of mma_k, and of its gate-up form (rows and values per expert are multiples of k_mr)
constexpr int k_mr = 64, k_bk = 64, k_st = 4, k_gu_mr = 32, k_gu_bk = 128, k_gu_st = 3;
constexpr int k_max_expert = 1024, k_max_k = 32;
// mmaq_k: weight rows of a CTA (gate and up 32 of each, down 64), values of a ring stage of the blocks as stored (whole blocks of
// every type), values decoded and multiplied at a time, stages of the blocks and of the B rows (k_q_db values each)
constexpr int k_q_mr = 64, k_q_bk = 256, k_q_db = 128, k_q_st = 2, k_q_bst = 3;
constexpr int k_wsum_ahead = 8;   // slots of a token whose values wsum_k loads before their products
// chunks an mma_k launch covers at most: a pass's worst case of chunks (rows / NP + experts) launched thousands of CTAs with
// nothing to do; past this many chunks a CTA walks on to its next one. B200, Qwen4-35B-A3B's shape (hidden 2048, width 512,
// 256 experts, 8 a token), us per block of 32 rows at 8 / 63 / 162 used experts, every chunk a CTA / 128 / 64 / 32:
// 45.3 / 40.6 / 40.8 / 41.0, 96.7 / 94.2 / 94.3 / 103.5, 182.4 / 182.0 / 187.2 / 215.1
constexpr int k_grid_chunks = 128;

struct chunk_t
{
    int e, p0, n, pad;
};

// mma_k down: a block's first weight stages loaded before the wait for gate and up. Only where it was measured: B200, Qwen4-35B-A3B's
// shape, the whole block 0.2 .. 1.1 us shorter at every row and expert count, the same bits
#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
constexpr bool k_down_early = true;
#else
constexpr bool k_down_early = false;
#endif

//------------------------------------------------------------
//Func : cp16 / cp_commit / cp_wait
//cp.async of 16 bytes global -> shared; close the issued copies as a group; wait until at most W groups are pending
//  in: dst, src (cp16); W (cp_wait)
// out: none
//------------------------------------------------------------
__device__ __forceinline__ void cp16(void * dst, const void * src)
{
    const uint32_t d = QML_CAST(uint32_t, __cvta_generic_to_shared(dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(d), "l"(src) : "memory");
}
__device__ __forceinline__ void cp_commit()
{
    asm volatile("cp.async.commit_group;" ::: "memory");
}
template <int W> __device__ __forceinline__ void cp_wait()
{
    asm volatile("cp.async.wait_group %0;" ::"n"(W) : "memory");
}

//------------------------------------------------------------
//Func : ldm4 / ldm2
//ldmatrix of four / two 8 x 8 bf16 matrices (this lane's row address)
//  in: p; r (out)
// out: none
//------------------------------------------------------------
__device__ __forceinline__ void ldm4(const void * p, uint32_t * r)
{
    const uint32_t a = QML_CAST(uint32_t, __cvta_generic_to_shared(p));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}
__device__ __forceinline__ void ldm2(const void * p, uint32_t * r)
{
    const uint32_t a = QML_CAST(uint32_t, __cvta_generic_to_shared(p));
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];" : "=r"(r[0]), "=r"(r[1]) : "r"(a));
}

//------------------------------------------------------------
//Func : mma16816
//d += a b (m16n8k16, bf16 in, fp32 sums)
//  in: d (in/out) [4]; a [4]; b [2]
// out: none
//------------------------------------------------------------
__device__ __forceinline__ void mma16816(float * d, const uint32_t * a, const uint32_t * b)
{
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

//------------------------------------------------------------
//Func : route_k
//block 0: entries (token t, slot j) ranked per expert, each expert's rows padded to a multiple of np, the chunk table, the
//gathered row of every entry and the token of every gathered row. Blocks 1 .. n_tok (the same launch: they do not wait for
//the ranking): token t's input row as bf16, read and converted once (a thread converts 8 values, all loaded before their
//conversion; two 16-byte loads when the input rows are 16-byte aligned); mma_k reads a chunk's rows through tok, so no row is
//copied per entry
//  in: ids, ids_nb1 (bytes); k; n_tok; n_expert; np; gidx (out) [n_tok k]; chunks (out); meta (out): chunks, rows, 0, 0; tok (out)
//      [rows]: the token of a gathered row; in, in_nb2 (bytes), wide — input rows 16-byte aligned; hidden (a multiple of 8);
//      xb (out) [n_tok][hidden]
// out: none
//------------------------------------------------------------
__global__ void __launch_bounds__(1024) route_k(const int32_t * ids, size_t ids_nb1, int k, int n_tok, int n_expert, int np, int * gidx,
                                                chunk_t * chunks, int * meta, int * tok, const float * in, size_t in_nb2, bool wide, int hidden,
                                                __nv_bfloat16 * xb)
{
    __shared__ int cnt[k_max_expert], base[k_max_expert], cbase[k_max_expert], wsum[32][2];
    qml_tensor_griddep_wait();
    if (blockIdx.x)
    {
        const int t = blockIdx.x - 1;
        const float * x = QML_PTR_CAST(const float *, QML_PTR_CAST(const char *, in) + QML_CAST(size_t, t) * in_nb2);
        for (int i = threadIdx.x * 8; i < hidden; i += blockDim.x * 8)
        {
            float v[8];
            if (wide)
            {
                const float4 a = *QML_PTR_CAST(const float4 *, x + i), b = *QML_PTR_CAST(const float4 *, x + i + 4);
                v[0] = a.x, v[1] = a.y, v[2] = a.z, v[3] = a.w, v[4] = b.x, v[5] = b.y, v[6] = b.z, v[7] = b.w;
            }
            else
            {
#pragma unroll
                for (int q = 0; q < 8; q++)
                    v[q] = x[i + q];
            }
            __nv_bfloat162 h[4];
#pragma unroll
            for (int q = 0; q < 4; q++)
                h[q] = __floats2bfloat162_rn(v[2 * q], v[2 * q + 1]);
            *QML_PTR_CAST(uint4 *, xb + QML_CAST(size_t, t) * hidden + i) =
                make_uint4(*QML_PTR_CAST(const uint32_t *, &h[0]), *QML_PTR_CAST(const uint32_t *, &h[1]), *QML_PTR_CAST(const uint32_t *, &h[2]), *QML_PTR_CAST(const uint32_t *, &h[3]));
        }
        return;
    }
    const int n = n_tok * k;
    for (int e = threadIdx.x; e < n_expert; e += blockDim.x)
        cnt[e] = 0;
    __syncthreads();
    for (int i = threadIdx.x; i < n; i += blockDim.x)
        gidx[i] = atomicAdd(&cnt[*QML_PTR_CAST(const int32_t *, QML_PTR_CAST(const char *, ids) + QML_CAST(size_t, i / k) * ids_nb1 + QML_CAST(size_t, i % k) * 4)], 1);
    __syncthreads();
    // expert e (thread e): its padded rows and chunks, the rows and chunks of the experts before it (prefix sums in expert
    // order: a scan in each warp, then the warp totals), then its chunk entries
    {
        const int e = threadIdx.x, lane = e & 31, wi = e >> 5;
        const int c = e < n_expert ? cnt[e] : 0, nch = (c + np - 1) / np;
        int r = nch * np, q = nch;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1)
        {
            const int r2 = __shfl_up_sync(0xffffffffu, r, o), q2 = __shfl_up_sync(0xffffffffu, q, o);
            if (lane >= o)
                r += r2, q += q2;
        }
        if (lane == 31)
            wsum[wi][0] = r, wsum[wi][1] = q;
        __syncthreads();
        int ro = 0, qo = 0;
        for (int w = 0; w < wi; w++)
            ro += wsum[w][0], qo += wsum[w][1];
        if (e < n_expert)
        {
            base[e] = ro + r - nch * np, cbase[e] = qo + q - nch;
            for (int j = 0; j < nch; j++)
                chunks[cbase[e] + j] = { e, base[e] + j * np, min(np, c - j * np), 0 };
        }
        if (e == QML_CAST(int, blockDim.x) - 1)
            meta[0] = qo + q, meta[1] = ro + r, meta[2] = meta[3] = 0;
    }
    __syncthreads();
    for (int i = threadIdx.x; i < n; i += blockDim.x)
    {
        const int e = *QML_PTR_CAST(const int32_t *, QML_PTR_CAST(const char *, ids) + QML_CAST(size_t, i / k) * ids_nb1 + QML_CAST(size_t, i % k) * 4);
        gidx[i] = base[e] + gidx[i];
        tok[gidx[i]] = i / k;
    }
}

//------------------------------------------------------------
//Func : mma_k
//see the file comment. Shared memory per stage: A0 (and A1 for GU) MR rows x 2 BK bytes, B NP rows x 2 BK bytes; 16-byte
//chunk c of row r at c ^ (r & 7). 2 MR threads. W: MR, BK, ST of the gate-up form (K a multiple of k_gu_bk), else of down
//  in: w0, w1 — weights (gate, up; or down twice), nb1 — row bytes; rows_e — weight rows per expert; K; tiles — CTAs per
//      chunk; chunks, meta; xb — GU: the tokens' rows [tokens][K] bf16, a chunk's rows read through tok (the token of a
//      gathered row; a padding row reads the chunk's first row: its results are not stored); down: the gathered rows
//      [rows][K] bf16 (act), tok not read; act (GU out) [rows][rows_e] bf16; y (down out) [rows][rows_e]
// out: none
//------------------------------------------------------------
template <bool GU, int NP, bool W>
__global__ void __launch_bounds__(128) mma_k(const uint8_t * w0, const uint8_t * w1, size_t nb1, int rows_e, int K, int tiles, const chunk_t * chunks,
                                             const int * meta, const __nv_bfloat16 * xb, const int * tok, __nv_bfloat16 * act, float * y)
{
    constexpr int NA = GU ? 2 : 1, MR = W ? k_gu_mr : k_mr, BK = W ? k_gu_bk : k_bk, ST = W ? k_gu_st : k_st, NT = MR * 2, RB = BK * 2,
                  CW = BK / 8, CS = W ? 4 : 3, a_b = MR * RB, st_b = NA * a_b + NP * RB;
    // sm_100: a down block reads its chunk (route_k's, complete before gate and up began) and its first weight stages before
    // the wait for gate and up; their act rows after it
    constexpr bool EARLY = !GU && k_down_early;
    if (!EARLY)
        qml_tensor_griddep_wait();
    extern __shared__ __align__(128) uint8_t sm[];
    // the grid covers G chunks (k_grid_chunks at most): a CTA takes its chunk and every G-th one after it; the chunks'
    // computations are apart, so the bits are those of a CTA per chunk
    const int nc = __ldg(meta), G = QML_CAST(int, gridDim.x) / tiles;
    for (int c = blockIdx.x / tiles; c < nc; c += G)
    {
    const chunk_t ck = chunks[c];
    const int r0 = (blockIdx.x % tiles) * MR, t = threadIdx.x, lane = t & 31, w = t >> 5, nk = K / BK;
    const uint8_t * a0g = w0 + QML_CAST(size_t, ck.e * rows_e + r0) * nb1, * a1g = w1 + QML_CAST(size_t, ck.e * rows_e + r0) * nb1;
    const __nv_bfloat16 * bg = xb + QML_CAST(size_t, ck.p0) * K;
    // thread t loads 16-byte chunk cc of the rows rt, rt + RS, ... of a tile: its addresses are a base and a step per row, and
    // the loops have compile-time trip counts (a loop from t is not unrolled, and each chunk would cost a 64-bit r * nb1)
    constexpr int RS = NT / CW;
    static_assert(MR * CW % NT == 0 && NP * CW % NT == 0, "16-byte chunks per thread");
    const int rt = t >> CS, cc = t & (CW - 1);
    const uint8_t * a0t = a0g + QML_CAST(size_t, rt) * nb1 + cc * 16, * a1t = a1g + QML_CAST(size_t, rt) * nb1 + cc * 16;
    const size_t a_step = QML_CAST(size_t, RS) * nb1;
    const uint8_t * bt[NP * CW / NT];   // this thread's 16-byte chunk of each of its B rows
#pragma unroll
    for (int n = 0; n < NP * CW / NT; n++)
    {
        const int r = rt + n * RS;
        bt[n] = GU ? QML_PTR_CAST(const uint8_t *, xb + QML_CAST(size_t, tok[ck.p0 + (r < ck.n ? r : 0)]) * K) + cc * 16
                   : QML_PTR_CAST(const uint8_t *, bg) + (QML_CAST(size_t, r) * K + cc * 8) * 2;
    }
    auto load_a = [&](int s, int kt) {
        uint8_t * st = sm + s * st_b;
        const int k0 = kt * BK;
#pragma unroll
        for (int n = 0; n < MR * CW / NT; n++)
        {
            const int r = rt + n * RS, so = r * RB + ((cc ^ (r & 7)) << 4);
            cp16(st + so, a0t + QML_CAST(size_t, n) * a_step + k0 * 2);
            if (GU)
                cp16(st + a_b + so, a1t + QML_CAST(size_t, n) * a_step + k0 * 2);
        }
    };
    auto load_b = [&](int s, int kt) {
        uint8_t * st = sm + s * st_b;
        const int k0 = kt * BK;
#pragma unroll
        for (int n = 0; n < NP * CW / NT; n++)
        {
            const int r = rt + n * RS;
            cp16(st + NA * a_b + r * RB + ((cc ^ (r & 7)) << 4), bt[n] + k0 * 2);
        }
    };
    float acc0[NP / 8][4], acc1[NP / 8][4];
#pragma unroll
    for (int j = 0; j < NP / 8; j++)
#pragma unroll
        for (int q = 0; q < 4; q++)
            acc0[j][q] = 0.0f, acc1[j][q] = 0.0f;
    const bool early = EARLY && c == QML_CAST(int, blockIdx.x) / tiles;
    if (early)
    {
#pragma unroll
        for (int s = 0; s < ST - 1; s++)
            if (s < nk)
                load_a(s, s);
        qml_tensor_griddep_wait();
    }
#pragma unroll
    for (int s = 0; s < ST - 1; s++)
    {
        if (s < nk)
        {
            if (!early)
                load_a(s, s);
            load_b(s, s);
        }
        cp_commit();
    }
    // this lane's ldmatrix rows: A (16 rows of the warp, two 8-value halves), B (8 rows of an n tile, two halves)
    const int ar = w * 16 + (lane & 7) + ((lane >> 3) & 1) * 8, ah = lane >> 4, br = lane & 7, bh = (lane >> 3) & 1;
    for (int kt = 0; kt < nk; kt++)
    {
        cp_wait<ST - 2>();
        __syncthreads();
        const uint8_t * st = sm + (kt % ST) * st_b, * sb = st + NA * a_b;
#pragma unroll
        for (int kk = 0; kk < BK / 16; kk++)
        {
            uint32_t a0[4], a1[4];
            ldm4(st + ar * RB + (((2 * kk + ah) ^ (ar & 7)) << 4), a0);
            if (GU)
                ldm4(st + a_b + ar * RB + (((2 * kk + ah) ^ (ar & 7)) << 4), a1);
#pragma unroll
            for (int j = 0; j < NP / 8; j++)
            {
                const int r = j * 8 + br;
                uint32_t b[2];
                ldm2(sb + r * RB + (((2 * kk + bh) ^ (r & 7)) << 4), b);
                mma16816(acc0[j], a0, b);
                if (GU)
                    mma16816(acc1[j], a1, b);
            }
        }
        const int nx = kt + ST - 1;
        if (nx < nk)
            load_a(nx % ST, nx), load_b(nx % ST, nx);
        cp_commit();
    }
    cp_wait<0>();
    // accumulator q of n tile j: weight row 16 w + lane / 4 (+ 8 for q >= 2), gathered row 8 j + 2 (lane % 4) + q % 2
#pragma unroll
    for (int j = 0; j < NP / 8; j++)
#pragma unroll
        for (int q = 0; q < 4; q++)
        {
            const int row = w * 16 + (lane >> 2) + (q >= 2 ? 8 : 0), col = 8 * j + 2 * (lane & 3) + (q & 1);
            if (col >= ck.n)
                continue;
            const size_t at = QML_CAST(size_t, ck.p0 + col) * rows_e + r0 + row;
            if (GU)
            {
                const float g = acc0[j][q], u = acc1[j][q];
                act[at] = __float2bfloat16_rn(__fmul_rn(__fdiv_rn(g, __fadd_rn(1.0f, expf(-g))), u));   // as ggml_swiglu
            }
            else
                y[at] = acc0[j][q];
        }
    __syncthreads();   // every thread is through with the stages before the next chunk's loads
    }
    if (EARLY && QML_CAST(int, blockIdx.x) / tiles >= nc)
        qml_tensor_griddep_wait();                                   // a block without a chunk: the kernel after it may start
}

// shared-memory bytes of a row's k_q_bk values as stored, from the 16-byte boundary at or before them; mmaq_k's for chunks of NP rows
template <int T> constexpr int q_stride = (QML_CAST(int, fmt<T>::bb * (k_q_bk / fmt<T>::bv)) + 15 + 15) / 16 * 16;
template <int NP, int T> constexpr int q_smem = k_q_mr * k_q_db * 2 + k_q_st * k_q_mr * q_stride<T> + k_q_bst * NP * k_q_db * 2;

//------------------------------------------------------------
//Func : q_values
//a decoded group's 32 values as bf16 (four 16-byte pieces), each the value of qml_tensor_dequant_bf16_experts
//  in: T; w — gdec of the group; o (out) [16]
// out: none
//------------------------------------------------------------
template <int T> __device__ __forceinline__ void q_values(const gw_t & w, uint32_t * o)
{
    constexpr bool KM = T == QML_TENSOR_T_Q4_K || T == QML_TENSOR_T_Q5_K, KS = T == QML_TENSOR_T_Q6_K || T == QML_TENSOR_T_Q3_K;
    const float s0 = KS ? __fmul_rn(w.a, QML_CAST(float, w.ia)) : w.a, s1 = KS ? __fmul_rn(w.a, QML_CAST(float, w.ib)) : w.a;
#pragma unroll
    for (int i = 0; i < 8; i++)
    {
        float q[4];
        bytes_f(KM ? w.c[i] : w.c[i] ^ 0x80808080u, KM ? 0.0f : 128.0f, q);
#pragma unroll
        for (int j = 0; j < 4; j++)
        {
            q[j] = __fmul_rn(i < 4 ? s0 : s1, q[j]);
            if constexpr (KM)
                q[j] = __fsub_rn(q[j], w.b);
        }
        const __nv_bfloat162 a = __floats2bfloat162_rn(q[0], q[1]), b = __floats2bfloat162_rn(q[2], q[3]);
        o[2 * i] = *QML_PTR_CAST(const uint32_t *, &a), o[2 * i + 1] = *QML_PTR_CAST(const uint32_t *, &b);
    }
}

//------------------------------------------------------------
//Func : mmaq_k
//mma_k with quantized weights of block type T. Shared memory: A (gate then up, or down: k_q_mr rows x k_q_db bf16 values) decoded
//for the current part; k_q_st stages of the weight rows' blocks as stored; k_q_bst parts of the chunk's B rows
//  in: as mma_k (w0, w1: gate, up; or down twice; K a multiple of k_q_bk)
// out: none
//------------------------------------------------------------
template <bool GU, int NP, int T>
__global__ void __launch_bounds__(128) mmaq_k(const uint8_t * w0, const uint8_t * w1, size_t nb1, int rows_e, int K, int tiles, const chunk_t * chunks,
                                              const int * meta, const __nv_bfloat16 * xb, const int * tok, __nv_bfloat16 * act, float * y)
{
    constexpr int NA = GU ? 2 : 1, MR = k_q_mr / NA, NT = MR * 2, BK = k_q_bk, DB = k_q_db, RA = DB * 2, QB = q_stride<T>, a_b = k_q_mr * RA,
                  st_b = k_q_mr * QB, b_0 = a_b + k_q_st * st_b, UB = QML_CAST(int, fmt<T>::bb * (BK / fmt<T>::bv));
    qml_tensor_griddep_wait();
    extern __shared__ __align__(128) uint8_t sm[];
    const int nc = __ldg(meta), G = QML_CAST(int, gridDim.x) / tiles;
    for (int c = blockIdx.x / tiles; c < nc; c += G)
    {
    const chunk_t ck = chunks[c];
    const int r0 = (blockIdx.x % tiles) * MR, t = threadIdx.x, lane = t & 31, w = t >> 5, nd = K / DB;
    auto row_of = [&](int r) { return (r < MR ? w0 : w1) + QML_CAST(size_t, ck.e * rows_e + r0 + (r < MR ? r : r - MR)) * nb1; };
    // part i: its B rows, and with a stage's first part the stage's blocks; one cp.async group
    auto load = [&](int i) {
        if (i < nd && i % (BK / DB) == 0)
        {
            const int k = i / (BK / DB);
            uint8_t * st = sm + a_b + k % k_q_st * st_b;
            // the blocks as stored: whole 16-byte pieces around them (the pieces past a row's blocks are not copied)
            for (int j = t; j < k_q_mr * (QB / 16); j += NT)
            {
                const int r = j / (QB / 16), p = j % (QB / 16);
                const uint8_t * src = row_of(r) + QML_CAST(size_t, k) * UB;
                const int off = QML_CAST(int, QML_PTR_CAST(uintptr_t, src) & 15);
                if (p * 16 < off + UB)
                    cp16(st + r * QB + p * 16, src - off + p * 16);
            }
        }
        if (i < nd)
            for (int j = t; j < NP * (RA / 16); j += NT)
            {
                const int r = j / (RA / 16), p = j % (RA / 16);
                const __nv_bfloat16 * b = GU ? xb + QML_CAST(size_t, tok[ck.p0 + (r < ck.n ? r : 0)]) * K : xb + QML_CAST(size_t, ck.p0 + r) * K;
                cp16(sm + b_0 + (i % k_q_bst * NP + r) * RA + ((p ^ (r & 7)) << 4), b + i * DB + p * 8);
            }
        cp_commit();
    };
    float acc0[NP / 8][4], acc1[NP / 8][4];
#pragma unroll
    for (int j = 0; j < NP / 8; j++)
#pragma unroll
        for (int q = 0; q < 4; q++)
            acc0[j][q] = 0.0f, acc1[j][q] = 0.0f;
#pragma unroll
    for (int i = 0; i < k_q_bst - 1; i++)
        load(i);
    const int ar = w * 16 + (lane & 7) + ((lane >> 3) & 1) * 8, ah = lane >> 4, br = lane & 7, bh = (lane >> 3) & 1;
    for (int i = 0; i < nd; i++)
    {
        cp_wait<k_q_bst - 2>();
        __syncthreads();
        const int kt = i / (BK / DB), h = i % (BK / DB);
        const uint8_t * st = sm + a_b + kt % k_q_st * st_b, * sb = sm + b_0 + i % k_q_bst * NP * RA;
        // decode: groups of 32 values, a row's groups at the 16-byte pieces' places ldmatrix reads
#pragma unroll
        for (int n = 0; n < k_q_mr * (DB / 32) / NT; n++)
        {
            const int j = t + n * NT, r = j / (DB / 32), g = j % (DB / 32), p0 = h * DB + g * 32;
            const int off = QML_CAST(int, (QML_PTR_CAST(uintptr_t, row_of(r)) + QML_CAST(size_t, kt) * UB) & 15);
            uint32_t o[16];
            q_values<T>(gdec<T, false>(st + r * QB + off + p0 / QML_CAST(int, fmt<T>::bv) * QML_CAST(int, fmt<T>::bb), QML_CAST(uint32_t, p0) % fmt<T>::bv), o);
#pragma unroll
            for (int q = 0; q < 4; q++)
                *QML_PTR_CAST(uint4 *, sm + r * RA + (((4 * g + q) ^ (r & 7)) << 4)) = make_uint4(o[4 * q], o[4 * q + 1], o[4 * q + 2], o[4 * q + 3]);
        }
        __syncthreads();
#pragma unroll
        for (int kk = 0; kk < DB / 16; kk++)
        {
            uint32_t a0[4], a1[4];
            ldm4(sm + ar * RA + (((2 * kk + ah) ^ (ar & 7)) << 4), a0);
            if (GU)
                ldm4(sm + (MR + ar) * RA + (((2 * kk + ah) ^ (ar & 7)) << 4), a1);
#pragma unroll
            for (int j = 0; j < NP / 8; j++)
            {
                const int r = j * 8 + br;
                uint32_t b[2];
                ldm2(sb + r * RA + (((2 * kk + bh) ^ (r & 7)) << 4), b);
                mma16816(acc0[j], a0, b);
                if (GU)
                    mma16816(acc1[j], a1, b);
            }
        }
        __syncthreads();                                      // the stage and the decoded rows are written again
        load(i + k_q_bst - 1);
    }
    cp_wait<0>();
#pragma unroll
    for (int j = 0; j < NP / 8; j++)
#pragma unroll
        for (int q = 0; q < 4; q++)
        {
            const int row = w * 16 + (lane >> 2) + (q >= 2 ? 8 : 0), col = 8 * j + 2 * (lane & 3) + (q & 1);
            if (col >= ck.n)
                continue;
            const size_t at = QML_CAST(size_t, ck.p0 + col) * rows_e + r0 + row;
            if (GU)
            {
                const float g = acc0[j][q], u = acc1[j][q];
                act[at] = __float2bfloat16_rn(__fmul_rn(__fdiv_rn(g, __fadd_rn(1.0f, expf(-g))), u));   // as mma_k
            }
            else
                y[at] = acc0[j][q];
        }
    __syncthreads();
    }
}

//------------------------------------------------------------
//Func : wsum_k
//block (t, piece of 4 values per thread): sum[t][i] = w[t][0] y[row(t, 0)][i] + w[t][1] y[row(t, 1)][i] + ... (each product
//rounded, slot order); the values of k_wsum_ahead slots loaded (16 bytes each) before their products. Only y and mix_add are
//read after the wait for the previous kernel (the down product): the slot weights, the rows and the other mix inputs come from
//kernels before it, complete once this kernel starts (the down kernel lets it start after its own wait; B200 Qwen4 32 rows: this
//kernel ended 5.1 us after the down product, vLLM's 2.7); mix_add comes from the second stream (mix_wait)
//  in: y [rows][hidden] (16-byte aligned rows); gidx; k; wsum, wsum_nb1, wsum_nb2 (bytes); hidden (a multiple of 4); sum,
//      sum_nb1 (bytes)
// out: none
//------------------------------------------------------------
__global__ void __launch_bounds__(256) wsum_k(const float * y, const int * gidx, int k, const float * wsum, size_t wsum_nb1, size_t wsum_nb2,
                                              int hidden, float * sum, size_t sum_nb1, float * mx, uint32_t mn, const float * mc, const float * mh,
                                              uint64_t mh_rs, const float * ma, const float * madd)
{
    const int t = blockIdx.x, i = (blockIdx.y * blockDim.x + threadIdx.x) * 4;
    if (i >= hidden)
    {
        qml_tensor_griddep_wait();
        return;
    }
    // the first slots' weights and rows, the mix's inputs but mix_add: loaded before the wait
    float wv0[k_wsum_ahead];
    int g0[k_wsum_ahead];
#pragma unroll
    for (int q = 0; q < k_wsum_ahead; q++)
    {
        const int j = q < k ? q : 0;
        wv0[q] = *QML_PTR_CAST(const float *, QML_PTR_CAST(const char *, wsum) + QML_CAST(size_t, t) * wsum_nb2 + QML_CAST(size_t, j) * wsum_nb1);
        g0[q] = gidx[t * k + j];
    }
    float4 mhv = make_float4(0.f, 0.f, 0.f, 0.f), mav = mhv, mdv = mhv, mxv[8];
    if (mx)
    {
        mhv = *QML_PTR_CAST(const float4 *, mh + QML_CAST(size_t, t) * mh_rs + i);
        mav = *QML_PTR_CAST(const float4 *, ma + QML_CAST(size_t, t) * hidden + i);
#pragma unroll
        for (uint32_t j = 0; j < 8; j++)
            if (j < mn)
                mxv[j] = *QML_PTR_CAST(const float4 *, mx + (QML_CAST(size_t, t) * mn + j) * hidden + i);
    }
    qml_tensor_griddep_wait();
    // mix_add (the shared expert's output) after the wait: it comes from the second stream, joined just before this kernel
    // (mix_wait), and that kernel may still run when this one starts (read before the wait: replies differed run to run, H200
    // Qwen4 with MTP)
    if (mx && madd)
        mdv = *QML_PTR_CAST(const float4 *, madd + QML_CAST(size_t, t) * hidden + i);
    float s[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int j0 = 0; j0 < k; j0 += k_wsum_ahead)
    {
        float wv[k_wsum_ahead];
        float4 yv[k_wsum_ahead];
#pragma unroll
        for (int q = 0; q < k_wsum_ahead; q++)
        {
            const int j = j0 + q < k ? j0 + q : j0;   // past the last slot: slot j0 again (not used)
            wv[q] = j0 ? *QML_PTR_CAST(const float *, QML_PTR_CAST(const char *, wsum) + QML_CAST(size_t, t) * wsum_nb2 + QML_CAST(size_t, j) * wsum_nb1) : wv0[q];
            yv[q] = *QML_PTR_CAST(const float4 *, y + QML_CAST(size_t, j0 ? gidx[t * k + j] : g0[q]) * hidden + i);
        }
#pragma unroll
        for (int q = 0; q < k_wsum_ahead; q++)
            if (j0 + q < k)
            {
                const float v[4] = {__fmul_rn(wv[q], yv[q].x), __fmul_rn(wv[q], yv[q].y), __fmul_rn(wv[q], yv[q].z), __fmul_rn(wv[q], yv[q].w)};
#pragma unroll
                for (int c = 0; c < 4; c++)
                    s[c] = j0 + q ? __fadd_rn(s[c], v[c]) : v[c];
            }
    }
    if (mx)
    {
        // the FFN site's mix (as g_mix_k with add_a = this sum): h + s (+ add) - a into every stream
        const float * cr = mc + QML_CAST(size_t, t) * (2 * mn + mn * mn);
        float * xr = mx + QML_CAST(size_t, t) * mn * hidden;
        const float hin[4] = {mhv.x, mhv.y, mhv.z, mhv.w}, ain[4] = {mav.x, mav.y, mav.z, mav.w}, din[4] = {mdv.x, mdv.y, mdv.z, mdv.w};
        float od[4];
#pragma unroll
        for (int c = 0; c < 4; c++)
        {
            float hv = __fadd_rn(hin[c], s[c]);
            if (madd)
                hv = __fadd_rn(hv, din[c]);
            od[c] = hv - ain[c];
        }
#pragma unroll
        for (uint32_t j = 0; j < 8; j++)
            if (j < mn)
            {
                const float cj = cr[j];
                float4 v = mxv[j];
                v.x += cj * od[0], v.y += cj * od[1], v.z += cj * od[2], v.w += cj * od[3];
                *QML_PTR_CAST(float4 *, xr + QML_CAST(size_t, j) * hidden + i) = v;
            }
        return;
    }
    float * o = QML_PTR_CAST(float *, QML_PTR_CAST(char *, sum) + QML_CAST(size_t, t) * sum_nb1) + i;
#pragma unroll
    for (int c = 0; c < 4; c++)
        o[c] = s[c];
}

//------------------------------------------------------------
//Func : launch
//one mma_k instance (dynamic shared memory set once per instance)
//  in: GU, NP, W; the kernel's arguments; chunks_cap — chunks the grid covers; st
// out: status
//------------------------------------------------------------
template <bool GU, int NP, bool W>
qml_tensor_status_t launch(const uint8_t * w0, const uint8_t * w1, size_t nb1, int rows_e, int K, int chunks_cap, const chunk_t * chunks, const int * meta,
                       const __nv_bfloat16 * xb, const int * tok, __nv_bfloat16 * act, float * y, cudaStream_t st)
{
    constexpr int MR = W ? k_gu_mr : k_mr, sm = (W ? k_gu_st : k_st) * ((GU ? 2 : 1) * MR + NP) * (W ? k_gu_bk : k_bk) * 2;
    const bool set = qml_tensor_per_device<bool>([&] { return cudaFuncSetAttribute(mma_k<GU, NP, W>, cudaFuncAttributeMaxDynamicSharedMemorySize, sm) == cudaSuccess; });
    if (!set)
        return QML_TENSOR_E_SPACE;
    const int tiles = rows_e / MR;
    chunks_cap = chunks_cap < k_grid_chunks ? chunks_cap : k_grid_chunks;
    qml_tensor_launch(mma_k<GU, NP, W>, dim3(QML_CAST(unsigned, chunks_cap * tiles)), dim3(MR * 2), sm, st, w0, w1, nb1, rows_e, K, tiles, chunks, meta, xb, tok, act, y);
    return cudaGetLastError() == cudaSuccess ? QML_TENSOR_OK : QML_TENSOR_E_CUDA;
}

//------------------------------------------------------------
//Func : launch_np
//the mma_k instance of a chunk size; gate-up of chunks of up to 32 rows takes the gate-up form where K is a multiple of its stage
//  in: GU; np — rows per chunk (16, 32, 64); as launch
// out: status
//------------------------------------------------------------
template <bool GU>
qml_tensor_status_t launch_np(int np, const uint8_t * w0, const uint8_t * w1, size_t nb1, int rows_e, int K, int chunks_cap, const chunk_t * chunks,
                          const int * meta, const __nv_bfloat16 * xb, const int * tok, __nv_bfloat16 * act, float * y, cudaStream_t st)
{
    if (GU && np <= 32 && K % k_gu_bk == 0)
    {
        if (np == 16)
            return launch<GU, 16, true>(w0, w1, nb1, rows_e, K, chunks_cap, chunks, meta, xb, tok, act, y, st);
        return launch<GU, 32, true>(w0, w1, nb1, rows_e, K, chunks_cap, chunks, meta, xb, tok, act, y, st);
    }
    if (np == 16)
        return launch<GU, 16, false>(w0, w1, nb1, rows_e, K, chunks_cap, chunks, meta, xb, tok, act, y, st);
    if (np == 32)
        return launch<GU, 32, false>(w0, w1, nb1, rows_e, K, chunks_cap, chunks, meta, xb, tok, act, y, st);
    return launch<GU, 64, false>(w0, w1, nb1, rows_e, K, chunks_cap, chunks, meta, xb, tok, act, y, st);
}

//------------------------------------------------------------
//Func : launch_q / launch_q_np
//the mmaq_k instance of a block type and a chunk size (as launch, launch_np)
//  in: GU; T / type; np; as launch
// out: status
//------------------------------------------------------------
template <bool GU, int NP, int T>
qml_tensor_status_t launch_q(const uint8_t * w0, const uint8_t * w1, size_t nb1, int rows_e, int K, int chunks_cap, const chunk_t * chunks, const int * meta,
                         const __nv_bfloat16 * xb, const int * tok, __nv_bfloat16 * act, float * y, cudaStream_t st)
{
    constexpr int MR = GU ? k_q_mr / 2 : k_q_mr, sm = q_smem<NP, T>;
    const bool set = qml_tensor_per_device<bool>([&] { return cudaFuncSetAttribute(mmaq_k<GU, NP, T>, cudaFuncAttributeMaxDynamicSharedMemorySize, sm) == cudaSuccess; });
    if (!set)
        return QML_TENSOR_E_SPACE;
    const int tiles = rows_e / MR;
    chunks_cap = chunks_cap < k_grid_chunks ? chunks_cap : k_grid_chunks;
    qml_tensor_launch(mmaq_k<GU, NP, T>, dim3(QML_CAST(unsigned, chunks_cap * tiles)), dim3(MR * 2), sm, st, w0, w1, nb1, rows_e, K, tiles, chunks, meta, xb, tok, act, y);
    return cudaGetLastError() == cudaSuccess ? QML_TENSOR_OK : QML_TENSOR_E_CUDA;
}
template <bool GU, class... A> qml_tensor_status_t launch_q_np(int type, int np, A... a)
{
    auto by_np = [&](auto t) {
        constexpr int T = decltype(t)::value;
        return np == 16 ? launch_q<GU, 16, T>(a...) : np == 32 ? launch_q<GU, 32, T>(a...) : launch_q<GU, 64, T>(a...);
    };
    switch (type)
    {
    case QML_TENSOR_T_Q4_K: return by_np(std::integral_constant<int, QML_TENSOR_T_Q4_K>{});
    case QML_TENSOR_T_Q5_K: return by_np(std::integral_constant<int, QML_TENSOR_T_Q5_K>{});
    case QML_TENSOR_T_Q6_K: return by_np(std::integral_constant<int, QML_TENSOR_T_Q6_K>{});
    case QML_TENSOR_T_Q3_K: return by_np(std::integral_constant<int, QML_TENSOR_T_Q3_K>{});
    case QML_TENSOR_T_Q4_0: return by_np(std::integral_constant<int, QML_TENSOR_T_Q4_0>{});
    case QML_TENSOR_T_Q8_0: return by_np(std::integral_constant<int, QML_TENSOR_T_Q8_0>{});
    default: return QML_TENSOR_E_ARG;
    }
}

//------------------------------------------------------------
//Func : q_wide
//  in: type
// out: true for the block types gdec reads by 16 bytes (their rows 16-byte aligned)
//------------------------------------------------------------
bool q_wide(int type)
{
    return type == QML_TENSOR_T_Q4_K || type == QML_TENSOR_T_Q5_K;
}

//------------------------------------------------------------
//Func : q_chunk
//the widest chunk of mmaq_k up to np rows whose shared memory the current device takes (RTX A6000, 99 KB: 32 rows for Q8_0)
//  in: gate, down — block types; np — 16, 32 or 64
// out: 16, 32 or 64
//------------------------------------------------------------
int q_chunk(int gate, int down, int np)
{
    const int most = qml_tensor_per_device<int>([] {
        int dev = 0, v = 0;
        return cudaGetDevice(&dev) == cudaSuccess && cudaDeviceGetAttribute(&v, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) == cudaSuccess ? v : 0;
    });
    auto need = [](int type, int n) {
        auto of = [&](auto t) {
            constexpr int T = decltype(t)::value;
            return n == 16 ? q_smem<16, T> : n == 32 ? q_smem<32, T> : q_smem<64, T>;
        };
        return type == QML_TENSOR_T_Q4_K   ? of(std::integral_constant<int, QML_TENSOR_T_Q4_K>{})
               : type == QML_TENSOR_T_Q5_K ? of(std::integral_constant<int, QML_TENSOR_T_Q5_K>{})
               : type == QML_TENSOR_T_Q6_K ? of(std::integral_constant<int, QML_TENSOR_T_Q6_K>{})
               : type == QML_TENSOR_T_Q3_K ? of(std::integral_constant<int, QML_TENSOR_T_Q3_K>{})
               : type == QML_TENSOR_T_Q4_0 ? of(std::integral_constant<int, QML_TENSOR_T_Q4_0>{})
                                           : of(std::integral_constant<int, QML_TENSOR_T_Q8_0>{});
    };
    while (np > 16 && std::max(need(gate, np), need(down, np)) > most)
        np /= 2;
    return np;
}

//------------------------------------------------------------
//Func : q_type
//  in: type
// out: true for the block types mmaq_k decodes
//------------------------------------------------------------
bool q_type(int type)
{
    return type == QML_TENSOR_T_Q4_K || type == QML_TENSOR_T_Q5_K || type == QML_TENSOR_T_Q6_K || type == QML_TENSOR_T_Q3_K || type == QML_TENSOR_T_Q4_0 || type == QML_TENSOR_T_Q8_0;
}
} // namespace

//------------------------------------------------------------
//Type : qml_tensor_moe_mma — workspace (grows with the largest pass)
//------------------------------------------------------------
struct qml_tensor_moe_mma
{
    void *     ws = nullptr;
    size_t     ws_bytes = 0;
    std::mutex mu;
};

//------------------------------------------------------------
//Func : qml_tensor_moe_mma_create / qml_tensor_moe_mma_destroy / qml_tensor_moe_mma_supported
//  in: as qml_tensor.h
// out: as qml_tensor.h
//------------------------------------------------------------
qml_tensor_status_t qml_tensor_moe_mma_create(qml_tensor_moe_mma_t ** out)
{
    if (!out)
        return QML_TENSOR_E_ARG;
    *out = new (std::nothrow) qml_tensor_moe_mma;
    return *out ? QML_TENSOR_OK : QML_TENSOR_E_SPACE;
}
void qml_tensor_moe_mma_destroy(qml_tensor_moe_mma_t * m)
{
    if (!m)
        return;
    cudaFree(m->ws);
    delete m;
}
int qml_tensor_moe_mma_supported(int gate_type, int up_type, int down_type, uint32_t hidden, uint32_t width)
{
    if (q_type(gate_type) && up_type == gate_type && q_type(down_type))
        return hidden && width && hidden % k_q_bk == 0 && width % k_q_bk == 0;
    return gate_type == QML_TENSOR_T_BF16 && up_type == QML_TENSOR_T_BF16 && down_type == QML_TENSOR_T_BF16 && hidden && width && hidden % k_mr == 0 &&
           width % k_mr == 0;
}

//------------------------------------------------------------
//Func : qml_tensor_moe_mma_ffn
//  in: m; f; st
// out: status
//------------------------------------------------------------
qml_tensor_status_t qml_tensor_moe_mma_ffn(qml_tensor_moe_mma_t * m, const qml_tensor_moe_ffn_t * f, cudaStream_t st)
{
    if (!m || !f || !f->gate || !f->up || !f->down || !f->in || !f->ids || !f->wsum || (!f->sum && !f->mix_x) || !f->n_tokens || !f->k_used ||
        (f->mix_x && (!f->mix_n || f->mix_n > 8 || !f->mix_coef || !f->mix_h || !f->mix_a)) ||
        f->k_used > k_max_k || f->n_expert > k_max_expert || f->gate_b || f->up_b || f->down_b || f->act || f->exp_gscale ||
        !qml_tensor_moe_mma_supported(f->gate_type, f->up_type, f->down_type, f->hidden, f->width) || f->up_nb1 != f->gate_nb1 ||
        (f->gate_type == QML_TENSOR_T_BF16 &&
         (QML_PTR_CAST(uintptr_t, f->gate) | QML_PTR_CAST(uintptr_t, f->up) | QML_PTR_CAST(uintptr_t, f->down) | f->gate_nb1 | f->down_nb1) % 16) ||
        (f->gate_type != QML_TENSOR_T_BF16 && f->cache_slot) ||
        // Q4_K and Q5_K blocks are read by 16 bytes
        ((q_wide(f->gate_type) && (QML_PTR_CAST(uintptr_t, f->gate) | QML_PTR_CAST(uintptr_t, f->up) | f->gate_nb1) % 16) ||
         (q_wide(f->down_type) && (QML_PTR_CAST(uintptr_t, f->down) | f->down_nb1) % 16)))
        return QML_TENSOR_E_ARG;
    const int E = QML_CAST(int, f->hidden), F = QML_CAST(int, f->width), NE = QML_CAST(int, f->n_expert), k = QML_CAST(int, f->k_used), T = QML_CAST(int, f->n_tokens);
    // chunk width by the mean rows per expert: a wider chunk reads each expert's weights fewer times
    const int mean = T * k / NE, np = mean <= 12 ? 16 : mean <= 24 ? 32 : 64;
    // the device kind's products (f->products: the same bits): chunks of 8 rows up to a row an expert (B200: 1 .. 32 tokens 0.4 .. 2 us
    // shorter than with 16, 64 tokens as long or 0.7 us longer)
    const bool dev = f->products && f->gate_type == QML_TENSOR_T_BF16 && np == 16 && !f->cache_slot && E % 128 == 0 && F % 128 == 0 && E >= 384 && F >= 384;
    const int NP = dev ? (T * k <= NE ? 8 : 16) : f->gate_type == QML_TENSOR_T_BF16 ? np : q_chunk(f->gate_type, f->down_type, np);
    const int rows_cap = T * k + NE * NP, chunks_cap = (T * k + NP - 1) / NP + NE;
    auto al = [](size_t b) { return (b + 255) / 256 * 256; };
    // gidx [T k], chunks, meta, tok [rows] (the token of a gathered row), xg bf16 [T][E] (the tokens' rows), act bf16 [rows][F], y f32 [rows][E]
    const size_t o_gidx = 0, o_chunks = o_gidx + al(QML_CAST(size_t, T) * QML_CAST(size_t, k) * 4),
                 o_meta = o_chunks + al(QML_CAST(size_t, chunks_cap) * sizeof(chunk_t)), o_tok = o_meta + 256, o_xg = o_tok + al(QML_CAST(size_t, rows_cap) * 4),
                 o_act = o_xg + al(QML_CAST(size_t, T) * QML_CAST(size_t, E) * 2),
                 o_y = o_act + al(QML_CAST(size_t, rows_cap) * QML_CAST(size_t, F) * 2), need = o_y + al(QML_CAST(size_t, rows_cap) * QML_CAST(size_t, E) * 4);
    std::lock_guard<std::mutex> lk(m->mu);
    if (m->ws_bytes < need)
    {
        cudaFree(m->ws);
        m->ws = nullptr, m->ws_bytes = 0;
        if (cudaMalloc(&m->ws, need) != cudaSuccess)
        {
            m->ws = nullptr;
            cudaGetLastError();
            return QML_TENSOR_E_SPACE;
        }
        m->ws_bytes = need;
    }
    uint8_t * w = QML_PTR_CAST(uint8_t *, m->ws);
    int * gidx = QML_CAST(int *, QML_CAST(void *, w + o_gidx)), * meta = QML_CAST(int *, QML_CAST(void *, w + o_meta)), * tok = QML_CAST(int *, QML_CAST(void *, w + o_tok));
    chunk_t * chunks = QML_CAST(chunk_t *, QML_CAST(void *, w + o_chunks));
    __nv_bfloat16 * xg = QML_CAST(__nv_bfloat16 *, QML_CAST(void *, w + o_xg)), * act = QML_CAST(__nv_bfloat16 *, QML_CAST(void *, w + o_act));
    float * y = QML_CAST(float *, QML_CAST(void *, w + o_y));
    // one launch: block 0 ranks the entries, blocks 1 .. T write the tokens' rows as bf16
    qml_tensor_launch(route_k, dim3(1 + QML_CAST(unsigned, T)), dim3(1024), 0, st, f->ids, f->ids_nb1, k, T, NE, NP, gidx, chunks, meta, tok, f->in, f->in_nb2,
                      (QML_PTR_CAST(uintptr_t, f->in) | f->in_nb2) % 16 == 0, E, xg);
    if (f->gate_type != QML_TENSOR_T_BF16)
    {
        const uint8_t * down = QML_PTR_CAST(const uint8_t *, f->down);
        qml_tensor_status_t q = launch_q_np<true>(f->gate_type, NP, QML_PTR_CAST(const uint8_t *, f->gate), QML_PTR_CAST(const uint8_t *, f->up), f->gate_nb1, F, E, chunks_cap,
                                                  QML_CAST(const chunk_t *, chunks), QML_CAST(const int *, meta), QML_CAST(const __nv_bfloat16 *, xg), QML_CAST(const int *, tok), act,
                                                  QML_CAST(float *, nullptr), st);
        if (q == QML_TENSOR_OK)
            q = launch_q_np<false>(f->down_type, NP, down, down, f->down_nb1, E, F, chunks_cap, QML_CAST(const chunk_t *, chunks), QML_CAST(const int *, meta),
                                   QML_CAST(const __nv_bfloat16 *, act), QML_CAST(const int *, tok), QML_CAST(__nv_bfloat16 *, nullptr), y, st);
        if (q != QML_TENSOR_OK)
            return q;
    }
    if (dev)
    {
        qml_tensor_moe_products_t p{};
        p.gate = f->gate, p.up = f->up, p.down = f->down, p.gate_nb1 = f->gate_nb1, p.down_nb1 = f->down_nb1, p.hidden = f->hidden, p.width = f->width;
        p.n_expert = f->n_expert, p.np = QML_CAST(uint32_t, NP), p.rows_cap = QML_CAST(uint32_t, rows_cap), p.chunks = chunks, p.meta = meta, p.xb = xg, p.tok = tok;
        p.act = act, p.y = y;
        const qml_tensor_status_t q = f->products(&p, st);
        if (q != QML_TENSOR_OK)
            return q;
    }
    const bool own = f->gate_type == QML_TENSOR_T_BF16 && !dev;
    qml_tensor_status_t r = !own ? QML_TENSOR_OK : launch_np<true>(NP, QML_PTR_CAST(const uint8_t *, f->gate), QML_PTR_CAST(const uint8_t *, f->up), f->gate_nb1, F, E, chunks_cap, chunks, meta, xg, tok,
                                        act, nullptr, st);
    if (r == QML_TENSOR_OK && own)
        r = launch_np<false>(NP, QML_PTR_CAST(const uint8_t *, f->down), QML_PTR_CAST(const uint8_t *, f->down), f->down_nb1, E, F, chunks_cap, chunks, meta, act, tok, nullptr, y,
                             st);
    if (r != QML_TENSOR_OK)
        return r;
    if (f->mix_x && f->mix_wait && cudaStreamWaitEvent(st, f->mix_wait, 0) != cudaSuccess)
        return QML_TENSOR_E_CUDA;
    qml_tensor_launch(wsum_k, dim3(QML_CAST(unsigned, T), QML_CAST(unsigned, (E / 4 + 255) / 256)), dim3(256), 0, st, y, gidx, k, f->wsum, f->wsum_nb1, f->wsum_nb2, E, f->sum, f->sum_nb1,
                      f->mix_x, f->mix_n, f->mix_coef, f->mix_h, f->mix_h_rs, f->mix_a, f->mix_add);
    return cudaGetLastError() == cudaSuccess ? QML_TENSOR_OK : QML_TENSOR_E_CUDA;
}
