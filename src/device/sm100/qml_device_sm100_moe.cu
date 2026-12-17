// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// device/qml_device_sm100_moe.cu — the whole expert block of a pass on B200 tensor cores (tcgen05, Tensor Memory, TMA;
// built for sm_100a only):
//   route_k    per expert, its (token, slot) entries; gathered rows padded per expert to the chunk width NP; the chunk
//              table (expert, first row, rows); no read-back to the host
//   gather_k   the token rows of every gathered row as bf16 (padding rows are not written)
//   moe_k      CTA = (chunk, 128 or 256 weight rows): the GGUF blocks of the weight rows come by TMA (16-byte aligned
//              windows), 8 warps decode them (one row each) to bf16 straight into Tensor Memory (tcgen05.st), where they
//              are the A operand of tcgen05.mma; warp 8 issues the TMA loads and the MMAs; the gathered rows are B.
//              gate and up into two accumulators, then silu(g) u -> act bf16; down: two 128-row parts -> y fp32
//   wsum_k     sum[t] = w[t][0] y[row(t, 0)] + w[t][1] y[row(t, 1)] + ... in slot order (each product rounded)
// Every output value's sums run over K in order (fixed 16-value MMA steps): the same bits for any routing, chunking or
// pass size (an entry's column in a chunk does not change its value). The parts every generation shares (decode, route,
// gather, weighted sum, host flow) are in qml_device_moe.cuh; this file has the tcgen05 MMAs and the API.

#include "qml/qml_platform.h"
#include "tensor/qml_tensor_launch.cuh"
#include "device/sm100/qml_device_sm100.h"
#include "device/common/qml_device_moe.cuh"

#include <algorithm>

namespace
{
//------------------------------------------------------------
//Func : sdesc / umma_commit
//the K-major 128-byte swizzle descriptor of a shared-memory tile (tcgen05 form); tcgen05.commit to an mbarrier
//  in: as each
// out: as each
//------------------------------------------------------------
__device__ __forceinline__ uint64_t sdesc(const void * p)
{
    return QML_CAST(uint64_t, (sa(p) >> 4) & 0x3FFF) | (1ull << 16) | (64ull << 32) | (1ull << 46) | (2ull << 61);
}
__device__ __forceinline__ void umma_commit(uint64_t * b)
{
    asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];" ::"r"(sa(b)) : "memory");
}

//------------------------------------------------------------
//Func : moe_k
//CTA = (chunk, weight rows r0 ..): GU — part 0 gate, part 1 up (rows r0 .. r0 + 127), silu(g) u -> act bf16 [row][rows_e];
//else parts = rows r0 .. r0 + 255 of one weight -> y fp32 [row][rows_e]. Threads 0 .. 255 = (part, row): the row's K
//step from shared memory into Tensor Memory per 64-value quarter (ring of NSL slots); thread 256: TMA loads two steps
//ahead and the MMAs of every quarter in order. TMEM columns: [0, A0) accumulators (part m at m NP), then NSL slots x 2
//parts x 32 columns
//  in: tx — gathered rows (bf16, box 64 x NP); tw0, tw1 — weight bytes (u8, box pitch x 128); rows_e — weight rows per
//      expert; K; tiles — CTAs per chunk; chunks, meta (meta[0] chunks); act, y
// out: none
//------------------------------------------------------------
template <int T, bool GU, int NP, int NSL>
__global__ void __launch_bounds__(288, 1) moe_k(const __grid_constant__ CUtensorMap tx, const __grid_constant__ CUtensorMap tw0,
                                               const __grid_constant__ CUtensorMap tw1, int rows_e, int K, int tiles, const chunk_t * chunks,
                                               const int * meta, __nv_bfloat16 * act, float * y)
{
#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
    constexpr uint32_t STEP = step_t<T>::step, SB = step_t<T>::sb, PITCH = step_t<T>::pitch, QPS = STEP / 64;
    constexpr uint32_t raw_b = 2 * BM * PITCH, xb_b = QPS * NP * BK * 2, TCOLS = 256, A0 = 2 * NP < 32 ? 32 : 2 * NP;
    static_assert(A0 + NSL * 64 <= TCOLS, "Tensor Memory columns");
    const int c = blockIdx.x / tiles;
    if (c >= __ldg(meta))
        return;
    const chunk_t ck = chunks[c];
    const int r0 = (blockIdx.x % tiles) * (GU ? BM : 2 * BM);
    extern __shared__ uint8_t dsm[];
    uint8_t * base = QML_PTR_CAST(uint8_t *, (QML_PTR_CAST(uintptr_t, dsm) + 1023) & ~QML_CAST(uintptr_t, 1023));
    uint8_t * xs = base, * raw = xs + 2 * xb_b;
    __shared__ __align__(8) uint64_t full[2], rfree[2], afull[NSL], aempty[NSL], done;
    __shared__ uint32_t tmem_base;
    const int t = threadIdx.x, warp = t >> 5, lane = t & 31, nks = K / QML_CAST(int, STEP);
    if (t == 0)
    {
        for (int s = 0; s < 2; s++)
            mbar_init(&full[s], 1), mbar_init(&rfree[s], 256);
        for (int s = 0; s < NSL; s++)
            mbar_init(&afull[s], 256), mbar_init(&aempty[s], 1);
        mbar_init(&done, 1);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    if (warp == 0)
    {
        asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;" ::"r"(sa(&tmem_base)), "r"(TCOLS));
        asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;");
    }
    __syncthreads();
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
    const uint32_t tmem = tmem_base;
    // instruction descriptor: D f32, A and B bf16, both K-major, N >> 3, M >> 4
    const uint32_t idesc = (1u << 4) | (1u << 7) | (1u << 10) | (QML_CAST(uint32_t, NP >> 3) << 17) | (QML_CAST(uint32_t, BM >> 4) << 24);
    const int grow0 = ck.e * rows_e + r0;
    const int m = (t >> 7) & 1, r = t & 127;
    const uint32_t my_lane = QML_CAST(uint32_t, (warp & 3) * 32) << 16;
#define QML_SM100_ISSUE(KS)                                                                                              \
    do                                                                                                                \
    {                                                                                                                 \
        const int s_ = (KS) & 1, c_ = (KS) * QML_CAST(int, SB) / 16 * 16;                                                       \
        mbar_expect(&full[s_], raw_b + xb_b);                                                                         \
        tma2d(raw + s_ * raw_b, &tw0, c_, grow0, &full[s_]);                                                          \
        tma2d(raw + s_ * raw_b + BM * PITCH, &tw1, c_, GU ? grow0 : grow0 + BM, &full[s_]);                           \
        for (int q_ = 0; q_ < QML_CAST(int, QPS); q_++)                                                                        \
            tma2d(xs + s_ * xb_b + q_ * NP * BK * 2, &tx, (KS) * QML_CAST(int, STEP) + q_ * 64, ck.p0, &full[s_]);             \
    } while (0)
    if (t == 256)
    {
        QML_SM100_ISSUE(0);
        if (nks > 1)
            QML_SM100_ISSUE(1);
        int qj = 0;
        for (int ks = 0; ks < nks; ks++)
        {
            const int s = ks & 1;
            for (int q = 0; q < QML_CAST(int, QPS); q++, qj++)
            {
                const int slot = qj % NSL;
                mbar_wait(&afull[slot], (qj / NSL) & 1);
                if (q == 0)
                    mbar_wait(&full[s], (ks >> 1) & 1);
                asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
                const uint64_t db = sdesc(xs + s * xb_b + q * NP * BK * 2);
#pragma unroll
                for (int mm = 0; mm < 2; mm++)
#pragma unroll
                    for (int k = 0; k < BK / 16; k++)
                        asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %4, 0;\ntcgen05.mma.cta_group::1.kind::f16 [%0], [%1], %2, %3, p;\n}"
                                     ::"r"(tmem + mm * NP), "r"(tmem + A0 + slot * 64 + mm * 32 + k * 8), "l"(db + 2 * k), "r"(idesc),
                                     "r"(QML_CAST(uint32_t, (ks | q | k) != 0)));
                umma_commit(&aempty[slot]);
            }
            if (ks == nks - 1)
                umma_commit(&done);
            if (ks + 2 < nks)
            {
                mbar_wait(&rfree[s], (ks >> 1) & 1);                      // every row's step read
                mbar_wait(&aempty[(qj - 1) % NSL], ((qj - 1) / NSL) & 1); // this step's gathered rows read by its MMAs
                QML_SM100_ISSUE(ks + 2);
            }
        }
    }
    else if (t < 256)
    {
        int qi = 0;
        for (int ks = 0; ks < nks; ks++)
        {
            const int s = ks & 1;
            mbar_wait(&full[s], (ks >> 1) & 1);
            blk_t<T> bk;
            bk.load(raw + s * raw_b + m * BM * PITCH + r * PITCH + (ks * SB) % 16);
            mbar_arrive(&rfree[s]);
#pragma unroll
            for (int q = 0; q < QML_CAST(int, QPS); q++, qi++)
            {
                const int slot = qi % NSL;
                uint32_t o[32];
                bk.quarter(q, o);
                if (qi >= NSL)
                    mbar_wait(&aempty[slot], ((qi / NSL) - 1) & 1);
                asm volatile("tcgen05.st.sync.aligned.32x32b.x32.b32 [%0], {%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32};"
                             ::"r"(tmem + my_lane + A0 + slot * 64 + m * 32), "r"(o[0]), "r"(o[1]), "r"(o[2]), "r"(o[3]), "r"(o[4]), "r"(o[5]),
                             "r"(o[6]), "r"(o[7]), "r"(o[8]), "r"(o[9]), "r"(o[10]), "r"(o[11]), "r"(o[12]), "r"(o[13]), "r"(o[14]), "r"(o[15]),
                             "r"(o[16]), "r"(o[17]), "r"(o[18]), "r"(o[19]), "r"(o[20]), "r"(o[21]), "r"(o[22]), "r"(o[23]), "r"(o[24]),
                             "r"(o[25]), "r"(o[26]), "r"(o[27]), "r"(o[28]), "r"(o[29]), "r"(o[30]), "r"(o[31])
                             : "memory");
                asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
                asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
                mbar_arrive(&afull[slot]);
            }
        }
    }
#undef QML_SM100_ISSUE
    if (t >= 256)
    {
        __syncthreads();
        return;
    }
    mbar_wait(&done, 0);
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
    const int rl = (warp & 3) * 32 + lane, cbase = (warp >> 2) * (NP / 2);
    const uint32_t ta = tmem + my_lane;
#pragma unroll
    for (int c0 = 0; c0 < NP / 2; c0 += 8)
    {
        uint32_t g[8], u[8];
        asm volatile("tcgen05.ld.sync.aligned.32x32b.x8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
                     : "=r"(g[0]), "=r"(g[1]), "=r"(g[2]), "=r"(g[3]), "=r"(g[4]), "=r"(g[5]), "=r"(g[6]), "=r"(g[7])
                     : "r"(ta + cbase + c0));
        asm volatile("tcgen05.ld.sync.aligned.32x32b.x8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
                     : "=r"(u[0]), "=r"(u[1]), "=r"(u[2]), "=r"(u[3]), "=r"(u[4]), "=r"(u[5]), "=r"(u[6]), "=r"(u[7])
                     : "r"(ta + NP + cbase + c0));
        asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
#pragma unroll
        for (int j = 0; j < 8; j++)
        {
            const int col = cbase + c0 + j;
            if (col >= ck.n)
                continue;
            const float gv = __uint_as_float(g[j]), uv = __uint_as_float(u[j]);
            const uint64_t row = QML_CAST(uint64_t, ck.p0 + col) * rows_e + r0 + rl;
            if (GU)
                act[row] = __float2bfloat16_rn(__fmul_rn(__fdiv_rn(gv, __fadd_rn(1.0f, expf(-gv))), uv));   // as ggml_swiglu
            else
                y[row] = gv, y[row + BM] = uv;
        }
    }
    asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
    __syncthreads();
    if (warp == 0)
        asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;" ::"r"(tmem), "r"(TCOLS));
#else
    __trap();
#endif
}

//------------------------------------------------------------
//Func : device_ok
// out: the current device is compute capability 10.0 (the sm_100a code of this file)
//------------------------------------------------------------
bool device_ok()
{
    int dev = 0, ma = 0, mi = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || cudaDeviceGetAttribute(&ma, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&mi, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess)
        return false;
    return ma == 10 && mi == 0;
}
} // namespace

//------------------------------------------------------------
//Type : sm100_moe — the shared state of moe_run (qml_device_moe.cuh)
//------------------------------------------------------------
struct sm100_moe : moe_state
{
};

//------------------------------------------------------------
//Func : sm100_moe_create
//  in: out (out)
// out: status
//------------------------------------------------------------
qml_tensor_status_t sm100_moe_create(sm100_moe_t ** out)
{
    if (!out)
        return QML_TENSOR_E_ARG;
    *out = new sm100_moe();
    return QML_TENSOR_OK;
}

//------------------------------------------------------------
//Func : sm100_moe_destroy
//  in: m
// out: none
//------------------------------------------------------------
void sm100_moe_destroy(sm100_moe_t * m)
{
    if (!m)
        return;
    if (m->ws)
        cudaFree(m->ws);
    delete m;
}

//------------------------------------------------------------
//Func : sm100_moe_supported
//  in: gate_type, up_type, down_type; hidden, width; quant
// out: 1 when sm100_moe_ffn runs them here
//------------------------------------------------------------
int sm100_moe_supported(int gate_type, int up_type, int down_type, uint32_t hidden, uint32_t width, int quant)
{
    static const bool dev = device_ok();
    return dev && quant == QML_DEVICE_QUANT_BF16 && gate_type != QML_TENSOR_T_BF16 && down_type != QML_TENSOR_T_BF16 && moe_types_ok(gate_type, up_type, down_type, hidden, width) ? 1 : 0;
}

namespace
{
//------------------------------------------------------------
//Func : launch_moe
//the gate.up or down kernel for one weight type and chunk width
//  in: GU, NP, NSL templates; type; tx, tw0, tw1; rows_e, K, tiles, n_ctas; chunks, meta; act, y; st
// out: status
//------------------------------------------------------------
template <bool GU, int NP, int NSL, int T>
qml_tensor_status_t launch_t(const CUtensorMap & tx, const CUtensorMap & tw0, const CUtensorMap & tw1, int rows_e, int K, int tiles, int n_ctas,
                         const chunk_t * chunks, const int * meta, __nv_bfloat16 * act, float * y, cudaStream_t st)
{
    constexpr size_t sm = 2 * (step_t<T>::step / 64) * NP * BK * 2 + 2 * (2 * BM * step_t<T>::pitch) + 1024;
    const bool set = qml_tensor_per_device<bool>([&] { return cudaFuncSetAttribute(moe_k<T, GU, NP, NSL>, cudaFuncAttributeMaxDynamicSharedMemorySize, QML_CAST(int, sm)) == cudaSuccess; });
    if (!set)
        return QML_TENSOR_E_CUDA;
    moe_k<T, GU, NP, NSL><<<n_ctas, 288, sm, st>>>(tx, tw0, tw1, rows_e, K, tiles, chunks, meta, act, y);
    return cudaGetLastError() == cudaSuccess ? QML_TENSOR_OK : QML_TENSOR_E_CUDA;
}
template <bool GU, int NP, int NSL>
qml_tensor_status_t launch_moe(int type, const CUtensorMap & tx, const CUtensorMap & tw0, const CUtensorMap & tw1, int rows_e, int K, int tiles,
                           int n_ctas, const chunk_t * chunks, const int * meta, __nv_bfloat16 * act, float * y, cudaStream_t st)
{
#define QML_SM100_T(TT) \
    case TT: return launch_t<GU, NP, NSL, TT>(tx, tw0, tw1, rows_e, K, tiles, n_ctas, chunks, meta, act, y, st);
    switch (type)
    {
        QML_SM100_T(QML_TENSOR_T_Q3_K)
        QML_SM100_T(QML_TENSOR_T_Q4_K)
        QML_SM100_T(QML_TENSOR_T_Q5_K)
        QML_SM100_T(QML_TENSOR_T_Q6_K)
        QML_SM100_T(QML_TENSOR_T_Q4_0)
        QML_SM100_T(QML_TENSOR_T_Q8_0)
    default: return QML_TENSOR_E_ARG;
    }
#undef QML_SM100_T
}
} // namespace

namespace
{
//------------------------------------------------------------
//Func : launch_np
//moe_run's launcher: the chunk width's kernel (NSL Tensor Memory slots: 3 for 16 and 32 columns, 2 for 64)
//  in: as moe_launch_fn
// out: status
//------------------------------------------------------------
qml_tensor_status_t launch_np(bool gu, int np, int type, const CUtensorMap & tx, const CUtensorMap & tw0, const CUtensorMap & tw1, int rows_e, int K,
                          int tiles, int n_ctas, const chunk_t * chunks, const int * meta, __nv_bfloat16 * act, float * y, cudaStream_t st)
{
    if (gu)
        return np == 16 ? launch_moe<true, 16, 3>(type, tx, tw0, tw1, rows_e, K, tiles, n_ctas, chunks, meta, act, y, st)
             : np == 32 ? launch_moe<true, 32, 3>(type, tx, tw0, tw1, rows_e, K, tiles, n_ctas, chunks, meta, act, y, st)
                        : launch_moe<true, 64, 2>(type, tx, tw0, tw1, rows_e, K, tiles, n_ctas, chunks, meta, act, y, st);
    return np == 16 ? launch_moe<false, 16, 3>(type, tx, tw0, tw1, rows_e, K, tiles, n_ctas, chunks, meta, act, y, st)
         : np == 32 ? launch_moe<false, 32, 3>(type, tx, tw0, tw1, rows_e, K, tiles, n_ctas, chunks, meta, act, y, st)
                    : launch_moe<false, 64, 2>(type, tx, tw0, tw1, rows_e, K, tiles, n_ctas, chunks, meta, act, y, st);
}
} // namespace

namespace
{
// the long-pass flow of BF16 experts (moe_run_long): the H200 kind's routing (rank_k, chunks_k, row_k: copied, the same
// rows), gate.up with the token rows gathered in its A reads and SwiGLU in its epilogue, down, the weighted sum (wsum_b_k)
constexpr int k_tc_st = 4;                                     // ring stages of tc_k: A 128 rows x 64 + B 256 rows x 64 (bf16)
constexpr int k_tc_stage = 16384 + 32768;
constexpr int k_tc_lag = 1;                                    // A stages marked full this many stages after their copies are asked
                                                               // (3 with 4 stages: gate.up 304 -> 389 us, the MMAs waited on the lag)
constexpr size_t k_tc_smem = 1024 + k_tc_st * k_tc_stage + 256;

//------------------------------------------------------------
//Func : rank_k / chunks_k / row_k / tob_k / wsum_b_k
//the H200 kind's routing steps and weighted sum (device/qml_device_sm90_moe.cu, copied): each entry's rank among its
//expert's entries; the experts' first rows (padded to np) and the chunk table; each entry's row and each row's token; the
//token rows as bf16; sum[t] = the slots' weighted down rows in slot order
//------------------------------------------------------------
constexpr int k_rank_threads = 512, k_rank_each = 4, k_rank_per = k_rank_threads * k_rank_each;
__global__ void __launch_bounds__(k_rank_threads) rank_k(const int32_t * ids, size_t ids_nb1, int k, int n, int n_expert, int * cnt, int * gidx)
{
    __shared__ int lc[k_max_expert];
    qml_tensor_griddep_wait();
    for (int e = threadIdx.x; e < n_expert; e += k_rank_threads)
        lc[e] = 0;
    __syncthreads();
    int ex[k_rank_each], lr[k_rank_each];
#pragma unroll
    for (int j = 0; j < k_rank_each; j++)
    {
        const int i = blockIdx.x * k_rank_per + j * k_rank_threads + threadIdx.x;
        ex[j] = -1;
        if (i < n)
        {
            ex[j] = *QML_PTR_CAST(const int32_t *, QML_PTR_CAST(const char *, ids) + QML_CAST(size_t, i / k) * ids_nb1 + QML_CAST(size_t, i % k) * 4);
            lr[j] = atomicAdd(&lc[ex[j]], 1);
        }
    }
    __syncthreads();
    for (int e = threadIdx.x; e < n_expert; e += k_rank_threads)
        if (lc[e])
            lc[e] = atomicAdd(&cnt[e], lc[e]);
    __syncthreads();
#pragma unroll
    for (int j = 0; j < k_rank_each; j++)
        if (ex[j] >= 0)
            gidx[blockIdx.x * k_rank_per + j * k_rank_threads + threadIdx.x] = lc[ex[j]] + lr[j];
}

__global__ void __launch_bounds__(1024) chunks_k(int n_expert, int np, const int * cnt, int * base, chunk_t * chunks, int * meta)
{
    __shared__ int wsum[32][2];
    qml_tensor_griddep_wait();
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
        const int b = ro + r - nch * np, cb = qo + q - nch;
        base[e] = b;
        for (int j = 0; j < nch; j++)
            chunks[cb + j] = { e, b + j * np, min(np, c - j * np), 0 };
    }
    if (e == QML_CAST(int, blockDim.x) - 1)
        meta[0] = qo + q, meta[1] = ro + r;
}

__global__ void __launch_bounds__(256) row_k(const int32_t * ids, size_t ids_nb1, int k, int n, const int * base, int * gidx, int * rowtok)
{
    qml_tensor_griddep_wait();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
    {
        const int r = gidx[i] + base[*QML_PTR_CAST(const int32_t *, QML_PTR_CAST(const char *, ids) + QML_CAST(size_t, i / k) * ids_nb1 + QML_CAST(size_t, i % k) * 4)];
        gidx[i] = r, rowtok[r] = i / k;
    }
}

__global__ void __launch_bounds__(256) tob_k(const float * in, size_t in_nb2, int hidden, __nv_bfloat16 * xb)
{
    qml_tensor_griddep_wait();
    const float4 * x = QML_PTR_CAST(const float4 *, QML_PTR_CAST(const char *, in) + QML_CAST(size_t, blockIdx.x) * in_nb2);
    uint2 * o = QML_PTR_CAST(uint2 *, xb + QML_CAST(size_t, blockIdx.x) * hidden);
    for (int i = threadIdx.x; i < hidden / 4; i += blockDim.x)
    {
        const float4 v = x[i];
        o[i] = make_uint2(pk(v.x, v.y), pk(v.z, v.w));
    }
}

__global__ void __launch_bounds__(256) wsum_b_k(const __nv_bfloat16 * yb, const int * gidx, int k, const float * wsum, size_t wsum_nb1, size_t wsum_nb2,
                                                int hidden, float * sum, size_t sum_nb1)
{
    // 8 values a thread (16-byte loads of the slots' rows, all slots' loads first; the H200 kind's 4 values a thread with 8-byte
    // loads took 65 us a layer for 7,276 tokens); the same products and adds in slot order
    qml_tensor_griddep_wait();
    const int t = blockIdx.x, i = (blockIdx.y * blockDim.x + threadIdx.x) * 8;
    if (i >= hidden)
        return;
    float s[8] = {};
    for (int j0 = 0; j0 < k; j0 += k_wsum_ahead)
    {
        float wv[k_wsum_ahead];
        uint4 yv[k_wsum_ahead];
#pragma unroll
        for (int q = 0; q < k_wsum_ahead; q++)
        {
            const int j = j0 + q < k ? j0 + q : j0;
            wv[q] = *QML_PTR_CAST(const float *, QML_PTR_CAST(const char *, wsum) + QML_CAST(size_t, t) * wsum_nb2 + QML_CAST(size_t, j) * wsum_nb1);
            yv[q] = *QML_PTR_CAST(const uint4 *, yb + QML_CAST(size_t, gidx[t * k + j]) * hidden + i);
        }
#pragma unroll
        for (int q = 0; q < k_wsum_ahead; q++)
            if (j0 + q < k)
            {
                const uint32_t u[4] = { yv[q].x, yv[q].y, yv[q].z, yv[q].w };
#pragma unroll
                for (int c = 0; c < 8; c++)
                {
                    const float y = __uint_as_float(c & 1 ? u[c / 2] & 0xffff0000u : u[c / 2] << 16);
                    s[c] = j0 + q ? __fadd_rn(s[c], __fmul_rn(wv[q], y)) : __fmul_rn(wv[q], y);
                }
            }
    }
    float4 * o = QML_PTR_CAST(float4 *, QML_PTR_CAST(float *, QML_PTR_CAST(char *, sum) + QML_CAST(size_t, t) * sum_nb1) + i);
    o[0] = make_float4(s[0], s[1], s[2], s[3]), o[1] = make_float4(s[4], s[5], s[6], s[7]);
}

#define TLD32(r, a)                                                                                                                     \
    asm volatile("tcgen05.ld.sync.aligned.32x32b.x32.b32 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22," \
                 "%23,%24,%25,%26,%27,%28,%29,%30,%31}, [%32];"                                                                         \
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]), "=r"(r[4]), "=r"(r[5]), "=r"(r[6]), "=r"(r[7]), "=r"(r[8]), "=r"(r[9]),  \
                   "=r"(r[10]), "=r"(r[11]), "=r"(r[12]), "=r"(r[13]), "=r"(r[14]), "=r"(r[15]), "=r"(r[16]), "=r"(r[17]), "=r"(r[18]),    \
                   "=r"(r[19]), "=r"(r[20]), "=r"(r[21]), "=r"(r[22]), "=r"(r[23]), "=r"(r[24]), "=r"(r[25]), "=r"(r[26]), "=r"(r[27]),    \
                   "=r"(r[28]), "=r"(r[29]), "=r"(r[30]), "=r"(r[31])                                                                   \
                 : "r"(a))

//------------------------------------------------------------
//Func : tc_k
//a pass's expert GEMM on tcgen05 over the chunk table, persistent (tile = column range n of ntn x chunk c: tile / chunks,
//tile % chunks). GU 1 (gate.up): A = the chunk rows' token rows (xa [token][K], token rowtok[row]) gathered by warps 1 - 2 with
//cp.async (128-byte swizzle), B = gate rows e F + 128 n .. and up rows of the same range (128 each, TMA: tb0, tb1), the
//epilogue silu(g) u (swiglu_bf16_k's formula on the fp32 sums) into out [row][F] bf16. GU 0 (down): A = the chunk rows of
//xa [row][K], B = down rows e H + 256 n .. (two boxes of tb0), the sums rounded to bf16 into out [row][H]. Warp 0 the B
//copies, warp 3 the MMAs (M 128, N 256, K 64 a stage; two accumulators of 256 Tensor Memory columns), warps 4 - 7 the
//epilogue (thread = row). The chunk's rows past its n: zero A rows, not stored
//  in: tb0, tb1; xa; K; rowtok (GU 1); rows_e — B rows an expert (F or H); ntn; chunks, meta; out, out_n (values a row)
// out: none
//------------------------------------------------------------
template <int GU>
__global__ void __launch_bounds__(256, 1) tc_k(const __grid_constant__ CUtensorMap tb0, const __grid_constant__ CUtensorMap tb1,
                                               const __grid_constant__ CUtensorMap ta, const __nv_bfloat16 * xa, int K,
                                               const int * rowtok, int rows_e, int ntn, const chunk_t * chunks, const int * meta, __nv_bfloat16 * out, int out_n)
{
    extern __shared__ uint8_t dsm[];
    uint8_t * base = QML_PTR_CAST(uint8_t *, (QML_PTR_CAST(uintptr_t, dsm) + 1023) & ~QML_CAST(uintptr_t, 1023));
    uint64_t * full = QML_PTR_CAST(uint64_t *, base + k_tc_st * k_tc_stage), * empty = full + k_tc_st, * accf = empty + k_tc_st, * acce = accf + 2;
    uint32_t * tbp = QML_PTR_CAST(uint32_t *, acce + 2);
    const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32, KT = K / BK;
    if (tid == 0)
    {
        for (int s = 0; s < k_tc_st; s++)
            mbar_init(full + s, GU ? 1 + 64 : 1), mbar_init(empty + s, 1);
        for (int a = 0; a < 2; a++)
            mbar_init(accf + a, 1), mbar_init(acce + a, 4);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    if (warp == 3)
    {
        asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;" ::"r"(sa(tbp)), "r"(512));
        asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;");
    }
    qml_tensor_griddep_wait();
    __syncthreads();
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
    const uint32_t tb = *tbp;
    // tile = column range n (ti / nch) x chunk (ti % nch): neighbouring tiles are an expert's chunks of one column range, so
    // CTAs working at once read the same weight rows (L2)
    const int nch = meta[0], n_tiles = nch * ntn;
    if (warp == 0 && lane == 0)
    {
        uint32_t g = 0;
        for (int ti = blockIdx.x; ti < n_tiles; ti += gridDim.x)
        {
            const chunk_t ck = chunks[ti % nch];
            const int n = ti / nch;
            for (int k = 0; k < KT; k++, g++)
            {
                const int s = g % k_tc_st;
                if (g >= k_tc_st)
                    mbar_wait(empty + s, ((g / k_tc_st) - 1) & 1);
                uint8_t * b = base + s * k_tc_stage + 16384;
                mbar_expect(full + s, GU ? 32768 : 32768 + 16384);
                if (GU)
                    tma2d(b, &tb0, k * BK, ck.e * rows_e + n * 128, full + s), tma2d(b + 16384, &tb1, k * BK, ck.e * rows_e + n * 128, full + s);
                else
                {
                    // down: the chunk's A rows are contiguous (TMA; rows past the chunk are other chunks' or zero rows, not stored)
                    tma2d(b - 16384, &ta, k * BK, ck.p0, full + s);
                    tma2d(b, &tb0, k * BK, ck.e * rows_e + n * 256, full + s), tma2d(b + 16384, &tb0, k * BK, ck.e * rows_e + n * 256 + 128, full + s);
                }
            }
        }
    }
    else if (GU && (warp == 1 || warp == 2))
    {
        // A: piece p = pt + 64 i (i < 16) of a stage = row p / 8, 16-byte piece p % 8; a stage is marked full k_tc_lag stages
        // later, once its copies are done and fenced for the tensor cores
        const int pt = tid - 32;
        uint32_t g = 0;
        for (int ti = blockIdx.x; ti < n_tiles; ti += gridDim.x)
        {
            const chunk_t ck = chunks[ti % nch];
            const __nv_bfloat16 * src[16];
            int ok[16];
#pragma unroll
            for (int i = 0; i < 16; i++)
            {
                const int row = (pt + 64 * i) / 8, rr = row < ck.n ? row : 0;
                ok[i] = row < ck.n ? 16 : 0;
                src[i] = xa + QML_CAST(size_t, GU ? rowtok[ck.p0 + rr] : ck.p0 + rr) * K + ((pt + 64 * i) % 8) * 8;
            }
            for (int k = 0; k < KT; k++, g++)
            {
                const int s = g % k_tc_st;
                if (g >= k_tc_st)
                    mbar_wait(empty + s, ((g / k_tc_st) - 1) & 1);
                uint8_t * a = base + s * k_tc_stage;
#pragma unroll
                for (int i = 0; i < 16; i++)
                {
                    const int p = pt + 64 * i, row = p / 8, q = p % 8;
                    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(sa(a + row * 128 + ((q ^ (row & 7)) << 4))), "l"(src[i] + k * BK), "r"(ok[i]) : "memory");
                }
                asm volatile("cp.async.commit_group;" ::: "memory");
                if (g >= k_tc_lag)
                {
                    asm volatile("cp.async.wait_group %0;" ::"n"(k_tc_lag) : "memory");
                    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                    mbar_arrive(full + (g - k_tc_lag) % k_tc_st);
                }
            }
        }
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        for (uint32_t r = g > k_tc_lag ? g - k_tc_lag : 0; r < g; r++)
            mbar_arrive(full + r % k_tc_st);
    }
    else if (warp == 3 && lane == 0)
    {
        const uint32_t idesc = (1u << 4) | (1u << 7) | (1u << 10) | ((256u >> 3) << 17) | ((128u >> 4) << 24);   // bf16, fp32 sums, M 128, N 256
        uint32_t g = 0, it = 0;
        for (int ti = blockIdx.x; ti < n_tiles; ti += gridDim.x, it++)
        {
            const uint32_t ac = it & 1;
            if (it >= 2)
                mbar_wait(acce + ac, ((it / 2) - 1) & 1);
            asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
            for (int k = 0; k < KT; k++, g++)
            {
                const int s = g % k_tc_st;
                mbar_wait(full + s, (g / k_tc_st) & 1);
                asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
                uint8_t * a = base + s * k_tc_stage, * b = a + 16384;
#pragma unroll
                for (int kk = 0; kk < 4; kk++)
                    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %4, 0;\ntcgen05.mma.cta_group::1.kind::f16 [%0], %1, %2, %3, p;\n}"
                                 ::"r"(tb + ac * 256), "l"(sdesc(a) + 2 * kk), "l"(sdesc(b) + 2 * kk), "r"(idesc), "r"((k | kk) != 0 ? 1u : 0u));
                umma_commit(empty + s);
            }
            umma_commit(accf + ac);
        }
    }
    else if (warp >= 4)
    {
        const int q4 = warp - 4, row = q4 * 32 + lane;
        const uint32_t tl = tb + (QML_CAST(uint32_t, q4 * 32) << 16);
        uint32_t it = 0;
        for (int ti = blockIdx.x; ti < n_tiles; ti += gridDim.x, it++)
        {
            const chunk_t ck = chunks[ti % nch];
            const int n = ti / nch;
            const uint32_t ac = it & 1;
            mbar_wait(accf + ac, (it / 2) & 1);
            asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
            __nv_bfloat16 * o = out + QML_CAST(size_t, ck.p0 + (row < ck.n ? row : 0)) * out_n + n * (GU ? 128 : 256);
            constexpr int NH = GU ? 4 : 8;
            for (int h = 0; h < NH; h++)
            {
                uint32_t gv[32], uv[32];
                TLD32(gv, tl + ac * 256 + h * 32);
                if (GU)
                    TLD32(uv, tl + ac * 256 + 128 + h * 32);
                asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
                if (h == NH - 1)
                {
                    asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
                    __syncwarp();
                    if (lane == 0)
                        mbar_arrive(acce + ac);
                }
                if (row < ck.n)
#pragma unroll
                    for (int j = 0; j < 32; j += 8)
                    {
                        __align__(16) __nv_bfloat16 v[8];
#pragma unroll
                        for (int q = 0; q < 8; q++)
                        {
                            const float gg = __uint_as_float(gv[j + q]);
                            v[q] = GU ? __float2bfloat16_rn(__fmul_rn(__fdiv_rn(gg, __fadd_rn(1.0f, expf(-gg))), __uint_as_float(uv[j + q]))) : __float2bfloat16_rn(gg);
                        }
                        *QML_PTR_CAST(uint4 *, o + h * 32 + j) = *QML_PTR_CAST(const uint4 *, v);
                    }
            }
        }
    }
    __syncthreads();
    if (warp == 3)
        asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;" ::"r"(tb), "r"(512));
}

//------------------------------------------------------------
//Func : moe_run_long
//BF16 experts of a long pass without batch invariance (c_type QML_TENSOR_T_BF16; other bits than the one-call block: SwiGLU
//on the fp32 gate.up sums, down values as bf16): route into chunks of 128 rows, gate.up with SwiGLU (tc_k<1>, the token rows
//gathered in it), down (tc_k<0>), the weighted sum (wsum_b_k)
//  in: m; f (BF16 weights; hidden a multiple of 256, width of 128); st
// out: status
//------------------------------------------------------------
qml_tensor_status_t moe_run_long(moe_state * m, const qml_tensor_moe_ffn_t * f, cudaStream_t st)
{
    const int E = QML_CAST(int, f->hidden), F = QML_CAST(int, f->width), NE = QML_CAST(int, f->n_expert), k = QML_CAST(int, f->k_used), T = QML_CAST(int, f->n_tokens);
    constexpr int NP = 128;
    const bool in_bf = f->in_type == QML_TENSOR_T_BF16;
    if ((in_bf && f->in_nb2 != QML_CAST(size_t, E) * 2) || (!in_bf && f->in_type != QML_TENSOR_T_F32) || E % 256 || F % 128)
        return QML_TENSOR_E_ARG;
    const int rows_cap = T * k + NE * NP, chunks_cap = (T * k + NP - 1) / NP + NE;
    auto al = [](size_t b) { return (b + 255) / 256 * 256; };
    const size_t o_chunks = al(QML_CAST(size_t, T) * QML_CAST(size_t, k) * 4), o_meta = o_chunks + al(QML_CAST(size_t, chunks_cap) * sizeof(chunk_t)),
                 o_cnt = o_meta + 256, o_base = o_cnt + al(QML_CAST(size_t, NE) * 4), o_tok = o_base + al(QML_CAST(size_t, NE) * 4),
                 o_xb = o_tok + al(QML_CAST(size_t, rows_cap) * 4), o_act = o_xb + al(QML_CAST(size_t, T) * QML_CAST(size_t, E) * 2),
                 o_yb = o_act + al(QML_CAST(size_t, rows_cap) * QML_CAST(size_t, F) * 2),
                 need = o_yb + al(QML_CAST(size_t, rows_cap) * QML_CAST(size_t, E) * 2);
    std::lock_guard<std::mutex> lk(m->mu);
    if (m->ws_bytes < need)
    {
        if (m->ws)
            cudaFree(m->ws);
        m->ws = nullptr, m->ws_bytes = 0;
        if (cudaMalloc(&m->ws, need) != cudaSuccess)
        {
            cudaGetLastError();
            m->ws = nullptr;
            return QML_TENSOR_E_SPACE;
        }
        m->ws_bytes = need;
    }
    uint8_t * w = QML_PTR_CAST(uint8_t *, m->ws);
    int * gidx = QML_CAST(int *, QML_CAST(void *, w)), * meta = QML_CAST(int *, QML_CAST(void *, w + o_meta));
    int * cnt = QML_CAST(int *, QML_CAST(void *, w + o_cnt)), * ebase = QML_CAST(int *, QML_CAST(void *, w + o_base));
    if (cudaMemsetAsync(cnt, 0, QML_CAST(size_t, NE) * 4, st) != cudaSuccess)
        return QML_TENSOR_E_CUDA;
    chunk_t * chunks = QML_CAST(chunk_t *, QML_CAST(void *, w + o_chunks));
    int * rowtok = QML_CAST(int *, QML_CAST(void *, w + o_tok));
    __nv_bfloat16 * xb = in_bf ? QML_CAST(__nv_bfloat16 *, QML_CAST(void *, QML_CONST_CAST(float *, f->in))) : QML_CAST(__nv_bfloat16 *, QML_CAST(void *, w + o_xb));
    __nv_bfloat16 * act = QML_CAST(__nv_bfloat16 *, QML_CAST(void *, w + o_act));
    __nv_bfloat16 * yb = QML_CAST(__nv_bfloat16 *, QML_CAST(void *, w + o_yb));
    auto wmap = [&](const void * p, uint64_t nb1, uint64_t rows, const CUtensorMap ** out) {
        const auto key = std::make_tuple(p, nb1, QML_CAST(uint32_t, rows) | 0x80000000u);
        auto it = m->wmaps.find(key);
        if (it == m->wmaps.end())
        {
            CUtensorMap tm;
            if (!encode(&tm, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, QML_CONST_CAST(void *, QML_CAST(const void *, p)), nb1 / 2, rows, nb1, BK, BM, true))
                return false;
            it = m->wmaps.emplace(key, tm).first;
        }
        *out = &it->second;
        return true;
    };
    const CUtensorMap * tg = nullptr, * tu = nullptr, * td = nullptr;
    if (!wmap(f->gate, f->gate_nb1, QML_CAST(uint64_t, NE) * QML_CAST(uint64_t, F), &tg) || !wmap(f->up, f->up_nb1, QML_CAST(uint64_t, NE) * QML_CAST(uint64_t, F), &tu) ||
        !wmap(f->down, f->down_nb1, QML_CAST(uint64_t, NE) * QML_CAST(uint64_t, E), &td))
        return QML_TENSOR_E_CUDA;
    const int n = T * k;
    if (qml_tensor_launch(rank_k, dim3(QML_CAST(unsigned, (n + k_rank_per - 1) / k_rank_per)), dim3(k_rank_threads), 0, st, f->ids, f->ids_nb1, k, n, NE, cnt,
                          gidx) != cudaSuccess ||
        qml_tensor_launch(chunks_k, dim3(1), dim3(1024), 0, st, NE, NP, QML_CAST(const int *, cnt), ebase, chunks, meta) != cudaSuccess ||
        qml_tensor_launch(row_k, dim3(QML_CAST(unsigned, (n + 255) / 256)), dim3(256), 0, st, f->ids, f->ids_nb1, k, n, QML_CAST(const int *, ebase), gidx,
                          rowtok) != cudaSuccess ||
        (!in_bf && qml_tensor_launch(tob_k, dim3(QML_CAST(unsigned, T)), dim3(256), 0, st, f->in, f->in_nb2, E, xb) != cudaSuccess))
        return QML_TENSOR_E_CUDA;
    const bool set = qml_tensor_per_device<bool>([&] { return cudaFuncSetAttribute(tc_k<1>, cudaFuncAttributeMaxDynamicSharedMemorySize, QML_CAST(int, k_tc_smem)) == cudaSuccess &&
                            cudaFuncSetAttribute(tc_k<0>, cudaFuncAttributeMaxDynamicSharedMemorySize, QML_CAST(int, k_tc_smem)) == cudaSuccess; });
    static const int sms = [] {
        int dev = 0, v = 0;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&v, cudaDevAttrMultiProcessorCount, dev);
        return v > 0 ? v : 1;
    }();
    if (!set)
        return cudaGetLastError(), QML_TENSOR_E_SPACE;
    CUtensorMap ta;
    if (!encode(&ta, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, act, QML_CAST(uint64_t, F), QML_CAST(uint64_t, rows_cap), QML_CAST(uint64_t, F) * 2, BK, NP, true))
        return QML_TENSOR_E_CUDA;
    if (qml_tensor_launch(tc_k<1>, dim3(QML_CAST(unsigned, std::min(chunks_cap * (F / 128), sms))), dim3(256), k_tc_smem, st, *tg, *tu, ta,
                          QML_CAST(const __nv_bfloat16 *, xb), E, QML_CAST(const int *, rowtok), F, F / 128, QML_CAST(const chunk_t *, chunks),
                          QML_CAST(const int *, meta), act, F) != cudaSuccess ||
        qml_tensor_launch(tc_k<0>, dim3(QML_CAST(unsigned, std::min(chunks_cap * (E / 256), sms))), dim3(256), k_tc_smem, st, *td, *td, ta,
                          QML_CAST(const __nv_bfloat16 *, act), F, QML_CAST(const int *, nullptr), E, E / 256, QML_CAST(const chunk_t *, chunks),
                          QML_CAST(const int *, meta), yb, E) != cudaSuccess)
        return QML_TENSOR_E_CUDA;
    return qml_tensor_launch(wsum_b_k, dim3(QML_CAST(unsigned, T), QML_CAST(unsigned, (E / 8 + 255) / 256)), dim3(256), 0, st, QML_CAST(const __nv_bfloat16 *, yb),
                             QML_CAST(const int *, gidx), k, f->wsum, f->wsum_nb1, f->wsum_nb2, E, f->sum, f->sum_nb1) == cudaSuccess
               ? QML_TENSOR_OK
               : QML_TENSOR_E_CUDA;
}
} // namespace

//------------------------------------------------------------
//Func : sm100_moe_ffn
//  in: m; f; quant; st
// out: status
//------------------------------------------------------------
qml_tensor_status_t sm100_moe_ffn(sm100_moe_t * m, const qml_tensor_moe_ffn_t * f, int quant, cudaStream_t st)
{
    // BF16 experts with bf16 GEMM results (long passes without batch invariance; the runner's long_dev): the long-pass flow
    static const bool dev = device_ok();
    if (m && moe_args_ok(f) && dev && quant == QML_DEVICE_QUANT_BF16 && f->gate_type == QML_TENSOR_T_BF16 && f->up_type == QML_TENSOR_T_BF16 &&
        f->down_type == QML_TENSOR_T_BF16 && f->c_type == QML_TENSOR_T_BF16 && !f->gate_b && !f->up_b && !f->down_b && !f->act && !f->mix_x)
        return moe_run_long(m, f, st);
    if (!m || !moe_args_ok(f) || !sm100_moe_supported(f->gate_type, f->up_type, f->down_type, f->hidden, f->width, quant))
        return QML_TENSOR_E_ARG;
    return moe_run(m, f, launch_np, st);
}
