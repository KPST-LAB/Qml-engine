// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// device/qml_device_sm100_gdn.cu — the B200 module's gated delta net of a prefill pass (device/qml_device_sm100.h):
// the whole 64-token chunks of every sequence in ONE kernel (gdn_k<0>), or for long sequences in two launches (the chunks'
// preparation, which does not read the state, a CTA per chunk; then the state's chain a CTA per sequence): the H200 module's gdn_k (qml_device_sm100_gdn.cu: the structure
// of FlashInfer's chunk kernel written for the engine) with its products on mma.sync in place of WGMMA, which sm_100 does not
// have. The math is tensor/qml_tensor_gdn.cu's chunk form (W, U, Delta, O, the state update; T = (I + A)^-1 by block
// substitution):
//   gdn_k  CTA = (sequence, value head), 256 threads = 2 groups of 4 warps, walks the sequence's chunks in order. The state
//          stays in registers for the whole sequence: group w holds the rows sv 64 w .. as the fp32 sums of the state update
//          (bf16 values) and as fp16 pairs, the A operand of the products that read it (Delta^T = V^T T~^T + S (-W)^T,
//          O^T = e^{G_i} S Q~^T + Delta^T P^T, S = bf16(e^{G_C} S + Delta~^T K)). The other operands are fp16 tiles in shared
//          memory (K-major rows of 64 values, 16-byte pieces swizzled by row): K [j][sk] and its transpose, scale Q, V^T,
//          T diag(beta exp G), T diag(beta), P, -W. The inverse as FlashInfer's: fp16 in place in the T diag(beta) tile, the
//          8 x 8 diagonal blocks in registers, the blocks below them doubling in size (hprod: mma.sync m16n8k16 fp16).
//          A product is sw_mma (A from a tile) or sw_mma_r (A from this thread's registers): a warp's 16 rows of A and 8
//          columns of B a step by ldmatrix, mma m16n8k16 f16 into the registers WGMMA's m64nN would fill (the same rows and
//          columns a thread), so the rest of the kernel is the H200 gdn_k's.
// The operands are rounded to fp16: other bits than qml_tensor_gdn_chunked. A chunk depends on its own tokens and the state
// before it alone.
// gdn_k<1> (CTA = (chunk of the launch, value head)) runs a chunk up to -W and writes its tiles (scale Q, -W, K^T, V^T,
// T diag(beta exp G), T diag(beta), P: the shared memory as it is) with exp(G_i), exp(G_C - G_i) and G_C into the chunk's
// workspace record; gdn_k<2> (CTA = (sequence, value head)) takes a record a chunk (a bulk copy into one of two buffers, asked
// a chunk ahead) and runs Delta, O and the state update:
// the same operations on the same values as one kernel doing both (B200, one sequence of 3,776 tokens, 8 value heads: the
// preparation was 74% of a chunk's 14.4 us in the sequence's chain).
// gdn_fc_k (batch invariance off, 64 or more (sequence, head) tiles): ONE persistent kernel of FlashInfer's structure, no
// records: per CTA the prep warps (K K^T and Q~ K^T as one tcgen05 product, the fp16 inverse, T diag(beta) and
// -T diag(beta exp G)) run a chunk ahead of the chain warps (state in Tensor Memory, V and K read MN-major by tcgen05: no
// transposed tiles, no -W product); q / k / v come in by TMA as fp32 and are converted in shared memory.
// The parts of a sequence before the first and after the last 64-token boundary run token by token (qml_tensor_gdn_recurrent),
// as qml_tensor_gdn_aligned runs them.

#include "qml/qml_platform.h"
#include "tensor/qml_tensor_launch.cuh"
#include "device/sm100/qml_device_sm100.h"

#include <cuda.h>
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
};

//------------------------------------------------------------
//Func : sa
//  in: p — shared memory
// out: its shared-window address
//------------------------------------------------------------
__device__ __forceinline__ uint32_t sa(const void * p)
{
    return QML_CAST(uint32_t, __cvta_generic_to_shared(p));
}

//------------------------------------------------------------
//Func : sw_mma / sw_mma_r
//d += A B^T for this warp's 16 rows of A and N columns (rows of B), one 16-value K step: the accumulators of
//wgmma m64nNk16 for a warp (thread: rows 16 wr + lane / 4 and + 8, columns 8 i + 2 (lane % 4) + 0, 1), by ldmatrix and
//mma.sync m16n8k16 f32 += f16 x f16. sw_mma: A from a tile; sw_mma_r: A from this thread's 4 registers of the 16 x 16
//piece (two fp16 each: rows lane / 4 and + 8, K values 2 (lane % 4) + 0, 1 and + 8)
//  in: d (in/out) — N / 2 accumulators; a — A tile (K-major rows 128 bytes apart, 16-byte pieces at piece ^ (row & 7)), or
//      the 4 registers; b — B tile, likewise; ks — K step of the tiles (values 16 ks ..); scale — 0 starts the sum; wr —
//      warp of its group; lane
// out: none
//------------------------------------------------------------
template <int N> __device__ __forceinline__ void sw_mma_r(float * d, const uint32_t * a, const uint8_t * b, int ks, uint32_t scale, int lane)
{
    if (!scale)
#pragma unroll
        for (int j = 0; j < N / 2; j++)
            d[j] = 0.f;
#pragma unroll
    for (int i = 0; i < N / 8; i++)
    {
        uint32_t bf[2];
        const int m = (lane >> 3) & 1, n = 8 * i + (lane & 7), pc = ks * 2 + m;
        const uint32_t bd = sa(b + n * 128 + ((pc ^ (n & 7)) << 4));
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];" : "=r"(bf[0]), "=r"(bf[1]) : "r"(bd));
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                     : "+f"(d[4 * i]), "+f"(d[4 * i + 1]), "+f"(d[4 * i + 2]), "+f"(d[4 * i + 3])
                     : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(bf[0]), "r"(bf[1]));
    }
}
template <int N> __device__ __forceinline__ void sw_mma(float * d, const uint8_t * a, const uint8_t * b, int ks, uint32_t scale, int wr, int lane)
{
    uint32_t af[4];
    // matrix m of the four 8 x 8 pieces: rows 8 (m % 2) .., K values 8 (m / 2) ..; this lane gives the address of its row
    const int m = lane >> 3, r = wr * 16 + (lane & 7) + (m & 1) * 8, pc = ks * 2 + (m >> 1);
    const uint32_t ad = sa(a + r * 128 + ((pc ^ (r & 7)) << 4));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(af[0]), "=r"(af[1]), "=r"(af[2]), "=r"(af[3]) : "r"(ad));
    sw_mma_r<N>(d, af, b, ks, scale, lane);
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
//Func : b2_of / p2_of
//b2_of: two values as two bf16 in one register (a in the low half); p2_of<IB>: b2_of when IB, else h2_of
//  in: a, b
// out: the register
//------------------------------------------------------------
__device__ __forceinline__ uint32_t b2_of(float a, float b)
{
    const __nv_bfloat162 r = __floats2bfloat162_rn(a, b);
    return *QML_PTR_CAST(const uint32_t *, &r);
}
template <int IB> __device__ __forceinline__ uint32_t p2_of(float a, float b)
{
    return IB ? b2_of(a, b) : h2_of(a, b);
}

//------------------------------------------------------------
//Func : tr8x4
//four 8 x 8 blocks of fp16 moved transposed (ldmatrix .trans then stmatrix): lane l gives row l % 8 of block l / 8 at src and
//receives the address of row l % 8 of the transposed block l / 8 at dst (16-byte rows of shared memory)
//  in: src, dst — this lane's row addresses
// out: none
//------------------------------------------------------------
__device__ __forceinline__ void tr8x4(const void * src, void * dst)
{
    uint32_t r0, r1, r2, r3;
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(sa(src)) : "memory");
    asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};" ::"r"(sa(dst)), "r"(r0), "r"(r1), "r"(r2), "r"(r3) : "memory");
}

constexpr int C = 64, D = 128, NT = 256;
constexpr int k_tiles = 4 * 16384 + 3 * 8192;          // a record's tiles: gdn_k's shared memory from Qq to the end of Pq
static_assert(k_tiles / 16 == 22 * NT, "22 16-byte pieces a thread");
constexpr int k_rec = k_tiles + 1024;                  // a record: the tiles, then exp(G_i) [C], exp(G_C - G_i) [C], G_C (fp32)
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
//Func : hprod / hstore
//a warp's 16 x 8 NN product of fp16 tiles (te layout) on mma.sync m16n8k16: rows ar .. ar + 15 of A from column ac, times
//B's rows br .. (k, 16 NK of them) from column bc (row-major [k][n]: ldmatrix .trans), fp32 sums into c[nn]; hstore writes a
//16 x 8 sum times sc rounded to fp16 at (r, c) of a tile
//  in: as above; lane
// out: none
//------------------------------------------------------------
template <uint32_t NN> __device__ __forceinline__ void hprod(float c[NN][4], uint8_t * ta, int ar, int ac, uint8_t * tb, int br, int bc, int nk, int lane)
{
#pragma unroll
    for (uint32_t nn = 0; nn < NN; nn++)
        c[nn][0] = c[nn][1] = c[nn][2] = c[nn][3] = 0.f;
    for (int kk = 0; kk < nk; kk++)
    {
        uint32_t a[4];
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                     : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3]) : "r"(sa(te(ta, ar + (lane & 15), ac + kk * 16 + 8 * (lane >> 4)))));
#pragma unroll
        for (uint32_t nn = 0; nn < NN; nn++)
        {
            uint32_t b[2];
            asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];"
                         : "=r"(b[0]), "=r"(b[1]) : "r"(sa(te(tb, br + kk * 16 + (lane & 15), bc + nn * 8))));
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                         : "+f"(c[nn][0]), "+f"(c[nn][1]), "+f"(c[nn][2]), "+f"(c[nn][3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
        }
    }
}
__device__ __forceinline__ void hstore(uint8_t * t, int r, int c, const float v[4], float sc, int lane)
{
    const int g = lane >> 2, t4 = lane & 3;
    *QML_PTR_CAST(__half2 *, te(t, r + g, c + 2 * t4)) = __halves2half2(__float2half_rn(sc * v[0]), __float2half_rn(sc * v[1]));
    *QML_PTR_CAST(__half2 *, te(t, r + g + 8, c + 2 * t4)) = __halves2half2(__float2half_rn(sc * v[2]), __float2half_rn(sc * v[3]));
}

//------------------------------------------------------------
//Func : half_of
//  in: v — a state value (a bf16 value)
// out: v as fp16 (exact inside fp16's range; clamped to its largest finite value, values below its smallest go to zero)
//------------------------------------------------------------
__device__ __forceinline__ __half half_of(float v)
{
    return __float2half_rn(fminf(fmaxf(v, -65504.0f), 65504.0f));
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

//------------------------------------------------------------
//Func : rec_get
//a chunk's record (k_rec bytes) asked from global memory into a shared-memory buffer: one bulk copy, the barrier's phase
//turns when the bytes are there
//  in: dst — shared memory (16-byte aligned); src; mb — the buffer's barrier
// out: none
//------------------------------------------------------------
__device__ __forceinline__ void rec_get(uint8_t * dst, const uint8_t * src, uint64_t * mb)
{
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(sa(mb)), "r"(QML_CAST(uint32_t, k_rec)) : "memory");
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                 ::"r"(sa(dst)), "l"(src), "r"(QML_CAST(uint32_t, k_rec)), "r"(sa(mb)) : "memory");
}

// accumulator j of a warpgroup thread (tid, lane, wr in scope): row 16 warp + lane / 4 (+ 8 for j % 4 >= 2), column 8 (j / 4) + 2 (lane % 4) + j % 2
#define ACC_RC(j, row, col) const int row = wr * 16 + (lane >> 2) + (((j) & 2) ? 8 : 0), col = 8 * ((j) >> 2) + 2 * (lane & 3) + ((j) & 1)
#define ACC_C(j, col) const int col = 8 * ((j) >> 2) + 2 * (lane & 3) + ((j) & 1)

//------------------------------------------------------------
//Func : gdn_k
//see the file comment; M 0: CTA = (sequence of the launch, value head), the whole chunks; M 1: CTA = (chunk of the launch,
//value head), the chunk's record into ws; M 2: CTA = (sequence of the launch, value head), the state's chain from the records
//  in: q, k, v, g, beta and strides; Hk, Hv, head_map, scale; tab — the sequences (whole 64-token chunks); st_in, st_out —
//      slot pools of bf16 values [slot][Hv][sv][sk]; out (out) — [rows][Hv][128] fp32; a sequence's last chunk may be short;
//      ws — records [chunk of the launch][Hv] of k_rec bytes (M 1: out)
// out: none
//------------------------------------------------------------
template <int M> __global__ void __launch_bounds__(NT, M == 1 ? 2 : 1) gdn_k(const float * q, const float * k, const float * v, const float * g, const float * beta, uint64_t q_ts, uint64_t k_ts,
                                              uint64_t v_ts, uint32_t Hk, uint32_t Hv, uint32_t head_map, float scale, const seqs_t tab,
                                              const __nv_bfloat16 * st_in, __nv_bfloat16 * st_out, float * out, uint8_t * ws, uint32_t ib)
{
    extern __shared__ uint8_t dsm[];
    uint8_t * base = QML_PTR_CAST(uint8_t *, (QML_PTR_CAST(uintptr_t, dsm) + 1023) & ~QML_CAST(uintptr_t, 1023));
    uint8_t * Kq = base, * Qq = Kq + 2 * 8192, * Wq = Qq + 2 * 8192, * Ktq = Wq + 2 * 8192, * Vtq = Ktq + 16384;
    uint8_t * Thq = Vtq + 16384, * Tbq = Thq + 8192, * Pq = Tbq + 8192;
    float * G = QML_PTR_CAST(float *, Pq + 8192), * B = G + C, * EB = B + C;
    float * EG = EB + C, * FD = EG + C;                       // exp(G_i), exp(G_C - G_i)
    const int tid = threadIdx.x, lane = tid & 31, wg = tid >> 7, wr = (tid >> 5) & 3;
    // the launch's chunks in the sequences' order: M 1 this CTA's chunk (sequence sq, chunk c1 of it), M 2 the first record
    // of the sequence (rec0)
    uint32_t sq = blockIdx.x, c1 = 0, rec0 = 0;
    if (M == 1)
    {
        uint32_t s = 0, nb = 0;
        while (nb + (tab.len[s] + C - 1) / C <= blockIdx.x)
            nb += (tab.len[s] + C - 1) / C, s++;
        sq = s, c1 = blockIdx.x - nb, rec0 = nb;
    }
    else
        for (uint32_t s = 0; s < sq; s++)
            rec0 += (tab.len[s] + C - 1) / C;
    const uint32_t h = blockIdx.y, kh = head_map ? h / (Hv / Hk) : h % Hk;
    const int T = QML_CAST(int, tab.len[sq]);
    const size_t t0 = tab.tok[sq], sbase = (QML_CAST(size_t, tab.slot[sq]) * Hv + h) * D * D;
    // q / k / v rows by bytes: fp32 values, or bf16 (ib: qml_tensor_gdn_t.in_type)
    const size_t es = ib ? 2 : 4;
    const char * qb = QML_PTR_CAST(const char *, q) + (t0 * q_ts + QML_CAST(size_t, kh) * D) * es;
    const char * kb = QML_PTR_CAST(const char *, k) + (t0 * k_ts + QML_CAST(size_t, kh) * D) * es;
    const char * vb = QML_PTR_CAST(const char *, v) + (t0 * v_ts + QML_CAST(size_t, h) * D) * es;
    g += t0 * Hv + h, beta += t0 * Hv + h, out += (t0 * Hv + h) * D;
    // the state S[sv][sk] for the whole sequence: warpgroup w the rows sv 64 w .., as WGMMA accumulators (S, fp32 holding bf16
    // values) and as the A operand of the products it takes part in (Sa: fp16 pairs, k pieces of 16 sk)
    float S[64];
    uint32_t Sa[32];
#pragma unroll
    for (int j = 0; M != 1 && j < 64; j += 2)
    {
        ACC_RC(j, r, sk);
        const float2 f = __bfloat1622float2(*QML_PTR_CAST(const __nv_bfloat162 *, st_in + sbase + QML_CAST(size_t, wg * 64 + r) * D + sk));
        S[j] = f.x, S[j + 1] = f.y;
        Sa[j / 2] = h2_of(fminf(fmaxf(f.x, -65504.0f), 65504.0f), fminf(fmaxf(f.y, -65504.0f), 65504.0f));
    }
    if (M == 2)
    {
        // the two record buffers' barriers; the first chunk's record asked
        uint64_t * mb = QML_PTR_CAST(uint64_t *, base + 2 * k_rec);
        if (!tid)
        {
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(sa(mb)) : "memory");
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(sa(mb + 1)) : "memory");
            asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        }
        __syncthreads();
        if (!tid && T > 0)
            rec_get(base, ws + (QML_CAST(size_t, rec0) * Hv + h) * k_rec, mb);
    }
    for (int tok = M == 1 ? QML_CAST(int, c1) * C : 0; tok < T; tok += C)
    {
        const int len = min(C, T - tok);
        float GC = 0.f;
        uint4 * rec = QML_PTR_CAST(uint4 *, ws + (QML_CAST(size_t, rec0 + (M == 1 ? c1 : QML_CAST(uint32_t, tok / C))) * Hv + h) * k_rec);
        float * rf = QML_PTR_CAST(float *, rec + k_tiles / 16);
        if (M != 2)
        {
            if (tid < 3 * C && tok + C + tid % C < T)
            {
                // the next chunk's rows of q / k / v asked into L2 now (512 bytes a row): its loads below find them there
                const int i = tok + C + tid % C;
                const char * row = tid < C ? qb + QML_CAST(size_t, i) * q_ts * es : tid < 2 * C ? kb + QML_CAST(size_t, i) * k_ts * es : vb + QML_CAST(size_t, i) * v_ts * es;
                asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(row), "r"(QML_CAST(uint32_t, D * es)) : "memory");
            }
            // the gates and q / k / v asked for together (the gates' latency was 27% of a chunk's preparation when it came first,
            // behind two barriers); the cumulative sum and its exponentials after the tiles are written
            float gv = 0.f, bv = 0.f;
            if (tid < C && tid < len)
                gv = g[QML_CAST(size_t, tok + tid) * Hv], bv = beta[QML_CAST(size_t, tok + tid) * Hv];
            // K -> Kq [j][sk], scale Q -> Qq [i][sk], V -> rows in the W tile for now: 8 values a 16-byte store, every load first
            {
                float4 kl[4][2], ql[4][2], vl[4][2];
#pragma unroll
                for (int n = 0; n < 4; n++)
                {
                    const int e = tid + n * NT, i = e >> 4, l = (e & 15) * 8;
#pragma unroll
                    for (int a = 0; a < 2; a++)
                        kl[n][a] = ql[n][a] = vl[n][a] = make_float4(0.f, 0.f, 0.f, 0.f);
                    if (i < len && ib)
                    {
                        // 8 bf16 values a 16-byte load
                        auto b8 = [](const char * p, float4 * o) {
                            const uint4 u = *QML_PTR_CAST(const uint4 *, p);
                            const float2 f0 = __bfloat1622float2(*QML_PTR_CAST(const __nv_bfloat162 *, &u.x)), f1 = __bfloat1622float2(*QML_PTR_CAST(const __nv_bfloat162 *, &u.y));
                            const float2 f2 = __bfloat1622float2(*QML_PTR_CAST(const __nv_bfloat162 *, &u.z)), f3 = __bfloat1622float2(*QML_PTR_CAST(const __nv_bfloat162 *, &u.w));
                            o[0] = make_float4(f0.x, f0.y, f1.x, f1.y), o[1] = make_float4(f2.x, f2.y, f3.x, f3.y);
                        };
                        b8(kb + (QML_CAST(size_t, tok + i) * k_ts + l) * 2, kl[n]);
                        b8(qb + (QML_CAST(size_t, tok + i) * q_ts + l) * 2, ql[n]);
                        b8(vb + (QML_CAST(size_t, tok + i) * v_ts + l) * 2, vl[n]);
                    }
                    else if (i < len)
#pragma unroll
                        for (int a = 0; a < 2; a++)
                        {
                            kl[n][a] = *QML_PTR_CAST(const float4 *, kb + (QML_CAST(size_t, tok + i) * k_ts + l + 4 * a) * 4);
                            ql[n][a] = *QML_PTR_CAST(const float4 *, qb + (QML_CAST(size_t, tok + i) * q_ts + l + 4 * a) * 4);
                            vl[n][a] = *QML_PTR_CAST(const float4 *, vb + (QML_CAST(size_t, tok + i) * v_ts + l + 4 * a) * 4);
                        }
                }
#pragma unroll
                for (int n = 0; n < 4; n++)
                {
                    const int e = tid + n * NT, i = e >> 4, l = (e & 15) * 8, off = (l >> 6) * 8192 + i * 128 + ((((l & 63) >> 3) ^ (i & 7)) << 4);
                    auto pack = [](float4 a, float4 b, float sc) {
                        const __half2 p0 = __floats2half2_rn(a.x * sc, a.y * sc), p1 = __floats2half2_rn(a.z * sc, a.w * sc);
                        const __half2 p2 = __floats2half2_rn(b.x * sc, b.y * sc), p3 = __floats2half2_rn(b.z * sc, b.w * sc);
                        uint4 u;
                        u.x = *QML_PTR_CAST(const uint32_t *, &p0), u.y = *QML_PTR_CAST(const uint32_t *, &p1), u.z = *QML_PTR_CAST(const uint32_t *, &p2), u.w = *QML_PTR_CAST(const uint32_t *, &p3);
                        return u;
                    };
                    *QML_PTR_CAST(uint4 *, Kq + off) = pack(kl[n][0], kl[n][1], 1.f);
                    *QML_PTR_CAST(uint4 *, Qq + off) = pack(ql[n][0], ql[n][1], scale);
                    *QML_PTR_CAST(uint4 *, Wq + off) = pack(vl[n][0], vl[n][1], 1.f);
                }
            }
            if (tid < C)
                G[tid] = gv, B[tid] = bv;
            __syncthreads();
            if (tid < 32)
            {
                float a0 = G[tid], a1 = G[tid + 32];
                for (int o = 1; o < 32; o <<= 1)
                {
                    const float b0 = __shfl_up_sync(0xffffffffu, a0, o), b1 = __shfl_up_sync(0xffffffffu, a1, o);
                    if (tid >= o) a0 += b0, a1 += b1;
                }
                const float tot = __shfl_sync(0xffffffffu, a0, 31);
                G[tid] = a0, G[tid + 32] = a1 + tot;
            }
            // Ktq [sk][j] and Vtq [sv][j] from the row tiles by 8 x 8 blocks (ldmatrix .trans, stmatrix): warp w the items w, w + 8,
            // .. of 32 a tile, item = (8 channels cb, 4 token blocks jg 4 ..)
#pragma unroll
            for (int n = 0; n < 4; n++)
            {
                const int it = (tid >> 5) + 8 * n, cb = it >> 1, jb = (it & 1) * 4 + (lane >> 3), rr = lane & 7;
                tr8x4(te(Kq + (cb >> 3) * 8192, jb * 8 + rr, (cb & 7) * 8), te(Ktq, cb * 8 + rr, jb * 8));
                tr8x4(te(Wq + (cb >> 3) * 8192, jb * 8 + rr, (cb & 7) * 8), te(Vtq, cb * 8 + rr, jb * 8));
            }
            __syncthreads();
            proxy_fence();
            GC = G[C - 1];
            if (tid < C)
                EB[tid] = B[tid] * expf(G[tid]), EG[tid] = expf(G[tid]), FD[tid] = expf(GC - G[tid]);
            {
                // warpgroup 0: K K^T -> A; warpgroup 1: Q~ K^T -> P
                float acc[32];
                const uint8_t * a = wg ? Qq : Kq;
#pragma unroll
                for (int h = 0; h < 2; h++)
#pragma unroll
                    for (int ks = 0; ks < 4; ks++)
                        sw_mma<64>(acc, a + h * 8192, Kq + h * 8192, ks, QML_CAST(uint32_t, (h | ks) != 0), wr, lane);
                if (!wg)
#pragma unroll
                    for (int j = 0; j < 32; j += 2)
                    {
                        // M = beta_i exp(G_i - G_j) (K K^T)_ij below the diagonal as fp16 into the T diag(beta) tile, where T is
                        // found in place (FlashInfer's way); the diagonal's 1 and the zeros above it written too
                        ACC_RC(j, i, jj);
                        *QML_PTR_CAST(__half2 *, te(Tbq, i, jj)) =
                            __halves2half2(__float2half_rn(jj < i ? B[i] * expf(G[i] - G[jj]) * acc[j] : jj == i ? 1.f : 0.f),
                                           __float2half_rn(jj + 1 < i ? B[i] * expf(G[i] - G[jj + 1]) * acc[j + 1] : jj + 1 == i ? 1.f : 0.f));
                    }
                else
#pragma unroll
                    for (int j = 0; j < 32; j += 2)
                    {
                        ACC_RC(j, i, jj);                               // jj even: jj and jj + 1 side by side in the tile
                        *QML_PTR_CAST(__half2 *, te(Pq, i, jj)) = __halves2half2(__float2half_rn(jj <= i ? expf(G[i] - G[jj]) * acc[j] : 0.f),
                                                                                 __float2half_rn(jj + 1 <= i ? expf(G[i] - G[jj + 1]) * acc[j + 1] : 0.f));
                    }
            }
            __syncthreads();
            // T = (I + M)^-1 in place in the fp16 tile (FlashInfer's gated delta net): the 8 x 8 diagonal blocks by forward
            // substitution (thread = row, its block's 8 values in fp32 registers, the rows above by shuffles in the 8 lanes),
            // then the lower-left block of each 2n x 2n diagonal block (n = 8, 16, 32) as -(D^-1 C) A^-1 with A^-1, D^-1 the
            // inverted diagonal blocks and C still M's: the first product rounded to fp16 into Y (the T diag(beta exp G) tile,
            // fp32 [32][32] at most), then the second rounded into C's place
            if (tid < C)
            {
                const int r = tid, b0 = r & ~7, t8 = r & 7;
                float row[8];
#pragma unroll
                for (int c = 0; c < 8; c++)
                    row[c] = __half2float(*te(Tbq, r, b0 + c));
#pragma unroll
                for (int sr = 0; sr < 7; sr++)
                {
                    const float rs = -row[sr];
#pragma unroll
                    for (int c = 0; c < sr; c++)
                    {
                        const float x = __shfl_sync(0xffffffffu, row[c], (lane & ~7) | sr);
                        if (t8 > sr)
                            row[c] += rs * x;
                    }
                    if (t8 > sr)
                        row[sr] = rs;
                }
#pragma unroll
                for (int c = 0; c < 8; c++)
                    if (c < t8)
                        *te(Tbq, r, b0 + c) = __float2half_rn(row[c]);
            }
            __syncthreads();
            {
                // n = 8: element e = (block bk, row ry, column cx), scalar; Y as fp32 [4][8][8] in the T diag(beta exp G) tile
                float * Y = QML_PTR_CAST(float *, Thq);
                {
                    const int e = tid, bk = e / 64, ry = (e / 8) % 8, cx = e % 8, r0 = bk * 16 + 8, c0 = bk * 16;
                    float y = 0.f;
#pragma unroll
                    for (int m = 0; m < 8; m++)
                        y += __half2float(*te(Tbq, r0 + ry, r0 + m)) * __half2float(*te(Tbq, r0 + m, c0 + cx));
                    Y[e] = __half2float(__float2half_rn(-y));
                    __syncthreads();
                    float x = 0.f;
#pragma unroll
                    for (int m = 0; m < 8; m++)
                        x += Y[bk * 64 + ry * 8 + m] * __half2float(*te(Tbq, c0 + m, c0 + cx));
                    *te(Tbq, r0 + ry, c0 + cx) = __float2half_rn(x);
                    __syncthreads();
                }
                // n = 16 (warps 0, 1: block w) and n = 32 (warps 0 - 3: rows 16 (w / 2), columns 16 (w % 2) of the block) on
                // mma.sync m16n8k16 (fp16, fp32 sums): Y = -(D^-1 C) rounded into the T diag(beta exp G) tile (as fp16 at C's
                // places), then C = Y A^-1
                const int wp = tid >> 5;
#pragma unroll
                for (int n = 16; n <= 32; n *= 2)
                {
                    const bool on = n == 16 ? wp < 2 : wp < 4;
                    const int r0 = n == 16 ? wp * 32 + 16 : 32 + 16 * (wp >> 1), c0 = n == 16 ? wp * 32 : 0, cn = n == 16 ? c0 : 16 * (wp & 1);
                    const int dr = n == 16 ? r0 : 32;                   // D^-1's first row and column
                    float acc2[2][4];
                    if (on)
                    {
                        hprod<2>(acc2, Tbq, r0, dr, Tbq, dr, cn, n / 16, lane);
#pragma unroll
                        for (int nn = 0; nn < 2; nn++)
                            hstore(Thq, r0, cn + nn * 8, acc2[nn], -1.f, lane);
                    }
                    __syncthreads();
                    if (on)
                    {
                        hprod<2>(acc2, Thq, r0, c0, Tbq, c0, cn, n / 16, lane);
#pragma unroll
                        for (int nn = 0; nn < 2; nn++)
                            hstore(Tbq, r0, cn + nn * 8, acc2[nn], 1.f, lane);
                    }
                    __syncthreads();
                }
            }
            // T diag(beta exp(G)) and T diag(beta) as tiles [i][j] (T's fp16 values; zeros above the diagonal as they are)
            for (int e = tid; e < C * C / 2; e += NT)
            {
                const int i = e / (C / 2), j = (e % (C / 2)) * 2;
                const __half2 t2 = *QML_PTR_CAST(const __half2 *, te(Tbq, i, j));
                const float t0 = __low2float(t2), t1 = __high2float(t2);
                *QML_PTR_CAST(__half2 *, te(Thq, i, j)) = __halves2half2(__float2half_rn(t0 * EB[j]), __float2half_rn(t1 * EB[j + 1]));
            }
            __syncthreads();
            for (int e = tid; e < C * C / 2; e += NT)
            {
                const int i = e / (C / 2), j = (e % (C / 2)) * 2;
                const __half2 t2 = *QML_PTR_CAST(const __half2 *, te(Tbq, i, j));
                *QML_PTR_CAST(__half2 *, te(Tbq, i, j)) = __halves2half2(__float2half_rn(__low2float(t2) * B[j]), __float2half_rn(__high2float(t2) * B[j + 1]));
            }
            __syncthreads();
            proxy_fence();
            {
                // -W [i][sk]: warpgroup w the sk half w
                float acc[32];
#pragma unroll
                for (int ks = 0; ks < 4; ks++)
                    sw_mma<64>(acc, Thq, Ktq + wg * 64 * 128, ks, QML_CAST(uint32_t, ks != 0), wr, lane);
#pragma unroll
                for (int j = 0; j < 32; j++)
                {
                    ACC_RC(j, i, sk);
                    *te(Wq + wg * 8192, i, sk) = __float2half_rn(-acc[j]);
                }
            }
            __syncthreads();
        }
        if (M == 1)
        {
            // the chunk's record: the tiles as they are, exp(G_i), exp(G_C - G_i), G_C
#pragma unroll
            for (int n = 0; n < k_tiles / 16 / NT; n++)
                rec[tid + n * NT] = QML_PTR_CAST(const uint4 *, Qq)[tid + n * NT];
            if (tid < C)
                rf[tid] = EG[tid], rf[C + tid] = FD[tid];
            if (!tid)
                rf[2 * C] = GC;
            return;
        }
        if (M == 2)
        {
            // the record of this chunk is in buffer c % 2 once its barrier's phase turns (asked a chunk ago, the first one before
            // the loop); the next chunk's record is asked into the other buffer now, whose chunk is done
            const int c = tok / C, b = c & 1;
            uint64_t * mb = QML_PTR_CAST(uint64_t *, base + 2 * k_rec);
            if (!tid && tok + C < T)
                rec_get(base + (1 - b) * k_rec, QML_PTR_CAST(const uint8_t *, rec) + QML_CAST(size_t, Hv) * k_rec, mb + (1 - b));
            asm volatile("{\n.reg .pred p;\nW: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra W;\n}" ::"r"(sa(mb + b)), "r"(QML_CAST(uint32_t, (c >> 1) & 1)) : "memory");
            Qq = base + b * k_rec, Wq = Qq + 2 * 8192, Ktq = Wq + 2 * 8192, Vtq = Ktq + 16384, Thq = Vtq + 16384, Tbq = Thq + 8192, Pq = Tbq + 8192;
            EG = QML_PTR_CAST(float *, Qq + k_tiles), FD = EG + C, GC = EG[2 * C];
        }
        proxy_fence();
        {
            // warpgroup w, rows sv 64 w ..: Delta^T [sv][i] = V^T T~^T + S (-W)^T; then O^T = exp(G_i) S Q~^T + Delta^T P^T, written
            // out; then S = bf16(exp(G_C) S + Delta~^T K) with Delta~ = exp(G_C - G_i) Delta (the A operands from registers)
            float dl[32];
            reg_fence<64>(S), reg_fence<32>(Sa);
#pragma unroll
            for (int ks = 0; ks < 4; ks++)
                sw_mma<64>(dl, Vtq + wg * 64 * 128, Tbq, ks, QML_CAST(uint32_t, ks != 0), wr, lane);
#pragma unroll
            for (int ks = 0; ks < 8; ks++)
                sw_mma_r<64>(dl, Sa + 4 * ks, Wq + (ks >> 2) * 8192, ks & 3, 1u, lane);
            reg_fence<32>(dl);
            uint32_t da[16], ds[16];                            // Delta^T and Delta~^T as A operands (4 k pieces of 16 i)
#pragma unroll
            for (int j = 0; j < 32; j += 2)
            {
                ACC_C(j, i);
                da[j / 2] = h2_of(dl[j], dl[j + 1]);
                ds[j / 2] = h2_of(FD[i] * dl[j], FD[i + 1] * dl[j + 1]);
            }
            float o[32];
            reg_fence<16>(da), reg_fence<16>(ds);
#pragma unroll
            for (int ks = 0; ks < 8; ks++)
                sw_mma_r<64>(o, Sa + 4 * ks, Qq + (ks >> 2) * 8192, ks & 3, QML_CAST(uint32_t, ks != 0), lane);
            reg_fence<32>(o);
#pragma unroll
            for (int j = 0; j < 32; j++)
            {
                ACC_C(j, i);
                o[j] *= EG[i];
            }
            reg_fence<32>(o);
#pragma unroll
            for (int ks = 0; ks < 4; ks++)
                sw_mma_r<64>(o, da + 4 * ks, Pq, ks, 1u, lane);
            // the state update in the same group: exp(G_C) S first
            const float eg = expf(GC);
#pragma unroll
            for (int j = 0; j < 64; j++)
                S[j] *= eg;
            reg_fence<64>(S);
#pragma unroll
            for (int ks = 0; ks < 4; ks++)
                sw_mma_r<128>(S, ds + 4 * ks, Ktq, ks, 1u, lane);
            reg_fence<32>(o), reg_fence<64>(S);
#pragma unroll
            for (int j = 0; j < 32; j++)
            {
                ACC_RC(j, r, i);
                if (i < len)
                    out[QML_CAST(size_t, tok + i) * Hv * D + wg * 64 + r] = o[j];
            }
#pragma unroll
            for (int j = 0; j < 64; j += 2)
            {
                S[j] = __bfloat162float(__float2bfloat16_rn(S[j])), S[j + 1] = __bfloat162float(__float2bfloat16_rn(S[j + 1]));   // the pool's bf16 values
                Sa[j / 2] = h2_of(fminf(fmaxf(S[j], -65504.0f), 65504.0f), fminf(fmaxf(S[j + 1], -65504.0f), 65504.0f));
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int j = 0; j < 64; j += 2)
    {
        ACC_RC(j, r, sk);
        *QML_PTR_CAST(__nv_bfloat162 *, st_out + sbase + QML_CAST(size_t, wg * 64 + r) * D + sk) = __floats2bfloat162_rn(S[j], S[j + 1]);
    }
}

// Tensor Memory of gdn_tc_k (512 columns, lanes = the state's rows sv): the state (fp32), its fp16 copy (the A operand of
// the products that read it), the Delta^T and O^T sums, Delta^T and the decayed Delta^T as fp16 A operands
constexpr uint32_t T_S = 0, T_SA = 128, T_DL = 192, T_O = 256, T_DA = 320, T_DS = 352, T_O1 = 384, T_COLS = 512;   // O^T: two stages (T_O, T_O1)
constexpr int NT2 = 256;       // gdn_tc_k: warps 0 - 3 the chain (the 128 lanes), warps 4 - 7 write O out (the lanes again)

#define TLD32(r, a) asm volatile("tcgen05.ld.sync.aligned.32x32b.x32.b32 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, [%32];" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]), "=r"(r[4]), "=r"(r[5]), "=r"(r[6]), "=r"(r[7]), "=r"(r[8]), "=r"(r[9]), "=r"(r[10]), "=r"(r[11]), "=r"(r[12]), "=r"(r[13]), "=r"(r[14]), "=r"(r[15]), "=r"(r[16]), "=r"(r[17]), "=r"(r[18]), "=r"(r[19]), "=r"(r[20]), "=r"(r[21]), "=r"(r[22]), "=r"(r[23]), "=r"(r[24]), "=r"(r[25]), "=r"(r[26]), "=r"(r[27]), "=r"(r[28]), "=r"(r[29]), "=r"(r[30]), "=r"(r[31]) : "r"(a))
#define TST32(a, r) asm volatile("tcgen05.st.sync.aligned.32x32b.x32.b32 [%0], {%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32};" ::"r"(a), "r"(r[0]), "r"(r[1]), "r"(r[2]), "r"(r[3]), "r"(r[4]), "r"(r[5]), "r"(r[6]), "r"(r[7]), "r"(r[8]), "r"(r[9]), "r"(r[10]), "r"(r[11]), "r"(r[12]), "r"(r[13]), "r"(r[14]), "r"(r[15]), "r"(r[16]), "r"(r[17]), "r"(r[18]), "r"(r[19]), "r"(r[20]), "r"(r[21]), "r"(r[22]), "r"(r[23]), "r"(r[24]), "r"(r[25]), "r"(r[26]), "r"(r[27]), "r"(r[28]), "r"(r[29]), "r"(r[30]), "r"(r[31]) : "memory")
#define TST16(a, r) asm volatile("tcgen05.st.sync.aligned.32x32b.x16.b32 [%0], {%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16};" ::"r"(a), "r"(r[0]), "r"(r[1]), "r"(r[2]), "r"(r[3]), "r"(r[4]), "r"(r[5]), "r"(r[6]), "r"(r[7]), "r"(r[8]), "r"(r[9]), "r"(r[10]), "r"(r[11]), "r"(r[12]), "r"(r[13]), "r"(r[14]), "r"(r[15]) : "memory")

//------------------------------------------------------------
//Func : desc_k / idesc_of / umma_ss / umma_ts
//the K-major 128-byte swizzle descriptor of a tile (rows of 64 fp16); the instruction descriptor of an fp32 += f16 x f16
//product of 128 rows and n columns; tcgen05.mma with A in shared memory or in Tensor Memory
//  in: as each
// out: as each
//------------------------------------------------------------
__device__ __forceinline__ uint64_t desc_k(const void * p)
{
    return QML_CAST(uint64_t, (sa(p) >> 4) & 0x3FFF) | (1ull << 16) | (64ull << 32) | (1ull << 46) | (2ull << 61);
}
__device__ __forceinline__ uint32_t idesc_of(uint32_t n)
{
    return (1u << 4) | ((n >> 3) << 17) | (QML_CAST(uint32_t, D >> 4) << 24);
}
// idesc_of with bf16 A and B
__device__ __forceinline__ uint32_t idesc_bf(uint32_t n)
{
    return idesc_of(n) | (1u << 7) | (1u << 10);
}
__device__ __forceinline__ void umma_ss(uint32_t d, uint64_t a, uint64_t b, uint32_t idesc, uint32_t acc)
{
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %4, 0;\ntcgen05.mma.cta_group::1.kind::f16 [%0], %1, %2, %3, p;\n}" ::"r"(d), "l"(a), "l"(b),
                 "r"(idesc), "r"(acc));
}
__device__ __forceinline__ void umma_ts(uint32_t d, uint32_t a, uint64_t b, uint32_t idesc, uint32_t acc)
{
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %4, 0;\ntcgen05.mma.cta_group::1.kind::f16 [%0], [%1], %2, %3, p;\n}" ::"r"(d), "r"(a), "l"(b),
                 "r"(idesc), "r"(acc));
}

//------------------------------------------------------------
//Func : gdn_tc_k
//the state's chain from the chunks' records (as gdn_k<2>) on tcgen05: CTA = (sequence of the launch, value head), thread =
//a row sv of the state. The state stays in Tensor Memory as the fp32 sums of its update; a chunk: the threads read it,
//round it to the pool's bf16 values, write its fp16 copy (the A operand) and the decayed state back; thread 0 issues
//Delta^T = V^T T~^T + S (-W)^T and S Q~^T; the threads write Delta^T and the decayed Delta^T as fp16 A operands and scale
//S Q~^T by exp(G_i); thread 0 issues O^T += Delta^T P^T and S += Delta~^T K. O^T has two stages: warps 4 - 7 write a chunk's
//O out of its stage while the chain goes on (the stores were 36% of a chunk's chain)
//  in: Hv; tab — the sequences; st_in, st_out — slot pools of bf16 values; out (out); ws — the chunks' records
// out: none
//------------------------------------------------------------
__global__ void __launch_bounds__(NT2, 1) gdn_tc_k(uint32_t Hv, const seqs_t tab, const __nv_bfloat16 * st_in, __nv_bfloat16 * st_out, float * out,
                                                   const uint8_t * ws)
{
    extern __shared__ uint8_t dsm[];
    uint8_t * base = QML_PTR_CAST(uint8_t *, (QML_PTR_CAST(uintptr_t, dsm) + 1023) & ~QML_CAST(uintptr_t, 1023));
    // barriers: the record buffers' (0, 1), the products' (2), an O stage ready (3, 4) and written out (5, 6: its 4 warps)
    uint64_t * mb = QML_PTR_CAST(uint64_t *, base + 2 * k_rec);
    uint32_t * tbp = QML_PTR_CAST(uint32_t *, mb + 7);
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, row = tid & 127;
    const uint32_t sq = blockIdx.x, h = blockIdx.y;
    uint32_t rec0 = 0;
    for (uint32_t s = 0; s < sq; s++)
        rec0 += (tab.len[s] + C - 1) / C;
    const int T = QML_CAST(int, tab.len[sq]);
    const size_t t0 = tab.tok[sq], sbase = (QML_CAST(size_t, tab.slot[sq]) * Hv + h) * D * D;
    out += (t0 * Hv + h) * D;
    if (!tid)
    {
        asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(sa(mb)) : "memory");
        asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(sa(mb + 1)) : "memory");
        asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(sa(mb + 2)) : "memory");
        asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(sa(mb + 3)) : "memory");
        asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(sa(mb + 4)) : "memory");
        asm volatile("mbarrier.init.shared::cta.b64 [%0], 4;" ::"r"(sa(mb + 5)) : "memory");
        asm volatile("mbarrier.init.shared::cta.b64 [%0], 4;" ::"r"(sa(mb + 6)) : "memory");
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();
    if (warp == 0)
    {
        asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;" ::"r"(sa(tbp)), "r"(T_COLS));
        asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;");
    }
    __syncthreads();
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
    const uint32_t tb = *tbp, tl = tb + (QML_CAST(uint32_t, (warp & 3) * 32) << 16);
    if (!tid && T > 0)
        rec_get(base, ws + (QML_CAST(size_t, rec0) * Hv + h) * k_rec, mb);
    if (warp >= 4)
    {
        // a chunk's O^T from its stage, once the products that end it are done
        for (int tok = 0; tok < T; tok += C)
        {
            const int len = min(C, T - tok), c = tok / C, b = c & 1;
            asm volatile("{\n.reg .pred p;\nW: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra W;\n}" ::"r"(sa(mb + 3 + b)), "r"(QML_CAST(uint32_t, (c >> 1) & 1)) : "memory");
            asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
#pragma unroll
            for (int g = 0; g < 2; g++)
            {
                uint32_t r[32];
                TLD32(r, tl + (b ? T_O1 : T_O) + g * 32);
#pragma unroll
                for (int k = 0; k < 32; k++)
                    if (g * 32 + k < len)
                        out[QML_CAST(size_t, tok + g * 32 + k) * Hv * D + row] = __uint_as_float(r[k]);
            }
            __syncwarp();
            if (!lane)
                asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(sa(mb + 5 + b)) : "memory");
        }
        __syncthreads();
        return;
    }
    // the row's state from the pool into Tensor Memory
#pragma unroll
    for (int g = 0; g < 4; g++)
    {
        uint32_t r[32];
#pragma unroll
        for (int k = 0; k < 32; k += 2)
        {
            const float2 f = __bfloat1622float2(*QML_PTR_CAST(const __nv_bfloat162 *, st_in + sbase + QML_CAST(size_t, tid) * D + g * 32 + k));
            r[k] = __float_as_uint(f.x), r[k + 1] = __float_as_uint(f.y);
        }
        TST32(tl + T_S + g * 32, r);
    }
    asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
    uint32_t ph = 0;                                            // the products' barrier phase
    for (int tok = 0; tok < T; tok += C)
    {
        const int len = min(C, T - tok), c = tok / C, b = c & 1;
        if (!tid && tok + C < T)
            rec_get(base + (1 - b) * k_rec, ws + (QML_CAST(size_t, rec0 + c + 1) * Hv + h) * k_rec, mb + (1 - b));
        asm volatile("{\n.reg .pred p;\nW: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra W;\n}" ::"r"(sa(mb + b)), "r"(QML_CAST(uint32_t, (c >> 1) & 1)) : "memory");
        const uint8_t * Qq = base + b * k_rec, * Wq = Qq + 2 * 8192, * Ktq = Wq + 2 * 8192, * Vtq = Ktq + 16384, * Tbq = Vtq + 16384 + 8192, * Pq = Tbq + 8192;
        const float * EG = QML_PTR_CAST(const float *, Qq + k_tiles), * FD = EG + C;
        const float eg = expf(EG[2 * C]);
        const uint32_t to = b ? T_O1 : T_O;
        // the state: the pool's bf16 values, their fp16 copy, and the decayed state the update adds to
#pragma unroll
        for (int g = 0; g < 4; g++)
        {
            uint32_t r[32], pk[16];
            TLD32(r, tl + T_S + g * 32);
#pragma unroll
            for (int k = 0; k < 32; k += 2)
            {
                const float a = __bfloat162float(__float2bfloat16_rn(__uint_as_float(r[k]))), bb = __bfloat162float(__float2bfloat16_rn(__uint_as_float(r[k + 1])));
                pk[k / 2] = h2_of(fminf(fmaxf(a, -65504.0f), 65504.0f), fminf(fmaxf(bb, -65504.0f), 65504.0f));
                r[k] = __float_as_uint(a * eg), r[k + 1] = __float_as_uint(bb * eg);
            }
            TST16(tl + T_SA + g * 16, pk);
            TST32(tl + T_S + g * 32, r);
        }
        asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
        asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
        asm volatile("bar.sync 1, 128;" ::: "memory");
        if (!tid)
        {
            // the O stage of this chunk is free once the chunk two before is written out
            if (c >= 2)
                asm volatile("{\n.reg .pred p;\nW: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra W;\n}" ::"r"(sa(mb + 5 + b)), "r"(QML_CAST(uint32_t, ((c >> 1) - 1) & 1)) : "memory");
            asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
#pragma unroll
            for (uint32_t k = 0; k < 4; k++)
                umma_ss(tb + T_DL, desc_k(Vtq) + 2 * k, desc_k(Tbq) + 2 * k, idesc_of(C), k != 0);
#pragma unroll
            for (uint32_t k = 0; k < 8; k++)
                umma_ts(tb + T_DL, tb + T_SA + k * 8, desc_k(Wq + (k / 4) * 8192) + 2 * (k % 4), idesc_of(C), 1);
#pragma unroll
            for (uint32_t k = 0; k < 8; k++)
                umma_ts(tb + to, tb + T_SA + k * 8, desc_k(Qq + (k / 4) * 8192) + 2 * (k % 4), idesc_of(C), k != 0);
            asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];" ::"r"(sa(mb + 2)) : "memory");
        }
        asm volatile("{\n.reg .pred p;\nW: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra W;\n}" ::"r"(sa(mb + 2)), "r"(ph) : "memory");
        ph ^= 1;
        asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
#pragma unroll
        for (int g = 0; g < 2; g++)
        {
            uint32_t r[32], pa[16], ps[16];
            TLD32(r, tl + T_DL + g * 32);
#pragma unroll
            for (int k = 0; k < 32; k += 2)
            {
                const float a = __uint_as_float(r[k]), bb = __uint_as_float(r[k + 1]);
                pa[k / 2] = h2_of(a, bb), ps[k / 2] = h2_of(FD[g * 32 + k] * a, FD[g * 32 + k + 1] * bb);
            }
            TST16(tl + T_DA + g * 16, pa);
            TST16(tl + T_DS + g * 16, ps);
            TLD32(r, tl + to + g * 32);
#pragma unroll
            for (int k = 0; k < 32; k++)
                r[k] = __float_as_uint(__uint_as_float(r[k]) * EG[g * 32 + k]);
            TST32(tl + to + g * 32, r);
        }
        asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
        asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
        asm volatile("bar.sync 1, 128;" ::: "memory");
        if (!tid)
        {
            asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
#pragma unroll
            for (uint32_t k = 0; k < 4; k++)
                umma_ts(tb + to, tb + T_DA + k * 8, desc_k(Pq) + 2 * k, idesc_of(C), 1);
#pragma unroll
            for (uint32_t k = 0; k < 4; k++)
                umma_ts(tb + T_S, tb + T_DS + k * 8, desc_k(Ktq) + 2 * k, idesc_of(D), 1);
            asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];" ::"r"(sa(mb + 2)) : "memory");
            asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];" ::"r"(sa(mb + 3 + b)) : "memory");
        }
        asm volatile("{\n.reg .pred p;\nW: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra W;\n}" ::"r"(sa(mb + 2)), "r"(ph) : "memory");
        ph ^= 1;
        asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
    }
#pragma unroll
    for (int g = 0; g < 4; g++)
    {
        uint32_t r[32];
        TLD32(r, tl + T_S + g * 32);
#pragma unroll
        for (int k = 0; k < 32; k += 2)
            *QML_PTR_CAST(__nv_bfloat162 *, st_out + sbase + QML_CAST(size_t, tid) * D + g * 32 + k) = __floats2bfloat162_rn(__uint_as_float(r[k]), __uint_as_float(r[k + 1]));
    }
    __syncthreads();
    if (warp == 0)
        asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;" ::"r"(tb), "r"(T_COLS));
}

// gdn_fc_k (FlashInfer's structure): Tensor Memory columns (lanes = the state's rows sv for
// the chain, the tile's rows for the prep product)
constexpr uint32_t F_S = 0, F_SA = 128, F_D = 192, F_O = 256, F_X = 384, F_Y = 416, F_P = 448;   // O^T: stages F_O, F_O + 64
constexpr int NF = 512;                // 16 warps: 0 - 3 prep, 4 - 7 chain, 8 - 11 O out, 12 - 15 loads
constexpr int k_fs = 2;                // input stages
// an input stage: K h0, Q h0, K h1, Q h1 (8 KB each), V [j][sv] two halves (16 KB), then G, beta, exp(G), exp(G_C - G),
// beta exp(G) (fp32 [C] each) and G_C, then the decay tile
constexpr int k_fdec = 51200;           // the stage's decay tile exp(G_i - G_j) (fp16 [i][j], te layout, zero above the diagonal)
constexpr int k_fin = k_fdec + 8192;
constexpr int k_fin_a = (k_fin + 1023) / 1024 * 1024;
// a prep stage: T diag(beta) [i][j], -T diag(beta exp G) [i][j], P [i][j] (8 KB each)
constexpr int k_fpo = 3 * 8192;
constexpr int k_fsl = 3;               // fp32 staging slots (a TMA box of 64 rows x 64 values: 16 KB)
constexpr int k_smemf = 1024 + k_fs * k_fin_a + 2 * k_fpo + k_fsl * 16384 + 1024;   // + barriers, Tensor Memory address
// bf16 input (gdn_fc_k<1>): TMA writes the tiles themselves (no staging; three input stages were no faster than two), and a
// chunk's whole O goes out by one TMA store from a 32 KB tile (O [64 tokens][128 values] fp32)
constexpr int k_fs1 = 2;
constexpr int k_fo = 32768;
constexpr int k_smemf1 = 1024 + k_fs1 * k_fin_a + 2 * k_fpo + k_fo + 1024;
static_assert(k_smemf1 <= 227 * 1024, "gdn_fc_k<1> shared memory");

//------------------------------------------------------------
//Func : desc_mn
//the MN-major 128-byte swizzle descriptor of a tile: 64 values along M / N a 128-byte row, rows along K; lbo — bytes from one
//64-value block along M / N to the next; 8-row groups along K 1,024 bytes apart
//  in: p; lbo
// out: the descriptor
//------------------------------------------------------------
__device__ __forceinline__ uint64_t desc_mn(const void * p, uint32_t lbo)
{
    return QML_CAST(uint64_t, (sa(p) >> 4) & 0x3FFF) | (QML_CAST(uint64_t, (lbo >> 4) & 0x3FFF) << 16) | (64ull << 32) | (1ull << 46) | (2ull << 61);
}

__device__ __forceinline__ void mwait(uint64_t * b, uint32_t ph)
{
    asm volatile("{\n.reg .pred p;\nW: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra W;\n}" ::"r"(sa(b)), "r"(ph) : "memory");
}
__device__ __forceinline__ void marrive(uint64_t * b)
{
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(sa(b)) : "memory");
}
__device__ __forceinline__ void mcommit(uint64_t * b)
{
    asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];" ::"r"(sa(b)) : "memory");
}

//------------------------------------------------------------
//Func : inv128
//T = (I + M)^-1 in place in an fp16 tile (te layout; M strictly lower with 1 on the diagonal), daf8626's steps on 128 threads
//(named barrier 1): the 8 x 8 diagonal blocks by forward substitution (threads 0 - 63: a row each, shuffles in 8 lanes), then
//each 2n x 2n diagonal block's lower-left part as -(D^-1 C) A^-1 (n = 8 scalar with Y fp32 in sc, n = 16 / 32 on hprod with
//Y fp16 in the sc tile at C's places)
//  in: X — the tile; sc — an 8 KB scratch tile; t — thread 0 .. 127; lane
// out: none
//------------------------------------------------------------
__device__ __forceinline__ void inv128(uint8_t * X, uint8_t * sc, int t, int lane)
{
    if (t < C)
    {
        const int r = t, b0 = r & ~7, t8 = r & 7;
        float row[8];
#pragma unroll
        for (int c = 0; c < 8; c++)
            row[c] = __half2float(*te(X, r, b0 + c));
#pragma unroll
        for (int sr = 0; sr < 7; sr++)
        {
            const float rs = -row[sr];
#pragma unroll
            for (int c = 0; c < sr; c++)
            {
                const float x = __shfl_sync(0xffffffffu, row[c], (lane & ~7) | sr);
                if (t8 > sr)
                    row[c] += rs * x;
            }
            if (t8 > sr)
                row[sr] = rs;
        }
#pragma unroll
        for (int c = 0; c < 8; c++)
            if (c < t8)
                *te(X, r, b0 + c) = __float2half_rn(row[c]);
    }
    asm volatile("bar.sync 1, 128;" ::: "memory");
    float * Y = QML_PTR_CAST(float *, sc);
#pragma unroll
    for (int h2 = 0; h2 < 2; h2++)
    {
        const int e = t + h2 * 128, bk = e / 64, ry = (e / 8) % 8, cx = e % 8, r0 = bk * 16 + 8;
        float y = 0.f;
#pragma unroll
        for (int m = 0; m < 8; m++)
            y += __half2float(*te(X, r0 + ry, r0 + m)) * __half2float(*te(X, r0 + m, bk * 16 + cx));
        Y[e] = __half2float(__float2half_rn(-y));
    }
    asm volatile("bar.sync 1, 128;" ::: "memory");
#pragma unroll
    for (int h2 = 0; h2 < 2; h2++)
    {
        const int e = t + h2 * 128, bk = e / 64, ry = (e / 8) % 8, cx = e % 8, r0 = bk * 16 + 8, c0 = bk * 16;
        float x = 0.f;
#pragma unroll
        for (int m = 0; m < 8; m++)
            x += Y[bk * 64 + ry * 8 + m] * __half2float(*te(X, c0 + m, c0 + cx));
        *te(X, r0 + ry, c0 + cx) = __float2half_rn(x);
    }
    asm volatile("bar.sync 1, 128;" ::: "memory");
    const int wp = t >> 5;
#pragma unroll
    for (int n = 16; n <= 32; n *= 2)
    {
        const bool on = n == 16 ? wp < 2 : true;
        const int r0 = n == 16 ? wp * 32 + 16 : 32 + 16 * (wp >> 1), c0 = n == 16 ? wp * 32 : 0, cn = n == 16 ? c0 : 16 * (wp & 1);
        const int dr = n == 16 ? r0 : 32;
        float acc2[2][4];
        if (on)
        {
            hprod<2>(acc2, X, r0, dr, X, dr, cn, n / 16, lane);
#pragma unroll
            for (int nn = 0; nn < 2; nn++)
                hstore(sc, r0, cn + nn * 8, acc2[nn], -1.f, lane);
        }
        asm volatile("bar.sync 1, 128;" ::: "memory");
        if (on)
        {
            hprod<2>(acc2, sc, r0, c0, X, c0, cn, n / 16, lane);
#pragma unroll
            for (int nn = 0; nn < 2; nn++)
                hstore(X, r0, cn + nn * 8, acc2[nn], 1.f, lane);
        }
        asm volatile("bar.sync 1, 128;" ::: "memory");
    }
}

//------------------------------------------------------------
//Func : fc_epi
//gdn_fc_k's prep epilogue for 32 columns hc 32 .. of a thread's Tensor Memory row r (the prep product: r < 64 K K^T row r,
//else Q~ K^T row r - 64): M = beta_i exp(G_i - G_j) (K K^T)_ij below the diagonal (1 on it) into Tb, P = exp(G_i - G_j)
//(Q~ K^T)_ij on and below it into Pq, fp16 (exp as FlashInfer's, one MUFU op), P times qs (the scale of Q when the tiles hold
//Q unscaled)
//  in: tl — the warp's Tensor Memory lanes; r; hc; G, B; Tb, Pq; qs
// out: none
//------------------------------------------------------------
__device__ __forceinline__ void fc_epi(uint32_t tl, int r, int hc, const uint8_t * dec, const float * B, uint8_t * Tb, uint8_t * Pq, float qs)
{
    const int i = r & (C - 1);
    const float bi = B[i];
    uint32_t vv[32];
    TLD32(vv, tl + F_P + hc * 32);
    asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
#pragma unroll
    for (int c8 = 0; c8 < 4; c8++)
    {
        __align__(16) __half hv[8], dv[8];
        *QML_PTR_CAST(uint4 *, dv) = *QML_PTR_CAST(const uint4 *, dec + i * 128 + (((hc * 4 + c8) ^ (i & 7)) << 4));
#pragma unroll
        for (int u = 0; u < 8; u++)
        {
            const int jj = hc * 32 + c8 * 8 + u;
            const float x = __uint_as_float(vv[c8 * 8 + u]);
            const float dc = __half2float(dv[u]);
            hv[u] = __float2half_rn(r < C ? (jj < i ? bi * dc * x : jj == i ? 1.f : 0.f) : dc * x * qs);
        }
        *QML_PTR_CAST(uint4 *, (r < C ? Tb : Pq) + i * 128 + (((hc * 4 + c8) ^ (i & 7)) << 4)) = *QML_PTR_CAST(const uint4 *, hv);
    }
}

//------------------------------------------------------------
//Func : gdn_fc_k
//the whole chunks of every (sequence, value head) of a launch in ONE persistent kernel with FlashInfer's structure (no
//records): CTA per SM over the (sequence, head) tiles, heads fastest. Warps 12 - 15 load a chunk's q / k / v (fp32) as fp16
//tiles into input stage c % k_fs (K and scale Q stacked by halves, V [j][sv]) with the gates' cumulative sums; warps 0 - 3
//(prep) take K K^T and Q~ K^T as one tcgen05 product (A = the stacked K and Q, 128 rows), write M = beta_i exp(G_i - G_j)
//(K K^T)_ij and P = exp(G_i - G_j)(Q~ K^T)_ij as fp16 tiles, find T = (I + M)^-1 in place (inv128) and write T diag(beta)
//and -T diag(beta exp G) into prep stage c % 2; warps 4 - 7 (chain, thread = row sv of the state, kept in Tensor Memory as
//fp32 sums) round the state to the pool's bf16 values, write its fp16 copy and the decayed state, then thread 128 issues
//D^T = S K^T and S Q~^T; the threads write D^T as an fp16 A operand and scale S Q~^T by exp(G_i); Delta^T = V^T T~^T +
//D^T (-T diag(beta exp G))^T (V^T MN-major); the threads write Delta^T and exp(G_C - G_i) Delta^T as A operands; O^T +=
//Delta^T P^T, S += Delta~^T K (K MN-major). Warps 8 - 11 write O^T out of its two stages. IB (bf16 q / k / v): TMA writes the
//tiles (bf16, Q unscaled) into k_fs1 input stages; the products that read them take bf16 (the state's copy, T diag(beta) and
//Delta~ as bf16 operands), P and S Q~^T times the scale
//  in: q, k, v, g, beta and strides; Hk, Hv, head_map, scale; tab, m — the launch's sequences; st_in, st_out; out; to; st_bf — IB: 1 =
//      every chunk starts from the state rounded to the pool's bf16 (a sequence cut between chunks gives the same bits), 0 = fp32 sums
// out: none
//------------------------------------------------------------
template <int IB> __global__ void __launch_bounds__(NF, 1) gdn_fc_k(const __grid_constant__ CUtensorMap tq, const __grid_constant__ CUtensorMap tk,
                                                  const __grid_constant__ CUtensorMap tv, const float * g, const float * beta, uint32_t Hk, uint32_t Hv,
                                                  uint32_t head_map, float scale, const seqs_t tab, uint32_t m, const __nv_bfloat16 * st_in,
                                                  __nv_bfloat16 * st_out, float * out, const __grid_constant__ CUtensorMap to, uint32_t st_bf)
{
    extern __shared__ uint8_t dsm[];
    uint8_t * base = dsm + ((1024u - (sa(dsm) & 1023u)) & 1023u);
    constexpr int FS = IB ? k_fs1 : k_fs;
    uint8_t * fin = base, * fpo = base + FS * k_fin_a;
    // barriers: input stage full (0, 1: 128 load threads) / free (2, 3), prep stage full (4, 5: 128) / free (6, 7), the prep
    // product (8), the chain's products (9), O stage full (10, 11) / free (12, 13: 4 warps); IB: input stage 2 full (14) / free (15)
    uint8_t * fsl = fpo + 2 * k_fpo;                            // fp32 staging slots
    float * fo = QML_PTR_CAST(float *, fsl);                    // IB: the O tile of the TMA store
    uint64_t * bar = QML_PTR_CAST(uint64_t *, fsl + (IB ? k_fo : k_fsl * 16384));   // + 14 .. 16: staging slot full
    auto bfull = [bar](uint32_t s) { return bar + (s < 2 ? s : 14u); };
    auto bfree = [bar](uint32_t s) { return bar + (s < 2 ? 2u + s : 15u); };
    uint32_t * tbp = QML_PTR_CAST(uint32_t *, bar + 17);
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    if (!tid)
    {
        for (int i = 0; i < 17; i++)
        {
            const uint32_t cnt = i < 2 || i == 4 || i == 5 || (IB && i == 14) ? 128u : i == 12 || i == 13 ? 4u : 1u;
            asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(sa(bar + i)), "r"(cnt) : "memory");
        }
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    if (warp == 0)
    {
        asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;" ::"r"(sa(tbp)), "r"(512));
        asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;");
    }
    __syncthreads();
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
    const uint32_t tb = *tbp, tl = tb + (QML_CAST(uint32_t, (warp & 3) * 32) << 16);
    const uint32_t n_tiles = m * Hv;
    uint32_t cq = 0;                                            // chunks done by this CTA (stage and phase counter)
    for (uint32_t tile = blockIdx.x; tile < n_tiles; tile += gridDim.x)
    {
        const uint32_t sq = tile / Hv, h = tile % Hv, kh = head_map ? h / (Hv / Hk) : h % Hk;
        const int T = QML_CAST(int, tab.len[sq]), nch = (T + C - 1) / C;
        const size_t t0 = tab.tok[sq], sbase = (QML_CAST(size_t, tab.slot[sq]) * Hv + h) * D * D;
        if (warp >= 12)
        {
            // loads: a chunk's rows (64 x 128 each of k, q, v) by TMA through the staging slots (thread 0 asks 3 boxes ahead):
            // fp32 as 6 boxes of 64 rows x 64 values, or (IB) bf16 as 3 boxes of 64 rows x 128; converted to the fp16 tiles (8
            // values a 16-byte store; rows past the sequence zero)
            constexpr uint32_t NPC = IB ? 3 : 6;
            const int lt = tid - 384;
            // box gp of chunk ac of tile at: asked 3 boxes ahead, into the next chunk (and the next tile) too
            auto ask = [&](uint32_t gp, uint32_t at, int ac) {
                const uint32_t asq = at / Hv, ah = at % Hv, akh = head_map ? ah / (Hv / Hk) : ah % Hk;
                const int pc = QML_CAST(int, gp % NPC), sl = QML_CAST(int, gp % k_fsl), hf = IB ? 0 : pc & 1, tn = IB ? pc : pc >> 1;
                const CUtensorMap * tm = tn == 0 ? &tk : tn == 1 ? &tq : &tv;
                const int x = QML_CAST(int, (tn == 2 ? ah : akh) * D) + hf * 64, y = QML_CAST(int, tab.tok[asq]) + ac * C;
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(sa(bar + 14 + sl)), "r"(16384u) : "memory");
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
                             ::"r"(sa(fsl + sl * 16384)), "l"(tm), "r"(x), "r"(y), "r"(sa(bar + 14 + sl)) : "memory");
            };
            for (int c = 0; c < nch; c++)
            {
                const uint32_t cc = cq + c, s = cc % FS, use = cc / FS;
                if (use)
                    mwait(bfree(s), (use - 1) & 1);
                uint8_t * st = fin + s * k_fin_a;
                float * G = QML_PTR_CAST(float *, st + 49152), * B = G + C, * EG = B + C, * FD = EG + C, * EB = FD + C;
                const int tok = c * C, len = min(C, T - tok);
                if constexpr (IB)
                {
                    // the chunk's 6 boxes of 64 rows x 64 bf16 values straight into the tiles (128-byte swizzle)
                    (void) ask;
                    if (!lt)
                    {
                        asm volatile("mbarrier.expect_tx.shared::cta.b64 [%0], %1;" ::"r"(sa(bfull(s))), "r"(6u * 8192u) : "memory");
#pragma unroll
                        for (int p = 0; p < 6; p++)
                        {
                            const int tn = p >> 1, hf = p & 1;
                            const CUtensorMap * tm = tn == 0 ? &tk : tn == 1 ? &tq : &tv;
                            const int x = QML_CAST(int, (tn == 2 ? h : kh) * D) + hf * 64, y = QML_CAST(int, t0) + tok;
                            uint8_t * dst = tn == 2 ? st + 32768 + hf * 8192 : st + hf * 16384 + tn * 8192;
                            asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
                                         ::"r"(sa(dst)), "l"(tm), "r"(x), "r"(y), "r"(sa(bfull(s))) : "memory");
                        }
                    }
                }
                else if (!lt && cc == 0)
                    for (uint32_t p = 0; p < 3; p++)
                        ask(cc * NPC + p, tile, c);
                // the gates of the chunk asked now (lanes 0 - 31: rows lt, lt + 32), used after the boxes
                float ga[4] = { 0.f, 0.f, 0.f, 0.f };
                if (lt < 32)
                {
                    if (lt < len)
                        ga[0] = g[(t0 + tok + lt) * Hv + h], ga[2] = beta[(t0 + tok + lt) * Hv + h];
                    if (lt + 32 < len)
                        ga[1] = g[(t0 + tok + lt + 32) * Hv + h], ga[3] = beta[(t0 + tok + lt + 32) * Hv + h];
                }
                for (uint32_t p = 0; p < NPC && !IB; p++)
                {
                    const uint32_t gp = cc * NPC + p, sl = gp % k_fsl;
                    mwait(bar + 14 + sl, (gp / k_fsl) & 1);
                    const int tn = QML_CAST(int, IB ? p : p >> 1), hf = QML_CAST(int, IB ? 0 : p & 1);
                    const float sc = tn == 1 ? scale : 1.f;
                    uint8_t * dst = tn == 2 ? st + 32768 + hf * 8192 : st + hf * 16384 + tn * 8192;
#pragma unroll
                    for (int n = 0; n < 4 && !IB; n++)
                    {
                        const int e = lt + n * 128, i = e >> 3, l = (e & 7) * 8;
                        const float * src = QML_PTR_CAST(const float *, fsl + sl * 16384) + i * 64 + l;
                        const float4 a0 = i < len ? *QML_PTR_CAST(const float4 *, src) : make_float4(0.f, 0.f, 0.f, 0.f);
                        const float4 a1 = i < len ? *QML_PTR_CAST(const float4 *, src + 4) : make_float4(0.f, 0.f, 0.f, 0.f);
                        const __half2 p0 = __floats2half2_rn(a0.x * sc, a0.y * sc), p1 = __floats2half2_rn(a0.z * sc, a0.w * sc);
                        const __half2 p2 = __floats2half2_rn(a1.x * sc, a1.y * sc), p3 = __floats2half2_rn(a1.z * sc, a1.w * sc);
                        uint4 u;
                        u.x = *QML_PTR_CAST(const uint32_t *, &p0), u.y = *QML_PTR_CAST(const uint32_t *, &p1), u.z = *QML_PTR_CAST(const uint32_t *, &p2),
                        u.w = *QML_PTR_CAST(const uint32_t *, &p3);
                        *QML_PTR_CAST(uint4 *, dst + i * 128 + (((l >> 3) ^ (i & 7)) << 4)) = u;
                    }
                    asm volatile("bar.sync 3, 128;" ::: "memory");   // the slot is read: the box 3 on may take it
                    if (!lt && p + 3 < NPC)
                        ask(gp + 3, tile, c);
                    else if (!lt)
                    {
                        // box p + 3 - NPC of the next chunk: this tile's, or the next tile's first (tiles of no chunk skipped)
                        uint32_t nt = tile;
                        int nc = c + 1;
                        if (nc >= nch)
                        {
                            nc = 0, nt = tile + gridDim.x;
                            while (nt < n_tiles && tab.len[nt / Hv] == 0)
                                nt += gridDim.x;
                        }
                        if (nt < n_tiles)
                            ask(gp + 3, nt, nc);
                    }
                }
                if (lt < 32)
                {
                    // the gates: cumulative sum G (padded rows: no decay, no beta), exp(G), exp(G_C - G), beta exp(G), G_C
                    float a0 = ga[0], a1 = ga[1];
                    const float b0 = ga[2], b1 = ga[3];
                    for (int o = 1; o < 32; o <<= 1)
                    {
                        const float x0 = __shfl_up_sync(0xffffffffu, a0, o), x1 = __shfl_up_sync(0xffffffffu, a1, o);
                        if (lt >= o)
                            a0 += x0, a1 += x1;
                    }
                    a1 += __shfl_sync(0xffffffffu, a0, 31);
                    const float gc = __shfl_sync(0xffffffffu, a1, 31);
                    G[lt] = a0, G[lt + 32] = a1, B[lt] = b0, B[lt + 32] = b1;
                    EG[lt] = expf(a0), EG[lt + 32] = expf(a1), FD[lt] = expf(gc - a0), FD[lt + 32] = expf(gc - a1);
                    EB[lt] = b0 * expf(a0), EB[lt + 32] = b1 * expf(a1);
                    if (!lt)
                        EB[C] = gc;
                }
                asm volatile("bar.sync 3, 128;" ::: "memory");
                {
                    // the decay tile: thread = (row i, 32 columns)
                    const int i = lt >> 1, j0 = (lt & 1) * 32;
                    const float gi = G[i];
#pragma unroll
                    for (int c8 = 0; c8 < 4; c8++)
                    {
                        __align__(16) __half hv[8];
#pragma unroll
                        for (int u = 0; u < 8; u++)
                        {
                            const int jj = j0 + c8 * 8 + u;
                            hv[u] = __float2half_rn(j0 + c8 * 8 <= i && jj <= i ? __expf(gi - G[jj]) : 0.f);
                        }
                        *QML_PTR_CAST(uint4 *, st + k_fdec + i * 128 + ((((j0 >> 3) + c8) ^ (i & 7)) << 4)) = *QML_PTR_CAST(const uint4 *, hv);
                    }
                }
                asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                marrive(bfull(s));
            }
        }
        else if (warp < 4)
        {
            // prep
            const int pt = tid;
            for (int c = 0; c < nch; c++)
            {
                const uint32_t cc = cq + c, s = cc % FS, ps = cc & 1;
                uint8_t * st = fin + s * k_fin_a, * po = fpo + ps * k_fpo;
                const float * G = QML_PTR_CAST(const float *, st + 49152), * B = G + C, * EB = B + 3 * C;
                mwait(bfull(s), (cc / FS) & 1);
                if (pt < 32 && sm100_elect())
                {
                    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
#pragma unroll
                    for (int hh = 0; hh < 2; hh++)
#pragma unroll
                        for (int ks = 0; ks < 4; ks++)
                            umma_ss(tb + F_P, desc_k(st + hh * 16384) + 2 * ks, desc_k(st + hh * 16384) + 2 * ks, IB ? idesc_bf(C) : idesc_of(C),
                                    QML_CAST(uint32_t, (hh | ks) != 0));
                    mcommit(bar + 8);
                }
                // the prep stage is free once the chain's products of chunk cc - 2 are done
                if (cc >= 2)
                    mwait(bar + 6 + ps, ((cc >> 1) - 1) & 1);
                mwait(bar + 8, cc & 1);
                asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
                uint8_t * Tb = po, * Th = po + 8192, * Pq = po + 16384;
                fc_epi(tl, pt, 0, st + k_fdec, B, Tb, Pq, IB ? scale : 1.f);
                asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
                asm volatile("bar.sync 4, 256;" ::: "memory");     // with the O warps' columns 32 - 63
                inv128(Tb, Th, pt, lane);
                // T diag(beta) in place (IB: bf16) and -T diag(beta exp G) (T's fp16 values)
                for (int e = pt; e < C * C / 2; e += 128)
                {
                    const int ii = e / (C / 2), j = (e % (C / 2)) * 2;
                    const __half2 t2 = *QML_PTR_CAST(const __half2 *, te(Tb, ii, j));
                    const float a0 = __low2float(t2), a1 = __high2float(t2);
                    *QML_PTR_CAST(__half2 *, te(Th, ii, j)) = __halves2half2(__float2half_rn(-a0 * EB[j]), __float2half_rn(-a1 * EB[j + 1]));
                    *QML_PTR_CAST(uint32_t *, te(Tb, ii, j)) = p2_of<IB>(a0 * B[j], a1 * B[j + 1]);
                }
                asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                marrive(bar + 4 + ps);
            }
        }
        else if (warp < 8)
        {
            // chain
            const int ct = tid - 128;
            if (!ct && tile + gridDim.x < n_tiles)
            {
                // the next tile's state into L2 now (its row loads below find it there)
                const uint32_t nx = tile + gridDim.x;
                const __nv_bfloat16 * ns = st_in + (QML_CAST(size_t, tab.slot[nx / Hv]) * Hv + nx % Hv) * D * D;
                asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(ns), "r"(QML_CAST(uint32_t, D * D * 2)) : "memory");
            }
            {
                // the row's state: all 16 pieces asked first, then into Tensor Memory
                uint4 sp[16];
#pragma unroll
                for (int kk = 0; kk < 16; kk++)
                    sp[kk] = *QML_PTR_CAST(const uint4 *, st_in + sbase + QML_CAST(size_t, ct) * D + kk * 8);
#pragma unroll
                for (int gq = 0; gq < 4; gq++)
                {
                    uint32_t r[32];
#pragma unroll
                    for (int kk = 0; kk < 16; kk++)
                    {
                        const float2 f = __bfloat1622float2(QML_PTR_CAST(const __nv_bfloat162 *, &sp[gq * 4 + kk / 4])[kk % 4]);
                        r[2 * kk] = __float_as_uint(f.x), r[2 * kk + 1] = __float_as_uint(f.y);
                    }
                    TST32(tl + F_S + gq * 32, r);
                }
            }
            asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
            for (int c = 0; c < nch; c++)
            {
                const uint32_t cc = cq + c, s = cc % FS, ps = cc & 1, ob = cc & 1;
                uint8_t * st = fin + s * k_fin_a, * po = fpo + ps * k_fpo;
                const float * EG = QML_PTR_CAST(const float *, st + 49152) + 2 * C, * FD = EG + C;
                mwait(bfull(s), (cc / FS) & 1);
                const float eg = expf(QML_PTR_CAST(const float *, st + 49152)[4 * C + C]);
                // the state: the pool's bf16 values, their fp16 copy, the decayed state the update adds to
#pragma unroll
                for (int gq = 0; gq < 4; gq++)
                {
                    uint32_t r[32], pk[16];
                    TLD32(r, tl + F_S + gq * 32);
#pragma unroll
                    for (int kk = 0; kk < 32; kk += 2)
                    {
                        const float a = __bfloat162float(__float2bfloat16_rn(__uint_as_float(r[kk]))), bb = __bfloat162float(__float2bfloat16_rn(__uint_as_float(r[kk + 1])));
                        pk[kk / 2] = IB ? b2_of(a, bb) : h2_of(fminf(fmaxf(a, -65504.0f), 65504.0f), fminf(fmaxf(bb, -65504.0f), 65504.0f));
                        // IB without st_bf: the sums stay fp32 (FlashInfer's), only the operand copy is rounded
                        const bool raw = IB && !st_bf;
                        r[kk] = __float_as_uint((raw ? __uint_as_float(r[kk]) : a) * eg), r[kk + 1] = __float_as_uint((raw ? __uint_as_float(r[kk + 1]) : bb) * eg);
                    }
                    TST16(tl + F_SA + gq * 16, pk);
                    TST32(tl + F_S + gq * 32, r);
                }
                asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
                asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
                asm volatile("bar.sync 2, 128;" ::: "memory");
                const uint32_t to = F_O + ob * 64;
                if (ct < 32 && sm100_elect())
                {
                    if (cc >= 2)
                        mwait(bar + 12 + ob, ((cc >> 1) - 1) & 1);
                    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
#pragma unroll
                    for (uint32_t kk = 0; kk < 8; kk++)
                        umma_ts(tb + F_D, tb + F_SA + kk * 8, desc_k(st + (kk / 4) * 16384) + 2 * (kk % 4), IB ? idesc_bf(C) : idesc_of(C), kk != 0);
#pragma unroll
                    for (uint32_t kk = 0; kk < 8; kk++)
                        umma_ts(tb + to, tb + F_SA + kk * 8, desc_k(st + 8192 + (kk / 4) * 16384) + 2 * (kk % 4), IB ? idesc_bf(C) : idesc_of(C), kk != 0);
                    mcommit(bar + 9);
                }
                uint32_t ph = (cc * 3) & 1;
                mwait(bar + 9, ph);
                asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
#pragma unroll
                for (int gq = 0; gq < 2; gq++)
                {
                    uint32_t r[32], pa[16];
                    TLD32(r, tl + F_D + gq * 32);
#pragma unroll
                    for (int kk = 0; kk < 32; kk += 2)
                        pa[kk / 2] = h2_of(__uint_as_float(r[kk]), __uint_as_float(r[kk + 1]));
                    TST16(tl + F_X + gq * 16, pa);
                    TLD32(r, tl + to + gq * 32);
#pragma unroll
                    for (int kk = 0; kk < 32; kk++)
                        r[kk] = __float_as_uint(IB ? __uint_as_float(r[kk]) * (EG[gq * 32 + kk] * scale) : __uint_as_float(r[kk]) * EG[gq * 32 + kk]);
                    TST32(tl + to + gq * 32, r);
                }
                asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
                asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
                asm volatile("bar.sync 2, 128;" ::: "memory");
                mwait(bar + 4 + ps, (cc >> 1) & 1);                // the prep tiles of this chunk
                if (ct < 32 && sm100_elect())
                {
                    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
                    uint8_t * Tb = po, * Th = po + 8192;
#pragma unroll
                    for (uint32_t kk = 0; kk < 4; kk++)
                        umma_ss(tb + F_D, desc_mn(st + 32768 + kk * 2048, 8192), desc_k(Tb) + 2 * kk, (IB ? idesc_bf(C) : idesc_of(C)) | (1u << 15), kk != 0);
#pragma unroll
                    for (uint32_t kk = 0; kk < 4; kk++)
                        umma_ts(tb + F_D, tb + F_X + kk * 8, desc_k(Th) + 2 * kk, idesc_of(C), 1);
                    mcommit(bar + 9);
                }
                mwait(bar + 9, ph ^ 1);
                asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
#pragma unroll
                for (int gq = 0; gq < 2; gq++)
                {
                    uint32_t r[32], pa[16], pd[16];
                    TLD32(r, tl + F_D + gq * 32);
#pragma unroll
                    for (int kk = 0; kk < 32; kk += 2)
                    {
                        const float a = __uint_as_float(r[kk]), bb = __uint_as_float(r[kk + 1]);
                        pa[kk / 2] = h2_of(a, bb), pd[kk / 2] = p2_of<IB>(FD[gq * 32 + kk] * a, FD[gq * 32 + kk + 1] * bb);
                    }
                    TST16(tl + F_X + gq * 16, pa);
                    TST16(tl + F_Y + gq * 16, pd);
                }
                asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
                asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
                asm volatile("bar.sync 2, 128;" ::: "memory");
                if (ct < 32 && sm100_elect())
                {
                    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
                    const uint8_t * Pq = po + 16384;
#pragma unroll
                    for (uint32_t kk = 0; kk < 4; kk++)
                        umma_ts(tb + to, tb + F_X + kk * 8, desc_k(Pq) + 2 * kk, idesc_of(C), 1);
#pragma unroll
                    for (uint32_t kk = 0; kk < 4; kk++)
                        umma_ts(tb + F_S, tb + F_Y + kk * 8, desc_mn(st + kk * 2048, 16384), (IB ? idesc_bf(D) : idesc_of(D)) | (1u << 16), 1);
                    mcommit(bar + 9);
                    mcommit(bar + 10 + ob);
                    mcommit(bfree(s));
                    mcommit(bar + 6 + ps);
                }
                mwait(bar + 9, ph);
                asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
            }
            // the state out: 16-byte stores of the row
#pragma unroll
            for (int gq = 0; gq < 4; gq++)
            {
                uint32_t r[32];
                TLD32(r, tl + F_S + gq * 32);
                asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
#pragma unroll
                for (int q4 = 0; q4 < 4; q4++)
                {
                    const uint32_t * u = r + q4 * 8;
                    *QML_PTR_CAST(uint4 *, st_out + sbase + QML_CAST(size_t, ct) * D + gq * 32 + q4 * 8) =
                        make_uint4(b2_of(__uint_as_float(u[0]), __uint_as_float(u[1])), b2_of(__uint_as_float(u[2]), __uint_as_float(u[3])),
                                   b2_of(__uint_as_float(u[4]), __uint_as_float(u[5])), b2_of(__uint_as_float(u[6]), __uint_as_float(u[7])));
                }
            }
        }
        else
        {
            // O warps: the prep epilogue's columns 32 - 63 of chunk c, then O of chunk c - 1 out of its stage
            const int row = tid - 256;
            float * o = out + (t0 * Hv + h) * D;
            for (int c = 0; c <= nch; c++)
            {
                if (c < nch)
                {
                    const uint32_t cc = cq + c, s = cc % FS, ps = cc & 1;
                    uint8_t * st = fin + s * k_fin_a, * po = fpo + ps * k_fpo;
                    const float * G = QML_PTR_CAST(const float *, st + 49152), * B = G + C;
                    mwait(bfull(s), (cc / FS) & 1);
                    if (cc >= 2)
                        mwait(bar + 6 + ps, ((cc >> 1) - 1) & 1);
                    mwait(bar + 8, cc & 1);
                    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
                    fc_epi(tl, row, 1, st + k_fdec, B, po, po + 16384, IB ? scale : 1.f);
                    asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
                    asm volatile("bar.sync 4, 256;" ::: "memory");
                }
                if (c == 0)
                    continue;
                const uint32_t cc = cq + c - 1, ob = cc & 1;
                const int tok = (c - 1) * C, len = min(C, T - tok);
                mwait(bar + 10 + ob, (cc >> 1) & 1);
                asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
                if (IB && len == C)
                {
                    // a whole chunk: O^T rows into the O tile [token][value] once the last store has read it, one TMA store
                    if (!row)
                        asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
                    asm volatile("bar.sync 5, 128;" ::: "memory");
#pragma unroll
                    for (int gq = 0; gq < 2; gq++)
                    {
                        uint32_t r[32];
                        TLD32(r, tl + F_O + ob * 64 + gq * 32);
                        asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
#pragma unroll
                        for (int kk = 0; kk < 32; kk++)
                            fo[(gq * 32 + kk) * D + row] = __uint_as_float(r[kk]);
                    }
                    asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
                    __syncwarp();
                    if (!lane)
                        marrive(bar + 12 + ob);
                    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                    asm volatile("bar.sync 5, 128;" ::: "memory");
                    if (!row)
                    {
                        asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%1, %2}], [%3];" ::"l"(&to), "r"(QML_CAST(int, h * D)),
                                     "r"(QML_CAST(int, t0) + tok), "r"(sa(fo)) : "memory");
                        asm volatile("cp.async.bulk.commit_group;" ::: "memory");
                    }
                    continue;
                }
#pragma unroll
                for (int gq = 0; gq < 2; gq++)
                {
                    uint32_t r[32];
                    TLD32(r, tl + F_O + ob * 64 + gq * 32);
                    asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
#pragma unroll
                    for (int kk = 0; kk < 32; kk++)
                        if (gq * 32 + kk < len)
                            o[QML_CAST(size_t, tok + gq * 32 + kk) * Hv * D + row] = __uint_as_float(r[kk]);
                }
                asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
                __syncwarp();
                if (!lane)
                    marrive(bar + 12 + ob);
            }
        }
        cq += nch;
    }
    if (IB && tid == 256)
        asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
    __syncthreads();
    if (warp == 0)
        asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;" ::"r"(tb), "r"(512));
}

constexpr int k_smem2 = 1024 + 2 * k_rec + 128;   // gdn_k<2>: the two record buffers and their barriers
constexpr int k_smem1 = 1024 + 6 * 8192 + 2 * 16384 + 3 * 8192 + 5 * C * 4;   // gdn_k<1>
constexpr int k_smem = k_smem1;                                                // gdn_k<0>
static_assert(2 * k_smem1 <= 227 * 1024, "two CTAs an SM");

//------------------------------------------------------------
//Func : fc_maps
//gdn_fc_k's tensor map of q, k or v: rows [n][heads x 128] at stride ts values, fp32 (box 64 values x 64 rows) or bf16 (ib:
//box 64 x 64 with the 128-byte swizzle of the tiles), rows past n read as zeros
//  in: m (out); x; ts; heads; n; ib
// out: true when encoded
//------------------------------------------------------------
bool fc_maps(CUtensorMap * m, const float * x, uint64_t ts, uint32_t heads, uint32_t n, uint32_t ib)
{
    typedef CUresult (*encode_fn)(CUtensorMap *, CUtensorMapDataType, cuuint32_t, void *, const cuuint64_t *, const cuuint64_t *, const cuuint32_t *,
                                  const cuuint32_t *, CUtensorMapInterleave, CUtensorMapSwizzle, CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
    static encode_fn f = [] {
        void * fn = nullptr;
        cudaDriverEntryPointQueryResult q;
        return cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &fn, 12000, cudaEnableDefault, &q) == cudaSuccess && q == cudaDriverEntryPointSuccess
                   ? QML_PTR_CAST(encode_fn, fn)
                   : nullptr;
    }();
    const cuuint64_t dims[2] = { QML_CAST(cuuint64_t, heads) * D, n }, strides[1] = { ts * (ib ? 2 : 4) };
    const cuuint32_t box[2] = { 64u, C }, es[2] = { 1, 1 };
    return f && f(m, ib ? CU_TENSOR_MAP_DATA_TYPE_BFLOAT16 : CU_TENSOR_MAP_DATA_TYPE_FLOAT32, 2, QML_CONST_CAST(void *, QML_CAST(const void *, x)), dims, strides, box, es, CU_TENSOR_MAP_INTERLEAVE_NONE,
                  ib ? CU_TENSOR_MAP_SWIZZLE_128B : CU_TENSOR_MAP_SWIZZLE_NONE, CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS;
}

//------------------------------------------------------------
//Func : fc_omap
//gdn_fc_k<1>'s tensor map of the output: rows [n][Hv x 128] fp32, box 128 values x 64 rows (a chunk of a head)
//  in: m (out); out; Hv; n
// out: true when encoded
//------------------------------------------------------------
bool fc_omap(CUtensorMap * m, float * out, uint32_t Hv, uint32_t n)
{
    typedef CUresult (*encode_fn)(CUtensorMap *, CUtensorMapDataType, cuuint32_t, void *, const cuuint64_t *, const cuuint64_t *, const cuuint32_t *,
                                  const cuuint32_t *, CUtensorMapInterleave, CUtensorMapSwizzle, CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
    static encode_fn f = [] {
        void * fn = nullptr;
        cudaDriverEntryPointQueryResult q;
        return cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &fn, 12000, cudaEnableDefault, &q) == cudaSuccess && q == cudaDriverEntryPointSuccess
                   ? QML_PTR_CAST(encode_fn, fn)
                   : nullptr;
    }();
    const cuuint64_t dims[2] = { QML_CAST(cuuint64_t, Hv) * D, n }, strides[1] = { QML_CAST(cuuint64_t, Hv) * D * 4 };
    const cuuint32_t box[2] = { D, C }, es[2] = { 1, 1 };
    return f && f(m, CU_TENSOR_MAP_DATA_TYPE_FLOAT32, 2, out, dims, strides, box, es, CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE,
                  CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS;
}

//------------------------------------------------------------
//Func : run_chunks
//gdn_k over sequences of whole chunks, MAXS a launch: one kernel (gdn_k<0>), or the chunks' records (gdn_k<1>) and then the
//state's chain (gdn_k<2>) where that is shorter: the records take a wave of CTAs per SM count of (chunk, head) pairs, and
//the chain of the longest sequence loses the preparation (B200, 8 value heads, ms a call, one kernel / two launches:
//1 x 448 tokens 0.112 / 0.058, 1 x 1,920 0.430 / 0.159, 1 x 3,776 0.832 / 0.295, 4 x 1,920 0.451 / 0.229; with the records
//read by plain loads 14 x 448 0.120 / 0.147, 32 x 448 0.230 / 0.294; the same values either way)
//  in: p — layer call (state_in read at each sequence's start); seqs, n; st
// out: status
//------------------------------------------------------------
qml_tensor_status_t run_chunks(const qml_tensor_gdn_t * p, const qml_tensor_seq_t * seqs, uint32_t n, cudaStream_t st)
{
    const bool set = qml_tensor_per_device<bool>([&] { return cudaFuncSetAttribute(gdn_k<0>, cudaFuncAttributeMaxDynamicSharedMemorySize, k_smem) == cudaSuccess &&
                            cudaFuncSetAttribute(gdn_k<1>, cudaFuncAttributeMaxDynamicSharedMemorySize, k_smem1) == cudaSuccess &&
                            cudaFuncSetAttribute(gdn_tc_k, cudaFuncAttributeMaxDynamicSharedMemorySize, k_smem2) == cudaSuccess; });
    if (!set)
        return cudaGetLastError(), QML_TENSOR_E_SPACE;
    const bool fc_set = qml_tensor_per_device<bool>([&] { return cudaFuncSetAttribute(gdn_fc_k<0>, cudaFuncAttributeMaxDynamicSharedMemorySize, k_smemf) == cudaSuccess &&
                               cudaFuncSetAttribute(gdn_fc_k<1>, cudaFuncAttributeMaxDynamicSharedMemorySize, k_smemf1) == cudaSuccess; });
    // the records of a launch's chunks: one buffer, grown to the largest launch (the stream's work done before the old one goes)
    // one buffer a device (qml_serve --gpus: each GPU's launches their own)
    static uint8_t * ws_dev[16] = {};
    static size_t ws_bytes_dev[16] = {};
    int ws_d = 0;
    if (cudaGetDevice(&ws_d) != cudaSuccess || ws_d < 0 || ws_d >= 16)
        return QML_TENSOR_E_CUDA;
    uint8_t *& ws = ws_dev[ws_d];
    size_t & ws_bytes = ws_bytes_dev[ws_d];
    static std::mutex ws_mu;
    static const int sms = [] {
        int dv = 0, c = 0;
        return cudaGetDevice(&dv) == cudaSuccess && cudaDeviceGetAttribute(&c, cudaDevAttrMultiProcessorCount, dv) == cudaSuccess ? c : 0;
    }();
    const float scale = 1.0f / sqrtf(QML_CAST(float, D));
    const uint32_t ib = p->in_type == QML_TENSOR_T_BF16 ? 1u : 0u;
    for (uint32_t s0 = 0; s0 < n; s0 += MAXS)
    {
        const uint32_t m = std::min<uint32_t>(MAXS, n - s0);
        seqs_t tab{};
        uint32_t nc = 0, maxc = 0;
        for (uint32_t i = 0; i < m; i++)
        {
            tab.tok[i] = seqs[s0 + i].tok_offset, tab.len[i] = seqs[s0 + i].n_tokens, tab.slot[i] = seqs[s0 + i].slot;
            nc += (seqs[s0 + i].n_tokens + C - 1) / C, maxc = std::max(maxc, (seqs[s0 + i].n_tokens + C - 1) / C);
        }
        // two launches when they cost less (us; B200, 32 value heads): one kernel takes 14.4 a chunk of the longest sequence,
        // times the waves of its CTAs (sequences x heads / SMs; 1.2 times more past one wave: 17 x 448 tokens 450 against 371);
        // the records take 13 a wave of (chunk, head) pairs and the chain from them 2.8 a chunk
        const double wv = std::max(1.0, sms > 0 ? QML_CAST(double, m) * p->Hv / sms : 1.0);
        const double one_us = wv * maxc * 14.4 * (wv > 1.0 ? 1.2 : 1.0), two_us = (sms > 0 ? QML_CAST(double, nc) * p->Hv / sms : 0.0) * 13.0 + wv * maxc * 2.8;
        // 64 (sequence, head) tiles or more: the one persistent kernel of FlashInfer's structure (B200, 32 value heads, ms against
        // the two launches: 2 x 448 0.063 / 0.073, 16 x 448 0.247 / 0.324, 64 x 448 0.852 / 1.201, 4 x 1,920 0.227 / 0.298; one
        // sequence (32 tiles) is slower there: 1 x 3,776 0.328 / 0.283). Its bits differ from the two launches': without batch
        // invariance only (qml_tensor_gdn_t.any_order), where a sequence's values may depend on the pass
        if (fc_set && p->any_order && sms > 0 && (p->fixed_order || m * p->Hv >= 64))
        {
            CUtensorMap tq, tk, tv, to{};
            if (!fc_maps(&tq, p->q, p->q_ts, p->Hk, p->n_all, ib) || !fc_maps(&tk, p->k, p->k_ts, p->Hk, p->n_all, ib) ||
                !fc_maps(&tv, p->v, p->v_ts, p->Hv, p->n_all, ib) || (ib && !fc_omap(&to, p->out, p->Hv, p->n_all)))
                return QML_TENSOR_E_CUDA;
            (ib ? gdn_fc_k<1> : gdn_fc_k<0>)<<<std::min<uint32_t>(QML_CAST(uint32_t, sms), m * p->Hv), NF, ib ? k_smemf1 : k_smemf, st>>>(tq, tk, tv, p->g, p->beta, p->Hk, p->Hv, p->head_map, scale, tab, m,
                                                                                                QML_PTR_CAST(const __nv_bfloat16 *, p->state_in),
                                                                                                QML_PTR_CAST(__nv_bfloat16 *, p->state_out), p->out, to, p->fixed_order);
            continue;
        }
        if (p->fixed_order)
            return QML_TENSOR_E_SPACE;                          // no other kernel gives these bits
        if (sms <= 0 || two_us >= one_us)
        {
            gdn_k<0><<<dim3(m, p->Hv), NT, k_smem, st>>>(p->q, p->k, p->v, p->g, p->beta, p->q_ts, p->k_ts, p->v_ts, p->Hk, p->Hv, p->head_map, scale, tab,
                                                         QML_PTR_CAST(const __nv_bfloat16 *, p->state_in), QML_PTR_CAST(__nv_bfloat16 *, p->state_out), p->out, nullptr, ib);
            continue;
        }
        const size_t need = QML_CAST(size_t, nc) * p->Hv * k_rec;
        uint8_t * w = nullptr;
        {
            std::lock_guard<std::mutex> lk(ws_mu);
            if (need > ws_bytes)
            {
                if (ws && (cudaStreamSynchronize(st) != cudaSuccess || cudaFree(ws) != cudaSuccess))
                    return cudaGetLastError(), QML_TENSOR_E_CUDA;
                ws = nullptr, ws_bytes = 0;
                if (cudaMalloc(&ws, need) != cudaSuccess)
                    return cudaGetLastError(), QML_TENSOR_E_SPACE;
                ws_bytes = need;
            }
            w = ws;
        }
        gdn_k<1><<<dim3(nc, p->Hv), NT, k_smem1, st>>>(p->q, p->k, p->v, p->g, p->beta, p->q_ts, p->k_ts, p->v_ts, p->Hk, p->Hv, p->head_map, scale, tab,
                                                      QML_PTR_CAST(const __nv_bfloat16 *, p->state_in), QML_PTR_CAST(__nv_bfloat16 *, p->state_out), p->out, w, ib);
        gdn_tc_k<<<dim3(m, p->Hv), NT2, k_smem2, st>>>(p->Hv, tab, QML_PTR_CAST(const __nv_bfloat16 *, p->state_in), QML_PTR_CAST(__nv_bfloat16 *, p->state_out), p->out, w);
    }
    return cudaGetLastError() == cudaSuccess ? QML_TENSOR_OK : QML_TENSOR_E_CUDA;
}
}   // namespace

//------------------------------------------------------------
//Func : sm100_gdn_supported
//  in: p — layer call
// out: 1 when sm100_gdn takes it: head dims 128, one decay per head, no value scale, bf16 state pools, 16-byte aligned rows
//------------------------------------------------------------
int sm100_gdn_supported(const qml_tensor_gdn_t * p)
{
    return p && p->Sk == D && p->Sv == D && !p->g_ch && !p->v_scale && p->state_type == QML_TENSOR_T_BF16 && p->Hk && p->Hv % p->Hk == 0 && p->Hk <= p->Hv &&
           p->q_ts % 4 == 0 && p->k_ts % 4 == 0 && p->v_ts % 4 == 0 &&
           (p->in_type == QML_TENSOR_T_F32 || (p->in_type == QML_TENSOR_T_BF16 && p->q_ts % 8 == 0 && p->k_ts % 8 == 0 && p->v_ts % 8 == 0)) &&
           (QML_PTR_CAST(uintptr_t, p->q) | QML_PTR_CAST(uintptr_t, p->k) | QML_PTR_CAST(uintptr_t, p->v) | QML_PTR_CAST(uintptr_t, p->out)) % 16 == 0;
}

//------------------------------------------------------------
//Func : sm100_gdn
//a prefill pass's gated delta net with chunk boundaries at absolute positions (multiples of 64), as qml_tensor_gdn_aligned:
//per sequence the part before the first boundary and the part after the last one token by token (qml_tensor_gdn_recurrent),
//the whole chunks between in gdn_k. state_in is read only where a sequence starts; later parts continue from state_out
//  in: p — layer call (sm100_gdn_supported); seqs, n_seqs — sequences with their first positions; st
// out: status
//------------------------------------------------------------
qml_tensor_status_t sm100_gdn(const qml_tensor_gdn_t * p, const qml_tensor_seq_pos_t * seqs, uint32_t n_seqs, cudaStream_t st)
{
    if (!sm100_gdn_supported(p) || !seqs || !n_seqs)
        return QML_TENSOR_E_ARG;
    std::vector<qml_tensor_seq_t> head, body_first, body_cont, tail_first, tail_cont;
    for (uint32_t i = 0; i < n_seqs; i++)
    {
        const uint64_t p0 = seqs[i].pos0, p1 = p0 + seqs[i].n_tokens;
        // any_order: the tokens past the last boundary stay in the body (gdn_k masks the chunk's missing tokens: no decay, no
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
    qml_tensor_gdn_t first = *p;
    if (p->fixed_order)
        first.any_order = 0;                                    // gdn_recur at any head lengths (gdn_recur_w only where every head has one token)
    if (!head.empty())
        r = qml_tensor_gdn_recurrent(&first, head.data(), QML_CAST(uint32_t, head.size()), st);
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
