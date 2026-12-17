// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// device/qml_device_sm100_dense.cu — the B200 module's dense product of a decode step's few token rows (the device
// set's dense entries; arguments as qml_tensor_dense_call_t): bf16 weight, bf16 token rows, fp32 results. The H200 module's
// layout (device/qml_device_sm90_dense.cu, after the reference engine's 32-row GEMM) on tcgen05: a CTA takes 128
// weight rows (the MMA's M, Tensor Memory lanes) and all token rows (16 or 32, the MMA's N), K in steps of 64 through a
// TMA pipeline of k_stages stages (weight box 64 x 128, token box 64 x NT, 128-byte swizzle). Warp 4 the copies (the first
// stages' weight tiles before the wait for the previous kernel: nothing in the step writes the weights), warp 0 lane 0 the
// MMAs, warps 0 - 3 the epilogue (thread = weight row: its NT sums from Tensor Memory into out[token][row]). A weight of few
// row blocks splits K over split CTAs: an adding call with fp32 atomic adds into the output (sums in any order: the decode
// step's batch-invariance-off mode only), a storing call over the CTAs of a cluster, which sum their parts in rank order
// through distributed shared memory (no zeroed output before it: the PDL chain stays whole). A storing call is taken where
// it was faster than the tensor library's GEMM alone (k_store_rows, k_store_tokens). Two storing calls on the same token rows
// run as one launch (sm100_dense_set: the row blocks of the second weight follow the first's; each CTA reads its own weight's
// map and writes its own call's output), so the second product does not run beside the kernels after the first.
#include "qml/qml_platform.h"
#include "tensor/qml_tensor_launch.cuh"
#include "device/sm100/qml_device_sm100.h"
#include "device/common/qml_device_moe.cuh"

#include <cuda.h>
#include <cuda_bf16.h>

namespace
{
constexpr int k_stages = 8;             // dense_k: pipeline stages (8 x (16 KB + NT x 128 bytes))
constexpr uint32_t k_rows = 128;        // dense_k: weight rows a CTA (the MMA's M)
constexpr uint32_t k_ctas = 148;        // dense_split: CTAs a call aims at when the SM count cannot be read (B200: 148 SMs)
constexpr uint32_t k_split_max = 8;     // dense_split: largest split of a storing call (portable cluster size)
constexpr uint32_t k_store_rows = 6144;  // sm100_dense_supported: a storing call of this many weight rows is taken at any token count,
constexpr uint32_t k_store_low = 4096;   //   one of k_store_low rows or more up to k_store_tokens token rows
constexpr uint32_t k_store_tokens = 16;
constexpr uint32_t k_set_rows = 16384;   // sm100_dense_set_supported: most weight rows of the two calls (128 row blocks: one CTA an SM)
constexpr uint32_t k_max_tokens = 32;   // sm100_dense_supported: most token rows (above it the tensor library's GEMM was faster)

//------------------------------------------------------------
//Func : ddesc
//the tcgen05 descriptor of a K-major tile in the 128-byte swizzle layout (rows 128 bytes apart, 8-row atoms 1024 bytes apart)
//  in: p — the tile's first row (1024-byte aligned atom base plus the k offset)
// out: descriptor
//------------------------------------------------------------
__device__ __forceinline__ uint64_t ddesc(const void * p)
{
    return QML_CAST(uint64_t, (sa(p) >> 4) & 0x3FFF) | (1ull << 16) | (64ull << 32) | (1ull << 46) | (2ull << 61);
}

//------------------------------------------------------------
//Func : cluster_sync
//all threads of all CTAs of the cluster: arrive (release) and wait (acquire)
//  in: none
// out: none
//------------------------------------------------------------
__device__ __forceinline__ void cluster_sync()
{
    asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;" ::: "memory");
}

//------------------------------------------------------------
//Func : ld_cluster4
//  in: a — a shared address of this CTA (16-byte aligned); q — a CTA rank in the cluster
// out: the 4 floats at the same address in CTA q's shared memory
//------------------------------------------------------------
__device__ __forceinline__ float4 ld_cluster4(uint32_t a, uint32_t q)
{
    uint32_t r;
    float4 v;
    asm("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(q));
    asm("ld.shared::cluster.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "r"(r));
    return v;
}

//------------------------------------------------------------
//Func : dense_k
//see the file comment. Grid (weight row blocks of 128, split); 160 threads. Split s takes K steps s * per .. (s + 1) * per - 1
//  in: tw — weight (bf16, box 64 x 128); tx — token rows (bf16, box 64 x NT); n, k; n_tokens; split (> 1: atomic adds for
//      QML_TENSOR_MV_ADD, a cluster of split CTAs along y for QML_TENSOR_MV_STORE); op — QML_TENSOR_MV_STORE or ADD; out, out_ld (floats);
//      tw2, n2, out2, out2_ld — a second weight on the same token rows (sm100_dense_set; n a multiple of 128 then): the row
//      blocks from n / 128 on take its rows; n2 0: none
// out: none
//------------------------------------------------------------
template <int NT>
__global__ void __launch_bounds__(160, 1) dense_k(const __grid_constant__ CUtensorMap tw, const __grid_constant__ CUtensorMap tx, uint32_t n, uint32_t k,
                                                 uint32_t n_tokens, uint32_t split, uint32_t op, float * out, size_t out_ld,
                                                 const __grid_constant__ CUtensorMap tw2, uint32_t n2, float * out2, size_t out2_ld)
{
    constexpr uint32_t WB = k_rows * 64 * 2, XB = NT * 64 * 2, SB = WB + XB, TC = NT < 32 ? 32 : NT;
    extern __shared__ uint8_t dsm[];
    uint8_t * base = QML_PTR_CAST(uint8_t *, (QML_PTR_CAST(uintptr_t, dsm) + 1023) & ~QML_CAST(uintptr_t, 1023));
    __shared__ __align__(8) uint64_t full[k_stages], empty[k_stages], done;
    __shared__ uint32_t tbs;
    const bool sec = n2 && blockIdx.x * k_rows >= n;              // this CTA's rows are the second weight's
    const CUtensorMap * const mw = sec ? &tw2 : &tw;
    const int t = QML_CAST(int, threadIdx.x), r0 = QML_CAST(int, blockIdx.x * k_rows - (sec ? n : 0u)), warp = t >> 5;
    if (sec)
        n = n2, out = out2, out_ld = out2_ld;
    const int nk_all = QML_CAST(int, k / 64), per = (nk_all + QML_CAST(int, split) - 1) / QML_CAST(int, split);
    const int k0 = QML_CAST(int, blockIdx.y) * per, nks = max(0, min(per, nk_all - k0));
    if (t == 0)
    {
        for (int s = 0; s < k_stages; s++)
            mbar_init(&full[s], 1), mbar_init(&empty[s], 1);
        mbar_init(&done, 1);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    if (warp == 0)
    {
        asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;" ::"r"(sa(&tbs)), "r"(TC));
        asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;");
    }
    __syncthreads();
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
    const uint32_t tb = tbs;
    if (warp == 4)
    {
        if (t == 128)
        {
            // the first stages' weight tiles before the wait (weights: nothing in the step writes them), then the token tiles
            const int pre = min(nks, k_stages);
            for (int ks = 0; ks < pre; ks++)
            {
                mbar_expect(&full[ks], SB);
                tma2d(base + ks * SB, mw, (k0 + ks) * 64, r0, &full[ks]);
            }
            qml_tensor_griddep_wait();
            for (int ks = 0; ks < pre; ks++)
                tma2d(base + ks * SB + WB, &tx, (k0 + ks) * 64, 0, &full[ks]);
            for (int ks = pre; ks < nks; ks++)
            {
                const int s = ks % k_stages;
                mbar_wait(&empty[s], ((ks / k_stages) - 1) & 1);
                mbar_expect(&full[s], SB);
                tma2d(base + s * SB, mw, (k0 + ks) * 64, r0, &full[s]);
                tma2d(base + s * SB + WB, &tx, (k0 + ks) * 64, 0, &full[s]);
            }
        }
    }
    else
    {
        if (t == 0)
        {
            // bf16 A (weight rows) and B (token rows), fp32 sums, M 128, N NT
            const uint32_t idesc = (1u << 4) | (1u << 7) | (1u << 10) | ((QML_CAST(uint32_t, NT) >> 3) << 17) | ((k_rows >> 4) << 24);
            for (int ks = 0; ks < nks; ks++)
            {
                const int s = ks % k_stages;
                mbar_wait(&full[s], (ks / k_stages) & 1);
                asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
                const uint8_t * a = base + s * SB, * b = a + WB;
#pragma unroll
                for (int kk = 0; kk < 4; kk++)
                    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %4, 0;\ntcgen05.mma.cta_group::1.kind::f16 [%0], %1, %2, %3, p;\n}"
                                 ::"r"(tb), "l"(ddesc(a + 32 * kk)), "l"(ddesc(b + 32 * kk)), "r"(idesc), "r"((ks | kk) != 0 ? 1u : 0u));
                asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];" ::"r"(sa(&empty[s])) : "memory");
            }
            asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];" ::"r"(sa(&done)) : "memory");
        }
        const bool atom = split > 1 && op == QML_TENSOR_MV_ADD, clus = split > 1 && !atom;
        if (!clus)
            qml_tensor_griddep_wait();                               // before the output is read or written
        if (nks > 0)
        {
            mbar_wait(&done, 0);
            asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
        }
        const uint32_t row = QML_CAST(uint32_t, r0 + t), tl = tb + (QML_CAST(uint32_t, warp * 32) << 16);
        float * red = QML_PTR_CAST(float *, base);                   // split > 1: this CTA's sums [token][128 rows] (the stages are done)
#pragma unroll
        for (int c0 = 0; c0 < NT; c0 += 16)
        {
            uint32_t r[16];
            if (nks > 0)
            {
                asm volatile("tcgen05.ld.sync.aligned.32x32b.x16.b32 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, [%16];"
                             : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]), "=r"(r[4]), "=r"(r[5]), "=r"(r[6]), "=r"(r[7]), "=r"(r[8]), "=r"(r[9]),
                               "=r"(r[10]), "=r"(r[11]), "=r"(r[12]), "=r"(r[13]), "=r"(r[14]), "=r"(r[15])
                             : "r"(tl + c0));
                asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
            }
            else
#pragma unroll
                for (int j = 0; j < 16; j++)
                    r[j] = 0;
            float old[16];
#pragma unroll
            for (int j = 0; j < 16; j++)                             // an adding call's old values, all loads issued first
                old[j] = split == 1 && op == QML_TENSOR_MV_ADD && row < n && QML_CAST(uint32_t, c0 + j) < n_tokens
                             ? out[QML_CAST(uint32_t, c0 + j) * out_ld + row] : 0.f;
#pragma unroll
            for (int j = 0; j < 16; j++)
            {
                const uint32_t col = QML_CAST(uint32_t, c0 + j);
                if (col >= n_tokens)
                    break;
                const float v = __uint_as_float(r[j]);
                if (clus)
                    red[col * k_rows + t] = v;
                else if (row < n)
                {
                    if (atom)
                        atomicAdd(out + col * out_ld + row, v);
                    else
                        out[col * out_ld + row] = op == QML_TENSOR_MV_ADD ? __fadd_rn(old[j], v) : v;
                }
            }
        }
    }
    if (split > 1 && op == QML_TENSOR_MV_STORE)
    {
        // the cluster's CTAs (one per K part) sum each output through distributed shared memory, parts in rank order: CTA q
        // takes rows q * rs .. q * rs + rs - 1 of the block for every token
        cluster_sync();
        if (t < QML_CAST(int, k_rows))
        {
            qml_tensor_griddep_wait();                               // before the output is read or written
            const uint32_t q = blockIdx.y, rs = k_rows / split, cnt = rs / 4 * n_tokens;  // 4 rows a thread
            const uint32_t own = sa(base);
            for (uint32_t e = QML_CAST(uint32_t, t); e < cnt; e += k_rows)
            {
                const uint32_t tok = e / (rs / 4), rr = q * rs + e % (rs / 4) * 4, off = (tok * k_rows + rr) * 4;
                float4 v[k_split_max];
#pragma unroll
                for (uint32_t p = 0; p < k_split_max; p++)
                    if (p < split)
                        v[p] = ld_cluster4(own + off, p);
                float4 s = v[0];
#pragma unroll
                for (uint32_t p = 1; p < k_split_max; p++)
                    if (p < split)
                        s.x = __fadd_rn(s.x, v[p].x), s.y = __fadd_rn(s.y, v[p].y), s.z = __fadd_rn(s.z, v[p].z), s.w = __fadd_rn(s.w, v[p].w);
                const float sv[4] = { s.x, s.y, s.z, s.w };
#pragma unroll
                for (int j = 0; j < 4; j++)
                    if (QML_CAST(uint32_t, r0) + rr + j < n)
                        out[tok * out_ld + r0 + rr + j] = sv[j];
            }
        }
        cluster_sync();                                              // the other CTAs' reads of this CTA's sums are done
    }
    asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
    __syncthreads();
    if (warp == 0)
        asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;" ::"r"(tb), "r"(TC));
}

//------------------------------------------------------------
//Func : nt_of
//  in: n_tokens (1 .. k_max_tokens)
// out: dense_k's token tile: 16 or 32 (the MMA's N for M 128 is a multiple of 16)
//------------------------------------------------------------
uint32_t nt_of(uint32_t n_tokens)
{
    return n_tokens <= 16 ? 16u : 32u;
}

//------------------------------------------------------------
//Func : dense_split
//  in: n, k — the weight's rows and values a row; op
// out: CTAs a row block splits K over, doubled while the call stays within one CTA an SM and each split keeps 2 K steps; a
//      storing call's at most k_split_max
//------------------------------------------------------------
uint32_t dense_split(uint32_t n, uint32_t k, uint32_t op)
{
    // one GPU generation a build, every GPU the same: B200 148 SMs, Jetson AGX Thor 20
    static const uint32_t sms = [] {
        int dv = 0, c = 0;
        return cudaGetDevice(&dv) == cudaSuccess && cudaDeviceGetAttribute(&c, cudaDevAttrMultiProcessorCount, dv) == cudaSuccess && c > 0 ? QML_CAST(uint32_t, c) : k_ctas;
    }();
    const uint32_t blocks = (n + k_rows - 1) / k_rows;
    uint32_t split = 1;
    while ((op == QML_TENSOR_MV_ADD || split < k_split_max) && blocks * split * 2 <= sms && (k / 64) / (split * 2) >= 2)
        split *= 2;
    return split;
}

//------------------------------------------------------------
//Func : dense_launch
//dense_k<NT> with its shared memory (set once per instance), a storing call's split CTAs launched as a cluster, with PDL
//  in: grid; tw, tx; c; split; out_ld; st; tw2, c2 — the second weight's map and call (sm100_dense_set), or null
// out: CUDA status
//------------------------------------------------------------
template <int NT>
cudaError_t dense_launch(dim3 grid, const CUtensorMap & tw, const CUtensorMap & tx, const qml_tensor_dense_call_t * c, uint32_t split, size_t out_ld,
                         cudaStream_t st, const CUtensorMap * tw2 = nullptr, const qml_tensor_dense_call_t * c2 = nullptr)
{
    constexpr size_t smem = k_stages * (k_rows * 64 * 2 + NT * 64 * 2) + 1024;
    const cudaError_t set = qml_tensor_per_device<cudaError_t>([&] { return cudaFuncSetAttribute(dense_k<NT>, cudaFuncAttributeMaxDynamicSharedMemorySize, QML_CAST(int, smem)); });
    if (set != cudaSuccess)
        return set;
    cudaLaunchConfig_t lc{};
    lc.gridDim = grid, lc.blockDim = dim3(160), lc.dynamicSmemBytes = smem, lc.stream = st;
    cudaLaunchAttribute a[2];
    a[0].id = cudaLaunchAttributeClusterDimension;
    a[0].val.clusterDim.x = 1, a[0].val.clusterDim.y = c->op == QML_TENSOR_MV_STORE ? split : 1, a[0].val.clusterDim.z = 1;
    a[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    a[1].val.programmaticStreamSerializationAllowed = 1;
    lc.attrs = a, lc.numAttrs = qml_tensor_pdl_on() ? 2 : 1;
    return cudaLaunchKernelEx(&lc, dense_k<NT>, tw, tx, c->n, c->k, c->n_tokens, split, c->op, c->out, out_ld, tw2 ? *tw2 : tw, c2 ? c2->n : 0u,
                              c2 ? c2->out : nullptr, c2 ? c2->out_nb1 / 4 : QML_CAST(size_t, 0));
}

//------------------------------------------------------------
//Func : dense_form
//  in: c — a call
// out: true when dense_k can read and write it: bf16 weight of packed rows (16-byte aligned), bf16 token rows (1 .. k_max_tokens,
//      rows 16-byte aligned), k a multiple of 64, fp32 results, op ADD or STORE
//------------------------------------------------------------
bool dense_form(const qml_tensor_dense_call_t * c)
{
    return c && c->w && c->in && c->out && c->w_type == QML_TENSOR_T_BF16 && c->in_type == QML_TENSOR_T_BF16 && c->out_type == QML_TENSOR_T_F32 &&
           (c->op == QML_TENSOR_MV_ADD || c->op == QML_TENSOR_MV_STORE) && c->n && c->k && c->k % 64 == 0 && c->n_tokens >= 1 &&
           c->n_tokens <= k_max_tokens && c->w_nb1 == QML_CAST(size_t, c->k) * 2 && QML_PTR_CAST(uintptr_t, c->w) % 16 == 0 &&
           QML_PTR_CAST(uintptr_t, c->in) % 16 == 0 && c->in_nb1 % 16 == 0 && c->in_nb1 >= QML_CAST(size_t, c->k) * 2 && c->out_nb1 % 4 == 0 &&
           c->out_nb1 / 4 >= c->n;
}
}   // namespace

//------------------------------------------------------------
//Func : sm100_dense_supported
//  in: c — the call
// out: 1 when dense_k takes it: bf16 weight of packed rows (16-byte aligned), bf16 token rows (1 .. k_max_tokens, rows 16-byte aligned),
//      k a multiple of 64, fp32 results, op ADD, or STORE of k_store_rows weight rows or more, or of k_store_low rows or more and up
//      to k_store_tokens token rows; 0 otherwise
//------------------------------------------------------------
extern "C" int sm100_dense_supported(const qml_tensor_dense_call_t * c)
{
    return dense_form(c) && (c->op == QML_TENSOR_MV_ADD || c->n >= k_store_rows || (c->n >= k_store_low && c->n_tokens <= k_store_tokens)) ? 1 : 0;
}

//------------------------------------------------------------
//Func : sm100_dense_set_supported
//  in: c, n — calls
// out: 1 when one dense_k launch takes them: one call sm100_dense_supported takes, or two storing calls on the same token rows
//      (more than k_store_tokens: up to there the two calls apart were as fast, B200 Qwen4 at 1 / 8 / 16 rows), the first of
//      a multiple of 128 weight rows that sm100_dense_supported takes, the second in dense_k's form with the same k, both
//      within k_set_rows weight rows; 0 otherwise
//------------------------------------------------------------
extern "C" int sm100_dense_set_supported(const qml_tensor_dense_call_t * c, uint32_t n)
{
    if (!c || n == 0 || n > 2 || !sm100_dense_supported(&c[0]))
        return 0;
    if (n == 1)
        return 1;
    return dense_form(&c[1]) && c[0].op == QML_TENSOR_MV_STORE && c[1].op == QML_TENSOR_MV_STORE && c[0].n % k_rows == 0 && c[1].in == c[0].in &&
                   c[1].in_nb1 == c[0].in_nb1 && c[1].k == c[0].k && c[1].n_tokens == c[0].n_tokens && c[0].n_tokens > k_store_tokens &&
                   c[0].n + c[1].n <= k_set_rows
               ? 1
               : 0;
}

//------------------------------------------------------------
//Func : sm100_dense
//the call on dense_k (sm100_dense_supported): the two tensor maps, the split
//  in: c; st
// out: status (QML_TENSOR_E_ARG: not supported or a map refused; QML_TENSOR_E_CUDA)
//------------------------------------------------------------
extern "C" qml_tensor_status_t sm100_dense(const qml_tensor_dense_call_t * c, cudaStream_t st)
{
    if (!sm100_dense_supported(c))
        return QML_TENSOR_E_ARG;
    const uint32_t nt = nt_of(c->n_tokens), split = dense_split(c->n, c->k, c->op);
    CUtensorMap tw, tx;
    if (!encode(&tw, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, QML_CONST_CAST(void *, c->w), c->k, c->n, c->w_nb1, 64, k_rows, true) ||
        !encode(&tx, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, QML_CONST_CAST(void *, c->in), c->k, c->n_tokens, c->in_nb1, 64, nt, true))
        return QML_TENSOR_E_ARG;
    const size_t out_ld = c->out_nb1 / 4;
    const dim3 grid((c->n + k_rows - 1) / k_rows, split);
    const cudaError_t e = nt == 16 ? dense_launch<16>(grid, tw, tx, c, split, out_ld, st) : dense_launch<32>(grid, tw, tx, c, split, out_ld, st);
    return e == cudaSuccess ? QML_TENSOR_OK : QML_TENSOR_E_CUDA;
}

//------------------------------------------------------------
//Func : sm100_dense_set
//the calls in one dense_k launch (sm100_dense_set_supported): the second weight's row blocks after the first's, K split as one
//call of both weights' rows (B200 Qwen4-35B-A3B, 32 rows: a recurrent layer's Q | K | V 8,192 x 2,048 and output gate
//4,096 x 2,048; the layer's part before the expert block 75.5 -> 70.9 us, decode at 32 concurrent 3,854 -> 3,913 tok/s)
//  in: c, n; st
// out: status (QML_TENSOR_E_ARG: not supported or a map refused; QML_TENSOR_E_CUDA)
//------------------------------------------------------------
extern "C" qml_tensor_status_t sm100_dense_set(const qml_tensor_dense_call_t * c, uint32_t n, cudaStream_t st)
{
    if (!sm100_dense_set_supported(c, n))
        return QML_TENSOR_E_ARG;
    if (n == 1)
        return sm100_dense(c, st);
    const uint32_t nt = nt_of(c->n_tokens), rows = c[0].n + c[1].n, split = dense_split(rows, c->k, c->op);
    CUtensorMap tw, tw2, tx;
    if (!encode(&tw, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, QML_CONST_CAST(void *, c[0].w), c->k, c[0].n, c[0].w_nb1, 64, k_rows, true) ||
        !encode(&tw2, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, QML_CONST_CAST(void *, c[1].w), c->k, c[1].n, c[1].w_nb1, 64, k_rows, true) ||
        !encode(&tx, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, QML_CONST_CAST(void *, c->in), c->k, c->n_tokens, c->in_nb1, 64, nt, true))
        return QML_TENSOR_E_ARG;
    const dim3 grid(c[0].n / k_rows + (c[1].n + k_rows - 1) / k_rows, split);
    const cudaError_t e = nt == 16 ? dense_launch<16>(grid, tw, tx, c, split, c->out_nb1 / 4, st, &tw2, &c[1])
                                   : dense_launch<32>(grid, tw, tx, c, split, c->out_nb1 / 4, st, &tw2, &c[1]);
    return e == cudaSuccess ? QML_TENSOR_OK : QML_TENSOR_E_CUDA;
}
