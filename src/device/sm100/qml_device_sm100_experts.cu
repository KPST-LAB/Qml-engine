// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// device/qml_device_sm100_experts.cu — the B200 module's expert products of a decode step with BF16 experts (the device set's
// moe_products entry, called by qml_tensor_moe_mma_ffn between its sorting and its weighted sum): gate and up of every chunk of
// gathered rows, SwiGLU, bf16; then down, fp32. Both on tcgen05 with the operands in shared memory.
//   item     128 weight rows (64 gate rows and the same 64 up rows, or 128 down rows) times a chunk of NP token rows of one expert:
//            one MMA shape (M 128, N NP), and items small enough that the last ones end together on 148 SMs
//   blocks   one a SM for the whole launch; the next item comes from a counter in global memory (atomicAdd), so a block that starts
//            late (its SM still held by a kernel of the other stream) finds less to do. An item's values do not depend on its block
//   stages   K in steps of 128 values, 32 KB of weights each: a down step is one 3-D TMA load ({64 values, 128 rows, 2 halves} of the
//            weights as they are stored), a gate and up step four of 8 KB
//   warps    0 - 3 the outputs, 4 the items and the weight loads, 5 the MMAs (elect.sync), 6 the token rows (gate and up: cp.async
//            through tok, no row copied per entry; down: TMA from the activations). Two accumulators: the loads and MMAs of the next item
//            run beside the outputs of the last
//   waits    gate and up after the sorting kernel; down loads weights at once (the chunk table was complete before gate and up began)
//            and only its token rows wait
// The outputs have the bits of the tensor library's mma_k (test_tensor), for any chunk width: every value is the sum over K in the
// same steps of 16.
// B200, Qwen4-35B-A3B's shape, sorting to weighted sum, us (mma_k -> this): 1 token 36.8 -> 34.0, 32 tokens choosing from 128
// experts 137.5 -> 130.9, 64 tokens from 256 experts 225.4 -> 218.7.
#include "qml/qml_platform.h"
#include "tensor/qml_tensor_launch.cuh"
#include "device/sm100/qml_device_sm100.h"
#include "device/common/qml_device_moe.cuh"

#include <cuda.h>
#include <cuda_bf16.h>

namespace
{
constexpr int k_step = 128;            // K values a stage
constexpr int k_step_bytes = 32768;    // weight bytes a stage (128 rows)
constexpr int k_rows = 128;            // weight rows of an MMA
constexpr int k_gu_rows = k_rows / 2;  // rows of gate, and of up, of an item
constexpr uint32_t k_min_K = 3 * k_step;    // from three stages an item on, the loads are never four items ahead of the outputs (work, go)
template <bool GU> constexpr int k_stages = GU ? 4 : 5;     // 3 .. 5 stages each: within 3 % of these
template <int NP> constexpr int k_half_bytes = (NP * 128 + 1023) / 1024 * 1024;     // 64 values of a chunk's rows, a tile of the swizzle's atoms
template <bool GU, int NP> constexpr int k_smem = k_stages<GU> * (k_step_bytes + 2 * k_half_bytes<NP>) + 1024;

//------------------------------------------------------------
//Func : tma3
//a 3-D TMA load into shared memory
//  in: dst; m — tensor map; c0, c1, c2 — coordinates; b — the barrier its bytes complete
// out: none
//------------------------------------------------------------
__device__ __forceinline__ void tma3(void * dst, const CUtensorMap * m, int c0, int c1, int c2, uint64_t * b)
{
    asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3, %4}], [%5];"
                 ::"r"(sa(dst)), "l"(m), "r"(c0), "r"(c1), "r"(c2), "r"(sa(b)) : "memory");
}

//------------------------------------------------------------
//Func : kdesc
//the tcgen05 descriptor of a K-major tile in the 128-byte swizzle layout (rows 128 bytes apart, 8-row atoms 1024 bytes apart)
//  in: p — the tile's first row (1024-byte aligned)
// out: descriptor (its low bits: the address / 16)
//------------------------------------------------------------
__device__ __forceinline__ uint64_t kdesc(const void * p)
{
    return QML_CAST(uint64_t, (sa(p) >> 4) & 0x3FFF) | (1ull << 16) | (64ull << 32) | (1ull << 46) | (2ull << 61);
}

//------------------------------------------------------------
//Func : commit
//the barrier arrives once the MMAs issued so far are done
//  in: b
// out: none
//------------------------------------------------------------
__device__ __forceinline__ void commit(uint64_t * b)
{
    asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];" ::"r"(sa(b)) : "memory");
}

//------------------------------------------------------------
//Func : experts_k
//see the file comment
//  in: tw0, tw1 — gate and up (down: tw0) as {64 values, rows, K / 64}; tx — down: the activations in the same form; chunks; meta — chunks
//      in use; next — the launch's item counter (0 at its start); rows_e — weight rows per expert; K; xb — gate and up: the tokens' rows
//      [tokens][K]; tok — the token of a gathered row
// out: act (gate and up) [rows][rows_e] bf16; y (down) [rows][rows_e]
//------------------------------------------------------------
template <bool GU, int NP>
__global__ void __launch_bounds__(224, 1) experts_k(const __grid_constant__ CUtensorMap tw0, const __grid_constant__ CUtensorMap tw1,
                                                    const __grid_constant__ CUtensorMap tx, const chunk_t * chunks, const int * meta, int * next, int rows_e, int K,
                                                    const __nv_bfloat16 * xb, const int * tok, __nv_bfloat16 * act, float * y)
{
    constexpr int ST = k_stages<GU>, HP = k_half_bytes<NP>, SB = k_step_bytes + 2 * HP, IR = GU ? k_gu_rows : k_rows;
    constexpr uint32_t TC = 2 * NP < 32 ? 32 : 2 * NP;               // Tensor Memory columns: a power of two from 32
    extern __shared__ uint8_t dsm[];
    uint8_t * base = QML_PTR_CAST(uint8_t *, (QML_PTR_CAST(uintptr_t, dsm) + 1023) & ~QML_CAST(uintptr_t, 1023));
    // a stage's weights loaded, its token rows loaded, its MMAs done; an accumulator's sums done, read; an item known (work)
    __shared__ __align__(8) uint64_t wfull[ST], xfull[ST], empty[ST], done[2], freed[2], go[4];
    __shared__ uint32_t tbase;
    __shared__ int work[4];                                          // items by turn: at most 3 are under way
    __shared__ float us[2][GU ? k_gu_rows : 1][GU ? NP : 1];         // up's sums on their way to the gate warps
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, nk = K / k_step, tiles = rows_e / IR;
    if (threadIdx.x == 0)
    {
        for (int s = 0; s < ST; s++)
            mbar_init(&wfull[s], 1), mbar_init(&xfull[s], GU ? 32 : 1), mbar_init(&empty[s], 1);
        for (int a = 0; a < 2; a++)
            mbar_init(&done[a], 1), mbar_init(&freed[a], 4);
        for (int i = 0; i < 4; i++)
            mbar_init(&go[i], 1);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    if (warp == 0)
    {
        asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;" ::"r"(sa(&tbase)), "r"(TC));
        asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;");
    }
    __syncthreads();
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
    const uint32_t tb = tbase;
    if (GU)
        qml_tensor_griddep_wait();
    if (warp == 4)
    {
        if (lane == 0)
        {
            const int items = *QML_CAST(volatile const int *, meta) * tiles;
            int item = atomicAdd(next, 1), s = 0, turn = 0;
            for (int it = 0;; it++)
            {
                work[it & 3] = item < items ? item : -1;
                mbar_arrive(&go[it & 3]);
                if (item >= items)
                    break;
                const int after = atomicAdd(next, 1);                // on its way during this item's loads
                const int r0 = chunks[item / tiles].e * rows_e + item % tiles * IR;
                for (int ks = 0; ks < nk; ks++)
                {
                    if (turn)
                        mbar_wait(&empty[s], (turn - 1) & 1);
                    uint8_t * st = base + s * SB;
                    mbar_expect(&wfull[s], k_step_bytes);
                    if (GU)
                    {
#pragma unroll
                        for (int h = 0; h < 2; h++)
                        {
                            tma3(st + h * 16384, &tw0, 0, r0, ks * 2 + h, &wfull[s]);
                            tma3(st + h * 16384 + 8192, &tw1, 0, r0, ks * 2 + h, &wfull[s]);
                        }
                    }
                    else
                        tma3(st, &tw0, 0, r0, ks * 2, &wfull[s]);
                    if (++s == ST)
                        s = 0, turn++;
                }
                item = after;
            }
        }
    }
    else if (warp == 5)
    {
        // bf16 operands, fp32 sums, M 128, N NP; the lanes run the loop together and elect.sync names the one that issues
        const uint32_t idesc = (1u << 4) | (1u << 7) | (1u << 10) | (QML_CAST(uint32_t, NP >> 3) << 17) | (QML_CAST(uint32_t, k_rows >> 4) << 24);
        int s = 0, turn = 0;
        for (int it = 0;; it++)
        {
            mbar_wait(&go[it & 3], (it >> 2) & 1);
            // the end's signal waits as an item does: sent while an output warp has not yet seen this accumulator's last one, the barrier
            // would be a phase ahead of that warp, which then waits for good
            if (it >= 2)
                mbar_wait(&freed[it & 1], ((it >> 1) - 1) & 1);
            if (work[it & 3] < 0)
            {
                if (sm100_elect())
                    mbar_arrive(&done[it & 1]);
                break;
            }
            const uint32_t ta = tb + (it & 1) * NP;
            for (int ks = 0; ks < nk; ks++)
            {
                mbar_wait(&wfull[s], turn & 1);
                mbar_wait(&xfull[s], turn & 1);
                if (sm100_elect())
                {
                    if (GU)
                        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");       // the token rows came by cp.async
                    const uint64_t a = kdesc(base + s * SB), x = kdesc(base + s * SB + k_step_bytes);
#pragma unroll
                    for (int k = 0; k < k_step / 16; k++)
                        asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %4, 0;\ntcgen05.mma.cta_group::1.kind::f16 [%0], %1, %2, %3, p;\n}"
                                     ::"r"(ta), "l"(a + (k >> 2) * (16384 / 16) + (k & 3) * 2), "l"(x + (k >> 2) * (HP / 16) + (k & 3) * 2), "r"(idesc),
                                       "r"((ks | k) != 0 ? 1u : 0u));
                    commit(&empty[s]);
                    if (ks == nk - 1)
                        commit(&done[it & 1]);
                }
                if (++s == ST)
                    s = 0, turn++;
            }
        }
    }
    else if (warp == 6)
    {
        if (!GU)
            qml_tensor_griddep_wait();                               // the activations are complete
        int s = 0, turn = 0;
        for (int it = 0;; it++)
        {
            mbar_wait(&go[it & 3], (it >> 2) & 1);
            const int item = work[it & 3];
            if (item < 0)
                break;
            const chunk_t ck = chunks[item / tiles];
            // gate and up: the lane's 16-byte piece of the rows rt, rt + 4, ..; a padding row takes the chunk's first row (not stored)
            const int cc = lane & 7, rt = lane >> 3;
            const uint8_t * from[NP / 4];
            if (GU)
#pragma unroll
                for (int n = 0; n < NP / 4; n++)
                {
                    const int r = rt + n * 4;
                    from[n] = QML_PTR_CAST(const uint8_t *, xb + QML_CAST(size_t, tok[ck.p0 + (r < ck.n ? r : 0)]) * K) + cc * 16;
                }
            for (int ks = 0; ks < nk; ks++)
            {
                if (turn)
                    mbar_wait(&empty[s], (turn - 1) & 1);
                uint8_t * sx = base + s * SB + k_step_bytes;
                if (GU)
                {
#pragma unroll
                    for (int h = 0; h < 2; h++)
#pragma unroll
                        for (int n = 0; n < NP / 4; n++)
                        {
                            const int r = rt + n * 4;
                            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(sa(sx + h * HP + r * 128 + ((cc ^ (r & 7)) << 4))),
                                         "l"(from[n] + (ks * 2 + h) * 128) : "memory");
                        }
                    asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" ::"r"(sa(&xfull[s])) : "memory");
                }
                else if (lane == 0)
                {
                    mbar_expect(&xfull[s], 2 * NP * 128);
#pragma unroll
                    for (int h = 0; h < 2; h++)
                        tma3(sx + h * HP, &tx, 0, ck.p0, ks * 2 + h, &xfull[s]);
                }
                if (++s == ST)
                    s = 0, turn++;
            }
        }
    }
    else
    {
        const int row = warp * 32 + lane;
        for (int it = 0;; it++)
        {
            mbar_wait(&done[it & 1], (it >> 1) & 1);
            const int item = work[it & 3];
            if (item < 0)
                break;
            asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
            const chunk_t ck = chunks[item / tiles];
            const int r0 = item % tiles * IR;
            const uint32_t ta = tb + (it & 1) * NP + (QML_CAST(uint32_t, warp * 32) << 16);
            uint32_t v[NP];
#pragma unroll
            for (int c = 0; c < NP; c += 8)
                asm volatile("tcgen05.ld.sync.aligned.32x32b.x8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
                             : "=r"(v[c]), "=r"(v[c + 1]), "=r"(v[c + 2]), "=r"(v[c + 3]), "=r"(v[c + 4]), "=r"(v[c + 5]), "=r"(v[c + 6]), "=r"(v[c + 7]) : "r"(ta + c));
            asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
            asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
            if (lane == 0)
                mbar_arrive(&freed[it & 1]);
            if (GU)
            {
                // up's rows are warps 2 and 3's: through shared memory to the threads of the same gate rows
                if (warp >= 2)
#pragma unroll
                    for (int c = 0; c < NP; c++)
                        us[it & 1][row - k_gu_rows][c] = __uint_as_float(v[c]);
                asm volatile("bar.sync 1, 128;" ::: "memory");
                if (warp < 2)
#pragma unroll
                    for (int c = 0; c < NP; c++)
                        if (c < ck.n)
                        {
                            const float g = __uint_as_float(v[c]);
                            act[QML_CAST(size_t, ck.p0 + c) * rows_e + r0 + row] =
                                __float2bfloat16_rn(__fmul_rn(__fdiv_rn(g, __fadd_rn(1.0f, expf(-g))), us[it & 1][row][c]));     // as mma_k
                        }
            }
            else
#pragma unroll
                for (int c = 0; c < NP; c++)
                    if (c < ck.n)
                        y[QML_CAST(size_t, ck.p0 + c) * rows_e + r0 + row] = __uint_as_float(v[c]);
        }
    }
    __syncthreads();
    if (warp == 0)
        asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;" ::"r"(tb), "r"(TC));
}

//------------------------------------------------------------
//Func : map3
//a tensor map {64 values, rows, halves} of a bf16 matrix: box 64 x br x bh, 128-byte swizzle
//  in: p; rows; nb1 — row bytes; K; br, bh — box rows and 64-value pieces
// out: m; true when encoded
//------------------------------------------------------------
bool map3(CUtensorMap * m, const void * p, size_t rows, size_t nb1, int K, int br, int bh)
{
    static encode_fn f = [] {
        void * fn = nullptr;
        cudaDriverEntryPointQueryResult q;
        return cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &fn, 12000, cudaEnableDefault, &q) == cudaSuccess && q == cudaDriverEntryPointSuccess
                   ? QML_PTR_CAST(encode_fn, fn)
                   : nullptr;
    }();
    if (!f)
        return false;
    const cuuint64_t dims[3] = { 64, rows, QML_CAST(cuuint64_t, K / 64) }, strides[2] = { nb1, 128 };
    const cuuint32_t box[3] = { 64, QML_CAST(cuuint32_t, br), QML_CAST(cuuint32_t, bh) }, es[3] = { 1, 1, 1 };
    return f(m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3, QML_CONST_CAST(void *, p), dims, strides, box, es, CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
             CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS;
}

//------------------------------------------------------------
//Func : launch
//one experts_k launch, a block for every SM
//  in: GU, NP; p; st
// out: status
//------------------------------------------------------------
template <bool GU, int NP> qml_tensor_status_t launch(const qml_tensor_moe_products_t * p, cudaStream_t st)
{
    const int sms = qml_tensor_per_device<int>([] {
        int dev = 0, n = 0;
        return cudaFuncSetAttribute(experts_k<GU, NP>, cudaFuncAttributeMaxDynamicSharedMemorySize, k_smem<GU, NP>) == cudaSuccess && cudaGetDevice(&dev) == cudaSuccess &&
                       cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess
                   ? n
                   : 0;
    });
    if (sms <= 0)
        return QML_TENSOR_E_SPACE;
    const int rows_e = QML_CAST(int, GU ? p->width : p->hidden), K = QML_CAST(int, GU ? p->hidden : p->width);
    const size_t rows = QML_CAST(size_t, p->n_expert) * rows_e, nb1 = GU ? p->gate_nb1 : p->down_nb1;
    CUtensorMap w0, w1, x;
    if (!map3(&w0, GU ? p->gate : p->down, rows, nb1, K, GU ? k_gu_rows : k_rows, GU ? 1 : 2) || !map3(&w1, GU ? p->up : p->down, rows, nb1, K, k_gu_rows, 1) ||
        !map3(&x, p->act, p->rows_cap, QML_CAST(size_t, p->width) * 2, QML_CAST(int, p->width), NP, 1))
        return QML_TENSOR_E_CUDA;
    qml_tensor_launch(experts_k<GU, NP>, dim3(QML_CAST(unsigned, sms)), dim3(224), k_smem<GU, NP>, st, w0, w1, x, QML_CAST(const chunk_t *, p->chunks), QML_CAST(const int *, p->meta),
                      p->meta + (GU ? 2 : 3), rows_e, K, QML_CAST(const __nv_bfloat16 *, p->xb), p->tok, QML_CAST(__nv_bfloat16 *, p->act), p->y);
    return cudaGetLastError() == cudaSuccess ? QML_TENSOR_OK : QML_TENSOR_E_CUDA;
}
}   // namespace

//------------------------------------------------------------
//Func : sm100_moe_products
//gate and up, then down, of a decode step's sorted expert rows
//  in: p; st
// out: status (QML_TENSOR_E_ARG: sizes not taken, nothing launched)
//------------------------------------------------------------
qml_tensor_status_t sm100_moe_products(const qml_tensor_moe_products_t * p, cudaStream_t st)
{
    if (!p || (p->np != 8 && p->np != 16) || !p->hidden || !p->width || p->hidden % k_rows || p->width % k_rows || p->hidden < k_min_K || p->width < k_min_K)
        return QML_TENSOR_E_ARG;
    const qml_tensor_status_t r = p->np == 8 ? launch<true, 8>(p, st) : launch<true, 16>(p, st);
    return r != QML_TENSOR_OK ? r : p->np == 8 ? launch<false, 8>(p, st) : launch<false, 16>(p, st);
}
