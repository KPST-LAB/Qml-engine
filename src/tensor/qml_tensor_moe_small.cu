// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// tensor/qml_tensor_moe_small.cu — the whole expert block of a short pass (tens to hundreds of rows), weight-major
// (tensor/qml_tensor.h, qml_tensor_moe_small_ffn).
//
// In a short pass most experts get a few rows each, so the work is reading every used expert's weights once. ggml's MMQ
// path parallelizes over token tiles and spent 26 ms of a 76-row pass's 45 ms on the expert matmuls (B200, Qwen3-30B-A3B).
// Here the blocks are laid out over the expert weights instead:
//   route_k     per expert, its (token, slot) entries in token order (no read-back to the host)
//   offsets_k   expert row offsets and the slot -> row map
//   gateup_k    block = (64 output columns, expert): the gate and up weight tiles decoded from their GGUF blocks into
//               shared memory as f16, multiplied with all of the expert's rows (f16 tensor cores, f32 sums), SwiGLU
//   down_k      the same for the down weights over the SwiGLU rows
//   wsum_k      sum over the slots of a token in slot order, weighted (fp32)
// Each weight tile is read once per 32 rows of its expert. A row's result depends only on its token and its expert, not on
// the other rows of the pass (each output column is summed by itself, k in a fixed order).

#include "qml/qml_platform.h"
#include "tensor/qml_tensor_launch.cuh"
#include "tensor/qml_tensor.h"
#include "tensor/qml_tensor_decode.cuh"

#include <cuda_fp16.h>
#include <new>

namespace
{
constexpr uint32_t k_tile_n = 64;        // output columns per block (4 warps x 16)
constexpr uint32_t k_tile_k = 256;       // k per step (one K super-block, eight 32-value blocks)
constexpr uint32_t k_tile_r = 32;        // expert rows per pass over the weights (4 n8 tiles)
constexpr uint32_t k_ld = k_tile_k + 8;  // shared row stride in halves (528 bytes: ldmatrix without bank conflicts)
constexpr uint32_t k_raw_row = k_tile_k * 2 + 8;                 // one row's GGUF bytes of a tile (largest: F16 / BF16), from a
                                                                   // 4-byte boundary
constexpr uint32_t k_raw = k_tile_n * k_raw_row;
constexpr uint32_t k_smem = (k_tile_n + k_tile_r) * k_ld * 2 + k_raw;  // one decoded tile, the rows, the raw tile

//------------------------------------------------------------
//Func : route_k
//block e: the entries (t * k_used + j) whose expert is e, in entry order, into lst[e * n_tokens ..]; cnt[e]
//  in: ids, ids_nb1, k_used, n_tokens; lst (out), cnt (out)
// out: none
//------------------------------------------------------------
__global__ void route_k(const int32_t * ids, size_t ids_nb1, uint32_t k_used, uint32_t n_tokens, int32_t * lst, uint32_t * cnt)
{
    __shared__ uint32_t warp_n[32];
    __shared__ uint32_t base;
    const uint32_t e = blockIdx.x, lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nw = blockDim.x >> 5;
    if (threadIdx.x == 0)
        base = 0;
    __syncthreads();
    const uint32_t total = n_tokens * k_used;
    for (uint32_t s0 = 0; s0 < total; s0 += blockDim.x)
    {
        const uint32_t s = s0 + threadIdx.x;
        bool hit = false;
        if (s < total)
        {
            const uint32_t t = s / k_used, j = s % k_used;
            hit = *QML_PTR_CAST(const int32_t *, QML_PTR_CAST(const char *, ids) + QML_CAST(size_t, t) * ids_nb1 + QML_CAST(size_t, j) * 4) == QML_CAST(int32_t, e);
        }
        const uint32_t m = __ballot_sync(0xffffffffu, hit);
        if (lane == 0)
            warp_n[warp] = __popc(m);
        __syncthreads();
        uint32_t before = base;
        for (uint32_t w = 0; w < warp; w++)
            before += warp_n[w];
        if (hit)
            lst[QML_CAST(size_t, e) * n_tokens + before + __popc(m & ((1u << lane) - 1))] = QML_CAST(int32_t, s);
        __syncthreads();
        if (threadIdx.x == 0)
            for (uint32_t w = 0; w < nw; w++)
                base += warp_n[w];
        __syncthreads();
    }
    if (threadIdx.x == 0)
        cnt[e] = base;
}

//------------------------------------------------------------
//Func : offsets_k
//one block: off[e] = rows of the experts before e; row_of[entry] = its row (experts in order, entries in token order)
//  in: lst, cnt, n_expert, n_tokens; off (out), row_of (out)
// out: none
//------------------------------------------------------------
__global__ void offsets_k(const int32_t * lst, const uint32_t * cnt, uint32_t n_expert, uint32_t n_tokens, uint32_t * off, int32_t * row_of)
{
    __shared__ uint32_t s_off[1024];
    if (threadIdx.x == 0)
    {
        uint32_t a = 0;
        for (uint32_t e = 0; e < n_expert; e++)
        {
            s_off[e] = a;
            off[e] = a;
            a += cnt[e];
        }
    }
    __syncthreads();
    for (uint32_t e = 0; e < n_expert; e++)
        for (uint32_t i = threadIdx.x; i < cnt[e]; i += blockDim.x)
            row_of[lst[QML_CAST(size_t, e) * n_tokens + i]] = QML_CAST(int32_t, s_off[e] + i);
}

//------------------------------------------------------------
//Func : ldsm_x4 / ldsm_x2 / mma16816
//ldmatrix of a 16x16 (x4) or two 8x8 (x2) f16 tiles, and one m16n8k16 f16 tensor-core product with f32 sums
//  in: p — this lane's shared address; a, b, c — fragments
// out: fragments
//------------------------------------------------------------
__device__ __forceinline__ void ldsm_x4(const __half * p, uint32_t & r0, uint32_t & r1, uint32_t & r2, uint32_t & r3)
{
    const uint32_t a = QML_CAST(uint32_t, __cvta_generic_to_shared(p));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a));
}

__device__ __forceinline__ void ldsm_x2(const __half * p, uint32_t & r0, uint32_t & r1)
{
    const uint32_t a = QML_CAST(uint32_t, __cvta_generic_to_shared(p));
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(r0), "=r"(r1) : "r"(a));
}

__device__ __forceinline__ void mma16816(float * d, const uint32_t * a, const uint32_t * b)
{
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

//------------------------------------------------------------
//Func : cp_async4 / cp_async_wait
//one 4-byte copy global -> shared without passing through registers (many in flight), and the wait for all of them
//  in: dst — shared address; src — global address (4-byte aligned)
// out: none
//------------------------------------------------------------
__device__ __forceinline__ void cp_async4(void * dst, const void * src)
{
    const uint32_t d = QML_CAST(uint32_t, __cvta_generic_to_shared(dst));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"(d), "l"(src));
}

__device__ __forceinline__ void cp_async_wait()
{
    asm volatile("cp.async.commit_group;\ncp.async.wait_group 0;\n" ::);
}

//------------------------------------------------------------
//Func : load_w
//the weight tile rows [row0, row0 + 64) x k [k0, k0 + kc) decoded into sw (f16, k_ld per row): each row's GGUF bytes are
//copied into raw from the 4-byte boundary below them with cp.async (all copies in flight at once: reading each word into
//a register before storing it ran at ~200 GB/s), then decoded from shared memory
//  in: T; w — expert weights (nb1 bytes per row, a multiple of 4); row0 — first row; k0, kc (multiple of 32)
//  in: raw — shared scratch (k_raw bytes); sw (out)
// out: none
//------------------------------------------------------------
template <int T>
__device__ __forceinline__ void load_w(const uint8_t * w, size_t nb1, uint64_t row0, uint32_t k0, uint32_t kc, uint8_t * raw, __half * sw)
{
    const uint32_t piece = (kc / fmt<T>::bv) * fmt<T>::bb;        // bytes of one row's part of the tile
    const uint8_t * src = w + row0 * nb1 + QML_CAST(size_t, k0 / fmt<T>::bv) * fmt<T>::bb;
    const uint32_t lead = QML_CAST(uint32_t, QML_PTR_CAST(uintptr_t, src) & 3), words = (lead + piece + 3) / 4;
    const uint8_t * base = src - lead;
    for (uint32_t i = threadIdx.x; i < k_tile_n * words; i += blockDim.x)
    {
        const uint32_t r = i / words, c = i - r * words;
        cp_async4(raw + r * k_raw_row + c * 4, base + QML_CAST(size_t, r) * nb1 + QML_CAST(size_t, c) * 4);
    }
    cp_async_wait();
    __syncthreads();
    const uint32_t groups = k_tile_n * (kc / 32);
    for (uint32_t g = threadIdx.x; g < groups; g += blockDim.x)
    {
        const uint32_t r = g / (kc / 32), c = (g % (kc / 32)) * 32;
        const uint8_t * blk = raw + r * k_raw_row + lead + QML_CAST(size_t, c / fmt<T>::bv) * fmt<T>::bb;
        float v[32];
        decode32<T>(blk, c % fmt<T>::bv, v);
        __half2 * d = QML_PTR_CAST(__half2 *, sw + r * k_ld + c);
#pragma unroll
        for (int i = 0; i < 16; i++)
            d[i] = __floats2half2_rn(v[2 * i], v[2 * i + 1]);
    }
}

//------------------------------------------------------------
//Func : load_rows
//rows [r0, r0 + 32) of expert e (fewer: zeros) x k [k0, k0 + kc) into sx as f16; a row is the input of its token
//(gate / up: in + t * in_nb2) or its SwiGLU row (down: h + row * hk)
//  in: src — f32 rows; row_nb — bytes per row; rows — row index of each local row (-1: zero); k0, kc; sx (out)
// out: none
//------------------------------------------------------------
__device__ __forceinline__ void load_rows(const char * src, size_t row_nb, const int64_t * rows, uint32_t k0, uint32_t kc, __half * sx)
{
    // four loads in flight per thread before their stores
    const uint32_t per = kc / 2, total = k_tile_r * per;
    for (uint32_t i0 = threadIdx.x; i0 < total; i0 += 4 * blockDim.x)
    {
        float2 v[4];
#pragma unroll
        for (int u = 0; u < 4; u++)
        {
            const uint32_t i = i0 + u * blockDim.x, r = i / per, c = (i % per) * 2;
            v[u] = i < total && rows[r] >= 0 ? *QML_PTR_CAST(const float2 *, src + QML_CAST(size_t, rows[r]) * row_nb + QML_CAST(size_t, k0 + c) * 4) : make_float2(0.0f, 0.0f);
        }
#pragma unroll
        for (int u = 0; u < 4; u++)
        {
            const uint32_t i = i0 + u * blockDim.x, r = i / per, c = (i % per) * 2;
            if (i < total)
                *QML_PTR_CAST(__half2 *, sx + r * k_ld + c) = __floats2half2_rn(v[u].x, v[u].y);
        }
    }
}

//------------------------------------------------------------
//Func : tile_mma
//acc[nt][4] += W tile (this warp's 16 rows) x rows (4 n8 tiles), over k [0, kc)
//  in: sw, sx — shared tiles; kc; acc (in/out)
// out: none
//------------------------------------------------------------
__device__ __forceinline__ void tile_mma(const __half * sw, const __half * sx, uint32_t kc, float (*acc)[4])
{
    const uint32_t lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    for (uint32_t kk = 0; kk < kc; kk += 16)
    {
        uint32_t a[4];
        ldsm_x4(sw + (warp * 16 + (lane & 15)) * k_ld + kk + (lane >> 4) * 8, a[0], a[1], a[2], a[3]);
#pragma unroll
        for (int nt = 0; nt < 4; nt++)
        {
            uint32_t b[2];
            ldsm_x2(sx + (nt * 8 + (lane & 7)) * k_ld + kk + ((lane >> 3) & 1) * 8, b[0], b[1]);
            mma16816(acc[nt], a, b);
        }
    }
}

//------------------------------------------------------------
//Func : gateup_k
//block (n tile, expert): h[row][n] = silu(gate . x) * (up . x) for the expert's rows, 32 at a time
//  in: TG, TU; gate, up (+ nb1), hidden, width; in, in_nb2; lst, cnt, off, k_used, n_tokens; h (out, width f32 per row)
// out: none
//------------------------------------------------------------
template <int TG, int TU>
__global__ void __launch_bounds__(128) gateup_k(const uint8_t * gate, size_t gnb1, const uint8_t * up, size_t unb1, uint32_t hidden,
                                                uint32_t width, const char * in, size_t in_nb2, const int32_t * lst, const uint32_t * cnt,
                                                const uint32_t * off, uint32_t k_used, uint32_t n_tokens, float * h)
{
    extern __shared__ __align__(16) __half smem[];
    __half * sw = smem, * sx = smem + k_tile_n * k_ld;
    uint8_t * raw = QML_PTR_CAST(uint8_t *, smem + (k_tile_n + k_tile_r) * k_ld);
    __shared__ int64_t rows[k_tile_r];
    const uint32_t e = blockIdx.y, n0 = blockIdx.x * k_tile_n, ne = cnt[e];
    if (!ne)
        return;
    const uint32_t lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const uint64_t wrow0 = QML_CAST(uint64_t, e) * width + n0;
    for (uint32_t r0 = 0; r0 < ne; r0 += k_tile_r)
    {
        if (threadIdx.x < k_tile_r)
            rows[threadIdx.x] = r0 + threadIdx.x < ne ? QML_CAST(int64_t, lst[QML_CAST(size_t, e) * n_tokens + r0 + threadIdx.x] / QML_CAST(int32_t, k_used)) : -1;
        float ag[4][4] = {}, au[4][4] = {};
        for (uint32_t k0 = 0; k0 < hidden; k0 += k_tile_k)
        {
            const uint32_t kc = hidden - k0 < k_tile_k ? hidden - k0 : k_tile_k;
            __syncthreads();
            load_rows(in, in_nb2, rows, k0, kc, sx);
            load_w<TG>(gate, gnb1, wrow0, k0, kc, raw, sw);
            __syncthreads();
            tile_mma(sw, sx, kc, ag);
            __syncthreads();
            load_w<TU>(up, unb1, wrow0, k0, kc, raw, sw);
            __syncthreads();
            tile_mma(sw, sx, kc, au);
        }
        // fragment (row lane / 4 (+8), columns (lane % 4) * 2 (+1)): weight row = output column n, column = expert row
#pragma unroll
        for (int nt = 0; nt < 4; nt++)
#pragma unroll
            for (int q = 0; q < 4; q++)
            {
                const uint32_t n = n0 + warp * 16 + (lane >> 2) + (q >= 2 ? 8 : 0), r = r0 + nt * 8 + (lane & 3) * 2 + (q & 1);
                if (r < ne)
                {
                    const float g = ag[nt][q], u = au[nt][q];
                    h[QML_CAST(size_t, off[e] + r) * width + n] = g / (1.0f + expf(-g)) * u;     // silu(g) * u, as ggml swiglu
                }
            }
        __syncthreads();
    }
}

//------------------------------------------------------------
//Func : down_k
//block (n tile, expert): y[row][n] = down . h[row] for the expert's rows, 32 at a time
//  in: TD; down (+ nb1), width (k), hidden (n); h; cnt, off; y (out, hidden f32 per row)
// out: none
//------------------------------------------------------------
template <int TD>
__global__ void __launch_bounds__(128) down_k(const uint8_t * down, size_t dnb1, uint32_t width, uint32_t hidden, const float * h,
                                              const uint32_t * cnt, const uint32_t * off, float * y)
{
    extern __shared__ __align__(16) __half smem[];
    __half * sw = smem, * sx = smem + k_tile_n * k_ld;
    uint8_t * raw = QML_PTR_CAST(uint8_t *, smem + (k_tile_n + k_tile_r) * k_ld);
    __shared__ int64_t rows[k_tile_r];
    const uint32_t e = blockIdx.y, n0 = blockIdx.x * k_tile_n, ne = cnt[e];
    if (!ne)
        return;
    const uint32_t lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const uint64_t wrow0 = QML_CAST(uint64_t, e) * hidden + n0;
    for (uint32_t r0 = 0; r0 < ne; r0 += k_tile_r)
    {
        if (threadIdx.x < k_tile_r)
            rows[threadIdx.x] = r0 + threadIdx.x < ne ? QML_CAST(int64_t, off[e] + r0 + threadIdx.x) : -1;
        float acc[4][4] = {};
        for (uint32_t k0 = 0; k0 < width; k0 += k_tile_k)
        {
            const uint32_t kc = width - k0 < k_tile_k ? width - k0 : k_tile_k;
            __syncthreads();
            load_rows(QML_PTR_CAST(const char *, h), QML_CAST(size_t, width) * 4, rows, k0, kc, sx);
            load_w<TD>(down, dnb1, wrow0, k0, kc, raw, sw);
            __syncthreads();
            tile_mma(sw, sx, kc, acc);
        }
#pragma unroll
        for (int nt = 0; nt < 4; nt++)
#pragma unroll
            for (int q = 0; q < 4; q++)
            {
                const uint32_t n = n0 + warp * 16 + (lane >> 2) + (q >= 2 ? 8 : 0), r = r0 + nt * 8 + (lane & 3) * 2 + (q & 1);
                if (r < ne)
                    y[QML_CAST(size_t, off[e] + r) * hidden + n] = acc[nt][q];
            }
        __syncthreads();
    }
}

//------------------------------------------------------------
//Func : wcopy_k
//the slot weights copied out first (the sum may share their memory: qml_tensor_moe_ffn_t)
//  in: w (+ strides), k_used, n_tokens; wc (out) — [n_tokens][k_used]
// out: none
//------------------------------------------------------------
__global__ void wcopy_k(const float * w, size_t w_nb1, size_t w_nb2, uint32_t k_used, uint32_t n_tokens, float * wc)
{
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n_tokens * k_used; i += gridDim.x * blockDim.x)
        wc[i] = *QML_PTR_CAST(const float *, QML_PTR_CAST(const char *, w) + QML_CAST(size_t, i % k_used) * w_nb1 + QML_CAST(size_t, i / k_used) * w_nb2);
}

//------------------------------------------------------------
//Func : wsum_k
//block t: sum[t][c] = sum over slots j = 0 .. k_used - 1 in that order of wc[t][j] * y[row_of[t * k_used + j]][c]
//  in: y, row_of, wc, k_used, hidden; sum (out), sum_nb1
// out: none
//------------------------------------------------------------
__global__ void wsum_k(const float * y, const int32_t * row_of, const float * wc, uint32_t k_used, uint32_t hidden, float * sum,
                       size_t sum_nb1)
{
    const uint32_t t = blockIdx.x;
    for (uint32_t c = threadIdx.x; c < hidden; c += blockDim.x)
    {
        float a = 0.0f;
        for (uint32_t j = 0; j < k_used; j++)
            a = __fadd_rn(a, __fmul_rn(wc[t * k_used + j], y[QML_CAST(size_t, row_of[t * k_used + j]) * hidden + c]));
        *QML_PTR_CAST(float *, QML_PTR_CAST(char *, sum) + QML_CAST(size_t, t) * sum_nb1 + QML_CAST(size_t, c) * 4) = a;
    }
}

//------------------------------------------------------------
//Func : supported
//  in: type — QML_TENSOR_T_*
// out: true for a type the decoders here handle
//------------------------------------------------------------
bool supported(int type)
{
    switch (type)
    {
    case QML_TENSOR_T_F16: case QML_TENSOR_T_BF16: case QML_TENSOR_T_Q4_0: case QML_TENSOR_T_Q8_0:
    case QML_TENSOR_T_Q3_K: case QML_TENSOR_T_Q4_K: case QML_TENSOR_T_Q5_K: case QML_TENSOR_T_Q6_K:
        return true;
    default:
        return false;
    }
}
} // namespace

//------------------------------------------------------------
//Type : qml_tensor_moe_small — pass buffers (grown on use)
//------------------------------------------------------------
struct qml_tensor_moe_small
{
    int32_t *  lst = nullptr;      // [n_expert][n_tokens] entries per expert
    uint32_t * cnt = nullptr, * off = nullptr;
    int32_t *  row_of = nullptr;   // [n_tokens * k_used]
    float *    h = nullptr, * y = nullptr, * wc = nullptr;
    size_t     lst_n = 0, cnt_n = 0, off_n = 0, row_n = 0, h_n = 0, y_n = 0, wc_n = 0;
};

namespace
{
//------------------------------------------------------------
//Func : grow
//  in: p (in/out) — device buffer; have (in/out) — its elements; n — elements needed
// out: false when the allocation fails
//------------------------------------------------------------
template <typename X> bool grow(X *& p, size_t & have, size_t n)
{
    if (n <= have)
        return true;
    cudaFree(p);
    p = nullptr;
    have = 0;
    if (cudaMalloc(QML_PTR_CAST(void **, &p), n * sizeof(X)) != cudaSuccess)
    {
        cudaGetLastError();   // an out-of-memory error is not left for the next launch check
        p = nullptr;
        return false;
    }
    have = n;
    return true;
}

//------------------------------------------------------------
//Func : gateup_launch / down_launch
//the kernels for the weight types (shared memory above 48 KiB allowed once per instance)
//  in: f — the block; buffers; st
// out: status
//------------------------------------------------------------
template <int TG, int TU>
qml_tensor_status_t gateup_launch(const qml_tensor_moe_ffn_t * f, const qml_tensor_moe_small * m, cudaStream_t st)
{
    const bool attr = qml_tensor_per_device<bool>([&] { return cudaFuncSetAttribute(gateup_k<TG, TU>, cudaFuncAttributeMaxDynamicSharedMemorySize, QML_CAST(int, k_smem)) == cudaSuccess; });
    if (!attr)
        return QML_TENSOR_E_CUDA;
    gateup_k<TG, TU><<<dim3(f->width / k_tile_n, f->n_expert), 128, k_smem, st>>>(
        QML_PTR_CAST(const uint8_t *, f->gate), f->gate_nb1, QML_PTR_CAST(const uint8_t *, f->up), f->up_nb1, f->hidden, f->width, QML_PTR_CAST(const char *, f->in), f->in_nb2,
        m->lst, m->cnt, m->off, f->k_used, f->n_tokens, m->h);
    return cudaGetLastError() == cudaSuccess ? QML_TENSOR_OK : QML_TENSOR_E_CUDA;
}

template <int TD>
qml_tensor_status_t down_launch(const qml_tensor_moe_ffn_t * f, const qml_tensor_moe_small * m, cudaStream_t st)
{
    const bool attr = qml_tensor_per_device<bool>([&] { return cudaFuncSetAttribute(down_k<TD>, cudaFuncAttributeMaxDynamicSharedMemorySize, QML_CAST(int, k_smem)) == cudaSuccess; });
    if (!attr)
        return QML_TENSOR_E_CUDA;
    down_k<TD><<<dim3(f->hidden / k_tile_n, f->n_expert), 128, k_smem, st>>>(QML_PTR_CAST(const uint8_t *, f->down), f->down_nb1, f->width, f->hidden,
                                                                          m->h, m->cnt, m->off, m->y);
    return cudaGetLastError() == cudaSuccess ? QML_TENSOR_OK : QML_TENSOR_E_CUDA;
}

//------------------------------------------------------------
//Func : by_type
//dispatch of a type pair (gate / up of one type, as GGUF writes them) or of the down type
//  in: f; m; st
// out: status (QML_TENSOR_E_ARG: a type without a decoder here)
//------------------------------------------------------------
qml_tensor_status_t gateup_by_type(const qml_tensor_moe_ffn_t * f, const qml_tensor_moe_small * m, cudaStream_t st)
{
    if (f->gate_type != f->up_type)
        return QML_TENSOR_E_ARG;
    switch (f->gate_type)
    {
    case QML_TENSOR_T_F16: return gateup_launch<QML_TENSOR_T_F16, QML_TENSOR_T_F16>(f, m, st);
    case QML_TENSOR_T_BF16: return gateup_launch<QML_TENSOR_T_BF16, QML_TENSOR_T_BF16>(f, m, st);
    case QML_TENSOR_T_Q4_0: return gateup_launch<QML_TENSOR_T_Q4_0, QML_TENSOR_T_Q4_0>(f, m, st);
    case QML_TENSOR_T_Q8_0: return gateup_launch<QML_TENSOR_T_Q8_0, QML_TENSOR_T_Q8_0>(f, m, st);
    case QML_TENSOR_T_Q3_K: return gateup_launch<QML_TENSOR_T_Q3_K, QML_TENSOR_T_Q3_K>(f, m, st);
    case QML_TENSOR_T_Q4_K: return gateup_launch<QML_TENSOR_T_Q4_K, QML_TENSOR_T_Q4_K>(f, m, st);
    case QML_TENSOR_T_Q5_K: return gateup_launch<QML_TENSOR_T_Q5_K, QML_TENSOR_T_Q5_K>(f, m, st);
    case QML_TENSOR_T_Q6_K: return gateup_launch<QML_TENSOR_T_Q6_K, QML_TENSOR_T_Q6_K>(f, m, st);
    default: return QML_TENSOR_E_ARG;
    }
}

qml_tensor_status_t down_by_type(const qml_tensor_moe_ffn_t * f, const qml_tensor_moe_small * m, cudaStream_t st)
{
    switch (f->down_type)
    {
    case QML_TENSOR_T_F16: return down_launch<QML_TENSOR_T_F16>(f, m, st);
    case QML_TENSOR_T_BF16: return down_launch<QML_TENSOR_T_BF16>(f, m, st);
    case QML_TENSOR_T_Q4_0: return down_launch<QML_TENSOR_T_Q4_0>(f, m, st);
    case QML_TENSOR_T_Q8_0: return down_launch<QML_TENSOR_T_Q8_0>(f, m, st);
    case QML_TENSOR_T_Q3_K: return down_launch<QML_TENSOR_T_Q3_K>(f, m, st);
    case QML_TENSOR_T_Q4_K: return down_launch<QML_TENSOR_T_Q4_K>(f, m, st);
    case QML_TENSOR_T_Q5_K: return down_launch<QML_TENSOR_T_Q5_K>(f, m, st);
    case QML_TENSOR_T_Q6_K: return down_launch<QML_TENSOR_T_Q6_K>(f, m, st);
    default: return QML_TENSOR_E_ARG;
    }
}
} // namespace

//------------------------------------------------------------
//Func : qml_tensor_moe_small_create
//  in: out (out)
// out: status
//------------------------------------------------------------
qml_tensor_status_t qml_tensor_moe_small_create(qml_tensor_moe_small_t ** out)
{
    *out = new (std::nothrow) qml_tensor_moe_small;
    return *out ? QML_TENSOR_OK : QML_TENSOR_E_CUDA;
}

//------------------------------------------------------------
//Func : qml_tensor_moe_small_destroy
//  in: m (NULL is a no-op)
// out: none
//------------------------------------------------------------
void qml_tensor_moe_small_destroy(qml_tensor_moe_small_t * m)
{
    if (!m)
        return;
    cudaFree(m->lst);
    cudaFree(m->cnt);
    cudaFree(m->off);
    cudaFree(m->row_of);
    cudaFree(m->h);
    cudaFree(m->y);
    cudaFree(m->wc);
    delete m;
}

//------------------------------------------------------------
//Func : qml_tensor_moe_small_supported
//  in: gate_type, up_type, down_type — QML_TENSOR_T_*
// out: 1 when the block's weights have decoders here
//------------------------------------------------------------
int qml_tensor_moe_small_supported(int gate_type, int up_type, int down_type)
{
    return gate_type == up_type && supported(gate_type) && supported(down_type) ? 1 : 0;
}

//------------------------------------------------------------
//Func : qml_tensor_moe_small_ffn
//  in: m; f — the block (hidden and width multiples of 64, at most 1024 experts); st
// out: status (QML_TENSOR_E_ARG: types or sizes refused, QML_TENSOR_E_CUDA: allocation or launch)
//------------------------------------------------------------
qml_tensor_status_t qml_tensor_moe_small_ffn(qml_tensor_moe_small_t * m, const qml_tensor_moe_ffn_t * f, cudaStream_t st)
{
    if (!qml_tensor_moe_small_supported(f->gate_type, f->up_type, f->down_type) || f->hidden % k_tile_n || f->width % k_tile_n ||
        f->hidden % 32 || f->width % 32 || f->n_expert > 1024 || !f->n_tokens || !f->k_used)
        return QML_TENSOR_E_ARG;
    const size_t rows = QML_CAST(size_t, f->n_tokens) * f->k_used;
    if (!grow(m->lst, m->lst_n, QML_CAST(size_t, f->n_expert) * f->n_tokens) || !grow(m->cnt, m->cnt_n, f->n_expert) ||
        !grow(m->off, m->off_n, f->n_expert) || !grow(m->row_of, m->row_n, rows) || !grow(m->h, m->h_n, rows * f->width) ||
        !grow(m->y, m->y_n, rows * f->hidden) || !grow(m->wc, m->wc_n, rows))
        return QML_TENSOR_E_SPACE;
    wcopy_k<<<QML_CAST(unsigned, (rows + 255) / 256), 256, 0, st>>>(f->wsum, f->wsum_nb1, f->wsum_nb2, f->k_used, f->n_tokens, m->wc);
    route_k<<<f->n_expert, 256, 0, st>>>(f->ids, f->ids_nb1, f->k_used, f->n_tokens, m->lst, m->cnt);
    offsets_k<<<1, 256, 0, st>>>(m->lst, m->cnt, f->n_expert, f->n_tokens, m->off, m->row_of);
    qml_tensor_status_t r = gateup_by_type(f, m, st);
    if (r == QML_TENSOR_OK)
        r = down_by_type(f, m, st);
    if (r != QML_TENSOR_OK)
        return r;
    wsum_k<<<f->n_tokens, 256, 0, st>>>(m->y, m->row_of, m->wc, f->k_used, f->hidden, f->sum, f->sum_nb1);
    return cudaGetLastError() == cudaSuccess ? QML_TENSOR_OK : QML_TENSOR_E_CUDA;
}
