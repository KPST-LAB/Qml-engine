// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// device/qml_device_sm100_i8.cu — the B200 module's grouped int8 expert matmuls of prefill passes (device/qml_device.h
// qml_device_i8_group_t): out[j][n] = sum over K of W_e[n][k] x[j][k], W in MXFP4 blocks (their doubled E2M1 values are int8
// codes), x from qml_tensor_quant_rows (32 int8 values and an fp32 scale). sm_100a only.
//   i8g_k  CTA = (128 weight rows, one group: a used expert's chunk of at most 64 input rows), 288 threads, two an SM. A K
//          step is 256 values: thread 256 loads the weight rows' bytes and the input rows (int8 in the 128-byte swizzle, their
//          scales) by TMA, two steps in flight. Warp w of 0 .. 7 takes weight rows 16 w .. 16 w + 15 and every input row, in
//          tiles of eight, only as many tiles as the group has rows. Per 32-value group a thread reads the one word of codes of
//          its two rows that holds its fragment of A (the two nibbles of a code byte are values v and v + 16: the fragment's
//          two halves) and their scales, straight into registers; a tile's mma.sync m16n8k32 s32 += s8 x s8 starts from the
//          bits of 1.5 * 2^23, so its sum read as fp32 less that value is float(sum), added as acc = fma(a dx, float(sum), acc).
//          B200, 10,240 input rows over 512 experts of 7,168 x 1,536 / 1,536 x 7,168: 1.96 / 2.09 ms (with the codes decoded
//          into shared memory first 3.5 / 3.0; more steps in flight or more CTAs an SM no faster).
// Every output value's sum runs over K in order: the same bits for any grouping of the rows.

#include "qml/qml_platform.h"
#include "tensor/qml_tensor_launch.cuh"
#include "device/sm100/qml_device_sm100.h"
#include "device/common/qml_device_moe.cuh"
#include "tensor/qml_tensor_decode.cuh"

namespace
{
constexpr int k_wm = 128;                 // weight rows of a CTA
constexpr uint32_t k_sb = 136;            // bytes of 256 values of an MXFP4 row
constexpr uint32_t k_pitch = 144;         // a row's window of a step, from its 16-byte aligned start (8 rows' words: 8 x 4 banks)
constexpr int k_ns = 2;                   // steps in flight

constexpr uint32_t k_bias = 0x4B400000u;   // the bits of k_bias_f
constexpr float k_bias_f = 12582912.0f;   // 1.5 * 2^23

//------------------------------------------------------------
//Type : i8grp_t — one i8g_k launch's operands beside the maps (qml_device_i8_group_t)
//------------------------------------------------------------
struct i8grp_t
{
    const int32_t * nu, * eu, * eo, * out_row;
    float *         out;
    size_t          out_ld;
    uint32_t        n_rows, K;
};

//------------------------------------------------------------
//Type : tiles_t — the 8-row input tiles of a group, as a type
//------------------------------------------------------------
template <int M> struct tiles_t
{
    static constexpr int value = M;
};

//------------------------------------------------------------
//Func : ldsm_x2
//ldmatrix of two 8 x 16-byte matrices
//  in: r (out); a — this lane's row address
// out: none
//------------------------------------------------------------
__device__ __forceinline__ void ldsm_x2(uint32_t (&r)[2], uint32_t a)
{
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(r[0]), "=r"(r[1]) : "r"(a));
}

//------------------------------------------------------------
//Func : mma_k32
//mma.sync m16n8k32 s32 = k_bias + s8 x s8 (as fp32 bits: 1.5 * 2^23 + the sum, exact below 2^22)
//  in: d (out); a; b
// out: none
//------------------------------------------------------------
__device__ __forceinline__ void mma_k32(int (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2])
{
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
                 : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "r"(k_bias));
}

//------------------------------------------------------------
//Func : smem_of
//  in: NP template — input rows of a chunk
// out: dynamic shared memory of i8g_k: 1,024 of alignment, k_ns steps of x (two 128-byte halves), weight bytes and x scales
//------------------------------------------------------------
template <int NP> constexpr size_t smem_of()
{
    return 1024 + k_ns * (2 * NP * 128 + k_wm * k_pitch + NP * 32);
}

//------------------------------------------------------------
//Func : i8g_k
//one (128-row tile, group) of the grouped matmul (see the file comment)
//  in: NP template (input rows of a chunk: 16, 32, 48, 64); tw — weight bytes (u8, box k_pitch x 128); tx — x int8 (box 128 x
//      NP, swizzled); txd — x scales (f32, box 8 x NP); p
// out: none
//------------------------------------------------------------
template <int NP>
__global__ void __launch_bounds__(288, 2) i8g_k(const __grid_constant__ CUtensorMap tw, const __grid_constant__ CUtensorMap tx,
                                                  const __grid_constant__ CUtensorMap txd, const i8grp_t p)
{
    constexpr uint32_t raw_b = k_wm * k_pitch, xh_b = NP * 128, xb_b = 2 * xh_b, xd_b = NP * 32;
    const int u = QML_CAST(int, blockIdx.y);
    if (u >= __ldcg(p.nu))
        return;
    const int t0 = __ldcg(p.eo + u), tv = __ldcg(p.eo + u + 1) - t0, o0 = QML_CAST(int, blockIdx.x) * k_wm;
    const int r0 = __ldcg(p.eu + u) * QML_CAST(int, p.n_rows) + o0;
    extern __shared__ uint8_t dsm[];
    uint8_t * base = QML_PTR_CAST(uint8_t *, (QML_PTR_CAST(uintptr_t, dsm) + 1023) & ~QML_CAST(uintptr_t, 1023));
    uint8_t * xs = base, * raw = xs + k_ns * xb_b;
    float * xd = QML_PTR_CAST(float *, raw + k_ns * raw_b);
    __shared__ __align__(8) uint64_t full[k_ns], freed[k_ns];
    const int t = threadIdx.x, nks = QML_CAST(int, p.K / 256);
    if (t == 0)
    {
        for (int s = 0; s < k_ns; s++)
            mbar_init(&full[s], 1), mbar_init(&freed[s], 8);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();
    if (t >= 256)
    {
        if (t == 256)
            for (int ks = 0, s = 0, ph = 1; ks < nks; ks++)
            {
                if (ks >= k_ns)
                    mbar_wait(&freed[s], ph);
                mbar_expect(&full[s], raw_b + xb_b + xd_b);
                tma2d(raw + s * raw_b, &tw, ks * QML_CAST(int, k_sb) / 16 * 16, r0, &full[s]);
                tma2d(xs + s * xb_b, &tx, ks * 256, t0, &full[s]);
                tma2d(xs + s * xb_b + xh_b, &tx, ks * 256 + 128, t0, &full[s]);
                tma2d(xd + s * NP * 8, &txd, ks * 8, t0, &full[s]);
                if (++s == k_ns)
                    s = 0, ph ^= 1;
            }
        return;
    }
    const int warp = t >> 5, lane = t & 31, ra = warp * 16 + (lane >> 2);
    // tile j, value i of an MMA's sums: weight row ra (+ 8 for i & 2), input row 8 j + 2 (lane % 4) + (i & 1)
    const auto run = [&](auto mc) {
        constexpr int M = decltype(mc)::value;
        float acc[M][4];
#pragma unroll
        for (int j = 0; j < M; j++)
            acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.0f;
        for (int ks = 0, s = 0, ph = 0; ks < nks; ks++)
        {
            mbar_wait(&full[s], ph);
            const uint32_t off = QML_CAST(uint32_t, ks & 1) * 8;
            const uint8_t * rw = raw + s * raw_b + ra * k_pitch + off;
            const float * xds = xd + s * NP * 8;
            const uint32_t xa = sa(xs + s * xb_b);
#pragma unroll
            for (int g = 0; g < 8; g++)
            {
                // the lane's fragment of the 16 weight rows: values 4 q .. 4 q + 3 and 16 + 4 q .. of a block are the two nibbles of
                // the code bytes 4 q .. 4 q + 3 (q = lane % 4): one word a row
                constexpr uint32_t w1 = k_pitch / 4;
                const uint32_t at = QML_CAST(uint32_t, g) * 17, sh = (at & 3) * 8, q = QML_CAST(uint32_t, lane & 3);
                const uint32_t * w4 = QML_PTR_CAST(const uint32_t *, rw + (at & ~3u));
                uint32_t a[4];
                float af[2];
#pragma unroll
                for (uint32_t r = 0; r < 2; r++)
                {
                    const uint32_t * wr = w4 + r * 8 * w1;
                    // the word of codes at byte at + 1 + 4 q
                    const uint32_t v = sh == 24 ? wr[q + 1] : __funnelshift_rc(wr[q], wr[q + 1], sh + 8);
                    af[r] = e8m0_half(QML_CAST(uint8_t, (wr[0] >> sh) & 0xFFu));
                    e2m1x8(v, a[r], a[2 + r]);
                }
                const uint32_t h = QML_CAST(uint32_t, g >> 2), c0 = 2 * (g & 3);
                int d[M][4];
#pragma unroll
                for (int j = 0; j < M; j++)
                {
                    uint32_t b[2];
                    ldsm_x2(b, xa + h * xh_b + (j * 8 + (lane & 7)) * 128 + (((c0 + ((lane >> 3) & 1)) ^ (lane & 7)) << 4));
                    mma_k32(d[j], a, b);
                }
#pragma unroll
                for (int j = 0; j < M; j++)
                {
                    const int c = j * 8 + 2 * (lane & 3);
                    const float x0 = xds[c * 8 + g], x1 = xds[(c + 1) * 8 + g];
#pragma unroll
                    for (int i = 0; i < 4; i++)
                        acc[j][i] = __fmaf_rn(__fmul_rn(af[i >> 1], (i & 1) ? x1 : x0), __fsub_rn(__int_as_float(d[j][i]), k_bias_f), acc[j][i]);
                }
            }
            __syncwarp();
            if (lane == 0)
                mbar_arrive(&freed[s]);
            if (++s == k_ns)
                s = 0, ph ^= 1;
        }
#pragma unroll
        for (int j = 0; j < M; j++)
#pragma unroll
            for (int i = 0; i < 4; i++)
            {
                const int c = j * 8 + 2 * (lane & 3) + (i & 1), row = o0 + ra + ((i & 2) ? 8 : 0);
                if (c < tv)
                    p.out[QML_CAST(size_t, p.out_row ? __ldcg(p.out_row + t0 + c) : t0 + c) * p.out_ld + QML_CAST(size_t, row)] = acc[j][i];
            }
    };
    switch ((tv + 7) / 8)
    {
#define QML_I8G_M(N) \
    case N: \
        if constexpr (N * 8 <= NP) \
            run(tiles_t<N>{}); \
        break;
        QML_I8G_M(1)
        QML_I8G_M(2)
        QML_I8G_M(3)
        QML_I8G_M(4)
        QML_I8G_M(5)
        QML_I8G_M(6)
        QML_I8G_M(7)
        QML_I8G_M(8)
#undef QML_I8G_M
    default: break;
    }
}

//------------------------------------------------------------
//Func : group_launch
//sm100_i8_group_gemm for one chunk width
//  in: NP template; g (checked); st
// out: status
//------------------------------------------------------------
template <int NP> qml_tensor_status_t group_launch(const qml_device_i8_group_t * g, cudaStream_t st)
{
    constexpr size_t sm = smem_of<NP>();
    const bool set = qml_tensor_per_device<bool>([&] { return cudaFuncSetAttribute(i8g_k<NP>, cudaFuncAttributeMaxDynamicSharedMemorySize, QML_CAST(int, sm)) == cudaSuccess; });
    if (!set)
        return QML_TENSOR_E_SPACE;
    // the matrices as one map of n_group n_rows rows; the input rows' maps end at rows (a chunk past it reads zeros)
    CUtensorMap tw, tx, txd;
    if (!encode(&tw, CU_TENSOR_MAP_DATA_TYPE_UINT8, QML_CONST_CAST(void *, g->w), g->w_nb1, QML_CAST(uint64_t, g->n_group) * g->n_rows, g->w_nb1, k_pitch, k_wm, false) ||
        !encode(&tx, CU_TENSOR_MAP_DATA_TYPE_UINT8, QML_CONST_CAST(int8_t *, g->xq), g->K, g->rows, g->K, 128, NP, true) ||
        !encode(&txd, CU_TENSOR_MAP_DATA_TYPE_FLOAT32, QML_CONST_CAST(float *, g->xd), g->K / 32, g->rows, QML_CAST(uint64_t, g->K) / 32 * 4, 8, NP, false))
        return QML_TENSOR_E_CUDA;
    const i8grp_t p{ g->nu, g->eu, g->eo, g->out_row, g->out, g->out_ld, g->n_rows, g->K };
    i8g_k<NP><<<dim3(g->n_rows / k_wm, g->max_groups), 288, sm, st>>>(tw, tx, txd, p);
    return cudaGetLastError() == cudaSuccess ? QML_TENSOR_OK : QML_TENSOR_E_CUDA;
}
} // namespace

//------------------------------------------------------------
//Func : sm100_i8_group_supported
//  in: w_type; n_rows — rows of one matrix; K
// out: 1 when sm100_i8_group_gemm takes the shape (compute capability 10.0; MXFP4; rows a multiple of 128, K of 512: whole
//      16-byte units a row)
//------------------------------------------------------------
extern "C" int sm100_i8_group_supported(int w_type, uint32_t n_rows, uint32_t K)
{
    static const bool dev = [] {
        int d = 0, ma = 0, mi = 0;
        return cudaGetDevice(&d) == cudaSuccess && cudaDeviceGetAttribute(&ma, cudaDevAttrComputeCapabilityMajor, d) == cudaSuccess &&
               cudaDeviceGetAttribute(&mi, cudaDevAttrComputeCapabilityMinor, d) == cudaSuccess && ma == 10 && mi == 0;
    }();
    return dev && w_type == QML_TENSOR_T_MXFP4 && n_rows && K && n_rows % k_wm == 0 && K % 512 == 0 ? 1 : 0;
}

//------------------------------------------------------------
//Func : sm100_i8_group_gemm
//the groups' matmuls in one launch (i8g_k; see the file comment)
//  in: g; st
// out: status (QML_TENSOR_E_ARG: shape or type refused, nothing launched)
//------------------------------------------------------------
extern "C" qml_tensor_status_t sm100_i8_group_gemm(const qml_device_i8_group_t * g, cudaStream_t st)
{
    if (!g || !g->w || !g->xq || !g->xd || !g->nu || !g->eu || !g->eo || !g->out || !g->rows || !g->n_group || !g->max_groups || !g->max_rows ||
        g->max_rows > 64 || !sm100_i8_group_supported(g->w_type, g->n_rows, g->K) || g->out_ld < g->n_rows || g->w_nb1 % 16 ||
        QML_PTR_CAST(uintptr_t, g->w) % 16)
        return QML_TENSOR_E_ARG;
    return g->max_rows <= 16 ? group_launch<16>(g, st) : g->max_rows <= 32 ? group_launch<32>(g, st) : g->max_rows <= 48 ? group_launch<48>(g, st) : group_launch<64>(g, st);
}
