// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// device/qml_device_sm90_attn.cu — the H200 module's split-wide attention of short passes and its decode attention with
// sums in any order (device/qml_device_sm90.h; sm_90a only). Short passes: the definition of qml_device_sm100_attn.cu (the decode path's split_wide) on
// WGMMA. Tile tables, the merge of split records, tensor maps and the host setup are qml_device_attn.cuh's.
//   split_k: CTA = (64 rows = 64 / G tokens x G heads: one record tile, KV head, split of 256 keys), 160 threads, 2 CTAs per
//   SM. Warp 4: TMA loads of Q and K, V into the K buffer once S is done, zero rows of V past the tile's last position. The
//   warpgroup: S = Q K^T by WGMMA m64n256k16 (fp32 in registers: thread rows 16 warp + lane / 4 and + 8, columns
//   8 i + 2 (lane % 4) + 0, 1); the row's maximum over the split (quad shuffles), p = exp2(s - m) once, the row sum in the
//   definition's order (per 32-key group: four partial sums over keys k = 0, 1, 2, 3 mod 4, each in key order, one quad
//   shuffle per pair of keys, then (s0 + s1) + (s2 + s3)), P as f16 A fragments straight from the registers, P V by
//   WGMMA m64n128k16 over the keys run in 16-key steps (V MN-major as stored); the split record staged and written as
//   64-row tiles.
//   range_k + range_merge_k (sm90_attn_dev, any_order): decode steps of one-token sequences. One block per SM; the blocks
//   share the 128-key tiles of all (sequence, KV head) units in equal ranges, so the SMs end together whatever the sequences'
//   lengths. K and V tiles by TMA two tiles ahead, S and P V on mma m16n8k16 with a running maximum; a unit cut by a range
//   limit is put together from the blocks' records by range_merge_k.
//   wide_k (sm90_attn, any_order, head width 256 / 512 with a window, a ring and a V pool of its own: Gemma 4's layer kinds,
//   Qwen3.5 / Qwen4's full layers): prefill rows of one KV head over 64-key blocks with a running maximum, S and P V by WGMMA.

#include "qml/qml_platform.h"
#include "qml/qml_types.h"
#include "device/sm90/qml_device_sm90.h"
#include "device/common/qml_device_attn.cuh"
#include "tensor/qml_tensor_launch.cuh"

#ifdef QML_SM90_PROF
__device__ unsigned long long * g_wg_prof;                 // profiling: per CTA 8 clock64 stamps of thread 0
#define QML_SM90_STAMP(i) do { if (tid == 0 && g_wg_prof) g_wg_prof[((QML_CAST(uint64_t, blockIdx.z) * gridDim.y + blockIdx.y) * gridDim.x + blockIdx.x) * 8 + (i)] = clock64(); } while (0)
#else
#define QML_SM90_STAMP(i) do { } while (0)
#endif

namespace
{
constexpr int NTW = 160;                            // 1 warpgroup + 1 loader warp
constexpr int TR = 64;                              // rows per CTA (a 64-row record tile): 2 CTAs per SM
constexpr int NTF = 384;                            // flash_k: 2 warpgroups + a warpgroup that gives its registers (1 loader warp)

//------------------------------------------------------------
//Func : dk / dmn
//WGMMA descriptors (128-byte swizzle) of a K-major tile (rows 128 bytes apart, 8-row atoms 1024 apart) and of an MN-major
//tile whose 64-column blocks are lbo bytes apart
//  in: p; lbo
// out: descriptor
//------------------------------------------------------------
__device__ __forceinline__ uint64_t dk(const void * p)
{
    return QML_CAST(uint64_t, (sa(p) >> 4) & 0x3FFF) | (1ull << 16) | (64ull << 32) | (1ull << 62);
}
__device__ __forceinline__ uint64_t dmn(const void * p, uint32_t lbo)
{
    return QML_CAST(uint64_t, (sa(p) >> 4) & 0x3FFF) | (QML_CAST(uint64_t, lbo >> 4) << 16) | (64ull << 32) | (1ull << 62);
}

//------------------------------------------------------------
//Func : mma_s
//S (+)= Q K^T for one 16-wide K step: wgmma m64n256k16 f32 += f16 x f16, A and B from shared memory (K-major)
//  in: s (in/out) — 128 accumulators; da, db; acc — 0 starts the sum
// out: none
//------------------------------------------------------------
__device__ __forceinline__ void mma_s(float * s, uint64_t da, uint64_t db, uint32_t acc)
{
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %130, 0;\n"
                 "wgmma.mma_async.sync.aligned.m64n256k16.f32.f16.f16 {"
                 "%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
                 "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,"
                 "%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,"
                 "%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111,%112,%113,%114,%115,%116,%117,%118,%119,%120,%121,%122,%123,%124,%125,%126,%127},"
                 " %128, %129, p, 1, 1, 0, 0;\n}"
                 : "+f"(s[0]), "+f"(s[1]), "+f"(s[2]), "+f"(s[3]), "+f"(s[4]), "+f"(s[5]), "+f"(s[6]), "+f"(s[7]), "+f"(s[8]), "+f"(s[9]),
                   "+f"(s[10]), "+f"(s[11]), "+f"(s[12]), "+f"(s[13]), "+f"(s[14]), "+f"(s[15]), "+f"(s[16]), "+f"(s[17]), "+f"(s[18]), "+f"(s[19]),
                   "+f"(s[20]), "+f"(s[21]), "+f"(s[22]), "+f"(s[23]), "+f"(s[24]), "+f"(s[25]), "+f"(s[26]), "+f"(s[27]), "+f"(s[28]), "+f"(s[29]),
                   "+f"(s[30]), "+f"(s[31]), "+f"(s[32]), "+f"(s[33]), "+f"(s[34]), "+f"(s[35]), "+f"(s[36]), "+f"(s[37]), "+f"(s[38]), "+f"(s[39]),
                   "+f"(s[40]), "+f"(s[41]), "+f"(s[42]), "+f"(s[43]), "+f"(s[44]), "+f"(s[45]), "+f"(s[46]), "+f"(s[47]), "+f"(s[48]), "+f"(s[49]),
                   "+f"(s[50]), "+f"(s[51]), "+f"(s[52]), "+f"(s[53]), "+f"(s[54]), "+f"(s[55]), "+f"(s[56]), "+f"(s[57]), "+f"(s[58]), "+f"(s[59]),
                   "+f"(s[60]), "+f"(s[61]), "+f"(s[62]), "+f"(s[63]), "+f"(s[64]), "+f"(s[65]), "+f"(s[66]), "+f"(s[67]), "+f"(s[68]), "+f"(s[69]),
                   "+f"(s[70]), "+f"(s[71]), "+f"(s[72]), "+f"(s[73]), "+f"(s[74]), "+f"(s[75]), "+f"(s[76]), "+f"(s[77]), "+f"(s[78]), "+f"(s[79]),
                   "+f"(s[80]), "+f"(s[81]), "+f"(s[82]), "+f"(s[83]), "+f"(s[84]), "+f"(s[85]), "+f"(s[86]), "+f"(s[87]), "+f"(s[88]), "+f"(s[89]),
                   "+f"(s[90]), "+f"(s[91]), "+f"(s[92]), "+f"(s[93]), "+f"(s[94]), "+f"(s[95]), "+f"(s[96]), "+f"(s[97]), "+f"(s[98]), "+f"(s[99]),
                   "+f"(s[100]), "+f"(s[101]), "+f"(s[102]), "+f"(s[103]), "+f"(s[104]), "+f"(s[105]), "+f"(s[106]), "+f"(s[107]), "+f"(s[108]),
                   "+f"(s[109]), "+f"(s[110]), "+f"(s[111]), "+f"(s[112]), "+f"(s[113]), "+f"(s[114]), "+f"(s[115]), "+f"(s[116]), "+f"(s[117]),
                   "+f"(s[118]), "+f"(s[119]), "+f"(s[120]), "+f"(s[121]), "+f"(s[122]), "+f"(s[123]), "+f"(s[124]), "+f"(s[125]), "+f"(s[126]),
                   "+f"(s[127])
                 : "l"(da), "l"(db), "r"(acc));
#endif
}

//------------------------------------------------------------
//Func : mma_o
//O (+)= P V for one 16-key step: wgmma m64n128k16 f32 += f16 x f16, A (P) from registers, B (V) MN-major in shared memory
//  in: o (in/out) — 64 accumulators; a — the P fragment (4 f16 pairs); db; acc
// out: none
//------------------------------------------------------------
__device__ __forceinline__ void mma_o(float * o, const uint32_t * a, uint64_t db, uint32_t acc)
{
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %69, 0;\n"
                 "wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 {"
                 "%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
                 "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63},"
                 " {%64,%65,%66,%67}, %68, p, 1, 1, 1;\n}"
                 : "+f"(o[0]), "+f"(o[1]), "+f"(o[2]), "+f"(o[3]), "+f"(o[4]), "+f"(o[5]), "+f"(o[6]), "+f"(o[7]), "+f"(o[8]), "+f"(o[9]),
                   "+f"(o[10]), "+f"(o[11]), "+f"(o[12]), "+f"(o[13]), "+f"(o[14]), "+f"(o[15]), "+f"(o[16]), "+f"(o[17]), "+f"(o[18]), "+f"(o[19]),
                   "+f"(o[20]), "+f"(o[21]), "+f"(o[22]), "+f"(o[23]), "+f"(o[24]), "+f"(o[25]), "+f"(o[26]), "+f"(o[27]), "+f"(o[28]), "+f"(o[29]),
                   "+f"(o[30]), "+f"(o[31]), "+f"(o[32]), "+f"(o[33]), "+f"(o[34]), "+f"(o[35]), "+f"(o[36]), "+f"(o[37]), "+f"(o[38]), "+f"(o[39]),
                   "+f"(o[40]), "+f"(o[41]), "+f"(o[42]), "+f"(o[43]), "+f"(o[44]), "+f"(o[45]), "+f"(o[46]), "+f"(o[47]), "+f"(o[48]), "+f"(o[49]),
                   "+f"(o[50]), "+f"(o[51]), "+f"(o[52]), "+f"(o[53]), "+f"(o[54]), "+f"(o[55]), "+f"(o[56]), "+f"(o[57]), "+f"(o[58]), "+f"(o[59]),
                   "+f"(o[60]), "+f"(o[61]), "+f"(o[62]), "+f"(o[63])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(acc));
#endif
}

//------------------------------------------------------------
//Func : mma_s128
//S (+)= Q K^T of 128 keys for one 16-wide K step: wgmma m64n128k16 f32 += f16 x f16, A and B from shared memory (K-major)
//  in: s (in/out) — 64 accumulators; da, db; acc — 0 starts the sum
// out: none
//------------------------------------------------------------
__device__ __forceinline__ void mma_s128(float * s, uint64_t da, uint64_t db, uint32_t acc)
{
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %66, 0;\n"
                 "wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63},"
                 " %64, %65, p, 1, 1, 0, 0;\n}"
                 : "+f"(s[0]), "+f"(s[1]), "+f"(s[2]), "+f"(s[3]), "+f"(s[4]), "+f"(s[5]), "+f"(s[6]), "+f"(s[7]), "+f"(s[8]), "+f"(s[9]), "+f"(s[10]), "+f"(s[11]), "+f"(s[12]), "+f"(s[13]), "+f"(s[14]), "+f"(s[15]), "+f"(s[16]), "+f"(s[17]), "+f"(s[18]), "+f"(s[19]), "+f"(s[20]), "+f"(s[21]), "+f"(s[22]), "+f"(s[23]), "+f"(s[24]), "+f"(s[25]), "+f"(s[26]), "+f"(s[27]), "+f"(s[28]), "+f"(s[29]), "+f"(s[30]), "+f"(s[31]), "+f"(s[32]), "+f"(s[33]), "+f"(s[34]), "+f"(s[35]), "+f"(s[36]), "+f"(s[37]), "+f"(s[38]), "+f"(s[39]), "+f"(s[40]), "+f"(s[41]), "+f"(s[42]), "+f"(s[43]), "+f"(s[44]), "+f"(s[45]), "+f"(s[46]), "+f"(s[47]), "+f"(s[48]), "+f"(s[49]), "+f"(s[50]), "+f"(s[51]), "+f"(s[52]), "+f"(s[53]), "+f"(s[54]), "+f"(s[55]), "+f"(s[56]), "+f"(s[57]), "+f"(s[58]), "+f"(s[59]), "+f"(s[60]), "+f"(s[61]), "+f"(s[62]), "+f"(s[63])
                 : "l"(da), "l"(db), "r"(acc));
#endif
}

//------------------------------------------------------------
//Func : wfence / wcommit / wwait0
//wgmma.fence; close the issued MMAs as a group; wait for every group
//  in: none
// out: none
//------------------------------------------------------------
__device__ __forceinline__ void wfence()
{
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
    asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
#endif
}
__device__ __forceinline__ void wcommit()
{
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
    asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
#endif
}
__device__ __forceinline__ void wwait0()
{
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
    asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
#endif
}

//------------------------------------------------------------
//Func : give_regs / take_regs
//setmaxnreg of the calling warpgroup: down to 40 registers a thread (a warpgroup that only loads), up to 232 (a compute
//warpgroup); flash_k: 128 x 40 + 256 x 232 registers of the block's 384 threads
//  in: none
// out: none
//------------------------------------------------------------
__device__ __forceinline__ void give_regs()
{
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;" ::: "memory");
#endif
}
__device__ __forceinline__ void take_regs()
{
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
    asm volatile("setmaxnreg.inc.sync.aligned.u32 232;" ::: "memory");
#endif
}

//------------------------------------------------------------
//Func : p_of
//p = exp2(v - m) of the definition: 0 when nothing was seen, ex2.approx.ftz on [-126, 0] (equal to exp2f there), exp2f below
//  in: v; m
// out: p
//------------------------------------------------------------
__device__ __forceinline__ float p_of(float v, float m)
{
    if (m == -INFINITY)
        return 0.f;
    const float d = __fsub_rn(v, m);
    float pv;
    if (d >= -126.f)
        asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(pv) : "f"(d));
    else
        pv = exp2f(d);
    return pv;
}

//------------------------------------------------------------
//Func : split_k
//one split of one 128-row tile of one KV head (see the file comment); writes the split record of each row
//  in: tq, tk, tv — tensor maps; p; tab — 128-row tiles; tab64 — 64-row tiles (the record layout); rows_per_slot; ls2 —
//      score scale times log2 e; n_split; ws
// out: none
//------------------------------------------------------------
__global__ void __launch_bounds__(NTW, 2) split_k(const __grid_constant__ CUtensorMap tq, const __grid_constant__ CUtensorMap tk,
                                                  const __grid_constant__ CUtensorMap tv, const qml_attention_t p, const atab_t tab64,
                                                  uint32_t rows_per_slot, float ls2, uint32_t n_split, float * ws)
{
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
    constexpr int DH = D / 64;
    extern __shared__ uint8_t dsm[];
    __half * sQ = QML_PTR_CAST(__half *, (QML_PTR_CAST(uintptr_t, dsm) + 1023) & ~QML_CAST(uintptr_t, 1023));   // DH x [64][64]
    __half * sK = sQ + DH * TR * 64;                                         // DH x [256][64]: K, then V once S is done
    __half * sV = sK;
    __shared__ __align__(8) uint64_t bar_ld, bar_s, bar_v, bar_vz;
    const int tid = threadIdx.x, lane = tid & 31;
    const uint32_t G = p.HQ / p.HKV, kvh = blockIdx.y, z = blockIdx.z;
    const rows_t rw = block_rows(tab64, blockIdx.x, G, TR);
    if (z * SPLIT > rw.pos_last)
        return;                                                           // no row of the tile sees a key of this split
    const uint32_t kb = z * SPLIT, ke = min(kb + SPLIT, (rw.pos_last + KT) / KT * KT), nk = ke - kb;   // keys run: a multiple of 32
    if (tid == 0)
    {
        mbar_init(&bar_ld, 1), mbar_init(&bar_s, 128), mbar_init(&bar_v, 1), mbar_init(&bar_vz, 1);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();
    const int row0 = p.blk ? QML_CAST(int, p.blk[QML_CAST(uint64_t, tab64.slot[rw.sq]) * p.blk_per_slot + z]) : QML_CAST(int, tab64.slot[rw.sq] * rows_per_slot + kb);
    const uint32_t zk = rw.pos_last + 1 - kb;
    float * stage = QML_PTR_CAST(float *, sQ);                                         // [64][2 + D] once Q and K / V are free
    if (tid >= 128)
    {
        if (tid == 128)
        {
            const int tok0 = QML_CAST(int, tab64.tok[rw.sq] + rw.i0);
            mbar_expect(&bar_ld, DH * (TR * 128 + SPLIT * 128));
            for (int h = 0; h < DH; h++)
            {
                tma3d(sQ + h * TR * 64, &tq, h * 64, QML_CAST(int, kvh * G), tok0, &bar_ld);
                tma3d(sK + h * SPLIT * 64, &tk, h * 64, QML_CAST(int, kvh), row0, &bar_ld);
            }
            mbar_wait(&bar_s, 0);                                         // the warpgroup's S done: K is free
            mbar_expect(&bar_v, DH * SPLIT * 128);
            for (int h = 0; h < DH; h++)
                tma3d(sV + h * SPLIT * 64, &tv, h * 64, QML_CAST(int, kvh), row0, &bar_v);
        }
        // V rows past the tile's last position inside the keys run: zero (P is 0 there; whatever the pool holds must not
        // reach the sum as NaN); the swizzle keeps a row's 16-byte chunks inside the row
        mbar_wait(&bar_v, 0);
        if (zk < nk)
        {
            for (uint32_t e = lane; e < (nk - zk) * 8 * DH; e += 32)
            {
                const uint32_t h = e / ((nk - zk) * 8), k = zk + (e / 8) % (nk - zk), c = e % 8;
                (QML_PTR_CAST(uint4 *, sV + h * SPLIT * 64 + k * 64))[c] = make_uint4(0, 0, 0, 0);
            }
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        }
        __syncwarp();
        if (lane == 0)
            mbar_arrive(&bar_vz);
    }
    else
    {
        const int wi = (tid >> 5) & 3, c = lane & 3, qb = lane & ~3;
        const int ra = wi * 16 + (lane >> 2), rb = ra + 8;
        const int rpos[2] = { QML_CAST(uint32_t, ra) / G < rw.n_tok ? QML_CAST(int, tab64.pos0[rw.sq] + rw.i0 + QML_CAST(uint32_t, ra) / G) : -1,
                              QML_CAST(uint32_t, rb) / G < rw.n_tok ? QML_CAST(int, tab64.pos0[rw.sq] + rw.i0 + QML_CAST(uint32_t, rb) / G) : -1 };
        QML_SM90_STAMP(0);
        mbar_wait(&bar_ld, 0);
        QML_SM90_STAMP(1);
        float s[128];
        wfence();
#pragma unroll
        for (int k = 0; k < D / 16; k++)
            mma_s(s, dk(sQ + (k / 4) * TR * 64) + 2 * (k % 4), dk(sK + (k / 4) * SPLIT * 64) + 2 * (k % 4), k != 0);
        wcommit();
        wwait0();
        mbar_arrive(&bar_s);
        QML_SM90_STAMP(2);
        // scores in log2 units, keys past the row's position -inf; the row's maximum over the keys run
        float m[2] = { -INFINITY, -INFINITY }, lo[2] = { INFINITY, INFINITY };   // lo: the smallest value seen (not -inf)
        if (nk == QML_CAST(uint32_t, SPLIT) && kb + SPLIT - 1 <= tab64.pos0[rw.sq] + rw.i0)
        {
            // every key of the split is at or before every row's position (most splits): no mask, no keys-run bound
#pragma unroll
            for (int i = 0; i < 32; i++)
#pragma unroll
                for (int e = 0; e < 4; e++)
                {
                    const float v = __fmul_rn(s[4 * i + e], ls2);
                    s[4 * i + e] = v;
                    m[e >> 1] = fmaxf(m[e >> 1], v), lo[e >> 1] = fminf(lo[e >> 1], v);
                }
        }
        else
#pragma unroll
            for (int i = 0; i < 32; i++)
#pragma unroll
                for (int e = 0; e < 4; e++)
                {
                    const int col = 8 * i + 2 * c + (e & 1), h = e >> 1;
                    float v = __fmul_rn(s[4 * i + e], ls2);
                    if (QML_CAST(int, kb + col) > rpos[h])
                        v = -INFINITY;
                    s[4 * i + e] = v;
                    if (QML_CAST(uint32_t, col) < nk)
                        m[h] = fmaxf(m[h], v);
                    if (v != -INFINITY)
                        lo[h] = fminf(lo[h], v);
                }
#pragma unroll
        for (int h = 0; h < 2; h++)
            m[h] = fmaxf(m[h], __shfl_xor_sync(0xffffffffu, m[h], 1)), m[h] = fmaxf(m[h], __shfl_xor_sync(0xffffffffu, m[h], 2));
        // p once; the sum per 32-key group in the definition's order (this lane: part c = key mod 4 of both rows)
        // ex2.approx.ftz for every value (it is exp2f's value on [-126, 0] and at -inf) unless some d of the thread may fall
        // below -126 (exp2f's denormals, flushed by ex2.approx: the thread's smallest seen value tells), then p_of per value:
        // one branch per thread instead of one per value (this phase 18K -> 8K cycles on H200)
        const bool den = (m[0] != -INFINITY && __fsub_rn(lo[0], m[0]) < -126.f) || (m[1] != -INFINITY && __fsub_rn(lo[1], m[1]) < -126.f);
        if (den)
        {
#pragma unroll
            for (int i = 0; i < 32; i++)
#pragma unroll
                for (int e = 0; e < 4; e++)
                    s[4 * i + e] = p_of(s[4 * i + e], m[e >> 1]);
        }
        else
        {
#pragma unroll
            for (int i = 0; i < 32; i++)
#pragma unroll
                for (int e = 0; e < 4; e++)
                {
                    const float mm = m[e >> 1], d = __fsub_rn(s[4 * i + e], mm);
                    float pv;
                    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(pv) : "f"(d));
                    s[4 * i + e] = mm == -INFINITY ? 0.f : pv;
                }
        }
        // lanes c 0, 1, 2, 3 of a quad keep parts 0, 2, 1, 3 (key mod 4): each adds its own value of the pair of keys 8 ii .. 8 ii + 7
        // and its quad partner's (xor 2) in key order, then s0 + s1 and s2 + s3 (xor 2), then their sum (xor 1)
        float l[2] = { 0.f, 0.f };
        const bool hi = c >= 2;
        // all 8 groups: a group past the keys run has p = 0 everywhere and adds +0 to l (>= 0): the same value
#pragma unroll
        for (int g = 0; g < 8; g++)
        {
#pragma unroll
            for (int h = 0; h < 2; h++)
            {
                float sj = 0.f;
#pragma unroll
                for (int ii = 0; ii < 4; ii++)
                {
                    const int e0 = 4 * (4 * g + ii) + 2 * h;
                    const float own = hi ? s[e0 + 1] : s[e0], give = hi ? s[e0] : s[e0 + 1];
                    const float other = __shfl_xor_sync(0xffffffffu, give, 2);
                    sj = hi ? __fadd_rn(__fadd_rn(sj, other), own) : __fadd_rn(__fadd_rn(sj, own), other);
                }
                const float pair = __fadd_rn(sj, __shfl_xor_sync(0xffffffffu, sj, 2));    // s0 + s1 (lanes 0, 2), s2 + s3 (lanes 1, 3)
                const float tot = __fadd_rn(pair, __shfl_xor_sync(0xffffffffu, pair, 1));
                l[h] = __fadd_rn(l[h], tot);
            }
        }
        // P as f16 A fragments: k step t = keys 16 t .. 16 t + 15
        uint32_t pa[64];
#pragma unroll
        for (int t = 0; t < 16; t++)
        {
            pa[4 * t] = pack_h2(s[8 * t], s[8 * t + 1]), pa[4 * t + 1] = pack_h2(s[8 * t + 2], s[8 * t + 3]);
            pa[4 * t + 2] = pack_h2(s[8 * t + 4], s[8 * t + 5]), pa[4 * t + 3] = pack_h2(s[8 * t + 6], s[8 * t + 7]);
        }
        QML_SM90_STAMP(3);
        mbar_wait(&bar_vz, 0);
        QML_SM90_STAMP(4);
        float o[64];
#pragma unroll
        for (int j = 0; j < 64; j++)
            o[j] = 0.f;
        wfence();
#pragma unroll
        for (int t = 0; t < 16; t++)
            if (QML_CAST(uint32_t, t) * 16 < nk)
                mma_o(o, pa + 4 * t, dmn(sV + t * 16 * 64, SPLIT * 128), t != 0);
        wcommit();
        wwait0();
        QML_SM90_STAMP(5);
        asm volatile("bar.sync 1, 128;" ::: "memory");                 // the warpgroup done with Q, K and V
        // the split record of the two rows staged as the 64-row tile layout ([row][2 + D] floats)
#pragma unroll
        for (int h = 0; h < 2; h++)
        {
            const int row = h ? rb : ra;
            const bool sees = rpos[h] >= QML_CAST(int, kb);
            float * st = stage + QML_CAST(size_t, row) * (D + 2);
            if (c == 0)
                st[0] = sees ? m[h] : -INFINITY, st[1] = sees ? l[h] : 0.f;
#pragma unroll
            for (int i = 0; i < 16; i++)
            {
                st[2 + 8 * i + 2 * c] = sees ? o[4 * i + 2 * h] : 0.f;
                st[2 + 8 * i + 2 * c + 1] = sees ? o[4 * i + 2 * h + 1] : 0.f;
            }
        }
    }
    QML_SM90_STAMP(6);
    __syncthreads();
    {
        float4 * dst = QML_PTR_CAST(float4 *, ws + ((QML_CAST(uint64_t, blockIdx.x) * p.HKV + kvh) * n_split + z) * 64 * (D + 2));
        const float4 * src = QML_PTR_CAST(const float4 *, stage);
        for (uint32_t i = tid; i < 64 * (D + 2) / 4; i += NTW)
            dst[i] = src[i];
    }
    QML_SM90_STAMP(7);
#else
    __trap();
#endif
}

//------------------------------------------------------------
//Func : flash_k
//any_order: one 128-row tile of one KV head over all its keys in 256-key blocks with a running maximum (sums in any order):
//warpgroups 0 and 1 take 64 rows each (S = Q K^T and P V by WGMMA as split_k) over the same K and V, the output rows written
//at the end (no split records, no merge). Warp 8 loads Q, K and V by TMA (V of the blocks in two slots by turns) and zeroes V
//rows past the tile's last position up to the end of its 32-key group in the last block; warps 9 - 11 only give their
//registers (give_regs) and end. A 128-key half takes S alone, then P V of the half before is issued and the half's scores
//become weights (norm_scores) while it runs; the weights stay in the score registers until that P V is done and are packed
//then (pack_probs). The sums and their order are those of the form that waited for each P V (H200, a 550-row prompt at
//position 13,800 407.1 -> 391.7 us, 14 prompts of 850 rows 5,526.4 -> 5,359.8 us, same bits). A 128-key half that every row of the
//tile sees takes its scores without the position compare, scales them inside the fused multiply-add of exp2(s ls2 - m) and
//has no select on an unset maximum (H200, a 550-row prompt at position 13,800 430.2 -> 406.9 us; the bits of such halves
//differ from the product-then-subtract form in the last place); the end multiplies by 1 / sum in a loop of its own (sink weight and
//gate in theirs) and stores value pairs (H200, a 792-row prompt alone 39.6 -> 21.4 us, a 550-row prompt at position 13,800
//499.9 -> 431.0 us, same bits). The rescale of a row's sum by a new maximum is the fused multiply-add of the half's first add
//(what the compiler made of it before; written out so the bits do not depend on that). Grid (KV heads, tiles): the blocks start from the last tile of the table
//(sm90_attn orders the sequences by their last positions), so the tiles with the most key blocks start first and the short ones
//fill the end of the launch (H200, a 792-row prompt with 32 one-row sequences near position 1,000: 79.0 -> 70.6 us). The second
//warpgroup of a tile of at most 64 rows only passes the barriers (66.7 us)
//PART: grid z = n_part key-range parts of each tile (the tiles of the last partial unit of SM-count blocks, sm90_attn): a part
//takes its share of the tile's 256-key blocks and writes a record [maximum, sum, D sums] per row for part_merge_k instead of
//the output rows (H200, 16 prompts of 528 rows + 3 one-row sequences at position 13,300: 3,638.7 -> 3,543.6 us; 1 prompt of
//550 + 4: 380.8 -> 270.0 us; the sums of such rows run in another order: any_order only)
//  in: tq — Q in 128-row boxes; tk, tv — tensor maps; p; tab — 128-row tiles; rows_per_slot; ls2 — score scale times log2 e;
//      top — tiles of this launch are the table's first top (grid y counts down from top - 1); n_part — parts per tile (1 without
//      PART); ws — the records [tile][KV head][part][TM rows][D + 2] (PART)
// out: none (the output rows; PART: the records)
//------------------------------------------------------------
template <bool PART>
__global__ void __launch_bounds__(NTF, 1) flash_k(const __grid_constant__ CUtensorMap tq, const __grid_constant__ CUtensorMap tk,
                                                  const __grid_constant__ CUtensorMap tv, const qml_attention_t p, const atab_t tab,
                                                  uint32_t rows_per_slot, float ls2, uint32_t top, uint32_t n_part, float * ws)
{
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
    constexpr int DH = D / 64;
    qml_tensor_griddep_wait();
    extern __shared__ uint8_t dsm[];
    __half * sQ = QML_PTR_CAST(__half *, (QML_PTR_CAST(uintptr_t, dsm) + 1023) & ~QML_CAST(uintptr_t, 1023));   // DH x [128][64]
    __half * sK = sQ + DH * TM * 64;                                         // DH x [256][64]
    __half * sV = sK + DH * SPLIT * 64;                                      // 2 slots of DH x [256][64]
    __shared__ __align__(8) uint64_t bar_k, bar_v, bar_vz, bar_kfree, bar_vfree[2];
    const int tid = threadIdx.x, lane = tid & 31;
    const uint32_t G = p.HQ / p.HKV, kvh = blockIdx.x;
    const uint32_t bt = top - 1 - blockIdx.y;
    const rows_t rw = block_rows(tab, bt, G, TM);
    const uint32_t nb_all = rw.pos_last / SPLIT + 1;
    const uint32_t jb0 = PART ? nb_all * blockIdx.z / n_part : 0, jb1 = PART ? nb_all * (blockIdx.z + 1) / n_part : nb_all;
    const uint32_t nb = jb1 - jb0, kb0 = jb0 * SPLIT;
    if (tid == 0)
    {
        mbar_init(&bar_k, 1), mbar_init(&bar_v, 1), mbar_init(&bar_vz, 1), mbar_init(&bar_kfree, 256), mbar_init(&bar_vfree[0], 256), mbar_init(&bar_vfree[1], 256);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();
    auto row0_of = [&](uint32_t j) {
        return p.blk ? QML_CAST(int, p.blk[QML_CAST(uint64_t, tab.slot[rw.sq]) * p.blk_per_slot + j]) : QML_CAST(int, tab.slot[rw.sq] * rows_per_slot + j * SPLIT);
    };
    if (tid >= 256)
    {
        give_regs();
        if (tid >= 288)
            return;
        for (uint32_t j = 0; j < nb; j++)
        {
            if (lane == 0)
            {
                if (j)
                    mbar_wait(&bar_kfree, (j - 1) & 1);                    // S of the block before done: K is free
                mbar_expect(&bar_k, DH * SPLIT * 128 + (j ? 0 : DH * TM * 128));
                for (int h = 0; h < DH; h++)
                {
                    if (!j)
                        tma3d(sQ + h * TM * 64, &tq, h * 64, QML_CAST(int, kvh * G), QML_CAST(int, tab.tok[rw.sq] + rw.i0), &bar_k);
                    tma3d(sK + h * SPLIT * 64, &tk, h * 64, QML_CAST(int, kvh), row0_of(jb0 + j), &bar_k);
                }
                if (j >= 2)
                    mbar_wait(&bar_vfree[j & 1], ((j - 2) >> 1) & 1);      // P V of the slot's block before done
                mbar_expect(&bar_v, DH * SPLIT * 128);
                for (int h = 0; h < DH; h++)
                    tma3d(sV + (j & 1) * DH * SPLIT * 64 + h * SPLIT * 64, &tv, h * 64, QML_CAST(int, kvh), row0_of(jb0 + j), &bar_v);
            }
            __syncwarp();
            mbar_wait(&bar_v, j & 1);
            // V rows past the tile's last position up to the end of its key group, where P V stops (P is 0 there; whatever the
            // pool holds must not reach the sum as NaN)
            const uint32_t zk = rw.pos_last + 1 - (jb0 + j) * SPLIT;
            if (zk < QML_CAST(uint32_t, SPLIT))
            {
                const uint32_t ze = (zk + KT - 1) / KT * KT;
                for (uint32_t e = lane; e < (ze - zk) * 8 * DH; e += 32)
                {
                    const uint32_t h = e % DH, k = zk + e / (8 * DH), c = (e / DH) % 8;
                    (QML_PTR_CAST(uint4 *, sV + (j & 1) * DH * SPLIT * 64 + h * SPLIT * 64 + k * 64))[c] = make_uint4(0, 0, 0, 0);
                }
                asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
            }
            __syncwarp();
            if (lane == 0)
                mbar_arrive(&bar_vz);
        }
        return;
    }
    take_regs();
    const int wg = tid >> 7, wi = (tid >> 5) & 3, c = lane & 3;
    const int ra = wg * 64 + wi * 16 + (lane >> 2), rb = ra + 8;
    const int rpos[2] = { QML_CAST(uint32_t, ra) / G < rw.n_tok ? QML_CAST(int, tab.pos0[rw.sq] + rw.i0 + QML_CAST(uint32_t, ra) / G) : -1,
                          QML_CAST(uint32_t, rb) / G < rw.n_tok ? QML_CAST(int, tab.pos0[rw.sq] + rw.i0 + QML_CAST(uint32_t, rb) / G) : -1 };
    if (wg && rw.n_tok * G <= 64)                                         // no rows in this warpgroup: the barriers only
    {
        for (uint32_t j = 0; j < nb; j++)
            mbar_wait(&bar_k, j & 1), mbar_arrive(&bar_kfree), mbar_wait(&bar_vz, j & 1), mbar_arrive(&bar_vfree[j & 1]);
        return;
    }
    float m[2] = { -INFINITY, -INFINITY }, l[2] = { 0.f, 0.f }, o[64];
#pragma unroll
    for (int j = 0; j < 64; j++)
        o[j] = 0.f;
    float al[2] = { 0.f, 0.f };
    uint32_t pa[32], nkp = 0;
    const uint32_t nh = min(jb1 * 2, rw.pos_last / 128 + 1) - jb0 * 2;
    auto norm_scores = [&](float (&s)[64], uint32_t kb) {
            // the half's row maxima in log2 units; on the compare path the scores too, keys past the row's position -inf
            float bm[2] = { -INFINITY, -INFINITY };
            const bool open = rw.n_tok * G >= QML_CAST(uint32_t, TM) && kb + 127 <= tab.pos0[rw.sq] + rw.i0;   // every row sees every key
            if (open)
            {
#pragma unroll
                for (int i = 0; i < 16; i++)
#pragma unroll
                    for (int e = 0; e < 4; e++)
                    {
                        bm[e >> 1] = fmaxf(bm[e >> 1], s[4 * i + e]);
                    }
                bm[0] *= ls2, bm[1] *= ls2;   // ls2 > 0: the maximum of the scaled scores
            }
            else
            {
#pragma unroll
                for (int i = 0; i < 16; i++)
#pragma unroll
                    for (int e = 0; e < 4; e++)
                    {
                        const int col = 8 * i + 2 * c + (e & 1), h = e >> 1;
                        const float v = QML_CAST(int, kb + col) > rpos[h] ? -INFINITY : s[4 * i + e] * ls2;
                        s[4 * i + e] = v, bm[h] = fmaxf(bm[h], v);
                    }
            }
#pragma unroll
            for (int h = 0; h < 2; h++)
            {
                bm[h] = fmaxf(bm[h], __shfl_xor_sync(0xffffffffu, bm[h], 1)), bm[h] = fmaxf(bm[h], __shfl_xor_sync(0xffffffffu, bm[h], 2));
                const float mn = fmaxf(m[h], bm[h]);
                al[h] = m[h] == -INFINITY ? 0.f : exp2f(m[h] - mn);
                m[h] = mn;
            }
            // P = exp2(s - m) as f16 A fragments (key step t = keys 16 t .. 16 t + 15); this thread's part of each row sum
            if (open)
            {
                // the raw scores scaled inside the fused multiply-add; every row has a finite maximum here
#pragma unroll
                for (int t = 0; t < 8; t++)
#pragma unroll
                    for (int q = 0; q < 4; q++)
                    {
                        float pv[2];
#pragma unroll
                        for (int u = 0; u < 2; u++)
                        {
                            const int idx = 8 * t + 2 * q + u, h = (idx & 2) >> 1;
                            asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(pv[u]) : "f"(fmaf(s[idx], ls2, -m[h])));
                            // the sum so far rescaled in the row's first add of the half
                            l[h] = (idx & ~2) == 0 ? fmaf(l[h], al[h], pv[u]) : l[h] + pv[u];
                        }
                        s[8 * t + 2 * q] = pv[0], s[8 * t + 2 * q + 1] = pv[1];
                    }
            }
            else
            {
#pragma unroll
                for (int t = 0; t < 8; t++)
#pragma unroll
                    for (int q = 0; q < 4; q++)
                    {
                        float pv[2];
#pragma unroll
                        for (int u = 0; u < 2; u++)
                        {
                            const int idx = 8 * t + 2 * q + u, h = (idx & 2) >> 1;
                            float x;
                            asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(x) : "f"(s[idx] - m[h]));
                            pv[u] = m[h] == -INFINITY ? 0.f : x;
                            l[h] = (idx & ~2) == 0 ? fmaf(l[h], al[h], pv[u]) : l[h] + pv[u];
                        }
                        s[8 * t + 2 * q] = pv[0], s[8 * t + 2 * q + 1] = pv[1];
                    }
            }
    };
    auto pack_probs = [&](float (&s)[64]) {
#pragma unroll
        for (int t = 0; t < 8; t++)
#pragma unroll
            for (int q = 0; q < 4; q++)
                pa[4 * t + q] = pack_h2(s[8 * t + 2 * q], s[8 * t + 2 * q + 1]);
    };
    mbar_wait(&bar_k, 0);
    {
        float s[64];
        wfence();
#pragma unroll
        for (int k = 0; k < D / 16; k++)
            mma_s128(s, dk(sQ + (k / 4) * TM * 64 + wg * 64 * 64) + 2 * (k % 4), dk(sK + (k / 4) * SPLIT * 64) + 2 * (k % 4), k != 0);
        wcommit();
        wwait0();
        if (nh == 1)
            mbar_arrive(&bar_kfree);
        norm_scores(s, kb0);
        pack_probs(s);
        nkp = min(128u, (rw.pos_last - kb0 + KT) / KT * KT);
    }
#pragma unroll 1
    for (uint32_t hh = 1; hh < nh; hh++)
    {
        const uint32_t j = hh >> 1, hf = hh & 1, kb = kb0 + hh * 128, jp = (hh - 1) >> 1, hfp = (hh - 1) & 1;
        if (!hf)
            mbar_wait(&bar_k, j & 1);
        if (!hfp)
            mbar_wait(&bar_vz, jp & 1);
#pragma unroll
        for (int i = 0; i < 16; i++)
#pragma unroll
            for (int e = 0; e < 4; e++)
                o[4 * i + e] *= al[e >> 1];
        float s[64];
        // S of this half alone; then P V of the half before in flight while the softmax of this half runs
        wfence();
#pragma unroll
        for (int k = 0; k < D / 16; k++)
            mma_s128(s, dk(sQ + (k / 4) * TM * 64 + wg * 64 * 64) + 2 * (k % 4), dk(sK + (k / 4) * SPLIT * 64 + hf * 128 * 64) + 2 * (k % 4), k != 0);
        wcommit();
        wwait0();
        if (hf || hh == nh - 1)
            mbar_arrive(&bar_kfree);
        wfence();
#pragma unroll
        for (int t = 0; t < 8; t++)
            if (QML_CAST(uint32_t, t) * 16 < nkp)
                mma_o(o, pa + 4 * t, dmn(sV + (jp & 1) * DH * SPLIT * 64 + (hfp * 8 + t) * 16 * 64, SPLIT * 128), 1);
        wcommit();
        norm_scores(s, kb);
        wwait0();
        if (hfp)
            mbar_arrive(&bar_vfree[jp & 1]);
        pack_probs(s);
        nkp = min(128u, (rw.pos_last - kb + KT) / KT * KT);
    }
    {
        const uint32_t jp = (nh - 1) >> 1, hfp = (nh - 1) & 1;
        if (!hfp)
            mbar_wait(&bar_vz, jp & 1);
#pragma unroll
        for (int i = 0; i < 16; i++)
#pragma unroll
            for (int e = 0; e < 4; e++)
                o[4 * i + e] *= al[e >> 1];
        wfence();
#pragma unroll
        for (int t = 0; t < 8; t++)
            if (QML_CAST(uint32_t, t) * 16 < nkp)
                mma_o(o, pa + 4 * t, dmn(sV + (jp & 1) * DH * SPLIT * 64 + (hfp * 8 + t) * 16 * 64, SPLIT * 128), 1);
        wcommit();
        wwait0();
    }
    // the rows' sums over the quad, then the output rows: the sink weight, 1 / sum and the gate each in a loop of its own (a
    // launch without sinks and gate runs one multiply per value)
#pragma unroll
    for (int h = 0; h < 2; h++)
        l[h] += __shfl_xor_sync(0xffffffffu, l[h], 1), l[h] += __shfl_xor_sync(0xffffffffu, l[h], 2);
    if (PART)
    {
        // the part's record of each row: maximum, sum, the D sums (part_merge_k)
#pragma unroll
        for (int h = 0; h < 2; h++)
        {
            if (rpos[h] < 0)
                continue;
            float * rec = ws + (((QML_CAST(uint64_t, bt) * p.HKV + kvh) * n_part + blockIdx.z) * TM + (h ? rb : ra)) * (D + 2);
            if (c == 0)
                *QML_PTR_CAST(float2 *, rec) = make_float2(m[h], l[h]);
#pragma unroll
            for (int i = 0; i < 16; i++)
                *QML_PTR_CAST(float2 *, rec + 2 + 2 * c + 8 * i) = make_float2(o[4 * i + 2 * h], o[4 * i + 2 * h + 1]);
        }
        return;
    }
    const uint64_t tok0 = tab.tok[rw.sq] + rw.i0;
    const bool pair = (QML_PTR_CAST(uintptr_t, p.out) & (p.out_f32 ? 7 : 3)) == 0;
#pragma unroll
    for (int h = 0; h < 2; h++)
    {
        const int row = h ? rb : ra;
        if (rpos[h] < 0)
            continue;
        float L = l[h];
        if (p.sinks)
        {
            float ca = 1.f, cb = 0.f;
            sink_merge(p, kvh * G + QML_CAST(uint32_t, row) % G, m[h], L, ca, cb);
#pragma unroll
            for (int i = 0; i < 32; i++)
                o[4 * (i / 2) + 2 * h + (i & 1)] *= ca;
        }
        const float inv = 1.f / L;
        if (p.gate)
        {
            const __half * gt = QML_PTR_CAST(const __half *, p.gate) + ((tok0 + QML_CAST(uint32_t, row) / G) * p.HQ + kvh * G + QML_CAST(uint32_t, row) % G) * D + 2 * c;
#pragma unroll
            for (int i = 0; i < 32; i++)
                o[4 * (i / 2) + 2 * h + (i & 1)] = finish1(o[4 * (i / 2) + 2 * h + (i & 1)], inv, __half2float(gt[8 * (i / 2) + (i & 1)]));
        }
        else
        {
#pragma unroll
            for (int i = 0; i < 32; i++)
                o[4 * (i / 2) + 2 * h + (i & 1)] = __fmul_rn(o[4 * (i / 2) + 2 * h + (i & 1)], inv);
        }
        const uint64_t at = ((tok0 + QML_CAST(uint32_t, row) / G) * p.HQ + kvh * G + QML_CAST(uint32_t, row) % G) * D + 2 * c;
        if (p.out_f32 && pair)
        {
#pragma unroll
            for (int i = 0; i < 16; i++)
                *QML_PTR_CAST(float2 *, QML_PTR_CAST(float *, p.out) + at + 8 * i) = make_float2(o[4 * i + 2 * h], o[4 * i + 2 * h + 1]);
        }
        else if (p.out_f32)
        {
#pragma unroll
            for (int i = 0; i < 32; i++)
                (QML_PTR_CAST(float *, p.out))[at + 8 * (i / 2) + (i & 1)] = o[4 * (i / 2) + 2 * h + (i & 1)];
        }
        else if (pair)
        {
#pragma unroll
            for (int i = 0; i < 16; i++)
            {
                __nv_bfloat162 w;
                w.x = __float2bfloat16_rn(o[4 * i + 2 * h]), w.y = __float2bfloat16_rn(o[4 * i + 2 * h + 1]);
                *QML_PTR_CAST(__nv_bfloat162 *, QML_PTR_CAST(__nv_bfloat16 *, p.out) + at + 8 * i) = w;
            }
        }
        else
        {
#pragma unroll
            for (int i = 0; i < 32; i++)
                (QML_PTR_CAST(__nv_bfloat16 *, p.out))[at + 8 * (i / 2) + (i & 1)] = __float2bfloat16_rn(o[4 * (i / 2) + 2 * h + (i & 1)]);
        }
    }
#else
    __trap();
#endif
}

//------------------------------------------------------------
//Func : part_merge_k
//the records of flash_k<true> to the output rows: per row the parts in key order (running maximum, sum and D sums rescaled as
//merge_k does for split_k's records), then sinks, 1 / sum and gate; one warp per (tile, row, KV head)
//  in: p; tab — 128-row tiles; n_split — parts per tile; ws — the records; tt — tiles (the table's first tt)
// out: none (the output rows)
//------------------------------------------------------------
__global__ void __launch_bounds__(256) part_merge_k(const qml_attention_t p, const atab_t tab, uint32_t n_split, const float * ws, uint32_t tt)
{
    constexpr int RW = 128, PL = D / 32;
    extern __shared__ float fsm[];                             // per warp: fa, fb, fl [n_split] each
    const int lane = threadIdx.x & 31, wi = threadIdx.x >> 5;
    const uint64_t gw = QML_CAST(uint64_t, blockIdx.x) * 8 + wi;
    const uint32_t G = p.HQ / p.HKV;
    const uint32_t kvh = QML_CAST(uint32_t, gw % p.HKV), r = QML_CAST(uint32_t, (gw / p.HKV) % RW), bt = QML_CAST(uint32_t, gw / p.HKV / RW);
    if (bt >= tt)
        return;
    const rows_t rw = block_rows(tab, bt, G, RW);
    const uint32_t ti = r / G;
    if (ti >= rw.n_tok)
        return;
    const uint32_t pos = tab.pos0[rw.sq] + rw.i0 + ti, head = kvh * G + r % G, nz = n_split + 0 * pos;
    const uint64_t tok = tab.tok[rw.sq] + rw.i0 + ti;
    const float * rec0 = ws + (((QML_CAST(uint64_t, bt) * p.HKV + kvh) * n_split) * RW + r) * (D + 2);
    const uint64_t zs = QML_CAST(uint64_t, RW) * (D + 2);
    const uint32_t cap = min(n_split, SPLIT_MAX);
    float * fa = fsm + QML_CAST(size_t, wi) * 3 * cap, * fb = fa + cap, * fl = fb + cap;
    // the splits in chunks of SPLIT_MAX (the shared arrays), in order: the running maximum, L and the columns carried on
    float M = -INFINITY, L = 0.f;
    float A[PL];
#pragma unroll
    for (int j = 0; j < PL; j++)
        A[j] = 0.f;
    for (uint32_t cb = 0; cb < nz; cb += SPLIT_MAX)
    {
        const uint32_t ce = min(nz, cb + SPLIT_MAX);
        // factors: running maximum over the splits in order (exact as a scan), then fa (the total) and fb (the split)
        for (uint32_t c0 = cb; c0 < ce; c0 += 32)
        {
            const uint32_t z = c0 + lane;
            const float m = z < ce ? __ldcg(rec0 + z * zs) : -INFINITY;
            if (z < ce)
                fl[z - cb] = __ldcg(rec0 + z * zs + 1);
            float sc = m;
            for (int o = 1; o < 32; o <<= 1)
            {
                const float x = __shfl_up_sync(0xffffffffu, sc, o);
                if (lane >= o)
                    sc = fmaxf(sc, x);
            }
            sc = fmaxf(sc, M);                                 // the maximum up to z
            float before = __shfl_up_sync(0xffffffffu, sc, 1);
            if (lane == 0)
                before = M;
            if (z < ce)
            {
                fa[z - cb] = before == -INFINITY ? 0.f : exp2f(__fsub_rn(before, sc));
                fb[z - cb] = exp2f(__fsub_rn(m, sc));
            }
            M = __shfl_sync(0xffffffffu, sc, 31);
        }
        __syncwarp();
        if (lane == 0)
            for (uint32_t z = cb; z < ce; z++)
                L = merge1(L, fl[z - cb], fa[z - cb], fb[z - cb]);
        // this lane's columns lane * PL .. through the splits in order
        constexpr int ZB = 8;                                   // splits whose values are loaded before they are merged
        for (uint32_t z0 = cb; z0 < ce; z0 += ZB)
        {
            float2 va[ZB], vc[ZB];                              // a record row is 520 bytes: 8-byte aligned pieces
#pragma unroll
            for (int k = 0; k < ZB; k++)
                if (z0 + k < ce)
                {
                    const float2 * q2 = QML_PTR_CAST(const float2 *, rec0 + (z0 + k) * zs + 2) + 2 * lane;
                    va[k] = __ldcg(q2), vc[k] = __ldcg(q2 + 1);
                }
#pragma unroll
            for (int k = 0; k < ZB; k++)
                if (z0 + k < ce)
                {
                    const float f1 = fa[z0 + k - cb], f2 = fb[z0 + k - cb];
                    A[0] = merge1(A[0], va[k].x, f1, f2), A[1] = merge1(A[1], va[k].y, f1, f2);
                    A[2] = merge1(A[2], vc[k].x, f1, f2), A[3] = merge1(A[3], vc[k].y, f1, f2);
                }
        }
        __syncwarp();
    }
    L = __shfl_sync(0xffffffffu, L, 0);
    float ca = 1.f, cb = 0.f;
    if (p.sinks)
        sink_merge(p, head, M, L, ca, cb);
    const float inv = __frcp_rn(L);
    const __half * gt = p.gate ? QML_PTR_CAST(const __half *, p.gate) + (tok * p.HQ + head) * D : nullptr;
#pragma unroll
    for (int j = 0; j < PL; j++)
    {
        const int c = lane * PL + j;
        const float a = p.sinks ? merge1(A[j], 0.f, ca, cb) : A[j];
        const float o = finish1(a, inv, gt ? __half2float(gt[c]) : NAN);
        if (p.out_f32)
            (QML_PTR_CAST(float *, p.out))[(tok * p.HQ + head) * D + c] = o;
        else
            (QML_PTR_CAST(__nv_bfloat16 *, p.out))[(tok * p.HQ + head) * D + c] = __float2bfloat16_rn(o);
    }
}

//------------------------------------------------------------
//Func : tmap3_u8
//a uint8 3D tensor map (tmap3 for rows of codes: 128-byte swizzle and L2 promotion of 128 bytes, a head's codes being one
//128-byte line of the row; for the rows' scales: neither). With tmap3's promotion of 256 bytes a 128-byte line of a row
//among other layers' rows brings its neighbour too: H200, 32 sequences of 14,080 keys, 48 layers, 201 us a layer against 155
//  in: m (out); base; d0, d1, d2 — dims; s1, s2 — strides of dims 1, 2 (bytes); b0, b1, b2 — box; swizzle — the codes' form
// out: true when encoded
//------------------------------------------------------------
bool tmap3_u8(CUtensorMap * m, const void * base, uint64_t d0, uint64_t d1, uint64_t d2, uint64_t s1, uint64_t s2, uint32_t b0, uint32_t b1, uint32_t b2,
              bool swizzle)
{
    static encode_fn f = [] {
        void * fn = nullptr;
        cudaDriverEntryPointQueryResult q;
        return cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &fn, 12000, cudaEnableDefault, &q) == cudaSuccess &&
                       q == cudaDriverEntryPointSuccess
                   ? QML_PTR_CAST(encode_fn, fn)
                   : nullptr;
    }();
    if (!f)
        return false;
    const cuuint64_t dims[3] = { d0, d1, d2 }, strides[2] = { s1, s2 };
    const cuuint32_t box[3] = { b0, b1, b2 }, es[3] = { 1, 1, 1 };
    return f(m, CU_TENSOR_MAP_DATA_TYPE_UINT8, 3, QML_CONST_CAST(void *, QML_CAST(const void *, base)), dims, strides, box, es, CU_TENSOR_MAP_INTERLEAVE_NONE,
             swizzle ? CU_TENSOR_MAP_SWIZZLE_128B : CU_TENSOR_MAP_SWIZZLE_NONE, swizzle ? CU_TENSOR_MAP_L2_PROMOTION_L2_128B : CU_TENSOR_MAP_L2_PROMOTION_NONE,
             CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS;
}

//------------------------------------------------------------
//Func : code_h2
//two uint8 codes (bytes 0 and 2 of x) as the f16 pair of code - 128, exact: the bits 0x6400 | u are 1024 + u
//  in: x
// out: the pair's bits
//------------------------------------------------------------
__device__ __forceinline__ uint32_t code_h2(uint32_t x)
{
    const uint32_t w = (x & 0x00ff00ffu) | 0x64006400u;
    const __half2 r = __hsub2(*QML_PTR_CAST(const __half2 *, &w), __floats2half2_rn(1152.f, 1152.f));
    return *QML_PTR_CAST(const uint32_t *, &r);
}

constexpr float RVG = 64.f;                         // range_i8_k: gain on p times the key's V scale before its f16 rounding (taken out of the sums)

//------------------------------------------------------------
//Func : range_i8_k
//range_k on K and V rows of codes and scales (qml_attention_t.kv_dtype QML_DTYPE_I8): a tile's K codes and V codes are one
//128-byte box each (half of range_k's bytes), its rows' K and V scales one 16-byte box each. The codes go to the tensor cores
//as the f16 values code - 128 (code_h2, in registers after ldmatrix; the pairing of a row's bytes makes a lane's Q
//fragments and output dims the pairs (2 g, 2 g + 1) in place of range_k's (g, g + 8)); S of a key is the sum times the
//key's K scale, and p of a key carries its V scale into P V (times RVG, taken out of the output and the records). The walk
//over the tiles, the records and the block numbers are range_k's (range_merge_k reads them)
//  in: tk, tv — uint8 maps (D, HKV, rows) with boxes of RT rows; tks, tvs — uint8 maps (16, 1, rows) of the rows' scales with
//      boxes of RT rows; p; dev; n; rows_per_slot; ls2; NB; ws — as range_k
// out: none (output rows of whole units, records, block numbers)
//------------------------------------------------------------
__global__ void __launch_bounds__(NTD) range_i8_k(const __grid_constant__ CUtensorMap tk, const __grid_constant__ CUtensorMap tv,
                                                  const __grid_constant__ CUtensorMap tks, const __grid_constant__ CUtensorMap tvs, const qml_attention_t p,
                                                  const uint32_t * dev, uint32_t n, uint32_t rows_per_slot, float ls2, uint32_t NB, float * ws)
{
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
    constexpr int DT = D / 16, T = RT, KW = T / 16, CT = 256;
    extern __shared__ uint8_t dsm[];
    const int tid = threadIdx.x, lane = tid & 31, wi = tid >> 5, g = lane >> 2, t = lane & 3;
    const uint32_t HKV = p.HKV, G = p.HQ / HKV, b = blockIdx.x;
    qml_tensor_griddep_wait();
    uint8_t * Ks = QML_PTR_CAST(uint8_t *, (QML_PTR_CAST(uintptr_t, dsm) + 1023) & ~QML_CAST(uintptr_t, 1023));   // [RNS][RT][D] codes as TMA writes the boxes
    uint8_t * Vs = Ks + RNS * T * D;                                         // likewise
    __half * sS = QML_PTR_CAST(__half *, Vs + RNS * T * D);                  // [RNS][2][RT][8] the rows' K scales, V scales (one per KV head)
    __half * sP = sS + RNS * 2 * T * 8;                                      // [RT keys][8 heads] p of the tile times the key's V scale
    float * sM = QML_PTR_CAST(float *, sP + T * 8), * sL = sM + 64;          // [8 warps][8 heads] maxima, sums of p
    uint32_t * sT = QML_PTR_CAST(uint32_t *, sL + 64);                       // [n + 1] tiles of the sequences before each one
    __half * sQ = QML_PTR_CAST(__half *, QML_PTR_CAST(uint8_t *, sT) + ((MAXS + 1) * 4 + 15) / 16 * 16);   // [RNS][8][D] Q rows of the unit whose part starts at the slot's tile
    uint64_t * bar = QML_PTR_CAST(uint64_t *, sQ + RNS * 8 * D);             // [RNS] arrival of a slot's codes and scales
    if (tid < QML_CAST(int, n))
        sT[tid + 1] = dev[2 * tid + 1] / T + 1;
    __syncthreads();
    if (tid == 0)
    {
        for (int e = 0; e < RNS; e++)
            mbar_init(&bar[e], 1);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        uint32_t a = 0;
        sT[0] = 0;
        for (uint32_t s = 1; s <= n; s++)
            a += sT[s], sT[s] = a;
    }
    __syncthreads();
    const uint64_t TT = QML_CAST(uint64_t, HKV) * sT[n];
    const uint32_t NBe = TT < NB ? QML_CAST(uint32_t, TT) : NB;
    if (b >= NBe)
        return;
    const uint32_t lo = QML_CAST(uint32_t, b * TT / NBe), nb = QML_CAST(uint32_t, (b + 1) * TT / NBe) - lo;
    uint32_t * fl = QML_PTR_CAST(uint32_t *, ws + QML_CAST(uint64_t, NB + n * HKV) * RL);
    auto cur_at = [&](uint32_t gt) {
        uint32_t a = 0, z = n;
        while (z - a > 1)
        {
            const uint32_t mid = (a + z) / 2;
            if (HKV * sT[mid] <= gt)
                a = mid;
            else
                z = mid;
        }
        cur_t c;
        c.sq = a, c.nt = sT[a + 1] - sT[a], c.pos = dev[2 * a + 1];
        const uint32_t r = gt - HKV * sT[a];
        c.kvh = r / c.nt, c.lt = r % c.nt;
        return c;
    };
    auto cur_next = [&](cur_t & c) {
        if (++c.lt < c.nt)
            return;
        c.lt = 0;
        if (++c.kvh < HKV)
            return;
        c.kvh = 0;
        if (++c.sq < n)
            c.nt = sT[c.sq + 1] - sT[c.sq], c.pos = dev[2 * c.sq + 1];
    };
    cur_t c = cur_at(lo);
    if (tid >= CT)
    {
        // the cursor's tile into slot i mod RNS (codes of the unit's KV head, the rows' scales of every head), with the Q rows
        // of a unit whose part starts there; the cursor moves on. Rows past the position: their codes are finite values and
        // their p is 0, their scales are not read
        auto load = [&](uint32_t i) {
            const uint32_t sl = i % RNS;
            if (lane == 0)
            {
                const uint32_t slot = dev[2 * c.sq], k0 = c.lt * T;
                const int row = p.blk ? QML_CAST(int, p.blk[QML_CAST(uint64_t, slot) * p.blk_per_slot + k0 / SPLIT] + k0 % SPLIT) : QML_CAST(int, slot * rows_per_slot + k0);
                mbar_expect(&bar[sl], 2 * T * D + 2 * T * 16);
                tma3d(Ks + sl * T * D, &tk, 0, QML_CAST(int, c.kvh), row, &bar[sl]);
                tma3d(Vs + sl * T * D, &tv, 0, QML_CAST(int, c.kvh), row, &bar[sl]);
                tma3d(sS + sl * 2 * T * 8, &tks, 0, 0, row, &bar[sl]);
                tma3d(sS + sl * 2 * T * 8 + T * 8, &tvs, 0, 0, row, &bar[sl]);
            }
            if (i == 0 || c.lt == 0)
            {
                const char * qs = QML_PTR_CAST(const char *, p.q) + (QML_CAST(uint64_t, c.sq) * p.HQ + c.kvh * G) * D * 2;
                for (int e = lane; e < QML_CAST(int, G) * (D / 8); e += 32)
                    cp_async16(sQ + sl * 8 * D + e * 8, qs + e * 16);
            }
            asm volatile("cp.async.commit_group;\n" ::);
            cur_next(c);
        };
        uint32_t newest = 0;
        for (uint32_t i = 0; i < QML_CAST(uint32_t, RNS) && i < nb; i++)
            load(i), newest = i;
        for (uint32_t i = 0; i < nb; i++)
        {
            switch (newest - i)
            {
                case 0: asm volatile("cp.async.wait_group 0;\n" ::); break;
                case 1: asm volatile("cp.async.wait_group 1;\n" ::); break;
                default: asm volatile("cp.async.wait_group 2;\n" ::); break;
            }
            mbar_wait(&bar[i % RNS], (i / RNS) & 1);
            __syncthreads();
            if (i >= 1 && i + RNS - 1 < nb)
                load(i + RNS - 1), newest = i + RNS - 1;
        }
        return;
    }
    uint32_t qb[DT][2], lt0 = 0;
    float m[2] = { -INFINITY, -INFINITY }, l[2] = { 0.f, 0.f }, o[4] = { 0.f, 0.f, 0.f, 0.f };
    bool head = true;
    const int mi = lane >> 3, mr = lane & 7;
    for (uint32_t i = 0; i < nb; i++)
    {
        __syncthreads();
        const uint8_t * Kt = Ks + (i % RNS) * T * D, * Vt = Vs + (i % RNS) * T * D;
        const __half * kS = sS + (i % RNS) * 2 * T * 8 + c.kvh, * vS = kS + T * 8;   // a key's scale of this unit's KV head: [key * 8]
        if (head)
        {
            const uint16_t * qh = QML_PTR_CAST(const uint16_t *, sQ + (i % RNS) * 8 * D + (g < QML_CAST(int, G) ? g : 0) * D);
            for (int j = 0; j < DT; j++)
            {
                const uint16_t * h = qh + j * 16 + 4 * t;
                qb[j][0] = g < QML_CAST(int, G) ? (QML_CAST(uint32_t, h[0]) | (QML_CAST(uint32_t, h[2]) << 16)) : 0u;
                qb[j][1] = g < QML_CAST(int, G) ? (QML_CAST(uint32_t, h[1]) | (QML_CAST(uint32_t, h[3]) << 16)) : 0u;
            }
            m[0] = m[1] = -INFINITY, l[0] = l[1] = 0.f, o[0] = o[1] = o[2] = o[3] = 0.f;
            lt0 = c.lt, head = false;
        }
        const uint32_t k0 = c.lt * T, pos = c.pos;
        // the sums over the codes of this warp's 16 keys (32 dims a load), then each key's K scale; the warp's maximum per head
        float s4[4] = { 0.f, 0.f, 0.f, 0.f };
        for (int kk = 0; kk < DT / 2; kk++)
        {
            uint32_t r[4];
            const int row = wi * 16 + (mi & 1) * 8 + mr, ch = kk * 2 + (mi >> 1);
            ldsm_x4(Kt + row * D + ((ch ^ (row & 7)) << 4), r);
            const uint32_t a0[4] = { code_h2(r[0]), code_h2(r[1]), code_h2(r[0] >> 8), code_h2(r[1] >> 8) };
            mma_f16(s4, a0, qb[2 * kk]);
            const uint32_t a1[4] = { code_h2(r[2]), code_h2(r[3]), code_h2(r[2] >> 8), code_h2(r[3] >> 8) };
            mma_f16(s4, a1, qb[2 * kk + 1]);
        }
        float wm[2] = { -INFINITY, -INFINITY };
        for (int e = 0; e < 4; e++)
        {
            const uint32_t kl = wi * 16 + g + 8 * (e >> 1);
            s4[e] = k0 + kl > pos ? -INFINITY : s4[e] * ls2 * __half2float(kS[kl * 8]);
            wm[e & 1] = fmaxf(wm[e & 1], s4[e]);
        }
        for (int hh = 0; hh < 2; hh++)
        {
            for (int x = 4; x < 32; x <<= 1)
                wm[hh] = fmaxf(wm[hh], __shfl_xor_sync(0xffffffffu, wm[hh], x));
            if (g == 0)
                sM[wi * 8 + 2 * t + hh] = wm[hh];
        }
        asm volatile("bar.sync 1, 256;\n" ::);
        float f[2], ps[2] = { 0.f, 0.f };
        for (int hh = 0; hh < 2; hh++)
        {
            float mn = m[hh];
            for (int w = 0; w < KW; w++)
                mn = fmaxf(mn, sM[w * 8 + 2 * t + hh]);
            const float d = m[hh] - mn;
            asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(f[hh]) : "f"(d));
            m[hh] = mn;
        }
        for (int e = 0; e < 4; e++)
        {
            float pv;
            const uint32_t kl = wi * 16 + g + 8 * (e >> 1);
            const float d = s4[e] - m[e & 1];
            asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(pv) : "f"(d));
            sP[kl * 8 + 2 * t + (e & 1)] = __float2half_rn(k0 + kl > pos ? 0.f : pv * (RVG * __half2float(vS[kl * 8])));
            ps[e & 1] += pv;
        }
        for (int hh = 0; hh < 2; hh++)
        {
            for (int x = 4; x < 32; x <<= 1)
                ps[hh] += __shfl_xor_sync(0xffffffffu, ps[hh], x);
            if (g == 0)
                sL[wi * 8 + 2 * t + hh] = ps[hh];
        }
        asm volatile("bar.sync 1, 256;\n" ::);
        if (wi == 0 && g == 0)
            for (int hh = 0; hh < 2; hh++)
            {
                float a = 0.f;
                for (int w = 0; w < KW; w++)
                    a += sL[w * 8 + 2 * t + hh];
                l[hh] = l[hh] * f[hh] + a;
            }
        for (int e = 0; e < 4; e++)
            o[e] *= f[e & 1];
        // P V: this warp's 16 output dims (mma row g: dim 2 g, row g + 8: dim 2 g + 1) over the tile's keys, 32 keys a load
        for (int kt = 0; kt < T / 32; kt++)
        {
            uint32_t r[4];
            const int row = kt * 32 + mi * 8 + mr;
            ldsm_x4_t(Vt + row * D + ((wi ^ (row & 7)) << 4), r);
            for (int h2 = 0; h2 < 2; h2++)
            {
                const int kr = kt * 32 + h2 * 16 + 2 * t;
                const __half2 h0 = __halves2half2(sP[kr * 8 + g], sP[(kr + 1) * 8 + g]), h1 = __halves2half2(sP[(kr + 8) * 8 + g], sP[(kr + 9) * 8 + g]);
                const uint32_t pb[2] = { *QML_PTR_CAST(const uint32_t *, &h0), *QML_PTR_CAST(const uint32_t *, &h1) };
                const uint32_t a[4] = { code_h2(r[2 * h2]), code_h2(r[2 * h2] >> 8), code_h2(r[2 * h2 + 1]), code_h2(r[2 * h2 + 1] >> 8) };
                mma_f16(o, a, pb);
            }
        }
        if (c.lt + 1 == c.nt || i + 1 == nb)                                 // the part ends: output of a whole unit, a record otherwise
        {
            const uint32_t u = c.sq * HKV + c.kvh;
            if (lt0 == 0 && c.lt + 1 == c.nt)
            {
                asm volatile("bar.sync 1, 256;\n" ::);
                if (wi == 0 && g == 0)
                    sL[2 * t] = l[0], sL[2 * t + 1] = l[1];
                asm volatile("bar.sync 1, 256;\n" ::);
                for (int e = 0; e < 4; e++)
                {
                    const int h = 2 * t + (e & 1);
                    if (h >= QML_CAST(int, G))
                        continue;
                    const uint64_t at = (QML_CAST(uint64_t, u) * G + h) * D + wi * 16 + 2 * g + (e >> 1);
                    const float v = o[e] * (1.f / RVG) * __frcp_rn(sL[h]);
                    if (p.out_f32)
                        (QML_PTR_CAST(float *, p.out))[at] = v;
                    else
                        (QML_PTR_CAST(__nv_bfloat16 *, p.out))[at] = __float2bfloat16_rn(v);
                }
            }
            else
            {
                float * r = ws + QML_CAST(uint64_t, b + u) * RL;
                for (int e = 0; e < 4; e++)
                    r[(2 * t + (e & 1)) * (D + 2) + wi * 16 + 2 * g + (e >> 1)] = o[e] * (1.f / RVG);
                if (wi == 0 && g == 0)
                    for (int hh = 0; hh < 2; hh++)
                        r[(2 * t + hh) * (D + 2) + D] = m[hh], r[(2 * t + hh) * (D + 2) + D + 1] = l[hh];
            }
            if (tid == 0)
            {
                if (lt0 == 0)
                    fl[2 * u] = b;
                if (c.lt + 1 == c.nt)
                    fl[2 * u + 1] = b;
            }
            head = true;
        }
        cur_next(c);
    }
#else
    __trap();
#endif
}

//------------------------------------------------------------
//Func : mma_s64
//S (+)= Q K^T of 64 keys for one 16-wide K step: wgmma m64n64k16 f32 += f16 x f16, A and B from shared memory (K-major)
//  in: s (in/out) — 32 accumulators; da, db; acc — 0 starts the sum
// out: none
//------------------------------------------------------------
__device__ __forceinline__ void mma_s64(float * s, uint64_t da, uint64_t db, uint32_t acc)
{
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %34, 0;\n"
                 "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31},"
                 " %32, %33, p, 1, 1, 0, 0;\n}"
                 : "+f"(s[0]), "+f"(s[1]), "+f"(s[2]), "+f"(s[3]), "+f"(s[4]), "+f"(s[5]), "+f"(s[6]), "+f"(s[7]), "+f"(s[8]), "+f"(s[9]), "+f"(s[10]),
                   "+f"(s[11]), "+f"(s[12]), "+f"(s[13]), "+f"(s[14]), "+f"(s[15]), "+f"(s[16]), "+f"(s[17]), "+f"(s[18]), "+f"(s[19]), "+f"(s[20]),
                   "+f"(s[21]), "+f"(s[22]), "+f"(s[23]), "+f"(s[24]), "+f"(s[25]), "+f"(s[26]), "+f"(s[27]), "+f"(s[28]), "+f"(s[29]), "+f"(s[30]),
                   "+f"(s[31])
                 : "l"(da), "l"(db), "r"(acc));
#endif
}

//------------------------------------------------------------
//Func : wide_rows / wide_slots
//  in: DD — head width (256 or 512)
// out: rows of a wide_k block (256: 128 rows, a warpgroup's 64 each; 512: 64 rows both warpgroups take, each half the
//      output columns); K and V tile slots in shared memory (256: 2, 512: 1)
//------------------------------------------------------------
__host__ __device__ constexpr int wide_rows(int DD)
{
    return DD == 256 ? 128 : 64;
}
__host__ __device__ constexpr int wide_slots(int DD)
{
    return DD == 256 ? 2 : 1;
}
constexpr int WKB = 64;                             // wide_k: keys per block
constexpr int NTW2 = 384;                           // wide_k: 2 compute warpgroups (240 registers a thread) + a loader warpgroup (24)

//------------------------------------------------------------
//Func : mbar_test
//  in: b; ph — phase
// out: true when the phase is complete (no wait)
//------------------------------------------------------------
__device__ __forceinline__ bool mbar_test(uint64_t * b, uint32_t ph)
{
    uint32_t r;
    asm volatile("{\n.reg .pred p;\nmbarrier.test_wait.parity.shared::cta.b64 p, [%1], %2;\nselp.u32 %0, 1, 0, p;\n}" : "=r"(r) : "r"(sa(b)), "r"(ph) : "memory");
    return r != 0;
}

//------------------------------------------------------------
//Func : wide_k
//any_order prefill attention of head width 256 or 512 (Gemma 4's sliding-window and full layers, Qwen3.5 / Qwen4's full
//layers) with a sliding window, a ring of the window's own K and V pools, a V pool of its own, sinks and the output gate:
//one block of wide_rows(DD) rows of one KV head over its keys in 64-key blocks with a running maximum (sums in any order), as
//flash_k: S = Q K^T by WGMMA m64n64k16 (A and B from shared memory), the scores masked outside each row's keys (past its
//position, before its window) and made weights in registers, P V by WGMMA m64n128k16 (P from registers) issued after the next
//block's S, so the next block's softmax runs while it does. DD 256: warpgroup w takes rows 64 w .. + 63, all 256 output columns;
//DD 512: both warpgroups take the block's 64 rows (S twice), warpgroup w the output columns 256 w .. + 255 (the 128 sums a
//thread holds either way). Warp 8 loads Q, K and V by TMA, each K or V block as soon as its slot is free (both barriers
//polled: a K block never waits behind a V block); the compute warps zero the V rows of keys no row of the block sees before
//its P V (the first block's below the window, the last block's past the last position: P is 0 there, the pool may hold
//anything). Warps 9 - 11 only give their registers: the compute warps take 240 a thread (setmaxnreg; 9 warps without it
//leave 168 a thread, three warps on one quarter of the SM, and the 128 sums spill)
//  in: tq — Q in boxes of 64 dims x G heads x rows / G tokens; tk, tv — K / V in boxes of 64 dims x 1 head x 64 rows; p; tab —
//      tiles of wide_rows(DD) rows; rows_per_slot; ls2 — score scale times log2 e; top — tiles of the launch (grid y counts down)
// out: none (the output rows)
//------------------------------------------------------------
template <int DD>
__global__ void __launch_bounds__(NTW2, 1) wide_k(const __grid_constant__ CUtensorMap tq, const __grid_constant__ CUtensorMap tk,
                                                   const __grid_constant__ CUtensorMap tv, const qml_attention_t p, const atab_t tab,
                                                   uint32_t rows_per_slot, float ls2, uint32_t top)
{
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
    constexpr int DH = DD / 64, TR = wide_rows(DD), NS = wide_slots(DD), KB = WKB;
    qml_tensor_griddep_wait();
    extern __shared__ uint8_t dsm[];
    __half * sQ = QML_PTR_CAST(__half *, (QML_PTR_CAST(uintptr_t, dsm) + 1023) & ~QML_CAST(uintptr_t, 1023));   // DH x [TR][64]
    __half * sK = sQ + DH * TR * 64;                                         // NS x DH x [KB][64]
    __half * sV = sK + NS * DH * KB * 64;                                    // NS x DH x [KB][64]
    __shared__ __align__(8) uint64_t bar_q, bar_k[NS], bar_v[NS], bar_kfree[NS], bar_vfree[NS];
    const int tid = threadIdx.x, lane = tid & 31;
    const uint32_t G = p.HQ / p.HKV, kvh = blockIdx.x;
    const uint32_t bt = top - 1 - blockIdx.y;
    const rows_t rw = block_rows(tab, bt, G, TR);
    const uint32_t pos_first = tab.pos0[rw.sq] + rw.i0;
    auto lo_of = [&](uint32_t pos) { return p.window && pos + 1 > p.window ? pos + 1 - p.window : 0u; };
    const uint32_t klo = lo_of(pos_first), jb0 = klo / KB, nb = rw.pos_last / KB + 1 - jb0;
    if (tid == 0)
    {
        mbar_init(&bar_q, 1);
        for (int s = 0; s < NS; s++)
            mbar_init(&bar_k[s], 1), mbar_init(&bar_v[s], 1), mbar_init(&bar_kfree[s], 256), mbar_init(&bar_vfree[s], 256);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();
    const uint32_t slot = tab.slot[rw.sq];
    // the pool row of a 64-key block's first key: the ring's (a multiple of 64 rows: a block never wraps), an identity
    // block's (256 keys: a block never crosses one), or the slot's
    auto row_of = [&](uint32_t kb) {
        return p.ring ? QML_CAST(int, slot * rows_per_slot + kb % p.ring)
             : p.blk  ? QML_CAST(int, p.blk[QML_CAST(uint64_t, slot) * p.blk_per_slot + kb / 256] + kb % 256)
                      : QML_CAST(int, slot * rows_per_slot + kb);
    };
    if (tid >= 256)
    {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
        asm volatile("setmaxnreg.dec.sync.aligned.u32 24;" ::: "memory");
#endif
        // warp 8: Q, then each K and V block as soon as its slot is free
        if (tid < 288 && lane == 0)
        {
            mbar_expect(&bar_q, DH * TR * 128);
            for (int h = 0; h < DH; h++)
                tma3d(sQ + h * TR * 64, &tq, h * 64, QML_CAST(int, kvh * G), QML_CAST(int, tab.tok[rw.sq] + rw.i0), &bar_q);
            uint32_t jk = 0, jv = 0;
            while (jk < nb || jv < nb)
            {
                if (jk < nb && (jk < QML_CAST(uint32_t, NS) || mbar_test(&bar_kfree[jk % NS], (jk / NS - 1) & 1)))
                {
                    const uint32_t s = jk % NS;
                    mbar_expect(&bar_k[s], DH * KB * 128);
                    for (int h = 0; h < DH; h++)
                        tma3d(sK + (s * DH + h) * KB * 64, &tk, h * 64, QML_CAST(int, kvh), row_of((jb0 + jk) * KB), &bar_k[s]);
                    jk++;
                }
                if (jv < nb && jv < jk && (jv < QML_CAST(uint32_t, NS) || mbar_test(&bar_vfree[jv % NS], (jv / NS - 1) & 1)))
                {
                    const uint32_t s = jv % NS;
                    mbar_expect(&bar_v[s], DH * KB * 128);
                    for (int h = 0; h < DH; h++)
                        tma3d(sV + (s * DH + h) * KB * 64, &tv, h * 64, QML_CAST(int, kvh), row_of((jb0 + jv) * KB), &bar_v[s]);
                    jv++;
                }
            }
        }
        return;
    }
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
    asm volatile("setmaxnreg.inc.sync.aligned.u32 240;" ::: "memory");
#endif
    const int wg = tid >> 7, wi = (tid >> 5) & 3, c = lane & 3;
    const int r0 = DD == 256 ? wg * 64 : 0, cb = DD == 256 ? 0 : wg * 4;   // this warpgroup's first row; first V box (64 columns)
    const int ra = r0 + wi * 16 + (lane >> 2), rb = ra + 8;
    int rpos[2], rlo[2];
#pragma unroll
    for (int h = 0; h < 2; h++)
    {
        const uint32_t r = QML_CAST(uint32_t, h ? rb : ra);
        rpos[h] = r / G < rw.n_tok ? QML_CAST(int, pos_first + r / G) : -1;
        rlo[h] = rpos[h] < 0 ? 0 : QML_CAST(int, lo_of(QML_CAST(uint32_t, rpos[h])));
    }
    // V block j in shared memory; the rows of keys no row of the block sees zeroed by both warpgroups (the first block's below
    // the window, the last block's past the last position), then a barrier of the 256 compute threads
    auto v_ready = [&](uint32_t j) {
        const uint32_t sl = j % NS, kb = (jb0 + j) * KB;
        mbar_wait(&bar_v[sl], (j / NS) & 1);
        const uint32_t z0 = klo > kb ? klo - kb : 0, z1 = rw.pos_last + 1 - kb;    // rows z0 .. z1 - 1 are seen
        if (z0 || z1 < QML_CAST(uint32_t, KB))
        {
            for (uint32_t e = QML_CAST(uint32_t, tid); e < QML_CAST(uint32_t, KB) * 8 * DH; e += 256)
            {
                const uint32_t r = e / (8 * DH), h = (e / 8) % DH, cc = e % 8;
                if (r < z0 || r >= z1)
                    (QML_PTR_CAST(uint4 *, sV + (sl * DH + h) * KB * 64 + r * 64))[cc] = make_uint4(0, 0, 0, 0);
            }
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
            asm volatile("bar.sync 1, 256;" ::: "memory");
        }
    };
    if (DD == 256 && wg && rw.n_tok * G <= 64)                            // no rows in this warpgroup: the barriers only
    {
        for (uint32_t j = 0; j < nb; j++)
        {
            mbar_wait(&bar_k[j % NS], (j / NS) & 1), mbar_arrive(&bar_kfree[j % NS]);
            v_ready(j), mbar_arrive(&bar_vfree[j % NS]);
        }
        return;
    }
    const bool full = rw.n_tok * G == QML_CAST(uint32_t, TR);
    const uint32_t lo_last = lo_of(rw.pos_last);
    float m[2] = { -INFINITY, -INFINITY }, l[2] = { 0.f, 0.f }, o[128];
#pragma unroll
    for (int j = 0; j < 128; j++)
        o[j] = 0.f;
    float al[2] = { 0.f, 0.f };
    uint32_t pa[16], nkp = 0;
    auto scores = [&](float (&s)[32], uint32_t j) {
        const uint32_t sl = j % NS;
        wfence();
#pragma unroll
        for (int k = 0; k < DD / 16; k++)
            mma_s64(s, dk(sQ + (k / 4) * TR * 64 + r0 * 64) + 2 * (k % 4), dk(sK + (sl * DH + k / 4) * KB * 64) + 2 * (k % 4), k != 0);
        wcommit();
    };
    auto norm_scores = [&](float (&s)[32], uint32_t kb) {
        float bm[2] = { -INFINITY, -INFINITY };
        const bool open = full && kb + KB - 1 <= pos_first && kb >= lo_last;   // every row sees every key of the block
        if (open)
        {
#pragma unroll
            for (int i = 0; i < 32; i++)
                bm[(i >> 1) & 1] = fmaxf(bm[(i >> 1) & 1], s[i]);
            bm[0] *= ls2, bm[1] *= ls2;
        }
        else
        {
#pragma unroll
            for (int i = 0; i < 8; i++)
#pragma unroll
                for (int e = 0; e < 4; e++)
                {
                    const int key = QML_CAST(int, kb) + 8 * i + 2 * c + (e & 1), h = e >> 1;
                    const float v = key > rpos[h] || key < rlo[h] ? -INFINITY : s[4 * i + e] * ls2;
                    s[4 * i + e] = v, bm[h] = fmaxf(bm[h], v);
                }
        }
#pragma unroll
        for (int h = 0; h < 2; h++)
        {
            bm[h] = fmaxf(bm[h], __shfl_xor_sync(0xffffffffu, bm[h], 1)), bm[h] = fmaxf(bm[h], __shfl_xor_sync(0xffffffffu, bm[h], 2));
            const float mn = fmaxf(m[h], bm[h]);
            al[h] = m[h] == -INFINITY ? 0.f : exp2f(m[h] - mn);
            m[h] = mn;
            l[h] *= al[h];
        }
#pragma unroll
        for (int i = 0; i < 32; i++)
        {
            const int h = (i >> 1) & 1;
            float x;
            if (open)
                asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(x) : "f"(fmaf(s[i], ls2, -m[h])));
            else
            {
                asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(x) : "f"(s[i] - m[h]));
                x = m[h] == -INFINITY ? 0.f : x;
            }
            s[i] = x, l[h] += x;
        }
    };
    auto pack_probs = [&](float (&s)[32]) {
#pragma unroll
        for (int t = 0; t < 4; t++)
#pragma unroll
            for (int q = 0; q < 4; q++)
                pa[4 * t + q] = pack_h2(s[8 * t + 2 * q], s[8 * t + 2 * q + 1]);
    };
    auto values = [&](uint32_t j) {
        const uint32_t sl = j % NS;
        wfence();
#pragma unroll
        for (int t = 0; t < 4; t++)
            if (QML_CAST(uint32_t, t) * 16 < nkp)
#pragma unroll
                for (int hf = 0; hf < 2; hf++)
                    mma_o(o + 64 * hf, pa + 4 * t, dmn(sV + (sl * DH + cb + 2 * hf) * KB * 64 + t * 16 * 64, KB * 128), 1);
        wcommit();
    };
    auto rescale = [&]() {
#pragma unroll
        for (int i = 0; i < 128; i++)
            o[i] *= al[(i >> 1) & 1];
    };
    mbar_wait(&bar_q, 0);
    mbar_wait(&bar_k[0], 0);
    {
        float s[32];
        scores(s, 0);
        wwait0();
        mbar_arrive(&bar_kfree[0]);
        norm_scores(s, jb0 * KB);
        pack_probs(s);
        nkp = min(QML_CAST(uint32_t, KB), (rw.pos_last + 1 - jb0 * KB + 15) / 16 * 16);
    }
#pragma unroll 1
    for (uint32_t j = 1; j < nb; j++)
    {
        const uint32_t kb = (jb0 + j) * KB;
        mbar_wait(&bar_k[j % NS], (j / NS) & 1);
        v_ready(j - 1);
        rescale();
        float s[32];
        // S of this block alone; then P V of the block before in flight while this block's softmax runs
        scores(s, j);
        wwait0();
        mbar_arrive(&bar_kfree[j % NS]);
        values(j - 1);
        norm_scores(s, kb);
        wwait0();
        mbar_arrive(&bar_vfree[(j - 1) % NS]);
        pack_probs(s);
        nkp = min(QML_CAST(uint32_t, KB), (rw.pos_last + 1 - kb + 15) / 16 * 16);
    }
    v_ready(nb - 1);
    rescale();
    values(nb - 1);
    wwait0();
#pragma unroll
    for (int h = 0; h < 2; h++)
        l[h] += __shfl_xor_sync(0xffffffffu, l[h], 1), l[h] += __shfl_xor_sync(0xffffffffu, l[h], 2);
    const uint64_t tok0 = tab.tok[rw.sq] + rw.i0;
#pragma unroll
    for (int h = 0; h < 2; h++)
    {
        const int row = h ? rb : ra;
        if (rpos[h] < 0)
            continue;
        const uint32_t head = kvh * G + QML_CAST(uint32_t, row) % G;
        float L = l[h];
        if (p.sinks)
        {
            float ca = 1.f, cbs = 0.f;
            sink_merge(p, head, m[h], L, ca, cbs);
#pragma unroll
            for (int i = 0; i < 64; i++)
                o[4 * (i / 2) + 2 * h + (i & 1)] *= ca;
        }
        const float inv = 1.f / L;
        const uint64_t at = ((tok0 + QML_CAST(uint32_t, row) / G) * p.HQ + head) * DD + cb * 64 + 2 * c;
        const __half * gt = p.gate ? QML_PTR_CAST(const __half *, p.gate) + at : nullptr;
#pragma unroll
        for (int i = 0; i < 32; i++)
        {
            const uint32_t col = 128 * (i / 16) + 8 * (i % 16);           // o[4 i + 2 h + 0, 1]: columns col, col + 1
            float v0 = o[4 * i + 2 * h] * inv, v1 = o[4 * i + 2 * h + 1] * inv;
            if (gt)
                v0 = finish1(o[4 * i + 2 * h], inv, __half2float(gt[col])), v1 = finish1(o[4 * i + 2 * h + 1], inv, __half2float(gt[col + 1]));
            if (p.out_f32)
                *QML_PTR_CAST(float2 *, QML_PTR_CAST(float *, p.out) + at + col) = make_float2(v0, v1);
            else
            {
                __nv_bfloat162 w;
                w.x = __float2bfloat16_rn(v0), w.y = __float2bfloat16_rn(v1);
                *QML_PTR_CAST(__nv_bfloat162 *, QML_PTR_CAST(__nv_bfloat16 *, p.out) + at + col) = w;
            }
        }
    }
#else
    __trap();
#endif
}

//------------------------------------------------------------
//Func : wide_ok
//the shapes wide_k takes: any_order, head width 256 or 512, query heads a multiple of the KV heads (a divisor of 64 a KV
//head), a window with or without a ring of its own K and V pools (a multiple of 64 rows past the window, no identity
//blocks), V in the pool or a pool of its own, f16 rows; no V inside the K row or int8 output
//  in: p
// out: true when taken
//------------------------------------------------------------
bool wide_ok(const qml_attention_t * p)
{
    return p && p->any_order && (p->D == 256 || p->D == 512) && p->HQ && p->HKV && p->HQ % p->HKV == 0 && 64 % (p->HQ / p->HKV) == 0 && !p->Dv &&
           p->kv_dtype != QML_DTYPE_I8 && !p->out_q && p->bpt && p->span % p->bpt == 0 && p->bpt % 16 == 0 && p->k_off % 16 == 0 && p->v_off % 16 == 0 &&
           !(p->blk && (!p->blk_per_slot || p->ring)) && (!p->ring || (p->window && p->ring > p->window && p->ring % WKB == 0)) &&
           QML_PTR_CAST(uintptr_t, p->pool) % 16 == 0 && QML_PTR_CAST(uintptr_t, p->v_pool) % 16 == 0 && QML_PTR_CAST(uintptr_t, p->q) % 16 == 0 && p->out &&
           QML_PTR_CAST(uintptr_t, p->out) % 8 == 0;
}

//------------------------------------------------------------
//Func : wide_run
//wide_k over the sequences of a call (wide_ok), the sequences ordered by their last positions so the tiles with the most key
//blocks start first
//  in: p; seqs, n_seqs; st
// out: status
//------------------------------------------------------------
template <int DD>
qml_tensor_status_t wide_run(const qml_attention_t * p, const qml_tensor_seq_pos_t * seqs, uint32_t n_seqs, cudaStream_t st)
{
    constexpr int TR = wide_rows(DD), NS = wide_slots(DD), DH = DD / 64;
    const uint32_t G = p->HQ / p->HKV, rows_per_slot = QML_CAST(uint32_t, p->span / p->bpt);
    const uint64_t kv = QML_CAST(uint64_t, p->HKV) * DD * 2;
    if (!seqs || !n_seqs || n_seqs > QML_CAST(uint32_t, MAXS) || p->k_off + kv > p->bpt || p->v_off + kv > p->bpt ||
        QML_CAST(uint64_t, p->n_slots) * p->span > p->pool_bytes)
        return QML_TENSOR_E_ARG;
    for (uint32_t s = 0; s < n_seqs; s++)
        if (!seqs[s].n_tokens || seqs[s].slot >= p->n_slots || QML_CAST(uint64_t, seqs[s].tok_offset) + seqs[s].n_tokens > p->n_all ||
            (p->ring ? QML_CAST(uint64_t, p->window) + seqs[s].n_tokens > p->ring || p->ring > rows_per_slot
                     : QML_CAST(uint64_t, seqs[s].pos0) + seqs[s].n_tokens > rows_per_slot))
            return QML_TENSOR_E_ARG;
    qml_tensor_seq_pos_t ord[MAXS];
    std::copy(seqs, seqs + n_seqs, ord);
    std::stable_sort(ord, ord + n_seqs, [](const qml_tensor_seq_pos_t & x, const qml_tensor_seq_pos_t & y) { return x.pos0 + x.n_tokens < y.pos0 + y.n_tokens; });
    const atab_t tab = make_tab(ord, n_seqs, TR / G);
    const uint64_t prow = p->blk ? p->pool_bytes / p->bpt : QML_CAST(uint64_t, p->n_slots) * rows_per_slot;
    CUtensorMap tq, tk, tv;
    if (!tmap3(&tq, p->q, DD, p->HQ, p->n_all, DD * 2, QML_CAST(uint64_t, p->HQ) * DD * 2, 64, G, TR / G) ||
        !tmap3(&tk, QML_PTR_CAST(const char *, p->pool) + p->k_off, DD, p->HKV, prow, DD * 2, p->bpt, 64, 1, WKB) ||
        !tmap3(&tv, QML_PTR_CAST(const char *, p->v_pool ? p->v_pool : p->pool) + p->v_off, DD, p->HKV, prow, DD * 2, p->bpt, 64, 1, WKB))
        return QML_TENSOR_E_ARG;
    const int smem = DH * (TR + 2 * NS * WKB) * 128 + 1024;
    const bool attr = qml_tensor_per_device<bool>([&] { return cudaFuncSetAttribute(wide_k<DD>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) == cudaSuccess; });
    if (!attr)
        return QML_TENSOR_E_CUDA;
    const uint32_t T = tab.tile0[n_seqs];
    if (qml_tensor_launch(wide_k<DD>, dim3(p->HKV, T), dim3(NTW2), smem, st, tq, tk, tv, *p, tab, rows_per_slot, p->scale * 1.4426950408889634f, T) != cudaSuccess)
        return QML_TENSOR_E_CUDA;
    return QML_TENSOR_OK;
}

//------------------------------------------------------------
//Func : device_ok
// out: the current device is compute capability 9.0 (the sm_90a code of this file)
//------------------------------------------------------------
bool device_ok()
{
    int dev = 0, ma = 0, mi = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || cudaDeviceGetAttribute(&ma, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&mi, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess)
        return false;
    return ma == 9 && mi == 0;
}

//------------------------------------------------------------
//Func : split_faster
//an any_order launch of few tiles over a long context: flash_k walks all keys of a 128-row tile in one block and leaves the
//other SMs idle, split_k gives every 256 keys of a 64-row tile a block (H200, 132 SMs, us per layer for 16 / 64 / 128 / 192
//rows of one prompt at 13.8K positions: flash_k 230.5 / 229.4 / 225.4 / 217.6, split_k + merge_k 38.3 / 100.9 / 191.0 /
//267.0). A split_k block takes about 1.6 of a 256-key step of flash_k and the second launch about a wave of blocks
//  in: p; seqs, n_seqs
// out: true when split_k + merge_k is the shorter launch
//------------------------------------------------------------
bool split_faster(const qml_attention_t * p, const qml_tensor_seq_pos_t * seqs, uint32_t n_seqs)
{
    if (!p || !seqs || !n_seqs || !p->HKV || !p->HQ)
        return false;
    const uint32_t tpt = 64 / (p->HQ / p->HKV), sms = sm_count() * 5 / 8;
    uint64_t u = 0;
    for (uint32_t s = 0; s < n_seqs; s++)
        u += (seqs[s].n_tokens + tpt - 1) / tpt;
    u *= p->HKV;
    const uint64_t nb = n_split_of(seqs, n_seqs);
    return nb >= 4 && u < sms && nb * (sms - u) >= sm_count();
}
} // namespace

//------------------------------------------------------------
//Func : sm90_attn_supported
//  in: p
// out: 1 / 0
//------------------------------------------------------------
int sm90_attn_supported(const qml_attention_t * p)
{
    static const bool dev = device_ok();
    return dev && (attn_shape_ok(p) || wide_ok(p)) ? 1 : 0;
}

//------------------------------------------------------------
//Func : sm90_attn_ws_bytes
//the split records of a launch; with any_order only where split_k is the shorter launch (split_faster: at most 5 / 8 of the
//SMs in 64-row tiles x KV heads), else only the part records of flash_k's last partial launch unit, at most SMs x TM rows
//(flash_k keeps the other tiles' sums in its block: a pass of 8,190 rows at 17K positions asked 10 GB of records it never
//wrote, and the request failed where the KV pool had taken the memory)
//  in: p; seqs, n_seqs
// out: bytes
//------------------------------------------------------------
size_t sm90_attn_ws_bytes(const qml_attention_t * p, const qml_tensor_seq_pos_t * seqs, uint32_t n_seqs)
{
    if (!attn_shape_ok(p) && wide_ok(p))
        return 0;                                               // wide_k: no records
    if (p && p->any_order && !split_faster(p, seqs, n_seqs))
        return QML_CAST(size_t, sm_count()) * TM * (D + 2) * 4;   // the part records of the last partial launch unit (flash_k<true>)
    return attn_ws_bytes(p, seqs, n_seqs);
}

//------------------------------------------------------------
//Func : sm90_attn
//  in: p; seqs, n_seqs; ws, ws_bytes; st
// out: status
//------------------------------------------------------------
qml_tensor_status_t sm90_attn(const qml_attention_t * p, const qml_tensor_seq_pos_t * seqs, uint32_t n_seqs, void * ws, size_t ws_bytes, cudaStream_t st)
{
    if (!sm90_attn_supported(p))
        return QML_TENSOR_E_ARG;
    if (!attn_shape_ok(p))
        return p->D == 256 ? wide_run<256>(p, seqs, n_seqs, st) : wide_run<512>(p, seqs, n_seqs, st);
    attn_launch_t a;
    // any_order: split_k where it is the shorter launch and the caller gave its records, else flash_k
    const size_t need = attn_ws_bytes(p, seqs, n_seqs);
    const bool   split = !p->any_order || (split_faster(p, seqs, n_seqs) && ws && ws_bytes >= need);
    qml_tensor_status_t r = attn_setup(p, seqs, n_seqs, ws, ws_bytes, split ? need : 0, &a);
    if (r != QML_TENSOR_OK)
        return r;
    if (!split)
    {
        const int fsm = (D / 64) * (TM + 3 * SPLIT) * 128 + 1024;
        const bool fattr = qml_tensor_per_device<bool>([&] { return cudaFuncSetAttribute(flash_k<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, fsm) == cudaSuccess &&
                                  cudaFuncSetAttribute(flash_k<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, fsm) == cudaSuccess; });
        if (!fattr)
            return QML_TENSOR_E_CUDA;
        // the sequences by their last positions: flash_k starts from the last tile (a tile's rows and bits do not depend on the order)
        qml_tensor_seq_pos_t ord[MAXS];
        std::copy(seqs, seqs + n_seqs, ord);
        std::stable_sort(ord, ord + n_seqs,
                         [](const qml_tensor_seq_pos_t & x, const qml_tensor_seq_pos_t & y) { return x.pos0 + x.n_tokens < y.pos0 + y.n_tokens; });
        a.tab = make_tab(ord, n_seqs, TM / a.G);
        // the tiles of the last partial unit of SM-count blocks (the first tiles of the table: the shortest contexts) run as np
        // key-range parts in a second launch, so the SMs left idle at the end of the launch share those tiles' keys
        const uint32_t T = a.tab.tile0[n_seqs], sms = sm_count(), tpt = TM / a.G;
        const float ls2 = p->scale * 1.4426950408889634f;
        uint32_t tt = 0, np = 0;
        if (ws && sms && QML_CAST(uint64_t, T) * p->HKV > sms)
        {
            tt = QML_CAST(uint32_t, QML_CAST(uint64_t, T) * p->HKV % sms) / p->HKV;
            uint32_t nbm = ~0u;
            for (uint32_t s = 0; s < n_seqs && a.tab.tile0[s] < tt; s++)
                nbm = std::min(nbm, (ord[s].pos0 + std::min(tpt, ord[s].n_tokens) - 1) / SPLIT + 1);
            np = tt ? std::min(sms / (tt * p->HKV), nbm) : 0;
            if (np < 2 || ws_bytes < QML_CAST(size_t, tt) * p->HKV * np * TM * (D + 2) * 4)
                tt = 0;
        }
        if (qml_tensor_launch(flash_k<false>, dim3(p->HKV, T - tt), dim3(NTF), fsm, st, a.tq, a.tk, a.tv, *p, a.tab, a.rows_per_slot, ls2, T, 1u,
                              QML_CAST(float *, nullptr)) != cudaSuccess)
            return QML_TENSOR_E_CUDA;
        if (!tt)
            return QML_TENSOR_OK;
        if (qml_tensor_launch(flash_k<true>, dim3(p->HKV, tt, np), dim3(NTF), fsm, st, a.tq, a.tk, a.tv, *p, a.tab, a.rows_per_slot, ls2, tt, np,
                              QML_PTR_CAST(float *, ws)) != cudaSuccess)
            return QML_TENSOR_E_CUDA;
        part_merge_k<<<QML_CAST(unsigned, (QML_CAST(uint64_t, tt) * TM * p->HKV + 7) / 8), 256, 8 * 3 * np * 4, st>>>(*p, a.tab, np, QML_PTR_CAST(const float *, ws), tt);
        return cudaGetLastError() == cudaSuccess ? QML_TENSOR_OK : QML_TENSOR_E_CUDA;
    }
    // Q in 64-row boxes (64 / G tokens x G heads): one CTA per 64-row record tile
    if (!tmap3(&a.tq, p->q, D, p->HQ, p->n_all, D * 2, QML_CAST(uint64_t, p->HQ) * D * 2, 64, a.G, TR / a.G))
        return QML_TENSOR_E_ARG;
    const int smem = (D / 64) * (TR + SPLIT) * 128 + 1024;
    const bool attr = qml_tensor_per_device<bool>([&] { return cudaFuncSetAttribute(split_k, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) == cudaSuccess; });
    if (!attr)
        return QML_TENSOR_E_CUDA;
    split_k<<<dim3(a.tab64.tile0[n_seqs], p->HKV, a.n_split), NTW, smem, st>>>(a.tq, a.tk, a.tv, *p, a.tab64, a.rows_per_slot,
                                                                             p->scale * 1.4426950408889634f, a.n_split, QML_PTR_CAST(float *, ws));
    if (cudaGetLastError() != cudaSuccess)
        return QML_TENSOR_E_CUDA;
    return attn_merge(p, a, ws, st);
}

//------------------------------------------------------------
//Func : sm90_attn_dev_supported
//the decode steps range_k takes: any_order with the split-wide shape (D 128, at most 8 query heads per KV head), K and V in
//one pool, no sinks, gate or int8 output; rows of codes and scales (kv_dtype QML_DTYPE_I8, range_i8_k) with at most 8 KV heads
//and the V part behind the K codes; any_order with D 256 f16 rows (range_k<256>), with or without the output gate and
//whatever the split definition (sums in any order)
//  in: p; n_seqs; max_rows
// out: 1 / 0
//------------------------------------------------------------
int sm90_attn_dev_supported(const qml_attention_t * p, uint32_t n_seqs, uint32_t max_rows)
{
    static const bool dev = device_ok();
    qml_attention_t f;
    if (p && p->kv_dtype == QML_DTYPE_I8)                       // the shape checks are the f16 rows'
    {
        if (p->HKV > 8 || p->v_off != p->k_off + QML_CAST(uint64_t, p->HKV) * D || p->window || p->ring || p->v_pool)
            return 0;                                           // (range_i8_k has no window)
        f = *p, f.kv_dtype = QML_DTYPE_F16, p = &f;
    }
    return dev && range_ok(p, n_seqs, max_rows) ? 1 : 0;
}

//------------------------------------------------------------
//Func : sm90_attn_dev_ws_bytes
//the records of a launch (a block's and a unit's worth) and the units' first and last blocks; from the heads alone, so a
//caller can size its workspace before the pool is known
//  in: p; n_seqs; max_rows
// out: bytes (0: head width refused)
//------------------------------------------------------------
size_t sm90_attn_dev_ws_bytes(const qml_attention_t * p, uint32_t n_seqs, uint32_t max_rows)
{
    QML_CAST(void, max_rows);
    return range_ws(p, n_seqs);
}

//------------------------------------------------------------
//Func : sm90_attn_dev
//  in: p; n_seqs; dev; max_rows; ws, ws_bytes; st
// out: status
//------------------------------------------------------------
qml_tensor_status_t sm90_attn_dev(const qml_attention_t * p, uint32_t n_seqs, const uint32_t * dev, uint32_t max_rows, void * ws, size_t ws_bytes,
                                  cudaStream_t st)
{
    if (!dev || !sm90_attn_dev_supported(p, n_seqs, max_rows) || !p->q || !p->pool || p->n_all != n_seqs)
        return QML_TENSOR_E_ARG;
    const bool i8 = p->kv_dtype == QML_DTYPE_I8;
    const uint64_t kv = i8 ? QML_CAST(uint64_t, p->HKV) * D : QML_CAST(uint64_t, p->HKV) * p->D * 2;   // i8: the scales' block behind the V codes
    if (p->k_off + kv > p->bpt || p->v_off + kv + (i8 ? 128 : 0) > p->bpt || QML_CAST(uint64_t, p->n_slots) * p->span > p->pool_bytes)
        return QML_TENSOR_E_ARG;
    if (!ws || ws_bytes < sm90_attn_dev_ws_bytes(p, n_seqs, max_rows))
        return QML_TENSOR_E_SPACE;
    const uint32_t NB = sm_count(), rows_per_slot = QML_CAST(uint32_t, p->span / p->bpt);
    const uint64_t prow = p->blk ? p->pool_bytes / p->bpt : QML_CAST(uint64_t, p->n_slots) * rows_per_slot;
    if (i8)
    {
        const char * kb = QML_PTR_CAST(const char *, p->pool) + p->k_off, * vb = QML_PTR_CAST(const char *, p->pool) + p->v_off;
        const uint64_t codes = QML_CAST(uint64_t, p->HKV) * D;
        CUtensorMap tk, tv, tks, tvs;
        if (!tmap3_u8(&tk, kb, D, p->HKV, prow, D, p->bpt, D, 1, RT, true) || !tmap3_u8(&tv, vb, D, p->HKV, prow, D, p->bpt, D, 1, RT, true) ||
            !tmap3_u8(&tks, vb + codes, 16, 1, prow, 16, p->bpt, 16, 1, RT, false) || !tmap3_u8(&tvs, vb + codes + 16, 16, 1, prow, 16, p->bpt, 16, 1, RT, false))
            return QML_TENSOR_E_ARG;
        const int smem = 2 * RNS * RT * D + RNS * 2 * RT * 16 + RT * 8 * 2 + 2 * 64 * 4 + ((MAXS + 1) * 4 + 15) / 16 * 16 + RNS * 8 * D * 2 + RNS * 8 + 1024;
        const bool attr = qml_tensor_per_device<bool>([&] { return cudaFuncSetAttribute(range_i8_k, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) == cudaSuccess; });
        if (!attr)
            return QML_TENSOR_E_CUDA;
        if (qml_tensor_launch(range_i8_k, dim3(NB), dim3(NTD), smem, st, tk, tv, tks, tvs, *p, dev, n_seqs, rows_per_slot, p->scale * 1.4426950408889634f, NB,
                              QML_PTR_CAST(float *, ws)) != cudaSuccess ||
            qml_tensor_launch(range_merge_k<128>, dim3(n_seqs * p->HKV), dim3(256), 0, st, *p, n_seqs, NB, QML_PTR_CAST(const float *, ws)) != cudaSuccess)
            return QML_TENSOR_E_CUDA;
        return QML_TENSOR_OK;
    }
    return range_run(p, n_seqs, dev, ws, prow, st);
}
