// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// device/qml_device_sm89_attn.cu — the RTX 4090 module's decode attention with sums in any order
// (device/qml_device_sm89.h; sm_89): the H200 module's range_k + range_merge_k (qml_device_sm90_attn.cu)
// without TMA or mbarriers, within the 99 KB of shared memory a block gets on sm_89.
//   range_k: decode steps of one-token sequences. One block per SM; the blocks share the 64-key tiles of all (sequence, KV
//   head) units in equal ranges. A loader warp copies the K and V tiles with cp.async into the 128-byte swizzled layout the
//   H200 kernel's TMA boxes have (two slots: one in work, one on its way) and zeroes the V rows past a sequence's position;
//   four warps compute S = Q K^T of the tile (mma m16n8k16, a warp per 16 keys), the running maximum and p = exp2(s - m),
//   eight warps P V (a warp per 16 output dims). A unit cut by a range limit is put together from the blocks' records by
//   range_merge_k (the H200 kernel's).

#include "qml/qml_platform.h"
#include "device/sm89/qml_device_sm89.h"
#include "device/common/qml_device_attn.cuh"
#include "tensor/qml_tensor_launch.cuh"

namespace
{
// NTD, RL, cur_t and range_merge_k<128> are the header's (the H200 and B200 kinds'); RT, RNS, tile_at, range_k and smem_of
// below are this kind's own (64-key tiles, two stages, cp.async) and live in namespace sm89 so they do not meet the header's
namespace sm89
{
constexpr int RT = 64;                              // range_k: keys per tile (a tile never crosses an identity block)
constexpr int RNS = 2;                              // range_k: tiles of K and V in shared memory (one in work, one on its way)

//------------------------------------------------------------
//Func : tile_at
//  in: base — a tile's two 64-dim halves [2][RT][64] (128-byte swizzle: the 16-byte group c / 8 of row r at (c / 8) ^ (r % 8));
//      r — row; c — dim (a multiple of 8)
// out: address of the row's 8 values from dim c
//------------------------------------------------------------
__device__ __forceinline__ __half * tile_at(__half * base, int r, int c)
{
    return base + (c >> 6) * RT * 64 + r * 64 + ((((c & 63) >> 3) ^ (r & 7)) << 3);
}

//------------------------------------------------------------
//Func : range_k
//any_order, decode steps (one-token sequences of a device table): the 64-key tiles of all units (sequence, KV head; units in
//sequence, KV head order) are shared by the blocks in equal ranges, one block per SM. A block walks its range: the loader
//warp keeps the next tile on its way with cp.async (two slots), brings the Q rows of a unit whose part starts at a tile and
//zeroes the V rows past the sequence's position; warps 0-3 compute S = Q K^T of the tile that has arrived (mma m16n8k16, a
//warp per 16 keys), the running maximum and p = exp2(s - m); all 8 compute warps P V (a warp per 16 output dims). A unit that
//lies in one block is written to the output; a unit cut by a range limit leaves a record (sums, maximum and sum of p of the
//part) at ws[block + unit] for range_merge_k, and the unit's first and last block behind the records
//  in: p; dev — [n][2] slot, position; n; rows_per_slot; ls2 — score scale times log2 e; NB — blocks of the launch; ws —
//      [NB + n HKV] records of RL floats, then [n HKV][2] first and last block
// out: none (output rows of whole units, records, block numbers)
//------------------------------------------------------------
__global__ void __launch_bounds__(NTD) range_k(const qml_attention_t p, const uint32_t * dev, uint32_t n, uint32_t rows_per_slot, float ls2,
                                               uint32_t NB, float * ws)
{
    constexpr int DT = D / 16, T = RT, KW = T / 16, CT = 256;
    extern __shared__ uint8_t dsm[];
    const int tid = threadIdx.x, lane = tid & 31, wi = tid >> 5, g = lane >> 2, t = lane & 3;
    const uint32_t HKV = p.HKV, G = p.HQ / HKV, b = blockIdx.x;
    qml_tensor_griddep_wait();
    __half * Ks = QML_PTR_CAST(__half *, (QML_PTR_CAST(uintptr_t, dsm) + 127) & ~QML_CAST(uintptr_t, 127));    // [RNS] x [2][RT][64] swizzled
    __half * Vs = Ks + RNS * T * D;                                          // likewise
    __half * sP = Vs + RNS * T * D;                                          // [RT keys][8 heads] p of the tile
    float * sM = QML_PTR_CAST(float *, sP + T * 8), * sL = sM + 64;                     // [warps][8 heads] maxima, sums of p
    uint32_t * sT = QML_PTR_CAST(uint32_t *, sL + 64);                                  // [n + 1] tiles of the sequences before each one
    __half * sQ = QML_PTR_CAST(__half *, QML_PTR_CAST(uint8_t *, sT) + ((MAXS + 1) * 4 + 15) / 16 * 16);   // [RNS][8][D] Q rows of the unit whose part starts at the slot's tile
    if (tid < QML_CAST(int, n))
        sT[tid + 1] = dev[2 * tid + 1] / T + 1;
    __syncthreads();
    if (tid == 0)
    {
        uint32_t a = 0;
        sT[0] = 0;
        for (uint32_t s = 1; s <= n; s++)
            a += sT[s], sT[s] = a;
    }
    __syncthreads();
    const uint64_t TT = QML_CAST(uint64_t, HKV) * sT[n];
    const uint32_t NBe = TT < NB ? QML_CAST(uint32_t, TT) : NB;                       // fewer tiles than blocks: one tile per block
    if (b >= NBe)
        return;
    const uint32_t lo = QML_CAST(uint32_t, b * TT / NBe), nb = QML_CAST(uint32_t, (b + 1) * TT / NBe) - lo;
    uint32_t * fl = QML_PTR_CAST(uint32_t *, ws + QML_CAST(uint64_t, NB + n * HKV) * RL);      // [unit][2] first, last block of the unit
    // the unit and tile of tile gt of the launch / the next tile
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
        uint32_t zr[RNS];                                                    // first row past the position in the slot's tile (T: none)
        // the cursor's tile into slot i mod RNS, with the Q rows of a unit whose part starts there; the cursor moves on
        auto load = [&](uint32_t i) {
            const uint32_t sl = i % RNS;
            zr[sl] = c.lt + 1 == c.nt ? c.pos % T + 1 : QML_CAST(uint32_t, T);
            const uint32_t slot = dev[2 * c.sq], k0 = c.lt * T;
            const uint64_t row = p.blk ? QML_CAST(uint64_t, p.blk[QML_CAST(uint64_t, slot) * p.blk_per_slot + k0 / SPLIT]) + k0 % SPLIT : QML_CAST(uint64_t, slot) * rows_per_slot + k0;
            const char * kb = QML_PTR_CAST(const char *, p.pool) + row * p.bpt + p.k_off + QML_CAST(uint64_t, c.kvh) * D * 2;
            const char * vb = QML_PTR_CAST(const char *, p.pool) + row * p.bpt + p.v_off + QML_CAST(uint64_t, c.kvh) * D * 2;
            for (int e = lane; e < T * (D / 8); e += 32)
            {
                const int r = e / (D / 8), cc = (e % (D / 8)) * 8;
                cp_async16(tile_at(Ks + sl * T * D, r, cc), kb + QML_CAST(uint64_t, r) * p.bpt + cc * 2);
                cp_async16(tile_at(Vs + sl * T * D, r, cc), vb + QML_CAST(uint64_t, r) * p.bpt + cc * 2);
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
            if (newest == i)                                                 // tile i has arrived (the later one may be on its way)
                asm volatile("cp.async.wait_group 0;\n" ::);
            else
                asm volatile("cp.async.wait_group 1;\n" ::);
            // V rows past the sequence's position (P is 0 there; whatever the pool holds must not reach the sum as NaN)
            const uint32_t z = zr[i % RNS];
            if (z < QML_CAST(uint32_t, T))
            {
                __half * Vt = Vs + (i % RNS) * T * D;
                for (uint32_t e = lane; e < (QML_CAST(uint32_t, T) - z) * 16; e += 32)
                {
                    const uint32_t h = e / ((T - z) * 8), k = z + (e / 8) % (T - z), cc = e % 8;
                    (QML_PTR_CAST(uint4 *, Vt + h * T * 64 + k * 64))[cc] = make_uint4(0, 0, 0, 0);
                }
            }
            __syncthreads();                                                 // tile i is in; tile i - 1 is worked through: its slot is free
            if (i >= 1 && i + RNS - 1 < nb)
                load(i + RNS - 1), newest = i + RNS - 1;
        }
        __syncthreads();
        return;
    }
    uint32_t qb[DT][2], lt0 = 0;
    float m[2] = { -INFINITY, -INFINITY }, l[2] = { 0.f, 0.f }, o[4] = { 0.f, 0.f, 0.f, 0.f };
    bool head = true;
    for (uint32_t i = 0; i < nb; i++)
    {
        __syncthreads();
        const __half * Kt = Ks + (i % RNS) * T * D, * Vt = Vs + (i % RNS) * T * D;
        if (head)                                                            // a unit's part starts: its Q from the slot, empty sums
        {
            const __half * qh = sQ + (i % RNS) * 8 * D + (g < QML_CAST(int, G) ? g : 0) * D;
            for (int kk = 0; kk < DT; kk++)
            {
                qb[kk][0] = g < QML_CAST(int, G) ? *QML_PTR_CAST(const uint32_t *, qh + kk * 16 + 2 * t) : 0u;
                qb[kk][1] = g < QML_CAST(int, G) ? *QML_PTR_CAST(const uint32_t *, qh + kk * 16 + 8 + 2 * t) : 0u;
            }
            m[0] = m[1] = -INFINITY, l[0] = l[1] = 0.f, o[0] = o[1] = o[2] = o[3] = 0.f;
            lt0 = c.lt, head = false;
        }
        const uint32_t k0 = c.lt * T, pos = c.pos;
        // S of this warp's 16 keys (warps 0 .. KW - 1; heads 2 t, 2 t + 1 of this lane), the warp's maximum per head
        float s4[4] = { 0.f, 0.f, 0.f, 0.f };
        if (wi < KW)
        {
            for (int kk = 0; kk < DT; kk++)
            {
                uint32_t a[4];
                ldsm_x4(tile_at(QML_CONST_CAST(__half *, Kt), wi * 16 + (lane & 15), kk * 16 + (lane >> 4) * 8), a);
                mma_f16(s4, a, qb[kk]);
            }
            float wm[2] = { -INFINITY, -INFINITY };
            for (int e = 0; e < 4; e++)
            {
                const uint32_t key = k0 + wi * 16 + g + 8 * (e >> 1);
                s4[e] = key > pos ? -INFINITY : s4[e] * ls2;
                wm[e & 1] = fmaxf(wm[e & 1], s4[e]);
            }
            for (int hh = 0; hh < 2; hh++)
            {
                for (int x = 4; x < 32; x <<= 1)
                    wm[hh] = fmaxf(wm[hh], __shfl_xor_sync(0xffffffffu, wm[hh], x));
                if (g == 0)
                    sM[wi * 8 + 2 * t + hh] = wm[hh];
            }
        }
        asm volatile("bar.sync 1, 256;\n" ::);
        // the new maximum, the factor of what was summed so far, p of this warp's keys and their sums
        float f[2];
        for (int hh = 0; hh < 2; hh++)
        {
            float mn = m[hh];
            for (int w = 0; w < KW; w++)
                mn = fmaxf(mn, sM[w * 8 + 2 * t + hh]);
            const float d = m[hh] - mn;
            asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(f[hh]) : "f"(d));
            m[hh] = mn;
        }
        if (wi < KW)
        {
            float ps[2] = { 0.f, 0.f };
            for (int e = 0; e < 4; e++)
            {
                float pv;
                const float d = s4[e] - m[e & 1];
                asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(pv) : "f"(d));
                sP[(wi * 16 + g + 8 * (e >> 1)) * 8 + 2 * t + (e & 1)] = __float2half_rn(pv);
                ps[e & 1] += pv;
            }
            for (int hh = 0; hh < 2; hh++)
            {
                for (int x = 4; x < 32; x <<= 1)
                    ps[hh] += __shfl_xor_sync(0xffffffffu, ps[hh], x);
                if (g == 0)
                    sL[wi * 8 + 2 * t + hh] = ps[hh];
            }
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
        // P V: this warp's 16 output dims over the tile's keys in 16-key steps
        for (int e = 0; e < 4; e++)
            o[e] *= f[e & 1];
        for (int kt = 0; kt < T / 16; kt++)
        {
            const int kr = kt * 16 + 2 * t, j = lane >> 3, ii = lane & 7;
            const __half2 h0 = __halves2half2(sP[kr * 8 + g], sP[(kr + 1) * 8 + g]), h1 = __halves2half2(sP[(kr + 8) * 8 + g], sP[(kr + 9) * 8 + g]);
            const uint32_t pb[2] = { *QML_PTR_CAST(const uint32_t *, &h0), *QML_PTR_CAST(const uint32_t *, &h1) };
            uint32_t a[4];
            ldsm_x4_t(tile_at(QML_CONST_CAST(__half *, Vt), kt * 16 + ((j & 2) ? 8 : 0) + ii, wi * 16 + (j & 1) * 8), a);
            mma_f16(o, a, pb);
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
                    const uint64_t at = (QML_CAST(uint64_t, u) * G + h) * D + wi * 16 + g + 8 * (e >> 1);
                    const float v = o[e] * __frcp_rn(sL[h]);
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
                    r[(2 * t + (e & 1)) * (D + 2) + wi * 16 + g + 8 * (e >> 1)] = o[e];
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
    __syncthreads();
}

//------------------------------------------------------------
//Func : smem_of
// out: range_k's dynamic shared memory bytes
//------------------------------------------------------------
constexpr int smem_of()
{
    return 2 * RNS * RT * D * 2 + RT * 8 * 2 + 2 * 64 * 4 + ((MAXS + 1) * 4 + 15) / 16 * 16 + RNS * 8 * D * 2 + 128;
}
} // namespace sm89
} // namespace

//------------------------------------------------------------
//Func : sm89_attn_dev_supported
//the decode steps range_k takes: any_order with the split-wide shape (D 128, at most 8 query heads per KV head), K and V in
//one pool, no sinks, gate or int8 output (as the H200 module's)
//  in: p; n_seqs; max_rows
// out: 1 / 0
//------------------------------------------------------------
int sm89_attn_dev_supported(const qml_attention_t * p, uint32_t n_seqs, uint32_t max_rows)
{
    return attn_shape_ok(p) && p->any_order && p->split_wide && p->HQ / p->HKV <= 8 && !p->sinks && !p->gate && !p->out_q && !p->v_pool && !p->Dv &&
                   n_seqs && n_seqs <= QML_CAST(uint32_t, MAXS) && n_seqs <= p->n_slots && max_rows && max_rows <= p->span / p->bpt && sm_count()
               ? 1
               : 0;
}

//------------------------------------------------------------
//Func : sm89_attn_dev_ws_bytes
//the records of a launch (a block's and a unit's worth) and the units' first and last blocks; from the heads alone
//  in: p; n_seqs; max_rows
// out: bytes (0: head width refused)
//------------------------------------------------------------
size_t sm89_attn_dev_ws_bytes(const qml_attention_t * p, uint32_t n_seqs, uint32_t max_rows)
{
    QML_CAST(void, max_rows);
    return p && p->D == QML_CAST(uint32_t, D) && p->HKV && n_seqs ? (QML_CAST(size_t, sm_count()) + QML_CAST(size_t, n_seqs) * p->HKV) * RL * 4 + QML_CAST(size_t, n_seqs) * p->HKV * 8 : 0;
}

//------------------------------------------------------------
//Func : sm89_attn_dev
//  in: p; n_seqs; dev; max_rows; ws, ws_bytes; st
// out: status
//------------------------------------------------------------
qml_tensor_status_t sm89_attn_dev(const qml_attention_t * p, uint32_t n_seqs, const uint32_t * dev, uint32_t max_rows, void * ws, size_t ws_bytes,
                                  cudaStream_t st)
{
    if (!dev || !sm89_attn_dev_supported(p, n_seqs, max_rows) || !p->q || !p->pool || p->n_all != n_seqs)
        return QML_TENSOR_E_ARG;
    const uint64_t kv = QML_CAST(uint64_t, p->HKV) * D * 2;
    if (p->k_off + kv > p->bpt || p->v_off + kv > p->bpt || QML_CAST(uint64_t, p->n_slots) * p->span > p->pool_bytes)
        return QML_TENSOR_E_ARG;
    if (!ws || ws_bytes < sm89_attn_dev_ws_bytes(p, n_seqs, max_rows))
        return QML_TENSOR_E_SPACE;
    const uint32_t NB = sm_count(), rows_per_slot = QML_CAST(uint32_t, p->span / p->bpt);
    constexpr int smem = sm89::smem_of();
    const bool attr = qml_tensor_per_device<bool>([&] { return cudaFuncSetAttribute(sm89::range_k, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) == cudaSuccess; });
    if (!attr)
        return QML_TENSOR_E_CUDA;
    if (qml_tensor_launch(sm89::range_k, dim3(NB), dim3(NTD), smem, st, *p, dev, n_seqs, rows_per_slot, p->scale * 1.4426950408889634f, NB, QML_PTR_CAST(float *, ws)) !=
            cudaSuccess ||
        qml_tensor_launch(range_merge_k<128>, dim3(n_seqs * p->HKV), dim3(256), 0, st, *p, n_seqs, NB, QML_PTR_CAST(const float *, ws)) != cudaSuccess)
        return QML_TENSOR_E_CUDA;
    return QML_TENSOR_OK;
}
