// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// engine/deepseek41/qml_deepseek41.cu — DeepSeek-V4.1-Flash executor: a separate program (one H200,
// routed experts in GPU / RAM tiers filled from the LMDB expert store, engram rows from the
// store, --expert-cpu workers, two-batch overlap, prefill split between PCIe swaps and the CPU) taken over as it is, its
// main() replaced by deepseek41_open / deepseek41_forward / deepseek41_close for qml_exec. Weights straight from the dense
// safetensors files and the store, in their own formats (fp8 e4m3 + ue8m0 32 x 32 blocks, e2m1 + ue8m0 per 32 in sf_at
// atoms); the standalone program stays the reference (same kernels, same passes).
#include "engine/deepseek41/qml_deepseek41.h"
#include "engine/deepseek41/qml_deepseek41_kern.cuh"
#include "engine/deepseek41/qml_deepseek41_cpu.h"


#include <fcntl.h>
#include <lmdb.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cerrno>
#include <map>
#include <string>
#include <thread>
#include <mutex>
#include <condition_variable>
#include <atomic>
#include <vector>
#include <set>
#if defined(__x86_64__)
#include <immintrin.h>
#endif
#include <pthread.h>
#include <array>
#include <lmdb.h>

using namespace ds41;

#define CK(x)                                                                                                  \
    do {                                                                                                       \
        cudaError_t e_ = (x);                                                                                  \
        if (e_ != cudaSuccess) {                                                                               \
            fprintf(stderr, "CUDA %s at %s:%d: %s\n", cudaGetErrorString(e_), __FILE__, __LINE__, #x);         \
            exit(1);                                                                                           \
        }                                                                                                      \
    } while (0)

static double now_s()
{
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

//------------------------------------------------------------
// a small JSON reader (safetensors headers and the index file)
//------------------------------------------------------------
struct jv
{
    int t = 0;   // 0 null, 1 number, 2 string, 3 array, 4 object
    double n = 0;
    std::string s;
    std::vector<jv> a;
    std::vector<std::pair<std::string, jv>> o;
    const jv * get(const char * k) const
    {
        for (auto & p : o)
            if (p.first == k) return &p.second;
        return nullptr;
    }
};
static void jws(const char *& p)
{
    while (*p == ' ' || *p == '\n' || *p == '\r' || *p == '\t') p++;
}
static std::string jstr(const char *& p)
{
    std::string r;
    p++;
    while (*p && *p != '"') {
        if (*p == '\\') { p++; r += *p == 'n' ? '\n' : *p; p++; }
        else r += *p++;
    }
    p++;
    return r;
}
static jv jparse(const char *& p)
{
    jv v;
    jws(p);
    if (*p == '{') {
        v.t = 4; p++; jws(p);
        while (*p != '}') {
            std::string k = jstr(p); jws(p); p++;
            jv x = jparse(p);
            v.o.emplace_back(k, std::move(x));
            jws(p); if (*p == ',') p++; jws(p);
        }
        p++;
    } else if (*p == '[') {
        v.t = 3; p++; jws(p);
        while (*p != ']') { v.a.push_back(jparse(p)); jws(p); if (*p == ',') p++; jws(p); }
        p++;
    } else if (*p == '"') {
        v.t = 2; v.s = jstr(p);
    } else if (*p == 'n') {
        p += 4;
    } else if (*p == 't' || *p == 'f') {
        v.t = 1; v.n = *p == 't'; p += *p == 't' ? 4 : 5;
    } else {
        v.t = 1; char * e; v.n = strtod(p, &e); p = e;
    }
    return v;
}

//------------------------------------------------------------
// safetensors
//------------------------------------------------------------
struct st_t
{
    int fd;
    long data0;
    size_t off, len;
    std::string dtype;
    std::vector<long> shape;
};
struct st_set
{
    std::map<std::string, st_t> t;
    void open(const std::string & dir)
    {
        std::string ix;
        { FILE * f = fopen((dir + "/model.safetensors.index.json").c_str(), "rb"); fseek(f, 0, SEEK_END); ix.resize(ftell(f)); fseek(f, 0, SEEK_SET); fread(&ix[0], 1, ix.size(), f); fclose(f); }
        const char * p = ix.c_str();
        jv root = jparse(p);
        std::map<std::string, int> files;
        for (auto & kv : root.get("weight_map")->o) files[kv.second.s] = -1;
        for (auto & f : files) {
            int fd = ::open((dir + "/" + f.first).c_str(), O_RDONLY);
            if (fd < 0) { fprintf(stderr, "open %s\n", f.first.c_str()); exit(1); }
            uint64_t n;
            pread(fd, &n, 8, 0);
            std::string h(n, 0);
            pread(fd, &h[0], n, 8);
            const char * q = h.c_str();
            jv hj = jparse(q);
            for (auto & kv : hj.o) {
                if (kv.first == "__metadata__") continue;
                st_t s;
                s.fd = fd; s.data0 = 8 + n;
                s.dtype = kv.second.get("dtype")->s;
                for (auto & d : kv.second.get("shape")->a) s.shape.push_back((long)d.n);
                auto & of = kv.second.get("data_offsets")->a;
                s.off = (size_t)of[0].n; s.len = (size_t)of[1].n - s.off;
                t[kv.first] = s;
            }
        }
    }
    const st_t & at(const std::string & n) const
    {
        auto i = t.find(n);
        if (i == t.end()) { fprintf(stderr, "missing tensor %s\n", n.c_str()); exit(1); }
        return i->second;
    }
    bool has(const std::string & n) const { return t.count(n) > 0; }
    // read a tensor into host memory dst (len bytes) with several threads
    void read(const std::string & n, void * dst) const
    {
        const st_t & s = at(n);
        const size_t chunk = 64ul << 20;
        size_t nch = (s.len + chunk - 1) / chunk;
        int nt = (int)std::min<size_t>(nch, 16);
        std::vector<std::thread> th;
        for (int k = 0; k < nt; k++)
            th.emplace_back([&, k] {
                for (size_t c = k; c < nch; c += nt) {
                    size_t o = c * chunk, l = std::min(chunk, s.len - o);
                    size_t done = 0;
                    while (done < l) {
                        ssize_t r = pread(s.fd, (char *)dst + o + done, l - done, s.data0 + s.off + o + done);
                        if (r <= 0) { fprintf(stderr, "read %s\n", n.c_str()); exit(1); }
                        done += r;
                    }
                }
            });
        for (auto & x : th) x.join();
    }
};

//------------------------------------------------------------
// model shape
//------------------------------------------------------------
constexpr int D = 5120, NH = 64, HD = 512, QL = 1280, OG = 8, OL = 1024, NE = 384, TOPE = 6, INTER = 2304;
constexpr int IH = 32, IHD = 128, ITOP = 512, VOCAB = 129280, NL = 40, SPLIT = 40;   // every layer on context 0
// the two contexts of the layer split (G[0], G[1]) both on the one GPU (G[1] keeps the head)
static int NGPU = 1;   // deepseek41_opts_t.gpus: 1 (both halves of the layer split on GPU 0) or 2 (tensor parallel)
static int ph(int k) { return NGPU == 2 ? k : 0; }
constexpr int ENG_COLS = 24, ENG_HD = 256;
// row_max_k blocks per row (each a sixteenth of the vocabulary part; row_max2_k joins them; 1 block per row before b65)
constexpr int RM_PARTS = 16;
// argmax_bias_k blocks (the markov head's argmax over the vocabulary; argmax_join_k picks; 1 block of 1024 before b72)
constexpr int AM_PARTS = 64;
static const int RATIO[NL] = {0, 0, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2,
                              1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1};
static bool kv_src(int l) { return l == 2 || l == 8 || l == 14 || l == 20; }
static bool idx_src(int l) { return l == 2 || l == 8 || l == 14 || l == 20 || l == 24 || l == 28 || l == 32 || l == 36; }
static int kv_src_of(int l) { return l >= 20 ? 20 : l >= 14 ? 14 : l >= 8 ? 8 : 2; }

struct lin_t
{
    uint8_t * w = nullptr;
    uint8_t * s = nullptr;
    uint8_t * wr = nullptr;   // the weights row major too (lin_rows: passes of lin_tc_k)
    int N = 0, K = 0;
};
struct layer_t
{
    int dev;
    lin_t wq_a, wq_b, wkv, wo_a, wo_b, sh1, sh2, sh3, iwq_b, ewkv;
    lin_t wqkv, sh13;   // wq_a and wkv rows in one linear; the shared expert's w1 and w3 rows in one
    bf16 * q_norm, * kv_norm, * attn_norm, * ffn_norm;
    float * sink;
    float * hc_fn[2], * hc_scale[2], * hc_base[2];
    bf16 * gate_w;
    float * gate_b;
    bf16 * c_wkv = nullptr, * c_wgate = nullptr, * c_norm = nullptr;
    bf16 * i_wk = nullptr, * i_knorm = nullptr, * i_wproj = nullptr;
    uint8_t * experts;
    CUtensorMap tm_w1, tm_w3, tm_w2;   // the experts' fp4 matrices for exp_tc_k (scales in sf_at order)
    // the experts' layout on this GPU: width eI (INTER, or INTER / 2 of every expert with EXPERT_TP), [ne][w1 | s1 | w3 | s3 | w2 | s2]
    int eI = INTER, ene = NE;
    long estr = 0, ew1 = 0, es1 = 0, ew2 = 0;
    bf16 * eng_q = nullptr, * eng_k = nullptr;
    uint8_t * eng_tab = nullptr, * eng_sc = nullptr;   // host mapped (device pointers)
    // caches
    bf16 * ring = nullptr;
    bf16 * ccache = nullptr;   // compressed KV (kv source layers)
    bf16 * ikc = nullptr;      // indexer keys (kv source layers)
    float * st_kv = nullptr, * st_sc = nullptr;
    long cslot = 0, kslot = 0;
    int maxc = 0;
};
static const long EW1 = (long)INTER * D / 2, ES1 = (long)INTER * D / 32, EW2 = (long)D * INTER / 2, ES2 = (long)D * INTER / 32;
// the store's expert block: ds41-h200-expert-1 (fp4) or ds41-expert-3bit-1 (E3: 32 values in 12 bytes, ds41_store_3bit); set by
// store_format
static const long BW1 = (long)INTER * D / 32 * 12, BW2 = (long)D * INTER / 32 * 12;
static long ESTRIDE = 2 * EW1 + 2 * ES1 + EW2 + ES2;
static bool E3 = false;

struct gpu_t
{
    int dev;
    cudaStream_t st, st2;      // st2: a side stream for work independent of st's (forked from st and joined back)
    cudaEvent_t evf, evj;
    cudaStream_t st3;             // the TP sites' mix (USE_MIX_SIDE)
    cudaEvent_t evmf, evmj;
    cudaStream_t st4;             // L2 prefetch of the layer's attention linears ahead of them (USE_L2_AHEAD)
    cudaEvent_t evpf, evpj;
    // pass buffers
    bf16 * h, * x, * xn, * qa, * qr, * q, * kvp, * lat, * ik, * iq, * iw, * o, * oa, * ao, * eact, * eo, * sg, * su, * sa, * so, * mo, * e, * ekv;
    float * pre_in, * apre, * apost, * acomb, * fpre, * fpost, * fcomb, * ckv, * csc, * score, * glog, * ew, * logits;
    float * hcp;   // hyper-connection partial sums [T][HC_NC][25]
    float * asc, * apa, * apm, * aps;   // attention chunks: scores, weighted sums, running max, weight sums
    uint8_t * xq, * keep, * xq2, * xq3;   // xq2 / xs2: the shared expert's second activations, xq3 / xs3 the routed
    float * xs, * xs2, * xs3;             // experts' (xq keeps xn for both)
    int * done, * tk, * eidx, * rslot, * rpos, * rfirst, * rlast, * tok, * lrow;
    int * eslot;   // GPU slot of each chosen expert (tier_resident)
    int * pord;    // pairs ordered by expert (pair_ord_k)
    long long * eids;
    float2 * rope_base, * rope_comp;
    bf16 * embed, * head, * norm;
    bf16 * qkv, * sgu;   // wq_a | wkv outputs [T][QL + HD]; the shared expert's gate | up [T][2 width]
    // DSpark: main hidden [T][3 D] (layers DS_TGT), main_x [T][D], drafter weights (GPU 0: markov head too), the block's
    // tokens [DB + 1] on the device, full logits of the block [DB][VOCAB] (GPU 0), markov bias [VOCAB], one embedding row
    bf16 * mh = nullptr, * mx = nullptr, * mrow = nullptr;
    lin_t main_proj;
    bf16 * main_norm = nullptr, * dnorm = nullptr, * mk_emb = nullptr, * mk_head = nullptr;
    int * dtok = nullptr, * dr = nullptr;   // dr: draft call rows [4][136] (slot, pos, first, last)
    int * etm = nullptr, * h3 = nullptr;
    float * dlog = nullptr, * mbias = nullptr;
    // the GPU's share: query heads nh, experts [elo, ehi), vocabulary rows [vlo, vlo + vn); layer split: all of them
    int nh = NH, elo = 0, ehi = NE, vlo = 0, vn = VOCAB;
    float * pat = nullptr, * pmo = nullptr, * pso = nullptr;   // TP: attention / routed / shared parts [T][D] fp32
    float * amv = nullptr;                                     // row_max_k: each row's largest logit, its index
    float * rpv = nullptr; int * rpi = nullptr;                // row_max_k's parts (RM_PARTS per row)
    unsigned * acnt = nullptr;                                 // attn_fused_k: finished chunk blocks per (row, head group)
    int * ami = nullptr;
    cudaEvent_t evs[2];                                        // TP: parts ready (attention, MoE)
    // experts on tensor cores (passes of up to tcx::TN rows): activation maps, the chosen experts' list, raw gate / up
    // sums of two K parts [2][pairs][2 INTER], down sums [pairs][D]
    CUtensorMap tm_xq, tm_xq3, tm_xq3h;   // tm_xq3h: the act rows at half width (EXPERT_TP backbone)
    uint8_t * xg = nullptr;   // passes of more pairs than experts: an activation row a pair, in g.pord's order (order_rows_k), xgs its scales
    float * xgs = nullptr;
    int * tc_ue = nullptr, * tc_np = nullptr, * tc_pp = nullptr, * tc_nu = nullptr;
    float * tc_gu = nullptr, * tc_eo = nullptr;
    unsigned * tpf = nullptr, * tpc = nullptr;   // --tensor-parallel-flag: flags of sites 0 / 1 (added to by the other GPU), own counts
    unsigned * tpp = nullptr;                    // --tensor-parallel-flag: push kernel's block counter
    unsigned * hcc = nullptr;                    // hc_site_norm_k: finished blocks per row
    float * rat = nullptr, * rmo = nullptr, * rso = nullptr;   // --tensor-parallel-flag: the other GPU's parts, pushed here
    // --expert-cpu: this state's CPU job board; --two-batch-overlap: the pass's rows from r0, tn of
    // them; role 0 whole pass, 1 first half (A), 2 second half (B); the other half; events [NL] recorded after this half's
    // tier_cache_k + cx_post of each layer
    struct cx_job_t * cxj = nullptr;
    struct cx_dev_t * cxd = nullptr;
    int r0 = 0, tn = 0, tbo = 0;
    gpu_t * peer = nullptr;
    cudaEvent_t * evl = nullptr;
};

struct cfg_t
{
    int slots = 8, maxctx = 4096, tmax = 1024;
};

static cfg_t C;
// DSpark (--dspark, with --tensor-parallel 2): NDL drafter layers after the backbone (indices NL ..), drafting DB tokens a step from the
// mean input of the backbone layers DS_TGT; NED experts, TOPED chosen
constexpr int NDL = 3, DB = 5, NED = 128, TOPED = 3, DS_NOISE = 128799;
static const int DS_TGT[3] = {37, 38, 39};
static bool DSPARK = false;
static layer_t L[NL + NDL];
// --tensor-parallel 2: every layer on both GPUs, each with half of the query heads, of the experts, of the shared expert's width and
// of the vocabulary (LT[gpu][layer]); parts added over NVLink twice per layer
static bool TP = false;
// with --tensor-parallel 2: every backbone expert on both GPUs, half of its width (w1 / w3 rows, w2 columns) each, as vLLM's
// TP2, so the routed work is the same on both GPUs (the MoE site's end difference was 13.9 us mean); verification 7.72 ->
// 7.56 ms per step, DSpark tokens per step over 100 prompts the same within the standard error (2.368 / 2.326 +- 0.055);
// --no-expert-tensor-parallel: each GPU half of the experts (the drafter's experts stay so)
static bool EXPERT_TP = true;

// --expert-store DIR: the backbone's routed experts and the
// engram tables come from the LMDB store that the standalone program's store tool writes (databases expert / engram / meta; each
// value 4,080 pad bytes + the payload on a 4 KB boundary of data.mdb), read by O_DIRECT; --model is then the store's dense
// folder. The store's experts are already in the kernels' layout (scales in sf_at order).
static bool STORE = false;
// routed experts on tensor cores (exp_tc_k): passes of up to tcx::TN rows with TP; with the store, passes of more pairs than
// experts, from the GPU slots; --no-tc-exp: the per-pair kernels
static bool USE_TC_EXP = true;
static std::string STORE_DIR;
struct store_t
{
    MDB_env * env = nullptr;
    MDB_txn * rt = nullptr;
    MDB_dbi de = 0, dg = 0;
    uintptr_t base = 0;   // the start of data.mdb's mapping (value pointer - base = file offset)
    int dfd = -1;         // data.mdb opened with O_DIRECT
    int bfd = -1;         // data.mdb through the page cache (the experts: both GPUs' threads read the same values)
};
static store_t SS;
static uintptr_t store_map_base(const std::string & file)
{
    FILE * m = fopen("/proc/self/maps", "r");
    char line[4096];
    uintptr_t best = 0;
    while (m && fgets(line, sizeof line, m))
        if (strstr(line, file.c_str())) {
            unsigned long a, b, o;
            if (sscanf(line, "%lx-%lx %*s %lx", &a, &b, &o) == 3 && o == 0) best = a;
        }
    if (m) fclose(m);
    return best;
}
// a meta value of an open store ("" when absent)
static std::string store_meta(MDB_txn * t, const char * key)
{
    MDB_dbi d;
    MDB_val k{strlen(key), (void *)key}, v;
    if (mdb_dbi_open(t, "meta", 0, &d) || mdb_get(t, d, &k, &v)) return std::string();
    return std::string((const char *)v.mv_data, v.mv_size);
}
// the expert block of the store from its meta "format": ds41-h200-expert-1 (fp4) or ds41-expert-3bit-1 (E3); "estride" must
// match
static void store_format(MDB_txn * t)
{
    const std::string f = store_meta(t, "format"), es = store_meta(t, "estride");
    if (f.rfind("ds41-expert-3bit-1", 0) == 0) E3 = true, ESTRIDE = 2 * BW1 + 2 * ES1 + BW2 + ES2;
    else if (f.rfind("ds41-h200-expert-1", 0) != 0) { fprintf(stderr, "expert store %s: format '%s' is not one of the executor's\n", STORE_DIR.c_str(), f.c_str()); exit(1); }
    if (es != std::to_string(ESTRIDE)) { fprintf(stderr, "expert store %s: estride '%s', the format's is %ld\n", STORE_DIR.c_str(), es.c_str(), ESTRIDE); exit(1); }
}
static void store_open()
{
    int rc;
    if ((rc = mdb_env_create(&SS.env)) || (rc = mdb_env_set_mapsize(SS.env, 640ull << 30)) || (rc = mdb_env_set_maxdbs(SS.env, 4)) ||
        (rc = mdb_env_open(SS.env, STORE_DIR.c_str(), MDB_RDONLY | MDB_NOTLS | MDB_NOLOCK, 0600)) ||
        (rc = mdb_txn_begin(SS.env, nullptr, MDB_RDONLY, &SS.rt)) || (rc = mdb_dbi_open(SS.rt, "expert", 0, &SS.de)) ||
        (rc = mdb_dbi_open(SS.rt, "engram", 0, &SS.dg))) {
        fprintf(stderr, "expert store %s: %s\n", STORE_DIR.c_str(), mdb_strerror(rc));
        exit(1);
    }
    store_format(SS.rt);
    if (E3) { fprintf(stderr, "expert store %s: the 3-bit store runs on one GPU (its experts in the GPU / store tiers)\n", STORE_DIR.c_str()); exit(1); }
    SS.base = store_map_base(STORE_DIR + "/data.mdb");
    SS.dfd = open((STORE_DIR + "/data.mdb").c_str(), O_RDONLY | O_DIRECT);
    SS.bfd = open((STORE_DIR + "/data.mdb").c_str(), O_RDONLY);
    if (!SS.base || SS.dfd < 0 || SS.bfd < 0) { fprintf(stderr, "expert store: mapping / O_DIRECT open\n"); exit(1); }
}
// n bytes at file offset off into dst through the page cache
static void store_read_cached(void * dst, size_t off, size_t n)
{
    for (size_t got = 0; got < n;) {
        ssize_t r = pread(SS.bfd, (char *)dst + got, n - got, (off_t)(off + got));
        if (r <= 0) { fprintf(stderr, "expert store read: %s\n", strerror(errno)); exit(1); }
        got += (size_t)r;
    }
}
// --expert-store with --tensor-parallel 2 and the width split: a reader thread reads each backbone layer's 384 experts once
// (O_DIRECT, 16 threads) into one of two host slots; both GPUs' load threads cut their halves from it (two layers in flight)
struct xring_t
{
    uint8_t * buf[2] = {nullptr, nullptr};
    int layer[2] = {-1, -1}, done[2] = {2, 2};
    std::mutex m;
    std::condition_variable cv;
};
static xring_t XR;
static bool XR_ON = false;
static size_t store_payload(MDB_dbi d, const uint8_t * k, size_t kn, size_t * n);
static void store_read(void * dst, size_t off, size_t n);
static void xring_reader()
{
    for (int l = 0; l < NL; l++) {
        const int s = l & 1;
        {
            std::unique_lock<std::mutex> lk(XR.m);
            XR.cv.wait(lk, [&] { return XR.done[s] == 2; });
        }
        std::atomic<int> next{0};
        std::vector<std::thread> th;
        for (int k = 0; k < 16; k++)
            th.emplace_back([&] {
                for (int e; (e = next++) < NE;) {
                    const uint8_t key[4] = {(uint8_t)(l >> 8), (uint8_t)l, (uint8_t)(e >> 8), (uint8_t)e};
                    size_t n = 0, off = store_payload(SS.de, key, 4, &n);
                    if (off == SIZE_MAX || n != (size_t)ESTRIDE) { fprintf(stderr, "expert store: layer %d expert %d missing\n", l, e); exit(1); }
                    store_read(XR.buf[s] + (size_t)e * ESTRIDE, off, n);
                }
            });
        for (auto & x : th) x.join();
        {
            std::lock_guard<std::mutex> lk(XR.m);
            XR.layer[s] = l, XR.done[s] = 0;
        }
        XR.cv.notify_all();
    }
}
// the file offset and size of a store value's payload (key k of database d)
static size_t store_payload(MDB_dbi d, const uint8_t * k, size_t kn, size_t * n)
{
    MDB_val kk{kn, (void *)k}, vv;
    int rc = mdb_get(SS.rt, d, &kk, &vv);
    if (rc) return SIZE_MAX;
    *n = vv.mv_size - 4080;
    size_t off = (uintptr_t)vv.mv_data + 4080 - SS.base;
    if (off % 4096) { fprintf(stderr, "expert store: a value not page-aligned\n"); exit(1); }
    return off;
}
// n bytes at file offset off into dst (dst 4 KB aligned): O_DIRECT for the 4 KB multiple, the tail through the mapping
static void store_read(void * dst, size_t off, size_t n)
{
    const size_t na = n & ~(size_t)4095;
    for (size_t got = 0; got < na;) {
        ssize_t r = pread(SS.dfd, (char *)dst + got, na - got, (off_t)(off + got));
        if (r <= 0) { fprintf(stderr, "expert store read: %s\n", strerror(errno)); exit(1); }
        got += (size_t)r;
    }
    if (n > na) memcpy((char *)dst + na, (const char *)SS.base + off + na, n - na);
}
static layer_t LT[2][NL + NDL];
static gpu_t G[2];
static layer_t & lay(const gpu_t & g, int l) { return TP ? LT[g.dev][l] : L[l]; }
static bf16 * mh_at(const gpu_t & g, int l)
{
    for (int i = 0; i < 3; i++) if (DS_TGT[i] == l) return g.mh + i * D;
    return nullptr;
}
static st_set ST;

//------------------------------------------------------------
// loading
//------------------------------------------------------------
// tensor maps for exp_tc_k: a 4-bit matrix [N][Kv] of every expert (ESTRIDE apart), 128 values x 128 rows per copy, unpacked
// to one byte per value in shared memory; fp8 activation rows [rows][Kv], one 128-byte row piece per copy; 128-byte swizzle
static CUtensorMap tc_map4(const uint8_t * base, int Kv, int N, int E, long estr)
{
    CUtensorMap m;
    cuuint64_t dim[3] = {(cuuint64_t)Kv, (cuuint64_t)N, (cuuint64_t)E};
    cuuint64_t str[2] = {(cuuint64_t)Kv / 2, (cuuint64_t)estr};
    cuuint32_t box[3] = {tcx::KC, 128, 1}, es[3] = {1, 1, 1};
    CUresult r = cuTensorMapEncodeTiled(&m, CU_TENSOR_MAP_DATA_TYPE_16U4_ALIGN16B, 3, (void *)base, dim, str, box, es,
                                        CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                                        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    if (r != CUDA_SUCCESS) { fprintf(stderr, "tc_map4: %d\n", (int)r); exit(1); }
    return m;
}
// the 3-bit store's matrix [N][K / 32 blocks of 12 bytes] of every slot as bytes, 48 bytes (one stage's 128 values) x 128
// rows per copy, no swizzle (exp_tc_k B3 unpacks it)
static CUtensorMap tc_map3(const uint8_t * base, int Kv, int N, int E, long estr)
{
    CUtensorMap m;
    const cuuint64_t rb = (cuuint64_t)Kv / 32 * 12;
    cuuint64_t dim[3] = {rb, (cuuint64_t)N, (cuuint64_t)E};
    cuuint64_t str[2] = {rb, (cuuint64_t)estr};
    cuuint32_t box[3] = {48, 128, 1}, es[3] = {1, 1, 1};
    CUresult r = cuTensorMapEncodeTiled(&m, CU_TENSOR_MAP_DATA_TYPE_UINT8, 3, (void *)base, dim, str, box, es, CU_TENSOR_MAP_INTERLEAVE_NONE,
                                        CU_TENSOR_MAP_SWIZZLE_NONE, CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    if (r != CUDA_SUCCESS) { fprintf(stderr, "tc_map3: %d\n", (int)r); exit(1); }
    return m;
}
static CUtensorMap tc_map8(const uint8_t * base, int Kv, int rows, int box_rows = 1)
{
    CUtensorMap m;
    cuuint64_t dim[2] = {(cuuint64_t)Kv, (cuuint64_t)rows};
    cuuint64_t str[1] = {(cuuint64_t)Kv};
    cuuint32_t box[2] = {tcx::KC, (cuuint32_t)box_rows}, es[2] = {1, 1};
    CUresult r = cuTensorMapEncodeTiled(&m, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, (void *)base, dim, str, box, es, CU_TENSOR_MAP_INTERLEAVE_NONE,
                                        CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    if (r != CUDA_SUCCESS) { fprintf(stderr, "tc_map8: %d\n", (int)r); exit(1); }
    return m;
}
static void * dalloc(size_t n)
{
    void * p;
    if (cudaMalloc(&p, n) != cudaSuccess) {
        size_t fr = 0, tot = 0;
        cudaGetLastError();
        cudaMemGetInfo(&fr, &tot);
        fprintf(stderr, "dalloc %.3f GB failed (free %.1f GB)\n", n / 1e9, fr / 1e9);
        exit(1);
    }
    CK(cudaMemset(p, 0, n));
    return p;
}

//------------------------------------------------------------
// the expert store (LMDB, made by the store tool) and the expert tiers — every routed expert of the 40 layers
// is in exactly one of: a GPU slot (one LRU over all layers), a pinned RAM slot. A chosen expert in RAM swaps with the
// least recently used GPU expert (RAM -> GPU staging, GPU -> the freed RAM slot, staging -> the GPU slot). The store is
// read at start (O_DIRECT at each expert's 4 KB-aligned file offset). Engram tables are read from the store's mapping by
// the host (rows gathered per pass). Temporary names: --expert-store, LMDB databases expert / engram
// SSD tier (TIER.ssd; tier_fill chooses it when the experts not on the GPU do not fit in host memory, or the GPU shares the
// CPU's memory): no RAM tier; an expert is in a GPU slot or only in the store. tier_cache_k's plan then names store reads, host
// threads (ssd_reader) read them with O_DIRECT into pinned staging slots, tier_read_k waits for them and tier_copy_k moves them
// into the GPU slots; a victim is dropped (the store keeps every expert). The same experts, so the same bits
//------------------------------------------------------------
static long RAM_BYTES_MAX = 0;   // --expert-host-bytes: the RAM tier's limit (0: what the experts not on the GPU need)
// the tier tables live on the GPU (tier_cache_k decides hits, victims and copies with no host sync, so a decode step is one
// CUDA graph); spare GPU / RAM slots make a swap one copy in each PCIe direction at once (tier_copy_k reads / writes the
// mapped pinned RAM)
struct tier_dev_t
{
    int * where;              // expert key (layer * NE + e) -> GPU slot (>= 0) or -(RAM slot + 1) (ssd: -(key + 1))
    int * gown;               // GPU slot -> expert key (-1: a spare)
    unsigned * last;          // GPU slot -> tick of its last use (0xffffffff: a spare, never a victim)
    int * gsp, * rsp;         // [nspare] spare GPU slots / spare RAM slots
    unsigned * tick;          // one tick per MoE layer pass
    unsigned long long * stat;   // [0] hits, [1] swaps, [2] swaps of the next-layer prefetch
    int * pn, * p_src, * p_dst, * p_vic, * p_out;   // this round's plan: RAM p_src -> GPU p_dst, GPU p_vic -> RAM p_out
                                                     // (pn [CX_SETS]: --expert-cpu keeps a plan per set of layers, nspare / CX_SETS each)
                                                     // (ssd: p_src = the expert's key, staged in slot j of plan entry j; no p_out)
    int nphys, nspare, ssd;
    // --expert-cpu: the side swaps go by the copy engines, issued by a host thread (cx_copier) from a board in mapped host
    // memory: the plan (p_* and pn above live there), pseq [CX_SETS] bumped by the GPU after a set's plan, dseq set by the host
    // when its copies are done; a set is planned again only when dseq = pseq
    volatile unsigned * pseq, * dseq;
    unsigned * pseq_dev;
    int * nr;     // --expert-cpu-prefill: how many of the current layer's missing experts are swapped (the rest go to the CPU)
    int * rank;   // [NE] --expert-cpu-prefill: the layer's missing experts by pairs, most first (-1: not missing)
};
struct tier_t
{
    MDB_env * env = nullptr, * genv = nullptr;   // genv: the store of the engram tables when meta "engram.store" names one
    MDB_txn * rt = nullptr, * grt = nullptr;
    MDB_dbi de, dg;
    uintptr_t base = 0;
    int dfd = -1;
    uint8_t * gpool = nullptr, * hpool = nullptr, * hpool_d = nullptr, * plan_h = nullptr;
    int nslot = 0, nram = 0, nspare = 32;
    bool ssd = false;
    CUtensorMap tm_w1, tm_w3, tm_w2;   // exp_tc_k: the experts' matrices in the GPU slots (fp4 tc_map4, 3-bit tc_map3)
    std::vector<size_t> off;   // ssd: every expert's file offset (key order)
    tier_dev_t d{};
    // engram (layers 1, 14): chunk pointers of embed.weight / embed.scale in the mapping; compact rows of a pass
    std::vector<const uint8_t *> ew[2], esc[2];
    size_t echunk = 0;
    uint8_t * etab_h[2] = {}, * esc_h[2] = {}, * etab_d[2] = {}, * esc_d[2] = {};
    long long * eid_ident = nullptr;
    // next-layer prefetch (--expert-prefetch): layer l + 1's gate on layer l's FFN input, its predicted
    // experts made resident on a side stream while layer l's experts run
    float * pf_glog = nullptr, * pf_ew = nullptr;
    int * pf_eidx = nullptr, * pf_eslot = nullptr;
    cudaStream_t pst = nullptr;
    cudaEvent_t ev_fork = nullptr, ev_pf = nullptr;
    bool pending = false;
};
static tier_t TIER;
static bool USE_PREFETCH = false;
// (token, expert) pairs of a pass on tensor cores at most (pair_chunks_k's shared memory)
constexpr int k_tc_pairs = 12288;
constexpr int TIER_NMAX = 4096;   // route ids of a pass the cache kernel holds (T * TOPE)

// one round of the chosen experts of layer l: round 0 refreshes the hits; up to nspare experts still in RAM (first use
// order) get a spare GPU slot each, the least recently used GPU experts (not used in this pass) go to spare RAM slots;
// the plan for tier_copy_k; eslot = every chosen expert's GPU slot (complete after the last round)
// pf > 0: a prefetch of at most pf experts (route order: the highest scores first; no hit counts; the previous pass's experts,
// still being read, are not victims either)
// cx (--expert-cpu): every miss is computed by the CPU from RAM (eslot taken before the plan, so it stays negative), counted as
// a miss; up to pf of them are also swapped in on a side stream (spares, plan and pn of set par = l mod CX_SETS; a set's copy
// must be done when the layer CX_SETS later plans again, so the experts of the next CX_SETS - 1 layers are not victims: their
// CPU work could read a RAM slot being written)
#define CX_SETS 8
// cx with pf < 0: hits and misses only (eslot, LRU, counts), no plan; eidx2 / n2: another list whose misses are also swap
// candidates (--two-batch-overlap: the second half plans for both halves, after both read the layer's slots)
// split (--expert-cpu-prefill, percent of a layer's missing experts swapped): with cx and pf < 0, the missing experts ranked by
// their pairs in the pass, most first (t.rank), and how many to swap (*t.nr; the rest go to the CPU, not counted here: an
// expert of many rows is cheap on the GPU, its copy costs the same); without cx, round r + 1 is swap round r (no tick, no hit
// count: the cx call did them) and swaps ranks nspare r .. min(*t.nr, nspare (r + 1)) - 1
__global__ void __launch_bounds__(1024) tier_cache_k(tier_dev_t t, const int * eidx, int n, int l, int round, int * eslot, int pf, int cx, int par,
                                                    const int * eidx2, int n2, int split)
{
    gd_wait();
    gd_launch();
    const int left = split && !cx ? *t.nr - t.nspare * (round - 1) : 0;
    if (split && !cx && left <= 0) {
        if (threadIdx.x == 0) t.pn[0] = 0;
        return;
    }
    __shared__ int first[NE], se[TIER_NMAX], miss[64], vic[64], nm, cnt[NE];
    __shared__ unsigned now_s;
    __shared__ unsigned long long red[32];
    const int tid = threadIdx.x;
    for (int e = tid; e < NE; e += blockDim.x) first[e] = 0x7fffffff, cnt[e] = 0;
    if (tid == 0) now_s = round == 0 ? ++*t.tick : *t.tick;
    __syncthreads();
    const unsigned now = now_s;
    const int N = n + n2;
    for (int i = tid; i < N; i += blockDim.x) {
        const int e = i < n ? eidx[i] : eidx2[i - n];
        se[i] = e;
        atomicMin(&first[e], i);
        if (split) atomicAdd(&cnt[e], 1);
        if (round == 0 && i < n) {
            const int w = t.where[l * NE + e];
            if (w >= 0 && atomicExch(&t.last[w], now) != now && (!pf || cx)) atomicAdd(&t.stat[0], 1ull);
        }
    }
    __syncthreads();
    for (int e = tid; e < NE; e += blockDim.x)   // first[e] < 0: used and still in RAM
        if (first[e] != 0x7fffffff && t.where[l * NE + e] < 0) first[e] = -first[e] - 1;
    if (cx)
        for (int i = tid; i < n; i += blockDim.x) eslot[i] = t.where[l * NE + se[i]];
    __syncthreads();
    if (split && cx)
        for (int e = tid; e < NE; e += blockDim.x) {
            int r = -1;
            if (first[e] < 0) {
                r = 0;
                for (int f = 0; f < NE; f++) r += first[f] < 0 && (cnt[f] > cnt[e] || (cnt[f] == cnt[e] && f < e));
            }
            t.rank[e] = r;
        }
    const int base = cx ? par * (t.nspare / CX_SETS) : 0;
    if (cx && pf >= 0 && tid == 0) {   // the set's previous side copies done (the copier thread; a stall of 10 s traps)
        unsigned long long t0, t1;
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
        while (t.dseq[par] != t.pseq_dev[par]) {
            asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t1));
            if (t1 - t0 > 10000000000ull) __trap();
        }
    }
    if (tid == 0) {
        int m = 0;
        if (cx) {   // all counted; the first pf planned
            int all = 0;
            for (int i = 0; i < N; i++)
                if (first[se[i]] == -i - 1) {
                    if (i < n) all++;
                    if (m < min(pf, t.nspare / CX_SETS)) miss[m++] = se[i];
                }
            if (split) *t.nr = (all * split + 99) / 100;
            else atomicAdd(&t.stat[1], (unsigned long long)all);
        } else if (split) {   // ranks nspare (round - 1) ..
            const int base = t.nspare * (round - 1);
            m = min(left, t.nspare);
            for (int e = 0; e < NE; e++) {
                const int r = t.rank[e] - base;
                if (r >= 0 && r < m) miss[r] = e;
            }
        } else
            for (int i = 0, cap = pf ? min(pf, t.nspare) : t.nspare; i < n && m < cap; i++)
                if (first[se[i]] == -i - 1) miss[m++] = se[i];
        nm = m;
        if (!cx || pf >= 0) t.pn[cx ? par : 0] = m;
    }
    __syncthreads();
    const int m = nm;
    const unsigned lim = pf && !cx ? now - 1 : now;

    for (int k = 0; k < m; k++) {   // victims: the smallest (tick, slot) not used in this pass (spares: 0xffffffff)
        unsigned long long best = ~0ull;
        for (int sl = tid; sl < t.nphys; sl += blockDim.x) {
            const unsigned u = t.last[sl];
            if (u < lim && !(cx && (t.gown[sl] / NE - l + NL) % NL < CX_SETS)) best = min(best, ((unsigned long long)u << 32) | (unsigned)sl);
        }
        for (int o = 16; o; o >>= 1) best = min(best, __shfl_xor_sync(0xffffffffu, best, o));
        if ((tid & 31) == 0) red[tid >> 5] = best;
        __syncthreads();
        if (tid < 32) {
            best = tid < (int)(blockDim.x >> 5) ? red[tid] : ~0ull;
            for (int o = 16; o; o >>= 1) best = min(best, __shfl_xor_sync(0xffffffffu, best, o));
            if (tid == 0) {
                if (best == ~0ull) __trap();   // a pass needs more experts than the GPU slots
                vic[k] = (int)(best & 0xffffffffu);
                t.last[vic[k]] = now;
            }
        }
        __syncthreads();
    }
    if (tid < m) {
        const int j = base + tid;
        if (t.ssd) {   // read from the store into staging slot j; the victim is dropped
            const int x = l * NE + miss[tid], g2 = t.gsp[j], sv = vic[tid], v = t.gown[sv];
            if (v < 0) __trap();
            t.p_src[j] = x, t.p_dst[j] = g2, t.p_vic[j] = sv;
            t.where[x] = g2, t.gown[g2] = x, t.last[g2] = now;
            t.where[v] = -(v + 1);
            t.gown[sv] = -1, t.last[sv] = 0xffffffffu;
            t.gsp[j] = sv;
        } else {
        const int x = l * NE + miss[tid], r = -t.where[x] - 1, g2 = t.gsp[j], sv = vic[tid], v = t.gown[sv], r2 = t.rsp[j];
        if (v < 0) __trap();
        t.p_src[j] = r, t.p_dst[j] = g2, t.p_vic[j] = sv, t.p_out[j] = r2;
        t.where[x] = g2, t.gown[g2] = x, t.last[g2] = now;
        t.where[v] = -(r2 + 1);
        t.gown[sv] = -1, t.last[sv] = 0xffffffffu;
        t.gsp[j] = sv, t.rsp[j] = r;   // after the copies: the victim's GPU slot and the incoming expert's RAM slot are spares
        }
    }
    if (tid == 0) atomicAdd(&t.stat[pf || cx ? 2 : 1], (unsigned long long)m);
    __threadfence_system();
    __syncthreads();
    if (cx && tid == 0 && m) t.pseq[par] = ++t.pseq_dev[par];   // the copier thread takes the set's plan
    if (!cx)
        for (int i = tid; i < n; i += blockDim.x) eslot[i] = t.where[l * NE + se[i]];
}
// ssd: the round's plan handed to the host (pseq[0]); ends when its experts are in the staging slots (dseq[0] = pseq[0]). A stall
// of 120 s traps (an NVMe command can take its 30 s timeout)
__global__ void tier_read_k(tier_dev_t t)
{
    gd_wait();
    gd_launch();
    if (threadIdx.x || !t.pn[0]) return;
    __threadfence_system();
    const unsigned s = ++t.pseq_dev[0];
    t.pseq[0] = s;
    __threadfence_system();
    unsigned long long t0, t1;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
    while (t.dseq[0] != s) {
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t1));
        if (t1 - t0 > 120000000000ull) __trap();
    }
    __threadfence_system();
}
// the plan's copies, both PCIe directions at once: RAM p_src -> GPU p_dst, GPU p_vic -> RAM p_out, in 64 KB pieces (one
// division a piece; a 16-byte piece with its own 64-bit division, the engine's copy_k layout, took 18.2 against 15.8 ms a step)
__host__ __device__ inline int cx_base(int par, int nspare) { return par * (nspare / CX_SETS); }
__global__ void __launch_bounds__(512) tier_copy_k(tier_dev_t t, uint8_t * gpool, uint8_t * hpool, long estride, int par)
{
    gd_wait();
    gd_launch();
    const int n = t.pn[par], base = cx_base(par, t.nspare);
    // ssd: the staging slots -> GPU p_dst only
    const long CH = 1 << 16, nch = (estride + CH - 1) / CH, items = (t.ssd ? 1L : 2L) * n * nch;
    for (long it = blockIdx.x; it < items; it += gridDim.x) {
        const int dir = t.ssd ? 0 : (int)(it & 1);
        const long rest = t.ssd ? it : it >> 1, e = base + rest / nch, c = rest % nch, off = c * CH, len = min(CH, estride - off);
        const uint8_t * src = dir ? gpool + (long)t.p_vic[e] * estride : hpool + (t.ssd ? e : (long)t.p_src[e]) * estride;
        uint8_t * dst = dir ? hpool + (long)t.p_out[e] * estride : gpool + (long)t.p_dst[e] * estride;
        const int4 * s4 = (const int4 *)(src + off);
        int4 * d4 = (int4 *)(dst + off);
        const int n4 = (int)(len / 16), B = blockDim.x;
        for (int k = threadIdx.x; k < n4; k += 4 * B) {
            int4 v[4];
#pragma unroll
            for (int u = 0; u < 4; u++) if (k + u * B < n4) v[u] = s4[k + u * B];
#pragma unroll
            for (int u = 0; u < 4; u++) if (k + u * B < n4) d4[k + u * B] = v[u];
        }
    }
}

static uintptr_t map_base_of(const std::string & file)
{
    FILE * m = fopen("/proc/self/maps", "r");
    char line[1024];
    uintptr_t best = 0;
    while (fgets(line, sizeof line, m))
        if (strstr(line, file.c_str())) {
            unsigned long a, b, o;
            if (sscanf(line, "%lx-%lx %*s %lx", &a, &b, &o) == 3 && o == 0) best = a;
        }
    fclose(m);
    return best;
}
// the store's file offset of expert (l, e): its payload starts on a page boundary (the store tool)
static size_t expert_off(int l, int e)
{
    uint8_t k[4] = {(uint8_t)(l >> 8), (uint8_t)l, (uint8_t)(e >> 8), (uint8_t)e};
    MDB_val kk{4, k}, vv;
    int rc = mdb_get(TIER.rt, TIER.de, &kk, &vv);
    if (rc || vv.mv_size != 4080 + (size_t)ESTRIDE) { fprintf(stderr, "expert store: layer %d expert %d: %s\n", l, e, rc ? mdb_strerror(rc) : "size"); exit(1); }
    size_t off = (uintptr_t)vv.mv_data + 4080 - TIER.base;
    if (off % 4096) { fprintf(stderr, "expert store: layer %d expert %d not page-aligned\n", l, e); exit(1); }
    return off;
}
static void read_direct(void * dst, size_t off, size_t n)
{
    for (size_t got = 0; got < n;) {
        ssize_t r = pread(TIER.dfd, (char *)dst + got, n - got, (off_t)(off + got));
        if (r <= 0) { fprintf(stderr, "expert store read: %s\n", strerror(errno)); exit(1); }
        got += (size_t)r;
    }
}
// --expert-cpu: the pairs whose expert is in RAM (eslot < 0) posted to the CPU workers with the pass's fp8
// rows; seq bumped last (cx_wait_k waits for done = seq)
struct cx_dev_t
{
    unsigned seq;
    int n;
};
// eidx / rank / nr (--expert-cpu-prefill): only the pairs of missing experts of rank *nr and beyond (tier_cache_k's ranks)
__global__ void __launch_bounds__(256) cx_post_k(cx_job_t * job, cx_dev_t * cd, const int * eslot, const float * ew, int np, int tope, int T,
                                                 const uint8_t * xq, const float * xs, const int * eidx, const int * rank, const int * nr)
{
    gd_wait();
    gd_launch();
    __shared__ int k_s;
    if (threadIdx.x == 0) {
        int k = 0;
        const int skip = eidx ? *nr : 0;
        for (int i = 0; i < np; i++)
            if (eslot[i] < 0) {
                if (eidx && rank[eidx[i]] < skip) continue;
                job->pair[k] = i, job->tok[k] = i / tope, job->ram[k] = -eslot[i] - 1, job->wt[k] = ew[i], k++;
            }
        k_s = k;
    }
    __syncthreads();
    if (!k_s) {
        if (threadIdx.x == 0) cd->n = 0;
        return;
    }
    for (int i = threadIdx.x; i < T * CX_D / 16; i += blockDim.x) ((uint4 *)job->xq)[i] = ((const uint4 *)xq)[i];
    for (int i = threadIdx.x; i < T * CX_D / 32; i += blockDim.x) ((float *)job->xs)[i] = xs[i];
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) {
        job->n = k_s;
        cd->n = k_s;
        __threadfence_system();
        job->seq = ++cd->seq;
    }
}
// waits for the CPU's rows (done = seq; a stall of 10 s traps) and copies them into the expert outputs eo [pairs][D]
__global__ void __launch_bounds__(512) cx_wait_k(cx_job_t * job, const cx_dev_t * cd, bf16 * eo)
{
    gd_wait();
    gd_launch();
    const int n = cd->n;
    if (!n) return;
    if (threadIdx.x == 0) {
        unsigned long long t0;
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
        while (job->done != cd->seq) {
            unsigned long long t1;
            asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t1));
            if (t1 - t0 > 10000000000ull) __trap();
        }
    }
    __syncthreads();
    for (int k = blockIdx.x; k < n; k += gridDim.x) {
        const int p = job->pair[k];
        for (int i = threadIdx.x; i < CX_D / 8; i += blockDim.x) ((uint4 *)(eo + (long)p * CX_D))[i] = __ldcv((const uint4 *)job->out[k] + i);
    }
}
// before a pass that swaps on the main stream with all the spares (prefill): every side copy done
__global__ void cx_copies_done_k(tier_dev_t t)
{
    gd_wait();
    gd_launch();
    if (threadIdx.x < CX_SETS)
        while (t.dseq[threadIdx.x] != t.pseq_dev[threadIdx.x]) {}
}
static int CX_WORKERS = 0;   // --expert-cpu N[,SWAP]: N CPU workers compute the experts in RAM in decode passes;
static int CX_SWAP = 2;   // SWAP of a layer's misses also swapped in beside (copy engines, cx_copier)
static int CX_PREFILL = 0;   // --expert-cpu-prefill PCT: passes beyond decode: PCT % of the missing experts swapped, the CPU computes the rest
static std::thread CX_COPIER;
static std::atomic<bool> CX_COPIER_STOP{false};
// the side swaps of --expert-cpu by the copy engines: a set's plan (pseq bumped by tier_cache_k) -> RAM -> GPU on one stream and
// the victims GPU -> RAM on another (both PCIe directions at once), then dseq = pseq
static void cx_copier(int cpu)
{
    if (cpu >= 0) { cpu_set_t one; CPU_ZERO(&one); CPU_SET(cpu, &one); sched_setaffinity(0, sizeof one, &one); }
    CK(cudaSetDevice(0));
    cudaStream_t up, down;
    CK(cudaStreamCreateWithFlags(&up, cudaStreamNonBlocking));
    CK(cudaStreamCreateWithFlags(&down, cudaStreamNonBlocking));
    const tier_dev_t & d = TIER.d;
    // host views of the board (mapped: the same bytes)
    int * pn = (int *)TIER.plan_h, * src = pn + CX_SETS, * dst = src + d.nspare, * vic = dst + d.nspare, * out = vic + d.nspare;
    volatile unsigned * pseq = (volatile unsigned *)(out + d.nspare), * dseq = pseq + CX_SETS;
    while (!CX_COPIER_STOP.load(std::memory_order_relaxed)) {
        bool any = false;
        for (int p = 0; p < CX_SETS; p++) {
            const unsigned s = pseq[p];
            if (s == dseq[p]) continue;
            any = true;
            std::atomic_thread_fence(std::memory_order_acquire);
            const int n = pn[p], base = cx_base(p, d.nspare);
            for (int i = 0; i < n; i++) {
                const int j = base + i;
                CK(cudaMemcpyAsync(TIER.gpool + (size_t)dst[j] * ESTRIDE, TIER.hpool + (size_t)src[j] * ESTRIDE, ESTRIDE, cudaMemcpyHostToDevice, up));
                CK(cudaMemcpyAsync(TIER.hpool + (size_t)out[j] * ESTRIDE, TIER.gpool + (size_t)vic[j] * ESTRIDE, ESTRIDE, cudaMemcpyDeviceToHost, down));
            }
            CK(cudaStreamSynchronize(up));
            CK(cudaStreamSynchronize(down));
            std::atomic_thread_fence(std::memory_order_release);
            dseq[p] = s;
        }
#if defined(__x86_64__)
        if (!any) _mm_pause();
#else
        if (!any) std::this_thread::yield();
#endif
    }
}
// ssd: the store reads of a plan. ssd_reader watches pseq[0], hands the plan's experts in pieces to SSD_THREADS readers
// (O_DIRECT into the pinned staging slots; Jetson AGX Thor NVMe: 1 / 4 / 8 / 16 readers 3.7 / 4.5 / 4.6 / 4.9 GB/s), then dseq[0]
constexpr int SSD_THREADS = 8, SSD_PIECES = 4;
static struct ssd_t
{
    std::thread main;
    std::vector<std::thread> th;
    std::mutex mu;
    std::condition_variable go, fin;
    unsigned gen = 0;
    int items = 0, next = 0, left = 0;
    bool stop = false;
    double busy = 0;   // seconds with reads outstanding
    long n = 0;        // experts read
} SSD;
static void ssd_worker()
{
    const size_t piece = ((size_t)ESTRIDE / SSD_PIECES + 4095) / 4096 * 4096;
    const int * src = (const int *)TIER.plan_h + CX_SETS;
    unsigned seen = 0;
    std::unique_lock<std::mutex> g(SSD.mu);
    for (;;) {
        SSD.go.wait(g, [&] { return SSD.stop || (SSD.gen != seen && SSD.next < SSD.items); });
        if (SSD.stop) return;
        while (SSD.next < SSD.items) {
            const int i = SSD.next++;
            g.unlock();
            const int j = i / SSD_PIECES;
            const size_t p = (size_t)(i % SSD_PIECES) * piece, n = std::min(piece, (size_t)ESTRIDE - p);
            read_direct(TIER.hpool + (size_t)j * ESTRIDE + p, TIER.off[src[j]] + p, n);
            g.lock();
            if (!--SSD.left) SSD.fin.notify_one();
        }
        seen = SSD.gen;
    }
}
static void ssd_reader()
{
    const int * pn = (const int *)TIER.plan_h;
    volatile unsigned * pseq = (volatile unsigned *)(pn + CX_SETS + 4 * TIER.nspare), * dseq = pseq + CX_SETS;
    double idle = now_s();
    for (;;) {
        const unsigned s = pseq[0];
        if (s == dseq[0]) {
            {
                std::lock_guard<std::mutex> g(SSD.mu);
                if (SSD.stop) return;
            }
            // between the passes of a running request a plan comes within a millisecond; idle: 1 ms naps
            if (now_s() - idle > 0.05) std::this_thread::sleep_for(std::chrono::milliseconds(1));
            else std::this_thread::yield();
            continue;
        }
        std::atomic_thread_fence(std::memory_order_acquire);
        const double t0 = now_s();
        {
            std::unique_lock<std::mutex> g(SSD.mu);
            SSD.items = SSD.left = pn[0] * SSD_PIECES, SSD.next = 0, SSD.gen++, SSD.n += pn[0];
            SSD.go.notify_all();
            SSD.fin.wait(g, [] { return SSD.left == 0; });
        }
        idle = now_s(), SSD.busy += idle - t0;
        std::atomic_thread_fence(std::memory_order_release);
        dseq[0] = s;
    }
}
static void ssd_start()
{
    for (int i = 0; i < SSD_THREADS; i++) SSD.th.emplace_back(ssd_worker);
    SSD.main = std::thread(ssd_reader);
}
static void ssd_stop()
{
    if (!SSD.main.joinable()) return;
    {
        std::lock_guard<std::mutex> g(SSD.mu);
        SSD.stop = true;
        SSD.go.notify_all();
    }
    SSD.main.join();
    for (auto & t : SSD.th) t.join();
    SSD.th.clear();
}
static cx_job_t * CX_JOB = nullptr, * CX_JOB_D = nullptr;
static cx_dev_t * CX_DEV = nullptr;
static void tier_open()
{
    int rc;
    if ((rc = mdb_env_create(&TIER.env)) || (rc = mdb_env_set_mapsize(TIER.env, 640ull << 30)) || (rc = mdb_env_set_maxdbs(TIER.env, 4)) ||
        (rc = mdb_env_open(TIER.env, STORE_DIR.c_str(), MDB_RDONLY | MDB_NOTLS | MDB_NOLOCK, 0600)) ||
        (rc = mdb_txn_begin(TIER.env, nullptr, MDB_RDONLY, &TIER.rt)) || (rc = mdb_dbi_open(TIER.rt, "expert", 0, &TIER.de))) {
        fprintf(stderr, "expert store %s: %s\n", STORE_DIR.c_str(), mdb_strerror(rc));
        exit(1);
    }
    store_format(TIER.rt);
    if (E3 && CX_WORKERS) { fprintf(stderr, "expert store %s: --expert-store-cpu computes fp4 experts, not the 3-bit store's\n", STORE_DIR.c_str()); exit(1); }
    // the engram tables: in this store, or in the one its meta "engram.store" names (ds41_store_3bit leaves them in the source)
    const std::string gs = store_meta(TIER.rt, "engram.store");
    MDB_txn * gt = TIER.rt;
    if (!gs.empty()) {
        if ((rc = mdb_env_create(&TIER.genv)) || (rc = mdb_env_set_mapsize(TIER.genv, 640ull << 30)) || (rc = mdb_env_set_maxdbs(TIER.genv, 4)) ||
            (rc = mdb_env_open(TIER.genv, gs.c_str(), MDB_RDONLY | MDB_NOTLS | MDB_NOLOCK, 0600)) ||
            (rc = mdb_txn_begin(TIER.genv, nullptr, MDB_RDONLY, &TIER.grt))) {
            fprintf(stderr, "expert store %s: engram store %s: %s\n", STORE_DIR.c_str(), gs.c_str(), mdb_strerror(rc));
            exit(1);
        }
        gt = TIER.grt;
    }
    if ((rc = mdb_dbi_open(gt, "engram", 0, &TIER.dg))) {
        fprintf(stderr, "expert store %s: engram tables: %s\n", gs.empty() ? STORE_DIR.c_str() : gs.c_str(), mdb_strerror(rc));
        exit(1);
    }
    TIER.base = map_base_of(STORE_DIR + "/data.mdb");
    TIER.dfd = open((STORE_DIR + "/data.mdb").c_str(), O_RDONLY | O_DIRECT);
    if (!TIER.base || TIER.dfd < 0) { fprintf(stderr, "expert store: mapping / O_DIRECT open\n"); exit(1); }
    // engram chunk pointers (the read transaction stays open: the pointers stay valid)
    for (int li = 0; li < 2; li++) {
        const int l = li ? 14 : 1;
        for (int part = 0; part < 2; part++)
            for (int c = 0;; c++) {
                uint8_t k[5] = {(uint8_t)(l >> 8), (uint8_t)l, (uint8_t)part, (uint8_t)(c >> 8), (uint8_t)c};
                MDB_val kk{5, k}, vv;
                if (mdb_get(gt, TIER.dg, &kk, &vv)) break;
                (part ? TIER.esc[li] : TIER.ew[li]).push_back((const uint8_t *)vv.mv_data + 4080);
                if (!TIER.echunk) TIER.echunk = vv.mv_size - 4080;
            }
        if (TIER.ew[li].empty() || TIER.esc[li].empty()) { fprintf(stderr, "expert store: engram layer %d missing\n", l); exit(1); }
    }
}
// bytes of host memory the kernel can give (MemAvailable: free and reclaimable page cache), 0 when unknown
static size_t host_avail()
{
    unsigned long long kb = 0;
    if (FILE * f = fopen("/proc/meminfo", "r")) {
        char line[128];
        while (fgets(line, sizeof line, f)) if (sscanf(line, "MemAvailable: %llu kB", &kb) == 1) break;
        fclose(f);
    }
    return (size_t)kb << 10;
}
// after the dense weights and buffers: GPU slots from the free memory (a margin kept), RAM slots for the rest, nspare spares
// of each; every expert read from the store once (8 threads, O_DIRECT), the first nslot (expert-major over the layers) to the
// GPU; the tables to the GPU
static void tier_fill()
{
    const int NX = NL * NE, NS = TIER.nspare;
    size_t fr, tot;
    int shared = 0;
    CK(cudaMemGetInfo(&fr, &tot));
    CK(cudaDeviceGetAttribute(&shared, cudaDevAttrIntegrated, 0));
    size_t margin = 1ull << 30;   // peak use while running (8 users, two halves): 6.2 of a 6 GB margin left free
    const size_t avail = host_avail(), keep = 8ull << 30;
    if (shared) {
        // the GPU's memory is the host's: what the kernel can give (page cache included), less the staging slots and keep (the
        // system, the server, buffers made later)
        fr = std::min(tot, std::max(fr, avail)), margin = keep + (size_t)NS * ESTRIDE;
        if (fr < margin + (size_t)(NE + NS) * ESTRIDE) { fprintf(stderr, "expert tiers: %.1f GB of memory left, too little for the experts of one layer\n", fr / 1e9); exit(1); }
    }
    TIER.nslot = (int)std::min<long>(NX, (long)((fr - margin) / ESTRIDE) - NS);
    TIER.nram = NX - TIER.nslot;
    TIER.ssd = TIER.nram && (shared || (avail && (size_t)(TIER.nram + NS) * ESTRIDE + keep > avail));
    if (TIER.ssd) {
        TIER.nram = 0;   // hpool: the NS staging slots
        TIER.off.resize(NX);
        for (int x = 0; x < NX; x++) TIER.off[x] = expert_off(x / NE, x % NE);
    }
    fprintf(stderr, "expert tiers: GPU free %.1f of %.1f GB after the dense weights -> %d GPU slots%s\n", fr / 1e9, tot / 1e9, TIER.nslot,
            TIER.ssd ? "; the other experts are read from the store when they are chosen" : "");
    if (RAM_BYTES_MAX && (long)(TIER.nram + NS) * ESTRIDE > RAM_BYTES_MAX) {
        fprintf(stderr, "expert tiers: %d experts need %.1f GB of RAM, --expert-host-bytes allows %.1f GB (the SSD tier is not in this version)\n",
                TIER.nram + NS, (TIER.nram + NS) * (double)ESTRIDE / 1e9, RAM_BYTES_MAX / 1e9);
        exit(1);
    }
    const int nphys = TIER.nslot + NS;
    TIER.gpool = (uint8_t *)dalloc((size_t)nphys * ESTRIDE);
    if (USE_TC_EXP && qml_dk_has_tcgen05 && !E3) {
        TIER.tm_w1 = tc_map4(TIER.gpool, D, INTER, nphys, ESTRIDE);
        TIER.tm_w3 = tc_map4(TIER.gpool + EW1 + ES1, D, INTER, nphys, ESTRIDE);
        TIER.tm_w2 = tc_map4(TIER.gpool + 2 * EW1 + 2 * ES1, INTER, D, nphys, ESTRIDE);
    } else if (USE_TC_EXP && qml_dk_has_tcgen05) {
        TIER.tm_w1 = tc_map3(TIER.gpool, D, INTER, nphys, ESTRIDE);
        TIER.tm_w3 = tc_map3(TIER.gpool + BW1 + ES1, D, INTER, nphys, ESTRIDE);
        TIER.tm_w2 = tc_map3(TIER.gpool + 2 * BW1 + 2 * ES1, INTER, D, nphys, ESTRIDE);
    }
    {
        // 2 MB pages (transparent huge pages), then pinned and mapped: the CPU reads an expert at 212 against 139 GB/s with the
        // 4 KB pages of cudaHostAlloc (22 threads, 18.8 MB at random slots); the GPU copies from it at the same 54.9 GB/s
        const size_t hb = (size_t)(TIER.nram + NS) * ESTRIDE;
        void * p = mmap(nullptr, hb, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
        if (p == MAP_FAILED) { fprintf(stderr, "expert tiers: RAM tier mmap %.1f GB: %s\n", hb / 1e9, strerror(errno)); exit(1); }
        madvise(p, hb, MADV_HUGEPAGE);
        TIER.hpool = (uint8_t *)p;
        CK(cudaHostRegister(TIER.hpool, hb, cudaHostRegisterMapped | cudaHostRegisterPortable));
        CK(cudaHostGetDevicePointer((void **)&TIER.hpool_d, TIER.hpool, 0));
    }
    std::vector<int> where(NX), gown(nphys, -1), gsp(NS), rsp(NS);
    std::vector<unsigned> last(nphys, 0);
    for (int i = 0; i < NS; i++) gsp[i] = TIER.nslot + i, rsp[i] = TIER.nram + i, last[TIER.nslot + i] = 0xffffffffu;
    std::vector<int> order;   // expert-major: expert 0 of every layer, then expert 1, ...
    for (int e = 0; e < NE; e++) for (int l = 0; l < NL; l++) order.push_back(l * NE + e);
    double t0 = now_s();
    std::atomic<int> next{0};
    std::vector<std::thread> th;
    for (int w = 0; w < 8; w++)
        th.emplace_back([&] {
            CK(cudaSetDevice(0));
            uint8_t * stage = nullptr;
            CK(cudaMallocHost((void **)&stage, ESTRIDE));
            for (int i; (i = next++) < NX;) {
                const int key = order[i], l = key / NE, e = key % NE;
                const size_t off = expert_off(l, e);
                if (i < TIER.nslot) {
                    read_direct(stage, off, ESTRIDE);
                    CK(cudaMemcpy(TIER.gpool + (size_t)i * ESTRIDE, stage, ESTRIDE, cudaMemcpyHostToDevice));
                    where[key] = i, gown[i] = key;
                } else if (TIER.ssd) {
                    where[key] = -(key + 1);
                } else {
                    const int r = i - TIER.nslot;
                    read_direct(TIER.hpool + (size_t)r * ESTRIDE, off, ESTRIDE);
                    where[key] = -(r + 1);
                }
            }
            CK(cudaFreeHost(stage));
        });
    for (auto & x : th) x.join();
    tier_dev_t & d = TIER.d;
    auto up_i = [](const std::vector<int> & v) { int * p = (int *)dalloc(v.size() * 4); CK(cudaMemcpy(p, v.data(), v.size() * 4, cudaMemcpyHostToDevice)); return p; };
    d.where = up_i(where), d.gown = up_i(gown), d.gsp = up_i(gsp), d.rsp = up_i(rsp);
    d.last = (unsigned *)dalloc((size_t)nphys * 4);
    CK(cudaMemcpy(d.last, last.data(), (size_t)nphys * 4, cudaMemcpyHostToDevice));
    d.tick = (unsigned *)dalloc(4);
    d.stat = (unsigned long long *)dalloc(24);
    TIER.pf_glog = (float *)dalloc((size_t)NS * NE * 4), TIER.pf_ew = (float *)dalloc((size_t)NS * TOPE * 4);
    TIER.pf_eidx = (int *)dalloc((size_t)NS * TOPE * 4), TIER.pf_eslot = (int *)dalloc((size_t)NS * TOPE * 4);
    {
        int lo, hi;   // the prefetch's stream first when blocks are handed out (its kernels wait for free SMs otherwise)
        CK(cudaDeviceGetStreamPriorityRange(&lo, &hi));
        CK(cudaStreamCreateWithPriority(&TIER.pst, cudaStreamNonBlocking, hi));
    }
    CK(cudaEventCreateWithFlags(&TIER.ev_fork, cudaEventDisableTiming));
    CK(cudaEventCreateWithFlags(&TIER.ev_pf, cudaEventDisableTiming));
    {   // the plan in mapped host memory (the copier thread reads it); small, written once a layer
        const size_t pb = 4 * CX_SETS + 4 * (size_t)NS * 4 + 8 * CX_SETS;
        uint8_t * h = nullptr, * dv = nullptr;
        CK(cudaHostAlloc((void **)&h, pb, cudaHostAllocMapped | cudaHostAllocPortable));
        memset(h, 0, pb);
        CK(cudaHostGetDevicePointer((void **)&dv, h, 0));
        TIER.plan_h = h;
        d.pn = (int *)dv, d.p_src = (int *)(dv + 4 * CX_SETS), d.p_dst = d.p_src + NS, d.p_vic = d.p_dst + NS, d.p_out = d.p_vic + NS;
        d.pseq = (volatile unsigned *)(d.p_out + NS), d.dseq = d.pseq + CX_SETS;
        d.pseq_dev = (unsigned *)dalloc(4 * CX_SETS);
        d.nr = (int *)dalloc(4);
        d.rank = (int *)dalloc(4 * NE);
    }
    d.nphys = nphys, d.nspare = NS, d.ssd = TIER.ssd;
    if ((long)C.tmax * TOPE > TIER_NMAX) { fprintf(stderr, "expert tiers: --tmax %d x %d route ids > %d\n", C.tmax, TOPE, TIER_NMAX); exit(1); }
    // engram: compact row buffers of a pass (24 rows a token) and the identity ids the gather kernel reads them by
    for (int li = 0; li < 2; li++) {
        CK(cudaMallocHost((void **)&TIER.etab_h[li], (size_t)C.tmax * ENG_COLS * 256));
        CK(cudaMallocHost((void **)&TIER.esc_h[li], (size_t)C.tmax * ENG_COLS * 8));
        TIER.etab_d[li] = (uint8_t *)dalloc((size_t)C.tmax * ENG_COLS * 256);
        TIER.esc_d[li] = (uint8_t *)dalloc((size_t)C.tmax * ENG_COLS * 8);
    }
    std::vector<long long> ident((size_t)C.tmax * ENG_COLS);
    for (size_t i = 0; i < ident.size(); i++) ident[i] = (long long)i;
    TIER.eid_ident = (long long *)dalloc(ident.size() * 8);
    CK(cudaMemcpy(TIER.eid_ident, ident.data(), ident.size() * 8, cudaMemcpyHostToDevice));
    if (TIER.ssd) {
        ssd_start();
        fprintf(stderr, "expert tiers: %d GPU slots (%.1f GB) + %d spare, filled from the store in %.0f s; %d experts in the store only\n", TIER.nslot,
                TIER.nslot * (double)ESTRIDE / 1e9, NS, now_s() - t0, NX - TIER.nslot);
    } else
    fprintf(stderr, "expert tiers: %d GPU slots (%.1f GB) + %d spare, %d RAM slots (%.1f GB pinned) + %d spare, filled from the store in %.0f s\n",
            TIER.nslot, TIER.nslot * (double)ESTRIDE / 1e9, NS, TIER.nram, TIER.nram * (double)ESTRIDE / 1e9, NS, now_s() - t0);
}
static void tier_stat(long long & hits, long long & swaps, long long & pf_swaps, bool reset)
{
    unsigned long long v[3];
    CK(cudaMemcpy(v, TIER.d.stat, 24, cudaMemcpyDeviceToHost));
    hits = (long long)v[0], swaps = (long long)v[1], pf_swaps = (long long)v[2];
    if (reset) CK(cudaMemset(TIER.d.stat, 0, 24));
}
// engram rows of a pass (host ids) gathered from the store's mapping into the compact pinned buffers of layer li (before the
// pass: a captured decode graph copies them in)
static double ENG_T = 0;   // seconds in tier_engram (host gathers before each pass), passes
static long ENG_N = 0;
static void tier_engram(int li, const long long * ids, int T)
{
    const long n = (long)T * ENG_COLS;
    if (TIER.ssd) {
        // little memory is left for the page cache: the rows' pages asked for at once (the reads run together), then the copies
        // below; one after another a row waited for its own disk read (as the runner's --ple-host file, gather_rows)
        auto ask = [](const uint8_t * p, size_t b) {
            const uintptr_t a0 = (uintptr_t)p & ~(uintptr_t)4095, a1 = ((uintptr_t)p + b + 4095) & ~(uintptr_t)4095;
            madvise((void *)a0, a1 - a0, MADV_WILLNEED);
        };
        for (long r = 0; r < n; r++) {
            const size_t wo = (size_t)ids[r] * 256, so = (size_t)ids[r] * 8;
            ask(TIER.ew[li][wo / TIER.echunk] + wo % TIER.echunk, 256), ask(TIER.esc[li][so / TIER.echunk] + so % TIER.echunk, 8);
        }
    }
    for (long r = 0; r < n; r++) {
        const size_t wo = (size_t)ids[r] * 256, so = (size_t)ids[r] * 8;
        memcpy(TIER.etab_h[li] + r * 256, TIER.ew[li][wo / TIER.echunk] + wo % TIER.echunk, 256);
        memcpy(TIER.esc_h[li] + r * 8, TIER.esc[li][so / TIER.echunk] + so % TIER.echunk, 8);
    }
}
// tensor -> device (staging through pinned host memory)
static void * up(const std::string & n, void * dst = nullptr)
{
    const st_t & s = ST.at(n);
    if (!dst) dst = dalloc(s.len);
    static thread_local void * stg = nullptr;
    static thread_local size_t stg_n = 0;
    if (stg_n < s.len) {
        if (stg) cudaFreeHost(stg);
        stg_n = std::max(s.len, (size_t)256 << 20);
        CK(cudaMallocHost(&stg, stg_n));
    }
    ST.read(n, stg);
    CK(cudaMemcpy(dst, stg, s.len, cudaMemcpyHostToDevice));
    return dst;
}
// rows [r0, r0 + nr) of a tensor of row_bytes rows, bytes [c0, c0 + cb) of each row -> device (contiguous rows of cb bytes)
static void * up_part(const std::string & n, size_t r0, size_t nr, size_t row_bytes, size_t c0, size_t cb)
{
    const st_t & s = ST.at(n);
    static thread_local void * stg = nullptr;
    static thread_local size_t stg_n = 0;
    if (stg_n < s.len) {
        if (stg) cudaFreeHost(stg);
        stg_n = std::max(s.len, (size_t)256 << 20);
        CK(cudaMallocHost(&stg, stg_n));
    }
    ST.read(n, stg);
    void * dst = dalloc(nr * cb);
    CK(cudaMemcpy2D(dst, cb, (const char *)stg + r0 * row_bytes + c0, row_bytes, cb, nr, cudaMemcpyHostToDevice));
    return dst;
}
// TP part k of a quantized linear: rows split in rk parts, input columns in ck parts (1 = whole); weights to tile order
static lin_t up_lin_tp(const std::string & n, int rk, int ck, int k)
{
    lin_t l;
    const st_t & w = ST.at(n + ".weight");
    bool fp4 = w.dtype == "I8";
    int N = (int)w.shape[0], K = (int)w.shape[1] * (fp4 ? 2 : 1);
    int Nl = N / rk, Kl = K / ck, r0 = rk > 1 ? k * Nl : 0, c0 = ck > 1 ? k * Kl : 0;
    size_t rb = fp4 ? K / 2 : K, lrb = fp4 ? Kl / 2 : Kl, c0b = fp4 ? c0 / 2 : c0;
    uint8_t * raw = (uint8_t *)up_part(n + ".weight", r0, Nl, rb, c0b, lrb);
    if (fp4) l.s = (uint8_t *)up_part(n + ".scale", r0, Nl, K / 32, c0 / 32, Kl / 32);
    else l.s = (uint8_t *)up_part(n + ".scale", r0 / 32, (Nl + 31) / 32, K / 32, c0 / 32, Kl / 32);
    l.N = Nl;
    l.K = Kl;
    uint8_t * o = (uint8_t *)dalloc((size_t)Nl * lrb);
    long th = (long)(Nl / 16) * (Kl / 32) * 32;
    repack_mma_k<<<(unsigned)((th + 255) / 256), 256>>>(raw, o, Nl, Kl, fp4);
    CK(cudaDeviceSynchronize());
    CK(cudaFree(raw));
    l.w = o;
    return l;
}
static lin_t up_lin(const std::string & n)
{
    lin_t l;
    const st_t & w = ST.at(n + ".weight");
    l.N = (int)w.shape[0];
    l.K = (int)w.shape[1] * (w.dtype == "I8" ? 2 : 1);
    l.w = (uint8_t *)up(n + ".weight");
    l.s = (uint8_t *)up(n + ".scale");
    // into lin_mma_k's tile order (same bytes, moved)
    size_t bytes = (size_t)l.N * (w.dtype == "I8" ? l.K / 2 : l.K);
    uint8_t * o = (uint8_t *)dalloc(bytes);
    long th = (long)(l.N / 16) * (l.K / 32) * 32;
    repack_mma_k<<<(unsigned)((th + 255) / 256), 256>>>(l.w, o, l.N, l.K, w.dtype == "I8");
    CK(cudaDeviceSynchronize());
    CK(cudaFree(l.w));
    l.w = o;
    return l;
}
// the rows of a then b in one linear (tile order and fp8 scale rows follow the rows; a.N a multiple of 32); frees a, b
static lin_t lin_cat(lin_t & a, lin_t & b)
{
    lin_t l;
    l.N = a.N + b.N;
    l.K = a.K;
    size_t wa = (size_t)a.N * a.K, wb = (size_t)b.N * b.K, sa = (size_t)(a.N / 32) * (a.K / 32), sb = (size_t)((b.N + 31) / 32) * (b.K / 32);
    l.w = (uint8_t *)dalloc(wa + wb);
    l.s = (uint8_t *)dalloc(sa + sb);
    CK(cudaMemcpy(l.w, a.w, wa, cudaMemcpyDeviceToDevice));
    CK(cudaMemcpy(l.w + wa, b.w, wb, cudaMemcpyDeviceToDevice));
    CK(cudaMemcpy(l.s, a.s, sa, cudaMemcpyDeviceToDevice));
    CK(cudaMemcpy(l.s + sa, b.s, sb, cudaMemcpyDeviceToDevice));
    CK(cudaFree(a.w)); CK(cudaFree(a.s)); CK(cudaFree(b.w)); CK(cudaFree(b.s));
    a = b = lin_t();
    return l;
}
// rows of a pass from which lin_q runs lin_tc_k
constexpr int k_lin_tc_rows = 65;
// l's weights row major beside the tile order, for lin_tc_k (compute capability 10.x, passes of k_lin_tc_rows rows and more): two GPUs
// (about 3 GB each); one GPU keeps the memory for experts
static void lin_rows(lin_t & l)
{
    if (!qml_dk_has_tcgen05 || !l.w || l.N % tcx::LT_M || l.K % tcx::KC) return;
    l.wr = (uint8_t *)dalloc((size_t)l.N * l.K);
    unpack_mma_k<<<(unsigned)(((long)(l.N / 16) * (l.K / 32) * 32 + 255) / 256), 256>>>(l.w, l.wr, l.N, l.K);
    CK(cudaDeviceSynchronize());
}
template <typename T> static T * upt(const std::string & n) { return (T *)up(n); }
// a bf16 weight [N][K] on the device into lin_bmma_k's tile order (in place: a new buffer, the old one freed)
static bf16 * to_tiles(bf16 * w, int N, int K)
{
    bf16 * o = (bf16 *)dalloc((size_t)N * K * 2);
    long th = (long)(N / 16) * (K / 16) * 32;
    repack_bmma_k<<<(unsigned)((th + 255) / 256), 256>>>(w, o, N, K);
    CK(cudaDeviceSynchronize());
    CK(cudaFree(w));
    return o;
}
static bf16 * up_bt(const std::string & n)   // a bf16 matrix tensor, in tile order
{
    const st_t & t = ST.at(n);
    return to_tiles((bf16 *)up(n), (int)t.shape[0], (int)t.shape[1]);
}

static std::vector<float2> rope_table(int maxpos, bool yarn)
{
    const int dim = 64;
    double base = yarn ? 160000.0 : 10000.0;
    float fr[32];
    for (int i = 0; i < 32; i++) fr[i] = (float)(1.0 / std::pow(base, (double)(2 * i) / dim));
    if (yarn) {
        double orig = 65536, factor = 16;
        auto cd = [&](double rot) { return dim * std::log(orig / (rot * 2 * M_PI)) / (2 * std::log(base)); };
        int low = std::max((int)std::floor(cd(32)), 0), high = std::min((int)std::ceil(cd(1)), dim - 1);
        for (int i = 0; i < 32; i++) {
            float ramp = ((float)i - low) / std::max((float)(high - low), 1e-3f);
            ramp = std::min(std::max(ramp, 0.f), 1.f);
            float smooth = 1.f - ramp;
            fr[i] = fr[i] / (float)factor * (1.f - smooth) + fr[i] * smooth;
        }
    }
    std::vector<float2> t((size_t)maxpos * 32);
    for (int p = 0; p < maxpos; p++)
        for (int i = 0; i < 32; i++) {
            float a = (float)p * fr[i];
            t[(size_t)p * 32 + i] = make_float2(cosf(a), sinf(a));
        }
    return t;
}

// tp < 0: the whole layer (layer split); tp = 0 / 1: that GPU's TP part
static std::vector<std::thread> ENG_TH;   // the engram tables' load threads (joined after the layers)
static void load_layer(int l, layer_t & y, int tp)
{
    std::string p = l < NL ? "layers." + std::to_string(l) + "." : "mtp." + std::to_string(l - NL) + ".";
    y.wq_a = up_lin(p + "attn.wq_a");
    y.wkv = up_lin(p + "attn.wkv");
    y.wqkv = lin_cat(y.wq_a, y.wkv);
    if (tp < 0) {
        y.wq_b = up_lin(p + "attn.wq_b");
        y.wo_a = up_lin(p + "attn.wo_a");
        y.wo_b = up_lin(p + "attn.wo_b");
        y.sink = upt<float>(p + "attn.attn_sink");
    } else {
        y.wq_b = up_lin_tp(p + "attn.wq_b", 2, 1, tp);   // query heads tp * 32 .. + 32
        y.wo_a = up_lin_tp(p + "attn.wo_a", 2, 1, tp);   // groups tp * 4 .. + 4
        y.wo_b = up_lin_tp(p + "attn.wo_b", 1, 2, tp);   // their columns (a part of the sum)
        y.sink = (float *)up_part(p + "attn.attn_sink", tp * 32, 32, 4, 0, 4);
    }
    y.q_norm = upt<bf16>(p + "attn.q_norm.weight");
    y.kv_norm = upt<bf16>(p + "attn.kv_norm.weight");
    y.attn_norm = upt<bf16>(p + "attn_norm.weight");
    y.ffn_norm = upt<bf16>(p + "ffn_norm.weight");
    const char * site[2] = {"attn", "ffn"};
    for (int s = 0; s < 2; s++) {
        y.hc_fn[s] = upt<float>(p + "hc_" + site[s] + "_fn");
        y.hc_scale[s] = upt<float>(p + "hc_" + site[s] + "_scale");
        y.hc_base[s] = upt<float>(p + "hc_" + site[s] + "_base");
    }
    y.gate_w = up_bt(p + "ffn.gate.weight");
    y.gate_b = upt<float>(p + "ffn.gate.bias");
    if (tp < 0) {
        y.sh1 = up_lin(p + "ffn.shared_experts.w1");
        y.sh2 = up_lin(p + "ffn.shared_experts.w2");
        y.sh3 = up_lin(p + "ffn.shared_experts.w3");
    } else {   // half of the shared expert's width
        y.sh1 = up_lin_tp(p + "ffn.shared_experts.w1", 2, 1, tp);
        y.sh2 = up_lin_tp(p + "ffn.shared_experts.w2", 1, 2, tp);
        y.sh3 = up_lin_tp(p + "ffn.shared_experts.w3", 2, 1, tp);
    }
    y.sh13 = lin_cat(y.sh1, y.sh3);
    if (l < NL && tp >= 0) for (lin_t * w : {&y.wqkv, &y.wq_b, &y.wo_a, &y.wo_b, &y.sh13, &y.sh2}) lin_rows(*w);
    if (l < NL && kv_src(l)) {
        y.c_wkv = up_bt(p + "attn.compressor.wkv.weight");
        if (RATIO[l] > 1) y.c_wgate = up_bt(p + "attn.compressor.wgate.weight");
        y.c_norm = upt<bf16>(p + "attn.compressor.norm.weight");
        y.i_wk = up_bt(p + "attn.indexer.wk.weight");
        y.i_knorm = upt<bf16>(p + "attn.indexer.k_norm.weight");
    }
    if (l < NL && idx_src(l)) {
        y.iwq_b = up_lin(p + "attn.indexer.wq_b");
        if (tp >= 0) lin_rows(y.iwq_b);
        y.i_wproj = up_bt(p + "attn.indexer.weights_proj.weight");
    }
    // 1 GPU with --expert-store: the backbone experts are in the expert tiers (tier_fill), not loaded here
    // experts: [384][w1 | s1 | w3 | s3 | w2 | s2] (TP: this GPU's 192; EXPERT_TP: all 384, half of each one's width), read in
    // parallel into one pinned stage, then one copy
    const int nel = l < NL ? NE : NED;
    const bool esp = tp >= 0 && EXPERT_TP && l < NL;   // the backbone's experts (the drafter keeps half of the experts per GPU)
    const int ne = tp < 0 || esp ? nel : nel / 2, e0 = tp < 0 || esp ? 0 : tp * (nel / 2);
    y.eI = esp ? INTER / 2 : INTER; y.ene = ne;
    y.ew1 = (long)y.eI * D / 2; y.es1 = (long)y.eI * D / 32; y.ew2 = (long)D * y.eI / 2;
    const long es2 = (long)D * y.eI / 32;
    y.estr = 2 * y.ew1 + 2 * y.es1 + y.ew2 + es2;
    const long EW1_ = y.ew1, ES1_ = y.es1, EW2_ = y.ew2, ESTR_ = y.estr;
    const bool tiered = STORE && l < NL && !TP;   // 1 GPU: GPU slots + pinned RAM tier
    const bool from_store = STORE && l < NL && TP;   // 2 GPUs: every expert on the GPUs, read from the store
    if (!tiered) {
    y.experts = (uint8_t *)dalloc((size_t)ESTR_ * ne);
    if (from_store) {
        // --expert-store: each expert's payload [w1 | s1 | w3 | s3 | w2 | s2] (full width, scales in sf_at order) by O_DIRECT;
        // with the width split the half is cut out: w1 / s1 / w3 / s3 rows tp * eI .. (whole 128-row scale atoms), w2 columns
        // and s2 K blocks tp * eI / 32 .. (whole 4-block atoms): the same bytes as the safetensors path after sf_perm
        static thread_local uint8_t * est = nullptr;
        if (!est) CK(cudaMallocHost((void **)&est, (size_t)ESTRIDE * NE));
        uint8_t * stage = est;
        const long fW1 = (long)INTER * D / 2, fS1 = (long)INTER * D / 32, fW2 = (long)D * INTER / 2;
        const long oS1 = fW1, oW3 = fW1 + fS1, oS3 = 2 * fW1 + fS1, oW2 = 2 * fW1 + 2 * fS1, oS2 = oW2 + fW2;
        const int eI = y.eI;
        const uint8_t * shared = nullptr;   // XR_ON: this layer's full experts in the reader's slot
        if (XR_ON && esp) {
            std::unique_lock<std::mutex> lk(XR.m);
            XR.cv.wait(lk, [&] { return XR.layer[l & 1] == l; });
            shared = XR.buf[l & 1];
        }
        std::atomic<int> next{0};
        std::vector<std::thread> th;
        for (int k = 0; k < 16; k++)
            th.emplace_back([&] {
                uint8_t * buf = nullptr;
                if (esp && posix_memalign((void **)&buf, 4096, (size_t)ESTRIDE)) { fprintf(stderr, "expert buffer\n"); exit(1); }
                for (int e; (e = next++) < ne;) {
                    const int ge = e0 + e;
                    if (shared) {   // the halves cut from the reader's copy (layout as below)
                        const uint8_t * f = shared + (size_t)ge * ESTRIDE;
                        uint8_t * d = stage + (size_t)e * ESTR_;
                        const long rw = D / 2, half_atoms = (long)eI / 128 * (D / 32 / 4) * 512;
                        memcpy(d, f + (long)tp * eI * rw, (size_t)EW1_);
                        memcpy(d + EW1_, f + oS1 + tp * half_atoms, (size_t)ES1_);
                        memcpy(d + EW1_ + ES1_, f + oW3 + (long)tp * eI * rw, (size_t)EW1_);
                        memcpy(d + 2 * EW1_ + ES1_, f + oS3 + tp * half_atoms, (size_t)ES1_);
                        const long rb2 = INTER / 2, hb2 = rb2 / 2;
                        for (int r = 0; r < D; r++) memcpy(d + 2 * EW1_ + 2 * ES1_ + (long)r * hb2, f + oW2 + (long)r * rb2 + tp * hb2, (size_t)hb2);
                        const long ga = INTER / 32 / 4, gh = ga / 2;
                        for (int g = 0; g < D / 128; g++)
                            memcpy(d + 2 * EW1_ + 2 * ES1_ + EW2_ + (long)g * gh * 512, f + oS2 + ((long)g * ga + tp * gh) * 512, (size_t)gh * 512);
                        continue;
                    }
                    const uint8_t key[4] = {(uint8_t)(l >> 8), (uint8_t)l, (uint8_t)(ge >> 8), (uint8_t)ge};
                    size_t n = 0, off = store_payload(SS.de, key, 4, &n);
                    if (off == SIZE_MAX || n != (size_t)ESTRIDE) { fprintf(stderr, "expert store: layer %d expert %d missing\n", l, ge); exit(1); }
                    uint8_t * d = stage + (size_t)e * ESTR_;
                    // through the page cache: the other GPU's thread reads the same expert (and a later start finds it in memory)
                    if (!esp) { store_read_cached(d, off, n); continue; }
                    const long rw = D / 2, half_atoms = (long)eI / 128 * (D / 32 / 4) * 512;   // w1 row bytes; s1 bytes of the half
                    store_read_cached(d, off + (long)tp * eI * rw, (size_t)EW1_);
                    store_read_cached(d + EW1_, off + oS1 + tp * half_atoms, (size_t)ES1_);
                    store_read_cached(d + EW1_ + ES1_, off + oW3 + (long)tp * eI * rw, (size_t)EW1_);
                    store_read_cached(d + 2 * EW1_ + ES1_, off + oS3 + tp * half_atoms, (size_t)ES1_);
                    store_read_cached(buf, off + oW2, (size_t)(n - oW2));   // w2 and s2 whole: their halves are strided
                    const long rb2 = INTER / 2, hb2 = rb2 / 2;   // w2 row bytes (full / half)
                    for (int r = 0; r < D; r++) memcpy(d + 2 * EW1_ + 2 * ES1_ + (long)r * hb2, buf + (long)r * rb2 + tp * hb2, (size_t)hb2);
                    const long ga = INTER / 32 / 4, gh = ga / 2;   // s2 atoms per 128-row group (full / half)
                    for (int g = 0; g < D / 128; g++)
                        memcpy(d + 2 * EW1_ + 2 * ES1_ + EW2_ + (long)g * gh * 512, buf + (oS2 - oW2) + ((long)g * ga + tp * gh) * 512, (size_t)gh * 512);
                }
                free(buf);
            });
        for (auto & x : th) x.join();
        if (shared) {
            { std::lock_guard<std::mutex> lk(XR.m); XR.done[l & 1]++; }
            XR.cv.notify_all();
        }
        CK(cudaMemcpy(y.experts, stage, (size_t)ESTR_ * ne, cudaMemcpyHostToDevice));
    } else {
        static thread_local uint8_t * est = nullptr;
        if (!est) CK(cudaMallocHost((void **)&est, (size_t)ESTRIDE * NE));
        uint8_t * stage = est;   // the workers must not name the thread_local (each thread has its own)
        const char * part[6] = {"w1.weight", "w1.scale", "w3.weight", "w3.scale", "w2.weight", "w2.scale"};
        const long poff[6] = {0, EW1_, EW1_ + ES1_, 2 * EW1_ + ES1_, 2 * EW1_ + 2 * ES1_, 2 * EW1_ + 2 * ES1_ + EW2_};
        const int eI = y.eI;
        std::atomic<int> next{0};
        std::vector<std::thread> th;
        for (int k = 0; k < 24; k++)
            th.emplace_back([&] {
                std::vector<uint8_t> full;   // EXPERT_TP: a whole w2 / s2 before its columns are taken
                for (int i; (i = next++) < ne * 6;) {
                    int e = i / 6, j = i % 6;
                    const st_t & t = ST.at(p + "ffn.experts." + std::to_string(e0 + e) + "." + part[j]);
                    uint8_t * d = stage + (size_t)e * ESTR_ + poff[j];
                    auto rd = [&](uint8_t * to, size_t off, size_t len) {
                        for (size_t done = 0; done < len;) {
                            ssize_t r = pread(t.fd, to + done, len - done, t.data0 + t.off + off + done);
                            if (r <= 0) { fprintf(stderr, "read expert %d part %d: %zd %s\n", e, j, r, strerror(errno)); exit(1); }
                            done += r;
                        }
                    };
                    if (!esp) { rd(d, 0, t.len); continue; }
                    if (j < 4) {   // w1 / s1 / w3 / s3: rows tp * eI .. + eI (row bytes D / 2 or D / 32)
                        size_t rb = j % 2 == 0 ? D / 2 : D / 32;
                        rd(d, (size_t)tp * eI * rb, (size_t)eI * rb);
                    } else {       // w2 / s2 [D][INTER / 2 or INTER / 32]: columns of this half
                        size_t rb = j == 4 ? INTER / 2 : INTER / 32, hb = rb / 2;
                        full.resize(t.len);
                        rd(full.data(), 0, t.len);
                        for (int r = 0; r < D; r++) memcpy(d + (size_t)r * hb, full.data() + (size_t)r * rb + (size_t)tp * hb, hb);
                    }
                }
            });
        for (auto & x : th) x.join();
        CK(cudaMemcpy(y.experts, stage, (size_t)ESTR_ * ne, cudaMemcpyHostToDevice));
    }
    // scales into sf_at order (all expert kernels read them so), tensor maps of the three matrices
    {
        uint8_t * tmp = (uint8_t *)dalloc((size_t)ES1_ * ne);
        const long so[3] = {EW1_, 2 * EW1_ + ES1_, 2 * EW1_ + 2 * ES1_ + EW2_};
        const int sn[3] = {y.eI, y.eI, D}, snb[3] = {D / 32, D / 32, y.eI / 32};
        for (int j = 0; j < 3 && !from_store; j++) {   // (the store's scales are in sf_at order already)
            long n = (long)sn[j] * snb[j];
            sf_perm_k<<<dim3((unsigned)((n + 255) / 256), ne), 256>>>(y.experts, ESTR_, so[j], sn[j], snb[j], tmp);
            sf_back_k<<<dim3((unsigned)((n + 255) / 256), ne), 256>>>(y.experts, ESTR_, so[j], n, tmp);
        }
        CK(cudaDeviceSynchronize());
        CK(cudaFree(tmp));
        y.tm_w1 = tc_map4(y.experts, D, y.eI, ne, ESTR_);
        y.tm_w3 = tc_map4(y.experts + EW1_ + ES1_, D, y.eI, ne, ESTR_);
        y.tm_w2 = tc_map4(y.experts + 2 * EW1_ + 2 * ES1_, y.eI, D, ne, ESTR_);
    }
    }
    if (l == 1 || l == 14) {
        y.ewkv = up_lin(p + "engram.wkv");
        if (tp >= 0) lin_rows(y.ewkv);
        y.eng_q = upt<bf16>(p + "engram.q_weight");
        y.eng_k = upt<bf16>(p + "engram.k_weight");
    }
    if ((l == 1 || l == 14) && STORE && !TP) {
        // rows gathered by the host from the store each pass (tier_engram; eng_tab / eng_sc set after tier_fill)
    } else if ((l == 1 || l == 14) && tp <= 0) {   // TP: GPU 1 takes GPU 0's tables (mapped host memory, one address for both)
        // on a thread of its own beside the layers (both tables were about 200 s of GPU 0's load thread); joined in main
        layer_t * yp = &y;
        ENG_TH.emplace_back([l, p, yp] {
            layer_t & y = *yp;
            CK(cudaSetDevice(0));
            // the table in mapped host memory (196 GB for both layers)
            void * hw, * hs;
            size_t lw = 0, ls = 0;
            double t0 = now_s();
            if (STORE) {   // the chunks of the store's engram database (up to 2 GiB each), read by 16 threads in 256 MB pieces
                std::vector<std::pair<size_t, size_t>> cw, cs;   // (file offset, bytes) per chunk
                for (int part = 0; part < 2; part++)
                    for (int c = 0;; c++) {
                        const uint8_t key[5] = {(uint8_t)(l >> 8), (uint8_t)l, (uint8_t)part, (uint8_t)(c >> 8), (uint8_t)c};
                        size_t n = 0, off = store_payload(SS.dg, key, 5, &n);
                        if (off == SIZE_MAX) break;
                        (part ? cs : cw).push_back({off, n});
                        (part ? ls : lw) += n;
                    }
                if (cw.empty() || cs.empty()) { fprintf(stderr, "expert store: engram layer %d missing\n", l); exit(1); }
                CK(cudaHostAlloc(&hw, lw, cudaHostAllocMapped | cudaHostAllocPortable));
                CK(cudaHostAlloc(&hs, ls, cudaHostAllocMapped | cudaHostAllocPortable));
                fprintf(stderr, "engram layer %d: pinned host memory in %.0f s\n", l, now_s() - t0);
                struct piece_t { uint8_t * dst; size_t off, n; };
                std::vector<piece_t> pcs;
                for (int part = 0; part < 2; part++) {
                    uint8_t * base = (uint8_t *)(part ? hs : hw);
                    size_t at = 0;
                    for (auto & c : part ? cs : cw) {
                        for (size_t o = 0; o < c.second; o += 256ull << 20) pcs.push_back({base + at + o, c.first + o, std::min<size_t>(256ull << 20, c.second - o)});
                        at += c.second;
                    }
                }
                std::atomic<int> next{0};
                std::vector<std::thread> th;
                for (int k = 0; k < 16; k++)
                    th.emplace_back([&] { for (int i; (i = next++) < (int)pcs.size();) store_read(pcs[i].dst, pcs[i].off, pcs[i].n); });
                for (auto & x : th) x.join();
            } else {
                const st_t & tw = ST.at(p + "engram.embed.weight");
                const st_t & ts = ST.at(p + "engram.embed.scale");
                lw = tw.len, ls = ts.len;
                CK(cudaHostAlloc(&hw, tw.len, cudaHostAllocMapped | cudaHostAllocPortable));
                CK(cudaHostAlloc(&hs, ts.len, cudaHostAllocMapped | cudaHostAllocPortable));
                ST.read(p + "engram.embed.weight", hw);
                ST.read(p + "engram.embed.scale", hs);
            }
            CK(cudaHostGetDevicePointer((void **)&y.eng_tab, hw, 0));
            CK(cudaHostGetDevicePointer((void **)&y.eng_sc, hs, 0));
            fprintf(stderr, "engram layer %d: %.1f GB in host memory, %.0f s\n", l, (lw + ls) / 1e9, now_s() - t0);
        });
    }
    // caches
    y.ring = (bf16 *)dalloc((size_t)C.slots * (l < NL ? RING : 128) * 512 * 2);
    if (l < NL && kv_src(l)) {
        y.maxc = C.maxctx / RATIO[l];
        y.cslot = (long)y.maxc * 512;
        y.kslot = (long)y.maxc * 128;
        y.ccache = (bf16 *)dalloc((size_t)C.slots * y.cslot * 2);
        y.ikc = (bf16 *)dalloc((size_t)C.slots * y.kslot * 2);
        y.st_kv = (float *)dalloc((size_t)C.slots * 8 * 512 * 4);   // per slot: 8 even positions (comp2_k)
        y.st_sc = (float *)dalloc((size_t)C.slots * 8 * 512 * 4);
    }
}

static void alloc_gpu(gpu_t & g, int dev, int rows = 0)   // rows: pass rows the buffers hold (0: --tmax)
{
    g.dev = dev;
    CK(cudaSetDevice(ph(dev)));
    CK(cudaStreamCreateWithFlags(&g.st, cudaStreamNonBlocking));
    CK(cudaStreamCreateWithFlags(&g.st2, cudaStreamNonBlocking));
    CK(cudaEventCreateWithFlags(&g.evf, cudaEventDisableTiming));
    CK(cudaEventCreateWithFlags(&g.evj, cudaEventDisableTiming));
    CK(cudaStreamCreateWithFlags(&g.st3, cudaStreamNonBlocking));
    CK(cudaEventCreateWithFlags(&g.evmf, cudaEventDisableTiming));
    CK(cudaEventCreateWithFlags(&g.evmj, cudaEventDisableTiming));
    CK(cudaStreamCreateWithFlags(&g.st4, cudaStreamNonBlocking));
    CK(cudaEventCreateWithFlags(&g.evpf, cudaEventDisableTiming));
    CK(cudaEventCreateWithFlags(&g.evpj, cudaEventDisableTiming));
    size_t T = rows ? rows : C.tmax;
    auto B = [&](size_t n) { return (bf16 *)dalloc(n * 2); };
    auto F = [&](size_t n) { return (float *)dalloc(n * 4); };
    auto I = [&](size_t n) { return (int *)dalloc(n * 4); };
    g.h = B(T * 4 * D); g.x = B(T * D); g.xn = B(T * D); g.qa = B(T * QL); g.qr = B(T * QL); g.q = B(T * NH * HD);
    g.kvp = B(T * HD); g.lat = B(T * HD); g.ik = B(T * IHD); g.iq = B(T * IH * IHD); g.iw = B(T * IH);
    g.o = B(T * NH * HD); g.oa = B(T * OG * OL); g.ao = B(T * D); g.eact = B(T * TOPE * INTER); g.eo = B(T * TOPE * D);
    g.sg = B(T * INTER); g.su = B(T * INTER); g.sa = B(T * INTER); g.so = B(T * D); g.mo = B(T * D);
    g.e = B(T * ENG_COLS * ENG_HD); g.ekv = B(T * 5 * D);
    g.pre_in = F(T * 4); g.apre = F(T * 4); g.apost = F(T * 4); g.acomb = F(T * 16); g.fpre = F(T * 4); g.fpost = F(T * 4); g.fcomb = F(T * 16);
    g.hcp = F((size_t)T * HC_NC * 25);
    g.ckv = F(T * HD); g.csc = F(T * HD); g.score = F(T * (size_t)C.maxctx); g.glog = F(T * NE); g.ew = F(T * TOPE);
    g.logits = F((size_t)C.slots * VOCAB);
    {
        // chunks of 64 entries, or of 16 for passes of up to 32 rows (attention's ch)
        const size_t AN = 128 + ITOP, NCH = std::max(T * ((AN + 63) / 64), std::min<size_t>(T, 32) * ((AN + 15) / 16));
        g.asc = F(T * 64 * AN); g.apa = F(64 * NCH * 512); g.apm = F(64 * NCH); g.aps = F(64 * NCH);
    }
    size_t qmax = T * TOPE * INTER > T * NH * HD ? T * TOPE * INTER : T * NH * HD;
    g.xq = (uint8_t *)dalloc(qmax);
    g.xs = F(qmax / 32);
    g.xq2 = (uint8_t *)dalloc((size_t)T * INTER);
    g.xs2 = F((size_t)T * INTER / 32);
    g.xq3 = (uint8_t *)dalloc((size_t)T * TOPE * INTER);
    g.xs3 = F((size_t)T * TOPE * INTER / 32);
    g.keep = (uint8_t *)dalloc(T * (size_t)(C.maxctx / 8 + 1));
    g.done = I(T); g.tk = I(T * ITOP); g.eidx = I(T * TOPE); g.eslot = I(T * TOPE); g.pord = I(T * TOPE); g.rslot = I(T); g.rpos = I(T); g.rfirst = I(T); g.rlast = I(T);
    g.tok = I(T); g.lrow = I(C.slots);
    g.qkv = B(T * (QL + HD)); g.sgu = B(T * 2 * INTER);
    if (DSPARK) {
        g.mh = B(T * 3 * D); g.mx = B(T * D); g.mrow = B(256);
        g.dtok = I(DB + 1);
        g.dlog = F((size_t)DB * VOCAB); g.mbias = F(VOCAB);
        g.dr = I(136 * 4);
    }
    if (TP) {
        g.pat = F(T * D); g.pmo = F(T * D); g.pso = F(T * D);
        for (auto & e : g.evs) CK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
        g.tpf = (unsigned *)dalloc(16); g.tpc = (unsigned *)dalloc(16); g.tpp = (unsigned *)dalloc(16);
        CK(cudaMemset(g.tpf, 0, 16)); CK(cudaMemset(g.tpc, 0, 16)); CK(cudaMemset(g.tpp, 0, 16));
        g.rat = F(T * D); g.rmo = F(T * D); g.rso = F(T * D);
        g.nh = NH / 2; g.elo = dev * (NE / 2); g.ehi = g.elo + NE / 2; g.vn = VOCAB / 2; g.vlo = dev * g.vn;
    }
    g.eids = (long long *)dalloc(T * ENG_COLS * 8);
    g.hcc = (unsigned *)dalloc(T * 4);
    g.amv = F(T); g.ami = I(T);
    g.rpv = F(std::max<size_t>(T * RM_PARTS, AM_PARTS)); g.rpi = I(std::max<size_t>(T * RM_PARTS, AM_PARTS));
    g.acnt = (unsigned *)dalloc(T * 8 * 4);
    CK(cudaMemset(g.acnt, 0, T * 8 * 4));
    CK(cudaFuncSetAttribute(pair_chunks_k<tcx::TL>, cudaFuncAttributeMaxDynamicSharedMemorySize, 226 * 1024));
    if (qml_dk_has_tcgen05) CK(cudaFuncSetAttribute(tcx::lin_tc_k, cudaFuncAttributeMaxDynamicSharedMemorySize, 226 * 1024));
    CK(cudaFuncSetAttribute(attn_fused_k, cudaFuncAttributeMaxDynamicSharedMemorySize, AC * 1024));
    CK(cudaFuncSetAttribute(idx_mma_k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)idx_mma_smem()));
    CK(cudaFuncSetAttribute(attn_mma_k<64>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)attn_mma_smem<64>()));
    CK(cudaFuncSetAttribute(attn_mma_k<64, 16>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)attn_mma_smem<64, 16>()));
    CK(cudaFuncSetAttribute(attn_mma_k<32>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)attn_mma_smem<32>()));
    CK(cudaMemset(g.hcc, 0, T * 4));
    if (TP || (STORE && USE_TC_EXP && qml_dk_has_tcgen05 && T * TOPE > NE)) {
        // TP: passes of up to TN rows, two K parts of gate / up; the store (one GPU): passes of more pairs than experts, the
        // pairs of an expert in chunks of up to TL (np / TL + NE chunks at most), one K part
        // TP with the experts split by width: also the store's kind of pass, at half width
        const bool longp = !TP || (EXPERT_TP && (long)T * TOPE > NE);
        const int ns = TP ? tcx::TN * TOPE : 0, nl = longp ? (int)(T * TOPE) : 0, np = std::max(ns, nl);
        const int nch = std::max(ns, longp ? nl / tcx::TL + NE + 1 : 0);
        g.tc_ue = I(nch); g.tc_np = I(nch); g.tc_pp = I(std::max(nch, ns * tcx::TN)); g.tc_nu = I(1);
        if (nl) g.xg = (uint8_t *)dalloc((size_t)nl * D), g.xgs = F((size_t)nl * D / 32);
        g.tc_gu = F(std::max((size_t)2 * ns * 2 * INTER, (size_t)nl * 2 * (TP ? INTER / 2 : INTER))); g.tc_eo = F((size_t)np * D);
        g.tm_xq = tc_map8(g.xq, D, (int)T);
        g.tm_xq3 = tc_map8(g.xq3, INTER, (int)(T * TOPE));
        g.tm_xq3h = tc_map8(g.xq3, INTER / 2, (int)(T * TOPE));
        CK(cudaFuncSetAttribute(tcx::exp_tc_k<1, 0, tcx::TL>, cudaFuncAttributeMaxDynamicSharedMemorySize, tcx::tc_smem(D, 0, tcx::TL)));
        CK(cudaFuncSetAttribute(tcx::exp_tc_k<1, 1, tcx::TL>, cudaFuncAttributeMaxDynamicSharedMemorySize, tcx::tc_smem(D, 1, tcx::TL)));
        CK(cudaFuncSetAttribute(tcx::exp_tc_k<0, 0, tcx::TL>, cudaFuncAttributeMaxDynamicSharedMemorySize, tcx::tc_smem(INTER, 0, tcx::TL)));
        CK(cudaFuncSetAttribute(tcx::exp_tc_k<0, 1, tcx::TL>, cudaFuncAttributeMaxDynamicSharedMemorySize, tcx::tc_smem(INTER, 1, tcx::TL)));
        CK(cudaFuncSetAttribute(tcx::exp_tc_k<1>, cudaFuncAttributeMaxDynamicSharedMemorySize, tcx::tc_smem(D)));
        CK(cudaFuncSetAttribute(tcx::exp_tc_k<0>, cudaFuncAttributeMaxDynamicSharedMemorySize, tcx::tc_smem(INTER)));
        CK(cudaFuncSetAttribute(tcx::exp_tc_k<1, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize, tcx::tc_smem(D, 1)));
        CK(cudaFuncSetAttribute(tcx::exp_tc_k<0, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize, tcx::tc_smem(INTER, 1)));
    }
    auto rb = rope_table(C.maxctx + 8, false), rc = rope_table(C.maxctx + 8, true);
    g.rope_base = (float2 *)dalloc(rb.size() * 8);
    g.rope_comp = (float2 *)dalloc(rc.size() * 8);
    CK(cudaMemcpy(g.rope_base, rb.data(), rb.size() * 8, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(g.rope_comp, rc.data(), rc.size() * 8, cudaMemcpyHostToDevice));
}

//------------------------------------------------------------
// engram hash (tables from ds41_prep.py)
//------------------------------------------------------------
struct eng_hash_t
{
    std::vector<int32_t> tmap;
    int64_t mult[2][4], prime[2][3][8], off[2][24];
    int32_t pad;
    void load(const char * fn)
    {
        FILE * f = fopen(fn, "rb");
        if (!f) { fprintf(stderr, "engram table %s\n", fn); exit(1); }
        int32_t n;
        fread(&n, 4, 1, f);
        tmap.resize(n);
        fread(tmap.data(), 4, n, f);
        fread(mult, 8, 8, f);
        fread(prime, 8, 48, f);
        fread(off, 8, 48, f);
        fread(&pad, 4, 1, f);
        fclose(f);
    }
    // hash ids of position p of a sequence (hist = all token ids so far, p included); out [24]
    void ids(const std::vector<int> & hist, int p, int li, long long * out) const
    {
        int64_t tk[4];
        bool blocked = false;
        for (int s = 0; s < 4; s++) {
            blocked = blocked || p < s;
            tk[s] = blocked ? pad : tmap[hist[p - s]];
        }
        int64_t roll = tk[0] * mult[li][0];
        for (int i = 1; i < 4; i++) {
            roll ^= tk[i] * mult[li][i];
            for (int h = 0; h < 8; h++) {
                int c = (i - 1) * 8 + h;
                out[c] = roll % prime[li][i - 1][h] + off[li][c];
            }
        }
    }
};
static eng_hash_t EH;

//------------------------------------------------------------
// forward
//------------------------------------------------------------
// every kernel launched with programmatic dependent launch: it may start while the kernel before it on the stream ends
// (each kernel waits with griddepcontrol.wait before it reads what an earlier kernel wrote; weights it may read before)
// programmatic dependent launch: on (12-11: the same tokens and passes as off, --dspark = plain; decode 8.18 -> 7.72 ms;
// the wrong verification rows once seen with it came from hc_site_k's missing barrier, fixed in b32); --no-pdl turns it
// off, --ab-pdl measures the decode again with it off
static bool USE_PDL = true;
// routed experts of passes of up to tcx::TN rows (TP) on tensor cores (exp_tc_k); --no-tc-exp: the per-pair kernels
static bool USE_KS_OLD = false;   // test (--pb-switch ks-old): lin_mma_k's K split by the rule before 12-11
// attention in one kernel (attn_fused_k; a softmax max per 64-key chunk, other rounding than the three kernels: tokens
// 16/16 and the same logits error against the official code; pass bench 8.98 -> 8.72 ms); --no-attn-fuse: the three
static bool USE_ATTN_FUSE = true;
// attention on tensor cores (attn_mma_k: S = Q K^T and O = P V by mma over 64-key chunks, all 32 heads of a group in one
// block, so each key is read once per group instead of four times; then attn_mcomb_k; pass bench verification 8.66 ->
// 8.43 ms); --no-attn-mma: attn_fused_k
static bool USE_ATTN_MMA = true;
// attn_mma_k with 16 query heads per block (twice the blocks; unit test 15.06 -> 11.95 us with the combine, the same bits)
// hc_norm_k blocks per row (6 x 31 warps cover the 160 32-value blocks of a row in one round; 1 before b64)
// the compressor (c_wkv / c_wgate, comp2, norms, indexer keys, caches) and the indexer's i_wproj on st2 beside wqkv /
// qkv_post / wq_b (pass bench 7.975 -> 7.940 ms with the compressor alone); --pb-switch comp-side
static bool USE_COMP_SIDE = true;
// the layer's attention linears (wq_b, wo_a, wo_b) prefetched into L2 from a fourth stream at the layer start (pass bench
// verification 7.897 -> 7.832 ms; the same for the MoE half's linears was slower: 7.893 -> 8.011); --pb-switch l2-ahead
static bool USE_L2_AHEAD = true;
// TP sites: hc_site_k's partial sums of h . fn moved to the mix stream (hc_fn_k before hc_mix_k; pass bench verification
// 7.831 -> 7.575 ms, decode 6.147 -> 5.982 ms); --pb-switch fn-side
static bool USE_FN_SIDE = true;
// TP hand-over of passes of 2+ rows by a flag the other GPU raises (tp_signal_k: red.release.sys after its part is written;
// tp_wait_k spins), the parts read in place: over 100 prompts the same tokens and 8.154 -> 8.012 ms per DSpark step
// (one cycle could not show it); --pb-switch tensor-parallel-signal
static bool USE_TPSIGNAL = true;
static int HCN_PARTS = 6;
// qkv_post_k blocks per row (2 x 32 warps cover the 56 32-value groups of a row in one round)
static int QKV_PARTS = 2;
// attn_mma_k with chunks of 32 keys instead of 64 (twice the blocks; unit test 18.4 -> 16.7 us); --pb-switch attn-small-chunk
static bool USE_ATTN_SMALL = false;
// TP sites: the next site's mix (hc_mix_k, Sinkhorn) on a third stream st3, overlapped with the branch; hc_norm_k only
// normalizes; joined before the site's TP hand-over (--no-mix-side: in hc_norm_k)
static bool USE_MIX_SIDE = true;
// the pass being enqueued copies the full logits to the host (else only row_max_k's per-row argmax)
static bool LG_FULL = true;
// TP sites: hc_site_k and hc_norm_k in one kernel (hc_site_norm_k, --hc-fuse; slower in b44, off)
static bool USE_HC_FUSE = false;
template <typename... KA, typename... AA>
static void kl(void (*k)(KA...), dim3 gr, dim3 bl, size_t smem, cudaStream_t st, AA... a)
{
    static_assert(sizeof...(KA) == sizeof...(AA), "kernel arguments");
    cudaLaunchConfig_t c = {};
    c.gridDim = gr;
    c.blockDim = bl;
    c.dynamicSmemBytes = smem;
    c.stream = st;
    cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[0].val.programmaticStreamSerializationAllowed = USE_PDL ? 1 : 0;
    c.attrs = at;
    c.numAttrs = 1;
    CK(cudaLaunchKernelEx(&c, k, (KA)a...));
}
static inline unsigned nb(long n, int b) { return (unsigned)((n + b - 1) / b); }

static void lin_q(gpu_t & g, const uint8_t * xq, const float * xs, int ldxq, int T, const lin_t & w, int fp4, int gn, bf16 * yb,
                  float * yf, int ldy, int K = 0)
{
    int k = K ? K : w.K;
    if (w.N % 16 || (gn > 0 && gn % 16)) { fprintf(stderr, "lin_q: N %d / group %d not a multiple of 16\n", w.N, gn); exit(1); }
    if (w.wr && k == w.K && T >= k_lin_tc_rows) {
        // one block an SM: up to 5 stages; more blocks than SMs: two fit an SM
        static const int sms = [] { int v = 0, d = 0; CK(cudaGetDevice(&d)); CK(cudaDeviceGetAttribute(&v, cudaDevAttrMultiProcessorCount, d)); return v; }();
        const dim3 gr(w.N / tcx::LT_M, nb(T, tcx::LT_M));
        const int sf = k / tcx::KC * 1024 + 256, nst = std::min(5, (((int)(gr.x * gr.y) <= sms ? 226 * 1024 : 113 * 1024) - sf) / tcx::LT_ST);
        kl(tcx::lin_tc_k, gr, tcx::LT_WARPS * 32, tcx::lt_smem(k, nst), g.st, tc_map8(w.wr, k, w.N, tcx::LT_M), tc_map8(xq, ldxq, T, tcx::LT_M),
           (const uint8_t *)w.s, xs, ldxq / 32, T, k, gn, nst, yb, yf, ldy);
        return;
    }
    // tensor cores, K split by lin_mma_ks
    int ks = lin_mma_ks(w.N, k, USE_KS_OLD ? 2400 : 1600), tiles = w.N / 16;
    auto go = [&](auto kern, int wpb) {
        dim3 grid((unsigned)((tiles + wpb / ks - 1) / (wpb / ks)), nb(T, 8));
        kl(kern, grid, wpb * 32, 0, g.st, xq, xs, ldxq, T, k, (const uint8_t *)w.w, (const uint8_t *)w.s, w.N, gn, yb, yf, ldy);
    };
#define QML_LM(WT)                                                                                                    \
    switch (ks) {                                                                                                      \
    case 1: go(lin_mma_k<WT, 1, 8>, 8); break;                                                                         \
    case 2: go(lin_mma_k<WT, 2, 8>, 8); break;                                                                         \
    case 4: go(lin_mma_k<WT, 4, 8>, 8); break;                                                                         \
    case 8: go(lin_mma_k<WT, 8, 8>, 8); break;                                                                         \
    case 16: go(lin_mma_k<WT, 16, 16>, 16); break;                                                                     \
    default: go(lin_mma_k<WT, 32, 32>, 32); break;                                                                     \
    }
    if (fp4) { QML_LM(1) } else { QML_LM(0) }
#undef QML_LM
}
static void actq(gpu_t & g, const bf16 * x, int ldx, int T, int K)
{
    kl(act_qw_k, nb((long)T * K / 32, 8), 256, 0, g.st, x, ldx, T, K, g.xq, g.xs);
}
// the highest position of the pass being enqueued + 1; 0: a pass captured into a graph (launched again at other positions)
static int PASS_END = 0;
// the slot of a pass whose rows are all of one sequence (PASS_END set), else -1
static int PASS_SLOT = -1;
// rows of a pass from which the kernels that take several rows a block run (hc_fn_rows_k, hc_site_rows_k, idx_mma_k, 32 heads in attn_mma_k)
constexpr int k_many_rows = 16;
template <typename XT, typename WT>
static void lin_f(gpu_t & g, const XT * x, int ldx, int T, int K, const WT * W, int N, float * yf, bf16 * yb, int ldy)
{
    kl(lin_f_k<XT, WT>, dim3(nb(N, 8), nb(T, 8)), 256, 0, g.st, x, ldx, T, K, W, N, yf, yb, ldy);
}
// bf16 x bf16 linear on tensor cores (W in to_tiles order), K split by lin_bmma_ks
static void lin_b(gpu_t & g, const bf16 * x, int ldx, int T, int K, const bf16 * W, int N, float * yf, bf16 * yb, int ldy)
{
    int ks = lin_bmma_ks(N, K), tiles = N / 16;
    auto go = [&](auto kern, int wpb) {
        dim3 grid((unsigned)((tiles + wpb / ks - 1) / (wpb / ks)), nb(T, 8));
        kl(kern, grid, wpb * 32, 0, g.st, x, ldx, T, K, W, N, yf, yb, ldy);
    };
    switch (ks) {
    case 1: go(lin_bmma_k<1, 8>, 8); break;
    case 2: go(lin_bmma_k<2, 8>, 8); break;
    case 4: go(lin_bmma_k<4, 8>, 8); break;
    case 8: go(lin_bmma_k<8, 8>, 8); break;
    default: go(lin_bmma_k<16, 16>, 16); break;
    }
}
static void rmsn(gpu_t & g, const bf16 * x, int ldx, int T, int Dn, const bf16 * w, bf16 * y, int ldy)
{
    kl(rmsnorm_k<bf16>, T, 256, 0, g.st, x, ldx, Dn, w, 1e-20f, y, ldy);
}

// rmsnorm into y and its fp8 quantization into g.xq / g.xs (as actq(y))
static void rmsnq(gpu_t & g, const bf16 * x, int ldx, int T, int Dn, const bf16 * w, bf16 * y)
{
    kl(rmsnorm_q_k, T, 1024, 0, g.st, x, ldx, Dn, w, 1e-20f, y, Dn, g.xq, g.xs);
}

struct pass_t
{
    bool all = false;   // logits of every row (DSpark verification), not only the last of each sequence
    int T;
    std::vector<int> slot, pos, first, last, tok;
    std::vector<long long> eids[2];
};

// st2 starts after st's work so far; st waits for st2's work so far
// test (--dbg-layer L): after each step of layer L on GPU 0, a hash of its output buffer (stream synchronized), so two
// passes can be compared kernel by kernel
static int DBG_LAYER = -1;
static std::vector<std::string> DBG_LOG;
static void dbg(gpu_t & g, int l, const char * what, const void * p, size_t bytes)
{
    if (l != DBG_LAYER || g.dev != 0) return;
    CK(cudaStreamSynchronize(g.st));
    CK(cudaStreamSynchronize(g.st2));
    std::vector<uint8_t> h(bytes);
    CK(cudaMemcpy(h.data(), p, bytes, cudaMemcpyDeviceToHost));
    uint64_t x = 1469598103934665603ull;
    for (uint8_t b : h) { x ^= b; x *= 1099511628211ull; }
    char buf[96];
    snprintf(buf, sizeof buf, "%s:%016llx", what, (unsigned long long)x);
    DBG_LOG.push_back(buf);
}
static bool SIDE2 = true;   // test: false runs the side stream's work on the main stream
static void fork2(gpu_t & g)
{
    if (!SIDE2) return;
    CK(cudaEventRecord(g.evf, g.st));
    CK(cudaStreamWaitEvent(g.st2, g.evf, 0));
}
static void join2(gpu_t & g)
{
    if (!SIDE2) return;
    CK(cudaEventRecord(g.evj, g.st2));
    CK(cudaStreamWaitEvent(g.st, g.evj, 0));
}
// a TP site's mix on st3 after the site kernel (part sums in g.hcp), its join back into st
static void mix_side(gpu_t & g, int T, const layer_t & y, int site, float * pre, float * post, float * comb, bool fn_side = false)
{
    CK(cudaEventRecord(g.evmf, g.st));
    CK(cudaStreamWaitEvent(g.st3, g.evmf, 0));
    gpu_t h = g;
    h.st = g.st3;
    if (fn_side && T >= k_many_rows) kl(hc_fn_rows_k, dim3(HC_NC, nb(T, HF_R)), 512, 0, h.st, (const bf16 *)g.h, D, T, (const float *)y.hc_fn[site], g.hcp);
    else if (fn_side) kl(hc_fn_k, dim3(HC_NC, T), 512, 0, h.st, (const bf16 *)g.h, D, (const float *)y.hc_fn[site], g.hcp);
    kl(hc_mix_k, T, 32, 0, h.st, (const float *)g.hcp, 4 * D, (const float *)y.hc_scale[site], (const float *)y.hc_base[site], 1e-20f,
       1e-6f, 20, pre, post, comb);
    CK(cudaEventRecord(g.evmj, g.st3));
}
static void mix_join(gpu_t & g)
{
    if (USE_MIX_SIDE) CK(cudaStreamWaitEvent(g.st, g.evmj, 0));
}
static gpu_t on2(const gpu_t & g)   // the same buffers, launches on st2
{
    gpu_t h = g;
    if (SIDE2) h.st = g.st2;
    return h;
}
static void attention(gpu_t & g, int l, int T, rows_t R)
{
    layer_t & y = lay(g, l);
    const float2 * rt = RATIO[l] ? g.rope_comp : g.rope_base;
    // q
    // xq holds xn (quantized by the attention norm in layer_fwd)
    // wq_a and wkv in one linear
    dbg(g, l, "xq_in", g.xq, (size_t)T * D);
    // the compressor of this layer (reads only xn) on the side stream while wqkv, qkv_post and wq_b run (--pb-switch comp-side)
    const int ratio = RATIO[l];
    const bool comp_side = ratio && (kv_src(l) || idx_src(l)) && USE_COMP_SIDE && SIDE2;
    // the indexer's head weights (i_wproj of xn, scaled): also only xn
    auto idx_w = [&](gpu_t & c) {
        lin_b(c, g.xn, D, T, D, y.i_wproj, IH, nullptr, g.iw, IH);
        kl(scale_bf16_k, nb((long)T * IH, 256), 256, 0, c.st, g.iw, (long)T * IH, (float)(std::pow(IHD, -0.5) * std::pow(IH, -0.5)));
    };
    auto compressor = [&](gpu_t & c) {
        int * done = nullptr;
        if (ratio == 2) {
            lin_b(c, g.xn, D, T, D, y.c_wkv, HD, g.ckv, nullptr, HD);
            lin_b(c, g.xn, D, T, D, y.c_wgate, HD, g.csc, nullptr, HD);
            kl(comp2_k, T, 512, 0, c.st, g.ckv, g.csc, R, y.st_kv, y.st_sc, g.lat, g.done);
            done = g.done;
        } else {
            lin_b(c, g.xn, D, T, D, y.c_wkv, HD, nullptr, g.lat, HD);
        }
        rmsn(c, g.lat, HD, T, HD, y.c_norm, g.lat, HD);
        // indexer keys from the latent before its rope
        lin_b(c, g.lat, HD, T, HD, y.i_wk, IHD, nullptr, g.ik, IHD);
        rmsn(c, g.ik, IHD, T, IHD, y.i_knorm, g.ik, IHD);
        kl(rope_k, nb((long)T * 32, 256), 256, 0, c.st, g.ik, IHD, T, 1, IHD, R.pos, 1 - ratio, rt, 0);
        kl(qdq_k, nb((long)T * IHD / 32, 128), 128, 0, c.st, g.ik, IHD, T, IHD, 1);
        kl(cache_put_k, T, 128, 0, c.st, g.ik, IHD, R, done, ratio, y.ikc, y.kslot);
        kl(rope_k, nb((long)T * 32, 256), 256, 0, c.st, g.lat, HD, T, 1, HD, R.pos, 1 - ratio, rt, 0);
        kl(qdq_k, nb((long)T * HD / 16, 128), 128, 0, c.st, g.lat, HD, T, HD, 2);
        kl(cache_put_k, T, 128, 0, c.st, g.lat, HD, R, done, ratio, y.ccache, y.cslot);
    };
    if (comp_side) { fork2(g); gpu_t c = on2(g); if (kv_src(l)) compressor(c); if (idx_src(l)) idx_w(c); }
    lin_q(g, g.xq, g.xs, D, T, y.wqkv, 0, 0, g.qkv, nullptr, QL + HD);
    dbg(g, l, "qkv", g.qkv, (size_t)T * (QL + HD) * 2);
    // q: norm and fp8 (xq now holds qr); kv: norm, rope, fp8 quantize-dequantize
    kl(qkv_post_k, dim3(T, QKV_PARTS), 1024, 0, g.st, (const bf16 *)g.qkv, QL + HD, QL, HD, (const bf16 *)y.q_norm, (const bf16 *)y.kv_norm, 1e-20f,
       (const int *)R.pos, rt, g.qr, g.xq, g.xs, g.kvp);
    dbg(g, l, "kvp", g.kvp, (size_t)T * HD * 2);
    dbg(g, l, "qr", g.qr, (size_t)T * QL * 2);
    const int nh = g.nh;
    lin_q(g, g.xq, g.xs, QL, T, y.wq_b, 0, 0, g.q, nullptr, nh * HD);
    dbg(g, l, "q", g.q, (size_t)T * nh * HD * 2);
    const int * comp_idx = nullptr;
    layer_t & src = lay(g, kv_src_of(l));
    if (comp_side) join2(g);
    if (ratio) {
        if (kv_src(l) && !comp_side) {
            compressor(g);
        }
        if (idx_src(l)) {
            actq(g, g.qr, QL, T, QL);
            lin_q(g, g.xq, g.xs, QL, T, y.iwq_b, 0, 0, g.iq, nullptr, IH * IHD);
            kl(rope_k, nb((long)T * IH * 32, 256), 256, 0, g.st, g.iq, IH * IHD, T, IH, IHD, R.pos, 0, rt, 0);
            kl(qdq_k, nb((long)T * IH * IHD / 32, 128), 128, 0, g.st, g.iq, IH * IHD, T, IH * IHD, 1);
            if (!comp_side) idx_w(g);
            int ncol = src.maxc;
            // cand_k reads whole blocks of 8 columns: past the last such block of a row's columns nothing is read
            const int nc8 = PASS_END ? std::max(1u, std::min(nb(ncol, 8), nb(PASS_END / ratio, 8))) : nb(ncol, 8);
            if (PASS_SLOT >= 0 && T >= k_many_rows)
                kl(idx_mma_k, dim3(nb((long)nc8 * 8, IS_K), nb(T, IS_R)), 256, idx_mma_smem(), g.st, (const bf16 *)g.iq, (const bf16 *)g.iw,
                   (const bf16 *)src.ikc + (long)PASS_SLOT * src.kslot, (const int *)R.pos, T, ratio, ncol, g.score);
            else
                kl(idx_score_k, dim3(nc8, T), 256, 0, g.st, g.iq, g.iw, src.ikc, src.kslot, R, ratio, ncol, g.score);
            int nblk = C.maxctx / 8 + 1;
            if (l == 20)
                kl(cand_k, T, 512, nblk * 4, g.st, g.score, ncol, R, ratio, 8, 2048, g.keep, nblk);
            else if (l > 20)
                kl(cand_mask_k, nb((long)T * ncol, 256), 256, 0, g.st, g.score, ncol, T, g.keep, 8, nblk);
            kl(topk_k, T, 1024, 0, g.st, g.score, ncol, R, ratio, ITOP, g.tk);
        }
        comp_idx = g.tk;
    }
    if (USE_ATTN_MMA) {
        const bf16 * cc = ratio ? src.ccache : nullptr;
        const int mc = USE_ATTN_SMALL ? 32 : 64, NCH = (128 + ITOP + mc - 1) / mc;
        const bool h32 = T >= k_many_rows && nh % 32 == 0;   // 32 heads a block: the keys read half as often (the same sums)
        kl(USE_ATTN_SMALL ? attn_mma_k<32> : h32 ? attn_mma_k<64> : attn_mma_k<64, 16>, dim3(NCH, T * (nh / (USE_ATTN_SMALL || h32 ? 32 : 16))), 256, USE_ATTN_SMALL ? attn_mma_smem<32>() : h32 ? attn_mma_smem<64>() : attn_mma_smem<64, 16>(), g.st, (const bf16 *)g.q, (const bf16 *)g.kvp, (const bf16 *)y.ring, R,
           cc, src.cslot, comp_idx, ITOP, ratio, 1.f / sqrtf((float)HD), nh, NCH, g.apa, g.apm, g.aps, 0, rt);
        kl(attn_mcomb_k, T * (nh / 8), 256, 0, g.st, R, comp_idx, ITOP, ratio, nh, NCH, mc, (const float *)g.apa, (const float *)g.apm,
           (const float *)g.aps, (const float *)y.sink, g.o, 0, rt, g.xq, g.xs);
    } else if (USE_ATTN_FUSE) {
        const bf16 * cc = ratio ? src.ccache : nullptr;
        const int NCH = (128 + ITOP + AC - 1) / AC;
        kl(attn_fused_k, dim3(NCH, T * (nh / 8)), 256, (size_t)AC * 1024, g.st, (const bf16 *)g.q, (const bf16 *)g.kvp, (const bf16 *)y.ring, R,
           cc, src.cslot, comp_idx, ITOP, ratio, 1.f / sqrtf((float)HD), nh, NCH, g.apa, g.apm, g.aps, g.acnt, (const float *)y.sink, g.o, 0, rt,
           g.xq, g.xs);
    } else {
        const bf16 * cc = ratio ? src.ccache : nullptr;
        const int AN = 128 + ITOP, ch = T <= 32 ? 16 : 64, NCH = (AN + ch - 1) / ch;
        dim3 gr(NCH, T * (nh / 8));
        kl(attn_score_k, gr, 256, 0, g.st, g.q, g.kvp, y.ring, R, cc, src.cslot, comp_idx, ITOP, ratio, 1.f / sqrtf((float)HD),
                                          AN, ch, nh, g.asc, 0, rt);   // q rotated inside
        kl(attn_pv_k, gr, 256, 0, g.st, g.kvp, y.ring, R, cc, src.cslot, comp_idx, ITOP, ratio, AN, ch, nh, g.asc, g.apa, g.apm, g.aps, 0);
        kl(attn_comb_k, T * (nh / 8), 256, 0, g.st, R, comp_idx, ITOP, ratio, AN, ch, nh, g.apa, g.apm, g.aps, y.sink, g.o, 0, rt, g.xq, g.xs);   // o, its inverse rope and fp8 values (xq)
    }
    dbg(g, l, "o", g.o, (size_t)T * g.nh * HD * 2);
    kl(ring_put_k, T, 64, 0, g.st, g.kvp, y.ring, R, T, RING);
    lin_q(g, g.xq, g.xs, nh * HD, T, y.wo_a, 0, OL, g.oa, nullptr, y.wo_a.N, NH * HD / OG);
    actq(g, g.oa, y.wo_a.N, T, y.wo_a.N);
    dbg(g, l, "oa", g.oa, (size_t)T * y.wo_a.N * 2);
    if (TP) lin_q(g, g.xq, g.xs, y.wo_a.N, T, y.wo_b, 0, 0, nullptr, g.pat, D);   // this GPU's part of the sum
    else lin_q(g, g.xq, g.xs, OG * OL, T, y.wo_b, 0, 0, g.ao, nullptr, D);
    if (!TP) dbg(g, l, "ao", g.ao, (size_t)T * D * 2);
}

// the chosen experts of a pass on the GPU, their GPU slots into g.eslot: rounds of tier_cache_k + tier_copy_k on g.st
static void tier_resident(gpu_t & g, int l, int T, int tope)
{
    const int n = T * tope, rounds = (std::min(n, NE) + TIER.nspare - 1) / TIER.nspare;
    if (CX_WORKERS && n <= CX_DEC_MAX && T <= CX_DEC_TMAX) {
        // --expert-cpu: hits on the GPU, the rest posted to the CPU; up to CX_SWAP of them also swapped in on the side stream
        // (set par = l mod CX_SETS: the set's previous copies, CX_SETS layers back, must be done)
        // the side swaps go by the copy engines (cx_copier: an SM copy kernel beside the expert kernels slowed them, exp_up
        // 1.9 -> 4.7 ms a step)
        // --two-batch-overlap: the first half (A) only reads its slots; the second (B), after A's read of the layer (event),
        // plans the swaps for both, so neither half's slots of this layer change under it (and B is never more than a
        // layer behind A: A waits for B's previous layer before its routing, moe)
        const int par = l % CX_SETS;
        if (g.tbo == 2) CK(cudaStreamWaitEvent(g.st, g.peer->evl[l], 0));
        kl(tier_cache_k, 1, 1024, 0, g.st, TIER.d, (const int *)g.eidx, n, l, 0, g.eslot, g.tbo == 1 ? -1 : CX_SWAP, 1, par,
           (const int *)(g.tbo == 2 ? g.peer->eidx : nullptr), g.tbo == 2 ? g.peer->tn * tope : 0, 0);
        kl(cx_post_k, 1, 256, 0, g.st, g.cxj, g.cxd, (const int *)g.eslot, (const float *)g.ew, n, tope, T, (const uint8_t *)g.xq, (const float *)g.xs,
           (const int *)nullptr, (const int *)nullptr, (const int *)nullptr);
        if (g.tbo) CK(cudaEventRecord(g.evl[l], g.st));
        return;
    }
    if (CX_WORKERS) kl(cx_copies_done_k, 1, 32, 0, g.st, TIER.d);
    if (CX_WORKERS && CX_PREFILL && n <= CX_MAX && T <= CX_TMAX) {
        // --expert-cpu-prefill: the first CX_PREFILL % of the layer's missing experts swapped in rounds, the pairs of the rest
        // posted to the CPU first, so the CPU computes them while the copies run
        kl(tier_cache_k, 1, 1024, 0, g.st, TIER.d, (const int *)g.eidx, n, l, 0, g.eslot, -1, 1, 0, (const int *)nullptr, 0, CX_PREFILL);
        kl(cx_post_k, 1, 256, 0, g.st, g.cxj, g.cxd, (const int *)g.eslot, (const float *)g.ew, n, tope, T, (const uint8_t *)g.xq, (const float *)g.xs,
           (const int *)g.eidx, (const int *)TIER.d.rank, (const int *)TIER.d.nr);
        for (int r = 0; r < rounds; r++) {
            kl(tier_cache_k, 1, 1024, 0, g.st, TIER.d, (const int *)g.eidx, n, l, r + 1, g.eslot, 0, 0, 0, (const int *)nullptr, 0, CX_PREFILL);
            kl(tier_copy_k, 264, 512, 0, g.st, TIER.d, TIER.gpool, TIER.hpool_d, (long)ESTRIDE, 0);
        }
        return;
    }
    if (TIER.pending) {
        CK(cudaStreamWaitEvent(g.st, TIER.ev_pf, 0));
        TIER.pending = false;
    }
    for (int r = 0; r < rounds; r++) {
        kl(tier_cache_k, 1, 1024, 0, g.st, TIER.d, (const int *)g.eidx, n, l, r, g.eslot, 0, 0, 0, (const int *)nullptr, 0, 0);
        if (TIER.ssd) kl(tier_read_k, 1, 32, 0, g.st, TIER.d);
        kl(tier_copy_k, 264, 512, 0, g.st, TIER.d, TIER.gpool, TIER.hpool_d, (long)ESTRIDE, 0);
    }
}
static int PF_MAX = 32;   // --expert-prefetch N: at most N experts of the next layer a pass
// layer l + 1's experts predicted from layer l's FFN input (g.xn) and made resident on the side stream; layer l + 1's
// tier_resident waits for it
static void tier_prefetch(gpu_t & g, int l, int T, int tope, const layer_t & yn)
{
    if (!USE_PREFETCH || l + 1 >= NL || T * tope > TIER.nspare) return;
    lin_b(g, g.xn, D, T, D, yn.gate_w, NE, TIER.pf_glog, nullptr, NE);
    CK(cudaEventRecord(TIER.ev_fork, g.st));
    CK(cudaStreamWaitEvent(TIER.pst, TIER.ev_fork, 0));
    kl(route_k, T, 128, 0, TIER.pst, TIER.pf_glog, yn.gate_b, T, NE, tope, 1.5f, TIER.pf_eidx, TIER.pf_ew);
    kl(tier_cache_k, 1, 1024, 0, TIER.pst, TIER.d, (const int *)TIER.pf_eidx, T * tope, l + 1, 0, TIER.pf_eslot, PF_MAX, 0, 0, (const int *)nullptr, 0, 0);
    kl(tier_copy_k, 132, 512, 0, TIER.pst, TIER.d, TIER.gpool, TIER.hpool_d, (long)ESTRIDE, 0);
    CK(cudaEventRecord(TIER.ev_pf, TIER.pst));
    TIER.pending = true;
}
// the pass's activation rows and scales, one row a (token, expert) pair, in g.pord's order (pair_chunks_k) into g.xg / g.xgs
static void order_rows(gpu_t & g, int np, int tope)
{
    kl(order_rows_k, nb((long)np * (D / 16 + D / 128), 256), 256, 0, g.st, (const uint8_t *)g.xq, (const float *)g.xs, D, tope, (const int *)g.pord, np, g.xg, g.xgs);
}
static void moe(gpu_t & g, int l, int T)
{
    layer_t & y = lay(g, l);
    // routed experts of this layer (the drafter's: NED, TOPED chosen); TP: this GPU's half
    const int ne = l < NL ? NE : NED, tope = l < NL ? TOPE : TOPED;
    const bool esp = TP && EXPERT_TP && l < NL;
    const int elo = TP && !esp ? g.dev * (ne / 2) : 0, ehi = TP && !esp ? elo + ne / 2 : ne;
    const int eI = y.eI;   // the experts' width on this GPU (INTER / 2 with EXPERT_TP)
    // shared expert on st2 (reads xq = xn; its second activations in xq2), routed experts on st (their second
    // activations in xq3); joined before the sum
    fork2(g);
    {
        gpu_t g2 = on2(g);
        const int si = y.sh13.N / 2;   // the shared expert's width on this GPU
        lin_q(g2, g.xq, g.xs, D, T, y.sh13, 0, 0, g.sgu, nullptr, 2 * si);
        kl(swiglu_q_k, nb((long)T * si / 32, 8), 256, 0, g2.st, (const bf16 *)g.sgu, si, T, 10.f, g.xq2, g.xs2);
        if (TP) lin_q(g2, g.xq2, g.xs2, si, T, y.sh2, 0, 0, nullptr, g.pso, D);   // part of the shared output
        else lin_q(g2, g.xq2, g.xs2, INTER, T, y.sh2, 0, 0, g.so, nullptr, D);
    }
    dbg(g, l, "xn_ffn", g.xn, (size_t)T * D * 2);
    lin_b(g, g.xn, D, T, D, y.gate_w, ne, g.glog, nullptr, ne);
    dbg(g, l, "glog", g.glog, (size_t)T * ne * 4);
    if (g.tbo == 1 && l > 0 && l < NL) CK(cudaStreamWaitEvent(g.st, g.peer->evl[l - 1], 0));   // B read A's eidx of layer l - 1
    kl(route_k, T, 128, 0, g.st, g.glog, y.gate_b, T, ne, tope, 1.5f, g.eidx, g.ew);
    dbg(g, l, "eidx", g.eidx, (size_t)T * tope * 4);
    dbg(g, l, "ew", g.ew, (size_t)T * tope * 4);
    if (TP && USE_TC_EXP && T <= tcx::TN) {
        // tensor-core experts: the chosen local experts, gate / up in two K parts, SwiGLU + fp8 of the act, down
        const int npair = T * tope, gy = std::min(npair, ehi - elo);
        kl(tcx::exp_list_k, 1, 256, 0, g.st, (const int *)g.eidx, npair, elo, ehi, g.tc_ue, g.tc_np, g.tc_pp, g.tc_nu);
        tcx::tcarg_t au{y.experts, y.estr, y.ew1, 2 * y.ew1 + y.es1, D, eI, tope, (long)npair * 2 * eI};
        kl(tcx::exp_tc_k<1>, dim3(2 * eI / 128, gy, 2), 128, tcx::tc_smem(D, 0, tcx::TN, 2), g.st, y.tm_w1, y.tm_w3, g.tm_xq, au, (const float *)g.xs,
           (const int *)g.tc_ue, (const int *)g.tc_np, (const int *)g.tc_pp, (const int *)g.tc_nu, (void *)g.tc_gu, (const int *)nullptr);
        kl(tcx::swiglu_qw_k, nb((long)npair * eI, 256), 256, 0, g.st, (const float *)g.tc_gu, 2, au.pst, eI, npair,
           (const float *)g.ew, 10.f, g.xq3, g.xs3, (bf16 *)nullptr, (const int *)nullptr);
        tcx::tcarg_t ad{y.experts, y.estr, 2 * y.ew1 + 2 * y.es1 + y.ew2, 2 * y.ew1 + 2 * y.es1 + y.ew2, D, eI, tope, (long)npair * D};
        kl(tcx::exp_tc_k<0>, dim3(D / 128, gy, 1), 128, tcx::tc_smem(eI), g.st, y.tm_w2, y.tm_w2, eI == INTER ? g.tm_xq3 : g.tm_xq3h, ad, (const float *)g.xs3,
           (const int *)g.tc_ue, (const int *)g.tc_np, (const int *)g.tc_pp, (const int *)g.tc_nu, (void *)g.tc_eo, (const int *)nullptr);
        join2(g);
        kl(moe_part32_k, dim3(nb(D, 256), T), 256, 0, g.st, (const float *)g.tc_eo, (const int *)g.eidx, tope, elo, ehi, T, D, g.pmo);
        return;
    }
    expw_t ew{y.experts, y.estr, 0, y.ew1, y.ew1 + y.es1, 2 * y.ew1 + y.es1, 2 * y.ew1 + 2 * y.es1, 2 * y.ew1 + 2 * y.es1 + y.ew2};
    const int * xi = g.eidx;
    int xlo = elo, xhi = ehi;
    if (STORE && l < NL && !TP) {
        // the chosen experts made resident; the expert kernels address GPU slots (moe_sum_k keeps the expert ids'
        // order)
        tier_resident(g, l, T, tope);
        if (l + 1 < NL) tier_prefetch(g, l, T, tope, lay(g, l + 1));
        ew.base = TIER.gpool, xi = g.eslot, xlo = 0, xhi = TIER.d.nphys;
        if (E3) ew = expw_t{TIER.gpool, ESTRIDE, 0, BW1, BW1 + ES1, 2 * BW1 + ES1, 2 * BW1 + 2 * ES1, 2 * BW1 + 2 * ES1 + BW2};
    }
    const int np = T * tope;
    if (esp && USE_TC_EXP && qml_dk_has_tcgen05 && np > ne && np <= k_tc_pairs) {
        // TP: a pass of more pairs than experts on tensor cores, as the store's below, on this GPU's half of every expert; the down
        // sums stay fp32 (moe_part32_k rounds each)
        const int nch = np / tcx::TL + ne + 1;
        kl(pair_chunks_k<tcx::TL>, 1, 1024, pair_chunks_smem(np, ne), g.st, (const int *)g.eidx, np, ne, g.pord, g.tc_ue, g.tc_np, g.tc_pp, g.tc_nu);
        order_rows(g, np, tope);
        tcx::tcarg_t au{y.experts, y.estr, y.ew1, 2 * y.ew1 + y.es1, D, eI, tope, (long)np * 2 * eI};
        kl(tcx::exp_tc_k<1, 0, tcx::TL>, dim3(2 * eI / 128, nch, 1), tcx::tc_threads(0, tcx::TL), tcx::tc_smem(D, 0, tcx::TL), g.st, y.tm_w1, y.tm_w3, tc_map8(g.xg, D, np, tcx::TL), au, (const float *)g.xgs,
           (const int *)g.tc_ue, (const int *)g.tc_np, (const int *)g.pord, (const int *)g.tc_nu, (void *)g.tc_gu, (const int *)g.tc_pp);
        kl(tcx::swiglu_qw_k, nb((long)np * eI, 256), 256, 0, g.st, (const float *)g.tc_gu, 1, au.pst, eI, np, (const float *)g.ew, 10.f,
           g.xq3, g.xs3, (bf16 *)nullptr, (const int *)g.pord);
        tcx::tcarg_t ad{y.experts, y.estr, 2 * y.ew1 + 2 * y.es1 + y.ew2, 2 * y.ew1 + 2 * y.es1 + y.ew2, D, eI, tope, (long)np * D};
        kl(tcx::exp_tc_k<0, 0, tcx::TL>, dim3(D / 128, nch, 1), tcx::tc_threads(0, tcx::TL), tcx::tc_smem(eI, 0, tcx::TL), g.st, y.tm_w2, y.tm_w2, tc_map8(g.xq3, eI, np, tcx::TL), ad, (const float *)g.xs3,
           (const int *)g.tc_ue, (const int *)g.tc_np, (const int *)g.pord, (const int *)g.tc_nu, (void *)g.tc_eo, (const int *)g.tc_pp);
        join2(g);
        kl(moe_part32_k, dim3(nb(D, 256), T), 256, 0, g.st, (const float *)g.tc_eo, (const int *)g.eidx, tope, elo, ehi, T, D, g.pmo);
        return;
    }
    if (STORE && l < NL && !TP && USE_TC_EXP && qml_dk_has_tcgen05 && np > ne && np <= k_tc_pairs && !CX_WORKERS) {
        // a pass of more pairs than experts on tensor cores, from the GPU slots: the pairs in slot order, cut into
        // chunks of up to TL pairs of one expert (pair_chunks_k); gate / up in one K part, SwiGLU + fp8 of the act, down; the
        // down sums rounded to bf16 into eo as exp_down_k writes them
        const int nch = np / tcx::TL + ne + 1;
        kl(pair_chunks_k<tcx::TL>, 1, 1024, pair_chunks_smem(np, TIER.d.nphys), g.st, (const int *)g.eslot, np, TIER.d.nphys, g.pord, g.tc_ue, g.tc_np, g.tc_pp, g.tc_nu);
        order_rows(g, np, tope);
        // the 3-bit store (E3): the kernel unpacks the weights itself (exp_tc_k B3, TIER's tc_map3 maps)
        const long s1 = E3 ? BW1 : EW1, s3 = E3 ? 2 * BW1 + ES1 : 2 * EW1 + ES1, s2 = E3 ? 2 * BW1 + 2 * ES1 + BW2 : 2 * EW1 + 2 * ES1 + EW2;
        tcx::tcarg_t au{TIER.gpool, ESTRIDE, s1, s3, D, eI, tope, (long)np * 2 * eI};
        kl(E3 ? tcx::exp_tc_k<1, 1, tcx::TL> : tcx::exp_tc_k<1, 0, tcx::TL>, dim3(2 * eI / 128, nch, 1), tcx::tc_threads(E3, tcx::TL), tcx::tc_smem(D, E3, tcx::TL), g.st, TIER.tm_w1, TIER.tm_w3, tc_map8(g.xg, D, np, tcx::TL), au, (const float *)g.xgs,
           (const int *)g.tc_ue, (const int *)g.tc_np, (const int *)g.pord, (const int *)g.tc_nu, (void *)g.tc_gu, (const int *)g.tc_pp);
        kl(tcx::swiglu_qw_k, nb((long)np * eI, 256), 256, 0, g.st, (const float *)g.tc_gu, 1, au.pst, eI, np, (const float *)g.ew, 10.f,
           g.xq3, g.xs3, (bf16 *)nullptr, (const int *)g.pord);
        tcx::tcarg_t ad{TIER.gpool, ESTRIDE, s2, s2, D, eI, tope, (long)np * D};
        kl(E3 ? tcx::exp_tc_k<0, 1, tcx::TL> : tcx::exp_tc_k<0, 0, tcx::TL>, dim3(D / 128, nch, 1), tcx::tc_threads(E3, tcx::TL), tcx::tc_smem(eI, E3, tcx::TL), g.st, TIER.tm_w2, TIER.tm_w2, tc_map8(g.xq3, eI, np, tcx::TL), ad, (const float *)g.xs3,
           (const int *)g.tc_ue, (const int *)g.tc_np, (const int *)g.pord, (const int *)g.tc_nu, (void *)g.tc_eo, (const int *)g.tc_pp);
        kl(f32_bf16_k, nb((long)np * D, 256), 256, 0, g.st, (const float *)g.tc_eo, (long)np * D, g.eo);
        dbg(g, l, "eo", g.eo, (size_t)T * tope * D * 2);
        join2(g);
        kl(moe_sum_k, nb((long)T * D, 256), 256, 0, g.st, g.eo, g.eidx, tope, g.so, T, D, g.mo);
        return;
    }
    // a pass of more pairs than experts: the pairs of one expert one after another (its rows read from L2 for all of them;
    // each pair's sums unchanged)
    const int * ord = np > ne && np <= 4096 ? g.pord : nullptr;
    if (ord) kl(pair_ord_k, 1, 1024, 0, g.st, xi, np, g.pord);
    if (ord) kl(E3 ? exp_up_k<1> : exp_up_k<0>, dim3(np, eI / (8 * EU_CN)), 256, 0, g.st, g.xq, g.xs, D, eI, ew, xi, g.ew, tope, 10.f, g.eact, xlo, xhi, ord);
    else kl(E3 ? exp_up_k<1> : exp_up_k<0>, dim3(eI / (8 * EU_CN), np), 256, 0, g.st, g.xq, g.xs, D, eI, ew, xi, g.ew, tope, 10.f, g.eact, xlo, xhi, ord);
    dbg(g, l, "eact", g.eact, (size_t)T * tope * eI * 2);
    kl(act_qw_k, nb((long)T * tope * eI / 32, 8), 256, 0, g.st, (const bf16 *)g.eact, eI, T * tope, eI, g.xq3, g.xs3);
    if (ord) kl(E3 ? exp_down_k<1> : exp_down_k<0>, dim3(np, D / (8 * ED_CN)), 256, 0, g.st, g.xq3, g.xs3, D, eI, ew, xi, g.eo, xlo, xhi, ord);
    else kl(E3 ? exp_down_k<1> : exp_down_k<0>, dim3(D / (8 * ED_CN), np), 256, 0, g.st, g.xq3, g.xs3, D, eI, ew, xi, g.eo, xlo, xhi, ord);
    if (STORE && l < NL && CX_WORKERS && T * tope <= CX_DEC_MAX && T <= CX_DEC_TMAX) {
        kl(cx_wait_k, 1, 512, 0, g.st, g.cxj, (const cx_dev_t *)g.cxd, g.eo);
    } else if (STORE && l < NL && CX_WORKERS && CX_PREFILL && T * tope <= CX_MAX && T <= CX_TMAX) {
        kl(cx_wait_k, 96, 512, 0, g.st, g.cxj, (const cx_dev_t *)g.cxd, g.eo);
    }
    dbg(g, l, "eo", g.eo, (size_t)T * tope * D * 2);
    join2(g);
    dbg(g, l, "so", g.so, (size_t)T * D * 2);
    if (TP) kl(moe_part_k, dim3(nb(D, 256), T), 256, 0, g.st, (const bf16 *)g.eo, (const int *)g.eidx, tope, elo, ehi, T, D, g.pmo);
    else kl(moe_sum_k, nb((long)T * D, 256), 256, 0, g.st, g.eo, g.eidx, tope, g.so, T, D, g.mo);
}

static void engram(gpu_t & g, int l, int T)
{
    layer_t & y = lay(g, l);
    kl(engram_gather_k, nb((long)T * 24 * 8, 128), 128, 0, g.st, y.eng_tab, y.eng_sc, STORE && !TP ? (const long long *)TIER.eid_ident + (long)g.r0 * ENG_COLS : g.eids, T, g.e);
    actq(g, g.e, ENG_COLS * ENG_HD, T, ENG_COLS * ENG_HD);
    lin_q(g, g.xq, g.xs, ENG_COLS * ENG_HD, T, y.ewkv, 0, 0, g.ekv, nullptr, 5 * D);
    kl(engram_add_k, T * 4, 256, 0, g.st, g.h, D, g.ekv, y.eng_q, y.eng_k, 1e-20f);
}

// a layer's FFN hyper-connection update (hc_post) may be left to the next layer's first site kernel (hc_site_k) when that
// layer runs on the same GPU right after it and has no engram step; off with per-layer dumps and teacher forcing
static bool HC_DEFER = false;
static bool hc_defer(int l) { return HC_DEFER && l + 1 < NL && (TP || l + 1 != SPLIT) && l + 1 != 1 && l + 1 != 14; }
static void layer_fwd(gpu_t & g, int l, int T, rows_t R)
{
    layer_t & y = lay(g, l);
    dbg(g, l, "h_in", g.h, (size_t)T * 4 * D * 2);
    if (l == 1 || l == 14) engram(g, l, T);
    bool pend = l > 0 && hc_defer(l - 1);
    kl(hc_site_k, dim3(HC_NC, T), 512, 0, g.st, g.h, D, (const bf16 *)(pend ? g.mo : nullptr), (const float *)g.fpost,
       (const float *)g.fcomb, (const float *)g.pre_in, g.x, (const float *)y.hc_fn[0], g.hcp, 0, (const float *)nullptr, (const float *)nullptr,
       (const float *)nullptr, (const float *)nullptr, (bf16 *)nullptr, 0);
    kl(hc_norm_k, dim3(T, HCN_PARTS), 1024, 0, g.st, (const bf16 *)g.x, D, D, (const bf16 *)y.attn_norm, 1e-20f, g.xn, D, g.xq, g.xs, (const float *)g.hcp,
       (const float *)y.hc_scale[0], (const float *)y.hc_base[0], g.apre, g.apost, g.acomb);
    dbg(g, l, "x_attn", g.x, (size_t)T * D * 2);
    dbg(g, l, "hcp_attn", g.hcp, (size_t)T * HC_NC * 25 * 4);
    dbg(g, l, "acomb", g.acomb, (size_t)T * 16 * 4);
    dbg(g, l, "xn_attn", g.xn, (size_t)T * D * 2);
    attention(g, l, T, R);
    kl(hc_site_k, dim3(HC_NC, T), 512, 0, g.st, g.h, D, (const bf16 *)g.ao, (const float *)g.apost, (const float *)g.acomb,
       (const float *)g.apre, g.x, (const float *)y.hc_fn[1], g.hcp, 0, (const float *)nullptr, (const float *)nullptr,
       (const float *)nullptr, (const float *)nullptr, (bf16 *)nullptr, 0);
    kl(hc_norm_k, dim3(T, HCN_PARTS), 1024, 0, g.st, (const bf16 *)g.x, D, D, (const bf16 *)y.ffn_norm, 1e-20f, g.xn, D, g.xq, g.xs, (const float *)g.hcp,
       (const float *)y.hc_scale[1], (const float *)y.hc_base[1], g.fpre, g.fpost, g.fcomb);
    dbg(g, l, "h_mid", g.h, (size_t)T * 4 * D * 2);
    dbg(g, l, "fcomb", g.fcomb, (size_t)T * 16 * 4);
    moe(g, l, T);
    dbg(g, l, "mo", g.mo, (size_t)T * D * 2);
    if (!hc_defer(l)) kl(hc_post_k, nb((long)T * D, 256), 256, 0, g.st, g.h, D, T, g.mo, g.fpost, g.fcomb);
    CK(cudaMemcpyAsync(g.pre_in, g.fpre, (size_t)T * 16, cudaMemcpyDeviceToDevice, g.st));
}

// one pass over the rows; logits of each sequence's last row into lg (host, [nseq][VOCAB]) when lg is given;
// hid (host) receives every layer's h of every row ([NL][T][4][D] fp32) when given
static std::vector<std::vector<int>> HIST;
// teacher forcing (unit check): when TEACH_H is set, every layer l >= 1 starts from the reference's output of layer l - 1
// (h [NL][T][4][D] and the next attention mix pre [NL][T][4]), so each layer's own error is measured without the
// error of the layers before it
static std::vector<float> TEACH_H, TEACH_P;
static void teach(gpu_t & g, int l, int T)
{
    if (TEACH_H.empty() || l == 0) return;
    std::vector<bf16> hb((size_t)T * 4 * D);
    const float * src = TEACH_H.data() + (size_t)(l - 1) * hb.size();
    for (size_t i = 0; i < hb.size(); i++) hb[i] = __float2bfloat16(src[i]);
    CK(cudaMemcpyAsync(g.h, hb.data(), hb.size() * 2, cudaMemcpyHostToDevice, g.st));
    CK(cudaMemcpyAsync(g.pre_in, TEACH_P.data() + (size_t)(l - 1) * T * 4, (size_t)T * 16, cudaMemcpyHostToDevice, g.st));
    CK(cudaStreamSynchronize(g.st));
}
static std::vector<float> HIDP;   // with hid: every layer's next attention mix pre [NL][T][4]
// pass inputs and logits through pinned host buffers (copies from them can be captured in a CUDA graph)
struct pin_t
{
    int * slot = nullptr, * pos, * first, * last, * lrow, * tok;
    long long * eids[2];
    float * logits;
    float * amv[2];   // each row's largest logit and its index per GPU's vocabulary part (row_max_k)
    int * ami[2];
    int * dr, * dtok;   // DSpark: rows of a draft call [4][136] (main rows 0..127, block rows 128..); block tokens in / out
    int * bslot = nullptr, * bpos, * bfirst, * blast, * btok;   // --two-batch-overlap: the second half's rows (row numbers from 0)
    int * h3;
};
static pin_t PIN;
static void pin_alloc()
{
    size_t T = C.tmax;
    CK(cudaMallocHost((void **)&PIN.slot, T * 4 * 6));
    PIN.pos = PIN.slot + T; PIN.first = PIN.pos + T; PIN.last = PIN.first + T; PIN.lrow = PIN.last + T; PIN.tok = PIN.lrow + T;
    for (int li = 0; li < 2; li++) CK(cudaMallocHost((void **)&PIN.eids[li], T * ENG_COLS * 8));
    CK(cudaMallocHost((void **)&PIN.logits, (size_t)std::max(C.slots, DB + 1) * VOCAB * 4));
    for (int k = 0; k < 2; k++) {
        CK(cudaMallocHost((void **)&PIN.amv[k], (size_t)C.tmax * 4));
        CK(cudaMallocHost((void **)&PIN.ami[k], (size_t)C.tmax * 4));
    }
    CK(cudaMallocHost((void **)&PIN.dr, (size_t)(128 + 8) * 4 * 4));   // DSpark rows: slot, pos, first, last
    CK(cudaMallocHost((void **)&PIN.dtok, (size_t)(DB + 1) * 4 * 2));
    CK(cudaMallocHost((void **)&PIN.bslot, (size_t)CX_DEC_TMAX * 4 * 5));
    PIN.bpos = PIN.bslot + CX_DEC_TMAX; PIN.bfirst = PIN.bpos + CX_DEC_TMAX; PIN.blast = PIN.bfirst + CX_DEC_TMAX; PIN.btok = PIN.blast + CX_DEC_TMAX;
    CK(cudaMallocHost((void **)&PIN.h3, 4 * 4));
}
// decode passes (every row the last of its sequence) replay one CUDA graph per row count; off with --no-graph
static bool USE_GRAPH = true;
static std::vector<std::pair<int, cudaGraphExec_t>> GRAPHS;
static cudaEvent_t EV01, EV10;   // GPU 0 -> GPU 1 hand-over, GPU 1 -> GPU 0 join (graph capture)
// the device work of one pass: inputs from PIN, logits of the last rows into PIN.logits
// TP: both GPUs run every layer at the same time; each adds its part and the other GPU's (read over NVLink) in the same
// order, so both hold the same h. site 0: attention, 1: MoE
static bool USE_TPFLAG = false;   // --tensor-parallel-flag: hand-overs by pushes and flags over NVLink (tp_push_k / tp_wait_k) instead of events
// GPU j's part `which` (0 attention, 1 routed MoE, 2 shared expert) as GPU k reads it: its own buffer, or with --tensor-parallel-flag the
// copy GPU j pushed into GPU k's receive buffer
static const float * tpart(int k, int j, int which)
{
    const gpu_t & s = G[j];
    if (USE_TPFLAG && j != k) return which == 0 ? G[k].rat : which == 1 ? G[k].rmo : G[k].rso;
    return which == 0 ? s.pat : which == 1 ? s.pmo : s.pso;
}
static void tp_sync(int site, long n)
{
    if (USE_TPSIGNAL && !USE_TPFLAG && n > D) {   // passes of 2 rows or more (one-row decode passes were slower with it)
        for (int k = 0; k < 2; k++) { CK(cudaSetDevice(ph(k))); kl(tp_signal_k, 1, 32, 0, G[k].st, G[1 - k].tpf + site); }
        for (int k = 0; k < 2; k++) {
            CK(cudaSetDevice(k));
            kl(tp_wait_k, 1, 32, 0, G[k].st, (const unsigned *)(G[k].tpf + site), G[k].tpc + site);
        }
        return;
    }
    if (USE_TPFLAG) {
        for (int k = 0; k < 2; k++) {
            CK(cudaSetDevice(ph(k)));
            gpu_t & g = G[k], & o = G[1 - k];
            if (site == 0) kl(tp_push_k, 64, 256, 0, g.st, (const float *)g.pat, o.rat, n, (const float *)nullptr, (float *)nullptr, 0L, o.tpf + site, g.tpp);
            else kl(tp_push_k, 64, 256, 0, g.st, (const float *)g.pmo, o.rmo, n, (const float *)g.pso, o.rso, n, o.tpf + site, g.tpp);
        }
        for (int k = 0; k < 2; k++) {
            CK(cudaSetDevice(ph(k)));
            kl(tp_wait_k, 1, 32, 0, G[k].st, (const unsigned *)(G[k].tpf + site), G[k].tpc + site);
        }
        return;
    }
    for (int k = 0; k < 2; k++) {
        CK(cudaSetDevice(ph(k)));
        CK(cudaEventRecord(G[k].evs[site], G[k].st));
    }
    for (int k = 0; k < 2; k++) {
        CK(cudaSetDevice(ph(k)));
        CK(cudaStreamWaitEvent(G[k].st, G[1 - k].evs[site], 0));
    }
}
static void layer_tp(int l, int T, const rows_t * R)
{
    long n = (long)T * D;
    for (int k = 0; k < 2; k++) {
        gpu_t & g = G[k];
        layer_t & y = lay(g, l);
        CK(cudaSetDevice(ph(k)));
        if (USE_L2_AHEAD) {   // this layer's wq_b, wo_a and wo_b into L2 from st4 while the site and wqkv run
            CK(cudaEventRecord(g.evpf, g.st));
            CK(cudaStreamWaitEvent(g.st4, g.evpf, 0));
            pf_l2_k<<<148, 256, 0, g.st4>>>(y.wq_b.w, (long)y.wq_b.N * y.wq_b.K, y.wo_a.w, (long)y.wo_a.N * y.wo_a.K, y.wo_b.w, (long)y.wo_b.N * y.wo_b.K);
            CK(cudaEventRecord(g.evpj, g.st4));
        }
        if (l == 1 || l == 14) engram(g, l, T);
        // the previous layer's FFN update, from both GPUs' MoE parts, when it was left to this layer
        bool pend = l > 0 && hc_defer(l - 1);
        // this site's pre: the previous layer's FFN mix (fpre), or pre_in at the first layer and with dumps / teacher forcing
        const float * pre = (l == 0 || !HC_DEFER) ? g.pre_in : g.fpre;
        if (USE_HC_FUSE)
            kl(hc_site_norm_k, dim3(HC_NC, T), 512, 0, g.st, g.h, D, (const bf16 *)nullptr, (const float *)g.fpost, (const float *)g.fcomb,
           pre, g.x, (const float *)y.hc_fn[0], g.hcp, pend ? 2 : 0, tpart(k, 0, 1),
           tpart(k, 1, 1), tpart(k, 0, 2), tpart(k, 1, 2), g.mh ? mh_at(g, l) : (bf16 *)nullptr, 3 * D,
               (const bf16 *)y.attn_norm, 1e-20f, g.xn, g.xq, g.xs, (const float *)y.hc_scale[0], (const float *)y.hc_base[0], g.apre, g.apost, g.acomb, g.hcc);
        else {
            if (T >= k_many_rows && pend && USE_FN_SIDE && USE_MIX_SIDE && !g.mh)
                kl(hc_site_rows_k, nb((long)T * D, 2048), 256, 0, g.st, g.h, D, T, (const float *)g.fpost, (const float *)g.fcomb, pre, g.x, 2,
                   tpart(k, 0, 1), tpart(k, 1, 1), tpart(k, 0, 2), tpart(k, 1, 2));
            else
                kl(hc_site_k, dim3(HC_NC, T), 512, 0, g.st, g.h, D, (const bf16 *)nullptr, (const float *)g.fpost, (const float *)g.fcomb,
           pre, g.x, USE_FN_SIDE && USE_MIX_SIDE ? (const float *)nullptr : (const float *)y.hc_fn[0], g.hcp, pend ? 2 : 0, tpart(k, 0, 1),
           tpart(k, 1, 1), tpart(k, 0, 2), tpart(k, 1, 2), g.mh ? mh_at(g, l) : (bf16 *)nullptr, 3 * D);
            if (USE_MIX_SIDE) {
                mix_side(g, T, y, 0, g.apre, g.apost, g.acomb, USE_FN_SIDE);
                kl(hc_norm_k, dim3(T, HCN_PARTS), 1024, 0, g.st, (const bf16 *)g.x, D, D, (const bf16 *)y.attn_norm, 1e-20f, g.xn, D, g.xq, g.xs,
                   (const float *)g.hcp, (const float *)nullptr, (const float *)nullptr, g.apre, g.apost, g.acomb);
            } else
                kl(hc_norm_k, dim3(T, HCN_PARTS), 1024, 0, g.st, (const bf16 *)g.x, D, D, (const bf16 *)y.attn_norm, 1e-20f, g.xn, D, g.xq, g.xs,
                   (const float *)g.hcp, (const float *)y.hc_scale[0], (const float *)y.hc_base[0], g.apre, g.apost, g.acomb);
        }
        attention(g, l, T, R[k]);
    }
    for (int k = 0; k < 2; k++) { CK(cudaSetDevice(ph(k))); mix_join(G[k]); if (USE_L2_AHEAD) CK(cudaStreamWaitEvent(G[k].st, G[k].evpj, 0)); }
    tp_sync(0, n);
    for (int k = 0; k < 2; k++) {
        gpu_t & g = G[k];
        layer_t & y = lay(g, l);
        CK(cudaSetDevice(ph(k)));
        // attention output from both GPUs' parts
        if (USE_HC_FUSE)
            kl(hc_site_norm_k, dim3(HC_NC, T), 512, 0, g.st, g.h, D, (const bf16 *)nullptr, (const float *)g.apost, (const float *)g.acomb,
           (const float *)g.apre, g.x, (const float *)y.hc_fn[1], g.hcp, 1, tpart(k, 0, 0), tpart(k, 1, 0),
           (const float *)nullptr, (const float *)nullptr, (bf16 *)nullptr, 0,
               (const bf16 *)y.ffn_norm, 1e-20f, g.xn, g.xq, g.xs, (const float *)y.hc_scale[1], (const float *)y.hc_base[1], g.fpre, g.fpost, g.fcomb, g.hcc);
        else {
            if (T >= k_many_rows && USE_FN_SIDE && USE_MIX_SIDE)
                kl(hc_site_rows_k, nb((long)T * D, 2048), 256, 0, g.st, g.h, D, T, (const float *)g.apost, (const float *)g.acomb, (const float *)g.apre, g.x, 1,
                   tpart(k, 0, 0), tpart(k, 1, 0), (const float *)nullptr, (const float *)nullptr);
            else
                kl(hc_site_k, dim3(HC_NC, T), 512, 0, g.st, g.h, D, (const bf16 *)nullptr, (const float *)g.apost, (const float *)g.acomb,
           (const float *)g.apre, g.x, USE_FN_SIDE && USE_MIX_SIDE ? (const float *)nullptr : (const float *)y.hc_fn[1], g.hcp, 1, tpart(k, 0, 0), tpart(k, 1, 0),
           (const float *)nullptr, (const float *)nullptr, (bf16 *)nullptr, 0);
            if (USE_MIX_SIDE) {
                mix_side(g, T, y, 1, g.fpre, g.fpost, g.fcomb, USE_FN_SIDE);
                kl(hc_norm_k, dim3(T, HCN_PARTS), 1024, 0, g.st, (const bf16 *)g.x, D, D, (const bf16 *)y.ffn_norm, 1e-20f, g.xn, D, g.xq, g.xs,
                   (const float *)g.hcp, (const float *)nullptr, (const float *)nullptr, g.fpre, g.fpost, g.fcomb);
            } else
                kl(hc_norm_k, dim3(T, HCN_PARTS), 1024, 0, g.st, (const bf16 *)g.x, D, D, (const bf16 *)y.ffn_norm, 1e-20f, g.xn, D, g.xq, g.xs,
                   (const float *)g.hcp, (const float *)y.hc_scale[1], (const float *)y.hc_base[1], g.fpre, g.fpost, g.fcomb);
        }
        moe(g, l, T);
    }
    for (int k = 0; k < 2; k++) { CK(cudaSetDevice(ph(k))); mix_join(G[k]); }
    tp_sync(1, n);
    for (int k = 0; k < 2; k++) {
        gpu_t & g = G[k];
        CK(cudaSetDevice(ph(k)));
        if (!hc_defer(l)) {
            kl(tp_sum_moe_k, nb(n, 256), 256, 0, g.st, tpart(k, 0, 1), tpart(k, 1, 1), tpart(k, 0, 2),
               tpart(k, 1, 2), n, g.mo);
            kl(hc_post_k, nb((long)T * D, 256), 256, 0, g.st, g.h, D, T, g.mo, g.fpost, g.fcomb);
        }
        if (!HC_DEFER || l == NL - 1) CK(cudaMemcpyAsync(g.pre_in, g.fpre, (size_t)T * 16, cudaMemcpyDeviceToDevice, g.st));
    }
}
// DSpark: the verification pass enqueued right after the draft, without the host in between: its tokens read from GPU 0's
// drafted block (tok_from_k, GPU 1 over NVLink), its engram ids made on the device (eng_ids_k from the tokens and the three
// before, PIN.h3); the host reads the drafts after the pass (over 100 prompts the same tokens and 8.010 -> 7.621 ms per
// step); --no-async-draft: the draft waited for and the pass's tokens / engram ids from the host. ASYNC_DRAFT: this pass
static bool USE_ASYNC_DRAFT = true;
static bool ASYNC_DRAFT = false;
static eng_par_t eng_par()
{
    eng_par_t P;
    memcpy(P.mult, EH.mult, sizeof P.mult); memcpy(P.prime, EH.prime, sizeof P.prime); memcpy(P.off, EH.off, sizeof P.off);
    P.pad = EH.pad;
    return P;
}
template <typename GR>
static void enqueue_tp(int T, int n, rows_t R0, rows_t R1, GR & grab)
{
    rows_t R[2] = {R0, R1};
    for (int k = 0; k < 2; k++) {
        gpu_t & g = G[k];
        CK(cudaSetDevice(ph(k)));
        if (ASYNC_DRAFT) {
            CK(cudaMemcpyAsync(g.h3, PIN.h3, 3 * 4, cudaMemcpyHostToDevice, g.st));
            kl(tok_from_k, 1, 32, 0, g.st, (const int *)G[0].dtok, T, g.tok);
        } else
            CK(cudaMemcpyAsync(g.tok, PIN.tok, T * 4, cudaMemcpyHostToDevice, g.st));
        kl(embed_k, nb((long)T * D, 256), 256, 0, g.st, g.embed, g.tok, T, D, g.h);
        kl(ident_pre_k, nb(T * 4, 256), 256, 0, g.st, g.pre_in, T);
    }
    for (int l = 0; l < NL; l++) {
        if (l == 1 || l == 14)
            for (int k = 0; k < 2; k++) {
                CK(cudaSetDevice(ph(k)));
                if (ASYNC_DRAFT)
                    kl(eng_ids_k, 1, 32, 0, G[k].st, (const int *)G[k].tok, (const int *)G[k].h3, (const int *)R[k].pos, T, (const int *)G[k].etm,
                       eng_par(), l == 1 ? 0 : 1, G[k].eids);
                else
                    CK(cudaMemcpyAsync(G[k].eids, PIN.eids[l == 1 ? 0 : 1], (size_t)T * ENG_COLS * 8, cudaMemcpyHostToDevice, G[k].st));
            }
        for (int k = 0; k < 2; k++) { CK(cudaSetDevice(ph(k))); teach(G[k], l, T); }
        layer_tp(l, T, R);
        if (l > 0 || true) { CK(cudaSetDevice(ph(0))); grab(G[0], l); }
    }
    // head: each GPU its half of the vocabulary for the last row of each sequence
    for (int k = 0; k < 2; k++) {
        gpu_t & g = G[k];
        CK(cudaSetDevice(ph(k)));
        kl(hc_pre_k, nb((long)T * D, 256), 256, 0, g.st, g.h, D, T, g.pre_in, g.x);
        rmsn(g, g.x, D, T, D, g.norm, g.xn, D);
        for (int i = 0; i < n; i++)
            CK(cudaMemcpyAsync(g.x + (size_t)i * D, g.xn + (size_t)PIN.lrow[i] * D, D * 2, cudaMemcpyDeviceToDevice, g.st));
        lin_b(g, g.x, D, n, D, g.head, g.vn, g.logits, nullptr, g.vn);
        kl(row_max_k, dim3(n, RM_PARTS), 1024, 0, g.st, (const float *)g.logits, g.vn, g.vlo, g.rpv, g.rpi);
        kl(row_max2_k, n, 32, 0, g.st, (const float *)g.rpv, (const int *)g.rpi, RM_PARTS, g.amv, g.ami);
        CK(cudaMemcpyAsync(PIN.amv[k], g.amv, (size_t)n * 4, cudaMemcpyDeviceToHost, g.st));
        CK(cudaMemcpyAsync(PIN.ami[k], g.ami, (size_t)n * 4, cudaMemcpyDeviceToHost, g.st));
        if (LG_FULL)
            CK(cudaMemcpy2DAsync(PIN.logits + g.vlo, (size_t)VOCAB * 4, g.logits, (size_t)g.vn * 4, (size_t)g.vn * 4, n,
                                 cudaMemcpyDeviceToHost, g.st));
    }
    CK(cudaSetDevice(ph(1)));
    CK(cudaEventRecord(EV10, G[1].st));
    CK(cudaSetDevice(ph(0)));
    CK(cudaStreamWaitEvent(G[0].st, EV10, 0));
}
//------------------------------------------------------------
// DSpark drafter (TP): main_x from the main model's hidden, its keys into each drafter layer's window, then the block of
// DB rows (the last token and DB - 1 noise tokens) through the drafter layers and the head; the markov head picks the
// block's tokens one after another (greedy). Rows of a call: main rows 0 .. M - 1 at dr[.. 128), block rows at dr[128 ..)
//------------------------------------------------------------
static void attention_draft(gpu_t & g, int l, int T, rows_t R)
{
    layer_t & y = lay(g, l);
    const float2 * rt = g.rope_base;
    lin_q(g, g.xq, g.xs, D, T, y.wqkv, 0, 0, g.qkv, nullptr, QL + HD);
    kl(qkv_post_k, dim3(T, QKV_PARTS), 1024, 0, g.st, (const bf16 *)g.qkv, QL + HD, QL, HD, (const bf16 *)y.q_norm, (const bf16 *)y.kv_norm, 1e-20f,
       (const int *)R.pos, rt, g.qr, g.xq, g.xs, g.kvp);
    const int nh = g.nh;
    lin_q(g, g.xq, g.xs, QL, T, y.wq_b, 0, 0, g.q, nullptr, nh * HD);
    if (USE_ATTN_MMA) {
        const int mc = USE_ATTN_SMALL ? 32 : 64, NCH = (128 + DB + mc - 1) / mc;
        kl(USE_ATTN_SMALL ? attn_mma_k<32> : attn_mma_k<64, 16>, dim3(NCH, T * (nh / (USE_ATTN_SMALL ? 32 : 16))), 256, USE_ATTN_SMALL ? attn_mma_smem<32>() : attn_mma_smem<64, 16>(), g.st, (const bf16 *)g.q, (const bf16 *)g.kvp, (const bf16 *)y.ring, R,
           (const bf16 *)nullptr, 0L, (const int *)nullptr, 0, 0, 1.f / sqrtf((float)HD), nh, NCH, g.apa, g.apm, g.aps, 1, rt);
        kl(attn_mcomb_k, T * (nh / 8), 256, 0, g.st, R, (const int *)nullptr, 0, 0, nh, NCH, mc, (const float *)g.apa, (const float *)g.apm,
           (const float *)g.aps, (const float *)y.sink, g.o, 1, rt, g.xq, g.xs);
    } else if (USE_ATTN_FUSE) {
        const int NCH = (128 + DB + AC - 1) / AC;
        kl(attn_fused_k, dim3(NCH, T * (nh / 8)), 256, (size_t)AC * 1024, g.st, (const bf16 *)g.q, (const bf16 *)g.kvp, (const bf16 *)y.ring, R,
           (const bf16 *)nullptr, 0L, (const int *)nullptr, 0, 0, 1.f / sqrtf((float)HD), nh, NCH, g.apa, g.apm, g.aps, g.acnt,
           (const float *)y.sink, g.o, 1, rt, g.xq, g.xs);
    } else {
        const int AN = 128 + DB, ch = 16, NCH = (AN + ch - 1) / ch;
        dim3 gr(NCH, T * (nh / 8));
        kl(attn_score_k, gr, 256, 0, g.st, g.q, g.kvp, y.ring, R, (const bf16 *)nullptr, 0L, (const int *)nullptr, 0, 0,
           1.f / sqrtf((float)HD), AN, ch, nh, g.asc, 1, rt);
        kl(attn_pv_k, gr, 256, 0, g.st, g.kvp, y.ring, R, (const bf16 *)nullptr, 0L, (const int *)nullptr, 0, 0, AN, ch, nh, g.asc,
           g.apa, g.apm, g.aps, 1);
        kl(attn_comb_k, T * (nh / 8), 256, 0, g.st, R, (const int *)nullptr, 0, 0, AN, ch, nh, g.apa, g.apm, g.aps, y.sink, g.o, 1, rt, g.xq, g.xs);
    }
    lin_q(g, g.xq, g.xs, nh * HD, T, y.wo_a, 0, OL, g.oa, nullptr, y.wo_a.N, NH * HD / OG);
    actq(g, g.oa, y.wo_a.N, T, y.wo_a.N);
    lin_q(g, g.xq, g.xs, y.wo_a.N, T, y.wo_b, 0, 0, nullptr, g.pat, D);
}
static void layer_tp_draft(int l, int T, const rows_t * R)
{
    long n = (long)T * D;
    for (int k = 0; k < 2; k++) {
        gpu_t & g = G[k];
        layer_t & y = lay(g, l);
        CK(cudaSetDevice(ph(k)));
        if (USE_HC_FUSE)
            kl(hc_site_norm_k, dim3(HC_NC, T), 512, 0, g.st, g.h, D, (const bf16 *)nullptr, (const float *)g.fpost, (const float *)g.fcomb,
           (const float *)g.pre_in, g.x, (const float *)y.hc_fn[0], g.hcp, 0, (const float *)nullptr, (const float *)nullptr,
           (const float *)nullptr, (const float *)nullptr, (bf16 *)nullptr, 0,
               (const bf16 *)y.attn_norm, 1e-20f, g.xn, g.xq, g.xs, (const float *)y.hc_scale[0], (const float *)y.hc_base[0], g.apre, g.apost, g.acomb, g.hcc);
        else {
            kl(hc_site_k, dim3(HC_NC, T), 512, 0, g.st, g.h, D, (const bf16 *)nullptr, (const float *)g.fpost, (const float *)g.fcomb,
           (const float *)g.pre_in, g.x, USE_FN_SIDE && USE_MIX_SIDE ? (const float *)nullptr : (const float *)y.hc_fn[0], g.hcp, 0, (const float *)nullptr, (const float *)nullptr,
           (const float *)nullptr, (const float *)nullptr, (bf16 *)nullptr, 0);
            if (USE_MIX_SIDE) {
                mix_side(g, T, y, 0, g.apre, g.apost, g.acomb, USE_FN_SIDE);
                kl(hc_norm_k, dim3(T, HCN_PARTS), 1024, 0, g.st, (const bf16 *)g.x, D, D, (const bf16 *)y.attn_norm, 1e-20f, g.xn, D, g.xq, g.xs,
                   (const float *)g.hcp, (const float *)nullptr, (const float *)nullptr, g.apre, g.apost, g.acomb);
            } else
                kl(hc_norm_k, dim3(T, HCN_PARTS), 1024, 0, g.st, (const bf16 *)g.x, D, D, (const bf16 *)y.attn_norm, 1e-20f, g.xn, D, g.xq, g.xs,
                   (const float *)g.hcp, (const float *)y.hc_scale[0], (const float *)y.hc_base[0], g.apre, g.apost, g.acomb);
        }
        attention_draft(g, l, T, R[k]);
    }
    for (int k = 0; k < 2; k++) { CK(cudaSetDevice(ph(k))); mix_join(G[k]); }
    tp_sync(0, n);
    for (int k = 0; k < 2; k++) {
        gpu_t & g = G[k];
        layer_t & y = lay(g, l);
        CK(cudaSetDevice(ph(k)));
        if (USE_HC_FUSE)
            kl(hc_site_norm_k, dim3(HC_NC, T), 512, 0, g.st, g.h, D, (const bf16 *)nullptr, (const float *)g.apost, (const float *)g.acomb,
           (const float *)g.apre, g.x, (const float *)y.hc_fn[1], g.hcp, 1, tpart(k, 0, 0), tpart(k, 1, 0),
           (const float *)nullptr, (const float *)nullptr, (bf16 *)nullptr, 0,
               (const bf16 *)y.ffn_norm, 1e-20f, g.xn, g.xq, g.xs, (const float *)y.hc_scale[1], (const float *)y.hc_base[1], g.fpre, g.fpost, g.fcomb, g.hcc);
        else {
            kl(hc_site_k, dim3(HC_NC, T), 512, 0, g.st, g.h, D, (const bf16 *)nullptr, (const float *)g.apost, (const float *)g.acomb,
           (const float *)g.apre, g.x, USE_FN_SIDE && USE_MIX_SIDE ? (const float *)nullptr : (const float *)y.hc_fn[1], g.hcp, 1, tpart(k, 0, 0), tpart(k, 1, 0),
           (const float *)nullptr, (const float *)nullptr, (bf16 *)nullptr, 0);
            if (USE_MIX_SIDE) {
                mix_side(g, T, y, 1, g.fpre, g.fpost, g.fcomb, USE_FN_SIDE);
                kl(hc_norm_k, dim3(T, HCN_PARTS), 1024, 0, g.st, (const bf16 *)g.x, D, D, (const bf16 *)y.ffn_norm, 1e-20f, g.xn, D, g.xq, g.xs,
                   (const float *)g.hcp, (const float *)nullptr, (const float *)nullptr, g.fpre, g.fpost, g.fcomb);
            } else
                kl(hc_norm_k, dim3(T, HCN_PARTS), 1024, 0, g.st, (const bf16 *)g.x, D, D, (const bf16 *)y.ffn_norm, 1e-20f, g.xn, D, g.xq, g.xs,
                   (const float *)g.hcp, (const float *)y.hc_scale[1], (const float *)y.hc_base[1], g.fpre, g.fpost, g.fcomb);
        }
        moe(g, l, T);
    }
    for (int k = 0; k < 2; k++) { CK(cudaSetDevice(ph(k))); mix_join(G[k]); }
    tp_sync(1, n);
    for (int k = 0; k < 2; k++) {
        gpu_t & g = G[k];
        CK(cudaSetDevice(ph(k)));
        kl(tp_sum_moe_k, nb(n, 256), 256, 0, g.st, tpart(k, 0, 1), tpart(k, 1, 1), tpart(k, 0, 2),
           tpart(k, 1, 2), n, g.mo);
        kl(hc_post_k, nb((long)T * D, 256), 256, 0, g.st, g.h, D, T, g.mo, g.fpost, g.fcomb);
        CK(cudaMemcpyAsync(g.pre_in, g.fpre, (size_t)T * 16, cudaMemcpyDeviceToDevice, g.st));
    }
}
// the device work of a draft call: M main rows (their hidden at rows r0 .. of g.mh), the block; tokens out in PIN.dtok[DB + 1 ..)
static void enqueue_draft(int M, int r0)
{
    CK(cudaSetDevice(ph(0)));
    CK(cudaEventRecord(EV01, G[0].st));
    CK(cudaSetDevice(ph(1)));
    CK(cudaStreamWaitEvent(G[1].st, EV01, 0));
    rows_t Rm[2], Rb[2];
    for (int k = 0; k < 2; k++) {
        gpu_t & g = G[k];
        CK(cudaSetDevice(ph(k)));
        CK(cudaMemcpyAsync(g.dr, PIN.dr, 136 * 4 * 4, cudaMemcpyHostToDevice, g.st));
        CK(cudaMemcpyAsync(g.dtok, PIN.dtok, (DB + 1) * 4, cudaMemcpyHostToDevice, g.st));
        Rm[k] = rows_t{g.dr, g.dr + 136, g.dr + 272, g.dr + 408};
        Rb[k] = rows_t{g.dr + 128, g.dr + 136 + 128, g.dr + 272 + 128, g.dr + 408 + 128};
        // main_x = main_norm(main_proj(mean hidden of DS_TGT)), then its keys into each drafter layer's window
        actq(g, g.mh + (size_t)r0 * 3 * D, 3 * D, M, 3 * D);
        lin_q(g, g.xq, g.xs, 3 * D, M, g.main_proj, 0, 0, g.x, nullptr, D);
        rmsn(g, g.x, D, M, D, g.main_norm, g.mx, D);
        for (int j = 0; j < NDL; j++) {
            layer_t & y = lay(g, NL + j);
            actq(g, g.mx, D, M, D);
            lin_q(g, g.xq, g.xs, D, M, y.wqkv, 0, 0, g.qkv, nullptr, QL + HD);
            kl(qkv_post_k, dim3(M, QKV_PARTS), 1024, 0, g.st, (const bf16 *)g.qkv, QL + HD, QL, HD, (const bf16 *)nullptr, (const bf16 *)y.kv_norm,
               1e-20f, (const int *)Rm[k].pos, (const float2 *)g.rope_base, g.qr, g.xq, g.xs, g.kvp);
            kl(ring_put_k, M, 64, 0, g.st, (const bf16 *)g.kvp, y.ring, Rm[k], M, 128);
        }
        kl(embed_k, nb((long)DB * D, 256), 256, 0, g.st, (const bf16 *)g.embed, (const int *)g.dtok, DB, D, g.h);
        kl(ident_pre_k, nb(DB * 4, 256), 256, 0, g.st, g.pre_in, DB);
    }
    for (int j = 0; j < NDL; j++) layer_tp_draft(NL + j, DB, Rb);
    // head: each GPU its half of the vocabulary for the DB rows, GPU 1's half to GPU 0
    for (int k = 0; k < 2; k++) {
        gpu_t & g = G[k];
        CK(cudaSetDevice(ph(k)));
        kl(hc_pre_k, nb((long)DB * D, 256), 256, 0, g.st, (const bf16 *)g.h, D, DB, (const float *)g.pre_in, g.x);
        rmsn(g, g.x, D, DB, D, g.dnorm, g.xn, D);
        lin_b(g, g.xn, D, DB, D, g.head, g.vn, g.logits, nullptr, g.vn);
    }
    CK(cudaSetDevice(ph(1)));
    CK(cudaEventRecord(EV10, G[1].st));
    CK(cudaSetDevice(ph(0)));
    gpu_t & g0 = G[0];
    CK(cudaStreamWaitEvent(g0.st, EV10, 0));
    for (int k = 0; k < 2; k++)
        CK(cudaMemcpy2DAsync(g0.dlog + G[k].vlo, (size_t)VOCAB * 4, G[k].logits, (size_t)G[k].vn * 4, (size_t)G[k].vn * 4, DB,
                             cudaMemcpyDefault, g0.st));
    // the markov head: token i's embedding -> a bias over the vocabulary for row i; token i + 1 = argmax(row i + bias)
    for (int i = 0; i < DB; i++) {
        kl(row_gather_k, 1, 256, 0, g0.st, (const bf16 *)g0.mk_emb, 256, (const int *)g0.dtok, i, g0.mrow);
        lin_b(g0, g0.mrow, 256, 1, 256, g0.mk_head, VOCAB, g0.mbias, nullptr, VOCAB);
        kl(argmax_bias_k, AM_PARTS, 256, 0, g0.st, (const float *)g0.dlog, (const float *)g0.mbias, VOCAB, g0.rpv, g0.rpi, i);
        kl(argmax_join_k, 1, 32, 0, g0.st, (const float *)g0.rpv, (const int *)g0.rpi, AM_PARTS, g0.dtok, i);
    }
    CK(cudaMemcpyAsync(PIN.dtok + DB + 1, g0.dtok, (DB + 1) * 4, cudaMemcpyDeviceToHost, g0.st));
}
static std::vector<std::pair<int, cudaGraphExec_t>> DGRAPHS;
// a draft call: main rows at positions p0 .. p0 + M - 1 (hidden rows r0 .. of the last pass), the block at p0 + M ..
// starting with token tok; returns the DB drafted tokens (positions p0 + M + 1 ..)
static std::vector<int> draft(int slot, int p0, int M, int r0, int tok, bool wait = true)
{
    int * dr = PIN.dr;
    // up to DB + 1 main rows go as DB + 1 rows (one graph): the extra rows at a position far back, so their keys are not
    // written (ring_put_k) or rotated (rope_k)
    int Mp = M <= DB + 1 ? DB + 1 : M;
    for (int i = 0; i < Mp && i < 128; i++) {
        dr[i] = slot; dr[136 + i] = i < M ? p0 + i : -100000; dr[272 + i] = 0; dr[408 + i] = M - 1;
    }
    for (int i = 0; i < DB; i++) { dr[128 + i] = slot; dr[136 + 128 + i] = p0 + M + i; dr[272 + 128 + i] = 0; dr[408 + 128 + i] = DB - 1; }
    PIN.dtok[0] = tok;
    for (int i = 1; i <= DB; i++) PIN.dtok[i] = DS_NOISE;
    HC_DEFER = false;
    CK(cudaSetDevice(ph(0)));
    M = Mp;
    if (USE_GRAPH && M == DB + 1) {
        cudaGraphExec_t ex = nullptr;
        int key = M * 1000 + r0;
        for (auto & x : DGRAPHS) if (x.first == key) ex = x.second;
        if (!ex) {
            cudaGraph_t gr;
            CK(cudaStreamBeginCapture(G[0].st, cudaStreamCaptureModeThreadLocal));
            enqueue_draft(M, r0);
            CK(cudaSetDevice(ph(0)));
            CK(cudaStreamEndCapture(G[0].st, &gr));
            CK(cudaGraphInstantiate(&ex, gr, 0));
            CK(cudaGraphDestroy(gr));
            DGRAPHS.push_back({key, ex});
        }
        CK(cudaGraphLaunch(ex, G[0].st));
    } else {
        enqueue_draft(M, r0);
    }
    CK(cudaSetDevice(ph(0)));
    if (!wait) return {};
    CK(cudaStreamSynchronize(G[0].st));
    return std::vector<int>(PIN.dtok + DB + 2, PIN.dtok + DB + 2 + DB);
}
// --two-batch-overlap (decode passes with --expert-cpu): the pass's rows in two halves, A on G[0]
// (rows 0 .. TA - 1) and B on GB (the rest), each with its own buffers, stream and CPU job board, layer by layer in turn:
// while the CPU computes one half's missed experts the GPU runs the other half's attention and dense linears. Both halves'
// h / pre_in end in G[1]'s (the head's) rows
static bool USE_TBO = false, TBO_PASS = false;
static gpu_t GB;
static cudaEvent_t EVTF, EVTJ;
static void enqueue_halves(int T)
{
    gpu_t & a = G[0], & b = GB, & g1 = G[1];
    const int TA = (T + 1) / 2, TB = T - TA;
    a.r0 = 0, a.tn = TA, b.r0 = TA, b.tn = TB, b.tbo = 2;
    // engram rows of both layers for all rows first (both halves read them)
    for (int li = 0; li < 2; li++) {
        CK(cudaMemcpyAsync(TIER.etab_d[li], TIER.etab_h[li], (size_t)T * ENG_COLS * 256, cudaMemcpyHostToDevice, a.st));
        CK(cudaMemcpyAsync(TIER.esc_d[li], TIER.esc_h[li], (size_t)T * ENG_COLS * 8, cudaMemcpyHostToDevice, a.st));
    }
    CK(cudaEventRecord(EVTF, a.st));
    CK(cudaStreamWaitEvent(b.st, EVTF, 0));
    CK(cudaMemcpyAsync(b.rslot, PIN.bslot, TB * 4, cudaMemcpyHostToDevice, b.st));
    CK(cudaMemcpyAsync(b.rpos, PIN.bpos, TB * 4, cudaMemcpyHostToDevice, b.st));
    CK(cudaMemcpyAsync(b.rfirst, PIN.bfirst, TB * 4, cudaMemcpyHostToDevice, b.st));
    CK(cudaMemcpyAsync(b.rlast, PIN.blast, TB * 4, cudaMemcpyHostToDevice, b.st));
    CK(cudaMemcpyAsync(b.tok, PIN.btok, TB * 4, cudaMemcpyHostToDevice, b.st));
    CK(cudaMemcpyAsync(a.tok, PIN.tok, TA * 4, cudaMemcpyHostToDevice, a.st));
    for (gpu_t * g : {&a, &b}) {
        kl(embed_k, nb((long)g->tn * D, 256), 256, 0, g->st, g->embed, g->tok, g->tn, D, g->h);
        kl(ident_pre_k, nb(g->tn * 4, 256), 256, 0, g->st, g->pre_in, g->tn);
    }
    rows_t RA{a.rslot, a.rpos, a.rfirst, a.rlast}, RB{b.rslot, b.rpos, b.rfirst, b.rlast};
    for (int l = 0; l < NL; l++) {
        layer_fwd(a, l, TA, RA);
        layer_fwd(b, l, TB, RB);
    }
    CK(cudaMemcpyAsync(g1.h, a.h, (size_t)TA * 4 * D * 2, cudaMemcpyDefault, a.st));
    CK(cudaMemcpyAsync(g1.pre_in, a.pre_in, (size_t)TA * 16, cudaMemcpyDefault, a.st));
    CK(cudaMemcpyAsync(g1.h + (size_t)TA * 4 * D, b.h, (size_t)TB * 4 * D * 2, cudaMemcpyDefault, b.st));
    CK(cudaMemcpyAsync(g1.pre_in + (size_t)TA * 4, b.pre_in, (size_t)TB * 16, cudaMemcpyDefault, b.st));
    CK(cudaEventRecord(EVTJ, b.st));
    CK(cudaStreamWaitEvent(a.st, EVTJ, 0));
}
static void enqueue(int T, int n, std::vector<float> * hid)
{
    HC_DEFER = hid == nullptr && TEACH_H.empty();
    // GPU 1's stream starts after GPU 0's (joins it in a capture)
    CK(cudaSetDevice(ph(0)));
    CK(cudaEventRecord(EV01, G[0].st));
    CK(cudaSetDevice(ph(1)));
    CK(cudaStreamWaitEvent(G[1].st, EV01, 0));
    for (int k = 0; k < 2; k++) {
        gpu_t & g = G[k];
        CK(cudaSetDevice(ph(g.dev)));
        CK(cudaMemcpyAsync(g.rslot, PIN.slot, T * 4, cudaMemcpyHostToDevice, g.st));
        CK(cudaMemcpyAsync(g.rpos, PIN.pos, T * 4, cudaMemcpyHostToDevice, g.st));
        CK(cudaMemcpyAsync(g.rfirst, PIN.first, T * 4, cudaMemcpyHostToDevice, g.st));
        CK(cudaMemcpyAsync(g.rlast, PIN.last, T * 4, cudaMemcpyHostToDevice, g.st));
        CK(cudaMemcpyAsync(g.lrow, PIN.lrow, n * 4, cudaMemcpyHostToDevice, g.st));
    }
    rows_t R0{G[0].rslot, G[0].rpos, G[0].rfirst, G[0].rlast}, R1{G[1].rslot, G[1].rpos, G[1].rfirst, G[1].rlast};
    std::vector<bf16> hb;
    if (hid) { hid->assign((size_t)NL * T * 4 * D, 0.f); hb.resize((size_t)T * 4 * D); HIDP.assign((size_t)NL * T * 4, 0.f); }
    auto grab = [&](gpu_t & g, int l) {
        if (!hid) return;
        CK(cudaMemcpyAsync(hb.data(), g.h, hb.size() * 2, cudaMemcpyDeviceToHost, g.st));
        CK(cudaMemcpyAsync(HIDP.data() + (size_t)l * T * 4, g.pre_in, (size_t)T * 16, cudaMemcpyDeviceToHost, g.st));
        CK(cudaStreamSynchronize(g.st));
        for (size_t i = 0; i < hb.size(); i++) (*hid)[(size_t)l * hb.size() + i] = __bfloat162float(hb[i]);
    };
    gpu_t & g0 = G[0];
    gpu_t & g1 = G[1];
    if (TP) {
        enqueue_tp(T, n, R0, R1, grab);
        return;
    }
    CK(cudaSetDevice(ph(0)));
    G[0].tbo = TBO_PASS ? 1 : 0;
    if (TBO_PASS) enqueue_halves(T);
    else {
        CK(cudaMemcpyAsync(g0.tok, PIN.tok, T * 4, cudaMemcpyHostToDevice, g0.st));
        kl(embed_k, nb((long)T * D, 256), 256, 0, g0.st, g0.embed, g0.tok, T, D, g0.h);
        kl(ident_pre_k, nb(T * 4, 256), 256, 0, g0.st, g0.pre_in, T);
        for (int l = 0; l < SPLIT; l++) {
            if (l == 1 || l == 14) {
                int li = l == 1 ? 0 : 1;
                if (STORE) {
                    CK(cudaMemcpyAsync(TIER.etab_d[li], TIER.etab_h[li], (size_t)T * ENG_COLS * 256, cudaMemcpyHostToDevice, g0.st));
                    CK(cudaMemcpyAsync(TIER.esc_d[li], TIER.esc_h[li], (size_t)T * ENG_COLS * 8, cudaMemcpyHostToDevice, g0.st));
                } else CK(cudaMemcpyAsync(g0.eids, PIN.eids[li], (size_t)T * ENG_COLS * 8, cudaMemcpyHostToDevice, g0.st));
            }
            teach(g0, l, T);
            layer_fwd(g0, l, T, R0);
            grab(g0, l);
        }
        // GPU 0 -> GPU 1 over peer access (unified addresses; a peer copy call cannot be captured in a graph)
        CK(cudaMemcpyAsync(g1.h, g0.h, (size_t)T * 4 * D * 2, cudaMemcpyDefault, g0.st));
        CK(cudaMemcpyAsync(g1.pre_in, g0.pre_in, (size_t)T * 16, cudaMemcpyDefault, g0.st));
    }
    CK(cudaEventRecord(EV01, g0.st));
    CK(cudaSetDevice(ph(1)));
    CK(cudaStreamWaitEvent(g1.st, EV01, 0));
    for (int l = SPLIT; l < NL; l++) {
        teach(g1, l, T);
        layer_fwd(g1, l, T, R1);
        grab(g1, l);
    }
    // head on the last row of each sequence
    kl(hc_pre_k, nb((long)T * D, 256), 256, 0, g1.st, g1.h, D, T, g1.pre_in, g1.x);
    rmsn(g1, g1.x, D, T, D, g1.norm, g1.xn, D);
    // gather the last rows into a compact block
    for (int i = 0; i < n; i++)
        CK(cudaMemcpyAsync(g1.x + (size_t)i * D, g1.xn + (size_t)PIN.lrow[i] * D, D * 2, cudaMemcpyDeviceToDevice, g1.st));
    lin_b(g1, g1.x, D, n, D, g1.head, VOCAB, g1.logits, nullptr, VOCAB);
    kl(row_max_k, dim3(n, RM_PARTS), 1024, 0, g1.st, (const float *)g1.logits, VOCAB, 0, g1.rpv, g1.rpi);
    kl(row_max2_k, n, 32, 0, g1.st, (const float *)g1.rpv, (const int *)g1.rpi, RM_PARTS, g1.amv, g1.ami);
    CK(cudaMemcpyAsync(PIN.amv[1], g1.amv, (size_t)n * 4, cudaMemcpyDeviceToHost, g1.st));
    CK(cudaMemcpyAsync(PIN.ami[1], g1.ami, (size_t)n * 4, cudaMemcpyDeviceToHost, g1.st));
    if (LG_FULL) CK(cudaMemcpyAsync(PIN.logits, g1.logits, (size_t)n * VOCAB * 4, cudaMemcpyDeviceToHost, g1.st));
    CK(cudaEventRecord(EV10, g1.st));
    CK(cudaSetDevice(ph(0)));
    CK(cudaStreamWaitEvent(g0.st, EV10, 0));   // ends on GPU 0's stream (joins the capture)
}
// one pass over the rows; logits of each sequence's last row into lg (host, [nseq][VOCAB]) when lg is given;
// hid (host) receives every layer's h of every row ([NL][T][4][D] fp32) when given
// am (without lg): only each row's argmax comes back (row_max_k on each GPU's vocabulary part, the first index of the
// largest value as argmax())
static double FW_T[4];   // timing: forward's host time before the launch, the launch, the sync, after; passes
static long FW_N = 0;
static std::vector<std::array<double, 5>> FW_REC;   // per pass: before, launch, sync, after, time since the previous pass ended
static double FW_LAST = 0;
static std::vector<int> FW_ROWS;   // engine report: rows of each pass (FW_REC's)
static std::vector<double> FW_ENG; // and its engram gather time
static void forward(const pass_t & ps, std::vector<float> * lg, std::vector<float> * hid, std::vector<int> * am = nullptr)
{
    const double f0 = now_s();
    double f1 = 0, f2 = 0, f3 = 0;
    int T = ps.T, n = 0;
    LG_FULL = lg != nullptr || am == nullptr;
    if (!PIN.slot) {
        pin_alloc();
        for (int k = 0; k < 2; k++) { CK(cudaSetDevice(ph(k))); CK(cudaEventCreateWithFlags(k ? &EV10 : &EV01, cudaEventDisableTiming)); }
    }
    bool decode = true;
    for (int t = 0; t < T; t++) {
        PIN.slot[t] = ps.slot[t]; PIN.pos[t] = ps.pos[t]; PIN.first[t] = ps.first[t]; PIN.last[t] = ps.last[t];
        PIN.tok[t] = ps.tok[t];
        if (ps.last[t] == t || ps.all) PIN.lrow[n++] = t;
        decode &= ps.last[t] == t;
    }
    for (int li = 0; li < 2; li++) memcpy(PIN.eids[li], ps.eids[li].data(), (size_t)T * ENG_COLS * 8);
    const int TA = (T + 1) / 2;
    TBO_PASS = USE_TBO && decode && T >= 2 && TA * TOPE <= CX_DEC_MAX && TA <= CX_DEC_TMAX && !hid && TEACH_H.empty();
    if (TBO_PASS)
        for (int t = TA; t < T; t++) {
            const int k = t - TA;
            PIN.bslot[k] = ps.slot[t], PIN.bpos[k] = ps.pos[t], PIN.bfirst[k] = ps.first[t] - TA, PIN.blast[k] = ps.last[t] - TA, PIN.btok[k] = ps.tok[t];
        }
    double eng_t = 0;
    if (STORE && !TP) {   // 1 GPU: the engram rows gathered by the host from the tiers (two GPUs: tables in mapped host memory)
        const double te = now_s();
        for (int li = 0; li < 2; li++) tier_engram(li, PIN.eids[li], T);
        eng_t = now_s() - te;
        ENG_T += eng_t, ENG_N++;
    }
    if (ASYNC_DRAFT && !G[0].etm)
        for (int k = 0; k < 2; k++) {
            CK(cudaSetDevice(ph(k)));
            CK(cudaMalloc(&G[k].etm, EH.tmap.size() * 4));
            CK(cudaMemcpy(G[k].etm, EH.tmap.data(), EH.tmap.size() * 4, cudaMemcpyHostToDevice));
            CK(cudaMalloc(&G[k].h3, 4 * 4));
        }
    PASS_END = 0;
    int key = T * 8 + (ps.all ? 1 : 0) + (LG_FULL ? 2 : 0) + (TBO_PASS ? 4 : 0) + (ASYNC_DRAFT ? 100000 : 0);   // graphs: decode / verification passes, with or without logits
    if (USE_GRAPH && (decode || (ps.all && ps.first[T - 1] == 0)) && !hid && TEACH_H.empty()) {
        cudaGraphExec_t ex = nullptr;
        for (auto & x : GRAPHS) if (x.first == key) ex = x.second;
        CK(cudaSetDevice(ph(0)));
        if (!ex) {
            cudaGraph_t gr;
            CK(cudaStreamBeginCapture(G[0].st, cudaStreamCaptureModeThreadLocal));
            enqueue(T, n, nullptr);
            CK(cudaSetDevice(ph(0)));
            CK(cudaStreamEndCapture(G[0].st, &gr));
            CK(cudaGraphInstantiate(&ex, gr, 0));
            CK(cudaGraphDestroy(gr));
            GRAPHS.push_back({key, ex});
        }
        f1 = now_s();
        CK(cudaGraphLaunch(ex, G[0].st));
    } else {
        f1 = now_s();
        PASS_SLOT = ps.slot[0];
        for (int t = 0; t < T; t++) {
            PASS_END = std::max(PASS_END, ps.pos[t] + 1);
            if (ps.slot[t] != PASS_SLOT) PASS_SLOT = -1;
        }
        enqueue(T, n, hid);
        PASS_END = 0, PASS_SLOT = -1;
    }
    f2 = now_s();
    CK(cudaSetDevice(ph(0)));
    CK(cudaStreamSynchronize(G[0].st));
    f3 = now_s();
    if (lg) lg->assign(PIN.logits, PIN.logits + (size_t)n * VOCAB);
    if (am) {
        am->resize(n);
        for (int i = 0; i < n; i++) {
            if (TP) (*am)[i] = PIN.amv[1][i] > PIN.amv[0][i] ? PIN.ami[1][i] : PIN.ami[0][i];   // GPU 0 holds the lower indices
            else (*am)[i] = PIN.ami[1][i];
        }
    }
    const double f4 = now_s();
    FW_T[0] += f1 - f0, FW_T[1] += f2 - f1, FW_T[2] += f3 - f2, FW_T[3] += f4 - f3, FW_N++;
    FW_REC.push_back({f1 - f0, f2 - f1, f3 - f2, f4 - f3, FW_LAST ? f0 - FW_LAST : 0.});
    FW_ROWS.push_back(T), FW_ENG.push_back(eng_t);
    FW_LAST = f4;
}

// argmax of each sequence's logits on the GPU would be faster; the first version reads them back
static int argmax(const float * l)
{
    int b = 0;
    for (int i = 1; i < VOCAB; i++)
        if (l[i] > l[b]) b = i;
    return b;
}

// a pass of `rows` for sequences (slot, tokens from position p0)
static pass_t make_pass(const std::vector<std::pair<int, int>> & seqs /* slot, n new tokens */)
{
    pass_t ps;
    ps.T = 0;
    for (auto & s : seqs) {
        int slot = s.first, n = s.second;
        auto & h = HIST[slot];
        int p0 = (int)h.size() - n, f = ps.T;
        for (int i = 0; i < n; i++) {
            ps.slot.push_back(slot);
            ps.pos.push_back(p0 + i);
            ps.first.push_back(f);
            ps.last.push_back(f + n - 1);
            ps.tok.push_back(h[p0 + i]);
            for (int li = 0; li < 2; li++) {
                long long id[24];
                EH.ids(h, p0 + i, li, id);
                ps.eids[li].insert(ps.eids[li].end(), id, id + 24);
            }
        }
        ps.T += n;
    }
    return ps;
}

//------------------------------------------------------------
// qml_exec entry points
//------------------------------------------------------------
static bool OPENED = false;
// with CPU workers: the CPU cx_start keeps for the CUDA host thread (its caller's, the first of the set). In the engine the
// thread that calls deepseek41_forward is not the one that opened the model, so forward puts itself there (as the standalone program's main
// thread is: unpinned, it shared a CPU with a spinning worker and the GPU waited for the next launch), and the opening thread
// (the server's) is moved off the workers' CPUs
static int HOST_CPU = -1;
// the "<think>" token (tokenizer.json's added tokens): a prompt that ends with it opens a reasoning block, whose answer the
// chat template writes again without it in history (drop_thinking); only such a prompt's last row runs apart (keep_start)
static int THINK_ID = -1;

//Func : think_id_of
//  in: dir — the model folder
// out: the id of the added token "<think>", or -1
static int think_id_of(const std::string & dir)
{
    FILE * f = fopen((dir + "/tokenizer.json").c_str(), "rb");
    if (!f) return -1;
    std::string t;
    char b[1 << 16];
    for (size_t n; (n = fread(b, 1, sizeof b, f)) > 0;) t.append(b, n);
    fclose(f);
    // the added token's object: {"id": N, "content": "<think>", ...} (spaces as the file has them)
    const size_t at = t.find("\"<think>\"");
    const size_t id = at == std::string::npos ? std::string::npos : t.rfind("\"id\"", at);
    if (id == std::string::npos) return -1;
    const char * c = t.c_str() + id + 4;
    while (*c == ' ' || *c == ':') c++;
    return atoi(c);
}

//------------------------------------------------------------
// a slot's state for the engine's session store (qml_exec state functions): every per-slot buffer the passes read
// again — each layer's window ring, the kv source layers' compressed KV, indexer keys and compressor partials — and the
// slot's token history (the engram n-grams), in one fixed-size block
//------------------------------------------------------------
struct state_part_t { void * base; size_t bytes; };   // the slot's piece is base + slot * bytes

//Func : state_parts
//  in: none
// out: the per-slot device pieces of the state, in block order
static std::vector<state_part_t> state_parts()
{
    std::vector<state_part_t> v;
    for (int k = 0; k < (TP ? 2 : 1); k++)   // two GPUs: each keeps its own copy of the (one-head) KV state
    for (int l = 0; l < NL; l++) {
        const layer_t & y = TP ? LT[k][l] : L[l];
        v.push_back({y.ring, (size_t)RING * 512 * 2});
        if (y.ccache) {
            v.push_back({y.ccache, (size_t)y.cslot * 2});
            v.push_back({y.ikc, (size_t)y.kslot * 2});
            v.push_back({y.st_kv, (size_t)8 * 512 * 4});
            v.push_back({y.st_sc, (size_t)8 * 512 * 4});
        }
    }
    return v;
}

//Func : deepseek41_state_bytes
// out: bytes of one slot's state (the device pieces, then the history's length and its tokens up to the context)
size_t deepseek41_state_bytes()
{
    if (!OPENED) return 0;
    size_t n = 0;
    for (const state_part_t & q : state_parts()) n += q.bytes;
    return n + 8 + (size_t)C.maxctx * 4;
}

// the state where each slot's last prompt ended but one row (a copy of every piece on the device): where the answer starts,
// so the engine can go back there and write the answer again in its history form (the reasoning dropped, as the chat
// template's drop_thinking), or store the session up to there
// DSpark in the engine (deepseek41_spec_step): SPEC_LO[slot] the lowest position a later pass may continue at (the rows
// of kept drafts past a closing token are taken back; -1: none); DRF / DRF_TOK the drafts made at a prompt's end for the
// argmax of its last row (used when the engine's first step brings that token without drafts)
static std::vector<int> SPEC_LO, DRF_TOK;
static long SPEC_N = 0, SPEC_KEPT = 0;   // DSpark steps and drafts kept (deepseek41_close reports them)
static std::vector<std::vector<int>> DRF;
// the draft a DSpark step enqueued without waiting for it (deepseek41_spec_step): the slot, the token its block starts with
// and the position that token goes to; SPEC_PEND_SLOT -1: none. The next step of that slot with that token at that position
// enqueues its verification pass behind the draft (ASYNC_DRAFT); every other entry point waits for it first (spec_settle)
static int SPEC_PEND_SLOT = -1, SPEC_PEND_TOK = -1, SPEC_PEND_POS = -1;

//Func : spec_settle
//waits for the draft enqueued and not read yet; its tokens become the slot's kept drafts (DRF / DRF_TOK)
//  in: none
// out: none
static void spec_settle()
{
    if (SPEC_PEND_SLOT < 0) return;
    CK(cudaSetDevice(ph(0)));
    CK(cudaStreamSynchronize(G[0].st));
    DRF[SPEC_PEND_SLOT].assign(PIN.dtok + DB + 2, PIN.dtok + DB + 2 + DB);
    DRF_TOK[SPEC_PEND_SLOT] = SPEC_PEND_TOK;
    SPEC_PEND_SLOT = -1;
}

static std::vector<void *> SNAP;      // per piece of state_parts(), [slots][piece bytes]
static std::vector<int> SNAP_POS;     // per slot: the position the copy stands at (-1: none)

//Func : save_block
//a state block from the live pieces or their copies
//  in: slot; from — state_parts() bases or SNAP; n — history tokens; dst (out)
// out: none
static void save_block(int slot, const std::vector<void *> & from, int64_t n, uint8_t * o)
{
    CK(cudaSetDevice(ph(0)));
    CK(cudaDeviceSynchronize());
    const std::vector<state_part_t> parts = state_parts();
    for (size_t k = 0; k < parts.size(); k++) {
        CK(cudaMemcpy(o, (const uint8_t *)from[k] + (size_t)slot * parts[k].bytes, parts[k].bytes, cudaMemcpyDeviceToHost));
        o += parts[k].bytes;
    }
    memcpy(o, &n, 8);
    memset(o + 8, 0, (size_t)C.maxctx * 4);
    memcpy(o + 8, HIST[slot].data(), (size_t)n * 4);
}

//Func : snap_keep
//copies the slot's pieces where it stands (after the passes so far)
//  in: slot
// out: none
static void snap_keep(int slot)
{
    CK(cudaSetDevice(ph(0)));
    CK(cudaDeviceSynchronize());
    const std::vector<state_part_t> parts = state_parts();
    for (size_t k = 0; k < parts.size(); k++)
        CK(cudaMemcpy((uint8_t *)SNAP[k] + (size_t)slot * parts[k].bytes, (const uint8_t *)parts[k].base + (size_t)slot * parts[k].bytes, parts[k].bytes,
                      cudaMemcpyDeviceToDevice));
    SNAP_POS[slot] = (int)HIST[slot].size();
}

//Func : deepseek41_state_save
//the slot's state into dst: where it stands, or where its last prompt ended but one row (deepseek41_turn_start)
//  in: slot; pos — one of the two; dst (out), bytes — deepseek41_state_bytes()
// out: pos, or -1
int deepseek41_state_save(int slot, int pos, void * dst, size_t bytes)
{
    if (!OPENED || slot < 0 || slot >= C.slots || bytes != deepseek41_state_bytes()) return -1;
    spec_settle();
    if (pos == (int)HIST[slot].size()) {
        std::vector<void *> live;
        for (const state_part_t & q : state_parts()) live.push_back(q.base);
        save_block(slot, live, pos, (uint8_t *)dst);
        return pos;
    }
    if (pos >= 0 && pos == SNAP_POS[slot]) {
        save_block(slot, SNAP, pos, (uint8_t *)dst);
        return pos;
    }
    return -1;
}

//Func : deepseek41_turn_start
//  in: slot
// out: where its last prompt ended but one row, if its state there is kept (-1: none)
int deepseek41_turn_start(int slot)
{
    return OPENED && slot >= 0 && slot < C.slots ? SNAP_POS[slot] : -1;
}

//Func : deepseek41_rewind
//takes the slot back to deepseek41_turn_start (the kept copy into the live pieces, the history cut there)
//  in: slot
// out: the position, or -1
int deepseek41_rewind(int slot)
{
    if (!OPENED || slot < 0 || slot >= C.slots || SNAP_POS[slot] < 0) return -1;
    spec_settle();
    CK(cudaSetDevice(ph(0)));
    CK(cudaDeviceSynchronize());
    const std::vector<state_part_t> parts = state_parts();
    for (size_t k = 0; k < parts.size(); k++)
        CK(cudaMemcpy((uint8_t *)parts[k].base + (size_t)slot * parts[k].bytes, (const uint8_t *)SNAP[k] + (size_t)slot * parts[k].bytes, parts[k].bytes,
                      cudaMemcpyDeviceToDevice));
    HIST[slot].resize((size_t)SNAP_POS[slot]);
    if (DSPARK && !SPEC_LO.empty()) SPEC_LO[slot] = -1, DRF[slot].clear();
    return SNAP_POS[slot];
}

//Func : deepseek41_state_load
//a state block (deepseek41_state_save's) into the slot
//  in: slot; src, bytes
// out: the position it stands at, or -1 (a block of another size or history)
int deepseek41_state_load(int slot, const void * src, size_t bytes)
{
    if (!OPENED || slot < 0 || slot >= C.slots || bytes != deepseek41_state_bytes()) return -1;
    spec_settle();
    const uint8_t * i = (const uint8_t *)src;
    size_t at = 0;
    const std::vector<state_part_t> parts = state_parts();
    for (const state_part_t & q : parts) at += q.bytes;
    int64_t n = 0;
    memcpy(&n, i + at, 8);
    if (n < 0 || n > C.maxctx) return -1;
    CK(cudaSetDevice(ph(0)));
    CK(cudaDeviceSynchronize());
    for (const state_part_t & q : parts) {
        CK(cudaMemcpy((uint8_t *)q.base + (size_t)slot * q.bytes, i, q.bytes, cudaMemcpyHostToDevice));
        i += q.bytes;
    }
    HIST[slot].assign((const int *)(i + 8), (const int *)(i + 8) + n);
    SNAP_POS[slot] = -1;
    if (DSPARK && !SPEC_LO.empty()) SPEC_LO[slot] = -1, DRF[slot].clear();
    return (int)n;
}

//Func : deepseek41_state_copy
//one slot's state into another (a request's forks)
//  in: src, dst — slots
// out: 0, or -1
int deepseek41_state_copy(int src, int dst)
{
    if (!OPENED || src < 0 || dst < 0 || src >= C.slots || dst >= C.slots) return -1;
    if (src == dst) return 0;
    spec_settle();
    CK(cudaSetDevice(ph(0)));
    CK(cudaDeviceSynchronize());
    for (const state_part_t & q : state_parts())
        CK(cudaMemcpy((uint8_t *)q.base + (size_t)dst * q.bytes, (const uint8_t *)q.base + (size_t)src * q.bytes, q.bytes, cudaMemcpyDeviceToDevice));
    HIST[dst] = HIST[src];
    SNAP_POS[dst] = -1;
    if (DSPARK && !SPEC_LO.empty()) SPEC_LO[dst] = -1, DRF[dst].clear();
    return 0;
}

//Func : open_two
//loads the model on two GPUs as the standalone program does with --tensor-parallel 2 --expert-store: every layer on both GPUs
//(half of the query heads, of the experts' width, of the shared expert and of the vocabulary each), the experts read once
//from the store for both GPUs, the engram tables in mapped host memory
//  in: o — options (gpus 2); err (out)
// out: 0, or -1
static int open_two(const deepseek41_opts_t & o, std::string & err)
{
    NGPU = 2, TP = true;
    DSPARK = o.mtp_tokens == DB;   // the standalone program's --dspark
    EH.load(o.engram.c_str());
    THINK_ID = think_id_of(o.dir);
    store_open();
    std::thread xr_thread;
    if (EXPERT_TP) {   // one read of each layer's experts for both GPUs (xring_reader)
        XR_ON = true;
        for (int i = 0; i < 2; i++)
            if (posix_memalign((void **)&XR.buf[i], 4096, (size_t)ESTRIDE * NE)) { err = "DeepSeek-V4.1: expert ring buffers"; return -1; }
        xr_thread = std::thread(xring_reader);
    }
    double t0 = now_s();
    ST.open(o.dir);
    CK(cudaSetDevice(0));
    cudaError_t pe = cudaDeviceEnablePeerAccess(1, 0);
    if (pe != cudaSuccess && pe != cudaErrorPeerAccessAlreadyEnabled) CK(pe);
    CK(cudaSetDevice(1));
    pe = cudaDeviceEnablePeerAccess(0, 0);
    if (pe != cudaSuccess && pe != cudaErrorPeerAccessAlreadyEnabled) CK(pe);
    (void)cudaGetLastError();
    std::thread th[2];
    for (int k = 0; k < 2; k++)
        th[k] = std::thread([k] {
            CK(cudaSetDevice(k));
            alloc_gpu(G[k], k);
            for (int l = 0; l < NL; l++) {
                LT[k][l].dev = k;
                load_layer(l, LT[k][l], k);
            }
            G[k].embed = (bf16 *)up("embed.weight");
            G[k].head = to_tiles((bf16 *)up_part("head.weight", G[k].vlo, G[k].vn, (size_t)D * 2, 0, (size_t)D * 2), G[k].vn, D);
            G[k].norm = (bf16 *)up("norm.weight");
            if (DSPARK) {   // the drafter layers (NL ..) and its head, as the standalone program's --dspark loads them
                for (int l = NL; l < NL + NDL; l++) {
                    LT[k][l].dev = k;
                    load_layer(l, LT[k][l], k);
                }
                G[k].main_proj = up_lin("mtp.0.main_proj");
                G[k].main_norm = (bf16 *)up("mtp.0.main_norm.weight");
                G[k].dnorm = (bf16 *)up("mtp.2.norm.weight");
                if (k == 0) {
                    G[0].mk_emb = (bf16 *)up("mtp.2.markov_head.embed.weight");
                    G[0].mk_head = up_bt("mtp.2.markov_head.head.weight");
                }
            }
        });
    for (auto & t : th) t.join();
    for (auto & t : ENG_TH) t.join();
    ENG_TH.clear();
    if (xr_thread.joinable()) xr_thread.join();
    for (int i = 0; i < 2; i++) free(XR.buf[i]);
    XR_ON = false;
    for (int l : {1, 14}) { LT[1][l].eng_tab = LT[0][l].eng_tab; LT[1][l].eng_sc = LT[0][l].eng_sc; }
    CK(cudaSetDevice(0));
    for (const state_part_t & q : state_parts()) SNAP.push_back(dalloc((size_t)C.slots * q.bytes));
    SNAP_POS.assign(C.slots, -1);
    size_t fr0, fr1, tot;
    CK(cudaSetDevice(0)); cudaMemGetInfo(&fr0, &tot);
    CK(cudaSetDevice(1)); cudaMemGetInfo(&fr1, &tot);
    CK(cudaSetDevice(0));
    fprintf(stderr, "DeepSeek-V4.1 loaded on two GPUs (tensor parallel%s) in %.0f s; free GPU memory %.1f / %.1f GB\n", DSPARK ? ", DSpark drafts" : "",
            now_s() - t0, fr0 / 1e9, fr1 / 1e9);
    HIST.assign(C.slots, {});
    SPEC_LO.assign(C.slots, -1);
    DRF.assign(C.slots, {});
    DRF_TOK.assign(C.slots, -1);
    OPENED = true;
    return 0;
}

//Func : deepseek41_open
//loads the model as the standalone program's main() does: dense weights from the safetensors of dir, the engram hash table, the expert
//store's experts into GPU slots and the pinned RAM tier; with o.expert_cpu the CPU workers, two-batch overlap and the
//prefill split (its best settings: --expert-cpu N,2 --two-batch-overlap --expert-cpu-prefill 25)
//  in: o — options; err (out) — the reason on failure
// out: 0, or -1
int deepseek41_open(const deepseek41_opts_t & o, std::string & err)
{
    if (OPENED) { err = "DeepSeek-V4.1: one model a process"; return -1; }
    if (o.store.empty() || o.engram.empty()) { err = "DeepSeek-V4.1 needs --expert-store and --engram"; return -1; }
    if (o.slots < 1 || o.ctx < 1) { err = "DeepSeek-V4.1: slots and context must be positive"; return -1; }
    C.slots = o.slots, C.maxctx = o.ctx, C.tmax = o.tmax > 0 ? o.tmax : o.gpus == 2 ? 2048 : 512;
    STORE = true, STORE_DIR = o.store;
    if (o.mtp_tokens != 0 && (o.mtp_tokens != DB || o.gpus != 2)) {
        err = "DeepSeek-V4.1: --mtp-tokens " + std::to_string(o.mtp_tokens) + ": DSpark drafts " + std::to_string(DB) + " tokens, on two GPUs (--gpus 2)";
        return -1;
    }
    if (o.gpus == 2) {   // the standalone program's two-GPU run: tensor parallel, every expert on the GPUs (no tiers, no CPU workers)
        if (o.expert_cpu > 0) { err = "--expert-store-cpu: not with two GPUs (every expert is on the GPUs)"; return -1; }
        int nd = 0;
        CK(cudaGetDeviceCount(&nd));
        if (nd < 2) { err = "DeepSeek-V4.1 on two GPUs: fewer than two GPUs visible"; return -1; }
        return open_two(o, err);
    }
    if (o.gpus != 1) { err = "DeepSeek-V4.1: one or two GPUs"; return -1; }
#if defined(__x86_64__)
    const bool cpu_ok = __builtin_cpu_supports("avx512bf16");
#else
    const bool cpu_ok = false;
#endif
    if (o.expert_cpu > 0 && !cpu_ok) { err = "--expert-store-cpu: the DeepSeek-V4.1 CPU workers need AVX-512 BF16"; return -1; }
    if (o.expert_cpu > 0) CX_WORKERS = o.expert_cpu, CX_SWAP = 2, USE_TBO = true, CX_PREFILL = 25;
    EH.load(o.engram.c_str());
    THINK_ID = think_id_of(o.dir);
    double t0 = now_s();
    ST.open(o.dir);
    tier_open();
    CK(cudaSetDevice(ph(0)));
    alloc_gpu(G[0], 0);
    alloc_gpu(G[1], 1);
    for (int l = 0; l < NL; l++) {
        L[l].dev = l < SPLIT ? 0 : 1;
        load_layer(l, L[l], -1);
    }
    G[0].embed = (bf16 *)up("embed.weight");
    G[1].head = up_bt("head.weight");
    G[1].norm = (bf16 *)up("norm.weight");
    for (const state_part_t & q : state_parts()) SNAP.push_back(dalloc((size_t)C.slots * q.bytes));
    SNAP_POS.assign(C.slots, -1);
    tier_fill();
    if (TIER.ssd && CX_WORKERS) {
        err = "--expert-store-cpu: the experts not on the GPU do not fit in host memory (they are read from the store)";
        ssd_stop();
        return -1;
    }
    if (CX_WORKERS) {
        const int nboard = USE_TBO ? 2 : 1;
        CK(cudaHostAlloc((void **)&CX_JOB, sizeof(cx_job_t) * nboard, cudaHostAllocMapped | cudaHostAllocPortable));
        memset((void *)CX_JOB, 0, sizeof(cx_job_t) * nboard);
        CK(cudaHostGetDevicePointer((void **)&CX_JOB_D, (void *)CX_JOB, 0));
        CX_DEV = (cx_dev_t *)dalloc(sizeof(cx_dev_t) * nboard);
        CK(cudaMemset(CX_DEV, 0, sizeof(cx_dev_t) * nboard));
        G[0].cxj = CX_JOB_D, G[0].cxd = CX_DEV;
        if (CX_SWAP > TIER.nspare / CX_SETS) CX_SWAP = TIER.nspare / CX_SETS;
        if (USE_TBO) {
            alloc_gpu(GB, 0, CX_DEC_TMAX);
            GB.embed = G[0].embed;
            GB.cxj = CX_JOB_D + 1, GB.cxd = CX_DEV + 1;
            GB.peer = &G[0], G[0].peer = &GB;
            G[0].evl = new cudaEvent_t[NL], GB.evl = new cudaEvent_t[NL];
            for (int l = 0; l < NL; l++) {
                CK(cudaEventCreateWithFlags(&G[0].evl[l], cudaEventDisableTiming));
                CK(cudaEventCreateWithFlags(&GB.evl[l], cudaEventDisableTiming));
            }
            CK(cudaEventCreateWithFlags(&EVTF, cudaEventDisableTiming));
            CK(cudaEventCreateWithFlags(&EVTJ, cudaEventDisableTiming));
        }
        cx_job_t * boards[2] = {CX_JOB, CX_JOB + 1};
        cpu_set_t all;
        sched_getaffinity(0, sizeof all, &all);
        std::vector<int> cpus;
        for (int c = 0; c < CPU_SETSIZE; c++) if (CPU_ISSET(c, &all)) cpus.push_back(c);
        if (cx_start(boards, nboard, TIER.hpool, (long)ESTRIDE, CX_WORKERS)) { err = "--expert-store-cpu: no CPUs"; return -1; }
        const int nw = std::min<int>(CX_WORKERS, (int)cpus.size());
        if ((int)cpus.size() > nw) {
            HOST_CPU = cpus[0];
            cpu_set_t rest;   // the opening thread: every CPU but the workers'
            CPU_ZERO(&rest);
            for (size_t i = 0; i + nw < cpus.size(); i++) CPU_SET(cpus[i], &rest);
            sched_setaffinity(0, sizeof rest, &rest);
        }
        CX_COPIER = std::thread(cx_copier, cx_spare_cpu());
        fprintf(stderr, "expert tiers: %d CPU workers compute the experts in RAM (decode passes up to %d pairs); up to %d a layer swapped in "
                        "beside by the copy engines\n", CX_WORKERS, CX_DEC_MAX, CX_SWAP);
    }
    for (int l : {1, 14}) L[l].eng_tab = TIER.etab_d[l == 1 ? 0 : 1], L[l].eng_sc = TIER.esc_d[l == 1 ? 0 : 1];
    size_t fr0, tot;
    cudaMemGetInfo(&fr0, &tot);
    fprintf(stderr, "DeepSeek-V4.1 loaded in %.0f s; free GPU memory %.1f GB\n", now_s() - t0, fr0 / 1e9);
    HIST.assign(C.slots, {});
    OPENED = true;
    return 0;
}

//Func : deepseek41_forward
//one engine forward batch: each sequence's new tokens appended to its slot's history (a sequence at position 0 starts
//the slot again), then passes of at most --tmax rows (prefill chunks alone, decode rows together) as --bench
//runs them; the last row's logits of each sequence, and of each one-token row its argmax on the GPU
//  in: seqs, n — sequences (slot, pos0, n new tokens, the tokens); logits (out) — n x vocab floats (the one-token rows'
//      only with dec_logits); ids (out) — n: a one-token row's argmax (the first index of the largest logit), else -1;
//      dec_logits — false: the one-token rows' logits are not copied back (--bench's argmax passes); err (out)
// out: 0, or -1
int deepseek41_forward(const deepseek41_seq_t * seqs, int n, float * logits, int32_t * ids, bool dec_logits, std::string & err)
{
    if (!OPENED) { err = "DeepSeek-V4.1: not open"; return -1; }
    spec_settle();
    static thread_local bool pinned = false;
    if (HOST_CPU >= 0 && !pinned) {
        cpu_set_t one;
        CPU_ZERO(&one);
        CPU_SET(HOST_CPU, &one);
        sched_setaffinity(0, sizeof one, &one);
        pinned = true;
    }
    for (int s = 0; s < n; s++) {
        const deepseek41_seq_t & q = seqs[s];
        if (q.slot < 0 || q.slot >= C.slots) { err = "DeepSeek-V4.1: slot out of range"; return -1; }
        auto & h = HIST[q.slot];
        if (q.pos0 == 0) h.clear(), SNAP_POS[q.slot] = -1;
        if (DSPARK) {
            if (q.pos0 < (int)h.size() && SPEC_LO[q.slot] >= 0 && q.pos0 >= SPEC_LO[q.slot]) h.resize((size_t)q.pos0);
            SPEC_LO[q.slot] = -1, DRF[q.slot].clear();
        }
        if ((size_t)q.pos0 != h.size()) {
            err = "DeepSeek-V4.1: slot " + std::to_string(q.slot) + " continues at " + std::to_string(q.pos0) + " but holds " +
                  std::to_string(h.size()) + " tokens (rewind not supported)";
            return -1;
        }
        if (q.pos0 + q.n > C.maxctx) { err = "DeepSeek-V4.1: context longer than --ctx"; return -1; }
    }
    // decode rows (one new token) in one pass; each longer sequence in passes of at most tmax rows
    std::vector<std::pair<int, int>> dec;
    std::vector<int> dec_at;
    std::vector<float> lg;
    std::vector<int> am;
    for (int s = 0; s < n; s++) ids[s] = -1;
    for (int s = 0; s < n; s++) {
        const deepseek41_seq_t & q = seqs[s];
        auto & h = HIST[q.slot];
        if (q.n == 1) {
            h.push_back(q.tokens[0]);
            dec.push_back({q.slot, 1}), dec_at.push_back(s);
            continue;
        }
        for (int p0 = 0; p0 < q.n; p0 += C.tmax) {
            int m = std::min(C.tmax, q.n - p0);
            if (q.keep_start && p0 + m == q.n && THINK_ID >= 0 && q.tokens[q.n - 1] == THINK_ID) {
                // a prompt that opens a reasoning block: its last pass's last row apart, the state before it kept (the
                // answer starts there); a prompt without reasoning (thinking off) runs as the standalone program runs it
                if (m > 1) {
                    h.insert(h.end(), q.tokens + p0, q.tokens + p0 + m - 1);
                    pass_t pa = make_pass({{q.slot, m - 1}});
                    forward(pa, &lg, nullptr);
                }
                snap_keep(q.slot);
                p0 += m - 1, m = 1;
            }
            h.insert(h.end(), q.tokens + p0, q.tokens + p0 + m);
            pass_t ps = make_pass({{q.slot, m}});
            forward(ps, &lg, nullptr);
            if (DSPARK && p0 + m == q.n) {   // the prompt's end: the drafter's window from its last rows, drafts after its argmax
                const int Ms = std::min(m, 128), am0 = argmax(lg.data());
                DRF[q.slot] = draft(q.slot, (int)h.size() - Ms, Ms, m - Ms, am0, true);
                DRF_TOK[q.slot] = am0;
            }
        }
        memcpy(logits + (size_t)s * VOCAB, lg.data(), (size_t)VOCAB * sizeof(float));
    }
    for (size_t a = 0; a < dec.size(); a += (size_t)C.tmax) {
        const size_t b = std::min(dec.size(), a + (size_t)C.tmax);
        std::vector<std::pair<int, int>> part(dec.begin() + (long)a, dec.begin() + (long)b);
        pass_t ps = make_pass(part);
        forward(ps, dec_logits ? &lg : nullptr, nullptr, &am);   // the rows' argmax always (the standalone program's GPU argmax)
        for (size_t i = a; i < b; i++) {
            ids[dec_at[i]] = am[i - a];
            if (dec_logits) memcpy(logits + (size_t)dec_at[i] * VOCAB, lg.data() + (i - a) * VOCAB, (size_t)VOCAB * sizeof(float));
        }
    }
    return 0;
}

//Func : deepseek41_spec_step
//one DSpark step of one sequence as the standalone program's --dspark runs it (greedy). On two GPUs the draft at the step's end is
//not waited for (USE_ASYNC_DRAFT): drafts_out holds DS_NOISE in every place, and the next step of the slot with the step's
//last token enqueues its verification pass behind the draft, the tokens and engram ids taken on the device
//  in: slot, pos0, tok, drafts_in — [DB] or NULL; ids (out) — [1 + DB]; drafts_out (out) — [DB]; err (out)
// out: 0, or -1
int deepseek41_spec_step(int slot, int pos0, int32_t tok, const int32_t * drafts_in, int32_t * ids, int32_t * drafts_out, std::string & err)
{
    if (!OPENED || !DSPARK) { err = "DeepSeek-V4.1: not open with DSpark drafts"; return -1; }
    if (slot < 0 || slot >= C.slots) { err = "DeepSeek-V4.1: slot out of range"; return -1; }
    auto & h = HIST[slot];
    bool have = drafts_in != nullptr, held = drafts_in != nullptr;   // held: the drafts are still on the device
    for (int j = 0; j < DB && have; j++) have = drafts_in[j] >= 0, held = held && drafts_in[j] == DS_NOISE;
    held = held && have;
    const bool async = held && SPEC_PEND_SLOT == slot && SPEC_PEND_TOK == tok && SPEC_PEND_POS == pos0 && (size_t)pos0 == h.size() &&
                       pos0 + 1 + DB <= C.maxctx;
    if (!async) spec_settle();
    if (pos0 < (int)h.size() && SPEC_LO[slot] >= 0 && pos0 >= SPEC_LO[slot]) h.resize((size_t)pos0);   // kept rows taken back
    if ((size_t)pos0 != h.size()) {
        err = "DeepSeek-V4.1: slot " + std::to_string(slot) + " continues at " + std::to_string(pos0) + " but holds " + std::to_string(h.size()) + " tokens";
        return -1;
    }
    if (pos0 + 1 + DB > C.maxctx) { err = "DeepSeek-V4.1: context longer than --ctx"; return -1; }
    std::vector<int> d;
    if (have && !held) d.assign(drafts_in, drafts_in + DB);
    else if (!async && DRF[slot].size() == (size_t)DB && DRF_TOK[slot] == tok) d = DRF[slot];
    DRF[slot].clear(), DRF_TOK[slot] = -1;
    const bool later = USE_ASYNC_DRAFT && TP;   // this step's draft is left on the device for the next step
    std::vector<int> am;
    h.push_back(tok);
    int M = 1, last = 0;
    if (!async && d.empty()) {   // no drafts yet: a decode row, then the drafts after its pick
        pass_t ps = make_pass({{slot, 1}});
        forward(ps, nullptr, nullptr, &am);
        ids[0] = am[0];
        for (int j = 0; j < DB; j++) ids[1 + j] = -1;
        last = am[0];
    } else {
        const int pf = (int)h.size() - 1;
        if (async) for (int j = 0; j < DB; j++) h.push_back(DS_NOISE);
        else for (int x : d) h.push_back(x);
        pass_t pv = make_pass({{slot, DB + 1}});
        pv.all = true;
        if (async) {
            for (int j = 0; j < 3; j++) PIN.h3[j] = pf - 3 + j >= 0 ? h[(size_t)(pf - 3 + j)] : 0;
            ASYNC_DRAFT = true;
            forward(pv, nullptr, nullptr, &am);
            ASYNC_DRAFT = false;
            SPEC_PEND_SLOT = -1;
            d.assign(PIN.dtok + DB + 2, PIN.dtok + DB + 2 + DB);
            for (int j = 0; j < DB; j++) h[(size_t)(pf + 1 + j)] = d[(size_t)j];
        } else
            forward(pv, nullptr, nullptr, &am);
        int na = 0;
        while (na < DB && d[na] == am[na]) na++;
        h.resize(h.size() - (size_t)(DB - na));
        ids[0] = am[0];
        for (int j = 0; j < DB; j++) ids[1 + j] = j < na ? am[j + 1] : -1;
        M = na + 1, last = am[na];
        SPEC_N++, SPEC_KEPT += na;
    }
    d = draft(slot, (int)h.size() - M, M, 0, last, !later);
    if (later) {
        SPEC_PEND_SLOT = slot, SPEC_PEND_TOK = last, SPEC_PEND_POS = (int)h.size();
        for (int j = 0; j < DB; j++) drafts_out[j] = DS_NOISE;
    } else
        for (int j = 0; j < DB; j++) drafts_out[j] = d[j];
    SPEC_LO[slot] = pos0 + 1;
    return 0;
}

//Func : deepseek41_vocab
// out: logits per row
int deepseek41_vocab() { return VOCAB; }

//Func : deepseek41_close
//stops the CPU workers and the copier (the device memory goes with the process)
void deepseek41_close()
{
    if (!OPENED) return;
    spec_settle();
    {   // the report of the passes (one-prompt mode): host times and the expert tiers
        const char * nm[5] = {"before the launch", "launch", "sync", "after", "between passes"};
        for (int c = 0; c < 5; c++) {
            std::vector<double> v;
            for (size_t i = 3; i < FW_REC.size(); i++) v.push_back(FW_REC[i][c] * 1e3);
            std::sort(v.begin(), v.end());
            double sm = 0; for (double x : v) sm += x;
            if (!v.empty()) fprintf(stderr, "DeepSeek-V4.1 host %-18s ms: mean %.3f, median %.3f, p90 %.3f, max %.3f (%zu passes)\n", nm[c], sm / v.size(), v[v.size() / 2], v[v.size() * 9 / 10], v.back(), v.size());
        }
        for (int rows : {1, 8}) {   // decode passes of 1 and 8 rows apart
            std::vector<double> v[6];
            for (size_t i = 3; i < FW_REC.size(); i++)
                if (FW_ROWS[i] == rows) { for (int c = 0; c < 5; c++) v[c].push_back(FW_REC[i][c] * 1e3); v[5].push_back(FW_ENG[i] * 1e3); }
            const char * nm2[6] = {"before", "launch", "sync", "after", "between", "engram"};
            if (v[0].empty()) continue;
            fprintf(stderr, "DeepSeek-V4.1 passes of %d rows (%zu):", rows, v[0].size());
            for (int c = 0; c < 6; c++) {
                std::sort(v[c].begin(), v[c].end());
                double sm = 0; for (double x : v[c]) sm += x;
                fprintf(stderr, " %s mean %.3f median %.3f;", nm2[c], sm / v[c].size(), v[c][v[c].size() / 2]);
            }
            fprintf(stderr, "\n");
        }
        long long h = 0, w = 0, pf = 0;
        if (!TP) tier_stat(h, w, pf, false);   // (two GPUs: no tiers)
        if (DSPARK && SPEC_N)
            fprintf(stderr, "DeepSeek-V4.1 DSpark: %ld verification steps, %.2f drafts kept a step (of %d), %.2f tokens a step\n", SPEC_N,
                    (double)SPEC_KEPT / SPEC_N, DB, 1. + (double)SPEC_KEPT / SPEC_N);
        if (!TP) fprintf(stderr, "DeepSeek-V4.1 engram rows gathered by the host: %.3f ms a pass (%ld passes); expert tiers: %lld GPU hits, %lld swapped in "
                        "from %s (%.1f%% hits)\n", ENG_T * 1e3 / std::max(1L, ENG_N), ENG_N, h, w, TIER.ssd ? "the store" : "RAM", 100. * h / std::max(1LL, h + w));
        if (SSD.n) fprintf(stderr, "DeepSeek-V4.1 store reads: %ld experts, %.2f GB/s while reading\n", SSD.n, SSD.n * (double)ESTRIDE / 1e9 / std::max(1e-9, SSD.busy));
    }
    ssd_stop();
    if (CX_WORKERS) {
        CX_COPIER_STOP = true;
        if (CX_COPIER.joinable()) CX_COPIER.join();
        cx_stop();
    }
    OPENED = false;
}
