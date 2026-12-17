// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// tensor/qml_tensor_gemm.cpp — batch-invariant GEMM on cuBLASLt.
//
// cuBLAS picks a different algorithm for different numbers of rows, so a token row's bits change with the other rows of
// the pass (measured on B200: about 98% of a row's values differ between a 1-row and an n-row pass). A plan here fixes
// one algorithm per weight shape at creation (the heuristic's first choice for the largest pass, split-K forced to 1,
// checked for every pass size up to max_m) and uses it for every pass, so a row's result depends only on that row
// (measured on B200: identical bits at 1, 7, 64, 1024 and 4096 rows, time within a few percent of cuBLAS's own choice
// for large passes).

#include "tensor/qml_tensor.h"

#include <cublasLt.h>

#include <cstdlib>
#include <map>
#include <new>

//------------------------------------------------------------
//Type : qml_tensor_gemm_plan — one weight shape's fixed algorithm and workspace
//------------------------------------------------------------
struct qml_tensor_gemm_plan
{
    cublasLtHandle_t       lt = nullptr;
    cublasLtMatmulDesc_t   op = nullptr;
    cublasLtMatrixLayout_t a = nullptr;   // weights
    cublasLtMatmulAlgo_t   algo{};
    uint32_t               n = 0, k = 0, max_m = 0;
    void *                 ws = nullptr;
    size_t                 ws_bytes = 0;
    bool                   ws_own = true; // false: the caller's workspace (qml_tensor_gemm_plan_create_ws), not freed here
    uint32_t               batch = 1;     // batched plans: matrices per call (the weights batch-strided n x k apart)
    bool                   ptrs = false;  // batched plans over arrays of matrix addresses (qml_tensor_gemm_plan_create_ptrs)
    cudaDataType_t         out_t = CUDA_R_32F;   // results (CUDA_R_16BF: qml_tensor_gemm_plan_create_ptrs with out_type BF16)
    cudaDataType_t         in_t = CUDA_R_16BF;   // activations and weights (f16 plans: CUDA_R_16F, fp32 plans: CUDA_R_32F)
    bool                   by_rows = false;      // the algorithm cuBLASLt picks for each number of rows (bits vary with the rows of a pass)
    mutable std::map<uint32_t, cublasLtMatmulAlgo_t> algos;   // by_rows: the algorithm per number of rows
    cublasLtMatmulDesc_t   op_rows = nullptr;    // by_rows of an fp32 plan: the TF32 operation those algorithms belong to
};

namespace
{
//------------------------------------------------------------
//Func : batch_of
//the batch attributes of a layout (nothing for one matrix)
//  in: l — layout; count; stride — elements between matrices; ptrs — the matrices given by an address array instead
// out: true on success
//------------------------------------------------------------
bool batch_of(cublasLtMatrixLayout_t l, uint32_t count, int64_t stride, bool ptrs = false)
{
    const int32_t c = QML_CAST(int32_t, count);
    const uint32_t mode = CUBLASLT_BATCH_MODE_POINTER_ARRAY;
    if (count <= 1 && !ptrs)
        return true;
    return cublasLtMatrixLayoutSetAttribute(l, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &c, sizeof c) == CUBLAS_STATUS_SUCCESS &&
           (ptrs ? cublasLtMatrixLayoutSetAttribute(l, CUBLASLT_MATRIX_LAYOUT_BATCH_MODE, &mode, sizeof mode)
                 : cublasLtMatrixLayoutSetAttribute(l, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &stride, sizeof stride)) == CUBLAS_STATUS_SUCCESS;
}

//------------------------------------------------------------
//Func : layouts
//activation and output layouts of an m-row pass (column-major views: C^T [n x m] = W [n x k] X^T [k x m]); batched plans:
//the plan's batch of them, sx / sc elements apart
//  in: p — plan; m; ldx, ldc — row strides; sx, sc — matrix strides (batched); b, c (out)
// out: true on success
//------------------------------------------------------------
bool layouts(const qml_tensor_gemm_plan * p, uint32_t m, uint64_t ldx, uint64_t ldc, cublasLtMatrixLayout_t & b, cublasLtMatrixLayout_t & c,
             int64_t sx = 0, int64_t sc = 0, uint32_t batch = 0)
{
    const uint32_t nb = batch ? batch : p->batch;
    return cublasLtMatrixLayoutCreate(&b, p->in_t, p->k, m, QML_CAST(int64_t, ldx)) == CUBLAS_STATUS_SUCCESS &&
           cublasLtMatrixLayoutCreate(&c, p->out_t, p->n, m, QML_CAST(int64_t, ldc)) == CUBLAS_STATUS_SUCCESS && batch_of(b, nb, sx ? sx : QML_CAST(int64_t, ldx) * m, p->ptrs) &&
           batch_of(c, nb, sc ? sc : QML_CAST(int64_t, ldc) * m, p->ptrs);
}

qml_tensor_status_t plan_create(uint32_t n, uint32_t k, uint32_t max_m, uint32_t batch, size_t ws_bytes, cudaDataType_t in_t, bool ptrs,
                            qml_tensor_gemm_plan_t ** out, cudaDataType_t out_t = CUDA_R_32F, void * ws = nullptr);
}   // namespace

//------------------------------------------------------------
//Func : qml_tensor_gemm_plan_create
//  in: n, k — weight rows, hidden size; max_m — largest pass; ws_bytes — workspace (0: 32 MiB); out (out) — the plan
// out: status (QML_TENSOR_E_ARG when no algorithm serves every pass size from 1 to max_m with split-K 1; QML_TENSOR_E_SPACE
//      when the workspace does not fit in GPU memory)
//------------------------------------------------------------
qml_tensor_status_t qml_tensor_gemm_plan_create(uint32_t n, uint32_t k, uint32_t max_m, size_t ws_bytes, qml_tensor_gemm_plan_t ** out)
{
    return qml_tensor_gemm_plan_create_batched(n, k, max_m, 1, ws_bytes, out);
}

//------------------------------------------------------------
//Func : qml_tensor_gemm_plan_create_batched
//  in: n, k; max_m — largest rows per matrix; batch — matrices per call (weights n x k apart); ws_bytes; out (out)
// out: status
//------------------------------------------------------------
qml_tensor_status_t qml_tensor_gemm_plan_create_batched(uint32_t n, uint32_t k, uint32_t max_m, uint32_t batch, size_t ws_bytes, qml_tensor_gemm_plan_t ** out)
{
    return plan_create(n, k, max_m, batch, ws_bytes, CUDA_R_16BF, false, out);
}

//------------------------------------------------------------
//Func : qml_tensor_gemm_plan_create_ptrs
//  in: n, k; max_m — largest rows per matrix; batch — matrices per call (each by its address), or 0: one matrix given
//      directly (a plan for qml_tensor_gemm_run with results of out_type); ws_bytes; out_type — QML_TENSOR_T_F32 or
//      QML_TENSOR_T_BF16 results; out (out)
// out: status
//------------------------------------------------------------
qml_tensor_status_t qml_tensor_gemm_plan_create_ptrs(uint32_t n, uint32_t k, uint32_t max_m, uint32_t batch, size_t ws_bytes, int out_type,
                                             qml_tensor_gemm_plan_t ** out)
{
    if (out_type != QML_TENSOR_T_F32 && out_type != QML_TENSOR_T_BF16)
        return QML_TENSOR_E_ARG;
    return plan_create(n, k, max_m, batch ? batch : 1, ws_bytes, CUDA_R_16BF, batch != 0, out, out_type == QML_TENSOR_T_BF16 ? CUDA_R_16BF : CUDA_R_32F);
}

//------------------------------------------------------------
//Func : qml_tensor_gemm_plan_create_ws
//  in: n, k; max_m; out_type; ws, ws_bytes — the caller's workspace; out (out)
// out: status
//------------------------------------------------------------
qml_tensor_status_t qml_tensor_gemm_plan_create_ws(uint32_t n, uint32_t k, uint32_t max_m, int out_type, void * ws, size_t ws_bytes,
                                                   qml_tensor_gemm_plan_t ** out)
{
    if ((out_type != QML_TENSOR_T_F32 && out_type != QML_TENSOR_T_BF16) || !ws || !ws_bytes)
        return QML_TENSOR_E_ARG;
    return plan_create(n, k, max_m, 1, ws_bytes, CUDA_R_16BF, false, out, out_type == QML_TENSOR_T_BF16 ? CUDA_R_16BF : CUDA_R_32F, ws);
}

//------------------------------------------------------------
//Func : qml_tensor_gemm_plan_create_f16
//  in: n, k; max_m; ws_bytes; out (out)
// out: status
//------------------------------------------------------------
qml_tensor_status_t qml_tensor_gemm_plan_create_f16(uint32_t n, uint32_t k, uint32_t max_m, size_t ws_bytes, qml_tensor_gemm_plan_t ** out)
{
    return plan_create(n, k, max_m, 1, ws_bytes, CUDA_R_16F, false, out);
}

//------------------------------------------------------------
//Func : qml_tensor_gemm_plan_create_f32
//  in: n, k; max_m; ws_bytes; out (out)
// out: status
//------------------------------------------------------------
qml_tensor_status_t qml_tensor_gemm_plan_create_f32(uint32_t n, uint32_t k, uint32_t max_m, size_t ws_bytes, qml_tensor_gemm_plan_t ** out)
{
    return plan_create(n, k, max_m, 1, ws_bytes, CUDA_R_32F, false, out);
}

namespace
{
//------------------------------------------------------------
//Func : plan_create
//  in: n, k; max_m; batch; ws_bytes; in_t — activation and weight type; ptrs — matrices by address arrays; out (out);
//      out_t — result type (the sums stay fp32: CUBLAS_COMPUTE_32F); ws — the caller's workspace of ws_bytes, or NULL: the plan's own
// out: status
//------------------------------------------------------------
qml_tensor_status_t plan_create(uint32_t n, uint32_t k, uint32_t max_m, uint32_t batch, size_t ws_bytes, cudaDataType_t in_t, bool ptrs,
                            qml_tensor_gemm_plan_t ** out, cudaDataType_t out_t, void * ws)
{
    if (!out || n == 0 || k == 0 || max_m == 0 || batch == 0)
        return QML_TENSOR_E_ARG;
    *out = nullptr;
    qml_tensor_gemm_plan * p = new (std::nothrow) qml_tensor_gemm_plan;
    if (!p)
        return QML_TENSOR_E_SPACE;
    p->n = n;
    p->k = k;
    p->max_m = max_m;
    p->batch = batch;
    p->in_t = in_t;
    p->out_t = out_t;
    p->ptrs = ptrs;
    p->ws_bytes = ws_bytes ? ws_bytes : (32u << 20);
    const cublasOperation_t ta = CUBLAS_OP_T, tb = CUBLAS_OP_N;
    bool ok = cublasLtCreate(&p->lt) == CUBLAS_STATUS_SUCCESS &&
              cublasLtMatmulDescCreate(&p->op, CUBLAS_COMPUTE_32F, CUDA_R_32F) == CUBLAS_STATUS_SUCCESS &&
              cublasLtMatmulDescSetAttribute(p->op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof ta) == CUBLAS_STATUS_SUCCESS &&
              cublasLtMatmulDescSetAttribute(p->op, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof tb) == CUBLAS_STATUS_SUCCESS &&
              cublasLtMatrixLayoutCreate(&p->a, in_t, k, n, k) == CUBLAS_STATUS_SUCCESS && batch_of(p->a, batch, QML_CAST(int64_t, n) * k, ptrs);
    p->ws_own = !ws;
    p->ws = ws;
    const bool ws_short = ok && !ws && cudaMalloc(&p->ws, p->ws_bytes) != cudaSuccess;
    if (ws_short)
    {
        cudaGetLastError();   // an out-of-memory error is not left for the next launch check
        p->ws = nullptr;
        ok = false;
    }
    cublasLtMatmulPreference_t pref = nullptr;
    ok = ok && cublasLtMatmulPreferenceCreate(&pref) == CUBLAS_STATUS_SUCCESS &&
         cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &p->ws_bytes, sizeof p->ws_bytes) ==
             CUBLAS_STATUS_SUCCESS;
    bool found = false;
    // a second search when the first finds none: only algorithms without a split-K reduction (RTX 4090, Llama-3.1-8B ffn_down
    // 4,096 x 14,336: every one of the first 16 needs split-K for some pass size). Shapes the first search serves keep its choice
    for (int round = 0; ok && !found && round < 2; round++)
    {
        const uint32_t no_split = CUBLASLT_REDUCTION_SCHEME_NONE;
        if (round == 1 && cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK, &no_split, sizeof no_split) !=
                              CUBLAS_STATUS_SUCCESS)
            break;
        cublasLtMatrixLayout_t b = nullptr, c = nullptr;
        cublasLtMatmulHeuristicResult_t hr[16];
        int nres = 0;
        if (layouts(p, max_m, k, n, b, c) &&
            cublasLtMatmulAlgoGetHeuristic(p->lt, p->op, p->a, b, c, c, pref, 16, hr, &nres) == CUBLAS_STATUS_SUCCESS)
            for (int i = 0; i < nres && !found; i++)
            {
                cublasLtMatmulAlgo_t algo = hr[i].algo;
                const int one = 1;
                if (cublasLtMatmulAlgoConfigSetAttribute(&algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &one, sizeof one) != CUBLAS_STATUS_SUCCESS)
                    continue;
                bool all = true;
                for (uint32_t m : {1u, 2u, 7u, 64u, max_m})
                {
                    if (m > max_m)
                        continue;
                    cublasLtMatrixLayout_t bm = nullptr, cm = nullptr;
                    cublasLtMatmulHeuristicResult_t chk;
                    all = all && layouts(p, m, k, n, bm, cm) &&
                          cublasLtMatmulAlgoCheck(p->lt, p->op, p->a, bm, cm, cm, &algo, &chk) == CUBLAS_STATUS_SUCCESS &&
                          chk.workspaceSize <= p->ws_bytes;
                    if (bm)
                        cublasLtMatrixLayoutDestroy(bm);
                    if (cm)
                        cublasLtMatrixLayoutDestroy(cm);
                }
                if (all)
                {
                    p->algo = algo;
                    found = true;
                }
            }
        if (b)
            cublasLtMatrixLayoutDestroy(b);
        if (c)
            cublasLtMatrixLayoutDestroy(c);
    }
    if (pref)
        cublasLtMatmulPreferenceDestroy(pref);
    if (!ok || !found)
    {
        qml_tensor_gemm_plan_destroy(p);
        return ok ? QML_TENSOR_E_ARG : ws_short ? QML_TENSOR_E_SPACE : QML_TENSOR_E_CUDA;
    }
    *out = p;
    return QML_TENSOR_OK;
}
}   // namespace

//------------------------------------------------------------
//Func : run_plan
//qml_tensor_gemm_run and qml_tensor_gemm_run_add: the plan's GEMM into out, or added to it (cuBLASLt's beta 1 with out as its
//own addend)
//  in: as qml_tensor_gemm_run; add — true: out += the product
// out: status
//------------------------------------------------------------
static qml_tensor_status_t run_plan(const qml_tensor_gemm_plan_t * p, const void * x, uint64_t ldx, const void * w, float * out, uint64_t ldc,
                                    uint32_t m, cudaStream_t st, bool add)
{
    if (!p || p->ptrs || !x || !w || !out || m == 0 || m > p->max_m || ldx < p->k || ldc < p->n)
        return QML_TENSOR_E_ARG;
    cublasLtMatrixLayout_t b = nullptr, c = nullptr;
    if (!layouts(p, m, ldx, ldc, b, c))
        return QML_TENSOR_E_CUDA;
    const float one = 1.0f, zero = 0.0f;
    const cublasLtMatmulAlgo_t * algo = &p->algo;
    cublasLtMatmulDesc_t op = p->op;
    if (p->by_rows)
    {
        const cublasLtMatmulDesc_t opr = p->op_rows ? p->op_rows : p->op;
        auto it = p->algos.find(m);
        if (it == p->algos.end())
        {
            cublasLtMatmulPreference_t pref = nullptr;
            cublasLtMatmulHeuristicResult_t hr;
            int nres = 0;
            if (cublasLtMatmulPreferenceCreate(&pref) == CUBLAS_STATUS_SUCCESS &&
                cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &p->ws_bytes, sizeof p->ws_bytes) == CUBLAS_STATUS_SUCCESS &&
                cublasLtMatmulAlgoGetHeuristic(p->lt, opr, p->a, b, c, c, pref, 1, &hr, &nres) == CUBLAS_STATUS_SUCCESS && nres == 1)
                it = p->algos.emplace(m, hr.algo).first;
            if (pref)
                cublasLtMatmulPreferenceDestroy(pref);
        }
        if (it != p->algos.end())
            algo = &it->second, op = opr;
    }
    const cublasStatus_t s =
        cublasLtMatmul(p->lt, op, &one, w, p->a, x, b, add ? &one : &zero, out, c, out, c, algo, p->ws, p->ws_bytes, st);
    cublasLtMatrixLayoutDestroy(b);
    cublasLtMatrixLayoutDestroy(c);
    return s == CUBLAS_STATUS_SUCCESS ? QML_TENSOR_OK : QML_TENSOR_E_CUDA;
}

//------------------------------------------------------------
//Func : qml_tensor_gemm_run
//out[m][n] (fp32) = x[m][k] (bf16; f16 plans f16) * w[n][k]^T (the same type), the plan's algorithm whatever m is
//(qml_tensor_gemm_plan_by_rows plans: cuBLASLt's choice for m, for fp32 plans on TF32; the plan's algorithm and operation
//when the heuristic gives none)
//  in: p — plan; x, ldx — activations and row stride; w — weights [n][k]; out, ldc — output and row stride; m — rows
//      (1 .. max_m); st — stream
// out: status
//------------------------------------------------------------
qml_tensor_status_t qml_tensor_gemm_run(const qml_tensor_gemm_plan_t * p, const void * x, uint64_t ldx, const void * w, float * out, uint64_t ldc,
                                uint32_t m, cudaStream_t st)
{
    return run_plan(p, x, ldx, w, out, ldc, m, st, false);
}

//------------------------------------------------------------
//Func : qml_tensor_gemm_run_add
//  in: as qml_tensor_gemm_run
// out: status
//------------------------------------------------------------
qml_tensor_status_t qml_tensor_gemm_run_add(const qml_tensor_gemm_plan_t * p, const void * x, uint64_t ldx, const void * w, float * out, uint64_t ldc,
                                    uint32_t m, cudaStream_t st)
{
    return run_plan(p, x, ldx, w, out, ldc, m, st, true);
}

//------------------------------------------------------------
//Func : qml_tensor_gemm_plan_by_rows
//  in: p — plan of one matrix; from here its runs take the algorithm cuBLASLt picks for the run's number of rows, an fp32
//      plan's on TF32 (fp32 when that operation cannot be made)
// out: none (batched plans: no effect)
//------------------------------------------------------------
void qml_tensor_gemm_plan_by_rows(qml_tensor_gemm_plan_t * p)
{
    if (!p || p->ptrs || p->batch != 1 || p->by_rows)
        return;
    p->by_rows = true;
    const cublasOperation_t ta = CUBLAS_OP_T, tb = CUBLAS_OP_N;
    if (p->in_t == CUDA_R_32F &&
        (cublasLtMatmulDescCreate(&p->op_rows, CUBLAS_COMPUTE_32F_FAST_TF32, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS ||
         cublasLtMatmulDescSetAttribute(p->op_rows, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof ta) != CUBLAS_STATUS_SUCCESS ||
         cublasLtMatmulDescSetAttribute(p->op_rows, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof tb) != CUBLAS_STATUS_SUCCESS))
    {
        if (p->op_rows)
            cublasLtMatmulDescDestroy(p->op_rows);
        p->op_rows = nullptr;
    }
}

//------------------------------------------------------------
//Func : qml_tensor_gemm_run_batched
//out[b][m][n] (fp32) = x[b][m][k] (bf16) * w[b][n][k]^T (bf16) for batch matrices (at most the plan's), the plan's
//algorithm whatever m and batch are
//  in: p — batched plan; x, ldx, sx — activations, row stride, matrix stride (elements); w, sw — weights and their
//      matrix stride; out, ldc, sc; m — rows per matrix (1 .. max_m); batch (1 .. the plan's); st
// out: status
//------------------------------------------------------------
qml_tensor_status_t qml_tensor_gemm_run_batched(const qml_tensor_gemm_plan_t * p, const void * x, uint64_t ldx, uint64_t sx, const void * w, uint64_t sw,
                                        float * out, uint64_t ldc, uint64_t sc, uint32_t m, uint32_t batch, cudaStream_t st)
{
    if (!p || p->ptrs || !x || !w || !out || m == 0 || m > p->max_m || batch == 0 || batch > p->batch || ldx < p->k || ldc < p->n || sx < ldx * m ||
        sc < ldc * m || sw < QML_CAST(uint64_t, p->n) * p->k)
        return QML_TENSOR_E_ARG;
    cublasLtMatrixLayout_t a = nullptr, b = nullptr, c = nullptr;
    const bool ok = cublasLtMatrixLayoutCreate(&a, p->in_t, p->k, p->n, p->k) == CUBLAS_STATUS_SUCCESS && batch_of(a, batch, QML_CAST(int64_t, sw)) &&
                    layouts(p, m, ldx, ldc, b, c, QML_CAST(int64_t, sx), QML_CAST(int64_t, sc), batch);
    const float one = 1.0f, zero = 0.0f;
    const cublasStatus_t s =
        ok ? cublasLtMatmul(p->lt, p->op, &one, w, a, x, b, &zero, out, c, out, c, &p->algo, p->ws, p->ws_bytes, st) : CUBLAS_STATUS_INVALID_VALUE;
    if (a)
        cublasLtMatrixLayoutDestroy(a);
    if (b)
        cublasLtMatrixLayoutDestroy(b);
    if (c)
        cublasLtMatrixLayoutDestroy(c);
    return s == CUBLAS_STATUS_SUCCESS ? QML_TENSOR_OK : QML_TENSOR_E_CUDA;
}

//------------------------------------------------------------
//Func : qml_tensor_gemm_run_ptrs
//out[b] (the plan's out_type, [m][n]) = x[b] (bf16, [m][k]) * w[b]^T (bf16, [n][k]) for batch matrices given by device arrays
//of their addresses (at most the plan's), the plan's algorithm whatever m and batch are
//  in: p — plan of qml_tensor_gemm_plan_create_ptrs; x, ldx — activation addresses and row stride (elements); w — weight
//      addresses; out, ldc; m — rows per matrix (1 .. max_m); batch (1 .. the plan's); st
// out: status
//------------------------------------------------------------
qml_tensor_status_t qml_tensor_gemm_run_ptrs(const qml_tensor_gemm_plan_t * p, const void * const * x, uint64_t ldx, const void * const * w,
                                     void * const * out, uint64_t ldc, uint32_t m, uint32_t batch, cudaStream_t st)
{
    if (!p || !p->ptrs || !x || !w || !out || m == 0 || m > p->max_m || batch == 0 || batch > p->batch || ldx < p->k || ldc < p->n)
        return QML_TENSOR_E_ARG;
    cublasLtMatrixLayout_t a = nullptr, b = nullptr, c = nullptr;
    const bool ok = cublasLtMatrixLayoutCreate(&a, p->in_t, p->k, p->n, p->k) == CUBLAS_STATUS_SUCCESS && batch_of(a, batch, 0, true) &&
                    layouts(p, m, ldx, ldc, b, c, 0, 0, batch);
    const float one = 1.0f, zero = 0.0f;
    const cublasStatus_t s =
        ok ? cublasLtMatmul(p->lt, p->op, &one, w, a, x, b, &zero, out, c, QML_CONST_CAST(void **, out), c, &p->algo, p->ws, p->ws_bytes, st) : CUBLAS_STATUS_INVALID_VALUE;
    if (a)
        cublasLtMatrixLayoutDestroy(a);
    if (b)
        cublasLtMatrixLayoutDestroy(b);
    if (c)
        cublasLtMatrixLayoutDestroy(c);
    return s == CUBLAS_STATUS_SUCCESS ? QML_TENSOR_OK : QML_TENSOR_E_CUDA;
}

//------------------------------------------------------------
//Func : qml_tensor_gemm_plan_destroy
//  in: p — plan or NULL
// out: none
//------------------------------------------------------------
void qml_tensor_gemm_plan_destroy(qml_tensor_gemm_plan_t * p)
{
    if (!p)
        return;
    if (p->a)
        cublasLtMatrixLayoutDestroy(p->a);
    if (p->op)
        cublasLtMatmulDescDestroy(p->op);
    if (p->op_rows)
        cublasLtMatmulDescDestroy(p->op_rows);
    if (p->lt)
        cublasLtDestroy(p->lt);
    if (p->ws && p->ws_own)
        cudaFree(p->ws);
    delete p;
}
