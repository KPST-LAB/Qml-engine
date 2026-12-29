// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// device/qml_device.h — device library (libqml_device): the kernels that exist per GPU generation (tensor-core
// instructions differ: tcgen05 + Tensor Memory on B200 sm_100a, WGMMA on H200 sm_90a, mma.sync on RTX 4090 sm_89), behind
// one ops table (qml_device_ops_t). Callers (runner prefill, engine/exec short passes) ask qml_device_ops for the
// device's table and use only it; a generation is one kind of the library (its own files, its ops table), nothing else
// changes. The kernels of every kind keep the same definitions (the expert block's sums over K in
// fixed 16-value steps; split-wide attention); the same bits across generations is the aim, checked per kind.
//
// Kinds (one a build): the build's GPU generation QML_SM (src/CMakeLists.txt) picks one folder,
// built into libqml_device_<kind>.so; a device of another generation gets no set (qml_device_ops NULL) and the engine
// refuses to start on it. sm100 — device/sm100/ (sm100_ops); sm90 — device/sm90/ (sm90_ops); sm89 — device/sm89/
// (sm89_ops: entries without an sm_89 kernel answer "not supported", the runner then takes its generic paths); shared
// parts of several kinds device/common/qml_device_attn.cuh, qml_device_moe.cuh (TMA and mbarrier: sm_90 and later).

#pragma once

#include "attention/qml_attention.h"

#ifdef __cplusplus
extern "C" {
#endif

//------------------------------------------------------------
//Type : qml_device_quant_t — the number format of a tensor-core matmul
//------------------------------------------------------------
typedef enum
{
    QML_DEVICE_QUANT_BF16 = 0     // weights decoded to bf16, activations bf16, fp32 sums
} qml_device_quant_t;

//------------------------------------------------------------
//Type : qml_device_i8_gemm_t — a weight matmul of a pass with int8 operands:
//       out[t][n] = sum over K of W[n][k] x[t][k], W in its GGUF blocks, x from qml_tensor_quant_rows
//------------------------------------------------------------
typedef struct
{
    int            w_type;              // QML_TENSOR_T_* of W (the set's i8_supported says which)
    const void *   w;                  // n_rows rows of w_nb1 bytes (16-byte aligned)
    size_t         w_nb1;
    uint32_t       n_rows, K;          // output values per row of x, values per row of W
    const int8_t * xq;                 // [rows][K] codes, rows = the set's i8_rows(T) (read past T up to the chunk's end)
    const float *  xd;                 // [rows][K / 32] scales
    uint32_t       T;                  // rows of x
    float *        out;                // [T][out_ld]
    size_t         out_ld;             // floats
    const float *  xs;                 // [rows][K / 32] the groups' sums (qml_tensor_quant_rows s): the min terms of Q4_K / Q5_K
    uint32_t       split;              // 1: the sum over K may run in parts added in a fixed order (other bits) where that spreads a
                                       //    short pass over the GPU better (sm89); 0: as before
} qml_device_i8_gemm_t;

//------------------------------------------------------------
//Type : qml_device_i8_group_t — weight matmuls of several groups in one call (the experts of a pass): group g (one of
//       the nu used, its matrix eu[g]) takes the input rows eo[g] .. eo[g + 1] - 1; out[out_row[j]][n] = sum over K of
//       W_eu[g][n][k] x[j][k], W in its GGUF blocks, x from qml_tensor_quant_rows
//------------------------------------------------------------
typedef struct qml_device_i8_group_s
{
    int             w_type;             // QML_TENSOR_T_* of the matrices (the set's i8_group_supported says which)
    const void *    w;                 // n_group matrices of n_rows rows of w_nb1 bytes, one after another (16-byte aligned)
    size_t          w_nb1;
    uint32_t        n_group, n_rows, K;
    uint32_t        rows;              // input rows of all groups
    const int8_t *  xq;                // [rows][K] input rows of all groups in group order
    const float *   xd, * xs;          // [rows][K / 32] their scales and groups' sums
    const int32_t * nu, * eu, * eo;    // device: groups used; their matrices; their first input rows (eo[nu]: all rows)
    uint32_t        max_groups;        // at least nu (the call's grid)
    uint32_t        max_rows;          // at least any group's rows (at most 64)
    float *         out;               // [out rows][out_ld]
    size_t          out_ld;
    const int32_t * out_row;           // output row of input row j, or NULL: j
} qml_device_i8_group_t;

//------------------------------------------------------------
//Type : qml_device_ops_t — one generation's kernels (a member NULL: that kernel is not in the set)
//------------------------------------------------------------
typedef struct
{
    const char * name;                     // e.g. "sm100 tcgen05"
    // the whole expert block of a pass on tensor cores (as qml_tensor_moe_ffn: router output in, weighted sum out; its workspace
    // grows with the rows of a call, QML_TENSOR_E_SPACE when it could not, the CUDA error cleared)
    qml_tensor_status_t (*moe_create)(void ** out);
    void            (*moe_destroy)(void * m);
    int             (*moe_supported)(int gate_type, int up_type, int down_type, uint32_t hidden, uint32_t width, int quant);
    qml_tensor_status_t (*moe_ffn)(void * m, const qml_tensor_moe_ffn_t * f, int quant, cudaStream_t st);
    // attention of a short pass in the split-wide definition (the decode path's split_wide bits)
    // attn_ws_bytes is 0 for a launch that writes no split records (ws may then be null)
    // with any_order sm90 asks records only where they make the shorter launch: without ws it takes the kernel that writes none
    int             (*attn_supported)(const qml_attention_t * p);
    size_t          (*attn_ws_bytes)(const qml_attention_t * p, const qml_tensor_seq_pos_t * seqs, uint32_t n_seqs);
    qml_tensor_status_t (*attn)(const qml_attention_t * p, const qml_tensor_seq_pos_t * seqs, uint32_t n_seqs, void * ws, size_t ws_bytes,
                            cudaStream_t st);
    // weight matmuls of a pass with int8 operands: the weight's GGUF blocks read as they are
    int             (*i8_supported)(int w_type, uint32_t n_rows, uint32_t K);
    uint32_t        (*i8_rows)(uint32_t T);
    qml_tensor_status_t (*i8_gemm)(const qml_device_i8_gemm_t * g, cudaStream_t st);
    // the same for groups of rows with a matrix each (a pass's experts)
    int             (*i8_group_supported)(int w_type, uint32_t n_rows, uint32_t K);
    qml_tensor_status_t (*i8_group_gemm)(const qml_device_i8_group_t * g, cudaStream_t st);
    // decode attention with sums in any order (p->any_order 1): a step of n_seqs one-token sequences, arguments as
    // qml_attention_run_dev (dev: device [n_seqs][2] slot, position; max_rows: rows a slot holds at most). attn_dev_supported
    // says whether the kernel takes the step (0: the caller uses qml_attention_run_dev), attn_dev_ws_bytes the workspace it
    // writes (from the heads and n_seqs alone). NULL entries: the kind has no such kernel
    int             (*attn_dev_supported)(const qml_attention_t * p, uint32_t n_seqs, uint32_t max_rows);
    size_t          (*attn_dev_ws_bytes)(const qml_attention_t * p, uint32_t n_seqs, uint32_t max_rows);
    qml_tensor_status_t (*attn_dev)(const qml_attention_t * p, uint32_t n_seqs, const uint32_t * dev, uint32_t max_rows, void * ws, size_t ws_bytes,
                                    cudaStream_t st);
    // a prefill pass's gated delta net, arguments as qml_tensor_gdn_aligned without the workspace (the whole 64-token chunks
    // on tensor cores with fp16 operands, the kind's own workspace: other bits than the tensor library's chunk kernels). gdn_supported
    // says whether the kernel takes the call (0: the caller uses qml_tensor_gdn_aligned). NULL entries: the kind has none
    int             (*gdn_supported)(const qml_tensor_gdn_t * p);
    qml_tensor_status_t (*gdn)(const qml_tensor_gdn_t * p, const qml_tensor_seq_pos_t * seqs, uint32_t n_seqs, cudaStream_t st);
    // a gated hyper-connection site's read of many rows (sm_100a: also a decode step's 33 .. 128, with mix_coef's mix), arguments as
    // qml_tensor_mhc_route (W_up's product and the read in one tensor-core kernel: other bits than the tensor library's). mhc_supported says whether the kind takes the site
    // (0: the caller uses qml_tensor_mhc_route). NULL entries: the kind has none
    int             (*mhc_supported)(const qml_tensor_mhc_t * p);
    qml_tensor_status_t (*mhc_route)(const qml_tensor_mhc_t * p, cudaStream_t st);
    // the previous site's mix (arguments as qml_tensor_mhc_mix: a gated site on the same streams and rows) and the read of a
    // site mhc_supported takes in one pass over the streams (the mix's bits as qml_tensor_mhc_mix's). NULL: the kind has none
    qml_tensor_status_t (*mhc_mix_route)(const qml_tensor_mhc_t * mix, const qml_tensor_mhc_t * p, cudaStream_t st);
    // a decode step's dense product of few token rows, arguments as qml_tensor_dense_matmul's call (the kind's tensor cores:
    // other bits than the tensor library's plan; a weight of few row blocks may add its K parts in any order). dense_supported
    // says whether the kind takes the call (0: the caller uses qml_tensor_dense_matmul). NULL entries: the kind has none
    int             (*dense_supported)(const qml_tensor_dense_call_t * c);
    qml_tensor_status_t (*dense)(const qml_tensor_dense_call_t * c, cudaStream_t st);
    // several dense calls of a decode step on the same token rows (Q, K and V; gate and up) in one launch, each the values the
    // kind's dense entry may give (sums in any order). dense_set_supported says whether the kind takes them together (0: the
    // caller makes the calls one by one). NULL entries: the kind has none
    int             (*dense_set_supported)(const qml_tensor_dense_call_t * c, uint32_t n);
    qml_tensor_status_t (*dense_set)(const qml_tensor_dense_call_t * c, uint32_t n, cudaStream_t st);
    // values of the build's device (its folder src/device/sm<QML_SM>/) that the shared code reads instead of the compute
    // capability. mhc_dot_warps: warps a block of a decode step's gated hyper-connection dot (g_dot_k, up to 8 rows), 0: as many
    // as hold the outputs in the fewest blocks. mhc_q8r: 1 = a GGUF file's gated hyper-connection Q8_0 weights stay Q8_0 rows
    // (QML_TENSOR_T_Q8_0R). moe_down_pipe: 1 = a decode step's token-major expert down by down_pipe_k (Jetson AGX Thor, A100).
    // host_shared: 1 = the GPU shares its memory with the CPU (the runner makes no expert cache and lends it no buffers).
    // i8_long_only: 1 = i8_gemm serves the products that are int8 for every number of rows (a Mamba2 layer's output projection)
    // and no others: short passes and the drafter keep the bf16 path and the decode step's matvec
    uint32_t        mhc_dot_warps;
    int             mhc_q8r;
    int             moe_down_pipe;
    int             host_shared;
    int             i8_long_only;
    // a decode step's int8-input matvec of several input rows (qml_tensor_matvec's call with xq, xd, xs), each row's values
    // those of the decode path's one-row kernel (the same bits), the weights read once for all rows. mvq_rows_supported says
    // whether the kind takes the call (0: the caller uses qml_tensor_matvec). NULL entries: the kind has none
    int             (*mvq_rows_supported)(const qml_tensor_mv_t * p);
    qml_tensor_status_t (*mvq_rows)(const qml_tensor_mv_t * p, cudaStream_t st);
    // a decode step's expert products between qml_tensor_moe_mma_ffn's sorting and its weighted sum (its caller sets it as
    // qml_tensor_moe_ffn_t.products): the bits of the tensor library's kernels. NULL: the kind has none
    qml_tensor_status_t (*moe_products)(const qml_tensor_moe_products_t * p, cudaStream_t st);
} qml_device_ops_t;

//------------------------------------------------------------
//Func : qml_device_ops
//the kernel set of a CUDA device (looked up once per device)
//  in: device — CUDA device index
// out: the set, or NULL when this build has none for the device's generation
//------------------------------------------------------------
QML_API const qml_device_ops_t * qml_device_ops(int device);

//------------------------------------------------------------
//Func : sm100_ops
//the B200 module's set (device)
//  in: none
// out: the set, NULL in a build without sm_100a
//------------------------------------------------------------
const qml_device_ops_t * sm100_ops(void);

//------------------------------------------------------------
//Func : sm90_ops
//the H200 module's set (device)
//  in: none
// out: the set, NULL in a build without sm_90a
//------------------------------------------------------------
const qml_device_ops_t * sm90_ops(void);

//------------------------------------------------------------
//Func : sm89_ops
//the RTX 4090 module's set (device)
//  in: none
// out: the set, NULL in a build without sm_89
//------------------------------------------------------------
const qml_device_ops_t * sm89_ops(void);

//------------------------------------------------------------
//Func : sm80_ops, sm86_ops, sm87_ops, sm110_ops
//the sets of the targets without kernels of their own: their kind's set with the target's values (device/sm80, sm86, sm87, sm110)
//  in: none
// out: the set
//------------------------------------------------------------
const qml_device_ops_t * sm80_ops(void);
const qml_device_ops_t * sm86_ops(void);
const qml_device_ops_t * sm87_ops(void);
const qml_device_ops_t * sm110_ops(void);

#ifdef __cplusplus
}
#endif
