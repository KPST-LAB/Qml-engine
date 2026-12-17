// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// gen/qml_gen_conv.cpp — cuDNN graph convolutions (qml_gen_conv.h)
#include "gen/qml_gen_conv.h"
#include "qml/qml_platform.h"

#ifdef QML_HAVE_CUDNN
#include <cudnn_frontend.h>

#include <memory>
#include <unordered_map>

namespace fe = cudnn_frontend;

namespace
{
enum : int64_t
{
    U_X = 1,
    U_W,
    U_Y
};
} // namespace

//------------------------------------------------------------
//Type : vconv — one shape's graph (its plan built)
//------------------------------------------------------------
struct vconv
{
    std::shared_ptr<fe::graph::Graph> g;
};

//------------------------------------------------------------
//Func : vconv_create
//  in: h; cout, cin, kt, kh, kw; t, hh, w; pt, pb; out (out); ws_bytes (out); stride; pw
// out: empty, or what failed
//------------------------------------------------------------
std::string vconv_create(cudnnHandle_t h, uint32_t cout, uint32_t cin, uint32_t kt, uint32_t kh, uint32_t kw, uint32_t t, uint32_t hh, uint32_t w, uint32_t pt,
                         uint32_t pb, vconv ** out, int64_t * ws_bytes, uint32_t stride, int32_t pw)
{
    *out = nullptr;
    const int64_t PW = pw < 0 ? QML_CAST(int64_t, kw / 2) : QML_CAST(int64_t, pw), S = stride ? stride : 1;
    if (!h || !cout || !cin || !kt || t < kt || !hh || !w || hh + pt + pb < kh || QML_CAST(int64_t, w) + 2 * PW < QML_CAST(int64_t, kw))
        return "convolution shape";
    const int64_t C = cin, T = t, H = hh, W = w, O = cout, TO = t - kt + 1, KT = kt, KH = kh, KW = kw, HO = (H + pt + pb - KH) / S + 1,
                  WO = (W + 2 * PW - KW) / S + 1;
    auto g = std::make_shared<fe::graph::Graph>();
    g->set_io_data_type(fe::DataType_t::FLOAT).set_intermediate_data_type(fe::DataType_t::FLOAT).set_compute_data_type(fe::DataType_t::FLOAT);
    auto X = g->tensor(fe::graph::Tensor_attributes().set_name("X").set_uid(U_X).set_dim({ 1, C, T, H, W }).set_stride({ C * T * H * W, T * H * W, H * W, W, 1 }));
    auto Wt = g->tensor(fe::graph::Tensor_attributes().set_name("W").set_uid(U_W).set_dim({ O, C, KT, KH, KW }).set_stride({ C * KT * KH * KW, KT * KH * KW, KH * KW, KW, 1 }));
    auto opt = fe::graph::Conv_fprop_attributes()
                   .set_pre_padding({ 0, QML_CAST(int64_t, pt), PW })
                   .set_post_padding({ 0, QML_CAST(int64_t, pb), PW })
                   .set_stride({ 1, S, S })
                   .set_dilation({ 1, 1, 1 });
    auto Y = g->conv_fprop(X, Wt, opt);
    Y->set_output(true).set_uid(U_Y).set_dim({ 1, O, TO, HO, WO }).set_stride({ O * TO * HO * WO, TO * HO * WO, HO * WO, WO, 1 });
    std::string why;
    auto bad = [&why](const char * what, fe::error_t e) {
        if (e.is_bad())
            why = std::string(what) + ": " + e.get_message();
        return e.is_bad();
    };
    int64_t ws = 0;
    if (bad("validate", g->validate()) || bad("operation graph", g->build_operation_graph(h)) ||
        bad("execution plans", g->create_execution_plans({ fe::HeurMode_t::A, fe::HeurMode_t::FALLBACK })) || bad("support", g->check_support(h)) ||
        bad("build", g->build_plans(h, fe::BuildPlanPolicy_t::HEURISTICS_CHOICE)) || bad("workspace", g->get_workspace_size(ws)))
        return "cuDNN convolution graph (" + why + ")";
    vconv * c = new vconv();
    c->g = g;
    *out = c, *ws_bytes = ws;
    return "";
}

//------------------------------------------------------------
//Func : vconv_run
//  in: c; h; x; w; y; ws
// out: empty, or what failed
//------------------------------------------------------------
std::string vconv_run(vconv * c, cudnnHandle_t h, const float * x, const float * w, float * y, void * ws)
{
    if (!c || !x || !w || !y)
        return "arguments";
    std::unordered_map<fe::graph::Tensor_attributes::uid_t, void *> pack = { { U_X, const_cast<float *>(x) }, { U_W, const_cast<float *>(w) }, { U_Y, y } };
    fe::error_t e = c->g->execute(h, pack, ws);
    return e.is_bad() ? "cuDNN convolution: " + e.get_message() : "";
}

//------------------------------------------------------------
//Func : vconv_destroy
//  in: c
// out: none
//------------------------------------------------------------
void vconv_destroy(vconv * c)
{
    delete c;
}

#else // QML_HAVE_CUDNN: no cuDNN frontend in this build

//------------------------------------------------------------
//Type : vconv — nothing (no plan can be made)
//------------------------------------------------------------
struct vconv
{
};

//------------------------------------------------------------
//Func : vconv_create
//  in: (unused); out (out) — NULL; ws_bytes (out) — 0
// out: what failed: the build has no cuDNN frontend
//------------------------------------------------------------
std::string vconv_create(cudnnHandle_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, vconv ** out,
                         int64_t * ws_bytes, uint32_t, int32_t)
{
    *out = nullptr, *ws_bytes = 0;
    return "3D convolution: this build has no cuDNN frontend (cudnn_frontend.h not found at configure time)";
}

//------------------------------------------------------------
//Func : vconv_run
//  in: (unused)
// out: what failed: the build has no cuDNN frontend
//------------------------------------------------------------
std::string vconv_run(vconv *, cudnnHandle_t, const float *, const float *, float *, void *)
{
    return "3D convolution: this build has no cuDNN frontend (cudnn_frontend.h not found at configure time)";
}

//------------------------------------------------------------
//Func : vconv_destroy
//  in: c
// out: none
//------------------------------------------------------------
void vconv_destroy(vconv * c)
{
    delete c;
}

#endif // QML_HAVE_CUDNN
