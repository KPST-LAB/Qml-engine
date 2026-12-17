// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// gen/qml_gen_conv.h — 3D convolutions through the cuDNN graph API (cudnn-frontend): fp32 NCDHW tensors, fp32 compute
// with TF32 tensor cores allowed (PyTorch's default for cuDNN convolutions), one plan per shape from the heuristics (the
// engines PyTorch's convolutions get; the legacy cudnnConvolutionForward offers fewer). Internal to the engine (the Wan VAE).
// Built with QML_HAVE_CUDNN only (CMake: cudnn.h, libcudnn and cudnn_frontend.h found); without it every call answers that
// the build has no cuDNN and the declarations stay the same.
#ifndef QML_GEN_CONV_H
#define QML_GEN_CONV_H
#ifdef QML_HAVE_CUDNN
#include <cudnn.h>
#else
typedef struct cudnnContext * cudnnHandle_t;   // the type cudnn.h declares
#endif
#include <stdint.h>
#include <string>

struct vconv;   // opaque: one shape's graph and plan

//------------------------------------------------------------
//Func : vconv_create
//the plan of y = conv(x, w): x [cin][t][h][w], w [cout][cin][kt][kh][kw], padding 0 in time, pt above / pb below in height,
//pw on each side in width (-1: kw / 2), stride 1 in time and `stride` in height and width -> y [cout][t - kt + 1]
//[(h + pt + pb - kh) / stride + 1][(w + 2 pw - kw) / stride + 1]
//  in: h — cuDNN handle; cout, cin, kt, kh, kw; t, hh, w — the input's frames, height, width; pt, pb; out (out); ws_bytes
//      (out) — the workspace it needs; stride; pw
// out: empty, or what failed
//------------------------------------------------------------
std::string vconv_create(cudnnHandle_t h, uint32_t cout, uint32_t cin, uint32_t kt, uint32_t kh, uint32_t kw, uint32_t t, uint32_t hh, uint32_t w, uint32_t pt,
                         uint32_t pb, vconv ** out, int64_t * ws_bytes, uint32_t stride = 1, int32_t pw = -1);

//------------------------------------------------------------
//Func : vconv_run
//  in: c; h (its stream set by the caller); x; w; y; ws — at least the plan's workspace
// out: empty, or what failed
//------------------------------------------------------------
std::string vconv_run(vconv * c, cudnnHandle_t h, const float * x, const float * w, float * y, void * ws);

//------------------------------------------------------------
//Func : vconv_destroy
//  in: c (or NULL)
// out: none
//------------------------------------------------------------
void vconv_destroy(vconv * c);

#endif // QML_GEN_CONV_H
