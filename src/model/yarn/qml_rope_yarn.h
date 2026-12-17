// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// model/yarn/qml_rope_yarn.h — YaRN RoPE as the model's reference computes it (transformers
// _compute_yarn_parameters), for any model whose config uses it; the executor turns it into frequency factors

#ifndef QML_ROPE_YARN_H
#define QML_ROPE_YARN_H

#include "qml/qml_platform.h"

//------------------------------------------------------------
//Func : qml_yarn_corr_dim
//dim of the rotated head whose wavelength makes n_turns turns over the original context (find_correction_dim)
//  in: n_dims — rotated dims; n_ctx_orig — original context; n_turns — turns (beta_fast / beta_slow); base — rope theta
// out: dim (not rounded)
//------------------------------------------------------------
double qml_yarn_corr_dim(int n_dims, int n_ctx_orig, double n_turns, double base);

//------------------------------------------------------------
//Func : qml_yarn_factors
//frequency factors that make a rotation without its own YaRN ramp (theta = scale * pos * base^(-2i / n_dims) / f[i])
//rotate as YaRN with the correction range as computed ("truncate": false): inv_freq[i] = base^(-2i / n_dims)
//(scale (1 - e) + e), e = 1 - ramp(i) between the beta_fast and beta_slow dims, so f[i] = scale / (scale (1 - e) + e)
//  in: n_dims — rotated dims; n_ctx_orig — original context; base, scale — rope theta and 1 / factor
//  in: beta_fast, beta_slow — YaRN turns (32, 1)
//  in: f (out) — n_dims / 2 factors
// out: none
//------------------------------------------------------------
QML_API void qml_yarn_factors(int n_dims, int n_ctx_orig, double base, double scale, double beta_fast, double beta_slow, float * f);

//------------------------------------------------------------
//Func : qml_yarn_factors_ggml
//frequency factors that make a rotation without its own YaRN ramp turn as ggml_rope_ext with its ramp (GGUF YaRN without the
//exact range): the range rounded out to whole dims (floor of the beta_fast dim, ceil of the beta_slow dim, within [0, n_dims - 1]),
//r = ext_factor (1 - clamp((i - lo) / max(0.001, hi - lo), 0, 1)), theta = pos base^(-2i / n_dims) (scale (1 - r) + r), so
//f[i] = scale / (scale (1 - r) + r). The magnitude (ggml's attn_factor times 1 + 0.1 ln(1 / scale)) is the caller's
//  in: n_dims — rotated dims; n_ctx_orig — original context; base, scale — rope theta and 1 / factor; ext_factor
//  in: beta_fast, beta_slow — YaRN turns (32, 1)
//  in: f (out) — n_dims / 2 factors
// out: none
//------------------------------------------------------------
QML_API void qml_yarn_factors_ggml(int n_dims, int n_ctx_orig, double base, double scale, double ext_factor, double beta_fast, double beta_slow, float * f);

#endif // QML_ROPE_YARN_H
