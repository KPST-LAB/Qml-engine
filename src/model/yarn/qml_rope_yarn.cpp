// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// model/yarn/qml_rope_yarn.cpp — see qml_rope_yarn.h

#include "model/yarn/qml_rope_yarn.h"

#include <algorithm>
#include <cmath>

//------------------------------------------------------------
//Func : qml_yarn_corr_dim
//  in: n_dims; n_ctx_orig; n_turns; base
// out: dim
//------------------------------------------------------------
double qml_yarn_corr_dim(int n_dims, int n_ctx_orig, double n_turns, double base)
{
    return n_dims * std::log(n_ctx_orig / (n_turns * 2.0 * M_PI)) / (2.0 * std::log(base));
}

//------------------------------------------------------------
//Func : qml_yarn_factors
//  in: n_dims; n_ctx_orig; base, scale; beta_fast, beta_slow; f (out)
// out: none
//------------------------------------------------------------
void qml_yarn_factors(int n_dims, int n_ctx_orig, double base, double scale, double beta_fast, double beta_slow, float * f)
{
    double lo = std::max(0.0, qml_yarn_corr_dim(n_dims, n_ctx_orig, beta_fast, base));
    double hi = std::min(QML_CAST(double, n_dims) - 1, qml_yarn_corr_dim(n_dims, n_ctx_orig, beta_slow, base));
    if (QML_FLOAT_EQ(hi, lo))
        hi += 0.001;                                           // as transformers linear_ramp_factor
    for (int i = 0; i < n_dims / 2; i++)
    {
        const double ramp = std::min(1.0, std::max(0.0, (i - lo) / (hi - lo)));
        const double e = 1.0 - ramp;                           // share of the original (extrapolated) frequency
        f[i] = QML_CAST(float, scale / (scale * (1.0 - e) + e));
    }
}

//------------------------------------------------------------
//Func : qml_yarn_factors_ggml
//  in: n_dims; n_ctx_orig; base, scale; ext_factor; beta_fast, beta_slow; f (out)
// out: none
//------------------------------------------------------------
void qml_yarn_factors_ggml(int n_dims, int n_ctx_orig, double base, double scale, double ext_factor, double beta_fast, double beta_slow, float * f)
{
    // ggml_rope_yarn_corr_dims and rope_yarn_ramp in float, as ggml computes them
    const float lo = std::max(0.0f, floorf(QML_CAST(float, qml_yarn_corr_dim(n_dims, n_ctx_orig, beta_fast, base))));
    const float hi = std::min(QML_CAST(float, n_dims - 1), ceilf(QML_CAST(float, qml_yarn_corr_dim(n_dims, n_ctx_orig, beta_slow, base))));
    for (int i = 0; i < n_dims / 2; i++)
    {
        const float y = (QML_CAST(float, i) - lo) / std::max(0.001f, hi - lo);
        const float r = (1.0f - std::min(1.0f, std::max(0.0f, y))) * QML_CAST(float, ext_factor);
        f[i] = QML_CAST(float, scale / (scale * (1.0 - QML_CAST(double, r)) + QML_CAST(double, r)));
    }
}
