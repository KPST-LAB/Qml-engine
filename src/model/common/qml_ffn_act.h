// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// model/common/qml_ffn_act.h — the gated FFN activations of the supported models, one place for their constants
//   QML_FFN_SWIGLU      silu(gate) * up (Llama, Qwen, DeepSeek, ...)
//   QML_FFN_GEGLU       gelu(gate) * up (Gemma)
//   QML_FFN_SWIGLU_OAI  gpt-oss: gate clamped to limit, up to [-limit, limit], gate * sigmoid(alpha gate) * (up + 1)
//   QML_FFN_SITUGLU     Raon-1 mini: act_beta tanh(gate / act_beta) sigmoid(gate) * act_value_beta tanh(up / act_value_beta)

#ifndef QML_FFN_ACT_H
#define QML_FFN_ACT_H

#define QML_SWIGLU_OAI_ALPHA 1.702f
#define QML_SWIGLU_OAI_LIMIT 7.0f

#endif // QML_FFN_ACT_H
