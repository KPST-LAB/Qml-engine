// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// model/qml_arch.cpp — which architecture has its own hooks (qml_arch.h)

#include "model/qml_arch.h"

//------------------------------------------------------------
//Func : qml_arch_ops
//  in: arch — qml_arch_t
// out: the architecture's table, or the shared one (no hooks)
//------------------------------------------------------------
const qml_arch_ops_t * qml_arch_ops(uint16_t arch)
{
    static const qml_arch_ops_t k_shared = { "shared", nullptr, nullptr };
    switch (arch)
    {
    case QML_ARCH_GPT_OSS:
        return qml_arch_gpt_oss_ops();
    default:
        return &k_shared;
    }
}
