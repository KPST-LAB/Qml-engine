// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// model/except/qml_except_oss.cpp — see qml_except_oss.h

#include "model/except/qml_except_oss.h"

//------------------------------------------------------------
//Func : qml_except_oss_final_end
//  in: ids; gen, n; tok
// out: true for the "<|end|>" that closes a final-channel message
//------------------------------------------------------------
bool qml_except_oss_final_end(const int32_t * ids, const qml_token_rec_t * gen, size_t n, int32_t tok)
{
    if (ids[QML_OSS_END] < 0 || ids[QML_OSS_CHANNEL] < 0 || ids[QML_OSS_MESSAGE] < 0 || ids[QML_OSS_FINAL] < 0 ||
        tok != ids[QML_OSS_END])
        return false;
    size_t i = n;
    while (i > 0 && gen[i - 1].token_id != ids[QML_OSS_START])
        i--;
    for (size_t k = i; k + 1 < n; k++)
    {
        if (gen[k].token_id == ids[QML_OSS_MESSAGE])
            return false;                                     // the header ended without the final channel
        if (gen[k].token_id == ids[QML_OSS_CHANNEL] && gen[k + 1].token_id == ids[QML_OSS_FINAL])
            return true;
    }
    return false;
}
