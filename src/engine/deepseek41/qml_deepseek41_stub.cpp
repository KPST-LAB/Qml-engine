// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// engine/deepseek41/qml_deepseek41_stub.cpp — builds without sm_90 kernels: the DeepSeek-V4.1 executor refuses to open
#include "engine/deepseek41/qml_deepseek41.h"

int deepseek41_open(const deepseek41_opts_t &, std::string & err)
{
    err = "DeepSeek-V4.1: this build has no sm_90a kernels (CMAKE_CUDA_ARCHITECTURES 90)";
    return -1;
}

int deepseek41_forward(const deepseek41_seq_t *, int, float *, int32_t *, bool, std::string & err)
{
    err = "DeepSeek-V4.1: not open";
    return -1;
}

size_t deepseek41_state_bytes()
{
    return 0;
}

int deepseek41_state_save(int, int, void *, size_t)
{
    return -1;
}

int deepseek41_turn_start(int)
{
    return -1;
}

int deepseek41_rewind(int)
{
    return -1;
}

int deepseek41_spec_step(int, int, int32_t, const int32_t *, int32_t *, int32_t *, std::string & err)
{
    err = "DeepSeek-V4.1: not open";
    return -1;
}

int deepseek41_state_load(int, const void *, size_t)
{
    return -1;
}

int deepseek41_state_copy(int, int)
{
    return -1;
}

int deepseek41_vocab()
{
    return 0;
}

void deepseek41_close()
{
}
