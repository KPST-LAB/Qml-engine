// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
// engine/deepseek41/qml_deepseek41_cpu.h — the job board between the GPU and the CPU expert workers (ds41_h200 --expert-cpu N,
// temporary name); in mapped host memory: the GPU writes the job and then seq, the CPU writes out and then done
#pragma once
#include <cstdint>

#define CX_D 5120
#define CX_I 2304
#define CX_MAX 3072   // pairs (row, chosen expert) a job can carry (--expert-cpu-prefill: a 512-row pass, 6 a row)
#define CX_TMAX 512   // rows of a pass a job can carry
#define CX_DEC_MAX 64     // decode passes that go to the CPU: up to this many pairs
#define CX_DEC_TMAX 16    // and rows
#define CX_BOARDS 2   // job boards the workers watch (--two-batch-overlap: one a half of the pass)

struct cx_job_t
{
    volatile unsigned seq;    // GPU: bumped after the rest of the job is written
    volatile unsigned done;   // CPU: set to seq when out is written
    int n;                    // pairs
    int pad;
    int tok[CX_MAX];          // the pair's row in the pass
    int ram[CX_MAX];          // the expert's RAM slot
    int pair[CX_MAX];         // the pair's index (row * top-k + k): its row of the expert outputs
    float wt[CX_MAX];         // routing weight
    uint8_t xq[CX_TMAX][CX_D];        // the rows' fp8 FFN input
    float xs[CX_TMAX][CX_D / 32];     // and its scales
    uint16_t out[CX_MAX][CX_D];       // bf16 down outputs
};

int cx_start(cx_job_t * const * jobs, int njobs, const uint8_t * ram, long estride, int workers);
void cx_stop();
int cx_spare_cpu();   // a CPU of the set neither the workers nor the calling thread took (-1: none)
