// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
// qml_runner_cpu.h — the CPU expert workers of qml_serve --expert-host-cpu (internal to libqml_runner, 2026-12-11)
//
// The decode kernels post the pairs of the experts the device cache does not hold to a job board in mapped host memory
// (qml_tensor_cpu_job_t); these workers compute them from the experts in host memory (the --expert-host arena) with the call's
// int8 rows: per 32-value group the exact integer sum and the block's scales in fp32 as gdotc / gscale, the groups summed lane
// by lane and in warp_sum's butterfly, the activation (glu), its int8 groups (quant32) and the down rows the same way. So the
// rows equal the device kernels' except where the CPU's expf / tanhf differ from the device's in the last bit and that moves
// an int8 code.
#ifndef QML_RUNNER_CPU_H
#define QML_RUNNER_CPU_H

#include "tensor/qml_tensor.h"

#include <cstdint>
#include <vector>

// one MoE layer as the CPU reads it (host addresses of the experts; host copies of the biases)
struct cpu_layer_t
{
    bool               on = false;                     // a MoE layer whose types the CPU takes
    const uint8_t *    gate = nullptr, * up = nullptr, * down = nullptr;
    uint64_t           gate_nb1 = 0, gate_nb2 = 0, up_nb1 = 0, up_nb2 = 0, down_nb1 = 0, down_nb2 = 0;
    int                gate_type = 0, up_type = 0, down_type = 0;
    uint32_t           F = 0;                          // expert FFN width
    std::vector<float> gate_b, up_b, down_b;           // [n_expert][F], [n_expert][F], [n_expert][E] or empty
    uint32_t           act = 0;                        // qml_tensor_moe_dec_t.act and its parameters
    float              alpha = 0.f, limit = 0.f, beta = 0.f, value_beta = 0.f;
};

struct cpu_pool_t;

//------------------------------------------------------------
//Func : cpu_type_ok
//  in: type — QML_TENSOR_T_*
// out: true when the CPU workers decode it (Q4_0, Q8_0, MXFP4, Q3_K, Q4_K, Q5_K, Q6_K)
//------------------------------------------------------------
bool cpu_type_ok(int type);

//------------------------------------------------------------
//Func : cpu_pool_start
//starts the workers: one thread per CPU, on the CPUs of the GPU's NUMA node that the process may use (the last ones of them),
//each spinning on the board's seq while jobs come (sleeping in short steps after a quiet while)
//  in: job — the board (host address); n_expert; E; layers — every layer (index = cache_key0 / n_expert); workers; gpu — CUDA
//      device index (its NUMA node)
// out: the pool, NULL when no thread started
//------------------------------------------------------------
cpu_pool_t * cpu_pool_start(qml_tensor_cpu_job_t * job, uint32_t n_expert, uint32_t E, std::vector<cpu_layer_t> layers, uint32_t workers, int gpu);

//------------------------------------------------------------
//Func : cpu_pool_stop
//  in: c — the pool (NULL: nothing)
// out: none (the threads joined)
//------------------------------------------------------------
void cpu_pool_stop(cpu_pool_t * c);

#endif // QML_RUNNER_CPU_H
