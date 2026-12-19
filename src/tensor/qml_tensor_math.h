// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
// qml_tensor_math.h — exp and tanh that give the same bits on the GPU and the CPU (qml_serve --expert-host-cpu)
//
// The device's expf uses the hardware's approximate exp2 (MUFU.EX2), whose last bit a CPU cannot reproduce; with
// --expert-host-cpu the experts' activations of the GPU's pairs and of the CPU's pairs must be the same bits (an activation group's
// int8 scale is its largest value / 127: one bit of it moves the down row). These take only IEEE products, sums and
// quotients, each rounded on its own (device: __fmul_rn / __fadd_rn / __fdiv_rn; host: plain operators in a file built with
// -ffp-contract=off). exp: Cody-Waite reduction by ln 2 in two parts and the cephes expf polynomial (about 1 ulp); tanh from
// it.
#ifndef QML_TENSOR_MATH_H
#define QML_TENSOR_MATH_H

#include <cmath>
#include <cstdint>
#include <cstring>

#if defined(__CUDACC__)
#define QML_TM_FN __host__ __device__ __forceinline__
#else
#define QML_TM_FN inline
#endif

QML_TM_FN float tm_mul(float a, float b)
{
#if defined(__CUDA_ARCH__)
    return __fmul_rn(a, b);
#else
    return a * b;
#endif
}
QML_TM_FN float tm_add(float a, float b)
{
#if defined(__CUDA_ARCH__)
    return __fadd_rn(a, b);
#else
    return a + b;
#endif
}
QML_TM_FN float tm_div(float a, float b)
{
#if defined(__CUDA_ARCH__)
    return __fdiv_rn(a, b);
#else
    return a / b;
#endif
}

//------------------------------------------------------------
//Func : exp_portable
//e^x with the same bits on the GPU and the CPU (about 1 ulp from the exact value)
//  in: x
// out: e^x (+inf past 88.72, 0 below -103.97, NaN for NaN)
//------------------------------------------------------------
QML_TM_FN float exp_portable(float x)
{
    if (!(x == x))
        return x;
    if (x > 88.7228394f)
        return INFINITY;
    if (x < -103.972084f)
        return 0.0f;
    const float n = rintf(tm_mul(x, 1.44269504088896341f));
    float r = tm_add(x, tm_mul(n, -0.693359375f));                     // ln 2 in two parts: n times the first exact
    r = tm_add(r, tm_mul(n, 2.12194440e-4f));
    float p = 1.9875691500e-4f;                                          // cephes expf
    p = tm_add(tm_mul(p, r), 1.3981999507e-3f);
    p = tm_add(tm_mul(p, r), 8.3334519073e-3f);
    p = tm_add(tm_mul(p, r), 4.1665795894e-2f);
    p = tm_add(tm_mul(p, r), 1.6666665459e-1f);
    p = tm_add(tm_mul(p, r), 5.0000001201e-1f);
    p = tm_add(tm_add(tm_mul(tm_mul(p, r), r), r), 1.0f);
    int k = static_cast<int>(n);
    if (k > 127)
        p = tm_mul(p, 1.70141183e38f), k -= 127;                         // 2^127
    if (k < -126)
        p = tm_mul(p, 1.17549435e-38f), k += 126;                        // 2^-126
    const uint32_t bits = static_cast<uint32_t>(k + 127) << 23;
    float s;
    memcpy(&s, &bits, 4);
    return tm_mul(p, s);
}

//------------------------------------------------------------
//Func : tanh_portable
//tanh x with the same bits on the GPU and the CPU, from exp_portable: x itself below 2^-12 in size, +-1 past 9,
//else (e^2x - 1) / (e^2x + 1)
//  in: x
// out: tanh x
//------------------------------------------------------------
QML_TM_FN float tanh_portable(float x)
{
    const float a = fabsf(x);
    if (!(a == a) || a < 2.44140625e-4f)
        return x;
    if (a > 9.0f)
        return x > 0.0f ? 1.0f : -1.0f;
    const float t = exp_portable(tm_add(x, x));
    return tm_div(tm_add(t, -1.0f), tm_add(t, 1.0f));
}

//------------------------------------------------------------
//Func : glu_portable
//with --expert-host-cpu (glu<true>, the CPU workers' glu_of): the activation of (gate, up) after their biases by exp_portable /
//tanh_portable and single rounded steps, the same bits on both sides
//  in: act, alpha, limit, beta, value_beta — qml_tensor_moe_dec_t's; g, u
// out: activation
//------------------------------------------------------------
QML_TM_FN float glu_portable(uint32_t act, float alpha, float limit, float beta, float value_beta, float g, float u)
{
    if (act == 1)
    {
        g = fminf(g, limit);
        u = fmaxf(fminf(u, limit), -limit);
        return tm_mul(tm_div(g, tm_add(1.0f, exp_portable(tm_mul(-g, alpha)))), tm_add(1.0f, u));
    }
    if (act == 3)
        return tm_mul(tm_mul(tm_mul(beta, tanh_portable(tm_div(g, beta))), tm_div(1.0f, tm_add(1.0f, exp_portable(-g)))),
                      tm_mul(value_beta, tanh_portable(tm_div(u, value_beta))));
    if (act == 4)                                                    // ReLU^2 of u (Amazon Ergo), no gate; limit > 0: of
    {                                                                //   limit tanh(u / limit) (Mistral 5)
        const float t = fmaxf(limit > 0.0f ? tm_mul(limit, tanh_portable(tm_div(u, limit))) : u, 0.0f);
        return tm_mul(t, t);
    }
    if (act == 2)
    {
        const float t = tanh_portable(tm_mul(tm_mul(0.7978845608028654f, g), tm_add(1.0f, tm_mul(0.044715f, tm_mul(g, g)))));
        return tm_mul(tm_mul(tm_mul(0.5f, g), tm_add(1.0f, t)), u);
    }
    return tm_mul(tm_div(g, tm_add(1.0f, exp_portable(-g))), u);
}

#endif // QML_TENSOR_MATH_H
