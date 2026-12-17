// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// common/cpu/qml_cpu.cpp — tier detection and choice (see qml_cpu.h)

#include "common/cpu/qml_cpu_internal.h"
#include "common/qml_env.h"

#include <cstdlib>
#include <cstring>

#if defined(__x86_64__)
#include <cpuid.h>
#endif
#if defined(__aarch64__)
#include <sys/auxv.h>
#include <asm/hwcap.h>
#endif

namespace
{
#if defined(__x86_64__)
//------------------------------------------------------------
//Func : cpuid7
//  in: reg — 1 = EBX, 2 = ECX, 3 = EDX of CPUID leaf 7 sub-leaf 0
// out: the register (0 when the leaf is missing)
//------------------------------------------------------------
uint32_t cpuid7(int reg)
{
    unsigned a = 0, b = 0, c = 0, d = 0;
    if (!__get_cpuid_count(7, 0, &a, &b, &c, &d))
        return 0;
    return reg == 1 ? b : reg == 2 ? c : d;
}
#endif

//------------------------------------------------------------
//Func : supported
//can this CPU (and OS) run a tier? libgcc's __builtin_cpu_supports also
//checks that the OS saves the AVX / AVX-512 register state (XCR0)
//  in: tier — qml_cpu_tier_t
// out: true when it can
//------------------------------------------------------------
bool supported(int tier)
{
#if defined(__x86_64__)
    switch (tier)
    {
    case QML_CPU_SCALAR:
        return true;
    case QML_CPU_SSE42:
        return __builtin_cpu_supports("sse4.2") && __builtin_cpu_supports("pclmul");
    case QML_CPU_AVX2:
    {
        unsigned a = 0, b = 0, c = 0, d = 0;   // F16C from CPUID leaf 1 ECX: GCC before 11 has no "f16c" for __builtin_cpu_supports
        bool f16c = __get_cpuid(1, &a, &b, &c, &d) && (c & bit_F16C);
        return supported(QML_CPU_SSE42) && __builtin_cpu_supports("avx2") && __builtin_cpu_supports("bmi2") && f16c;
    }
    case QML_CPU_AVX512:
        return supported(QML_CPU_AVX2) && __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw") &&
               __builtin_cpu_supports("avx512vl") && (cpuid7(2) & (1u << 10));          // VPCLMULQDQ
    default:
        return false;
    }
#elif defined(__aarch64__)
    // the CRC32C instructions and PMULL (the kernel's hardware capability bits)
    const unsigned long hw = getauxval(AT_HWCAP);
    return tier == QML_CPU_SCALAR || (tier == QML_CPU_ARMV8 && (hw & HWCAP_CRC32) && (hw & HWCAP_PMULL));
#else
    return tier == QML_CPU_SCALAR;
#endif
}

//------------------------------------------------------------
//Func : built
//  in: tier — qml_cpu_tier_t
// out: the tier's table, NULL when its file is not in this build
//------------------------------------------------------------
const qml_cpu_ops_t * built(int tier)
{
    switch (tier)
    {
    case QML_CPU_SCALAR:
        return &k_qml_cpu_scalar;
#ifdef QML_CPU_HAVE_SSE42
    case QML_CPU_SSE42:
        return &k_qml_cpu_sse42;
#endif
#ifdef QML_CPU_HAVE_ARMV8
    case QML_CPU_ARMV8:
        return &k_qml_cpu_armv8;
#endif
#ifdef QML_CPU_HAVE_AVX2
    case QML_CPU_AVX2:
        return &k_qml_cpu_avx2;
#endif
#ifdef QML_CPU_HAVE_AVX512
    case QML_CPU_AVX512:
        return &k_qml_cpu_avx512;
#endif
    default:
        return nullptr;
    }
}

//------------------------------------------------------------
//Func : limit_from_env
//  in: (none)
// out: highest tier allowed by QML_CPU (QML_CPU_AVX512 when unset or unknown)
//------------------------------------------------------------
int limit_from_env()
{
    const char * v = qml_env_get(QML_ENV_CPU);
    if (!v)
        return QML_CPU_AVX512;
    static const char * const k_names[] = { "scalar", "sse42", "avx2", "avx512" };
    for (int t = 0; t < QML_CPU_N_TIERS; t++)
        if (!strcmp(v, k_names[t]))
            return t;
    if (!strcmp(v, "armv8"))
        return QML_CPU_ARMV8;
    return QML_CPU_AVX512;
}

//------------------------------------------------------------
//Func : choose
//  in: (none)
// out: the widest built and supported tier at or below the QML_CPU limit
//------------------------------------------------------------
const qml_cpu_ops_t * choose()
{
    for (int t = limit_from_env(); t > QML_CPU_SCALAR; t--)
        if (built(t) && supported(t))
            return built(t);
    return &k_qml_cpu_scalar;
}
} // namespace

//------------------------------------------------------------
//Func : qml_cpu_ops
//  in: (none)
// out: chosen table (once)
//------------------------------------------------------------
const qml_cpu_ops_t * qml_cpu_ops(void)
{
    static const qml_cpu_ops_t * ops = choose();
    return ops;
}

//------------------------------------------------------------
//Func : qml_cpu_ops_tier
//  in: tier — qml_cpu_tier_t
// out: table, NULL when not built or not supported
//------------------------------------------------------------
const qml_cpu_ops_t * qml_cpu_ops_tier(int tier)
{
    if (tier < 0 || tier >= QML_CPU_N_TIERS || !supported(tier))
        return nullptr;
    return built(tier);
}

//------------------------------------------------------------
//Func : qml_cpu_info
//  in: out (out) — detection and choice
// out: none
//------------------------------------------------------------
void qml_cpu_info(qml_cpu_info_t * out)
{
    memset(out, 0, sizeof *out);
    for (int t = 0; t < QML_CPU_N_TIERS; t++)
    {
        out->built[t] = built(t) ? 1 : 0;
        out->supported[t] = supported(t) ? 1 : 0;
    }
    out->chosen = qml_cpu_ops()->tier;
#if defined(__x86_64__)
    out->has_vaes = (cpuid7(2) >> 9) & 1;
    out->has_sha_ni = (cpuid7(1) >> 29) & 1;
    out->has_amx = (cpuid7(3) >> 24) & 1;
#endif
}
