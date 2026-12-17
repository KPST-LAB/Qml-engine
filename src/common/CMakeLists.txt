# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
# src/common/CMakeLists.txt — libqml_common (split from src/CMakeLists.txt 2026-12-14; the layers: src/CMakeLists.txt)

# CPU extension tiers (common/cpu): a tier's file is built only when this compiler accepts its
# instructions; the binary then picks the widest tier the running CPU supports
include(CheckCXXSourceCompiles)
set(QML_CPU_SOURCES cpu/qml_cpu.cpp cpu/qml_cpu_scalar.cpp)
set(QML_CPU_DEFS "")
if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
    check_cxx_source_compiles("
        #include <nmmintrin.h>
        #include <wmmintrin.h>
        __attribute__((target(\"sse4.2,pclmul\"))) unsigned long long f(unsigned long long c, long long k)
        { return _mm_crc32_u64(c, (unsigned long long) _mm_cvtsi128_si64(_mm_clmulepi64_si128(_mm_cvtsi64_si128(k), _mm_cvtsi64_si128(k), 0))); }
        int main() { return (int) f(1, 2); }" QML_CPU_CC_SSE42)
    check_cxx_source_compiles("
        #include <immintrin.h>
        __attribute__((target(\"avx2\"))) int f(const char * p) { return _mm256_movemask_epi8(_mm256_loadu_si256((const __m256i *) p)); }
        int main() { char b[32] = { 0 }; return f(b); }" QML_CPU_CC_AVX2)
    check_cxx_source_compiles("
        #include <immintrin.h>
        __attribute__((target(\"avx512f,avx512bw,avx512vl,vpclmulqdq\"))) int f(const char * p)
        {
            __m512i x = _mm512_loadu_si512(p);
            x = _mm512_clmulepi64_epi128(x, x, 0x11);
            return (int) _mm512_movepi8_mask(x) + (int) _mm512_reduce_max_ps(_mm512_castsi512_ps(x));
        }
        int main() { char b[64] = { 0 }; return f(b); }" QML_CPU_CC_AVX512)
    if(QML_CPU_CC_SSE42)
        list(APPEND QML_CPU_SOURCES cpu/qml_cpu_sse42.cpp)
        list(APPEND QML_CPU_DEFS QML_CPU_HAVE_SSE42)
        if(QML_CPU_CC_AVX2)
            list(APPEND QML_CPU_SOURCES cpu/qml_cpu_avx2.cpp)
            list(APPEND QML_CPU_DEFS QML_CPU_HAVE_AVX2)
            if(QML_CPU_CC_AVX512)
                list(APPEND QML_CPU_SOURCES cpu/qml_cpu_avx512.cpp)
                list(APPEND QML_CPU_DEFS QML_CPU_HAVE_AVX512)
            endif()
        endif()
    endif()
endif()
if(CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|arm64")
    check_cxx_source_compiles("
        #include <arm_acle.h>
        #include <arm_neon.h>
        __attribute__((target(\"+crc+aes\"))) unsigned f(unsigned c, unsigned long long k)
        { poly128_t p = vmull_p64((poly64_t) c, (poly64_t) k); return __crc32cd(c, (unsigned long long) vgetq_lane_u64(vreinterpretq_u64_p128(p), 0)); }
        int main() { return (int) f(1, 2); }" QML_CPU_CC_ARMV8)
    if(QML_CPU_CC_ARMV8)
        list(APPEND QML_CPU_SOURCES cpu/qml_cpu_armv8.cpp)
        list(APPEND QML_CPU_DEFS QML_CPU_HAVE_ARMV8)
    endif()
endif()
message(STATUS "qml CPU tiers built: scalar ${QML_CPU_DEFS}")
set_source_files_properties(cpu/qml_cpu.cpp PROPERTIES COMPILE_DEFINITIONS "${QML_CPU_DEFS}")


add_library(qml_common_obj OBJECT
    ${QML_CPU_SOURCES}
    qml_env.cpp
    qml_common.cpp
    qml_status.cpp
    qml_text.cpp
    qml_yaml.cpp
    qml_hash.cpp
    qml_identity.cpp
    qml_json.cpp
    qml_unicode.cpp
)
target_include_directories(qml_common_obj PUBLIC
    ${LMDB_INCLUDE}
    ${PROJECT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/include
)
target_link_libraries(qml_common_obj PUBLIC OpenSSL::Crypto Threads::Threads)
add_library(qml_common SHARED)
target_link_libraries(qml_common PUBLIC qml_common_obj)
