// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// qml_platform.h
//
// Compiler/ABI helpers shared by every QML header.
//
// Rules for every struct in this tree:
//   - declared between QML_PACK_BEGIN / QML_PACK_END (pack(1)), so the
//     in-memory layout equals the on-disk / wire layout with no padding.
//   - fields are still ordered widest-first, so most members stay naturally
//     aligned even under pack(1) and unaligned access stays rare.
//   - never take the address of a packed member of width > 1 (use a local
//     copy); GCC warns with -Waddress-of-packed-member.
//   - GPU tensor storage is never a packed struct; packed structs only
//     describe tensors, they do not hold tensor data.

#ifndef QML_PLATFORM_H
#define QML_PLATFORM_H

#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
#include <type_traits>
#endif

//------------------------------------------------------------
//pack(1) region markers
//------------------------------------------------------------
#if defined(_MSC_VER)
#define QML_PACK_BEGIN __pragma(pack(push, 1))
#define QML_PACK_END   __pragma(pack(pop))
#else
#define QML_PACK_BEGIN _Pragma("pack(push, 1)")
#define QML_PACK_END   _Pragma("pack(pop)")
#endif

//------------------------------------------------------------
//compile-time size checks (layout is part of the on-disk format)
//------------------------------------------------------------
#ifdef __cplusplus
#define QML_STATIC_ASSERT(cond, msg) static_assert(cond, msg)
#else
#define QML_STATIC_ASSERT(cond, msg) _Static_assert(cond, msg)
#endif

//------------------------------------------------------------
//C linkage for headers shared by C and C++ translation units
//------------------------------------------------------------
#ifdef __cplusplus
#define QML_EXTERN_C_BEGIN extern "C" {
#define QML_EXTERN_C_END   }
#else
#define QML_EXTERN_C_BEGIN
#define QML_EXTERN_C_END
#endif

//------------------------------------------------------------
//symbol visibility
//------------------------------------------------------------
#if defined(_WIN32)
#define QML_API __declspec(dllexport)
#else
#define QML_API __attribute__((visibility("default")))
#endif

//------------------------------------------------------------
//casts (the one place that says how a cast is written):
//  QML_CAST       a value to another type, void * to an object pointer
//  QML_PTR_CAST   a pointer to another object type or to a byte view
//  QML_CONST_CAST a pointer or reference without its const
//a type with a comma in it (std::map<a, b> *) is given through an alias
//------------------------------------------------------------
#ifdef __cplusplus
#define QML_CAST(T, x)       static_cast<T>(x)
#define QML_PTR_CAST(T, p)   reinterpret_cast<T>(p)
#define QML_CONST_CAST(T, p) const_cast<T>(p)
#else
#define QML_CAST(T, x)       ((T) (x))
#define QML_PTR_CAST(T, p)   ((T) (p))
#define QML_CONST_CAST(T, p) ((T) (p))
#endif

//------------------------------------------------------------
//floating-point values compared exactly, on purpose (a setting left at 0, a stored value read back): the comparison
//is written through these so that an == between computed values still stands out
//------------------------------------------------------------
//(the operands are taken by value: a member of a packed record must not be bound to a reference, and the generated code
//is that of a plain ==; this one function is where gcc's -Wfloat-equal is answered)
#ifdef __cplusplus
#if defined(__GNUC__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wfloat-equal"
#endif
template <class A, class B>
#ifdef __CUDACC__
__host__ __device__
#endif
constexpr bool qml_float_eq(A a, B b)
{
    using C = typename std::common_type<A, B>::type;
    return static_cast<C>(a) == static_cast<C>(b);
}
#if defined(__GNUC__)
#pragma GCC diagnostic pop
#endif
#define QML_FLOAT_EQ(a, b)     qml_float_eq((a), (b))
#define QML_FLOAT_NOT_EQ(a, b) (!qml_float_eq((a), (b)))
#else
#define QML_FLOAT_EQ(a, b)     ((a) == (b))
#define QML_FLOAT_NOT_EQ(a, b) ((a) != (b))
#endif

//------------------------------------------------------------
//format version of every packed on-disk struct in this tree
//------------------------------------------------------------
#define QML_ABI_VERSION 1

#endif // QML_PLATFORM_H
