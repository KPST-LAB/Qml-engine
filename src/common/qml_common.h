// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// common/qml_common.h
//
// Internal helpers shared by every module (not part of the public API):
// error detail, logging, hashes. Implementations in common/*.cpp.

#ifndef QML_COMMON_H
#define QML_COMMON_H

#include "qml/qml_types.h"

QML_EXTERN_C_BEGIN

//------------------------------------------------------------
//Func : qml_error_set
//records the per-thread error detail returned by qml_last_error_detail()
//  in: st — status being returned (passed through)
//  in: fmt, ... — printf-style detail (file path, SQL error, CUDA error)
// out: st
//------------------------------------------------------------
QML_API qml_status_t qml_error_set(qml_status_t st, const char * fmt, ...)
    __attribute__((format(printf, 2, 3)));

//------------------------------------------------------------
//Func : qml_error_clear
//clears the per-thread error detail
//  in: (none)
// out: none
//------------------------------------------------------------
QML_API void qml_error_clear(void);

//------------------------------------------------------------
//Type : qml_log_level_t
//------------------------------------------------------------
typedef enum
{
    QML_LOG_DEBUG = 0,
    QML_LOG_INFO  = 1,
    QML_LOG_WARN  = 2,
    QML_LOG_ERROR = 3,
} qml_log_level_t;

//------------------------------------------------------------
//Func : qml_log
//writes "[qml][<tag>] message" to stderr when level >= QML_LOG_LEVEL (default INFO); one write per line
//  in: level — qml_log_level_t
//  in: tag — module tag
//  in: fmt, ... — message
// out: none
//------------------------------------------------------------
QML_API void qml_log(qml_log_level_t level, const char * tag, const char * fmt, ...)
    __attribute__((format(printf, 3, 4)));

#define QML_FNV1A64_INIT 0xcbf29ce484222325ull

//------------------------------------------------------------
//Func : qml_fnv1a64
//64-bit FNV-1a
//  in: seed — QML_FNV1A64_INIT, or a previous hash for chaining
//  in: data, n — bytes
// out: hash
//------------------------------------------------------------
QML_API uint64_t qml_fnv1a64(uint64_t seed, const void * data, size_t n);

//------------------------------------------------------------
//Func : qml_crc32c
//CRC-32C (Castagnoli); SSE4.2 crc32 instruction when the CPU has it, byte table otherwise
//  in: seed — 0 to start, or a previous result for chaining
//  in: data, n — bytes
// out: crc
//------------------------------------------------------------
QML_API uint32_t qml_crc32c(uint32_t seed, const void * data, size_t n);

//------------------------------------------------------------
//Type : qml_sha256_t (not packed: opaque state, one per thread of use)
//------------------------------------------------------------
typedef struct qml_sha256_state qml_sha256_t;

//------------------------------------------------------------
//Func : qml_sha256_new
//starts an incremental SHA-256 (one state per thread of use)
//  in: (none)
// out: state; finish with qml_sha256_final
//------------------------------------------------------------
QML_API qml_sha256_t * qml_sha256_new(void);

//------------------------------------------------------------
//Func : qml_sha256_update
//adds bytes
//  in: h — state
//  in: data, n — bytes
// out: none
//------------------------------------------------------------
QML_API void           qml_sha256_update(qml_sha256_t * h, const void * data, size_t n);

//------------------------------------------------------------
//Func : qml_sha256_final
//writes the digest and frees the state
//  in: h — state (invalid afterwards)
//  in: out (out) — 32 bytes
// out: none
//------------------------------------------------------------
QML_API void           qml_sha256_final(qml_sha256_t * h, uint8_t out[32]);  // also frees h

//------------------------------------------------------------
//Func : qml_sha256
//one-shot SHA-256
//  in: data, n — bytes
//  in: out (out) — 32 bytes
// out: none
//------------------------------------------------------------
QML_API void           qml_sha256(const void * data, size_t n, uint8_t out[32]);

//------------------------------------------------------------
//Func : qml_hex
//lower-case hex encoding
//  in: data, n — bytes
//  in: out (out) — 2n + 1 bytes, NUL-terminated
// out: none
//------------------------------------------------------------
void qml_hex(const uint8_t * data, size_t n, char * out);

//------------------------------------------------------------
//Func : qml_bf16_round
//a float rounded to bf16 (nearest, ties to even) and back, as a tensor cast to bfloat16
//  in: f
// out: the rounded float
//------------------------------------------------------------
QML_API float qml_bf16_round(float f);

//------------------------------------------------------------
//Func : qml_noise_normal
//the engine's standard normal noise of a seed: splitmix64 then Box-Muller in double (the same seed gives the same values;
//flow matching VLA, image generation)
//  in: seed; n — values; out (out) — n floats
// out: none
//------------------------------------------------------------
QML_API void qml_noise_normal(uint64_t seed, size_t n, float * out);

QML_EXTERN_C_END

#ifdef __cplusplus
#include <string>
#include <vector>

//------------------------------------------------------------
//Type : qml_log_line_t — one line qml_log wrote, kept in the process' recent log (the last 4,096 lines)
//------------------------------------------------------------
struct qml_log_line_t
{
    uint64_t    seq;      // 1, 2, ... in writing order
    int64_t     us;       // wall clock, microseconds since the epoch
    uint8_t     level;    // qml_log_level_t
    std::string tag;      // module
    std::string text;     // message (Bearer tokens masked)
};

//------------------------------------------------------------
//Func : qml_log_recent
//lines of the recent log after a sequence number, oldest first
//  in: after — last seq the caller has (0 = from the oldest kept); min_level — qml_log_level_t; tag — module ("" = any)
//  in: limit — most lines; out (out) — lines
// out: the newest seq written so far (a caller resumes from it when no line matched)
//------------------------------------------------------------
QML_API uint64_t qml_log_recent(uint64_t after, int min_level, const std::string & tag, size_t limit, std::vector<qml_log_line_t> * out);

//------------------------------------------------------------
//Func : qml_file_read
//a whole file into a string (its earlier contents replaced)
//  in: path; out (out) — the bytes
// out: true when read
//------------------------------------------------------------
QML_API bool qml_file_read(const std::string & path, std::string & out);

//------------------------------------------------------------
//Func : qml_png_encode
//RGB bytes as a PNG (8-bit RGB, deflate stored blocks: no compression library in the engine)
//  in: rgb — h rows of w RGB pixels; w, h
// out: the PNG file's bytes
//------------------------------------------------------------
QML_API std::string qml_png_encode(const uint8_t * rgb, uint32_t w, uint32_t h);
#endif

#if defined(__linux__) && defined(__GLIBC__) && __GLIBC__ == 2 && __GLIBC_MINOR__ < 34
// glibc before 2.34 (Ubuntu 20.04) has no posix_spawn_file_actions_addclosefrom_np: the same made of one close action per
// descriptor open now (the child's close of one already closed is not an error in glibc's posix_spawn). A descriptor
// another thread opens between this call and the spawn without O_CLOEXEC is not closed, unlike glibc 2.34's action.
#include <dirent.h>
#include <spawn.h>
#include <stdlib.h>
//------------------------------------------------------------
//Func : posix_spawn_file_actions_addclosefrom_np
//close actions for every descriptor >= from open in this process now (glibc 2.34's function, for older glibc)
//  in: fa — file actions; from — lowest descriptor to close
// out: 0, or the error of opening /proc/self/fd or of adding an action
//------------------------------------------------------------
static inline int posix_spawn_file_actions_addclosefrom_np(posix_spawn_file_actions_t * fa, int from)
{
    DIR * d = opendir("/proc/self/fd");
    if (!d)
        return -1;
    int rc = 0, own = dirfd(d);
    for (struct dirent * e = readdir(d); e && rc == 0; e = readdir(d))
    {
        if (e->d_name[0] < '0' || e->d_name[0] > '9')
            continue;
        int fd = atoi(e->d_name);
        if (fd >= from && fd != own)
            rc = posix_spawn_file_actions_addclose(fa, fd);
    }
    closedir(d);
    return rc;
}
#endif

#endif // QML_COMMON_H
