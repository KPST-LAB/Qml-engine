// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// common/qml_status.cpp — status text, per-thread error detail, logging.

#include "common/qml_common.h"
#include "common/qml_env.h"

#include <algorithm>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <strings.h>
#include <ctime>
#include <mutex>
#include <sys/time.h>
#include <unistd.h>

namespace
{
thread_local char t_detail[1024];
thread_local char t_status_buf[96];

const char * const k_code_names[] =
{
    "OK", "GENERIC", "INVALID_ARG", "NO_MEMORY", "IO", "FORMAT", "UNSUPPORTED", "NOT_FOUND",
    "MISMATCH", "BUSY", "DENIED", "QUOTA", "INTEGRITY", "SHORT_BUFFER", "ABI", "STATE", "CANCELLED",
    "TOO_LARGE",
};

const char * const k_module_names[] =
{
    "", "model", "tokenizer", "exec", "kvsched", "materializer", "backend", "sched", "session",
    "state", "iskv", "store", "persist", "window", "retrieval", "tenant", "control", "interop",
    "server", "bus", "ext", "graph", "tools", "shared", "train_expert",
};

//------------------------------------------------------------
//Func : log_threshold
//minimum level printed, read once from QML_LOG_LEVEL
//  in: (none)
// out: level (default QML_LOG_INFO)
//------------------------------------------------------------
int log_threshold()
{
    static int level = -1;
    if (level < 0)
    {
        // a number (0 debug .. 3 error) or its name; before 2026-10-31 a name was read as 0 (debug)
        const char * e = qml_env_get(QML_ENV_LOG_LEVEL);
        level = QML_LOG_INFO;
        static const char * const k_names[] = {"debug", "info", "warn", "error"};
        if (e && ((*e >= '0' && *e <= '9') || *e == '-'))
            level = atoi(e);                                    // as before: a number is taken as it is
        else if (e)
            for (int k = 0; k <= QML_LOG_ERROR; k++)
                if (!strcasecmp(e, k_names[k]) || (k == QML_LOG_WARN && !strcasecmp(e, "warning")))
                    level = k;
    }
    return level;
}
} // namespace

//------------------------------------------------------------
//Func : qml_status_str
//text for a status code (qml_types.h)
//  in: st — status
// out: static text; module-tagged errors use a thread-local buffer; never NULL
//------------------------------------------------------------
extern "C" const char * qml_status_str(qml_status_t st)
{
    if (st == QML_OK)      return "QML_OK";
    if (st == QML_PENDING) return "QML_PENDING";
    if (st == QML_TIMEOUT) return "QML_TIMEOUT";
    if (st == QML_EMPTY)   return "QML_EMPTY";
    if (st > 0)            return "QML_INFO_UNKNOWN";
    int32_t code = QML_STATUS_CODE(st), mod = QML_STATUS_MODULE(st);
    const char * cname = (code > 0 && code < QML_CAST(int32_t, sizeof(k_code_names) / sizeof(*k_code_names)))
                         ? k_code_names[code] : "MODULE_SPECIFIC";
    const char * mname = (mod >= 0 && mod < QML_CAST(int32_t, sizeof(k_module_names) / sizeof(*k_module_names)))
                         ? k_module_names[mod] : "?";
    if (mod == 0)
        snprintf(t_status_buf, sizeof t_status_buf, "QML_ERR_%s", cname);
    else
        snprintf(t_status_buf, sizeof t_status_buf, "QML_ERR_%s in %s (code %d)", cname, mname, code);
    return t_status_buf;
}

//------------------------------------------------------------
//Func : qml_last_error_detail
//per-thread detail of the last error
//  in: (none)
// out: NUL-terminated text, "" if none
//------------------------------------------------------------
extern "C" const char * qml_last_error_detail(void)
{
    return t_detail;
}

//------------------------------------------------------------
//Func : qml_error_set
//records the per-thread error detail
//  in: st — status passed through
//  in: fmt, ... — printf-style detail
// out: st
//------------------------------------------------------------
extern "C" qml_status_t qml_error_set(qml_status_t st, const char * fmt, ...)
{
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(t_detail, sizeof t_detail, fmt, ap);
    va_end(ap);
    return st;
}

//------------------------------------------------------------
//Func : qml_error_clear
//clears the per-thread error detail
//  in: (none)
// out: none
//------------------------------------------------------------
extern "C" void qml_error_clear(void)
{
    t_detail[0] = '\0';
}

//------------------------------------------------------------
//Func : qml_log
//writes one line to stderr with a single write(), so lines of different threads do not interleave
//  in: level — qml_log_level_t
//  in: tag — module tag
//  in: fmt, ... — message
// out: none
//------------------------------------------------------------
namespace
{
//------------------------------------------------------------
//Type : log_ring_t — the recent log (qml_log_recent)
//------------------------------------------------------------
const size_t k_log_keep = 4096;
struct log_ring_t
{
    std::mutex                  mu;
    std::vector<qml_log_line_t> v = std::vector<qml_log_line_t>(k_log_keep);
    uint64_t                    seq = 0;
};

//------------------------------------------------------------
//Func : log_ring
// out: the process' ring
//------------------------------------------------------------
log_ring_t & log_ring()
{
    static log_ring_t r;
    return r;
}

//------------------------------------------------------------
//Func : mask_bearer
//  in: s (in/out) — text; the token after "Bearer " replaced by "***"
// out: none
//------------------------------------------------------------
void mask_bearer(std::string & s)
{
    for (size_t p = s.find("Bearer "); p != std::string::npos; p = s.find("Bearer ", p + 7))
    {
        size_t e = p + 7;
        while (e < s.size() && s[e] != ' ' && s[e] != '\n' && s[e] != '"' && s[e] != ',')
            e++;
        s.replace(p + 7, e - (p + 7), "***");
    }
}
} // namespace

extern "C" void qml_log(qml_log_level_t level, const char * tag, const char * fmt, ...)
{
    if (QML_CAST(int, level) < log_threshold())
        return;
    static const char * const names[] = { "DEBUG", "INFO", "WARN", "ERROR" };
    char line[2048];
    int n = snprintf(line, sizeof line, "[qml][%s] %s: ", tag, names[level & 3]);
    const int body = n;
    va_list ap;
    va_start(ap, fmt);
    n += vsnprintf(line + n, sizeof line - QML_CAST(size_t, n) - 1, fmt, ap);
    va_end(ap);
    if (n > QML_CAST(int, sizeof line) - 2) n = QML_CAST(int, sizeof line) - 2;
    // the recent log (GET /v1/qml/logs)
    {
        struct timeval tv;
        gettimeofday(&tv, nullptr);
        log_ring_t & r = log_ring();
        std::lock_guard<std::mutex> g(r.mu);
        qml_log_line_t & x = r.v[(r.seq % k_log_keep)];
        x.seq = ++r.seq;
        x.us = QML_CAST(int64_t, tv.tv_sec) * 1000000 + tv.tv_usec;
        x.level = QML_CAST(uint8_t, level & 3);
        x.tag = tag ? tag : "";
        x.text.assign(line + body, QML_CAST(size_t, n - body));
        mask_bearer(x.text);
    }
    line[n++] = '\n';
    ssize_t w = write(2, line, QML_CAST(size_t, n));   // one write per line: lines from threads do not interleave
    (void) w;
}

//------------------------------------------------------------
//Func : qml_log_recent
//  in: after; min_level; tag; limit; out (out)
// out: newest seq
//------------------------------------------------------------
uint64_t qml_log_recent(uint64_t after, int min_level, const std::string & tag, size_t limit, std::vector<qml_log_line_t> * out)
{
    log_ring_t & r = log_ring();
    std::lock_guard<std::mutex> g(r.mu);
    const uint64_t oldest = r.seq > k_log_keep ? r.seq - k_log_keep + 1 : 1;
    for (uint64_t q = std::max(after + 1, oldest); q <= r.seq && out->size() < limit; q++)
    {
        const qml_log_line_t & x = r.v[((q - 1) % k_log_keep)];
        if (QML_CAST(int, x.level) >= min_level && (tag.empty() || x.tag == tag))
            out->push_back(x);
    }
    return r.seq;
}
