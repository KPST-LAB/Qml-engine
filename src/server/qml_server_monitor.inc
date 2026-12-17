// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//------------------------------------------------------------
// qml_server_monitor.inc — GET /v1/qml/monitor: the machine and the process this engine runs on, read by the engine
// itself (included by qml_server.cpp inside its anonymous namespace). A thread takes a sample every 2 s and keeps the
// last 150 (5 minutes): host CPU / memory / disk (/proc), the process's memory (/proc/self/status) and its child
// processes', every GPU (NVML, loaded at run time; none when the library is not there), and the engine's own counters
// (qml_engine_load, qml_tm_engine_t's tokens_decoded / tokens_prefilled) as rates over the interval.
//------------------------------------------------------------

#define QML_MON_SAMPLES 150
#define QML_MON_PERIOD_MS 2000
#define QML_MON_GPUS 16

//------------------------------------------------------------
//Type : mon_gpu_t — one GPU as NVML reports it (fixed values read once, the rest at every sample)
//------------------------------------------------------------
struct mon_gpu_t
{
    char     name[96];
    uint64_t mem_total;                         // bytes
    uint32_t power_limit_w;
    uint32_t pcie_gen, pcie_width;              // the link now
};

//------------------------------------------------------------
//Type : mon_sample_t — one sample
//------------------------------------------------------------
struct mon_sample_t
{
    int64_t  t_us;
    float    cpu_pct;                           // host, all cores
    float    mem_available_gb, swap_used_gb;
    float    disk_read_mbs, disk_write_mbs;     // host, whole disks
    float    rss_gb, rss_anon_gb, rss_file_gb, rss_shmem_gb, children_rss_gb;
    float    decode_tps, prefill_tps;           // tokens generated / tokens computed from prompts, a second over the interval
    uint32_t slots_busy, queued;
    float    gpu_util[QML_MON_GPUS], gpu_mem_gb[QML_MON_GPUS], gpu_temp[QML_MON_GPUS], gpu_power_w[QML_MON_GPUS];
};

//------------------------------------------------------------
//Type : mon_t — the monitor's state (qml_server.mon; samples under mu)
//------------------------------------------------------------
struct mon_t
{
    std::mutex   mu;
    mon_sample_t ring[QML_MON_SAMPLES];
    uint32_t     n = 0, head = 0;               // samples kept, where the next one goes
    mon_gpu_t    gpu[QML_MON_GPUS];
    uint32_t     n_gpu = 0;
    uint32_t     cores = 0;
    float        mem_total_gb = 0, swap_total_gb = 0;
    int64_t      t_start_us = 0;
    uint64_t     low_memory_samples = 0;        // samples with MemAvailable under the warning line
    // NVML (libnvidia-ml.so.1), kept open while the server lives
    void *       nvml = nullptr;
    void *       dev[QML_MON_GPUS];
    int (*util)(void *, unsigned int *) = nullptr;            // nvmlDeviceGetUtilizationRates: {gpu, memory}
    int (*meminfo)(void *, unsigned long long *) = nullptr;   // nvmlDeviceGetMemoryInfo: {total, free, used}
    int (*temp)(void *, int, unsigned int *) = nullptr;
    int (*power)(void *, unsigned int *) = nullptr;           // milliwatts
    int (*shutdown)() = nullptr;
};

// kilobytes as gigabytes; a count as a double (the rates' arithmetic)
static inline float mon_gb(uint64_t kb)
{
    return QML_CAST(float, QML_CAST(double, kb) / 1048576.0);
}
static inline double mon_d(uint64_t n)
{
    return QML_CAST(double, n);
}

// unix microseconds now
static inline int64_t mon_now_us()
{
    return std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::system_clock::now().time_since_epoch()).count();
}

// the warning line of host memory: MemAvailable under 5 % of MemTotal or under 2 GiB
static inline bool mon_low_memory(float available_gb, float total_gb)
{
    return total_gb > 0 && (available_gb < 0.05f * total_gb || available_gb < 2.0f);
}

//------------------------------------------------------------
//Func : mon_status_kb
//one "Key:   N kB" value of a /proc status or meminfo file
//  in: text — the file; key — "VmRSS:" …
// out: kilobytes (0 when the key is not there)
//------------------------------------------------------------
static uint64_t mon_status_kb(const std::string & text, const char * key)
{
    const size_t at = text.find(key);
    return at == std::string::npos ? 0 : strtoull(text.c_str() + at + strlen(key), nullptr, 10);
}

//------------------------------------------------------------
//Func : mon_read
//a small /proc file
//  in: path
// out: its text ("" when it cannot be read)
//------------------------------------------------------------
static std::string mon_read(const std::string & path)
{
    std::string out;
    FILE * f = fopen(path.c_str(), "r");
    if (!f)
        return out;
    char buf[4096];
    size_t n;
    while ((n = fread(buf, 1, sizeof buf, f)) > 0)
        out.append(buf, n);
    fclose(f);
    return out;
}

//------------------------------------------------------------
//Func : mon_children_rss_kb
//resident memory of the processes this one started (MCP tool servers), their own children included
//  in: pid — the parent; depth — recursion left
// out: kilobytes
//------------------------------------------------------------
static uint64_t mon_children_rss_kb(long pid, int depth)
{
    uint64_t kb = 0;
    const std::string tasks = "/proc/" + std::to_string(pid) + "/task";
    DIR * d = opendir(tasks.c_str());
    if (!d)
        return 0;
    std::vector<long> kids;
    while (dirent * e = readdir(d))
    {
        if (e->d_name[0] < '0' || e->d_name[0] > '9')
            continue;
        const std::string c = mon_read(tasks + "/" + e->d_name + "/children");
        const char * p = c.c_str();
        char * end = nullptr;
        for (long k = strtol(p, &end, 10); end != p; p = end, k = strtol(p, &end, 10))
            kids.push_back(k);
    }
    closedir(d);
    for (long k : kids)
    {
        kb += mon_status_kb(mon_read("/proc/" + std::to_string(k) + "/status"), "VmRSS:");
        if (depth > 0)
            kb += mon_children_rss_kb(k, depth - 1);
    }
    return kb;
}

//------------------------------------------------------------
//Func : mon_nvml_open
//NVML loaded at run time (no build dependency): the GPUs' fixed values read, the per-sample functions kept
//  in: m
// out: none (m->n_gpu stays 0 when the library or a function is not there)
//------------------------------------------------------------
static void mon_nvml_open(mon_t * m)
{
    void * h = dlopen("libnvidia-ml.so.1", RTLD_NOW | RTLD_LOCAL);
    if (!h)
        return;
    auto init = reinterpret_cast<int (*)()>(dlsym(h, "nvmlInit_v2"));
    auto count = reinterpret_cast<int (*)(unsigned int *)>(dlsym(h, "nvmlDeviceGetCount_v2"));
    auto by_index = reinterpret_cast<int (*)(unsigned int, void **)>(dlsym(h, "nvmlDeviceGetHandleByIndex_v2"));
    auto name = reinterpret_cast<int (*)(void *, char *, unsigned int)>(dlsym(h, "nvmlDeviceGetName"));
    auto limit = reinterpret_cast<int (*)(void *, unsigned int *)>(dlsym(h, "nvmlDeviceGetEnforcedPowerLimit"));
    auto gen = reinterpret_cast<int (*)(void *, unsigned int *)>(dlsym(h, "nvmlDeviceGetCurrPcieLinkGeneration"));
    auto width = reinterpret_cast<int (*)(void *, unsigned int *)>(dlsym(h, "nvmlDeviceGetCurrPcieLinkWidth"));
    m->util = reinterpret_cast<int (*)(void *, unsigned int *)>(dlsym(h, "nvmlDeviceGetUtilizationRates"));
    m->meminfo = reinterpret_cast<int (*)(void *, unsigned long long *)>(dlsym(h, "nvmlDeviceGetMemoryInfo"));
    m->temp = reinterpret_cast<int (*)(void *, int, unsigned int *)>(dlsym(h, "nvmlDeviceGetTemperature"));
    m->power = reinterpret_cast<int (*)(void *, unsigned int *)>(dlsym(h, "nvmlDeviceGetPowerUsage"));
    m->shutdown = reinterpret_cast<int (*)()>(dlsym(h, "nvmlShutdown"));
    unsigned int n = 0;
    if (!init || !count || !by_index || !m->util || !m->meminfo || !m->temp || !m->power || init() != 0 || count(&n) != 0)
    {
        dlclose(h);
        return;
    }
    m->nvml = h;
    for (unsigned int i = 0; i < n && m->n_gpu < QML_MON_GPUS; i++)
    {
        void * dev = nullptr;
        if (by_index(i, &dev) != 0)
            continue;
        mon_gpu_t & g = m->gpu[m->n_gpu];
        memset(&g, 0, sizeof g);
        if (!name || name(dev, g.name, sizeof g.name) != 0)
            snprintf(g.name, sizeof g.name, "GPU %u", i);
        unsigned long long mi[3] = { 0, 0, 0 };
        if (m->meminfo(dev, mi) == 0)
            g.mem_total = mi[0];
        unsigned int v = 0;
        if (limit && limit(dev, &v) == 0)
            g.power_limit_w = v / 1000;
        if (gen && gen(dev, &v) == 0)
            g.pcie_gen = v;
        if (width && width(dev, &v) == 0)
            g.pcie_width = v;
        m->dev[m->n_gpu++] = dev;
    }
}

//------------------------------------------------------------
//Func : mon_worker
//the sampling thread: one sample every QML_MON_PERIOD_MS until the server stops
//  in: s — server (s->mon made by mon_start)
// out: none
//------------------------------------------------------------
void mon_worker(qml_server * s)
{
    mon_t * m = QML_CAST(mon_t *, s->mon);
    uint64_t p_idle = 0, p_total = 0, p_rd = 0, p_wr = 0, p_out = 0, p_in = 0;
    int64_t p_us = 0;
    bool first = true;
    for (;;)
    {
        mon_sample_t x;
        memset(&x, 0, sizeof x);
        x.t_us = mon_now_us();
        const double dt = p_us ? std::max(1e-3, QML_CAST(double, x.t_us - p_us) / 1e6) : QML_MON_PERIOD_MS / 1e3;
        // host CPU: the first line of /proc/stat (user nice system idle iowait irq softirq)
        {
            const std::string st = mon_read("/proc/stat");
            unsigned long long v[7] = { 0, 0, 0, 0, 0, 0, 0 };
            sscanf(st.c_str(), "cpu %llu %llu %llu %llu %llu %llu %llu", &v[0], &v[1], &v[2], &v[3], &v[4], &v[5], &v[6]);
            const uint64_t idle = v[3] + v[4], total = v[0] + v[1] + v[2] + v[3] + v[4] + v[5] + v[6];
            if (!first && total > p_total)
                x.cpu_pct = QML_CAST(float, 100.0 * (1.0 - QML_CAST(double, idle - p_idle) / QML_CAST(double, total - p_total)));
            p_idle = idle;
            p_total = total;
        }
        // host memory
        {
            const std::string mi = mon_read("/proc/meminfo");
            m->mem_total_gb = mon_gb(mon_status_kb(mi, "MemTotal:"));
            m->swap_total_gb = mon_gb(mon_status_kb(mi, "SwapTotal:"));
            x.mem_available_gb = mon_gb(mon_status_kb(mi, "MemAvailable:"));
            x.swap_used_gb = mon_gb(mon_status_kb(mi, "SwapTotal:") - mon_status_kb(mi, "SwapFree:"));
        }
        // host disks: sectors read / written of the whole disks (sdX, vdX, nvmeXnY, mmcblkX)
        {
            const std::string ds = mon_read("/proc/diskstats");
            uint64_t rd = 0, wr = 0;
            size_t at = 0;
            while (at < ds.size())
            {
                const size_t nl = ds.find('\n', at);
                const std::string line = ds.substr(at, nl == std::string::npos ? std::string::npos : nl - at);
                at = nl == std::string::npos ? ds.size() : nl + 1;
                char dev[64] = "";
                unsigned long long f[7] = { 0, 0, 0, 0, 0, 0, 0 };
                if (sscanf(line.c_str(), " %*u %*u %63s %llu %llu %llu %llu %llu %llu %llu", dev, &f[0], &f[1], &f[2], &f[3], &f[4], &f[5], &f[6]) < 8)
                    continue;
                const size_t len = strlen(dev);
                const bool part = len && dev[len - 1] >= '0' && dev[len - 1] <= '9';
                const bool whole = ((!strncmp(dev, "sd", 2) || !strncmp(dev, "vd", 2)) && !part) ||
                                   ((!strncmp(dev, "nvme", 4) || !strncmp(dev, "mmcblk", 6)) && !strchr(dev + 4, 'p'));
                if (whole)
                {
                    rd += f[2] * 512;
                    wr += f[6] * 512;
                }
            }
            if (!first)
            {
                x.disk_read_mbs = QML_CAST(float, mon_d(rd - std::min(rd, p_rd)) / dt / 1e6);
                x.disk_write_mbs = QML_CAST(float, mon_d(wr - std::min(wr, p_wr)) / dt / 1e6);
            }
            p_rd = rd;
            p_wr = wr;
        }
        // this process and the processes it started
        {
            const std::string me = mon_read("/proc/self/status");
            x.rss_gb = mon_gb(mon_status_kb(me, "VmRSS:"));
            x.rss_anon_gb = mon_gb(mon_status_kb(me, "RssAnon:"));
            x.rss_file_gb = mon_gb(mon_status_kb(me, "RssFile:"));
            x.rss_shmem_gb = mon_gb(mon_status_kb(me, "RssShmem:"));
            x.children_rss_gb = mon_gb(mon_children_rss_kb(QML_CAST(long, getpid()), 3));
        }
        // GPUs
        for (uint32_t i = 0; i < m->n_gpu; i++)
        {
            unsigned int u[2] = { 0, 0 }, v = 0;
            unsigned long long mi[3] = { 0, 0, 0 };
            if (m->util(m->dev[i], u) == 0)
                x.gpu_util[i] = QML_CAST(float, u[0]);
            if (m->meminfo(m->dev[i], mi) == 0)
                x.gpu_mem_gb[i] = QML_CAST(float, mon_d(mi[2]) / 1073741824.0);
            if (m->temp(m->dev[i], 0, &v) == 0)
                x.gpu_temp[i] = QML_CAST(float, v);
            if (m->power(m->dev[i], &v) == 0)
                x.gpu_power_w[i] = QML_CAST(float, v) / 1000.0f;
        }
        // the engine's counters (a text engine only: a video server has none)
        if (s->e)
        {
            qml_engine_load_t l;
            qml_engine_load(s->e, &l);
            x.slots_busy = l.slots_busy;
            x.queued = l.queued;
            qml_telemetry_t * tm = qml_engine_telemetry(s->e);
            // counted by the engine at every pass (qml_tm_engine_t.tokens_decoded / tokens_prefilled)
            const uint64_t out = qml_tm_engine(tm)->tokens_decoded, in = qml_tm_engine(tm)->tokens_prefilled;
            if (!first)
            {
                x.decode_tps = QML_CAST(float, mon_d(out - std::min(out, p_out)) / dt);
                x.prefill_tps = QML_CAST(float, mon_d(in - std::min(in, p_in)) / dt);
            }
            p_out = out;
            p_in = in;
        }
        {
            std::lock_guard<std::mutex> g(m->mu);
            m->ring[m->head] = x;
            m->head = (m->head + 1) % QML_MON_SAMPLES;
            m->n = std::min<uint32_t>(m->n + 1, QML_MON_SAMPLES);
            if (mon_low_memory(x.mem_available_gb, m->mem_total_gb))
                m->low_memory_samples++;
        }
        p_us = x.t_us;
        first = false;
        std::unique_lock<std::mutex> lk(s->mon_mu);
        if (s->mon_cv.wait_for(lk, std::chrono::milliseconds(QML_MON_PERIOD_MS), [s] { return s->mon_stop; }))
            return;
    }
}

//------------------------------------------------------------
//Func : mon_start
//the monitor made and its thread started (qml_server_start)
//  in: s
// out: none
//------------------------------------------------------------
void mon_start(qml_server * s)
{
    mon_t * m = new mon_t();
    m->t_start_us = mon_now_us();
    m->cores = QML_CAST(uint32_t, sysconf(_SC_NPROCESSORS_ONLN));
    mon_nvml_open(m);
    s->mon = m;
    s->mon_th = std::thread(mon_worker, s);
}

//------------------------------------------------------------
//Func : mon_stop
//the thread ended and the monitor freed (the server's destructor)
//  in: s
// out: none
//------------------------------------------------------------
void mon_stop(qml_server * s)
{
    {
        std::lock_guard<std::mutex> g(s->mon_mu);
        s->mon_stop = true;
        s->mon_cv.notify_all();
    }
    if (s->mon_th.joinable())
        s->mon_th.join();
    mon_t * m = QML_CAST(mon_t *, s->mon);
    if (m)
    {
        if (m->nvml)
        {
            if (m->shutdown)
                m->shutdown();
            dlclose(m->nvml);
        }
        delete m;
        s->mon = nullptr;
    }
}

// one number with a fixed count of decimals
static void mon_num(std::string & b, double v, int dec)
{
    char t[40];
    snprintf(t, sizeof t, "%.*f", dec, std::isfinite(v) ? v : 0.0);
    b += t;
}

//------------------------------------------------------------
//Func : handle_monitor
//GET QML_API_MONITOR: the newest sample as objects (host, process, gpus, engine), the fixed values, the warnings and the
//kept samples as arrays (oldest first). A tenant administrator, service and root; a user gets 403
//  in: s; req; who
// out: none
//------------------------------------------------------------
void handle_monitor(qml_server * s, evhttp_request * req, const qml_principal_t & who)
{
    if (who.role == QML_PRINCIPAL_USER)
        return send_error(req, 403, "monitor: a tenant administrator, service or root", "permission_denied");
    mon_t * m = QML_CAST(mon_t *, s->mon);
    if (!m)
        return send_error(req, 503, "monitor: not started", "service_unavailable");
    std::vector<mon_sample_t> v;
    mon_gpu_t gpu[QML_MON_GPUS];
    uint32_t n_gpu, cores;
    float mem_total, swap_total;
    uint64_t low;
    {
        std::lock_guard<std::mutex> g(m->mu);
        v.reserve(m->n);
        for (uint32_t i = 0; i < m->n; i++)
            v.push_back(m->ring[(m->head + QML_MON_SAMPLES - m->n + i) % QML_MON_SAMPLES]);
        n_gpu = m->n_gpu;
        memcpy(gpu, m->gpu, sizeof gpu);
        cores = m->cores;
        mem_total = m->mem_total_gb;
        swap_total = m->swap_total_gb;
        low = m->low_memory_samples;
    }
    mon_sample_t z;
    memset(&z, 0, sizeof z);
    const mon_sample_t & x = v.empty() ? z : v.back();
    std::string b = "{\"t_us\":" + std::to_string(x.t_us) + ",\"started_us\":" + std::to_string(m->t_start_us) + ",\"period_ms\":" + std::to_string(QML_MON_PERIOD_MS) +
                    ",\"api_version\":\"" QML_API_VERSION "\",\"build\":{\"sm\":\"" QML_SM_STR "\"},\"model\":{\"id\":";
    qml_json_escape(b, s->p.model_name, strlen(s->p.model_name));
    b += ",\"kind\":\"" + std::string(s->e ? "text" : "video") + "\"}";
    // host
    b += ",\"host\":{\"cores\":" + std::to_string(cores) + ",\"cpu_percent\":";
    mon_num(b, x.cpu_pct, 1);
    b += ",\"memory_total_gb\":";
    mon_num(b, mem_total, 2);
    b += ",\"memory_available_gb\":";
    mon_num(b, x.mem_available_gb, 2);
    b += ",\"swap_total_gb\":";
    mon_num(b, swap_total, 2);
    b += ",\"swap_used_gb\":";
    mon_num(b, x.swap_used_gb, 2);
    b += ",\"disk_read_mb_s\":";
    mon_num(b, x.disk_read_mbs, 1);
    b += ",\"disk_write_mb_s\":";
    mon_num(b, x.disk_write_mbs, 1);
    // process
    b += "},\"process\":{\"pid\":" + std::to_string(QML_CAST(long, getpid())) + ",\"rss_gb\":";
    mon_num(b, x.rss_gb, 2);
    b += ",\"rss_anon_gb\":";
    mon_num(b, x.rss_anon_gb, 2);
    b += ",\"rss_file_gb\":";
    mon_num(b, x.rss_file_gb, 2);
    b += ",\"rss_shmem_gb\":";
    mon_num(b, x.rss_shmem_gb, 2);
    b += ",\"children_rss_gb\":";
    mon_num(b, x.children_rss_gb, 2);
    // gpus
    b += "},\"gpus\":[";
    for (uint32_t i = 0; i < n_gpu; i++)
    {
        b += std::string(i ? "," : "") + "{\"index\":" + std::to_string(i) + ",\"name\":";
        qml_json_escape(b, gpu[i].name, strlen(gpu[i].name));
        b += ",\"utilization_percent\":";
        mon_num(b, x.gpu_util[i], 0);
        b += ",\"memory_used_gb\":";
        mon_num(b, x.gpu_mem_gb[i], 2);
        b += ",\"memory_total_gb\":";
        mon_num(b, mon_d(gpu[i].mem_total) / 1073741824.0, 2);
        b += ",\"temperature_c\":";
        mon_num(b, x.gpu_temp[i], 0);
        b += ",\"power_w\":";
        mon_num(b, x.gpu_power_w[i], 0);
        b += ",\"power_limit_w\":" + std::to_string(gpu[i].power_limit_w) + ",\"pcie\":{\"generation\":" + std::to_string(gpu[i].pcie_gen) + ",\"width\":" +
             std::to_string(gpu[i].pcie_width) + "}}";
    }
    b += "]";
    // the engine's own counters
    if (s->e)
    {
        qml_engine_load_t l;
        qml_engine_load(s->e, &l);
        const qml_tm_engine_t * te = qml_tm_engine(qml_engine_telemetry(s->e));
        b += ",\"engine\":{\"state\":\"" + std::string(l.draining || s->stopping.load() ? "draining" : "ok") + "\",\"ctx\":" + std::to_string(l.ctx) +
             ",\"slots\":{\"total\":" + std::to_string(l.slots_total) + ",\"busy\":" + std::to_string(l.slots_busy) + "},\"queued\":" + std::to_string(l.queued) +
             ",\"kv\":{\"pages_total\":" + std::to_string(l.kv_chunks_total) + ",\"pages_free\":" + std::to_string(l.kv_chunks_free) +
             "},\"gpu_memory\":{\"total\":" + std::to_string(l.gpu_mem_total) + ",\"used\":" + std::to_string(l.gpu_mem_used) + "},\"decode_tokens_s\":";
        mon_num(b, x.decode_tps, 1);
        b += ",\"prefill_tokens_s\":";
        mon_num(b, x.prefill_tps, 1);
        b += ",\"step_ms\":";
        mon_num(b, te->step_ms_ewma, 2);
        b += ",\"tokens_out\":" + std::to_string(te->tokens_out) + ",\"decode_steps\":" + std::to_string(te->decode_steps) + ",\"errors\":" + std::to_string(te->errors) + "}";
    }
    // warnings: what an operator should look at now
    b += ",\"warnings\":[";
    bool any = false;
    if (mon_low_memory(x.mem_available_gb, mem_total))
    {
        b += "{\"code\":\"low_memory\",\"message\":\"host memory available ";
        mon_num(b, x.mem_available_gb, 1);
        b += " GB of ";
        mon_num(b, mem_total, 1);
        b += " GB\"}";
        any = true;
    }
    if (swap_total > 0 && x.swap_used_gb > 0.5f * swap_total)
    {
        b += std::string(any ? "," : "") + "{\"code\":\"swap_in_use\",\"message\":\"swap used ";
        mon_num(b, x.swap_used_gb, 1);
        b += " GB of ";
        mon_num(b, swap_total, 1);
        b += " GB\"}";
        any = true;
    }
    b += "],\"low_memory_samples\":" + std::to_string(low);
    // the kept samples, oldest first: one array a value (the GPUs' as an array a GPU)
    b += ",\"series\":{\"t_us\":[";
    for (size_t i = 0; i < v.size(); i++)
        b += (i ? "," : "") + std::to_string(v[i].t_us);
    b += "]";
    struct col_t { const char * name; float mon_sample_t::* f; int dec; };
    static const col_t cols[] = { { "cpu_percent", &mon_sample_t::cpu_pct, 1 }, { "memory_available_gb", &mon_sample_t::mem_available_gb, 2 },
                                  { "swap_used_gb", &mon_sample_t::swap_used_gb, 2 }, { "disk_read_mb_s", &mon_sample_t::disk_read_mbs, 1 },
                                  { "disk_write_mb_s", &mon_sample_t::disk_write_mbs, 1 }, { "rss_gb", &mon_sample_t::rss_gb, 2 },
                                  { "children_rss_gb", &mon_sample_t::children_rss_gb, 2 }, { "decode_tokens_s", &mon_sample_t::decode_tps, 1 },
                                  { "prefill_tokens_s", &mon_sample_t::prefill_tps, 1 } };
    for (const col_t & c : cols)
    {
        b += std::string(",\"") + c.name + "\":[";
        for (size_t i = 0; i < v.size(); i++)
        {
            if (i)
                b += ",";
            mon_num(b, v[i].*(c.f), c.dec);
        }
        b += "]";
    }
    b += ",\"slots_busy\":[";
    for (size_t i = 0; i < v.size(); i++)
        b += (i ? "," : "") + std::to_string(v[i].slots_busy);
    b += "],\"queued\":[";
    for (size_t i = 0; i < v.size(); i++)
        b += (i ? "," : "") + std::to_string(v[i].queued);
    b += "],\"gpus\":[";
    struct gcol_t { const char * name; float (mon_sample_t::* f)[QML_MON_GPUS]; int dec; };
    static const gcol_t gcols[] = { { "utilization_percent", &mon_sample_t::gpu_util, 0 }, { "memory_used_gb", &mon_sample_t::gpu_mem_gb, 2 },
                                    { "temperature_c", &mon_sample_t::gpu_temp, 0 }, { "power_w", &mon_sample_t::gpu_power_w, 0 } };
    for (uint32_t gi = 0; gi < n_gpu; gi++)
    {
        b += std::string(gi ? "," : "") + "{";
        for (size_t c = 0; c < sizeof gcols / sizeof gcols[0]; c++)
        {
            b += std::string(c ? "," : "") + "\"" + gcols[c].name + "\":[";
            for (size_t i = 0; i < v.size(); i++)
            {
                if (i)
                    b += ",";
                mon_num(b, (v[i].*(gcols[c].f))[gi], gcols[c].dec);
            }
            b += "]";
        }
        b += "}";
    }
    b += "]}}";
    send_json(req, 200, b);
}
