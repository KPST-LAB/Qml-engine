// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// server/qml_server_media.inc — media decoding: data URLs, base64, images, video frames, processes.
// Part of server/qml_server.cpp (included inside its unnamed namespace; one translation unit).

//------------------------------------------------------------
//Func : num
//  in: o — object; key — member; def — default
// out: number value or def
//------------------------------------------------------------
double num(const qml_json_t & o, const char * key, double def)
{
    const qml_json_t * v = o.get(key);
    return v && v->kind == qml_json_t::NUM ? v->num : def;
}

//------------------------------------------------------------
//Func : b64_decode
//  in: s — standard or URL-safe base64 (padding optional, white space skipped); out (out)
// out: false on a character outside the alphabet
//------------------------------------------------------------
bool b64_decode(const std::string & s, std::string * out)
{
    out->clear();
    out->reserve(s.size() * 3 / 4);
    uint32_t acc = 0;
    int bits = 0;
    for (const char ch_raw : s)
    {
        const unsigned char ch = QML_CAST(unsigned char, ch_raw);        // the bytes of the text, unsigned
        int v;
        if (ch >= 'A' && ch <= 'Z') v = ch - 'A';
        else if (ch >= 'a' && ch <= 'z') v = ch - 'a' + 26;
        else if (ch >= '0' && ch <= '9') v = ch - '0' + 52;
        else if (ch == '+' || ch == '-') v = 62;
        else if (ch == '/' || ch == '_') v = 63;
        else if (ch == '=' || ch == ' ' || ch == '\n' || ch == '\r' || ch == '\t') continue;
        else return false;
        acc = (acc << 6) | QML_CAST(uint32_t, v);
        bits += 6;
        if (bits >= 8)
        {
            bits -= 8;
            out->push_back(QML_CAST(char, (acc >> bits) & 0xFF));
        }
    }
    return true;
}

//------------------------------------------------------------
//Func : data_url
//  in: u — "data:<type>;base64,<bytes>"; data (out); mime (out)
// out: true for a base64 data: URL with at least one byte
//------------------------------------------------------------
bool data_url(const std::string & u, std::string * data, std::string * mime)
{
    if (u.compare(0, 5, "data:") != 0)
        return false;
    const size_t comma = u.find(',');
    if (comma == std::string::npos)
        return false;
    const std::string head = u.substr(5, comma - 5);
    const size_t b = head.find(";base64");
    if (b == std::string::npos)
        return false;
    *mime = head.substr(0, std::min(b, head.find(';')));
    return b64_decode(u.substr(comma + 1), data) && !data->empty();
}

//------------------------------------------------------------
//Func : content_text
//message content: a string, or the text parts of a content array
//  in: m — message object; out (out) — text
// out: true when the content is usable
//------------------------------------------------------------
bool content_text(const qml_json_t & m, std::string & out, std::vector<att_part_t> * parts)
{
    const qml_json_t * c = m.get("content");
    if (!c)
        return false;
    if (c->kind == qml_json_t::STR)
    {
        out = c->str;
        return true;
    }
    if (c->kind != qml_json_t::ARR)
        return false;
    out.clear();
    for (const auto & part : c->arr)
    {
        const qml_json_t * t = part.get("type");
        if (!t || t->kind != qml_json_t::STR)
            return false;
        if (t->str == "text")
        {
            const qml_json_t * x = part.get("text");
            if (!x || x->kind != qml_json_t::STR)
                return false;
            out += x->str;
            continue;
        }
        // attachments (stored by the request handler; a placeholder marks the place in the text)
        att_part_t a;
        if (t->str == "image_url")
        {
            const qml_json_t * iu = part.get("image_url");
            const qml_json_t * u = iu ? (iu->kind == qml_json_t::STR ? iu : iu->get("url")) : nullptr;
            if (!u || u->kind != qml_json_t::STR || !data_url(u->str, &a.data, &a.mime))
                return false;                 // only data: URLs (the server fetches nothing)
            a.name = "image";
        }
        else if (t->str == "video_url")
        {
            const qml_json_t * vu = part.get("video_url");
            const qml_json_t * u = vu ? (vu->kind == qml_json_t::STR ? vu : vu->get("url")) : nullptr;
            if (!u || u->kind != qml_json_t::STR || !data_url(u->str, &a.data, &a.mime))
                return false;                 // only data: URLs (the server fetches nothing)
            a.name = "video";
        }
        else if (t->str == "file")
        {
            const qml_json_t * f = part.get("file");
            const qml_json_t * id = f ? f->get("file_id") : nullptr;
            const qml_json_t * fd = f ? f->get("file_data") : nullptr;
            const qml_json_t * fn = f ? f->get("filename") : nullptr;
            if (id && id->kind == qml_json_t::STR)
                a.file_id = id->str;
            else if (!fd || fd->kind != qml_json_t::STR || !data_url(fd->str, &a.data, &a.mime))
                return false;
            a.name = fn && fn->kind == qml_json_t::STR && !fn->str.empty() ? fn->str : "file";
        }
        else
            return false;                     // audio and the rest: not supported
        if (!parts)
            return false;
        out += "\x1e" + std::to_string(parts->size()) + "\x1f";
        parts->push_back(std::move(a));
    }
    return true;
}

//------------------------------------------------------------
//Func : run_process
//a program run to its end with its standard output read (ffprobe, ffmpeg of the video decode); no shell
//  in: argv — program and arguments; out (out) — its standard output; limit — most bytes kept; timeout_ms
// out: true when it ended with status 0 inside the time and the limit
//------------------------------------------------------------
bool run_process(const std::vector<std::string> & argv, std::string * out, size_t limit, int timeout_ms)
{
    int fd[2];
    if (pipe2(fd, O_CLOEXEC) != 0)
        return false;
    posix_spawn_file_actions_t fa;
    posix_spawn_file_actions_init(&fa);
    posix_spawn_file_actions_addopen(&fa, 0, "/dev/null", O_RDONLY, 0);
    posix_spawn_file_actions_adddup2(&fa, fd[1], 1);
    posix_spawn_file_actions_addopen(&fa, 2, "/dev/null", O_WRONLY, 0);
    posix_spawn_file_actions_addclosefrom_np(&fa, 3);   // none of the engine's other descriptors go to the program
    std::vector<char *> av;
    for (const std::string & a : argv)
        av.push_back(const_cast<char *>(a.c_str()));
    av.push_back(nullptr);
    pid_t pid = -1;
    const int rc = posix_spawnp(&pid, av[0], &fa, nullptr, av.data(), environ);
    posix_spawn_file_actions_destroy(&fa);
    close(fd[1]);
    if (rc != 0)
    {
        close(fd[0]);
        return false;
    }
    out->clear();
    bool ok = true;
    const auto t0 = std::chrono::steady_clock::now();
    char buf[65536];
    for (;;)
    {
        const int left = timeout_ms - QML_CAST(int, std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count());
        pollfd pf = { fd[0], POLLIN, 0 };
        if (left <= 0 || poll(&pf, 1, left) <= 0)
        {
            ok = false;
            break;
        }
        const ssize_t n = read(fd[0], buf, sizeof buf);
        if (n == 0)
            break;
        if (n < 0 || out->size() + QML_CAST(size_t, n) > limit)
        {
            ok = false;
            break;
        }
        out->append(buf, QML_CAST(size_t, n));
    }
    close(fd[0]);
    if (!ok)
        kill(pid, SIGKILL);
    int status = 0;
    while (waitpid(pid, &status, 0) < 0 && errno == EINTR)
    {
    }
    return ok && WIFEXITED(status) && WEXITSTATUS(status) == 0;
}

//------------------------------------------------------------
//Func : frame_size_of
//the size of a video's frames as the model's video rule sets it (Qwen3-VL video processor: sides to multiples of 32, the
//pixels of all taken frames between 4,096 and 25,165,824), kept inside the image encoder's 8 .. 4096 rows of a frame
//  in: w, h — frame; n — frames taken; tw, th (out)
// out: none
//------------------------------------------------------------
void frame_size_of(int w, int h, int n, int * tw, int * th)
{
    const double k_f = 32.0, k_min = 4096.0, k_max = 25165824.0;
    double fw = w, fh = h;
    if (fh < k_f || fw < k_f)
    {
        const double sc = std::max(k_f / fh, k_f / fw);
        fh = std::floor(fh * sc), fw = std::floor(fw * sc);
    }
    double hb = std::nearbyint(fh / k_f) * k_f, wb = std::nearbyint(fw / k_f) * k_f;
    const double tb = std::nearbyint(n / 2.0) * 2.0;
    if (tb * hb * wb > k_max)
    {
        const double beta = std::sqrt(n * fh * fw / k_max);
        hb = std::max(k_f, std::floor(fh / beta / k_f) * k_f), wb = std::max(k_f, std::floor(fw / beta / k_f) * k_f);
    }
    else if (tb * hb * wb < k_min)
    {
        const double beta = std::sqrt(k_min / (n * fh * fw));
        hb = std::ceil(fh * beta / k_f) * k_f, wb = std::ceil(fw * beta / k_f) * k_f;
    }
    while (hb * wb > 4096.0 * 1024.0)                          // the encoder's rows of one frame
        (hb >= wb ? hb : wb) -= k_f;
    while (hb * wb < 8.0 * 1024.0)
        (hb <= wb ? hb : wb) += k_f;
    *tw = QML_CAST(int, wb), *th = QML_CAST(int, hb);
}

//------------------------------------------------------------
//Func : png_crc_of
//  in: data, n — a PNG chunk's type and data
// out: the chunk's CRC (CRC-32 of ISO 3309, as the PNG format takes it)
//------------------------------------------------------------
uint32_t png_crc_of(const uint8_t * data, size_t n)
{
    uint32_t c = 0xffffffffu;
    for (size_t i = 0; i < n; i++)
    {
        c ^= data[i];
        for (int k = 0; k < 8; k++)
            c = (c >> 1) ^ (0xedb88320u & (0u - (c & 1u)));
    }
    return ~c;
}

//------------------------------------------------------------
//Func : add_png_text
//a tEXt chunk (keyword, text) after a PNG file's IHDR chunk
//  in: png (in/out) — a whole PNG file; key; text
// out: none
//------------------------------------------------------------
void add_png_text(std::string & png, const char * key, const std::string & text)
{
    const size_t k_head = 8 + 12 + 13;                         // signature, IHDR chunk
    if (png.size() < k_head)
        return;
    std::string c = std::string("tEXt") + key + '\0' + text;
    const uint32_t len = QML_CAST(uint32_t, c.size() - 4), crc = png_crc_of(QML_PTR_CAST(const uint8_t *, c.data()), c.size());
    const char be[2][4] = { { QML_CAST(char, len >> 24), QML_CAST(char, len >> 16), QML_CAST(char, len >> 8), QML_CAST(char, len) },
                            { QML_CAST(char, crc >> 24), QML_CAST(char, crc >> 16), QML_CAST(char, crc >> 8), QML_CAST(char, crc) } };
    png.insert(k_head, std::string(be[0], 4) + c + std::string(be[1], 4));
}

#ifdef QML_VIDEO_AV
//------------------------------------------------------------
//Type : vmem_t — a video file's bytes as libavformat reads them (vmem_read, vmem_seek)
//------------------------------------------------------------
struct vmem_t
{
    const uint8_t * p = nullptr;
    size_t          n = 0, at = 0;
};

//------------------------------------------------------------
//Func : vmem_read
//  in: o — vmem_t; buf (out), len
// out: bytes copied, AVERROR_EOF at the end
//------------------------------------------------------------
int vmem_read(void * o, uint8_t * buf, int len)
{
    vmem_t * m = QML_PTR_CAST(vmem_t *, o);
    const size_t k = std::min(QML_CAST(size_t, std::max(len, 0)), m->n - m->at);
    if (!k)
        return AVERROR_EOF;
    memcpy(buf, m->p + m->at, k);
    m->at += k;
    return QML_CAST(int, k);
}

//------------------------------------------------------------
//Func : vmem_seek
//  in: o — vmem_t; off; whence — SEEK_SET / SEEK_CUR / SEEK_END, or AVSEEK_SIZE
// out: the new position (AVSEEK_SIZE: the size), AVERROR(EINVAL) outside the bytes
//------------------------------------------------------------
int64_t vmem_seek(void * o, int64_t off, int whence)
{
    vmem_t * m = QML_PTR_CAST(vmem_t *, o);
    if (whence & AVSEEK_SIZE)
        return QML_CAST(int64_t, m->n);
    whence &= ~AVSEEK_FORCE;
    const int64_t to = whence == SEEK_SET ? off : whence == SEEK_CUR ? QML_CAST(int64_t, m->at) + off : whence == SEEK_END ? QML_CAST(int64_t, m->n) + off : -1;
    if (to < 0 || to > QML_CAST(int64_t, m->n))
        return AVERROR(EINVAL);
    m->at = QML_CAST(size_t, to);
    return to;
}

//------------------------------------------------------------
//Func : decode_video_av
//decode_video in the server's process (libavformat, libavcodec, libswscale; no ffprobe / ffmpeg process): the same
//frames as the programs give — the video stream's packets counted, the frames of the same numbers decoded on one
//thread, scaled as ffmpeg's scale filter does (bicubic; the frame's color matrix and range; chroma position of
//yuv420p) and written as PNG files by libavcodec's encoder
//  in: s; data; frames (out); n_fixed — as decode_video
// out: true when the frames came; false leaves the video to the programs (a turned video, a file or codec the
//      libraries do not read, any failure)
//------------------------------------------------------------
bool decode_video_av(const qml_server * s, const std::string & data, std::string * frames, uint32_t n_fixed)
{
    vmem_t mem;
    mem.p = QML_PTR_CAST(const uint8_t *, data.data()), mem.n = data.size();
    AVIOContext * io = nullptr;
    AVFormatContext * f = nullptr;
    AVCodecContext * dc = nullptr, * ec = nullptr;
    SwsContext * sws = nullptr;
    AVFrame * fr = av_frame_alloc(), * rgb = av_frame_alloc();
    AVPacket * pk = av_packet_alloc();
    std::vector<AVPacket *> pkts;
    std::string out;
    bool ok = false;
    do
    {
        uint8_t * buf = QML_PTR_CAST(uint8_t *, av_malloc(1 << 16));
        if (!fr || !rgb || !pk || !buf || !(io = avio_alloc_context(buf, 1 << 16, 0, &mem, vmem_read, nullptr, vmem_seek)))
        {
            if (!io)
                av_free(buf);
            break;
        }
        if (!(f = avformat_alloc_context()))
            break;
        f->pb = io;
        if (avformat_open_input(&f, nullptr, nullptr, nullptr) < 0 || avformat_find_stream_info(f, nullptr) < 0)
            break;
        const int vs = av_find_best_stream(f, AVMEDIA_TYPE_VIDEO, -1, -1, nullptr, 0);
        if (vs < 0)
            break;
        const AVStream * st = f->streams[vs];
        const AVCodecParameters * par = st->codecpar;
#if LIBAVCODEC_VERSION_INT >= AV_VERSION_INT(60, 30, 100)
        const AVPacketSideData * sd = av_packet_side_data_get(par->coded_side_data, par->nb_coded_side_data, AV_PKT_DATA_DISPLAYMATRIX);
        const uint8_t * dm = sd ? sd->data : nullptr;
#else
        const uint8_t * dm = av_stream_get_side_data(st, AV_PKT_DATA_DISPLAYMATRIX, nullptr);
#endif
        if (dm && std::lround(av_display_rotation_get(QML_CAST(const int32_t *, QML_CAST(const void *, dm)))) != 0)
            break;
        // the stream's packets (their count is the frame count ffprobe -count_packets gives)
        bool read_ok = true;
        while (read_ok && av_read_frame(f, pk) >= 0)
        {
            AVPacket * c = pk->stream_index == vs ? av_packet_clone(pk) : nullptr;
            read_ok = pk->stream_index != vs || c;
            if (c)
                pkts.push_back(c);
            av_packet_unref(pk);
        }
        const int w = par->width, h = par->height, total = QML_CAST(int, pkts.size());
        const double rate = st->avg_frame_rate.den > 0 ? av_q2d(st->avg_frame_rate) : 0;
        if (!read_ok || w <= 0 || h <= 0 || total <= 0 || !(rate > 0))
            break;
        const double fps = s->p.video_fps > 0 ? QML_CAST(double, s->p.video_fps) : 2.0;
        const int most = s->p.video_max_frames ? QML_CAST(int, s->p.video_max_frames) : 32;
        // the model's media spec may fix the number (Gemma 4: 32 frames evenly over the video, as its processor), else the rate
    const int n = n_fixed ? std::min(QML_CAST(int, n_fixed), total) : std::min(std::min(std::max(QML_CAST(int, total / rate * fps), 4), most), total);
        std::vector<int> idx(QML_CAST(size_t, n));
        for (int i = 0; i < n; i++)
            idx[QML_CAST(size_t, i)] = n > 1 ? QML_CAST(int, std::nearbyint(QML_CAST(double, i) * (total - 1) / (n - 1))) : 0;
        int tw = 0, th = 0;
        frame_size_of(w, h, n, &tw, &th);
        const AVCodec * dcd = avcodec_find_decoder(par->codec_id), * ecd = avcodec_find_encoder(AV_CODEC_ID_PNG);
        if (!dcd || !ecd || !(dc = avcodec_alloc_context3(dcd)) || !(ec = avcodec_alloc_context3(ecd)) || avcodec_parameters_to_context(dc, par) < 0)
            break;
        dc->thread_count = 1;                                  // the chat workers decode as many videos at once as there are CPUs
        dc->pkt_timebase = st->time_base;
        ec->width = tw, ec->height = th, ec->pix_fmt = AV_PIX_FMT_RGB24, ec->time_base = AVRational{ 1, 25 };
        ec->compression_level = 1, ec->thread_count = 1;
        // pixel shape as the scale filter leaves it (the PNG's pHYs chunk)
        const AVRational sar = av_guess_sample_aspect_ratio(f, f->streams[vs], nullptr);
        if (sar.num > 0)
            ec->sample_aspect_ratio = av_mul_q(AVRational{ th * w, tw * h }, sar);
        rgb->format = AV_PIX_FMT_RGB24, rgb->width = tw, rgb->height = th;
        if (avcodec_open2(dc, dcd, nullptr) < 0 || avcodec_open2(ec, ecd, nullptr) < 0 || av_frame_get_buffer(rgb, 0) < 0)
            break;
        int at = 0, next = 0, sw = 0, sh = 0, sf = -1;
        bool bad = false;
        for (size_t k = 0; !bad && next < n && k <= pkts.size(); k++)
        {
            if (avcodec_send_packet(dc, k < pkts.size() ? pkts[k] : nullptr) < 0)   // after the last packet: the frames still inside
                break;
            while (!bad && next < n && avcodec_receive_frame(dc, fr) >= 0)
            {
                if (at++ != idx[QML_CAST(size_t, next)])
                    continue;
                if (!sws)
                {
                    sw = fr->width, sh = fr->height, sf = fr->format;
                    bad = !(sws = sws_alloc_context());
                    if (!bad)
                    {
                        av_opt_set_int(sws, "srcw", sw, 0), av_opt_set_int(sws, "srch", sh, 0), av_opt_set_int(sws, "src_format", sf, 0);
                        av_opt_set_int(sws, "dstw", tw, 0), av_opt_set_int(sws, "dsth", th, 0), av_opt_set_int(sws, "dst_format", AV_PIX_FMT_RGB24, 0);
                        av_opt_set_int(sws, "sws_flags", SWS_BICUBIC, 0);
                        if (sf == AV_PIX_FMT_YUV420P)
                            av_opt_set_int(sws, "src_v_chr_pos", 128, 0);
                        bad = sws_init_context(sws, nullptr, nullptr) < 0;
                    }
                    int * inv = nullptr, * tab = nullptr, sr = 0, dr = 0, br = 0, ct = 0, sat = 0;
                    if (!bad && sws_getColorspaceDetails(sws, &inv, &sr, &tab, &dr, &br, &ct, &sat) >= 0)
                    {
                        const int * cf = sws_getCoefficients(fr->colorspace);
                        if (fr->color_range != AVCOL_RANGE_UNSPECIFIED)
                            sr = fr->color_range == AVCOL_RANGE_JPEG;
                        sws_setColorspaceDetails(sws, cf, sr, cf, dr, br, ct, sat);
                    }
                }
                bad = bad || fr->width != sw || fr->height != sh || fr->format != sf || av_frame_make_writable(rgb) < 0 ||
                      sws_scale(sws, fr->data, fr->linesize, 0, sh, rgb->data, rgb->linesize) != th;
                rgb->pts = next;
                if (bad || avcodec_send_frame(ec, rgb) < 0 || avcodec_receive_packet(ec, pk) < 0)
                {
                    bad = true;
                    break;
                }
                const std::string png(QML_PTR_CAST(const char *, pk->data), QML_CAST(size_t, pk->size));
                av_packet_unref(pk);
                // equal neighbours of idx are one decoded frame
                for (const int was = idx[QML_CAST(size_t, next)]; next < n && idx[QML_CAST(size_t, next)] == was; next++)
                {
                    char tm[40];
                    snprintf(tm, sizeof tm, "%.17g", was / rate);
                    std::string one = png;
                    add_png_text(one, "Frame Time", tm);
                    out += one;
                }
            }
        }
        ok = !bad && next == n;
    } while (false);
    for (AVPacket * c : pkts)
        av_packet_free(&c);
    sws_freeContext(sws);
    avcodec_free_context(&dc);
    avcodec_free_context(&ec);
    avformat_close_input(&f);
    if (io)
    {
        av_freep(&io->buffer);
        avio_context_free(&io);
    }
    av_packet_free(&pk);
    av_frame_free(&fr);
    av_frame_free(&rgb);
    if (ok)
        *frames = out;
    return ok;
}
#endif

//------------------------------------------------------------
//Func : decode_video
//a video's frames for the model (video_url on a --vision server with a Qwen3-VL vision file): the video written to a file,
//its size, rate and frame count read by ffprobe, the frames of video_fps per second (at least 4, at most video_max_frames
//and the video's frames; evenly spaced) decoded and scaled (frame_size_of) by ffmpeg as PNG files
//  in: s; data — the video file's bytes; frames (out) — the frames' PNG files back to back, each with its time in seconds
//      (its number in the video / the video's rate) in a tEXt chunk "Frame Time": the engine takes them as a video's frames
//      (qml_request_t.images); err (out)
//      n_fixed — frames taken evenly over the video (the model's media spec, Gemma 4: 32), 0 = video_fps / video_max_frames
// out: true when at least one frame came (a build with the libav libraries decodes in the process first: decode_video_av)
//------------------------------------------------------------
bool decode_video(const qml_server * s, const std::string & data, std::string * frames, std::string * err, uint32_t n_fixed)
{
#ifdef QML_VIDEO_AV
    if (decode_video_av(s, data, frames, n_fixed))
        return true;
#endif
    const char * td = getenv("TMPDIR");
    std::string path = std::string(td && *td ? td : "/tmp") + "/qml_video_XXXXXX";
    const int fd = mkstemp(&path[0]);
    if (fd < 0)
    {
        *err = "video: no temporary file";
        return false;
    }
    bool ok = true;
    for (size_t at = 0; ok && at < data.size();)
    {
        const ssize_t n = write(fd, data.data() + at, data.size() - at);
        ok = n > 0;
        at += ok ? QML_CAST(size_t, n) : 0;
    }
    close(fd);
    std::string o;
    int w = 0, h = 0, total = 0, rot = 0;
    double rate = 0;
    // one thread per process: the chat workers run as many of these at once as there are CPUs
    if (ok && run_process({ "ffprobe", "-v", "error", "-threads", "1", "-select_streams", "v:0", "-count_packets", "-show_entries",
                            "stream=width,height,avg_frame_rate,nb_read_packets:stream_side_data=rotation", "-of",
                            "default=noprint_wrappers=1", path }, &o, 1 << 20, 60000))
    {
        for (size_t a = 0; a < o.size();)
        {
            size_t b = o.find('\n', a);
            b = b == std::string::npos ? o.size() : b;
            const std::string ln = o.substr(a, b - a);
            a = b + 1;
            const size_t eq = ln.find('=');
            if (eq == std::string::npos)
                continue;
            const std::string k = ln.substr(0, eq), v = ln.substr(eq + 1);
            if (k == "width")
                w = atoi(v.c_str());
            else if (k == "height")
                h = atoi(v.c_str());
            else if (k == "nb_read_packets")
                total = atoi(v.c_str());
            else if (k == "rotation")
                rot = atoi(v.c_str());
            else if (k == "avg_frame_rate")
            {
                const size_t sl = v.find('/');
                const double num = atof(v.c_str()), den = sl == std::string::npos ? 1.0 : atof(v.c_str() + sl + 1);
                rate = den > 0 ? num / den : 0;
            }
        }
    }
    if (w <= 0 || h <= 0 || total <= 0 || !(rate > 0))
    {
        unlink(path.c_str());
        *err = "video: not a video ffprobe reads (ffmpeg and ffprobe must be installed on the server)";
        return false;
    }
    if (rot % 180 != 0)                                        // ffmpeg turns the frames as the display matrix says
        std::swap(w, h);
    const double fps = s->p.video_fps > 0 ? QML_CAST(double, s->p.video_fps) : 2.0;
    const int most = s->p.video_max_frames ? QML_CAST(int, s->p.video_max_frames) : 32;
    // the model's media spec may fix the number (Gemma 4: 32 frames evenly over the video, as its processor), else the rate
    const int n = n_fixed ? std::min(QML_CAST(int, n_fixed), total) : std::min(std::min(std::max(QML_CAST(int, total / rate * fps), 4), most), total);
    std::vector<int> idx(QML_CAST(size_t, n));
    for (int i = 0; i < n; i++)
        idx[QML_CAST(size_t, i)] = n > 1 ? QML_CAST(int, std::nearbyint(QML_CAST(double, i) * (total - 1) / (n - 1))) : 0;
    int tw = 0, th = 0;
    frame_size_of(w, h, n, &tw, &th);
    std::string sel = "select='";
    for (int i = 0; i < n; i++)
        if (!i || idx[QML_CAST(size_t, i)] != idx[QML_CAST(size_t, i) - 1])
            sel += (i ? "+eq(n," : "eq(n,") + std::to_string(idx[QML_CAST(size_t, i)]) + ")";
    sel += "',scale=" + std::to_string(tw) + ":" + std::to_string(th) + ":flags=bicubic";
    ok = run_process({ "ffmpeg", "-v", "error", "-nostdin", "-threads", "1", "-i", path, "-an", "-sn", "-vf", sel, "-fps_mode", "passthrough",
                       "-f", "image2pipe", "-c:v", "png", "-compression_level", "1", "-threads", "1", "-" }, &o, QML_CAST(size_t, 2) << 30, 300000);
    unlink(path.c_str());
    // the PNG files of the output in order
    static const uint8_t k_sig[8] = { 0x89, 'P', 'N', 'G', 0x0d, 0x0a, 0x1a, 0x0a };
    std::vector<std::string> png;
    for (size_t at = 0; ok && o.size() - at >= 8 && memcmp(o.data() + at, k_sig, 8) == 0;)
    {
        size_t e = at + 8;
        bool end = false;
        while (!end && o.size() - e >= 12)
        {
            const uint8_t * q = QML_PTR_CAST(const uint8_t *, o.data()) + e;
            const size_t len = (QML_CAST(size_t, q[0]) << 24) | (QML_CAST(size_t, q[1]) << 16) | (QML_CAST(size_t, q[2]) << 8) | q[3];
            if (len > o.size() - e - 12)
                break;
            end = memcmp(q + 4, "IEND", 4) == 0;
            e += 12 + len;
        }
        if (!end)
            break;
        png.push_back(o.substr(at, e - at));
        at = e;
    }
    // frame i of the selection: equal neighbours of idx are one decoded frame
    std::vector<size_t> at_png(QML_CAST(size_t, n));
    size_t have = 0;
    for (int i = 0; i < n; i++)
    {
        if (i && idx[QML_CAST(size_t, i)] != idx[QML_CAST(size_t, i) - 1])
            have++;
        at_png[QML_CAST(size_t, i)] = have;
    }
    if (!ok || png.size() != have + 1)
    {
        *err = "video: ffmpeg decoded " + std::to_string(png.size()) + " of " + std::to_string(have + 1) + " frames";
        return false;
    }
    frames->clear();
    for (int i = 0; i < n; i++)
    {
        char tm[40];
        snprintf(tm, sizeof tm, "%.17g", idx[QML_CAST(size_t, i)] / rate);
        std::string f = png[at_png[QML_CAST(size_t, i)]];
        add_png_text(f, "Frame Time", tm);
        *frames += f;
    }
    return true;
}

//------------------------------------------------------------
//Func : media_of
//the model's media spec (src/model/media), picked by the vision file's projector, read once
//  in: s
// out: the spec (images only without a matching file; nothing without --vision)
//------------------------------------------------------------
qml_media_spec_t media_of(qml_server * s)
{
    std::lock_guard<std::mutex> lk(s->video_mu);
    if (!s->media_read)
    {
        s->media_read = true;
        if (s->p.vision_path[0])
        {
            char e[256];
            struct stat sb;
            const bool dir = stat(s->p.vision_path, &sb) == 0 && S_ISDIR(sb.st_mode);   // a Mistral folder: kind pixtral
            qml_gguf_t * g = dir ? nullptr : qml_gguf_read(s->p.vision_path, e, sizeof e);
            int64_t k = g ? qml_gguf_find_key(g, "clip.projector_type") : -1;
            if (g && k < 0)
                k = qml_gguf_find_key(g, "clip.vision.projector_type");
            const char * v = dir ? "pixtral" : k >= 0 ? qml_gguf_get_val_str(g, k) : nullptr;
            qml_media_spec_find(v, &s->media);
            s->media.image = true;                             // a vision file takes images, with or without a spec
            qml_log(QML_LOG_INFO, "server", "media: %s (projector %s): image %s, video %s, audio %s", s->media.name.empty() ? "no spec" : s->media.name.c_str(),
                    v ? v : "?", s->media.image ? "on" : "off", s->media.video.on ? "on" : "off", s->media.audio ? "on" : "off");
            qml_gguf_free(g);
        }
    }
    return s->media;
}

//------------------------------------------------------------
//Func : has_video_input
//  in: s
// out: true when video_url videos go to the model as frames: the model's media spec declares a video
//------------------------------------------------------------
bool has_video_input(qml_server * s)
{
    return media_of(s).video.on;
}

void start_request(io_t * io, evhttp_request * req, chat_t * c, qml_request_t & q);
void rig_policy_get(qml_server * s, const qml_identity_t & id, uint8_t & mode, std::string & match);
