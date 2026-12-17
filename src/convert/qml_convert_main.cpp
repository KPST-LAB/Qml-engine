// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// convert/qml_convert_main.cpp — qml_convert: an HF model directory (*.safetensors) into a qml model directory that
// qml_serve --model opens without the safetensors: model.qimg (the weight image the safetensors loader makes on a first
// open; docs/manual/convert.md) and the HF files that are not weights (config, tokenizer, chat
// template, generation config). The image format is the loader's own; nothing new is stored.
//
//   qml_convert --model SRC --name NAME [--dir D (default .)] [--dtype keep|f16|bf16|q8_0 (default keep)]
//   -> D/NAME/model.qimg + the files of SRC other than *.safetensors

#include "gen/qml_gen_wan.h"
#include "model/qml_model_load.h"
#include "qml/qml_model.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <dirent.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

namespace
{
//------------------------------------------------------------
//Func : usage_text
// out: the usage line
//------------------------------------------------------------
const char * usage_text()
{
    return "usage: qml_convert --model SRC --name NAME [--dir D] [--dtype keep|f16|bf16|q8_0] [--adapter PATH]\n"
           "  --adapter: a LoRA merged into the weights before their rounding (a file, or a folder with <SRC's name>.safetensors\n"
           "  or adapter_model.safetensors); Wan2.2 expert folders so far; the image records it\n"
           "  SRC: HF model directory (*.safetensors); writes D/NAME/model.qimg and the HF files other than the weights\n";
}

//------------------------------------------------------------
//Func : ends_with
//  in: s, tail
// out: true when s ends with tail
//------------------------------------------------------------
bool ends_with(const std::string & s, const char * tail)
{
    const size_t n = strlen(tail);
    return s.size() >= n && s.compare(s.size() - n, n, tail) == 0;
}

//------------------------------------------------------------
//Func : make_dirs
//  in: path
// out: true when the directory exists afterwards
//------------------------------------------------------------
bool make_dirs(const std::string & path)
{
    for (size_t at = 1; at <= path.size(); at++)
        if (at == path.size() || path[at] == '/')
            mkdir(path.substr(0, at).c_str(), 0755);
    struct stat st;
    return stat(path.c_str(), &st) == 0 && S_ISDIR(st.st_mode);
}

//------------------------------------------------------------
//Func : copy_file
//  in: from, to
// out: true when copied whole
//------------------------------------------------------------
bool copy_file(const std::string & from, const std::string & to)
{
    const int in = open(from.c_str(), O_RDONLY);
    if (in < 0)
        return false;
    const int out = open(to.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (out < 0)
    {
        close(in);
        return false;
    }
    std::vector<char> buf(1 << 20);
    bool ok = true;
    for (;;)
    {
        const ssize_t n = read(in, buf.data(), buf.size());
        if (n == 0)
            break;
        if (n < 0 || write(out, buf.data(), QML_CAST(size_t, n)) != n)
        {
            ok = false;
            break;
        }
    }
    close(in);
    ok = close(out) == 0 && ok;
    return ok;
}

//------------------------------------------------------------
//Func : files_of
//  in: dir; tail — name ending ("" = every regular file)
// out: names of the regular files in dir (no dot files)
//------------------------------------------------------------
std::vector<std::string> files_of(const std::string & dir, const char * tail)
{
    std::vector<std::string> out;
    DIR * d = opendir(dir.c_str());
    while (dirent * e = d ? readdir(d) : nullptr)
    {
        const std::string n = e->d_name;
        struct stat st;
        if (n.empty() || n[0] == '.' || stat((dir + "/" + n).c_str(), &st) != 0 || !S_ISREG(st.st_mode))
            continue;
        if (!*tail || ends_with(n, tail))
            out.push_back(n);
    }
    if (d)
        closedir(d);
    return out;
}

//------------------------------------------------------------
//Func : seconds_since
//  in: t0
// out: seconds since t0
//------------------------------------------------------------
double seconds_since(std::chrono::steady_clock::time_point t0)
{
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}
} // namespace

//------------------------------------------------------------
//Func : main
//  in: argc, argv — see usage_text
// out: 0 converted and opened again; 1 failure; 2 usage
//------------------------------------------------------------
int main(int argc, char ** argv)
{
    std::string src, name, dir = ".", dtype = "keep", adapter;
    for (int i = 1; i < argc; i++)
    {
        const std::string a = argv[i];
        if (i + 1 >= argc)
        {
            fprintf(stderr, "%s: a value is missing\n%s", a.c_str(), usage_text());
            return 2;
        }
        const char * v = argv[++i];
        if (a == "--model")
            src = v;
        else if (a == "--name")
            name = v;
        else if (a == "--dir")
            dir = v;
        else if (a == "--dtype")
            dtype = v;
        else if (a == "--adapter")
            adapter = v;
        else
        {
            fprintf(stderr, "unknown option %s\n%s", a.c_str(), usage_text());
            return 2;
        }
    }
    if (src.empty() || name.empty() || name.find('/') != std::string::npos || name == "." || name == "..")
    {
        fprintf(stderr, "%s", usage_text());
        return 2;
    }
    if (dtype != "keep" && dtype != "f16" && dtype != "bf16" && dtype != "q8_0")
    {
        fprintf(stderr, "--dtype: keep, f16, bf16 or q8_0, not %s\n", dtype.c_str());
        return 2;
    }
    while (src.size() > 1 && src.back() == '/')
        src.pop_back();
    struct stat st;
    if (stat(src.c_str(), &st) != 0 || !S_ISDIR(st.st_mode) || files_of(src, ".safetensors").empty())
    {
        fprintf(stderr, "%s: not an HF model directory with *.safetensors (GGUF files are opened as they are)\n", src.c_str());
        return 1;
    }
    const std::string out = dir + "/" + name;
    if (stat((out + "/model.qimg").c_str(), &st) == 0)
    {
        fprintf(stderr, "%s/model.qimg exists: remove it or give another --name\n", out.c_str());
        return 1;
    }
    if (!make_dirs(out))
    {
        fprintf(stderr, "%s: cannot make the directory\n", out.c_str());
        return 1;
    }
    for (const std::string & n : files_of(out, ".qimg"))     // images of an earlier run that stopped
        unlink((out + "/" + n).c_str());
    // a Wan2.2 DiT expert folder (config.json "_class_name": "WanModel"): its own weight image (gen/qml_gen_wan.h
    // wan_weights: weights bf16, the rest fp32; the general writer qml_weight_image_write), which wan_open reads instead of the
    // safetensors
    std::string cfg;
    if (FILE * cf = fopen((src + "/config.json").c_str(), "rb"))
    {
        char b[4096];
        for (size_t n; (n = fread(b, 1, sizeof b, cf)) > 0;)
            cfg.append(b, n);
        fclose(cf);
    }
    const bool wan = cfg.find("\"WanModel\"") != std::string::npos;
    if (!adapter.empty())
    {
        // the adapter file: given, or the one in the given folder named after the source folder (Wan2.2-Lightning: one per expert)
        const std::string base = src.substr(src.rfind('/') == std::string::npos ? 0 : src.rfind('/') + 1);
        struct stat as;
        if (stat(adapter.c_str(), &as) == 0 && S_ISDIR(as.st_mode))
        {
            const std::string a1 = adapter + "/" + base + ".safetensors", a2 = adapter + "/adapter_model.safetensors";
            adapter = stat(a1.c_str(), &as) == 0 ? a1 : a2;
        }
        if (stat(adapter.c_str(), &as) != 0 || !S_ISREG(as.st_mode))
        {
            fprintf(stderr, "--adapter: %s is not a file\n", adapter.c_str());
            return 1;
        }
        if (!wan)
        {
            fprintf(stderr, "--adapter: Wan2.2 expert folders only so far\n");
            return 1;
        }
    }
    if (wan && dtype != "keep" && dtype != "bf16")
    {
        fprintf(stderr, "%s: a Wan expert's image is bf16 (--dtype keep or bf16)\n", src.c_str());
        return 1;
    }
    const auto t0 = std::chrono::steady_clock::now();
    qml_model_base_t * m = nullptr;
    qml_status_t r = QML_OK;
    if (wan)
    {
        // the expert's layout (gen/qml_gen_wan.h wan_weights) written by the general writer
        struct wan_src_t
        {
            std::vector<qml_tensor_desc_t> table;
            std::vector<uint8_t>           bytes;
        } ws;
        uint8_t fp[32];
        const std::string why = wan_weights(src, adapter, ws.table, ws.bytes, fp);
        if (!why.empty())
        {
            fprintf(stderr, "%s\n", why.c_str());
            return 1;
        }
        const qml_weight_image_source_t copy = [](void * ctx, uint32_t i, void * dst, uint64_t n) -> qml_status_t {
            const wan_src_t * w = QML_PTR_CAST(const wan_src_t *, ctx);
            memcpy(dst, w->bytes.data() + w->table[i].file_offset, n);
            return QML_OK;
        };
        if ((r = qml_weight_image_write((out + "/model.qimg").c_str(), ws.table.data(), QML_CAST(uint32_t, ws.table.size()), copy, &ws, fp)) != QML_OK)
        {
            fprintf(stderr, "%s/model.qimg: %s\n", out.c_str(), qml_last_error_detail());
            return 1;
        }
    }
    else
    {
        // the safetensors loader writes its image into QML_IMAGE_DIR, in the matrix type of QML_IMAGE_DTYPE
        setenv("QML_IMAGE_DIR", out.c_str(), 1);
        if (dtype == "keep")
            unsetenv("QML_IMAGE_DTYPE");
        else
            setenv("QML_IMAGE_DTYPE", dtype.c_str(), 1);
        r = qml_model_open(src.c_str(), nullptr, &m);
        if (r != QML_OK)
        {
            fprintf(stderr, "%s: open failed: %s\n", src.c_str(), qml_last_error_detail());
            return 1;
        }
        qml_model_close(m);
        const std::vector<std::string> imgs = files_of(out, ".qimg");
        if (imgs.size() != 1 || rename((out + "/" + imgs[0]).c_str(), (out + "/model.qimg").c_str()) != 0)
        {
            fprintf(stderr, "%s: expected one weight image, found %zu\n", out.c_str(), imgs.size());
            return 1;
        }
    }
    const double t_img = seconds_since(t0);
    // the HF files other than the weights (config.json, tokenizer files, chat template, generation config, ...); weight files
    // of any format stay out (a GGUF beside the safetensors was copied whole)
    size_t n_copied = 0;
    for (const std::string & n : files_of(src, ""))
    {
        bool weights = ends_with(n, ".safetensors.index.json");
        for (const char * x : { ".safetensors", ".gguf", ".bin", ".pt", ".pth", ".ckpt", ".onnx", ".h5", ".msgpack", ".qimg" })
            weights = weights || ends_with(n, x);
        if (weights)
            continue;
        if (!copy_file(src + "/" + n, out + "/" + n))
        {
            fprintf(stderr, "%s: copy failed\n", n.c_str());
            return 1;
        }
        n_copied++;
    }
    if (wan)
    {
        stat((out + "/model.qimg").c_str(), &st);
        printf("%s: model.qimg %.2f GB (Wan expert, weights bf16%s%s), %zu other files; image made in %.1f s\n", out.c_str(),
               QML_CAST(double, st.st_size) / 1e9, adapter.empty() ? "" : ", merged ", adapter.c_str(), n_copied, t_img);
        return 0;
    }
    // the result opened as qml_serve opens it
    const auto t1 = std::chrono::steady_clock::now();
    unsetenv("QML_IMAGE_DIR");
    if ((r = qml_model_open(out.c_str(), nullptr, &m)) != QML_OK)
    {
        fprintf(stderr, "%s: the converted directory does not open: %s\n", out.c_str(), qml_last_error_detail());
        return 1;
    }
    const uint32_t n_tensors = m->n_tensors;
    const uint64_t n_bytes = m->n_bytes;
    qml_model_close(m);
    stat((out + "/model.qimg").c_str(), &st);
    printf("%s: model.qimg %.2f GB (%u tensors, %.2f GB weights, dtype %s), %zu other files; image made in %.1f s, opened again in %.2f s\n",
           out.c_str(), QML_CAST(double, st.st_size) / 1e9, n_tensors, QML_CAST(double, n_bytes) / 1e9, dtype.c_str(), n_copied, t_img, seconds_since(t1));
    return 0;
}
