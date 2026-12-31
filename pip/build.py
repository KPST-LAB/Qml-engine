#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
"""Makes the pip packages (wheels) from finished engine builds.

  python3 pip/build.py --build build86 --build build89 --build build90 --build build100 --out dist

Every --build is a build folder of one GPU generation; all of them on the same kind of CPU. qml-engine gets the launcher, the
set-up command, the third-party libraries the programs need (never NVIDIA's, the C library's or the driver's), the web UI and
the tool servers; the programs and the engine's libraries go two generations to a package (PARTS), so that every file stays
under PyPI's 100 MB. qml-engine requires the packages of the generations it was made with, in its own version, and NVIDIA's
libraries, which pip fetches from NVIDIA's own packages."""
import argparse
import base64
import glob
import hashlib
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
PROGRAMS = ("qml_serve", "qml_cli", "qml_convert")
# never copied: the C library, the driver, NVIDIA's libraries (requirements) and libpq (PostgreSQL stores: the system's)
SYSTEM = re.compile(r"^(linux-vdso|ld-linux|libc|libm|libdl|librt|libpthread|libresolv|libutil|libgcc_s|libstdc\+\+|libcuda|libcudart|"
                    r"libcublas|libcublasLt|libcudnn\w*|libnv\w*|libpq)(-|\.|$)")
# third-party libraries whose license text is in pip/licenses
LICENSED = re.compile(r"^(libssl|libcrypto|liblmdb|libsqlite3|libevent\w*)(-|\.)")
NEEDS = ["nvidia-cuda-runtime>=13.0,<14", "nvidia-cublas>=13.1,<14", "nvidia-cuda-nvrtc>=13.0,<14", "nvidia-cudnn-cu13>=9.15,<10"]

COMMANDS = {"qml_serve": "launch:qml_serve", "qml_cli": "launch:qml_cli", "qml_convert": "launch:qml_convert", "qml_setup": "setup:main"}
PARTS = ((86, 89), (90, 100), (87, 110))          # generations that share a package
PATCH = ""                                        # added to qml-engine's version when only its own files changed; "" at a new version
LIMIT = 100e6                                     # PyPI's limit for one file, bytes
SUMMARY = "LLM inference engine for NVIDIA GPUs with conversation memory"
URL = "https://github.com/KPST-LAB/Qml-engine"


def licenses(kind):
    """in: "base" (the package with the third-party libraries) or "part" (the engine's programs). out: {name: file}"""
    def pick(*paths):
        return next(p for p in (os.path.join(ROOT, *q.split("/")) for q in paths) if os.path.isfile(p))
    out = {"LICENSE": pick("release/overlay/LICENSE", "LICENSE"), "NOTICE": pick("release/overlay/NOTICE", "NOTICE"),
           "LICENSE-COMMERCIAL.md": pick("release/overlay/LICENSE-COMMERCIAL.md", "LICENSE-COMMERCIAL.md")}
    third = {"base": ("OpenSSL", "LMDB", "libevent", "SQLite", "OpenH264-Cisco"), "part": ("cudnn-frontend", "nvenc-header", "stb_image", "SubFP4")}[kind]
    out.update({"third_party/%s.txt" % n: pick("pip/licenses/%s.txt" % n) for n in third})
    if kind == "part":
        out.update({"third_party/minja.txt": pick("src/third_party/minja/LICENSE"),
                    "third_party/nlohmann-json.txt": pick("src/third_party/nlohmann/LICENSE.MIT"),
                    "third_party/openh264-headers.txt": pick("src/third_party/openh264/LICENSE")})
    return out


def write_wheel(name, folders, out, version, tag, kind, text, needs=(), commands=None):
    """in: package name, {folder in the wheel: folder on disk}, the output folder, version, platform tag, kind (licenses),
    page text (markdown), requirements, {command: module:function}. out: the wheel's path (a zip as PEP 427 has it)"""
    file, papers = name.replace("-", "_"), licenses(kind)
    info = "%s-%s.dist-info/" % (file, version)
    head = ["Metadata-Version: 2.4", "Name: " + name, "Version: " + version, "Summary: " + SUMMARY +
            ("" if kind == "base" else ": programs of the GPU generations " + ", ".join(name.split("-")[2:])),
            "Author: Korea Platform Service Technology Co., Inc.", "License-Expression: AGPL-3.0-only",
            "Project-URL: Homepage, https://kpst-lab.github.io/Qml-engine/", "Project-URL: Source, " + URL,
            "Project-URL: Changelog, %s/blob/main/CHANGELOG.md" % URL, "Classifier: Environment :: GPU :: NVIDIA CUDA :: 13",
            "Classifier: Operating System :: POSIX :: Linux", "Classifier: Programming Language :: C++",
            "Classifier: Topic :: Scientific/Engineering :: Artificial Intelligence", "Requires-Python: >=3.9",
            "Description-Content-Type: text/markdown"]
    head += ["License-File: " + n for n in papers] + ["Requires-Dist: " + n for n in needs]
    texts = {"METADATA": "\n".join(head) + "\n\n" + text,
             "WHEEL": "Wheel-Version: 1.0\nGenerator: qml-engine\nRoot-Is-Purelib: false\nTag: py3-none-%s\n" % tag}
    if commands:
        texts["entry_points.txt"] = "[console_scripts]\n" + "".join("%s = qml_engine.%s\n" % c for c in commands.items())
    path, record = os.path.join(out, "%s-%s-py3-none-%s.whl" % (file, version, tag)), []

    def add(z, entry, data, mode):
        zi = zipfile.ZipInfo(entry, (2026, 1, 1, 0, 0, 0))
        zi.external_attr, zi.compress_type = (0o100000 | mode) << 16, zipfile.ZIP_DEFLATED
        z.writestr(zi, data, compresslevel=9)
        record.append("%s,sha256=%s,%d" % (entry, base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode(), len(data)))

    def put(z, entry, f):
        with open(f, "rb") as h:
            add(z, entry, h.read(), 0o755 if os.access(f, os.X_OK) else 0o644)
    with zipfile.ZipFile(path, "w") as z:
        for top, d in folders.items():
            for r, _, names in sorted(os.walk(d)):
                for n in sorted(names):
                    put(z, os.path.join(top, os.path.relpath(os.path.join(r, n), d)), os.path.join(r, n))
        for n, f in papers.items():
            put(z, info + "licenses/" + n, f)
        for n, t in texts.items():
            add(z, info + n, t.encode(), 0o644)
        add(z, info + "RECORD", ("\n".join(record) + "\n%sRECORD,,\n" % info).encode(), 0o644)
    size = os.path.getsize(path)
    print("%s  %.1f MB%s" % (path, size / 1e6, "  over PyPI's limit" if size > LIMIT else ""))
    return path


def linked(path, env):
    """in: a program or library, the environment. out: {library name: file} ldd finds for it"""
    out = subprocess.run(["ldd", path], env=env, capture_output=True, text=True).stdout
    return dict(re.findall(r"^\s*(\S+) => (/\S+)", out, re.M)), re.findall(r"^\s*(\S+) => not found", out, re.M)


def glibc(files):
    """in: files. out: the newest glibc version they ask for, as (2, N)"""
    v = [(2, 17)]
    for f in files:
        with open(f, "rb") as h:
            v += [(int(a), int(b)) for a, b in re.findall(rb"GLIBC_(\d+)\.(\d+)", h.read())]
    return max(v)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", action="append", required=True)
    ap.add_argument("--out", default="dist")
    a = ap.parse_args()
    with open(os.path.join(ROOT, "src", "CMakeLists.txt"), encoding="utf-8") as f:
        version = re.search(r"project\([^)]*VERSION\s+([\d.]+)", f.read()).group(1)
    with tempfile.TemporaryDirectory(dir=os.path.dirname(os.path.abspath(a.out))) as tmp:
        pkg = os.path.join(tmp, "qml_engine")
        shutil.copytree(os.path.join(HERE, "qml_engine"), pkg, ignore=shutil.ignore_patterns("__pycache__"))
        third, binaries = {}, {}
        for b in a.build:
            dev = glob.glob(os.path.join(b, "libqml_device_sm*.so"))
            if len(dev) != 1:
                sys.exit("%s: not a finished build (one libqml_device_sm<N>.so expected, %d found)" % (b, len(dev)))
            sm = int(re.search(r"sm(\d+)", os.path.basename(dev[0])).group(1))
            d = binaries[sm] = os.path.join(tmp, "sm%d" % sm)
            os.makedirs(d)
            files = [os.path.join(b, p) for p in PROGRAMS] + glob.glob(os.path.join(b, "libqml_*.so"))
            env = dict(os.environ, LD_LIBRARY_PATH=os.path.abspath(b) + ":" + os.environ.get("LD_LIBRARY_PATH", ""))
            for f in files:
                shutil.copy2(f, d)
                subprocess.run(["strip", "--strip-unneeded", os.path.join(d, os.path.basename(f))], check=True)
                if f.endswith("_store_pg.so"):       # loaded only for a PostgreSQL store, with the system's libpq
                    continue
                found, missing = linked(f, env)
                if missing:
                    sys.exit("%s needs %s: set LD_LIBRARY_PATH to their folders" % (f, ", ".join(missing)))
                third.update({n: p for n, p in found.items() if not SYSTEM.match(n) and not n.startswith("libqml_")})
        unknown = [n for n in third if not LICENSED.match(n)]
        if unknown:
            sys.exit("no license text in pip/licenses for %s: build without them, or add the text" % ", ".join(sorted(unknown)))
        lib = os.path.join(pkg, "lib")
        os.makedirs(lib)
        for n, p in sorted(third.items()):
            shutil.copy2(os.path.realpath(p), os.path.join(lib, n))
        print("third-party libraries:", ", ".join(sorted(third)))
        shutil.copytree(os.path.join(ROOT, "ui"), os.path.join(pkg, "ui"),
                        ignore=shutil.ignore_patterns("__pycache__", "var", "config.json", "test", "tools"))
        shutil.copytree(os.path.join(ROOT, "tools", "mcp"), os.path.join(pkg, "tools"), ignore=shutil.ignore_patterns("__pycache__", "test_*"))
        need = glibc([os.path.join(r, n) for d in [lib] + list(binaries.values()) for r, _, ns in os.walk(d) for n in ns])
        need = max(need, tuple(map(int, platform.libc_ver()[1].split("."))))     # the C++ library is the build machine's too
        tag = "manylinux_%d_%d_%s" % (need + (platform.machine(),))
        os.makedirs(a.out, exist_ok=True)
        needs = list(NEEDS)
        for part in PARTS:
            have = [sm for sm in part if sm in binaries]
            if not have:
                continue
            name = "qml-engine-" + "-".join("sm%d" % sm for sm in have)
            top = name.replace("-", "_")
            write_wheel(name, {top + "/sm%d" % sm: binaries[sm] for sm in have}, a.out, version, tag, "part",
                        "The programs of [qml-engine](%s) for the NVIDIA GPU generations %s. `pip install qml-engine` brings this "
                        "package; it is of no use alone.\n" % (URL, ", ".join("sm_%d" % sm for sm in have)))
            needs.append("%s==%s" % (name, version))
        with open(os.path.join(HERE, "PYPI.md"), encoding="utf-8") as f:
            write_wheel("qml-engine", {"qml_engine": pkg}, a.out, version + PATCH, tag, "base", f.read(), needs, COMMANDS)


if __name__ == "__main__":
    main()
