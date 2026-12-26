# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
"""Starts the package's programs: picks the build of this machine's GPU generation and the folders of the CUDA libraries."""
import glob
import os
import sys

from . import device

HERE = os.path.dirname(os.path.abspath(__file__))
CODECS = os.path.expanduser("~/.qml/lib")         # OpenH264, when the user had qml_setup download it


def builds():
    """in: none. out: {generation: folder} of the builds in the packages qml-engine-sm..., every sys.path entry"""
    found = [d for p in sys.path for d in glob.glob(os.path.join(p, "qml_engine_sm*", "sm*"))]
    return {int(os.path.basename(d)[2:]): d for d in reversed(found)}


def nvidia_dirs():
    """in: none. out: the library folders of NVIDIA's pip packages (site-packages/nvidia/*/lib), every sys.path entry"""
    out = []
    for p in sys.path:
        for d in sorted(glob.glob(os.path.join(p, "nvidia", "*", "lib"))):
            if d not in out:
                out.append(d)
    return out


def program(name):
    """in: program name. out: (path, environment) for this machine's GPU; raises device.DeviceError"""
    have = builds()
    sms = {g["sm"] for g in device.gpus()}
    fit = [s for s in sms if s in have]
    if not fit:
        raise device.DeviceError("this package has no build for the GPU generation %s (it has: %s)"
                                 % (", ".join(map(str, sorted(sms))), ", ".join(map(str, sorted(have))) or "none"))
    d = have[fit[0]]
    env = dict(os.environ)
    dirs = [d, os.path.join(HERE, "lib"), CODECS] + nvidia_dirs()
    if env.get("LD_LIBRARY_PATH"):
        dirs.append(env["LD_LIBRARY_PATH"])
    env["LD_LIBRARY_PATH"] = ":".join(dirs)
    return os.path.join(d, name), env


def run(name):
    """in: program name. out: does not return: this process becomes the program, with the command line's arguments"""
    try:
        path, env = program(name)
    except device.DeviceError as ex:
        sys.exit("%s: %s" % (name, ex))
    os.execve(path, [name] + sys.argv[1:], env)


def qml_serve():
    run("qml_serve")


def qml_cli():
    run("qml_cli")


def qml_convert():
    run("qml_convert")
