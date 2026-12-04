"""The GPU a run will use, read from the CUDA driver before JAX is imported (no CUDA context is created), and the process settings it needs."""
from __future__ import annotations

import ctypes
import os
from typing import NamedTuple, Optional

NATIVE_BELOW = 8.0                    # no bf16 tensor cores: AlphaFold 3 itself runs there, the fast kernels do not
XLA_7X = "--xla_disable_hlo_passes=custom-kernel-fusion-rewriter"      # what run_alphafold.py demands for compute capability 7.x
MEM_VARS = ("XLA_CLIENT_MEM_FRACTION", "XLA_PYTHON_CLIENT_MEM_FRACTION")   # jaxlib refuses both at once


class Card(NamedTuple):
    cc: float                         # CUDA compute capability
    integrated: bool                  # shares its memory with the host (NVIDIA GB10)


def detect(index: int = 0) -> Optional[Card]:
    """The ``index``-th visible CUDA device, or ``None`` without a driver or a device."""
    try:
        cuda = ctypes.CDLL("libcuda.so.1")
    except OSError:
        return None
    dev, v = ctypes.c_int(), ctypes.c_int()
    if cuda.cuInit(0) or cuda.cuDeviceGet(ctypes.byref(dev), index):
        return None
    out = []
    for attribute in (75, 76, 18):                                         # compute capability major, minor; integrated
        if cuda.cuDeviceGetAttribute(ctypes.byref(v), attribute, dev):
            return None
        out.append(v.value)
    return Card(float(f"{out[0]}.{out[1]}"), bool(out[2]))


def index_from(argv) -> int:
    """``--gpu_device`` of run_alphafold.py."""
    for i, tok in enumerate(argv):
        value = ""
        if tok.startswith("--gpu_device="):
            value = tok.split("=", 1)[1]
        elif tok == "--gpu_device" and i + 1 < len(argv):
            value = argv[i + 1]
        if value.isdigit():
            return int(value)
    return 0


def apply_env(card: Optional[Card], default_flags: str, environ=None) -> None:
    """XLA's flags and memory share for this card; whatever the caller set stays."""
    env = os.environ if environ is None else environ
    env.setdefault("XLA_FLAGS", default_flags)
    if card and 7.0 <= card.cc < 8.0 and XLA_7X not in env["XLA_FLAGS"]:
        env["XLA_FLAGS"] += " " + XLA_7X
    if not any(env.get(v) for v in MEM_VARS):
        env[MEM_VARS[0]] = "0.75" if card and card.integrated else "0.90"   # integrated: the host lives in the same memory
