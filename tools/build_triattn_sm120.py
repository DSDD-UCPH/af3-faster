#!/usr/bin/env python3
"""Rebuild af3_faster/_core/kernels/triattn_xla/bin/cuda/sm_120/libtriattn_sm80_xla.so from the kit's sources (NVIDIA RTX 5090, compute capability 12.0).

    python tools/build_triattn_sm120.py --kernels <kit>/common/opt_core/opt_core/kernels [--nvcc /usr/local/cuda-12.9/bin/nvcc] [--out DIR]

The library is the kit's ``cuda_80`` triangle-attention kernel (mma.sync / ldmatrix / cp.async ring) compiled for compute_120 with two changes, both in the CTA geometry
the kit sized for an A100 (164 KB of shared memory per SM, two CTAs of 74 KB per SM):

  * ``launch_sm80.cuh``: the small-S geometry of head dim 32 (GeoS<32>, used for every pair-stack call up to 1280 tokens) reads the build macros TS_S_WR32 / RW32 / QG32 /
    ST32 / MINB32 like the other geometries do (defaults = the kit's values);
  * the build defines them as WR 2, RW 1, QG 2, ST 3, MINB 2: R = 2 pair rows x 64 queries per CTA, 49,536 bytes of shared memory, two CTAs per SM (the RTX 5090 has
    102,400 bytes per SM and 101,376 per block, so the kit's 74,112-byte CTA left one CTA, four warps, per SM). Measured per call at 512-1280 tokens: 14-15 % faster.
    The large-S geometry (S > 1280) is the kit's: no variant of it was faster at 1536 / 2048 tokens.

Everything else (device code, launch template, host side, flags) is the kit's. The tree is copied to a neutral directory first so that no site path ends up in the binary.
Needs nvcc >= 12.8 and python3; builds on any host (no GPU needed). The Python side (`_sm80.py`) takes its geometry table from GEOMETRY_BY_ARCH, which must agree with
GEOMETRY_FLAGS below (the loader checks it against the library).
"""
from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
import tempfile

GEOMETRY_FLAGS = ["-DTS_S_WR32=2", "-DTS_S_RW32=1", "-DTS_S_QG32=2", "-DTS_S_ST32=3", "-DTS_S_MINB32=2"]

OLD_GEO = "template <> struct GeoS<32> { static constexpr int WR = 2, RW = 2, QG = 2, ST = 3, MINB = 2, SMAX = TS_SMAX32, SMAX_ROWS = TS_SMAXROWS32; };"
NEW_GEO = """#ifndef TS_S_WR32
#define TS_S_WR32 2
#endif
#ifndef TS_S_RW32
#define TS_S_RW32 2
#endif
#ifndef TS_S_QG32
#define TS_S_QG32 2
#endif
#ifndef TS_S_ST32
#define TS_S_ST32 3
#endif
#ifndef TS_S_MINB32
#define TS_S_MINB32 2
#endif
template <> struct GeoS<32> { static constexpr int WR = TS_S_WR32, RW = TS_S_RW32, QG = TS_S_QG32, ST = TS_S_ST32, MINB = TS_S_MINB32, SMAX = TS_SMAX32, SMAX_ROWS = TS_SMAXROWS32; };"""


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--kernels", required=True, help="the kit's common/opt_core/opt_core/kernels directory")
    ap.add_argument("--nvcc", default=shutil.which("nvcc") or "/usr/local/cuda/bin/nvcc")
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "af3_faster/_core/kernels/triattn_xla/bin/cuda/sm_120"))
    a = ap.parse_args()
    kern = os.path.abspath(a.kernels)
    native = "triattn/triattn_native/pkg/v11/triattn_pkg/cuda_80"
    stage = tempfile.mkdtemp(prefix="af3f_sm120_", dir="/tmp")
    root = os.path.join(stage, "kernels")
    try:
        shutil.copytree(os.path.join(kern, "triattn_xla"), os.path.join(root, "triattn_xla"), ignore=shutil.ignore_patterns("bin", "__pycache__"))
        shutil.copytree(os.path.join(kern, native), os.path.join(root, native))
        hdr = os.path.join(root, native, "csrc", "launch_sm80.cuh")
        text = open(hdr).read()
        if OLD_GEO not in text:
            sys.exit("build_triattn_sm120: the kit's GeoS<32> line is not as expected; the kit moved on")
        open(hdr, "w").write(text.replace(OLD_GEO, NEW_GEO))
        build = os.path.join(root, "triattn_xla", "csrc", "build.py")
        s = open(build).read()
        for old, new in (('"cuda", "sm_80"', '"cuda", "sm_120"'), ("arch=compute_80,code=sm_80", "arch=compute_120,code=sm_120"), ('"arch": "sm_80"', '"arch": "sm_120"'),
                         ('"-DTS_HAVE_D64"]', '"-DTS_HAVE_D64"' + "".join(f', "{f}"' for f in GEOMETRY_FLAGS) + "]")):
            if old not in s:
                sys.exit(f"build_triattn_sm120: anchor not found in build.py: {old}")
            s = s.replace(old, new)
        open(build, "w").write(s)
        r = subprocess.run([sys.executable, build, "sm80", "--nvcc", a.nvcc], cwd=os.path.dirname(build), capture_output=True, text=True)
        if r.returncode:
            sys.exit("build_triattn_sm120: build failed\n" + r.stderr[-3000:])
        built = os.path.join(root, "triattn_xla", "bin", "cuda", "sm_120")
        os.makedirs(a.out, exist_ok=True)
        for f in ("libtriattn_sm80_xla.so", "libtriattn_sm80_xla.json"):
            shutil.copy2(os.path.join(built, f), os.path.join(a.out, f))
        so = os.path.join(a.out, "libtriattn_sm80_xla.so")
        site = subprocess.run(["strings", so], capture_output=True, text=True).stdout
        bad = [l for l in site.splitlines() if re.search(r"/home/|ultrascratch|/scratch", l)]
        print(f"built {so}: {os.path.getsize(so)} bytes; site paths in the binary: {len(bad)}")
        return 1 if bad else 0
    finally:
        shutil.rmtree(stage, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
