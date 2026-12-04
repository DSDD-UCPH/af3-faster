#!/usr/bin/env python3
"""Rebuild af3_faster/_core/kernels/triattn_xla/bin/cuda/sm_100/libtriattn_mw_cuda.so from the kit's sources (compute capability 10.0, measured on the NVIDIA B200).

    python tools/build_triattn_mw_sm100.py --kernels <kit>/common/opt_core/opt_core/kernels [--nvcc /usr/local/cuda-13.4/bin/nvcc] [--out DIR]

The library is the kit's sm_90a triangle-attention kernel, row ``cuda_sm90a`` (``kernels/triattn/cuda_sm90a/csrc/triattn_mw.cu``: the many-warp ``mma.sync`` formulation
with a TMA + mbarrier ring that stages the bias, K and V tiles). It uses no ``wgmma``, so the device code compiles for compute_100 as it is; sm_90a code does not load
on 10.0, so the capability needs its own build. Two changes, neither in device code:

  * ``build.py``: ``arch=compute_100,code=sm_100`` and the output directory ``bin/cuda/sm_100``;
  * ``mw_ptx.h``: the driver's ``cuTensorMapEncodeTiled`` is asked for by API version 12.0 (``cudaGetDriverEntryPointByVersion``). ``cudaGetDriverEntryPoint`` asks
    for the version of the toolkit the library was built with; with a toolkit newer than the driver (13.4 against the 13.0 driver of the B200) the driver
    answers nothing and every launch fails with "cuTensorMapEncodeTiled entry point not found".

The geometry is the kit's (3 pair rows x 128 queries per CTA, ring depth 4, one CTA per SM). 4 rows with depth 4 and 3 rows with depth 5 do not fit the 227 KB of
shared memory; the variants that fit were measured per call on the B200 (see bin/cuda/sm_100/README.md).

Measured on the B200 against the sm_100 build of the ``cuda_80`` kernel (the same algorithm with a cp.async ring): see bin/cuda/sm_100/README.md. Only the forward
library is built; the variant with the log-sum-exp store (the differentiable row's forward) has no sm_100 build.

The tree is copied to a neutral directory first so that no site path ends up in the binary. Needs nvcc >= 12.8 with sm_100 support and python3; builds on any host
(no GPU needed). The Python side (``_cuda.py``) picks the library by the device's arch.
"""
from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
import tempfile

OLD_ENTRY = 'cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &p, cudaEnableDefault, &q)'
NEW_ENTRY = 'cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &p, 12000, cudaEnableDefault, &q)'


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--kernels", required=True, help="the kit's common/opt_core/opt_core/kernels directory")
    ap.add_argument("--nvcc", default=shutil.which("nvcc") or "/usr/local/cuda/bin/nvcc")
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "af3_faster/_core/kernels/triattn_xla/bin/cuda/sm_100"))
    a = ap.parse_args()
    kern = os.path.abspath(a.kernels)
    device = "triattn/cuda_sm90a"
    stage = tempfile.mkdtemp(prefix="af3f_mw100_", dir="/tmp")
    root = os.path.join(stage, "kernels")
    try:
        shutil.copytree(os.path.join(kern, "triattn_xla"), os.path.join(root, "triattn_xla"), ignore=shutil.ignore_patterns("bin", "__pycache__"))
        shutil.copytree(os.path.join(kern, device), os.path.join(root, device))
        hdr = os.path.join(root, device, "csrc", "mw_ptx.h")
        text = open(hdr).read()
        if text.count(OLD_ENTRY) != 1:
            sys.exit("build_triattn_mw_sm100: the kit's driver entry-point line is not as expected; the kit moved on")
        open(hdr, "w").write(text.replace(OLD_ENTRY, NEW_ENTRY))
        build = os.path.join(root, "triattn_xla", "csrc", "build.py")
        s = open(build).read()
        for old, new in (('"cuda", "sm_90a"', '"cuda", "sm_100"'), ("arch=compute_90a,code=sm_90a", "arch=compute_100,code=sm_100"), ('"arch": "sm_90a"', '"arch": "sm_100"')):
            if old not in s:
                sys.exit(f"build_triattn_mw_sm100: anchor not found in build.py: {old}")
            s = s.replace(old, new)
        open(build, "w").write(s)
        r = subprocess.run([sys.executable, build, "cuda", "--nvcc", a.nvcc, "--variants", "plain"], cwd=os.path.dirname(build), capture_output=True, text=True)
        if r.returncode:
            sys.exit("build_triattn_mw_sm100: build failed\n" + (r.stdout + r.stderr)[-3000:])
        built = os.path.join(root, "triattn_xla", "bin", "cuda", "sm_100")
        os.makedirs(a.out, exist_ok=True)
        for f in ("libtriattn_mw_cuda.so", "libtriattn_mw_cuda.json"):
            shutil.copy2(os.path.join(built, f), os.path.join(a.out, f))
        so = os.path.join(a.out, "libtriattn_mw_cuda.so")
        site = subprocess.run(["strings", so], capture_output=True, text=True).stdout
        bad = [l for l in site.splitlines() if re.search(r"/home/|ultrascratch|/scratch", l)]
        print(f"built {so}: {os.path.getsize(so)} bytes; site paths in the binary: {len(bad)}")
        return 1 if bad else 0
    finally:
        shutil.rmtree(stage, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
