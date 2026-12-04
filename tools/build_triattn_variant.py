#!/usr/bin/env python3
"""Rebuild af3-faster's own variants of the kit's ``cuda_80`` triangle-attention kernel: bin/cuda/<variant>/libtriattn_sm80_xla.so.

    python tools/build_triattn_variant.py --variant sm_120_2x128 --kernels <kit>/common/opt_core/opt_core/kernels [--nvcc /usr/local/cuda-13.4/bin/nvcc] [--out DIR]

Variants (the arch key ``_sm80._arch()`` returns for a compute capability; the kit's library and the earlier sm_100 / sm_120 builds are not touched):

  ``sm_120_2x128``  compute capability 12.0 (measured on the RTX 5090): code sm_120, source patches p1 + p2 + p3
  ``sm_80_2x128``   compute capability 8.6 and 8.9 (measured on the RTX 3090 Ti and RTX 4090): code sm_80, source patches p1 + p2

Both use ONE geometry for every size of head dim 32 (the pair stack): 2 pair rows x 128 queries per CTA, four warps, a three-slot ring, 49,536 bytes of shared
memory, so two independent CTAs per SM on the cards with 102,400 bytes per SM (the kit sized its tiles for the A100's 164 KB: 74 KB CTAs, one per SM here).
The small-S geometry GeoS<32> reads the build macros TS_S_* (as in tools/build_triattn_sm120.py) and serves every S (TS_SMAX32 / TS_SMAXROWS32 = 2^30).

Source patches (tools/triattn_patches, applied to a copy of the kit's tree; each one asserts its anchors, so a kit that moved on fails the build):

  p1_early_pack       row sums of P by ordinary arithmetic instead of the ones-column mma, the bf16 pack at the end of the phase that takes the exponentials
  p2_bf16_bias        the pair bias staged and streamed as bf16 in fragment order (exact for a bf16 bias; an fp32 bias is rounded to bf16)
  p3_refill_in_phase  the ring refill issued inside the second phase, after its first tensor group (-DTSI_AT=1); a gain on 12.0 only

Accuracy against a float64 reference is that of the kit's kernel (same maximum and RMS error on six mask / bias cases at 200 and 512 tokens).
Needs nvcc >= 12.8 (13.4 used) and python3; builds on any host (no GPU needed), from a neutral directory so that no site path ends up in the binary.
``_sm80.GEOMETRY_BY_ARCH[<variant>]`` must agree with the flags below (the loader checks it against the library).
"""
from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build_triattn_sm120 import NEW_GEO, OLD_GEO  # noqa: E402 - the GeoS<32> line that reads the TS_S_* macros

GEOMETRY_FLAGS = ["-DTS_S_WR32=1", "-DTS_S_RW32=2", "-DTS_S_QG32=4", "-DTS_S_ST32=3", "-DTS_S_MINB32=2", "-DTS_SMAX32=1073741824", "-DTS_SMAXROWS32=1073741824"]
VARIANTS = {
    "sm_120_2x128": {"code": "sm_120", "patches": ("p1_early_pack.py", "p2_bf16_bias.py", "p3_refill_in_phase.py"), "flags": GEOMETRY_FLAGS + ["-DTSI_AT=1"]},
    "sm_80_2x128": {"code": "sm_80", "patches": ("p1_early_pack.py", "p2_bf16_bias.py"), "flags": GEOMETRY_FLAGS},
}
HERE = os.path.dirname(os.path.abspath(__file__))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--variant", required=True, choices=sorted(VARIANTS))
    ap.add_argument("--kernels", required=True, help="the kit's common/opt_core/opt_core/kernels directory")
    ap.add_argument("--nvcc", default=shutil.which("nvcc") or "/usr/local/cuda/bin/nvcc")
    ap.add_argument("--out", default=None, help="default: af3_faster/_core/kernels/triattn_xla/bin/cuda/<variant>")
    a = ap.parse_args()
    v = VARIANTS[a.variant]
    out = a.out or os.path.join(os.path.dirname(HERE), "af3_faster/_core/kernels/triattn_xla/bin/cuda", a.variant)
    kern = os.path.abspath(a.kernels)
    native = "triattn/triattn_native/pkg/v11/triattn_pkg/cuda_80"
    stage = tempfile.mkdtemp(prefix="af3f_tav_", dir="/tmp")
    root = os.path.join(stage, "kernels")
    try:
        shutil.copytree(os.path.join(kern, "triattn_xla"), os.path.join(root, "triattn_xla"), ignore=shutil.ignore_patterns("bin", "__pycache__"))
        shutil.copytree(os.path.join(kern, native), os.path.join(root, native))
        hdr = os.path.join(root, native, "csrc", "launch_sm80.cuh")
        text = open(hdr).read()
        if OLD_GEO not in text:
            sys.exit("build_triattn_variant: the kit's GeoS<32> line is not as expected; the kit moved on")
        open(hdr, "w").write(text.replace(OLD_GEO, NEW_GEO))
        build = os.path.join(root, "triattn_xla", "csrc", "build.py")
        s = open(build).read()
        code = v["code"]
        for old, new in (('"cuda", "sm_80"', '"cuda", "%s"' % a.variant), ("arch=compute_80,code=sm_80", "arch=compute_%s,code=%s" % (code[3:], code)),
                         ('"arch": "sm_80"', '"arch": "%s"' % a.variant), ('"-DTS_HAVE_D64"]', '"-DTS_HAVE_D64"' + "".join(f', "{f}"' for f in v["flags"]) + "]")):
            if old not in s:
                sys.exit(f"build_triattn_variant: anchor not found in build.py: {old}")
            s = s.replace(old, new)
        open(build, "w").write(s)
        g = {"ROOT": root, "NATIVE": os.path.join(root, native, "csrc")}          # the patches share one namespace (p2 and p3 use p1's rep())
        for name in v["patches"]:
            path = os.path.join(HERE, "triattn_patches", name)
            exec(compile(open(path).read(), path, "exec"), g)
        r = subprocess.run([sys.executable, build, "sm80", "--nvcc", a.nvcc], cwd=os.path.dirname(build), capture_output=True, text=True)
        if r.returncode:
            sys.exit("build_triattn_variant: build failed\n" + r.stderr[-3000:])
        built = os.path.join(root, "triattn_xla", "bin", "cuda", a.variant)
        os.makedirs(out, exist_ok=True)
        for f in ("libtriattn_sm80_xla.so", "libtriattn_sm80_xla.json"):
            shutil.copy2(os.path.join(built, f), os.path.join(out, f))
        so = os.path.join(out, "libtriattn_sm80_xla.so")
        site = subprocess.run(["strings", so], capture_output=True, text=True).stdout
        bad = [l for l in site.splitlines() if re.search(r"/home/|ultrascratch|/scratch", l)]
        print(f"built {so}: {os.path.getsize(so)} bytes; site paths in the binary: {len(bad)}")
        return 1 if bad else 0
    finally:
        shutil.rmtree(stage, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
