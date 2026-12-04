# sm_120 build of the kit's `cuda_80` triangle-attention library

`libtriattn_sm80_xla.so` here is af3-faster's own build, not a file of the kit. It is the kit's sm_80 member of the triangle-attention kernel family
(row `cuda_80`: `mma.sync` / `ldmatrix` / `cp.async` multistage ring, head dim 16 / 32 / 64, bf16, forward) compiled from the kit's sources for compute capability 12.0
(`-gencode arch=compute_120,code=sm_120`), for NVIDIA consumer Blackwell cards (RTX 5090). Sources, their sha256 and the nvcc flags are in `libtriattn_sm80_xla.json`.

Reproduce it with `tools/build_triattn_sm120.py --kernels <kit>/common/opt_core/opt_core/kernels` (nvcc >= 12.8, no GPU needed; built from a neutral directory, so no site
path ends up in the binary; requires glibc >= 2.17).

One change against the kit's sources, in the CTA geometry the kit sized for an A100: the small-S geometry of head dim 32 (used for every pair-stack call up to 1280 tokens)
is 2 pair rows x 64 queries per CTA instead of 4 x 64. The kit's CTA needs 74,112 bytes of shared memory, which on this card (102,400 bytes per SM, 101,376 per block) leaves
one CTA, four warps, per SM; the new one needs 49,536 bytes and two CTAs fit. Per call at 512-1280 tokens it is 14-15 % faster than the kit's geometry. The large-S geometry
(98,688 bytes, one CTA per SM) is the kit's: no variant was faster at 1536 or 2048 tokens. The change is the macros `TS_S_*32` in `launch_sm80.cuh` (defaults = the kit's
values), set by the build script. `_sm80.py` keeps the matching geometry table (`GEOMETRY_BY_ARCH`) and the loader checks it against the library.

* Loaded by `_sm80.py` (row `cuda_80`), which picks this library on a compute capability 12.x device and the kit's sm_80 library otherwise; the row is made selectable by
  `af3_faster/extra/triattn_rows.py` (data in `gpu_profiles.json`).
* Checked on an RTX 5090: the output matches the Pallas row to bf16 rounding (max difference 7.8e-3 on unit-variance inputs).
* What the card allows (measured): `mma.sync` bf16 with fp32 accumulate 249 TFLOPS (four warps per SM saturate it), `ex2` 7.7 Texp/s, DRAM 1.49 TB/s, L2 4.7 TB/s. This
  kernel runs at about 150 TFLOPS at 1024 tokens and 166-172 TFLOPS at 1536-2048.

## aarch64

`aarch64/libtriattn_sm80_xla.so` is the same build (same sources, flags and geometry) made on an NVIDIA GB10 (compute capability 12.1, aarch64, nvcc 13.0), with the
aarch64 build of the kit's XLA-FFI launcher in `bin/launcher/ffi-0.3/aarch64`. The manifest marks both with `"machine": "aarch64"`; the loaders pick host libraries by
machine type (an entry without `machine` is an x86-64 build). The 12.1 entry of `gpu_profiles.json` uses the row from 960 tokens.
