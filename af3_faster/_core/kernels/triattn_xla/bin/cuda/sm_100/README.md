# sm_100 builds of the kit's triangle-attention libraries

Two libraries here are af3-faster's own builds for compute capability 10.0 (NVIDIA B200), not files of the kit: `libtriattn_mw_cuda.so` (row `cuda_sm90a`, the
row that serves the pair stack from 256 tokens; last section) and `libtriattn_sm80_xla.so` (row `cuda_80`, the row below that and wherever the first refuses a
call; described first, it was the capability's only row until the other was built).

## `libtriattn_sm80_xla.so` (row `cuda_80`)

`libtriattn_sm80_xla.so` here is af3-faster's own build, not a file of the kit. It is the kit's sm_80 member of the triangle-attention kernel family
(row `cuda_80`: `mma.sync` / `ldmatrix` / `cp.async` multistage ring, head dim 16 / 32 / 64, bf16, forward) compiled from the kit's sources for compute capability
10.0 (`-gencode arch=compute_100,code=sm_100`), for NVIDIA data-centre Blackwell cards (B200). sm_80 code does not load on 10.0, so the capability needs its own
build. Sources, their sha256 and the nvcc flags are in `libtriattn_sm80_xla.json`.

Reproduce it with `tools/build_triattn_sm100.py --kernels <kit>/common/opt_core/opt_core/kernels` (nvcc 13.4, no GPU needed; built from a neutral directory on a
glibc 2.31 host, so no site path ends up in the binary and it requires glibc >= 2.17 only).

* Loaded by `_sm80.py` (row `cuda_80`), which picks this library on a compute capability 10.x device; the row is made selectable by
  `af3_faster/extra/triattn_rows.py` (data in `gpu_profiles.json`, entry 10.0).
* Geometry: as the sm_120 build, one change to the kit's. The head dim 32 small-S tile (every pair-stack call up to 1280 tokens) is 2 pair rows x 64 queries per
  CTA instead of the kit's 4 x 64, here with three CTAs per SM (`-DTS_S_RW32=1 -DTS_S_MINB32=3`; the B200 has 148 SMs with 233,472 bytes of shared memory each).
  Above 1280 tokens the tile is the kit's. Measured on the B200 against the unmodified build, per seed, the row serving from 64 tokens, two passes,
  AlphaFold 3 / OpenFold3 weights: 256 tokens 1.028 / 1.011 and 1.023 / 1.030, 320: 1.039 / 1.051 and 1.046 / 1.044, 384: 1.018 / 1.019 and 1.013 / 1.010,
  448: 1.031 / 1.036 and 1.038 / 1.042, 512: 1.010 / 1.002 and 1.006 / 1.008, 768: 1.005 / 1.002 (AlphaFold 3). At 320 tokens the kit's tile is slower than the
  Pallas row it replaces (0.96x / 0.98x), this one is not (1.01x). Per call (ms, this build / the kit's tile, pair-stack
  shape): with no key masked 0.155 / 0.166 at 320 tokens, 0.307 / 0.329 at 448, 0.424 / 0.432 at 512, 2.55 / 2.57 at 1024, 4.76 / 4.82 at 1280; with the last 10 % of
  the keys masked (padding, what the model has) 0.101 / 0.116 at 256, 0.421 / 0.436 at 512, 2.41 / 2.44 at 1024; same output sum as the kit's tile at every size,
  rms deviation from a float32 reference 0.19 % (bf16 rounding). A build with the 2 x 64 tile above 1280 tokens as well was the same per call there (2048 tokens:
  18.54 against 18.61 ms, 3072: 61.26 against 60.93 ms), so the kit's tile stays above 1280.
* Compiler: nvcc 13.4 gives a 3-4 % faster kernel per call than 12.9 and 13.1 on this card (same sources and flags).
* Kernels for the Blackwell tensor-core path (`tcgen05.mma` with tensor memory) were written and measured on the B200 as well (four variants, all correct): none was
  faster than this kernel from 512 tokens (1024 tokens: 4.4 ms against 3.9 ms per call with a random key mask). Staging keys from global to shared memory and the
  softmax bound the kernel, not tensor-core throughput. cuBLAS before 13.2 also frees tensor-memory buffers more than once (its own warning at start-up), which makes a
  tensor-memory kernel next to cuBLAS calls unsafe there.

## `libtriattn_mw_cuda.so` (row `cuda_sm90a`)

The kit's sm_90a member of the kernel family (`kernels/triattn/cuda_sm90a/csrc/triattn_mw.cu`: `mma.sync` products in registers, a max-free streaming softmax, 12 warps
per CTA over 3 pair rows x 128 queries, and a TMA + mbarrier ring that stages the bias, K and V tiles). It uses `mma.sync`, not `wgmma`, so the device code compiles for
compute_100 unchanged (`-gencode arch=compute_100,code=sm_100`); the kit's other sm_90a kernel (`triattn_native`, `wgmma`) cannot be built for 10.0. Sources, their
sha256 and the nvcc flags are in `libtriattn_mw_cuda.json`.

Reproduce it with `tools/build_triattn_mw_sm100.py --kernels <kit>/common/opt_core/opt_core/kernels` (nvcc 13.4, no GPU needed, built from a neutral directory).

* One host-side change to the kit's sources: the driver's `cuTensorMapEncodeTiled` is asked for by API version 12.0 (`cudaGetDriverEntryPointByVersion`). The kit's
  call asks for the version of the toolkit the library was built with; a library built with nvcc 13.4 then fails on a driver of CUDA 13.0 (the B200's) at every launch
  with "cuTensorMapEncodeTiled entry point not found".
* Loaded by `_cuda.py` (row `cuda_sm90a`), which picks this library on a compute capability 10.x device and the kit's `bin/cuda/sm_90a` library on 9.0. The row is
  ordered ahead of `cuda_80` by `af3_faster/extra/triattn_rows.py` (data in `gpu_profiles.json`, entry 10.0). Only the forward library has an sm_100 build; the
  variant with the log-sum-exp store (the differentiable row's forward on 9.0) has none.
* Geometry: the kit's (3 pair rows per CTA, ring depth 4, one CTA per SM). The other tiles that fit the 227 KB of shared memory were measured per call and are not
  faster (numbers below).
* Measured: B200. Row cuda_sm90a is the kit's sm_90a kernel (mma.sync products in registers, a max-free streaming softmax, and a TMA + mbarrier ring that stages the bias, K and V tiles; 12 warps per CTA over 3 pair rows x 128 queries; no wgmma), compiled for sm_100 by af3-faster. Per call, cuda_80 (sm_100 build) -> cuda_sm90a (sm_100 build), ms, pair-stack shape, the last 10 % of the keys masked (padding, what the model has): 256: 0.108 -> 0.102, 384: 0.224 -> 0.200, 512: 0.425 -> 0.358, 768: 1.098 -> 0.885, 1024: 2.428 -> 1.891, 1536: 7.526 -> 5.616, 2048: 17.034 -> 12.571, 3072: 56.201 -> 41.208, 4096: 129.688 -> 96.593; no key masked: 256: 0.110 -> 0.105, 512: 0.424 -> 0.358, 1024: 2.560 -> 1.992, 2048: 18.632 -> 13.710, 3072: 61.030 -> 44.664; the output sums of the two rows are identical at every size. Per seed, the entry with cuda_80 alone -> with cuda_sm90a first from 256 tokens, per pass: AlphaFold 3 256: 0.87 -> 0.89 / 0.87 / 0.88 / 0.88 s (0.987 / 1.001 / 0.990 / 0.994x), 320: 1.35 -> 1.36 s (0.991x), 384: 1.42 -> 1.40 / 1.39 / 1.40 / 1.40 s (1.014 / 1.015 / 1.012 / 1.013x), 448: 2.16 -> 2.13 s (1.013x), 512: 2.25 -> 2.18 / 2.20 / 2.18 / 2.19 s (1.032 / 1.025 / 1.034 / 1.031x), 768: 4.53 -> 4.23 / 4.25 s (1.071 / 1.065x), 1024: 8.31 -> 7.59 / 7.60 / 7.60 / 7.62 / 7.60 s (1.095 / 1.094 / 1.093 / 1.090 / 1.094x), 1536: 20.69 -> 18.15 s (1.140x), 2048: 41.58 -> 35.91 / 35.75 / 35.94 / 35.95 / 36.01 s (1.158 / 1.163 / 1.157 / 1.157 / 1.155x), 3072: 120.30 -> 102.51 s (1.173x), 4096: 260.24 -> 218.36 s (1.192x), 5120: 479.31 -> 404.68 s (1.184x), 6144: 808.41 -> 684.66 s (1.181x), 7168: 1247.16 -> 1061.84 s (1.175x); OpenFold3 256: 0.90 -> 0.91 / 0.90 / 0.91 / 0.90 s (0.997 / 1.003 / 0.994 / 1.001x), 320: 1.39 -> 1.39 s (0.999x), 384: 1.45 -> 1.43 / 1.43 / 1.42 / 1.43 s (1.009 / 1.014 / 1.016 / 1.009x), 448: 2.21 -> 2.17 s (1.015x), 512: 2.29 -> 2.21 / 2.22 / 2.21 / 2.22 s (1.032 / 1.031 / 1.035 / 1.029x), 768: 4.57 -> 4.29 / 4.31 s (1.065 / 1.062x), 1024: 8.38 -> 7.68 / 7.67 / 7.69 / 7.69 / 7.71 s (1.090 / 1.091 / 1.090 / 1.089 / 1.087x), 1536: 21.02 -> 18.54 s (1.134x), 2048: 42.52 -> 36.82 / 36.68 / 36.77 / 36.93 / 36.90 s (1.155 / 1.159 / 1.157 / 1.151 / 1.152x), 3072: 121.61 -> 103.92 s (1.170x), 4096: 263.12 -> 222.40 s (1.183x), 5120: 482.59 -> 411.66 s (1.172x), 6144: 804.53 -> 684.39 s (1.176x), 7168: 1304.79 -> 1116.12 s (1.169x). Tile variants that fit the 227 KB of shared memory, per call over the kit's geometry (above 1 = slower): 4 pair rows per CTA, ring depth 3 (256: 1.029, 512: 1.025, 1024: 1.049, 2048: 1.053, 3072: 1.057); 3 rows, depth 3 (256: 1.010, 512: 0.997, 1024: 1.001, 2048: 0.997, 3072: 0.998); 2 rows, depth 2 (256: 1.108, 512: 1.522, 1024: 1.772, 2048: 1.854, 3072: 2.002). 4 rows with depth 4 and 3 rows with depth 5 do not fit. The row is first from 384 tokens, the kit's own bound for it on 9.0: per seed it gains nothing at 256-320 tokens (one AlphaFold 3 pass 1.3 % slower at 256), 1.0-1.5 % at 384-448 and 3 % at 512. cuda_80 serves below that and wherever cuda_sm90a refuses a call. The final package (row from 384 tokens) once more, seconds per seed: AlphaFold 3 256: 0.87, 320: 1.37, 384: 1.40, 448: 2.13; OpenFold3 256: 0.91, 320: 1.39, 384: 1.43, 448: 2.17.
