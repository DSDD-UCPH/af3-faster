# sm_80 build of the `cuda_80` triangle-attention library for compute capability 8.6 and 8.9 (two 2 x 128 CTAs per SM)

`libtriattn_sm80_xla.so` here is af3-faster's own build, not a file of the kit. It is the kit's sm_80 member of the triangle-attention kernel family (row `cuda_80`:
`mma.sync` / `ldmatrix` / `cp.async` multistage ring, head dim 16 / 32 / 64, bf16, forward) compiled as sm_80 code (which runs on 8.6 and 8.9) with two source patches
and one CTA geometry. Sources, their sha256 and the nvcc flags are in `libtriattn_sm80_xla.json`. The kit's own library (`bin/cuda/sm_80`) stays the one of compute
capability 8.0, where it was measured.

Reproduce it with `tools/build_triattn_variant.py --variant sm_80_2x128 --kernels <kit>/common/opt_core/opt_core/kernels` (nvcc >= 12.8, no GPU needed; call nvcc through a
neutral path so that no site path ends up in the binary; requires glibc >= 2.17). The patches are `tools/triattn_patches/p1_early_pack.py` and `p2_bf16_bias.py`; they edit
a copy of the kit's `triattn_sm80.cuh`, never the kit.

What differs from the kit's kernel (head dim 32, the pair stack):

* **Geometry.** 2 pair rows x 128 queries per CTA at every size (49,536 bytes of shared memory, so two CTAs run per SM). The kit uses 4 x 64 up to 1280 tokens and
  4 x 128 above.
* **Row sums by arithmetic** (`p1`). The kit gets the softmax denominators from an extra `mma.sync` against a column of ones; here they are added up in registers and the
  probabilities are packed to bf16 at the end of the exponentials' phase.
* **Pair bias as bf16** (`p2`). The bias is staged and streamed as bf16 in fragment order. With the model's bf16 bias this is exact; an fp32 bias is rounded to bf16 first.

The third change of the 12.0 build (the ring refill issued inside the second phase) gains nothing on these cards and is left out.

Measured, per call in ms, the Pallas row / the kit's library / this build:

| Card | 384 | 512 | 768 | 1024 | 1280 | 1536 | 2048 |
|---|---|---|---|---|---|---|---|
| RTX 4090 (8.9), ceiling 348 TFLOPS on 128 SMs | 0.239 / 0.295 / 0.229 | 0.503 / 0.589 / 0.426 | 1.561 / 1.708 / 1.307 | 4.066 / 4.063 / 3.187 | 8.145 / 7.764 / 6.304 | 14.05 / 10.62 / 10.63 | 32.78 / 24.83 / 24.96 |
| RTX 4070 Ti SUPER (8.9) | 0.51 / 0.66 / 0.47 | 1.09 / 1.36 / 0.96 | 3.61 / 4.23 / 3.12 | 8.40 / 9.63 / 7.22 | 16.5 / 18.4 / 14.0 | 28.4 / 26.6 / 23.9 | |
| RTX 3090 Ti (8.6), ceiling 174 TFLOPS on 84 SMs | 0.445 / 0.582 / 0.397 | 0.968 / 1.161 / 0.819 | 3.228 / 3.427 / 2.482 | 7.590 / 7.848 / 5.637 | 14.64 / 15.03 / 10.71 | 25.15 / 19.79 / 18.75 | 60.43 / 46.59 / 46.68 |

Per seed against the default with the kit's library (AlphaFold 3 weights, 3 seeds, run twice): RTX 4090 1.032x at 512 tokens, 1.060x at 768, 1.092x at 1024, 1.111x at
1280, equal at 1536; RTX 3090 Ti 1.026x at 512, 1.053x at 768, 1.086x at 1024, 1.109x at 1280, 1.018x at 1536; RTX 4070 SUPER 1.006x at 512, 1.015x at 768, 1.022x at
1024, 1.032x at 1280. Accuracy against a float64 reference equals the kit's library (max error 0.0103, RMS 0.0013). On 25 real inputs with 2 seeds on the RTX 4090 no
input is further from the default than its own seeds are from each other.

Loaded by `_sm80.py` on compute capability 8.6 and 8.9 (`ARCH_BY_CC`). Their entries in `gpu_profiles.json` use the row from 400 tokens.
