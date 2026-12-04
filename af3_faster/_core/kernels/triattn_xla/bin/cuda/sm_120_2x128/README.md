# sm_120 build of the `cuda_80` triangle-attention library for compute capability 12.0 (two 2 x 128 CTAs per SM)

`libtriattn_sm80_xla.so` here is af3-faster's own build, not a file of the kit. It is the kit's sm_80 member of the triangle-attention kernel family (row `cuda_80`:
`mma.sync` / `ldmatrix` / `cp.async` multistage ring, head dim 16 / 32 / 64, bf16, forward) compiled for compute capability 12.0 with three source patches and one CTA
geometry. Sources, their sha256 and the nvcc flags are in `libtriattn_sm80_xla.json`.

Reproduce it with `tools/build_triattn_variant.py --variant sm_120_2x128 --kernels <kit>/common/opt_core/opt_core/kernels` (nvcc >= 12.8, no GPU needed; call nvcc through a
neutral path so that no site path ends up in the binary; requires glibc >= 2.17). The patches are `tools/triattn_patches/p1_early_pack.py`, `p2_bf16_bias.py` and
`p3_refill_in_phase.py`; they edit a copy of the kit's `triattn_sm80.cuh`, never the kit.

What differs from the kit's kernel (head dim 32, the pair stack):

* **Geometry.** 2 pair rows x 128 queries per CTA at every size (49,536 bytes of shared memory, so two CTAs run per SM; 102,400 bytes per SM on this card). The kit uses
  4 x 64 up to 1280 tokens and 4 x 128 above; the earlier `sm_120` build 2 x 64 and 4 x 128.
* **Row sums by arithmetic** (`p1`). The kit gets the softmax denominators from an extra `mma.sync` against a column of ones; here they are added up in registers and the
  probabilities are packed to bf16 at the end of the exponentials' phase, so that exponentials and tensor instructions interleave.
* **Pair bias as bf16** (`p2`). The bias is staged and streamed as bf16 in fragment order. With the model's bf16 bias this is exact; an fp32 bias is rounded to bf16 first.
* **Ring refill inside the second phase** (`p3`, `-DTSI_AT=1`). The `cp.async` refill of the next key block is issued after the first tensor group of the phase instead of
  behind the per-half barrier, so the tensor pipe does not idle while the refill is set up.

Measured on an RTX 5090:

* Card ceiling for `mma.sync` m16n8k16 bf16 without memory traffic: 261 TFLOPS on 170 SMs, flat from 8 warps per SM.
* Per call against the row-shared Pallas core with the 128-wide query block: 0.197 against 0.211 ms at 384 tokens, 0.415 / 0.449 at 512, 1.268 / 1.487 at 768,
  2.886 / 3.319 at 1024, 9.76 / 11.90 at 1536, 23.06 / 27.05 at 2048.
* Per seed against the default without the row (3 seeds, run twice): AlphaFold 3 weights 1.01x at 512 tokens, 1.020x at 768, 1.033x at 1024, 1.042x at 1536, 1.052x at
  2048; OpenFold3 weights 1.02x at 768, 1.034x at 1024, 1.035x at 1536, 1.052x at 2048.
* Accuracy against a float64 reference equals the kit's kernel (max error 0.0099, RMS 0.0013). On 25 real inputs with 2 seeds no input is further from the default than
  its own seeds are from each other.

Loaded by `_sm80.py` on compute capability 12.0 only (`ARCH_BY_CC`); 12.1 (NVIDIA GB10) keeps `bin/cuda/sm_120`, where this build was not measured. The 12.0 entry of
`gpu_profiles.json` uses the row from 400 tokens.
