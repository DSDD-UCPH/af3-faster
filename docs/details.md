# Measurements, levers and settings

Everything behind the short [README](../README.md): timings per card, what each lever does, every setting, how the numbers were made.

## Measured per seed

Orig tree (`alphafold3 3.0.4`), AF3 weights, one synthetic input per token bucket, 5 diffusion samples, 3 seeds. The time is the last seed; the first one compiles. Seconds per seed:

| | 64 | 128 | 256 | 512 | 1024 |
|---|---|---|---|---|---|
| **RTX 5090** | | | | | |
| native (`--mode off`) | fails | 1.98 | 4.24 | 11.26 | 39.02 |
| kit levers only (`--no-extra`) | 1.04 | 1.34 | 2.62 | 6.39 | 23.68 |
| fast mode (default) | 0.45 | 0.64 | 1.29 | 3.60 | 13.98 |
| fast mode over native |  | 3.10x | 3.28x | 3.13x | 2.79x |
| fast mode over kit levers only | 2.33x | 2.10x | 2.03x | 1.77x | 1.69x |
| **RTX 4090** | | | | | |
| native (`--mode off`) | fails | 2.74 | 6.41 | 19.56 | 65.91 |
| kit levers only (`--no-extra`) | 1.31 | 1.78 | 3.25 | 8.86 | 33.12 |
| fast mode (default) | 0.46 | 0.68 | 1.44 | 4.58 | 18.07 |
| fast mode over native |  | 4.01x | 4.46x | 4.28x | 3.65x |
| fast mode over kit levers only | 2.84x | 2.61x | 2.26x | 1.94x | 1.83x |
| **RTX 5080** | | | | | |
| native (`--mode off`) | fails | 3.35 | 7.63 | 22.09 | 73.08 |
| kit levers only (`--no-extra`) | 1.52 | 2.15 | 4.28 | 12.01 | 43.79 |
| fast mode (default) | 0.57 | 1.01 | 2.17 | 6.48 | 26.30 |
| fast mode over native |  | 3.33x | 3.52x | 3.41x | 2.78x |
| fast mode over kit levers only | 2.67x | 2.14x | 1.97x | 1.85x | 1.67x |
| **RTX 4070 Ti SUPER** | | | | | |
| native (`--mode off`) | fails | 4.59 | 11.11 | 33.15 | 112.48 |
| kit levers only (`--no-extra`) | 1.80 | 2.69 | 5.64 | 15.09 | 55.70 |
| fast mode (default) | 0.63 | 1.18 | 2.79 | 8.80 | 35.04 |
| fast mode over native |  | 3.88x | 3.98x | 3.77x | 3.21x |
| fast mode over kit levers only | 2.85x | 2.28x | 2.02x | 1.71x | 1.59x |
| **RTX 4070 SUPER** | | | | | |
| native (`--mode off`) | not run | 6.56 | 14.42 | 43.69 | 147.85 |
| kit levers only (`--no-extra`) | 2.32 | 3.37 | 7.13 | 19.13 | 71.13 |
| fast mode (default) | 0.79 | 1.40 | 3.33 | 10.67 | 42.54 |
| fast mode over native |  | 4.67x | 4.34x | 4.10x | 3.48x |
| fast mode over kit levers only | 2.95x | 2.40x | 2.14x | 1.79x | 1.67x |
| **RTX 4070** | | | | | |
| native (`--mode off`) | not run | 6.76 | 16.17 | 46.39 | 157.09 |
| kit levers only (`--no-extra`) | 2.44 | 3.83 | 8.12 | 21.30 | 78.65 |
| fast mode (default) | 0.90 | 1.67 | 4.02 | 12.52 | 50.26 |
| fast mode over native |  | 4.05x | 4.03x | 3.71x | 3.13x |
| fast mode over kit levers only | 2.73x | 2.29x | 2.02x | 1.70x | 1.56x |
| **RTX 3090 Ti** | | | | | |
| native (`--mode off`) | fails | 4.73 | 10.31 | 26.91 | 133.78 |
| kit levers only (`--no-extra`), with this package's 8.6 tile rows | 1.97 | 2.92 | 5.35 | 12.55 | 44.52 |
| fast mode (default) | 0.70 | 1.20 | 2.69 | 7.66 | 28.51 |
| fast mode over native |  | 3.93x | 3.84x | 3.51x | 4.69x |
| fast mode over kit levers only | 2.83x | 2.43x | 1.99x | 1.64x | 1.56x |
| **NVIDIA GB10** | | | | | |
| native (`--mode off`) | fails | 11.66 | 28.11 | 77.13 | 249.46 |
| kit levers only (`--no-extra`), on the 12.0 tile table | 4.32 | 6.76 | 14.71 | 38.40 | 133.15 |
| fast mode (default) | 1.17 | 2.20 | 6.16 | 18.80 | 66.76 |
| fast mode over native |  | 5.30x | 4.56x | 4.10x | 3.74x |
| fast mode over kit levers only | 3.70x | 3.07x | 2.39x | 2.04x | 1.99x |

On the RTX 3090 Ti the kit levers alone, on the kit's safe tile rows, take 14.95 s at 512 and 61.48 s at 1024 tokens: the 8.6 tile rows of this package give 1.19x and 1.39x there (see [Tile tables per compute capability](#tile-tables-per-compute-capability)).

Native fails in the 64-token bucket on these cards: tokamax's triangle-multiplication kernel asks for more shared memory than they have (`Shared memory size limit exceeded: requested 110592, available: 101376`). Fast mode caps that kernel's tile (`extra/smem_fix.py`).

On 25 to 30 real inputs per card (128 tokens up to the card's largest bucket) fast mode is 1.51x to 2.01x faster than the kit levers alone, depending on the card; see [Output: within seed-to-seed spread](#output-within-seed-to-seed-spread).

### OpenFold3 weights, per seed

ColabFold tree (`alphafold3-colabfold 3.1.7`), OpenFold3 weights through the fullFold CLI, the same synthetic inputs, 5 diffusion samples, 3 seeds; the time is the last seed. Seconds per seed:

| | 64 | 128 | 256 | 512 | 1024 |
|---|---|---|---|---|---|
| **RTX 5090** | | | | | |
| native (`--mode off`) | 1.43 | 2.02 | 4.29 | 12.08 | 42.91 |
| kit levers only (`--no-extra`) | 1.12 | 1.41 | 2.91 | 7.58 | 28.13 |
| fast mode (default) | 0.47 | 0.66 | 1.34 | 3.69 | 14.19 |
| fast mode over native | 3.07x | 3.09x | 3.20x | 3.28x | 3.02x |
| fast mode over kit levers only | 2.40x | 2.16x | 2.17x | 2.06x | 1.98x |
| **RTX 4090** | | | | | |
| native (`--mode off`) | 2.03 | 2.81 | 6.43 | 22.00 | 75.51 |
| kit levers only (`--no-extra`) | 1.41 | 1.88 | 3.74 | 11.06 | 41.31 |
| fast mode (default) | 0.50 | 0.71 | 1.49 | 4.68 | 18.51 |
| fast mode over native | 4.05x | 3.98x | 4.33x | 4.70x | 4.08x |
| fast mode over kit levers only | 2.81x | 2.65x | 2.52x | 2.37x | 2.23x |
| **RTX 5080** | | | | | |
| native (`--mode off`) | 2.35 | 3.63 | 7.77 | 23.63 | 80.06 |
| kit levers only (`--no-extra`) | 1.70 | 2.27 | 4.80 | 14.13 | 51.69 |
| fast mode (default) | 0.62 | 1.04 | 2.25 | 6.65 | 26.45 |
| fast mode over native | 3.77x | 3.49x | 3.45x | 3.55x | 3.03x |
| fast mode over kit levers only | 2.73x | 2.18x | 2.13x | 2.12x | 1.95x |
| **RTX 4070 Ti SUPER** | | | | | |
| native (`--mode off`) | 3.06 | 4.93 | 11.19 | 35.43 | 122.96 |
| kit levers only (`--no-extra`) | 1.97 | 3.00 | 6.49 | 18.15 | 67.39 |
| fast mode (default) | 0.68 | 1.21 | 2.85 | 8.95 | 35.48 |
| fast mode over native | 4.53x | 4.07x | 3.92x | 3.96x | 3.47x |
| fast mode over kit levers only | 2.91x | 2.48x | 2.27x | 2.03x | 1.90x |
| **RTX 4070 SUPER** | | | | | |
| native (`--mode off`) | 3.76 | 6.28 | 14.72 | 46.77 | 160.54 |
| kit levers only (`--no-extra`) | 2.59 | 3.83 | 8.24 | 23.50 | 86.94 |
| fast mode (default) | 0.98 | 1.45 | 3.38 | 10.77 | 43.09 |
| fast mode over native | 3.83x | 4.33x | 4.36x | 4.34x | 3.73x |
| fast mode over kit levers only | 2.64x | 2.64x | 2.44x | 2.18x | 2.02x |
| **RTX 4070** | | | | | |
| native (`--mode off`) | 4.31 | 7.00 | 16.68 | 49.55 | 169.38 |
| kit levers only (`--no-extra`) | 2.69 | 4.32 | 9.18 | 25.57 | 94.00 |
| fast mode (default) | 1.08 | 1.72 | 4.10 | 12.65 | 50.57 |
| fast mode over native | 4.00x | 4.07x | 4.07x | 3.92x | 3.35x |
| fast mode over kit levers only | 2.50x | 2.51x | 2.24x | 2.02x | 1.86x |
| **RTX 3090 Ti** | | | | | |
| native (`--mode off`) | 3.23 | 5.01 | 10.53 | 29.23 | 139.75 |
| kit levers only (`--no-extra`) | 2.09 | 3.28 | 5.99 | 14.64 | 52.29 |
| fast mode (default) | 0.79 | 1.28 | 2.81 | 7.79 | 28.97 |
| fast mode over native | 4.11x | 3.92x | 3.75x | 3.75x | 4.82x |
| fast mode over kit levers only | 2.65x | 2.56x | 2.13x | 1.88x | 1.81x |
| **NVIDIA GB10** | | | | | |
| native (`--mode off`) | 7.55 | 12.51 | 30.02 | 85.44 | 280.02 |
| kit levers only (`--no-extra`), on the 12.0 tile table | 4.67 | 7.50 | 17.56 | 46.47 | 175.21 |
| fast mode (default) | 1.34 | 2.37 | 6.40 | 19.00 | 66.81 |
| fast mode over native | 5.63x | 5.28x | 4.69x | 4.50x | 4.19x |
| fast mode over kit levers only | 3.48x | 3.17x | 2.74x | 2.45x | 2.62x |

### Above 1024 tokens

One synthetic input of 1536 and of 2048 tokens, 3 seeds, mean of the two seeds after the compiling one. Seconds per seed; 2048 tokens does not fit in the 16 GB of the RTX 4070 Ti SUPER (out of memory on 2 GiB allocations, in fast mode) and was not run on the RTX 5080.

| | 1536 | 2048 |
|---|---|---|
| **RTX 5090** | | |
| kit levers only (`--no-extra`) | 58.81 | 109.54 |
| fast mode (default) | 34.88 | 69.91 |
| fast mode over kit levers only | 1.69x | 1.57x |
| **RTX 4090** | | |
| kit levers only (`--no-extra`) | 87.26 | 162.80 |
| fast mode (default) | 46.87 | 100.56 |
| fast mode over kit levers only | 1.86x | 1.62x |
| **RTX 5080** | | |
| kit levers only (`--no-extra`) | 109.08 |  |
| fast mode (default) | 65.03 |  |
| fast mode over kit levers only | 1.68x |  |
| **RTX 4070 Ti SUPER** | | |
| kit levers only (`--no-extra`) | 134.36 |  |
| fast mode (default) | 89.58 |  |
| fast mode over kit levers only | 1.50x |  |
| **RTX 3090 Ti** | | |
| kit levers only (`--no-extra`), with this package's 8.6 tile rows | 112.13 | 222.85 |
| fast mode (default) | 72.25 | 151.23 |
| fast mode over kit levers only | 1.55x | 1.47x |
| **NVIDIA GB10** | | |
| kit levers only (`--no-extra`), on the 12.0 tile table | 306.43 | 556.10 |
| fast mode (default) | 155.46 | 303.93 |
| fast mode over kit levers only | 1.97x | 1.83x |

On the RTX 3090 Ti the kit levers alone, on the kit's safe tile rows, take 163.32 s at 1536 and 347.73 s at 2048 tokens: the 8.6 tile rows give 1.47x and 1.56x there. The kit has no tile table for the GB10's compute capability (12.1) and refuses to run there; the 12.1 entry lends it the 12.0 table.

### 0.2 measurement at 1024 tokens (kit levers only, both trees)

Poly-alanine 1024 tokens with MSA, 4 seeds, 5 diffusion samples. Times are the average of **seed 2 and seed 3** (`Running model inference with seed N took …`). Seed 1 is omitted (compile). On orig fast, seed 2 can still include extra compile for hoist graphs; seed 3 is the first fully steady seed.

| Tree | Weights | GPU | Off | Fast | Speedup |
|------|---------|-----|-----|------|---------|
| colabfold native | AF3 | 4090 | 67.50s | 34.31s | 1.97× |
| colabfold native | AF3 | 5090 | 36.94s | 22.98s | 1.61× |
| colabfold native | OF3 | 4090 | 69.01s | 33.41s | 2.07× |
| colabfold native | OF3 | 5090 | 37.56s | 22.36s | 1.68× |
| orig | AF3 | 4090 | 78.37s | 47.89s | 1.64× |
| orig | AF3 | 5090 | 43.90s | 34.92s | 1.26× |

Orig fast includes pair-logit hoist. Pair-conditioning hoist (`DIFFUSION_HOIST`) is now also on for orig; the orig fast column above was measured before that extra hoist, so orig may improve further.

Most of the gain is the sampler (bf16 GEMMs, flash attention, atom attention) at small sizes and the pairformer kernels (triangle multiply + triangle attention) from 512 tokens up. Hoists are “don’t redo work” rather than a new algorithm.

## What each optimization does

Two output classes:

* **Same math** — same operations, often in a different order or once instead of many times. Structures should match native within ordinary GPU noise. Not always bitwise (XLA may fuse differently).
* **Tolerance** — same trained weights, different GPU arithmetic (bf16 tensor cores, flash attention, fused kernels). Coordinates can move a little. Not a different model.

### Measured per lever

Same runs as the table in [Measured per seed](#measured-per-seed). Each number is the speed-up that lever gives inside the kit's fast mode: seconds per seed with that one lever switched off, divided by seconds per seed with all kit levers on (extra levers off in both). Token buckets 64 / 128 / 256 / 512 / 1024.

| Lever | RTX 5090 | RTX 4090 |
|-------|----------|----------|
| SAMPLER_BF16 | 1.17 / 1.34 / 1.33 / 1.47 / 1.43x | 1.22 / 1.36 / 1.44 / 1.54 / 1.57x |
| DATTN | 1.03 / 1.05 / 1.10 / 1.15 / 1.25x | 1.03 / 1.05 / 1.11 / 1.23 / 1.36x |
| ATOM_ATTN | 1.02 / 1.06 / 1.11 / 1.13 / 1.08x | 1.04 / 1.08 / 1.19 / 1.18 / 1.11x |
| Triangle attention kernels (FlashPairformer triatt + TRIATT_XLA) | 0.99 / 1.01 / 1.05 / 1.11 / 1.09x | 0.99 / 1.01 / 1.06 / 1.12 / 1.11x |
| Triangle multiplication kernels (FlashPairformer trimul + TRIMUL_CD) | 0.99 / 1.01 / 1.02 / 1.06 / 1.09x | 1.00 / 1.01 / 1.02 / 1.12 / 1.13x |
| COND_SHARE | 1.01 / 1.07 / 1.09 / 1.04 / 1.02x | 1.01 / 1.02 / 1.04 / 1.03 / 1.04x |
| DIFFUSION_HOIST (with the hoists that need it) | 1.01 / 1.02 / 1.02 / 1.04 / 1.03x | 1.01 / 1.02 / 1.04 / 1.04 / 1.06x |
| ATOM_COND_HOIST | 1.00 / 1.02 / 1.02 / 1.02 / 1.01x | 1.00 / 1.01 / 1.02 / 1.02 / 1.02x |
| LNP | 0.99 / 1.00 / 1.00 / 1.01 / 1.00x | 0.99 / 1.00 / 1.01 / 1.02 / 1.03x |
| TTR | 0.99 / 1.00 / 1.00 / 0.99 / 1.00x | 0.99 / 1.00 / 0.99 / 0.99 / 1.00x |
| HOIST_LOGITS | 0.99 / 1.00 / 1.00 / 1.00 / 1.00x | 1.00 / 1.00 / 1.00 / 1.00 / 1.00x |

One input per bucket and one timed seed: differences of 1 % are within the run-to-run noise (two runs of the same program differed by up to 0.9 %). The levers are not additive (switching one off changes what the others work on). The same table for the extra levers is under [Extra levers](#extra-levers), and both tables for the RTX 5080, RTX 4070 Ti SUPER and RTX 3090 Ti are in [docs/levers_per_card.md](levers_per_card.md).

### 1. FlashPairformer (triangle multiply + triangle attention)

**From.** Anthropic.

**What.** The pairformer is the slow heart of the trunk: for every residue pair it updates a square table of size N×N. Native does that with large matrix multiplies and attention that materialise huge intermediate tensors. FlashPairformer replaces those two blocks with fused GPU kernels that keep the working set in fast memory.

**How much.** Nothing below 256 tokens; from 512 tokens 6-13 % for the triangle-multiplication kernels and 9-12 % for the triangle-attention kernels. It runs 48 trunk blocks per recycle, plus MSA, templates, and the confidence head, and its share keeps growing above 1024 tokens.

**Output.** Tolerance. Same weights; bf16 re-association. Not bitwise vs `--mode off`.

Default: `AF3_FLASHPAIRFORMER=both`. Off: `AF3_FLASHPAIRFORMER=off`.

### 2. TRIMUL_CD and TRIATT_XLA

**From.** Anthropic.

**What.** Same two pairformer sites, served through the kit’s kernel table so the fastest available row for this GPU/JAX/size is used (FlashPairformer’s own row, another Pallas row, or a fallback). If a row cannot run, the next one is used by name — the fold does not die.

**How much.** Overlaps FlashPairformer; they are how those kernels are actually dispatched. Measured together with it (the two "kernels" rows of the table).

**Output.** Tolerance, same class as FlashPairformer.

### 3. DATTN (diffusion / pairformer single attention)

**From.** Anthropic.

**What.** During structure sampling the model runs a 24-block transformer on tokens, 200 times, with a pair-bias attention. Native builds a full heads×N×N logit tensor. DATTN uses a flash (blockwise) attention kernel instead.

**How much.** 3 % at 64 tokens, growing with size to 25 % (RTX 5090) and 36 % (RTX 4090) at 1024. Also covers pairformer single attention.

**Output.** Tolerance. Flash softmax is not bitwise vs the stock einsum.

### 4. ATOM_ATTN

**From.** Anthropic.

**What.** Atoms attend in small windows (32 queries × 128 keys), 3 encoder + 3 decoder blocks, every denoising step. Native materialises those window logits; this uses a fused windowed kernel.

**How much.** 2-19 %, most at 256-512 tokens. Always on in the sampler; also the evoformer atom encoder.

**Output.** Tolerance. Padded empty windows write zeros instead of a mean of V (those rows are masked anyway).

### 5. SAMPLER_BF16

**From.** Anthropic.

**What.** Native AF3 keeps the sampler in float32. This keeps the residual stream in float32 (so sums stay stable) but runs the big GEMMs on bf16 tensor cores.

**How much.** The largest single lever at every size: 17-22 % at 64 tokens, 43-57 % at 1024 (24 token blocks + atom stacks × 200 steps × 5 samples).

**Output.** Tolerance. Not native `bfloat16='all'` (that would bf16 the residual too). Off: `--no-sampler-bf16`.

### 6. TTR (fused transitions)

**From.** Anthropic.

**What.** Pairformer “feed-forward” blocks are LayerNorm → SwiGLU → projection. TTR fuses that so the wide intermediate never hits GPU memory.

**How much.** Not measurable on the RTX 5090 and RTX 4090 at 64-1024 tokens (within 1 %). Acts on the pair stack (C=128); single-channel C=384 stays on tokamax (no fused row).

**Output.** Tolerance.

### 7. LNP (LayerNorm kernels)

**From.** Anthropic.

**What.** Standalone LayerNorms on pair / MSA / template planes go through a row-wise GPU kernel. Adaptive LayerNorms in the diffusion transformer stay native (different formula).

**How much.** 0-3 %, only from 512 tokens. Many calls, each cheaper than attention.

**Output.** Tolerance (f32 stats, different summation).

### 8. DIFFUSION_HOIST (pair conditioning, once per sample)

**From.** sokrypton on colabfold ≥3.1.7 (already in native; kit copy skipped). Anthropic kit copy on orig.

**What.** Each denoising step used to rebuild a token-pair conditioning table (LayerNorm, projection, two transitions on N×N×128) that does **not** depend on the noisy coordinates or the noise level. That is the same work ~200 times. Hoist builds it once and reuses it.

**How much.** 1-6 % on **orig** (native orig still rebuilt it every step), measured together with the hoists that need its once-per-sample step. On colabfold 3.1.7+ native already does this, so the kit copy is skipped (`native_pair_atom_cond`).

**Output.** Same math. Default **on** (`AF3_DIFFUSION_HOIST=1`), including orig.

### 9. ATOM_COND_HOIST (atom pair table, once per sample)

**From.** sokrypton on colabfold ≥3.1.7 (already in native; kit copy skipped). Anthropic kit copy on orig.

**What.** The atom encoder builds a pair table from the reference conformer and trunk embeddings — also independent of the noisy positions. Native orig rebuilds it every step. This computes it once, including the small pair-logit projections.

**How much.** 0-2 % on orig (memory: the stash grows with atoms). Colabfold native already caches this; kit copy skipped (`native_atom_cond`). Needs diffusion hoist’s once-per-sample step on orig.

**Output.** Same math. Default **on**.

### 10. HOIST_LOGITS (pair-logit projections, once per sample)

**From.** Anthropic.

**What.** After the pair tables exist, each transformer still did LayerNorm + Linear to make per-block attention biases, every step. Those projections are loop-invariant. This runs them once and indexes the result.

* AF3: atom encoder/decoder (the token transformer already shares one projection per super-block inside the step).
* OF3: also the 24 token-transformer blocks (per-block pair LayerNorm).

**How much.** Not measurable on AF3 weights at 64-1024 tokens (within 1 %). First seeds can look slower because the extra precompute graph compiles. Larger on OF3 (24 token blocks). **On by default for orig and colabfold.**

**Output.** Same math. Off: `--no-hoist-logits`.

### 11. COND_SHARE (one noise embedding for all samples in a step)

**From.** sokrypton on colabfold ≥3.1.7 (already in native; kit copy skipped). Anthropic kit copy on orig.

**What.** Five samples are drawn per seed. The noise schedule is the same for all five, but orig carried it inside the per-sample loop, so the noise embedding and AdaLN projections were computed five times. This computes them once per step and broadcasts.

**How much.** 1-9 % on orig (5× less of that work). Colabfold native already shares it; skipped (`native_sample_scan_share`).

**How.** The installed `diffusion_head.sample` is edited in place (five exact text edits of its own source, rebuilt on the module's live globals), so a tree's extra arguments, branches, `unroll` and custom sampler code stay. A sampler the edits do not fit, or one that is wrapped, decorated, a closure or bound from another module, is left as it is: the log prints `SKIP COND_SHARE reason=native_sample_unsupported:<cause>` and `af3-faster doctor` shows the same reason. That tree then runs without this lever's gain.

**Output.** Same math. Default **on**.

## Defaults on orig vs colabfold

| Lever | From | Fast default | Colabfold native | Orig |
|-------|------|--------------|------------------|------|
| FlashPairformer, DATTN, ATOM_ATTN, SAMPLER_BF16, TTR, TRIMUL_CD, TRIATT_XLA, LNP | Anthropic | on | kit | kit |
| HOIST_LOGITS | Anthropic | on | kit | kit |
| DIFFUSION_HOIST | sokrypton (colabfold); Anthropic (orig) | on | skip (native already) | kit |
| ATOM_COND_HOIST | sokrypton (colabfold); Anthropic (orig) | on | skip (native already) | kit |
| COND_SHARE | sokrypton (colabfold); Anthropic (orig) | on | skip (native already) | kit |

## Extra levers

On top of the kit levers above, fast mode installs a second set, `af3_faster.extra` (the former `af3x` package). They are same-math rewrites of fast mode: the same operations, done once instead of many times or in fewer passes over memory.

Each number is the speed-up of that one lever on top of the kit levers: seconds per seed with the kit levers only, divided by seconds per seed with the lever added (same runs as [Measured per seed](#measured-per-seed)). Token buckets 64 / 128 / 256 / 512 / 1024.

| Lever | What it does | RTX 5090 | RTX 4090 | Default |
|-------|--------------|----------|----------|---------|
| `diffusion_unroll` | Unrolls the diffusion head's layer stacks, so the per-block weight and bias slices are no longer copied at each of the 200 steps. | 1.50 / 1.36 / 1.19 / 1.10 / 1.05x | 1.81 / 1.57 / 1.29 / 1.13 / 1.06x | on |
| `pairfuse` | Triangle attention without the transposes; the residual adds of triangle multiply, triangle attention and the pair transition move into the kernels' epilogues. | 1.01 / 1.00 / 1.01 / 1.10 / 1.14x | 1.00 / 1.00 / 1.05 / 1.11 / 1.12x | on |
| launch settings | Tile size, warps and pipeline stages of the triangle-multiplication prologue and of the pair-transition kernel. The default values leave the output unchanged. Measured on top of `pairfuse`. | 1.00 / 1.01 / 1.01 / 1.04 / 1.05x | 1.00 / 1.00 / 0.99 / 1.00 / 0.99x (the 8.9 table serves another triangle-multiplication row) | on |
| `atom_keys` | The key side of the atom transformers (adaptive LayerNorm, key and value projections) once per atom instead of once per window slot, then gathered into the 32 x 128 windows: a quarter of the rows. Includes `atom_adaln_hoist`. Numbers: orig tree; the ColabFold tree has its own port ([OpenFold3 on the ColabFold tree](#openfold3-on-the-colabfold-tree)). | 1.06 / 1.07 / 1.08 / 1.05 / 1.02x | 1.05 / 1.07 / 1.11 / 1.07 / 1.03x | on |
| `atom_adaln_hoist` | The atom transformers' conditioning projections once per sample instead of at each denoising step. Orig tree; on the ColabFold tree `atom_keys` does this itself. | 1.03 / 1.02 / 1.02 / 1.00 / 1.00x | 1.02 / 1.01 / 1.01 / 1.00 / 0.99x | inside `atom_keys` |
| `template_dedup` | Embeds identical (for example all-dummy) template slots once. | 1.01 / 1.01 / 1.01 / 1.02 / 1.03x | 1.01 / 1.00 / 1.01 / 1.03 / 1.05x | on |
| `of3_logits_hoist` | ColabFold 3.1.7: lets the kit's `HOIST_LOGITS` run there, with its precompute in a private RNG sequence so the sampler's noise is unchanged. | OpenFold3 weights only; not part of these runs | | on |
| `token_logits_hoist` | AF3 layout: the token transformer's pair logits once per sample instead of per step. In the fully unrolled step XLA already shares the projection between the four steps of a loop iteration, but leaves it inside the loop (50 times per seed). Measured on top of the levers below (`dit_gemm` included). | 1.00 / 1.00 / 1.01 / 1.01 / 1.01x | 1.00 / 1.00 / 1.01 / 1.02 / 1.02x | off (below 2 % per seed on every card) |
| `dit_rowshared` | The diffusion transformer's attention (16 heads, head dim 48, the pair bias shared by the 5 samples) on the row-shared kernel of the triangle attention, with the bias kept in float32. Not bit-identical to the tokamax kernel it replaces. | - / - / - / 1.00 / 1.01x (1.02x at 1536 and 2048 tokens) | - / - / - / 1.00 / 1.01x (1.05-1.08x at 1152-2048 tokens) | on from 1024 tokens on compute capability 8.0, from 512 on 8.6, from 1024 on 8.9, from 640 on 9.0, from 256 on 10.0, from 1280 on 12.0, from 640 on 12.1; off elsewhere (see below) |
| `dit_cond_merge` | The 48 conditioning projections of a denoising step (two adaptive LayerNorms in each of the 24 diffusion-transformer blocks) as one GEMM against a matrix built once per sample: 94 fewer kernels per step. Measured on top of the levers above on the orig tree; on the ColabFold tree it serves OpenFold3's step where `dit_flat` does not. | 1.10 / 1.06 / 1.03 / 1.01 / 1.00x | 1.10 / 1.06 / 1.02 / 1.00 / 0.99x | on up to 512 tokens |
| `dit_gemm` | The diffusion transformer's q/k/v/gate projection and its two output projections on a Pallas GEMM instead of cuBLAS, and tokamax's SwiGLU on a tile chosen for the rows it really runs; tiles per product, row count and SM count from `gpu_profiles.json`. Measured on top of `dit_cond_merge` on the orig tree; on the ColabFold tree `dit_flat` runs its products with the same tiles. | 1.11 / 1.12 / 1.18 / 1.03 / 1.02x | 1.06 / 1.11 / 1.08 / 1.05 / 1.02x | on where the capability has a tile table (see below) |
| `msa_rows` | The MSA module on the rows the alignment has instead of 1024 rows of mostly padding: the padded MSA features are cropped to 64 or 512 rows. An alignment deeper than 512 rows runs the program it ran before. Measured on top of the levers above and `token_logits_hoist`, with the 33-row alignment of the synthetic inputs, on the orig tree; on the ColabFold tree it acts for AlphaFold 3 and OpenFold3 weights. | 1.01 / 1.02 / 1.03 / 1.03 / 1.03x | 1.01 / 1.03 / 1.03 / 1.03 / 1.02x | on (no effect on alignments deeper than 512 rows) |
| `atom_rows` | The flat atom list of the atom transformers sized to the input's atoms (9, 12 or 18 per token) instead of 24 per token: a protein has about 8, so two thirds of the rows were padding. Measured on top of `msa_rows` on the orig tree; on the ColabFold tree it acts for AlphaFold 3 and OpenFold3 weights. | 1.06 / 1.08 / 1.09 / 1.08 / 1.05x | 1.08 / 1.13 / 1.14 / 1.10 / 1.06x | on |
| `atom_keys` window mode | The atom attention reads each subset's 128 keys, a run of consecutive atoms, in place from the per-atom keys and values instead of from a gathered copy. Bit-identical to `atom_keys` without it. Measured on top of `atom_rows`. | 1.01 / 1.01 / 1.01 / 1.01 / 1.01x | 1.01 / 1.01 / 1.01 / 1.02 / 1.01x | on for compute capability 8.6 and 8.9 (`ATOM_KEYS=window`) |
| `dit_flat` | The diffusion token transformer's step over operands prepared once per sample: each block's weights as the kernels take them, each block's pair logits as an array of its own, the conditioning projections of all 24 blocks as two products per step. With the stacks unrolled XLA shared that work between the four steps of a loop iteration but left it in the loop, 50 times per seed. Both trees (see [below](#step-invariant-work-in-the-sampler-dit_flat)). Measured on top of every lever above. | 1.06 / 1.05 / 1.03 / 1.03 / 1.02x | 1.13 / 1.09 / 1.06 / 1.03 / 1.03x | on |
| **defaults together** | | 2.23 / 2.06 / 1.85 / 1.70 / 1.57x | 2.85 / 2.61 / 2.20 / 1.79 / 1.59x | |

The other cards follow the same pattern ([docs/levers_per_card.md](levers_per_card.md)): defaults together 2.65 / 2.11 / 1.79 / 1.73 / 1.53x on the RTX 5080, 2.84 / 2.21 / 1.98 / 1.63 / 1.49x on the RTX 4070 Ti SUPER, 2.76 / 2.32 / 1.92 / 1.52 / 1.39x on the RTX 3090 Ti and 3.85 / 3.20 / 2.28 / 2.03 / 1.95x on the NVIDIA GB10.

The unroll counts most at small sizes, where the copies it removes are a large part of a denoising step. `pairfuse` and the launch settings act on the trunk and count from 512 tokens up. The launch settings only show on compute capability 12.0 (1.02-1.05x at 512 and 1024 tokens on the RTX 5090) and 12.1 (1.06x and 1.10x on the GB10); on 8.9 and 8.6 they are neutral (0.99-1.00x). The 12.0 and 12.1 entries add a 128-wide query block for the row-shared attention core (`LAUNCH_ROWATTN`), measured after these tables: no change up to 384 tokens, 1.02-1.03x at 640-896, 1.00-1.01x at 512 and 1024 and 1.03-1.05x at 1536 and 2048 on the RTX 5090 and RTX 5080, with bit-identical output. On the RTX 4090 it is within 1 % either way, so it is not a default for every card. A lever that gave no measurable gain is left out of the defaults, so that fast mode stays as close to the kit as the speed allows; `--extra=` still installs it.

`dit_rowshared` is on from 1024 tokens on compute capability 8.0, from 512 on 8.6, from 1024 on 8.9, from 640 on 9.0, from 256 on 10.0, from 1280 on 12.0, from 640 on 12.1 (NVIDIA GB10), and off elsewhere. The kit serves the diffusion attention with tokamax's flash attention at one tile (64 x 64) on every card; every one of the 5 samples reads the whole pair bias again, and the bias is float32 (1 GB at 4096 tokens), so the kernel is bandwidth-bound. The lever's kernel is 1.1x (1024 tokens), 2.0x (2048) and 2.7x (4096) faster per call on the GB10, but the attention is only about 6 % of a seed at 4096 tokens on the GB10 (less on the faster cards and at smaller sizes), so the gain per seed is small: 1.00-1.02x on the RTX 5090 (512 to 2048 tokens), 1.02-1.03x on the RTX 5080 and 1.03-1.04x on the RTX 4070 Ti SUPER (1024 and 1536 tokens), 4 seeds each. At 4096 tokens on the GB10 the diffusion attention falls from 158 s to 41 s per seed in the kernel profile (4 % of a seed) and the three seeds take 1.03x less time on average (2692 to 2612 s), which is inside the card's 4 % spread between identical runs. It changes the output (another summation order in the attention). Measured again per seed from 1280 tokens (off / on run twice, 3 seeds, AlphaFold 3 weights): 1.077x / 1.071x / 1.054x at 1280 / 1536 / 2048 tokens on the RTX 4090, 1.030x and 1.037x at 1280 and 1536 on the RTX 4070 Ti SUPER, 1.040x at 1280 on the RTX 4070 SUPER, 1.030x on the RTX 4070, and 1.026x / 1.024x / 1.019x on the RTX 3090 Ti. On four real inputs of 1292-2010 tokens (RTX 3090 Ti and RTX 4090) the mean CA deviation is 0.02-0.73 A against 0.33-39 A between seeds, none above its seed spread. Below 1280 tokens (off / on run twice, 3 seeds):

| Card | 512 | 768 | 1024 | 1152 |
|---|---|---|---|---|
| RTX 3090 Ti (8.6) | 1.012x | 1.021x | 1.021x | 1.021x |
| RTX 4090 (8.9) | 1.00x | 1.007x | 1.013x | 1.050x |
| RTX 4070 Ti SUPER (8.9) | 1.013x | 1.014x | 1.033x | 1.035x |
| RTX 4070 SUPER (8.9) | 1.016x | 1.016x | 1.042x | 1.041x |
| RTX 4070 (8.9) | 1.009x | 1.031x | 1.030x | 1.029x |
| RTX 5090 (12.0) | 1.00x | 1.00x | 1.007x | 1.011x |

Between those sizes on the RTX 3090 Ti: 1.022x at 832, 1.019x at 896 and 1.026x at 960 tokens. At each card's largest bucket: 1.033x at 1664 on the RTX 4070 Ti SUPER, 1.038x at 1408 on the RTX 4070 SUPER and 1.033x at 1408 on the RTX 4070.

It is never slower, and by the 2 % rule the 8.6 entry switches it on from 512 tokens (`DIT_MIN_TOKENS=512`: 1.02x at 512 and 1.04x at 640 tokens on an RTX A6000, 1.012x at 512 and 1.02x from 768 on the RTX 3090 Ti), the 8.9 entry from 1024, the 9.0 entry from 640 (1.02-1.03x at 640-896 tokens on an H100 and a GH200, 1.005x at 512) and 12.0 stays at 1280. On five real inputs of 732-1210 tokens (2 seeds) it gives 1.02x on each on the RTX 3090 Ti and 1.01-1.04x on the RTX 4090, with a mean CA deviation of 0.04-1.95 A against 3.4-43 A between seeds and no input above its seed spread. On the GB10 the diffusion attention is a larger part of a seed (about 10 % at 1024-2048 tokens) and the gain was measured again per seed, off / on twice with 3 seeds: 1.04x at 640 tokens, 1.06x at 704, 1.06-1.075x at 768-3072, against 1.00x at 256 and 0.92-0.98x on real inputs of 128-192 tokens. So the 12.1 entry switches it on with `DIT_MIN_TOKENS=640`; below that size the kit's kernel serves. On 25 real inputs no input moved by more than its seed-to-seed spread. The diffusion head is vectorised over the samples with `jax.vmap`, which a Pallas call turns into the slowest launch dimension and so re-reads the bias once per sample; the lever therefore carries its own batching rule that folds the sample axis into the kernel's rows (`dit_rowshared={served,vmapped}` in the run log shows it engaged).

### Small inputs: kernel launches and the diffusion transformer's products

Up to about 512 tokens the diffusion sampler is 65-85 % of a seed, and it is not limited by arithmetic. A kernel profile at 64 tokens
(RTX 5080, one seed, 0.78 s) shows two things:

* **Launches.** A denoising step is 420-580 kernels and three quarters of them take less than 10 us; 200 steps of them are about a
  third of the seed. `dit_cond_merge` removes 94 per step: every block computes `LayerNorm(conditioning) -> Linear` twice for its
  two adaptive LayerNorms, all 48 from the same [tokens, 384] tensor, and one [384, 73 728] matrix with each block's LayerNorm gain
  folded into its rows gives the same 48 results in one product. The matrix is built once per sample.
* **Small products.** The three plain GEMMs of a block go to cuBLAS, which runs them at 32-63 TFLOPS at 64 tokens (320 rows) and
  still at 40-73 TFLOPS for the [768, 768] product at 512-1024 tokens, next to 75-200 TFLOPS for the SwiGLU kernel of the same block.
  The SwiGLU has its own problem: tokamax picks its tile from the rows of the call it is handed, and under the sampler's `jax.vmap`
  that is one sample, so at 64 tokens it takes the tile for 64 rows where the kernel runs 320. `dit_gemm` runs the three products on
  a Pallas GEMM (bf16 operands, float32 accumulation, one rounding: the result equals cuBLAS's bit for bit in most calls) and gives
  the SwiGLU a tile for the rows it really runs, with a batching rule that folds the samples into the rows.

Per call, the tile from the table against what ran before (cuBLAS; for the SwiGLU tokamax's own choice), microseconds:

| | 64 tokens | 256 tokens | 1024 tokens |
|---|---|---|---|
| **RTX 5090** q/k/v/gate | 22.1 -> 14.0 | 77.0 -> 31.5 | 142.3 -> 120.1 |
| attention output | 10.2 -> 7.2 | 22.0 -> 14.7 | 82.1 -> 36.6 |
| transition output | 17.6 -> 11.1 | 31.5 -> 26.3 | 92.5 -> 70.4 |
| SwiGLU | 16.6 -> 15.5 | 40.4 -> 35.2 | 126.6 -> 117.2 |
| **RTX 4090** q/k/v/gate | 15.3 -> 14.1 | 36.1 -> 32.2 | 148.9 -> 112.6 |
| attention output | 13.4 -> 9.6 | 17.6 -> 14.0 | 45.5 -> 39.0 |
| transition output | 15.8 -> 12.2 | 26.7 -> 24.0 | 121.2 -> 83.5 |
| SwiGLU | 19.2 -> 15.0 | 60.4 -> 34.2 | 138.5 -> 111.3 |

The fastest tile depends on the product, the row count and how many tiles the card runs at once, so the tiles are data:
`compute_capability.<cc>.dit_gemm.by_cores.<SM count>` holds `[max rows, "bm,bn,bk,warps,stages"]` entries per product, from
`tools/sweep_dit_gemm.py` on a card and `tools/make_dit_gemm_table.py`; a card takes the table of the nearest SM count of its
capability, a row count without an entry runs what it ran before, and a capability without a table does not get the lever.
`dit_cond_merge` is hardware-independent and on for every card up to 512 tokens (`COND_MERGE_MAX_TOKENS`); above that it gives
nothing (1.00x at 768 and 1024 tokens), because the launches it removes no longer count.

Both levers hook the orig tree's diffusion hoist, and on the ColabFold tree that tree's own seam. Where `dit_flat` serves the step
(next sections) it runs `dit_gemm`'s products with these tiles and makes the conditioning projections itself, so `dit_cond_merge` is
what serves a step `dit_flat` steps aside from.

`pairfuse` rounds the pair representation to bf16 after every update, as the model defines the residual. On compute capability 8.6 and 8.9, XLA compiles the stock chain of residual adds without the intermediate rounding, so there `pairfuse` is not bit-identical to the kit levers alone. `AF3_FASTER_PAIRFUSE_MODE=stream` carries the same unrounded sum through the kernels and is bit-identical on those cards, but 3-8 % slower per seed (256 to 1024 tokens; RTX 4090, RTX 4070 Ti SUPER, RTX 3090 Ti). The mode is picked by compiling a three-element bf16 add chain on the device, not by card name.

### Padding that was computed: atom rows and MSA rows

A kernel profile of one 512-token seed on the RTX 5090, with every kernel attributed to the operation it comes from (4.36 s
of kernels, the card 99.4 % busy), puts 54 % of the seed in the trunk, 44 % in the diffusion sampler and 2 % in the confidence head.
The pair stack has no slack short of new kernels: a pairformer block is 3.6 ms in 11 kernels, each at 55-80 % of the 236 TFLOPS that
cuBLAS reaches in bf16 on that card at its best, or at the card's memory bandwidth. What the profile did show is work on padding:

* **Atom rows** (`atom_rows`, a default). The atom transformers of the sampler work on a flat list of atoms. AlphaFold 3 pads it to 24
  atoms per token, which fits nucleic acids; a protein has about 8 heavy atoms per residue, so two thirds of the list is padding (512
  tokens: 12 288 slots for 4 171 atoms). The attention kernel skips subsets without an atom; the LayerNorms, projections, SwiGLU, gathers
  and residual additions run over every slot. The lever gives the list the smallest of 9, 12 or 18 atoms per token (`ATOM_ROWS`) that
  holds the input's atoms, else the stock 24. AlphaFold 3 shifts each key window so that it ends at the last real atom, so no window
  reaches into the padding and the atoms that are there go through the same computation; not bit-identical, because the products run on
  fewer rows and may be served by another GEMM kernel. In the profile of the same seed with the new defaults (3.93 s of kernels) the
  atom transformers are 0.19 s instead of 0.46 s.
* **MSA rows** (`msa_rows`, a default). The MSA features are padded to 16 384 rows and the model takes 1024 of them after a shuffle that
  puts the real rows first, so the MSA module (outer product mean, pair-weighted averaging, transition; four blocks per recycle) runs
  1024 rows whatever the alignment's depth. The rows are processed independently or summed with their mask, and the shuffle draws its
  random numbers per row, so cropping to the rows that exist leaves the computation as it was. Buckets of 64 and 512 rows (`MSA_ROWS`);
  an alignment deeper than 512 rows runs the program it ran before. Bit-identical on the RTX 5090 at every size measured; on 8.6 and
  8.9 cards not at every size.
* **Key windows read in place** (`ATOM_KEYS=window`, the plan of the 8.6 and 8.9 entries). The 128 keys of a query subset are
  consecutive atoms of the flat list. `proj` copied every window of the projected keys and values into its own array for each block and
  step; the attention kernel now loads the rows from the per-atom array itself (`extra/atom_window.py`), and an empty key slot reads the
  one row the stock gather reads for it. Bit-identical to `proj`. It reaches 2 % per seed in both repeats on the RTX 3090 Ti, RTX 4070
  SUPER and RTX 4070 and stays at 0.5-1.2 % on compute capability 12.0, where `proj` remains the plan. If an input's windows were ever
  not runs of consecutive atoms, the lever makes the atom logits NaN instead of reading other rows.
* **Pair logits of the sampler** (`token_logits_hoist`, not a default). In the fully unrolled step XLA shares the token transformer's
  pair-logit projection between the four steps of a loop iteration but leaves it inside the loop: 50 times per seed instead of once. The
  lever computes it before the loop. At most 1.7 % per seed, on no card 2 % in both repeats, so it stays opt-in. It is skipped above
  1708 tokens under the fully unrolled step: there the 24 blocks' logits would be copied out of one array at constant byte offsets of
  2^32 and more, the kernel ptxas 12.8-13.0 miscompiles (see [ptxas builds](#the-cuda-triangle-attention-row-on-89-and-ptxas-builds));
  on the RTX 5090 at 2048 tokens ptxas crashed on it and the model did not compile.

Speed-up per seed of each one on top of the one before (3 seeds, the chain run twice), and of the new defaults over the previous ones
(another run, also twice). Token buckets 64 / 128 / 256 / 512 / 1024; the synthetic inputs have a 33-row alignment and 8.2-8.6 atoms
per token:

| Card | `token_logits_hoist` | + `msa_rows` | + `atom_rows` | + key window | new defaults over the previous |
|---|---|---|---|---|---|
| RTX 5090 (12.0) | 1.00 / 1.00 / 1.01 / 1.01 / 1.01x | 1.01 / 1.02 / 1.03 / 1.03 / 1.03x | 1.06 / 1.08 / 1.09 / 1.08 / 1.05x | 1.01 / 1.01 / 1.01 / 1.01 / 1.01x (not a default) | **1.07 / 1.11 / 1.11 / 1.12 / 1.08x** |
| RTX 5090 (repeat) (12.0) | 1.00 / 1.00 / 1.00 / 1.01 / 1.01x | 1.01 / 1.02 / 1.03 / 1.04 / 1.03x | 1.05 / 1.08 / 1.08 / 1.08 / 1.05x | 1.01 / 1.01 / 1.01 / 1.01 / 1.01x (not a default) | **1.07 / 1.11 / 1.11 / 1.12 / 1.08x** |
| RTX 5080 (12.0) | 1.00 / 1.01 / 1.00 / 1.01 / 1.01x | 1.02 / 1.02 / 1.03 / 1.04 / 1.04x | 1.07 / 1.09 / 1.11 / 1.09 / 1.06x | 1.01 / 1.01 / 1.01 / 1.01 / 1.01x (not a default) | **1.09 / 1.11 / 1.15 / 1.13 / 1.09x** |
| RTX 4090 (8.9) | 1.00 / 1.00 / 1.01 / 1.02 / 1.02x | 1.01 / 1.03 / 1.03 / 1.03 / 1.02x | 1.08 / 1.13 / 1.14 / 1.10 / 1.06x | 1.01 / 1.01 / 1.01 / 1.02 / 1.01x | **1.10 / 1.17 / 1.18 / 1.16 / 1.10x** |
| RTX 4070 Ti SUPER (8.9) | 1.00 / 1.00 / 1.00 / 1.01 / 1.01x | 1.03 / 1.02 / 1.04 / 1.04 / 1.04x | 1.08 / 1.15 / 1.15 / 1.10 / 1.05x | 1.01 / 1.00 / 1.01 / 1.02 / 1.01x | **1.12 / 1.19 / 1.21 / 1.17 / 1.10x** |
| RTX 4070 SUPER (8.9) | 1.00 / 0.99 / 1.00 / 1.01 / 1.01x | 1.02 / 1.02 / 1.04 / 1.04 / 1.03x | 1.09 / 1.14 / 1.18 / 1.11 / 1.07x | 1.00 / 1.01 / 1.01 / 1.03 / 1.01x | **1.11 / 1.17 / 1.23 / 1.18 / 1.11x** |
| RTX 4070 (8.9) | 1.00 / 0.99 / 1.01 / 1.01 / 1.01x | 1.02 / 1.03 / 1.03 / 1.04 / 1.03x | 1.10 / 1.17 / 1.15 / 1.10 / 1.05x | 1.01 / 1.01 / 1.02 / 1.02 / 1.01x | **1.13 / 1.20 / 1.21 / 1.17 / 1.10x** |
| RTX 3090 Ti (8.6) | 1.00 / 1.01 / 1.00 / 1.01 / 1.00x | 1.03 / 1.03 / 1.03 / 1.03 / 1.03x | 1.11 / 1.13 / 1.13 / 1.09 / 1.05x | 1.02 / 1.02 / 1.02 / 1.01 / 1.01x | **1.17 / 1.19 / 1.19 / 1.13 / 1.10x** |
| NVIDIA GB10 (12.1) | - / 1.09 / - / 1.02 / -x | - / 1.03 / - / 1.02 / -x | - / 1.28 / - / 1.17 / -x | - / 1.04 / - / 1.03 / -x (not a default) | **1.32 / 1.37 / 1.22 / 1.21 / 1.10x** |


On the real inputs (9 cards: RTX 5090, RTX 5090 (repeat), RTX 5080, RTX 4090, RTX 4070 Ti SUPER, RTX 4070 SUPER, RTX 4070, RTX 3090 Ti, NVIDIA GB10; 25 to 30 inputs of 128 tokens up to the card's largest bucket, all with alignments deeper than 512 rows, so `msa_rows` does nothing there) the new defaults are 1.06x to 1.14x per seed over the previous ones across each card's whole set. The output moves far less than between two seeds: on the inputs with a mean pLDDT of 80 or more the median CA deviation is 0.00-0.03 A against 0.50-0.56 A between seeds, the largest 0.16 A, and the inputs above their seed-to-seed spread (whole chain / confident residues) are 0 / 0. The table in [Output: within seed-to-seed spread](#output-within-seed-to-seed-spread) is against the kit levers.

Each (token bucket, atom bucket, MSA bucket) combination is its own compiled program. A campaign of similar inputs compiles one; a mixed
set (proteins next to nucleic-acid complexes, single sequences next to deep alignments) compiles up to a handful per token bucket, which
is why there are three atom buckets and two MSA buckets and not more. `AF3_FASTER_ATOM_ROWS=off` and `AF3_FASTER_MSA_ROWS=off` keep the
stock padding. Both levers act during featurisation; a process that featurises for the model has to apply them too, which fullFold's
look-ahead featurisation children do (see [fullFold](#fullfold)). On the ColabFold tree they act for AlphaFold 3, OpenFold3 and
OpenBind 0 weights only: that tree's other model families build their features in their own ways, and the levers wait for the model's name before they
touch a feature (`AF3_FASTER_FEATURE_MODELS` names other models for a trial).

Looked at in the same profile and left, by the 2 % rule: fused kernels for the atom blocks (transition with its LayerNorm, gate and
residual as one kernel: 0.0 % at 128 tokens, 0.6 % at 512 on the RTX 5090); LayerNorm and pair-logit projection of the single
attention as one kernel (0.4 %). The weight and logit slices that still ran once per loop iteration looked like 1 % at 512 tokens in
that profile; the step rewritten with one array per block, which they needed, is `dit_flat` (next section), and it gives more than
that. Token counts between multiples of 64 were a separate matter, because the fused kernels needed their tiles to divide the token
count; three settings lift that ([next section](#token-buckets-between-multiples-of-64)).

### Token buckets between multiples of 64

A fold runs at its token bucket, not at its token count. fullFold's fast mode pads every input to the next multiple of 64, because the
kit's fused pair kernels work on 64-wide tiles, and that step is coarse where campaigns live: a 329-token complex runs as 384 tokens,
17 % more tokens through operations that grow with the square and the cube of the count. A bucket in between did not pay, because at a
token count that 64 does not divide three kernels stepped aside: the fused triangle attention gave its block back to the stock module,
`dit_gemm` halved its row tile to 32 rows or left the product to cuBLAS, and `dit_rowshared` sent the size to the kit's kernel. The
in-between bucket was then slower than the next multiple of 64 (RTX 5090, 329 tokens: 2.44 s per seed at 384 tokens, 2.67 s at 352).

Three settings let these kernels work on a short last tile instead:

* `PAIR_RAGGED=1`: the prologue and the epilogue of the fused triangle attention take their 64-pixel tiles across the rows of the pair
  tensor, so that only the last tile of the grid is short, and mask it (`extra/triattn_flat.py`: the kit's kernel bodies on the tiling
  of its triangle-multiplication row). The attention core between them is the provider's row, as at every other size. The same
  setting covers the fused triangle multiplication where it is the `fpf_trimul` row with 32-wide tiles (compute capability 8.9): at a
  size those tiles do not divide, the kit's block zero-pads the pair activation for the call, slices the result back and leaves the
  residual to a separate pass; `extra/trimul_flat.py` runs the kit's two kernel bodies on tiles of the flat pixel index there, the
  residual folded in (RTX 4090, 1068 tokens in a 1072-token bucket: 24.8 s per seed padded, 23.3 s on the flat tiles, 22.9 s in the
  1088-token bucket). On 12.0 the triangle multiplication is the `cd_trimul` row, whose tiles are flat already.
* `DITGEMM_RAGGED=1`: the products of `dit_gemm` keep their 64-row tile where 64 does not divide the rows, and the last row tile is
  masked. A tile table that lists `"rows": "keep"` (8.9, the 128-SM table; 8.6, the 84-SM table) goes one step further: its row tiles are not halved at
  all, so a 128-row tile serves 1120 rows (224 tokens at 5 samples) with a masked last tile where a halved 64-row tile served them
  before. This also holds at a multiple of 64 tokens that 128 rows do not divide (192, 320, 448 tokens at 5 samples). RTX 4090:
  1.02-1.06x per seed from 192 to 480 tokens, the same output. RTX 3090 Ti: 1.01-1.03x.
* `DITATTN_RAGGED=1`: `dit_rowshared` serves a token count its query or key block does not divide, with the short last block masked,
  as the same kernel does for the triangle attention. It matters from the token count on at which that kernel serves the diffusion
  attention (`DIT_MIN_TOKENS`: 1280 on 12.0, 1024 on 8.9, 512 on 8.6, 640 on 12.1).

At a multiple of 64 none of them changes anything: a control input of 192 tokens on all four cards below, and one of 1216 tokens on all
but the RTX 4070 SUPER, gives the same output bit for bit and the same time with the settings on and off. The 12.0, 8.9 and 8.6 entries switch all three on. The 12.1 entry
switches `PAIR_RAGGED` and `DITATTN_RAGGED` on: it has no `dit_gemm` table, and `dit_rowshared` starts at 640 tokens there, so
`DITATTN_RAGGED` acts from the 672-token bucket on the NVIDIA GB10. The other capabilities keep `0` until a card of theirs has been
measured.

Real inputs with their own alignments, 2 seeds x 5 samples, AlphaFold 3 weights. Each input at its default bucket and
at the next multiple of 32 or 16 above its token count ("pair": one input at one such bucket); the speed-up is that of the listed
bucket over the default one, and the output is compared with the same bucket with the settings off (the stock module's result at that
size), next to what two seeds of one configuration differ by:

| Card | Compute capability | Pairs | Multiples of 32 | Multiples of 16 only | CA RMSD, on against off: median | Two seeds of one configuration |
|---|---|---|---|---|---|---|
| RTX 5090 | 12.0 | 30 | **1.086x** (1.040-1.210x) | **1.067x** (1.002-1.202x) | 0.16 A | 2.18 A |
| RTX 5080 | 12.0 | 12 | **1.092x** (1.043-1.213x) | **1.119x** (1.061-1.183x) | 0.35 A | 12.79 A |
| RTX 4090 | 8.9 | 22 | **1.083x** (1.044-1.147x) | **1.116x** (1.067-1.181x) | 0.22 A | 2.03 A |
| RTX 4070 SUPER | 8.9 | 5 | **1.118x** (1.067-1.215x) | - | 0.19 A | 0.72 A |

No pair is slower than its default bucket, and none is further from the same bucket with the settings off than two seeds are from each
other (CA RMSD, 0 of 69). The predicted aligned error differs by more than between two seeds in 3 of 69 pairs (largest 0.85 A), all of them `hb_tetramer`.

The RTX 5090 by input:

| Input | Tokens | Default bucket: s per seed | Multiple of 32: s per seed | Multiple of 16: s per seed | Mean pLDDT: default / listed buckets |
|---|---|---|---|---|---|
| `ins` | 110 | 128: 0.66 | - | 112: 0.64 (**1.04x**) | 64.9 / 64.9 |
| `hbb` | 147 | 192: 1.04 | 160: 0.86 (**1.21x**) | - | 86.9 / 86.9 |
| `hba_hbb` | 289 | 320: 1.85 | - | 304: 1.79 (**1.03x**) | 90.5 / 90.4 |
| `cdk2` | 298 | 320: 1.85 | - | 304: 1.80 (**1.02x**) | 89.2 / 89.2 |
| `cdk2_atp` | 329 | 384: 2.44 | 352: 2.13 (**1.14x**) | 336: 2.04 (**1.20x**) | 93.5 / 93.5 / 93.6 |
| `gapdh` | 335 | 384: 2.46 | 352: 2.14 (**1.15x**) | 336: 2.04 (**1.20x**) | 97.2 / 97.2 / 97.2 |
| `hrh1d` | 350 | 384: 2.47 | 352: 2.15 (**1.15x**) | - | 83.6 / 83.7 |
| `tp53` | 393 | 448: 3.08 | 416: 2.85 (**1.08x**) | 400: 2.79 (**1.10x**) | 68.4 / 68.4 / 68.4 |
| `bcl2_bax` | 431 | 448: 3.12 | - | 432: 3.04 (**1.03x**) | 60.1 / 60.1 |
| `akt1` | 480 | 512: 3.85 | 480: 3.57 (**1.08x**) | - | 78.2 / 78.3 |
| `ywhaz_x2` | 490 | 512: 3.86 | - | 496: 3.78 (**1.02x**) | 90.1 / 90.1 |
| `hrh1r` | 516 | 576: 4.90 | 544: 4.57 (**1.07x**) | 528: 4.38 (**1.12x**) | 65.5 / 65.5 / 65.5 |
| `hb_tetramer` | 578 | 640: 5.84 | 608: 5.47 (**1.07x**) | 592: 5.39 (**1.08x**) | 88.0 / 88.1 / 88.0 |
| `hspa8` | 646 | 704: 7.11 | 672: 6.72 (**1.06x**) | 656: 6.64 (**1.07x**) | 85.4 / 85.3 / 85.4 |
| `gapdh_x2` | 670 | 704: 7.19 | 672: 6.77 (**1.06x**) | - | 93.5 / 93.5 |
| `cdk2_ccna2` | 730 | 768: 8.36 | 736: 7.97 (**1.05x**) | - | 77.5 / 77.5 |
| `hsp90aa1` | 732 | 768: 8.37 | 736: 7.97 (**1.05x**) | - | 77.4 / 77.4 |
| `app` | 770 | 832: 9.87 | 800: 9.42 (**1.05x**) | 784: 9.36 (**1.05x**) | 59.9 / 59.9 / 59.9 |
| `cdk2_ccna2_cks1b` | 809 | 832: 10.02 | - | 816: 10.00 (**1.00x**) | 78.5 / 78.5 |
| `kras_raf1` | 837 | 896: 11.29 | 864: 10.85 (**1.04x**) | 848: 10.71 (**1.05x**) | 61.7 / 61.7 / 61.7 |
| `ar` | 920 | 960: 13.40 | 928: 12.89 (**1.04x**) | - | 51.1 / 51.1 |
| `pik3ca` | 1068 | 1088: 17.77 | - | 1072: 17.69 (**1.00x**) | 86.7 / 86.7 |

Above the token count at which `dit_rowshared` serves the diffusion attention, a bucket that 64 does not divide used to lose that
kernel, which cost more than the bucket saved. `DITATTN_RAGGED` keeps it. Seconds per seed at the default bucket, and at the listed one
with the first two settings and with all three:

| Card | Input | Tokens | Default bucket | Listed bucket, without `DITATTN_RAGGED` | With it |
|---|---|---|---|---|---|
| RTX 5090 | `hspa8_x2` | 1292 | 1344: 27.85 | 1296: 27.59 | 26.93 (**1.03x**) |
| RTX 5090 | `gapdh_x6` | 2010 | 2048: 73.52 | 2016: 74.27 | 72.39 (**1.02x**) |
| RTX 4090 | `pik3ca` | 1068 | 1088: 22.95 | 1072: 23.26 | 22.64 (**1.01x**) |
| RTX 4090 | `hspa8_x2` | 1292 | 1344: 36.52 | 1296: 36.51 | 34.64 (**1.05x**) |
| RTX 4090 | `gapdh_x6` | 2010 | 2048: 107.37 | 2016: 114.07 | 107.04 (**1.00x**) |

The output with the third setting on is 0.04-0.16 A from the output with it off. At the other end, a 40-token input runs in 0.45 s per
seed at 48 tokens against 0.47 s at 64 on the RTX 5090, and a 70-token one in 0.50 s at 80 against 0.65 s at 128.

RTX 3090 Ti (8.6), buckets in steps of 32 up to 512 tokens, 4 seeds x 5 samples, seconds per seed in the next multiple of 64, in the
listed bucket with the three settings off, and with the 8.6 entry (the three settings, the kept row tile of its `dit_gemm` table and
that table's own tiles for up to 160 rows):

| Input | Tokens | Next multiple of 64 | Listed bucket, settings off | 8.6 entry | Over settings off | Over the next multiple of 64 | Mean pLDDT off / on |
|---|---|---|---|---|---|---|---|
| `glucagon` | 29 | 64: 0.707 | 32: 0.611 | 0.551 | **1.11x** | **1.28x** | 83.6 / 83.6 |
| `ubiquitin` | 76 | 128: 1.244 | 96: 1.210 | 1.011 | **1.20x** | **1.23x** | 89.7 / 89.7 |
| `hbb` | 147 | 192: 2.116 | 160: 2.095 | 1.684 | **1.24x** | **1.26x** | 87.7 / 87.4 |
| `kras` | 189 | 256: 2.868 | 224: 3.188 | 2.507 | **1.27x** | **1.14x** | 84.1 / 84.0 |
| `ywhaz` | 245 | 320: 4.192 | 288: 4.852 | 3.608 | **1.34x** | **1.16x** | 92.5 / 92.4 |
| `gapdh` | 335 | 384: 5.457 | 352: 6.567 | 4.759 | **1.38x** | **1.15x** | 97.2 / 97.2 |
| `tp53` | 393 | 448: 6.914 | 416: 8.593 | 6.135 | **1.40x** | **1.13x** | 68.2 / 68.4 |
| `akt1` | 480 | 512: 8.161 | 480: 10.727 | 7.648 | **1.40x** | **1.07x** | 78.1 / 78.1 |

With the settings off every bucket from 224 tokens was slower on this card than the next multiple of 64; with the entry each is
faster than both (geometric mean 1.29x over the settings off, 1.17x over the next multiple of 64). The C-alpha deviation from the next
multiple of 64 is 0.01-0.11 A where two seeds differ by 0.15-2.7 A (`tp53`: 2.0 A against 23.6 A). At a multiple of 64 the three
settings change nothing (`bpti` at 64 and `ins` at 128 tokens: the same time, bit-identical output); the kept row tile gives
1.01-1.03x per seed at 192, 320 and 448 tokens, where 128 does not divide the rows at 5 samples, and the tiles for up to 160 rows give
1.07x at 32 tokens. Tried and not taken on this card: the CUDA core row from 352 tokens (1.024x at 352 but 1.016x at 384), table tiles
for up to 480 rows (1.011x at 96 tokens) and the pair-transition tile steps of the 12.0 entry (1.00x).

Above 512 tokens on the same card, to see where the gain ends. The times at multiples of 64 predicted 1.08-1.12x at 544, 1.065x at
1056, 1.048x at 1568, 1.040x at 2016 and 1.036x at 2272 tokens if a bucket in between costs nothing extra, so the top of the card's
range was measured first and the rest only where needed. Synthetic inputs, seconds per seed in the listed bucket and for the same input
in the next multiple of 64 (5 seeds at 544 and 800, 3 above):

| Tokens | Listed bucket | Next multiple of 64 | Over the next multiple of 64 |
|---|---|---|---|
| 544 | 9.20 | 576: 9.95 | **1.082x** |
| 800 | 18.59 | 832: 19.82 | **1.066x** |
| 1056 | 32.36 | 1088: 34.43 | **1.064x** |
| 1568 | 78.60 | 1600: 81.66 | **1.039x** |
| 1824 | 114.29 | 1856: 117.09 | **1.024x** |
| 2016 | 150.75 / 150.32 | 2048: 153.64 / 153.62 | **1.019x / 1.022x** (two passes) |
| 2272 | 203.85 | 2304: 211.34 | **1.037x** |
| 2336 | 222.53 | 2368: 227.55 | **1.023x** |

No bucket is slower than the next multiple of 64, up to the card's last bucket. The gain is 4-8 % up to about 1600 tokens; from about
1800 tokens it is 2-4 % and depends on the size (at the 2 % line at 2016). Buckets between those listed were not measured.

NVIDIA GB10 (12.1), buckets in steps of 32 up to 512 tokens, 3 seeds x 5 samples, seconds per seed in the next multiple of 64, in
the listed bucket without the setting, and with it (run with all three settings; `PAIR_RAGGED` alone gives the same times on this
card: 5.79 against 5.81 s at 224 tokens, 17.71 against 17.66 s at 480):

| Input | Tokens | Next multiple of 64 | Listed bucket, setting off | Setting on | Over setting off | Over the next multiple of 64 | Mean pLDDT off / on |
|---|---|---|---|---|---|---|---|
| `glucagon` | 29 | 64: 1.16 | 32: 0.89 | 0.89 | **1.00x** | **1.31x** | 83.6 / 83.6 |
| `ubiquitin` | 76 | 128: 2.20 | 96: 1.69 | 1.61 | **1.05x** | **1.37x** | 89.8 / 89.8 |
| `hbb` | 147 | 192: 4.17 | 160: 3.59 | 3.18 | **1.13x** | **1.31x** | 86.9 / 86.9 |
| `kras` | 189 | 256: 7.19 | 224: 6.61 | 6.05 | **1.09x** | **1.19x** | 84.0 / 84.0 |
| `ywhaz` | 245 | 320: 10.28 | 288: 9.96 | 8.75 | **1.14x** | **1.17x** | 92.4 / 92.4 |
| `gapdh` | 335 | 384: 14.18 | 352: 14.11 | 12.22 | **1.15x** | **1.16x** | 97.2 / 97.2 |
| `tp53` | 393 | 448: 16.30 | 416: 19.07 | 14.58 | **1.31x** | **1.12x** | 68.3 / 68.3 |
| `akt1` | 480 | 512: 19.98 | 480: 24.43 | 18.23 | **1.34x** | **1.10x** | 78.0 / 78.0 |

Without the setting a 416- or 480-token bucket was slower on this card than the next multiple of 64; with it every bucket from 96
tokens is faster than both (geometric mean 1.15x over the setting off, 1.21x over the next multiple of 64). `kras` and `ywhaz` fit
a multiple of 64 of their own (192 and 256 tokens) and are padded here to fill the 224- and 288-token buckets. The C-alpha deviation
between setting off and on is 0.01-0.11 A where two seeds differ by 0.13-2.7 A (`tp53`: 1.0 A against 23.5 A).

From 224 to 384 tokens the 12.1 entry has since taken the row-shared triangle-attention core (`ROWATTN_TOKENS=224-384`) in place of the
`cd_triatt` row that the lent 12.0 table serves at those sizes, at the multiples of 64 in that range as well. Real inputs, 3 seeds x
5 samples, seconds per seed with the entry before and with the row-shared core, and the same input in the next multiple of 64 (with the
row-shared core too):

| Input | Tokens | Bucket | Entry before | Row-shared core | Speed-up | Next multiple of 64 | Over the next multiple of 64 | Mean pLDDT before / with |
|---|---|---|---|---|---|---|---|---|
| `kras` | 189 | 224 | 6.00 | 5.48 | **1.10x** | 256: 6.47 | **1.18x** | 84.0 / 83.9 |
| `ywhaz` | 245 | 288 | 8.70 | 7.72 | **1.13x** | 320: 9.10 | **1.18x** | 92.4 / 92.4 |
| `gapdh` | 335 | 352 | 12.25 | 10.70 | **1.15x** | 384: 12.30 | **1.15x** | 97.2 / 97.2 |
| `kras` | 189 | 256 | 7.23 | 6.47 | **1.12x** | - | - | 84.0 / 84.0 |
| `ywhaz` | 245 | 320 | 10.29 | 9.10 | **1.13x** | - | - | 92.4 / 92.4 |
| `cdk2` | 298 | 320 | 10.34 | 9.13 | **1.13x** | - | - | 89.1 / 89.1 |
| `gapdh` | 335 | 384 | 14.09 | 12.30 | **1.15x** | - | - | 97.2 / 97.2 |
| `actb` | 375 | 384 | 14.24 | 12.31 | **1.16x** | - | - | 91.7 / 91.7 |

The other kernel sums in another order: the C-alpha deviation from the entry before is 0.02-0.05 A where two seeds differ by
0.13-1.4 A. Outside the range the row-shared core does not pay on this card: at 160 and 192 tokens it is level with tokamax (1.00x,
0.99x), and from 416 to 480 tokens it is slower than what serves there (0.87-0.94x). Forced at 416 and 480 tokens with 4 rows per
program and the 64-wide block it exhausted the host's unified memory (memory fraction 0.75), so do not widen the range on this card
without watching the host's free memory.

The same card between 512 and 768 tokens (buckets 544, 608, 672 and 736), where two more things had to change before a bucket in
between paid. With `PAIR_RAGGED` and `DITATTN_RAGGED` alone these buckets were 1.33-1.40x faster than with the settings off but only
level with the next multiple of 64 (1.06x at 544, 1.01x at 608, 0.93x at 672, 1.00x at 736 tokens). A kernel profile of the 608- and
672-token buckets against 640 and 704 showed two kernels that were slower in the smaller bucket:

* the row-shared triangle-attention core with its 128-wide query block (`LAUNCH_ROWATTN bq=128`): 3.87 ms per call at 608 and 7.14 ms
  at 672 tokens against 3.12 ms at 640 and 5.28 ms at 704. The 12.1 entry now takes the 64-wide block at a token count that 64 does
  not divide, wherever that core serves (up to 959 tokens, `bq1=64,n1=960`): 1.02x per seed at 544 and 608, 1.10-1.11x at 672 and
  736, 1.07-1.08x at 800, 864 and 928 tokens, the same output bit for bit. A 32-wide block is slower (0.95-1.01x), and the CUDA core with its masked last tile gives the same times as the
  64-wide block, so the launch number of the kernel in use is taken. Multiples of 64 keep the 128-wide block;
* the batched product of the triangle multiplication, which goes to the card's BLAS: 3.51 ms per call at 672 tokens against 1.91 ms
  at 704, where the library takes another routine (2.32 ms at 608, 2.68 ms at 640). `LAUNCH_TRIMUL_PAD=608-695=704` writes the two
  operand planes of the product with their summed axis zero-padded to 704 from 608 to 695 tokens; the result keeps its size, so
  only that axis grows. Per seed: 32.85 -> 31.32 s at the 672-token bucket (1.05x), 1.03x at 608 and 1.03-1.04x at 640 tokens (a
  multiple of 64), in both passes and on real inputs, the same output bit for bit. At 576 tokens it gives 1.02x on synthetic inputs
  but 1.019-1.025x on four real ones, and 1.018-1.020x at 544, so the range starts at 608; it ends at 695 because the library takes
  the faster routine by itself from a summed axis of 696.

Real inputs, 3 seeds x 5 samples, seconds per seed in the next multiple of 64, in the listed bucket with the three settings off, and
with the 12.1 entry as it is now:

| Input | Tokens | Next multiple of 64 | Listed bucket, settings off | 12.1 entry | Over settings off | Over the next multiple of 64 | Mean pLDDT off / on |
|---|---|---|---|---|---|---|---|
| `ywhaz_x2` | 490 | 576: 25.19 | 544: 31.72 | 23.20 | **1.37x** | **1.09x** | 90.1 / 90.1 |
| `hb_tetramer` | 578 | 640: 28.75 | 608: 39.51 | 28.06 | **1.41x** | **1.02x** | 90.4 / 90.2 |
| `hspa8` | 646 | 704: 35.05 | 672: 49.84 | 32.23 | **1.55x** | **1.09x** | 85.4 / 85.3 |
| `gapdh_x2` | 670 | 704: 35.08 | 672: 49.87 | 32.23 | **1.55x** | **1.09x** | 93.5 / 93.5 |
| `cdk2_ccna2` | 730 | 768: 41.07 | 736: 56.49 | 37.43 | **1.51x** | **1.10x** | 77.5 / 77.5 |
| `hsp90aa1` | 732 | 768: 40.96 | 736: 56.51 | 37.42 | **1.51x** | **1.09x** | 77.3 / 77.3 |

Geometric mean 1.08x over the next multiple of 64 (0.99x before the two changes). `ywhaz_x2` fits the 512-token bucket and is padded
here to fill the 544-token one. The C-alpha deviation from the next multiple of 64 is 0.01-0.57 A where two seeds differ by
0.33-21.3 A.

Above 768 tokens on the same card, to see where the gain ends. Synthetic inputs, 3 seeds, seconds per seed in the listed bucket and
for the same input in the next multiple of 64:

| Tokens | Listed bucket | Next multiple of 64 | Over the next multiple of 64 |
|---|---|---|---|
| 800 | 42.91 | 832: 46.63 | **1.087x** |
| 864 | 50.23 | 896: 53.33 | **1.062x** |
| 928 | 57.54 | 960: 60.07 | **1.044x** |
| 992 | 65.54 | 1024: 68.46 | **1.045x** |
| 1056 | 73.46 | 1088: 78.25 | **1.065x** |
| 1120 | 82.36 | 1152: 86.49 | **1.050x** |
| 1184 | 92.08 | 1216: 96.28 | **1.046x** |
| 1248 | 102.90 | 1280: 107.57 | **1.045x** |
| 1312 | 112.94 | 1344: 118.28 | **1.047x** |
| 1376 | 123.34 | 1408: 128.39 | **1.041x** |
| 1440 | 140.25 | 1472: 144.91 | **1.033x** |
| 1504 | 153.23 | 1536: 158.96 | **1.037x** |
| 1760 | 219.76 | 1792: 224.75 | **1.023x** |
| 2016 | 304.92 | 2048: 315.45 | **1.035x** |
| 2272 | 425.80 | 2304: 435.55 | **1.023x** |
| 2528 | 534.48 | 2560: 545.35 | **1.020x** |
| 4064 | 1867.78 | 4096: 2022.35 | **1.083x** |

No bucket is slower than the next multiple of 64. The gain follows the tokens saved (32 of N, about the squared token ratio) and
shrinks with the size: 6-9 % at 800 and 864, 4-5 % from 928 to 1376, 2-4 % above, down to 2 % at 2528 tokens. It does not end at a
kernel boundary. Above 1504 tokens every fourth bucket was measured, and 4064 against 4096 with 2 seeds (one steady seed each):
there the bucket is 1.08x faster, more than the saved tokens alone explain (1.02x), so the 4096 bucket itself is a slow size on this
card. A ladder in steps of 32 therefore pays on the NVIDIA GB10 at every size measured, up to 4096 tokens. Real inputs, 3 seeds x
5 samples:

| Input | Tokens | Next multiple of 64 | Listed bucket | Over the next multiple of 64 | Mean pLDDT next / listed |
|---|---|---|---|---|---|
| `app` | 770 | 832: 47.51 | 800: 44.02 | **1.08x** | 59.8 / 59.8 |
| `kras_raf1` | 837 | 896: 54.60 | 864: 51.17 | **1.07x** | 62.5 / 62.5 |
| `ar` | 920 | 960: 61.04 | 928: 58.47 | **1.04x** | 51.1 / 51.2 |
| `pik3ca` | 1068 | 1152: 86.58 | 1120: 83.18 | **1.04x** | 86.7 / 86.7 |
| `hspa8_x2` | 1292 | 1344: 120.50 | 1312: 114.82 | **1.05x** | 80.5 / 80.5 |
| `gapdh_x6` | 2010 | 2048: 318.76 | 2016: 308.24 | **1.03x** | 87.9 / 87.9 |

The C-alpha deviation from the next multiple of 64 is 0.04-0.09 A on `pik3ca`, `hspa8_x2` and `gapdh_x6` (2.6-29 A between seeds)
and 1.9-4.4 A on the three low-confidence inputs, whose seeds differ by 26-39 A.

OpenFold3 weights, six inputs of 147-920 tokens through fullFold with `--buckets 160,336,400,592,736,928`: 1.04-1.11x per seed on the
RTX 5090 (geometric mean 1.07x) and 1.06-1.19x on the RTX 4090 (1.13x), the CA deviation from fullFold's own buckets 0.03 A in the
median.

Looked at and left: the flat tiles at multiples of 64 too (`PAIR_RAGGED=all`) are within 0.6 % of the kit's kernels on the RTX 5090 and
the RTX 4090, so the kit's stay there; the `cd_trimul` row on 8.9 in place of `fpf_trimul` is slower (24.3 s against 23.0 s at 1088 tokens
on the RTX 4090).

### Step-invariant work in the sampler: `dit_flat`

The profile of the OpenFold3 sampler ([next section](#openfold3-on-the-colabfold-tree)) led to a step for its token transformer that
reads nothing but loop constants: every block's weights, pair logits and conditioning projections are prepared once per sample, and the
step is a Python loop over the 24 blocks. Put next to the AlphaFold 3 profile, that step was the leaner one (128 tokens on the RTX
5090: 0.376 s in 46 400 kernels against 0.410 s in 51 300; 512 tokens 1.25 s against 1.36 s), although `diffusion_unroll` has made
the AlphaFold 3 step straight-line code since 0.3.0. The difference is work XLA shares between the four steps of a loop iteration but
does not move out of the loop, so it runs 50 times per seed instead of once:

* the weight slices of the 24 blocks out of the stacked parameters and the q | k | v | gate concatenations for `dit_gemm` (0.018 s
  and 0.009 s per seed at 128 tokens, of a 0.66 s seed),
* the LayerNorm of the pair conditioning, the six pair-logit projections, [N^2, 128] x [128, 64] each, and the copies of each block's
  logits out of them (0.036 s for the projections and 0.037 s for all slices per seed at 512 tokens; what `token_logits_hoist`
  removed alone was below the 2 % rule),
* the conditioning of the two adaptive-zero gates per block, which `dit_cond_merge` did not merge.

`dit_flat` gives the google-deepmind tree the same step through the kit's diffusion hoist (its transformer has a `precompute` call per
sample and a `step` call per denoising step): the precompute prepares the operands and makes the pair logits the way the native step
does (one LayerNorm, one projection per super-block), keeping one array per block; the step is the loop. The products run on
`dit_gemm`'s GEMM with its tiles and the attention on whatever serves the diffusion site, so the kernels that do the work are the ones
that ran before. Not bit-identical (the conditioning projections are two products instead of 96), the same class as `dit_cond_merge`,
which it supersedes where it serves the step. Each block reads its part of the two per-step products at a run-time index: with
constant indices the blocks' kernels differ in one offset and XLA compiles 24 where one serves, which doubled the first seed (RTX
5090, 64 tokens: 48 s against 24 s; same output bit for bit, `DIT_FLAT_RUNTIME_INDEX=0` gives the constant form). Memory: the step
holds the pair logits of all 24 blocks, which the fully unrolled step
did anyway; where `diffusion_unroll` keeps the super-block loop (its memory plan above 1024 tokens) the lever steps aside. On the
ColabFold tree the same lever serves OpenFold3 weights and AlphaFold 3 weights.

Seconds per seed with the defaults of the section above (previous) and with `dit_flat` added, AlphaFold 3 weights, 3 seeds, the pair
run twice; the last column is the smallest ratio of a single pass at any size:

| Card | Tokens | Previous | With `dit_flat` | Speed-up | Lowest single pass |
|---|---|---|---|---|---|
| RTX 5090 (12.0) | 64 / 128 / 256 / 512 / 1024 / 1536 / 2048 | 0.50 / 0.69 / 1.46 / 3.88 / 15.48 / 38.71 / 77.45 | 0.47 / 0.65 / 1.41 / 3.76 / 15.11 / 37.89 / 76.22 | **1.06 / 1.05 / 1.03 / 1.03 / 1.02 / 1.02 / 1.02x** | 1.015x |
| RTX 5090 (repeat) (12.0) | 64 / 128 / 256 / 512 / 1024 / 1536 / 2048 | 0.52 / 0.70 / 1.47 / 3.81 / 15.29 / 38.69 / 77.68 | 0.48 / 0.67 / 1.42 / 3.68 / 14.92 / 37.92 / 76.66 | **1.08 / 1.05 / 1.03 / 1.04 / 1.02 / 1.02 / 1.01x** | 1.012x |
| RTX 5080 (12.0) | 64 / 128 / 256 / 512 / 1024 / 1536 | 0.64 / 1.08 / 2.47 / 7.16 / 29.26 / 72.14 | 0.58 / 1.02 / 2.39 / 6.96 / 28.67 / 70.69 | **1.12 / 1.06 / 1.03 / 1.03 / 1.02 / 1.02x** | 1.019x |
| RTX 4090 (8.9) | 64 / 128 / 256 / 512 / 1024 / 1536 / 2048 | 0.52 / 0.75 / 1.56 / 5.10 / 21.37 / 53.50 / 112.63 | 0.46 / 0.68 / 1.48 / 4.96 / 20.82 / 52.19 / 112.34 | **1.13 / 1.09 / 1.06 / 1.03 / 1.03 / 1.03 / 1.00x** | 0.998x |
| RTX 4070 Ti SUPER (8.9) | 64 / 128 / 256 / 512 / 1024 / 1536 | 0.72 / 1.31 / 2.98 / 9.44 / 38.78 / 97.81 | 0.63 / 1.22 / 2.85 / 9.24 / 37.37 / 96.14 | **1.14 / 1.08 / 1.04 / 1.02 / 1.04 / 1.02x** | 1.013x |
| RTX 4070 SUPER (8.9) | 64 / 128 / 256 / 512 / 1024 / 1408 | 0.92 / 1.55 / 3.55 / 11.50 / 46.83 / 103.07 | 0.80 / 1.44 / 3.39 / 11.20 / 45.68 / 103.11 | **1.15 / 1.08 / 1.05 / 1.03 / 1.03 / 1.00x** | 0.999x |
| RTX 4070 (8.9) | 64 / 128 / 256 / 512 / 1024 / 1408 | 1.03 / 1.82 / 4.26 / 13.40 / 54.84 / 117.82 | 0.91 / 1.71 / 4.09 / 13.14 / 53.60 / 117.83 | **1.13 / 1.07 / 1.04 / 1.02 / 1.02 / 1.00x** | 1.000x |
| RTX 3090 Ti (8.6) | 64 / 128 / 256 / 512 / 1024 / 1536 / 2048 | 0.78 / 1.33 / 2.89 / 8.46 / 32.81 / 78.18 / 155.51 | 0.71 / 1.26 / 2.79 / 8.26 / 32.14 / 76.11 / 156.87 | **1.09 / 1.06 / 1.04 / 1.02 / 1.02 / 1.03 / 0.99x** | 0.991x |
| NVIDIA GB10 (12.1) | 64 / 128 / 256 / 512 / 1024 / 1536 / 2048 | 1.39 / 2.38 / 6.85 / 19.85 / 71.07 / 164.73 / 337.80 | 1.14 / 2.11 / 6.55 / 18.96 / 68.54 / 159.75 / 324.31 | **1.22 / 1.13 / 1.04 / 1.05 / 1.04 / 1.03 / 1.04x** | 1.031x |


On the real inputs (RTX 5090, RTX 5090 (repeat), RTX 5080, RTX 4090, RTX 4070 Ti SUPER, RTX 4070 SUPER, RTX 4070, RTX 3090 Ti, NVIDIA GB10; 25 to 30 inputs per card) the defaults with it are 1.03x to 1.05x per seed over the defaults without it; on the inputs with a mean pLDDT of 80 or more the median CA deviation is 0.02-0.03 A against 0.50-0.56 A between two seeds, and the inputs above their seed-to-seed spread (whole chain / confident residues) are 0 / 0.

### OpenFold3 on the ColabFold tree

OpenFold3 weights run on the ColabFold tree (`alphafold3-colabfold 3.1.7`), where the kit levers and most extra levers already served
them. A kernel profile of one 512-token seed on the RTX 5090 with every kernel attributed to its source gave 4.81 s of
kernels against 3.93 s for AlphaFold 3 weights on the other tree. The trunk is the same code and, once `msa_rows` acts, the same time
(2.24 s); the difference was the sampler: the token transformer 1.67 s in 105 800 kernels (AlphaFold 3: 1.36 s in 51 950) and the
atom transformers 0.53 s (0.19 s). At 128 tokens the token transformer was 63 % of a seed. On this tree the 24 blocks are a layer
stack inside the denoising loop, so every block, in every step, slices its weights out of the stacked parameters, casts them to bf16,
puts q | k | v | gate side by side again, normalises and projects the conditioning for its two adaptive LayerNorms and two gates, and
copies its pair logits out of the resident [24, H, N, N] array: 22 kernels per block of which 9 do the work (37 % of the token
transformer's time at 128 tokens, 17 % at 512). The atom transformers did the same with 37 kernels per block.

What changed for these weights:

* **`dit_flat`** (the lever of the section above, here through the kit's `HOIST_LOGITS`). The token transformer's step over operands
  prepared once per sample: each block's weights as the kernels take them, each block's pair logits as an array of its own, and two
  matrices with the conditioning projections of all blocks. It steps aside from 1709 tokens, where byte offsets into the logits array
  reach 2^32 (the size from which ptxas 12.8-13.0 miscompiles a kernel that copies blocks out of it at constant offsets; the kit's
  step is the measured path there), and for the tree's other model families.
* **`atom_keys` on this tree** (`extra/atom_keys_native.py`). The conditioning projections of the atom blocks once per sample (what
  `atom_adaln_hoist` does on the other tree), the step as straight-line code over per-block operands, and the `window` mode.
* **`dit_cond_merge`** has a second seam for this tree's step and serves it where `dit_flat` does not; **`dit_gemm`**'s products and
  tiles are what `dit_flat` runs on.
* **`msa_rows` and `atom_rows`** act during featurisation, before any model code runs, and this tree serves about a dozen model
  families that build their features in their own ways (structural tokens that compute the atom features a second time with another
  token count, native adapters that read the flat atom list). The tree names the model when the model configuration is made; the two
  levers wait for that and act for AlphaFold 3, OpenFold3 and OpenBind 0 weights only (`extra/model_gate.py`; `AF3_FASTER_FEATURE_MODELS` names
  other models for a trial).

The same profile with these levers: 3.84 s of kernels at 512 tokens (trunk 2.24 s, token transformer 1.25 s in 48 600 kernels, atom
transformers 0.19 s), a seed in 3.90 s instead of 4.90 s; at 128 tokens 0.65 s of kernels, a seed in 0.70 s instead of 1.08 s.

Seconds per seed with the build's default levers as they were and with the ones above (fullFold CLI, 3 seeds, the chain run twice;
the synthetic inputs of the tables above, 33-row alignment). Token buckets 64 / 128 / 256 / 512 / 1024; the last column is the smallest
ratio of a single pass at any size:

| Card | Before | Now | Speed-up | Lowest single pass |
|---|---|---|---|---|
| RTX 5090 (12.0) | 0.80 / 1.03 / 2.15 / 4.77 / 17.52 | 0.50 / 0.72 / 1.43 / 3.80 / 15.21 | **1.58 / 1.44 / 1.50 / 1.26 / 1.15x** | 1.15x |
| RTX 5090 (repeat) (12.0) | 0.83 / 1.08 / 2.16 / 4.71 / 17.63 | 0.50 / 0.69 / 1.44 / 3.71 / 15.09 | **1.65 / 1.56 / 1.50 / 1.27 / 1.17x** | 1.15x |
| RTX 5080 (12.0) | 1.10 / 1.61 / 3.27 / 8.84 / 32.93 | 0.60 / 1.03 / 2.40 / 6.96 / 28.69 | **1.83 / 1.56 / 1.36 / 1.27 / 1.15x** | 1.14x |
| RTX 4090 (8.9) | 0.93 / 1.27 / 2.33 / 6.78 / 26.43 | 0.50 / 0.71 / 1.49 / 5.03 / 22.31 | **1.86 / 1.78 / 1.56 / 1.35 / 1.18x** | 1.15x |
| RTX 4070 Ti SUPER (8.9) | 1.30 / 1.99 / 4.12 / 11.83 / 43.94 | 0.75 / 1.29 / 2.87 / 9.32 / 38.23 | **1.73 / 1.54 / 1.44 / 1.27 / 1.15x** | 1.14x |
| RTX 4070 SUPER (8.9) | 1.70 / 2.40 / 5.06 / 14.74 / 54.36 | 0.99 / 1.50 / 3.41 / 11.35 / 46.76 | **1.72 / 1.59 / 1.48 / 1.30 / 1.16x** | 1.16x |
| RTX 4070 (8.9) | 1.84 / 2.83 / 6.04 / 16.92 / 62.47 | 1.10 / 1.74 / 4.14 / 13.30 / 54.47 | **1.67 / 1.63 / 1.46 / 1.27 / 1.15x** | 1.15x |
| RTX 3090 Ti (8.6) | 1.42 / 2.20 / 4.15 / 10.32 / 36.73 | 0.83 / 1.31 / 2.81 / 8.32 / 32.62 | **1.70 / 1.68 / 1.48 / 1.24 / 1.13x** | 1.12x |
| NVIDIA GB10 (12.1) | 4.41 / 26.09 | 2.40 / 19.39 | **1.84 / 1.35x** (at 128 / 512) | 1.34x |

Each step on top of the one before (the key window is the plan on compute capability 8.6 and 8.9 only; the atom step at 64 / 128 /
256 tokens is the mean of four further interleaved repeats, because single cells of 0.5-0.7 s scatter by several per cent):

| Step | RTX 5090 | RTX 4090 |
|---|---|---|
| dit_gemm | 1.07 / 1.07 / 1.15 / 1.02 / 1.02x | 1.07 / 1.08 / 1.06 / 1.05 / 1.00x |
| dit_cond_merge | 1.11 / 1.08 / 1.04 / 1.02 / 1.00x | 1.08 / 1.04 / 1.02 / 1.01 / 0.99x |
| atom terms once per sample | 1.05 / 1.03 / 1.01 / 1.00 / 1.00x | 1.05 / 1.05 / 1.04 / 1.03 / 1.01x |
| msa_rows | 1.01 / 1.02 / 1.03 / 1.03 / 1.03x | 1.01 / 1.02 / 1.03 / 1.03 / 1.02x |
| atom_rows | 1.05 / 1.09 / 1.09 / 1.09 / 1.06x | 1.07 / 1.10 / 1.11 / 1.10 / 1.09x |
| dit_flat | 1.19 / 1.16 / 1.09 / 1.06 / 1.04x | 1.32 / 1.30 / 1.19 / 1.08 / 1.06x |
| atom step over prepared operands | 1.04 / 1.03 / 1.02 / 1.01 / 1.00x | 1.05 / 1.04 / 1.01 / 1.01 / 0.99x |
| key window | 1.01 / 1.05 / 1.00 / 1.01 / 1.01x | 1.03 / 1.00 / 1.00 / 1.00 / 1.01x |

Real inputs (the 25 of the AlphaFold 3 table, 2 seeds of 5 samples, deep alignments) against the default levers as they were, every sample compared with the sample of the same seed in the reference run and read against the distances between the reference run's own seeds: RTX 5090, all levers: 1.160x over the whole set (234.2 -> 202.0 s for the steady seeds; 1.223x geometric mean per input); median CA deviation 0.04 A over the inputs, 0.03 A on the 16 inputs with a mean pLDDT of 80 or more against 0.35 A between two seeds there; inputs whose median deviation exceeds their median seed-to-seed distance: 0; samples beyond the reference's largest seed-to-seed distance: 0 of 250; mean pLDDT shift +0.01. RTX 5090 (repeat), all levers: 1.155x over the whole set (234.3 -> 203.0 s for the steady seeds; 1.220x geometric mean per input); median CA deviation 0.04 A over the inputs, 0.03 A on the 16 inputs with a mean pLDDT of 80 or more against 0.36 A between two seeds there; inputs whose median deviation exceeds their median seed-to-seed distance: 0; samples beyond the reference's largest seed-to-seed distance: 0 of 250; mean pLDDT shift +0.00. RTX 5090 (repeat), the package's defaults: 1.160x over the whole set (234.3 -> 202.1 s for the steady seeds; 1.224x geometric mean per input); median CA deviation 0.04 A over the inputs, 0.03 A on the 16 inputs with a mean pLDDT of 80 or more against 0.36 A between two seeds there; inputs whose median deviation exceeds their median seed-to-seed distance: 0; samples beyond the reference's largest seed-to-seed distance: 0 of 250; mean pLDDT shift +0.00. RTX 4090, all levers: 1.166x over the whole set (339.7 -> 291.3 s for the steady seeds; 1.242x geometric mean per input); median CA deviation 0.04 A over the inputs, 0.03 A on the 16 inputs with a mean pLDDT of 80 or more against 0.35 A between two seeds there; inputs whose median deviation exceeds their median seed-to-seed distance: 0; samples beyond the reference's largest seed-to-seed distance: 0 of 250; mean pLDDT shift -0.02. RTX 4090, all levers with the key window (the 8.9 plan): 1.167x over the whole set (339.7 -> 291.1 s for the steady seeds; 1.249x geometric mean per input); median CA deviation 0.04 A over the inputs, 0.03 A on the 16 inputs with a mean pLDDT of 80 or more against 0.35 A between two seeds there; inputs whose median deviation exceeds their median seed-to-seed distance: 0; samples beyond the reference's largest seed-to-seed distance: 0 of 250; mean pLDDT shift -0.02.
The levers are not bit-identical, so on inputs the model is not confident about (mean pLDDT below about 75) a single sample now and
then ends in another arrangement of the domains, as it does between seeds; the distribution of those arrangements and the confidence
are unchanged.

Inputs that are not plain proteins (the real inputs with a DNA duplex, an RNA, GDP and Mg, a ligand given as SMILES, heme, ATP with two phosphorylated residues; tRNA alone), against the default levers as they were, every heavy atom after one superposition: on the RTX 5080 all levers: median deviation over every heavy atom 0.53 A, inputs above their two seeds' distance 0 of 9; with the key window: median deviation over every heavy atom 0.53 A, inputs above their two seeds' distance 0 of 9; the package's defaults: median deviation over every heavy atom 0.53 A, inputs above their two seeds' distance 0 of 9; on the RTX 4090, four inputs dense enough in atoms to take the 12- and 18-atoms-per-token lists and the stock 24: 0.94 A, 0 of 4 above. The key window against the gathered keys on those inputs: identical structures.

**AlphaFold 3 weights on this tree** take the same levers: the padding levers, the atom blocks' prepared step, and `dit_flat` through a precompute call of its own (the kit's `HOIST_LOGITS` makes none where the pair LayerNorm is shared by the blocks). Measured: RTX 4090, synthetic inputs, 128 tokens 1.24 -> 0.70 s per seed (1.77x), 512 tokens 6.95 -> 4.96 s per seed (1.40x); RTX 5090 (repeat), the 25 real inputs, the package's defaults against the default levers as they were: 1.160x over the whole set (233.1 -> 201.1 s for the steady seeds; 1.244x geometric mean per input); median CA deviation 0.03 A over the inputs, 0.02 A on the 13 inputs with a mean pLDDT of 80 or more against 0.30 A between two seeds there; inputs whose median deviation exceeds their median seed-to-seed distance: 0; samples beyond the reference's largest seed-to-seed distance: 0 of 250; mean pLDDT shift +0.01; the mixed-chemistry inputs on the RTX 5080: 0.23 A median over every heavy atom, 0 of 9 above their seeds' distance.

#### OpenBind 0 weights

OpenBind 0 is the OpenFold3 v0.5.0 release; the ColabFold tree runs it with `--model openbind0`. Its features, trunk and atom
blocks are OpenFold3's. Its token transformer has the AlphaFold 3 layout: one pair LayerNorm for the whole diffusion stack, not one
per block. The levers that name their models therefore take it on the matching side: `msa_rows`, `atom_rows`, `atom_keys` and
`dit_gemm` as for OpenFold3, `dit_flat` through the precompute call it makes for AlphaFold 3 weights on this tree. With that it runs
at OpenFold3's times.

Seconds per seed, synthetic inputs, 5 diffusion samples, 3 seeds, the time is the last seed (`alphafold3-colabfold 3.1.21`):

| | 64 | 128 | 256 | 384 | 512 | 768 | 1024 |
|---|---|---|---|---|---|---|---|
| **RTX 5090** | | | | | | | |
| native (`--mode off`) | fails | 1.71 | 3.76 | 6.64 | 9.76 | 21.09 | 35.52 |
| kit levers only (`--no-extra`) | 1.03 | 1.34 | 2.61 | 4.55 | 6.32 | 13.46 | 23.01 |
| fast mode (default) | 0.46 | 0.66 | 1.33 | 2.37 | 3.67 | 7.86 | 14.13 |
| fast mode over native | | 2.59x | 2.83x | 2.80x | 2.66x | 2.68x | 2.51x |
| fast mode over kit levers only | 2.24x | 2.03x | 1.96x | 1.92x | 1.72x | 1.71x | 1.63x |
| **RTX 4090** | | | | | | | |
| native (`--mode off`) | fails | 2.38 | 5.47 | 10.30 | 17.13 | 36.01 | 60.44 |
| kit levers only (`--no-extra`) | 1.33 | 1.78 | 3.22 | 5.63 | 8.71 | 18.23 | 30.51 |
| fast mode (default) | 0.49 | 0.71 | 1.47 | 2.90 | 4.64 | 10.57 | 18.38 |
| fast mode over native | | 3.35x | 3.72x | 3.55x | 3.69x | 3.41x | 3.29x |
| fast mode over kit levers only | 2.71x | 2.51x | 2.19x | 1.94x | 1.88x | 1.72x | 1.66x |

Native fails in the 64-token bucket as it does for the other weights (tokamax's shared-memory request). OpenFold3 and AlphaFold 3
weights in fast mode on the same tree and inputs: 1.34 / 3.68 / 14.16 s and 1.32 / 3.61 / 14.02 s at 256 / 512 / 1024 tokens on the
RTX 5090, 1.49 / 4.64 / 18.38 s and 1.46 / 4.60 / 18.17 s on the RTX 4090.

Homo-oligomers of a 335-residue protein through fullFold, 2 seeds, seconds per seed (native / fast mode): 1005 tokens 36.7 / 14.7,
1340 tokens 64.9 / 27.7, 2010 tokens 158.7 / 72.0 on the RTX 5090; 63.4 / 19.0, 111.8 / 35.4 and 271.5 / 104.7 on the RTX 4090.
OpenFold3 weights take 14.7 / 27.6 / 73.4 s and 18.9 / 35.3 / 97.8 s there.

What the model-named levers give for these weights, twelve real inputs of 110 to 884 tokens with 3 seeds each as one fullFold batch
(fast mode without them / with them, wall-clock seconds including the compiles):

| GPU | without | with | |
|---|---|---|---|
| RTX 5090 | 249 | 208 | 1.20x |
| RTX 4090 | 318 | 248 | 1.28x |
| RTX 3090 Ti | 536 | 470 | 1.14x |
| RTX 4070 Ti SUPER | 544 | 448 | 1.21x |
| RTX 4070 SUPER | 772 | 628 | 1.23x |
| RTX 4070 | 856 | 706 | 1.21x |
| GB10 | 1046 | 793 | 1.32x |

The RTX 5090 and RTX 4090 ran `alphafold3-colabfold 3.1.21`, the other cards 3.1.7. One lever at a time gives 1.05-1.08x per batch
on the RTX 5090 (1.03-1.10x on the RTX 4090); they add up. On every card and input, fast mode differs from the native run of the same
seed by less than two native seeds differ from each other (median CA distance 0.03-0.5 A on the inputs the model is confident
about, where two seeds are 0.2-3.4 A apart; mean pLDDT within 0.3, pTM and ipTM within 0.05). The three oligomers pass the same
distance check.

#### The largest OpenFold3 size

The kit's `HOIST_LOGITS`, which `of3_logits_hoist` lets run on this tree, keeps the token transformer's pair logits of all 24 blocks
resident for the 200 steps: 24 x 16 x N^2 float32, 12 GiB at 2816 tokens. With them the default set ran out of memory earlier than the
kit levers alone on five of eight cards. Leaving one lever out at 2816 tokens on the RTX 5090, only without `of3_logits_hoist` does the
program fit; without any other lever it asks for the same 25.7 GiB buffer.

`OF3_HOIST_MAX_TOKENS` bounds the size up to which those logits are kept. Above it the atom logits are still hoisted and the token
transformer projects its pair logits in the step, as the build does (`dit_cond_merge` and `dit_flat`, which add to that precompute,
step aside with it). The bound follows the memory XLA may use, `k * sqrt(GiB - r)` tokens, and sits between the largest size that ran
with the logits resident and the first that failed on every measured card: `mem540res4.6`, and `mem526res3.2` on compute capability
12.0, whose cards fit more per GiB (the RTX 5080 runs 1792 tokens with the logits resident where the RTX 4070 Ti SUPER fails).

Largest size on a 64-token grid (synthetic inputs, fullFold CLI, one seed of 5 samples after the compiling one), and seconds per seed
at the last size with the logits resident and at the first without:

| Card | Bound (tokens) | Kit levers | Defaults, no bound | Defaults | Last size resident | First size without | Kit levers there |
|---|---|---|---|---|---|---|---|
| RTX 5090 | 2760 | 3008 | 2752 | 3008 | 2752: 173.1 s | 2816: 216.4 s | 280.0 s |
| RTX 5090 (repeat) | 2760 | 3008 | 2752 | 3008 | 2752: 173.4 s | 2816: 216.8 s | 280.4 s |
| RTX 5080 | 1796 | 1984 | 1792 | 1984 | 1792: 106.9 s | 1856: 148.0 s | not measured |
| RTX 4090 | 2310 | 2176 | 2304 | 2432 | 2304: 147.4 s | 2368: 210.4 s | does not fit |
| RTX 3090 Ti | 2310 | 2176 | 2304 | 2368 | 2304: 210.8 s | 2368: 269.8 s | does not fit |
| RTX 4070 Ti SUPER | 1738 | 1664 | 1728 | 1792 | 1728: 134.4 s | 1792: 182.0 s | does not fit |
| RTX 4070 SUPER | 1365 | 1408 | 1344 | 1536 | 1344: 99.7 s | 1408: 131.3 s | 168.9 s |
| RTX 4070 | 1365 | 1408 | 1344 | 1536 | 1344: 115.6 s | 1408: 144.9 s | 184.1 s |
| A100 40 GB | 3336 | 3456 | 3328 | 3456 | 3328: 362.7 s | 3392: 445.1 s | not measured (819.2 s at 3456) |
| H100 80 GB | 4764 | 5376 | 4736 | 5376 | 4736: 686.6 s | 4800: 799.2 s | not measured (1223.7 s at 5376) |

Every size that ran before runs at the time it had, and on every card the defaults now fit at least what the kit levers fit. Without
the resident logits a seed takes 19-31 % longer than it would with them, and is still 1.25-1.35x faster than the kit levers at the sizes
both run (RTX 5090 at 3008 tokens: 262.2 s against 328.1 s; RTX 5080 at 1984: 170.7 s against 225.2 s). A bound one grid step lower
cost that 19-31 % at each card's last size with the logits resident and was not kept. The 8.0 and 9.0 entries carry their own line (`mem604res8.3,mem540res0.7` and `mem540res0.7`): the default one would give up the resident logits at 3200-3328 tokens on the A100 and at 4672-4736 on the H100, which fit. At their largest size the defaults take 463.1 s against 819.2 s for the kit levers on the A100 (3456 tokens) and 1077.3 s against 1223.7 s on the H100 (5376). The 12.1 card takes the default bound unmeasured, and sizes between the grid points were not measured: a real input with
more atoms per token than a protein can need more memory than the synthetic one of its size.

### Pre-compiled kit kernels

Two of the kit's kernel packages ship compiled code, and af3-faster carries it unchanged: `triattn_xla` (CUDA triangle attention for compute capability 9.0 and 8.0, Triton cubins for sm_80 and sm_90, and the XLA-FFI launcher; 33 MB) and `trimul_xla` (the CUDA triangle-multiplication cubins for 9.0; 2 MB). They are Anthropic's kit files under Apache-2.0 (notices in `af3_faster/_core/kernels/*/NOTICE`), listed with their sha256 in `af3_faster/_core/VENDORED.json` and in each package's own manifest, and nothing is compiled at install time. Where the card has no row for a call, the package refuses by name and the portable Pallas row serves, as before.

They matter most on Hopper: on an H100 the kit serves most triangle-attention sites with its sm_90a CUDA kernel (1.65 ms per call at 1024 tokens against 5.6 ms for the portable row-shared Pallas kernel). Without these files OpenFold3 at 1024 tokens took 20.3 s per seed and with them 16.5 s (the original kit: 18.65 s).

The compiled triangle multiplication needs memory outside XLA's pool, and an x86-64 host. With less than 800 MiB left there (`TRIMUL_XLA_MIN_DRIVER_MIB`; fullFold's default reservation leaves 636 MiB on an H100), or on an aarch64 host such as the GH200, the package switches it off by its own word and the Pallas kernel serves: about 2 % per seed slower with the kit levers alone, no difference with the default set. `--xla-mem-fraction 0.99` or lower in fullFold keeps the compiled kernel on an H100.

Seconds per seed on an NVIDIA H100 PCIe (steady state, 6 seeds; the original kit with `--mode fast` and its `h100` configuration against af3-faster 0.3.0 with these files; synthetic inputs, hrh1 = 487 tokens):

| Tokens | OpenFold3 weights: kit / af3-faster | AlphaFold 3 weights: kit / af3-faster |
|--------|-------------------------------------|---------------------------------------|
| 256 | 2.63 / 1.98 (1.33x) | 2.66 / 1.70 (1.56x) |
| 487 | 5.85 / 4.82 (1.21x) | 5.90 / 4.57 (1.29x) |
| 512 | 5.78 / 4.83 (1.20x) | 5.90 / 4.57 (1.29x) |
| 1024 | 18.65 / 16.5 (1.13x) | 19.23 / 16.1 (1.19x) |
| 2048 | 84.2 / 75.6 (1.11x) | 86.3 / 77.3 (1.12x) |

The OpenFold3 column runs the colabfold 3.1.7 build (the kit: its 3.1.4 fork), where af3-faster adds the `COND_SHARE` edit of the native sampler, the pair-transition fusion with the pair mask and the per-atom key side (`atom_keys`). `atom_keys` and `dit_rowshared` were measured with OpenFold3 weights on that build (RTX 5090, off / on run twice, 3 seeds): `atom_keys` 1.064x at 512 tokens, 1.039x at 1024, 1.024x at 1536 and 1.017x at 2048; `dit_rowshared` 1.028x at 1536 and 1.027x at 2048 (1.05x at 704 tokens on the GB10). On 25 real inputs with 3 seeds the default set is 1.46x faster than the kit levers (1621 against 1109 s of inference), with at most 0.03 A CA deviation on the confident residues and no input above its seed spread. Both are in `validated_builds` for the build and run without `AF3_FASTER_EXTRA_FORCE=1`.

The kit's CUDA row `cuda_80` (mma.sync, `ldmatrix`, `cp.async`) is also used on these cards, whose tables do not name it (`TRIATTN_ROWS` lever, data in `gpu_profiles.json`, `compute_capability.<cc>.triattn_xla`):

| Card (compute capability) | Per call over the Pallas row | Per seed | Setting |
|---------------------------|------------------------------|----------|---------|
| A100 (8.0) | 1.75-2.3x at 512-2048 tokens | 1.035x at 512, 1.10x at 1024, 1.24x at 2048 | on |
| RTX 3090 Ti (8.6), af3-faster's 2 x 128 build of the kernel as sm_80 code (`bin/cuda/sm_80_2x128`): two independent CTAs of 2 pair rows x 128 queries per SM, row sums by arithmetic, the pair bias streamed as bf16 | 1.12-1.37x at 384-2048 tokens (1.18x at 512, 1.35x at 1024; the kit's library: 0.83x at 512, 0.97x at 1024, 1.27x at 1536) | 1.026x at 512, 1.053x at 768, 1.086x at 1024, 1.109x at 1280, 1.018x at 1536 against the kit's library from 1280 tokens (AlphaFold 3 weights, 3 seeds, off / on run twice) | on from 400 tokens |
| RTX 4090, 4070 Ti SUPER, 4070 SUPER (8.9), the same 2 x 128 build as 8.6 (`bin/cuda/sm_80_2x128`) | RTX 4090 1.04-1.31x at 384-2048 tokens (1.18x at 512, 1.28x at 1024); RTX 4070 Ti SUPER 1.07-1.19x at 384-1536 | RTX 4090 1.032x at 512, 1.060x at 768, 1.092x at 1024, 1.111x at 1280 (OpenFold3 weights 1.028 / 1.053 / 1.082 / 1.098x); RTX 4070 SUPER 1.006x at 512, 1.015x at 768, 1.022x at 1024, 1.032x at 1280; 25 real inputs on the RTX 4090 1.00-1.24x; from 352 instead of 400 tokens: RTX 4090 1.030x at 352 and 1.027x at 384, RTX 4070 SUPER 1.014x at 352 and 1.005x at 384 | on from 352 tokens |
| RTX 5090 (12.0), af3-faster's build of the kernel for this card (`bin/cuda/sm_120_2x128`, `tools/build_triattn_variant.py`): two independent CTAs of 2 pair rows x 128 queries per SM, row sums by arithmetic, the pair bias streamed as bf16, the ring refill issued inside the second phase | 1.07-1.17x at 384-2048 tokens over the row-shared core with the 128-wide query block (1.08x at 512, 1.15x at 1024, 1.22x at 1536) | AlphaFold 3 weights 1.01x at 512, 1.020x at 768, 1.033x at 1024, 1.042x at 1536, 1.052x at 2048; OpenFold3 weights 1.02x at 768, 1.034x at 1024, 1.035x at 1536, 1.052x at 2048 (3 seeds, off / on run twice); 25 real inputs: no input further from the default than its own seeds are from each other; from 256 instead of 400 tokens: 1.05x at 256, 1.07x at 320, 1.115x at 384 with either model's weights, 0.96-0.98x at 64-192, nine real inputs of 128-384 tokens within their seed spread; from 224 instead of 256 tokens: 1.035x at 224, three real inputs in the 224-token bucket 1.05-1.07x within their seed spread | on from 224 tokens |
| NVIDIA GB10 (12.1), the sm_120 kernel built for aarch64 (`bin/cuda/sm_120/aarch64`, with an aarch64 launcher) | not measured | 1.00x at 1024, 1.014x at 2048, 1.04x at 2304, 1.09x at 2560, 1.06-1.10x at 3072, 1.19x at 4096 tokens; 1.02-1.055x at 960-1856 tokens that 128 does not divide; nothing at 448-512 | on from 960 tokens |

The B200 (10.0) has two CUDA rows, both this package's sm_100 builds of the kit's kernels (`bin/cuda/sm_100`): `cuda_sm90a` first (the kit's sm_90a kernel with the TMA ring, which uses no `wgmma` and so compiles for compute_100) and `cuda_80` behind it. Numbers are in [Compute capability 10.0: B200](#compute-capability-100-b200).

Seconds per seed on the RTX 3090 Ti with the kit's library, which was used from 1280 tokens until the 2 x 128 build (AlphaFold 3 weights, fast mode, 3 seeds, row off against on, interleaved twice; the off column reproduces the table above): 3.68 / 3.69 at 256, 9.75 / 9.93 at 512, 20.87 / 21.11 at 768, 36.2 / 36.5 at 1024, 62.8 / 62.1 at 1280, 98.0 / 87.2 at 1536 tokens (the rows below 1280 are the row switched on without the threshold). Output differs from the Pallas row at bf16 rounding (largest difference 7.8e-3 on unit-variance inputs).

### Compute capability 9.0 and 8.0: H100 and A100

The kit was written for these cards: it has their tile tables and compiled kernels, and the default lever set already ran on top of them. Each was profiled and tuned from that starting point (the compiled kit kernels serving), by the same rule as the desktop cards: a lever or setting is taken where it gains 2 % per seed in both passes at one size and no size is more than 1 % slower; where the speed is the same the entry stays with the kit. AlphaFold 3 weights, synthetic inputs, 3 seeds, off / on run twice.

**NVIDIA H100 PCIe (compute capability 9.0, 80 GB, 114 SMs).** Seconds per seed:

| Tokens | 64 | 128 | 256 | 512 | 1024 | 1536 | 2048 | 2560 | 3072 |
|---|---|---|---|---|---|---|---|---|---|
| kit levers only | 1.23 | 1.57 | 2.58 | 6.02 | 19.85 | 46.45 | 88.40 |  |  |
| defaults without the entry | 0.52 | 0.75 | 1.43 | 4.00 | 14.63 | 38.10 | 74.69 | 133.5 | 216.6 |
| with the 9.0 entry | 0.51 | 0.73 | 1.43 | 3.87 | 14.23 | 34.63 | 68.39 | 124.3 | 203.4 |
| entry over defaults | **1.01x** | **1.02x** | **1.00x** | **1.03x** | **1.03x** | **1.10x** | **1.09x** | **1.07x** | **1.06x** |
| entry over kit levers only | 2.41x | 2.14x | 1.81x | 1.56x | 1.39x | 1.34x | 1.29x |  |  |

What was tried (speed-up per pass over the same set without it):

| Candidate | Per seed | In the entry |
|---|---|---|
| `dit_rowshared` | 1.001 / 0.997 at 256, 1.005 / 1.003 at 512, 1.021 / 1.024 at 1024, 1.021 / 1.023 at 1536, 1.022 / 1.022 at 2048 | from 1024 tokens |
| Unroll plan bounded by memory (`1024:full,mem400:full,*:inner`: 3545 tokens on this card) | 1.063 / 1.065 at 1536, 1.056 / 1.056 at 2048; with `dit_rowshared` 1.092 / 1.091 at 1536, 1.080 / 1.078 at 2048 | yes |
| The kit's own launch of the pair transition (`LAUNCH_TRANSITION` empty) | 1.010 / 1.010 at 512, 1.006 / 1.009 at 1024 | yes |
| The kit's own launch of the triangle multiplication (`LAUNCH_TRIMUL` empty) | 0.997 / 0.996 at 512, 0.997 / 0.996 at 1024 | yes (the same speed: stay with the kit) |
| `dit_gemm`, the whole table of the tile sweep | 0.976 / 0.895 at 64, 0.958 / 0.950 at 128, 1.001 / 0.992 at 256, 1.029 / 1.032 at 512, 1.002 / 1.004 at 1024, 0.999 / 1.000 at 1536, 1.001 / 1.000 at 2048 | no |
| `dit_gemm`, only the cells that gain per seed (cells for sizes in between, alone: 1.028 / 1.027 at 384, 1.001 / 1.003 at 768) | see the table above at 257-512 tokens | 257-512 tokens |
| Atom key windows read in place (`ATOM_KEYS=window`) | 1.013 / 0.979 at 256, 1.011 / 1.011 at 512, 1.005 / 1.008 at 1024, 1.002 / 1.003 at 2048 | no |
| 128-wide query block of the row-shared attention (`LAUNCH_ROWATTN bq=128`) | 1.004 / 0.980 at 256, 0.998 / 0.998 at 512, 0.999 / 1.003 at 1024, 1.000 / 1.000 at 2048 | no |
| Pallas rows instead of the kit's compiled triangle attention | 1.035 / 1.022 at 64, 1.005 / 1.007 at 128, 0.988 / 0.992 at 256, 0.921 / 0.925 at 512, 0.830 / 0.834 at 1024 | no |
| Pallas rows instead of the kit's compiled triangle multiplication | 1.019 / 0.996 at 64, 0.925 / 0.984 at 128, 0.963 / 0.971 at 256, 0.927 / 0.927 at 512, 0.916 / 0.915 at 1024 | no |

On the 25 real inputs (128-1216 tokens, 2 seeds x 5 samples) the entry is 1.52x faster than the kit levers alone (1.58x on the 13 inputs with a mean pLDDT of 80 or more); the median CA deviation on those is 0.04 A against 0.53 A between two seeds of the reference, and no input deviates more than its seeds differ.

OpenFold3 weights on the ColabFold build (fullFold CLI, seconds per seed, median of the steady seeds):

| Tokens | 64 | 128 | 256 | 512 | 1024 | 1536 | 2048 |
|---|---|---|---|---|---|---|---|
| default levers before that | 1.10 | 1.20 | 1.99 | 4.88 | 16.24 | 38.43 | 74.31 |
| package defaults | 0.79 | 0.80 | 1.46 | 4.09 | 14.83 | 37.02 | 73.19 |
| with the 9.0 entry | below | below | 1.45 | 3.94 | 14.34 | 35.68 | 70.71 |
| defaults over the levers as they were | 1.39x | 1.50x | 1.37x | 1.19x | 1.10x | 1.04x | 1.02x |
| entry over defaults (same chain) | below | below | 1.02x | 1.04x | 1.03x | 1.04x | 1.03x |

At 64 and 128 tokens the comparison was repeated in four passes: 64 tokens 0.75-0.90 s without and 0.74-0.87 s with the entry (medians 0.87 and 0.76 s); 128 tokens 0.88-1.26 s without and 0.87-1.21 s with the entry (medians 1.20 and 1.04 s). Identical runs of this card differ by 10 % and more at these sizes, so the effect of the entry there is not resolved.

Two things did not carry over from the desktop cards. The tile sweep for the diffusion transformer's products found a faster tile for most row counts, each 1.1-1.8x per call, but with all of them the model was 3-5 % slower per seed at 64 and 128 tokens and no faster above 512: on this card a per-call gain says little about the seed, so the table keeps only the cells whose size gains per seed. And the portable Pallas rows are 8-17 % slower than the kit's compiled triangle kernels from 512 tokens, so the compiled kernels serve at every size.

**NVIDIA A100-SXM4-40GB (compute capability 8.0, 40 GB, 108 SMs).** Seconds per seed:

| Tokens | 64 | 128 | 256 | 512 | 1024 | 1536 | 2048 | 2304 | 2560 | 2816 |
|---|---|---|---|---|---|---|---|---|---|---|
| kit levers only | 1.67 | 2.32 | 4.06 | 9.32 | 32.52 | 78.36 | 160.55 |  |  |  |
| defaults without the entry | 0.74 | 1.15 | 2.29 | 6.07 | 22.29 | 57.13 | 109.29 | 150.1 | 195.0 | 246.8 |
| with the 8.0 entry | 0.74 | 1.13 | 2.25 | 5.97 | 21.66 | 52.52 | 101.66 | 140.3 | 191.1 | 241.8 |
| entry over defaults | **1.00x** | **1.02x** | **1.02x** | **1.02x** | **1.03x** | **1.09x** | **1.08x** | **1.07x** | **1.02x** | **1.02x** |
| entry over kit levers only | 2.26x | 2.05x | 1.81x | 1.56x | 1.50x | 1.49x | 1.58x |  |  |  |

What was tried (speed-up per pass over the same set without it):

| Candidate | Per seed | In the entry |
|---|---|---|
| `dit_rowshared` | 1.011 / 1.021 at 256, 1.006 / 1.004 at 512, 1.030 / 1.030 at 1024, 1.024 / 1.024 at 1536, 1.024 / 1.024 at 2048 | from 1024 tokens |
| Unroll plan bounded by memory (`1024:full,mem400:full,*:inner`: 2494 tokens on this card) | 1.058 / 1.059 at 1536, 1.050 / 1.050 at 2048; with `dit_rowshared` 1.085 / 1.086 at 1536, 1.075 / 1.076 at 2048 | yes |
| The kit's own launch of the pair transition (`LAUNCH_TRANSITION` empty) | 1.003 / 1.003 at 512, 0.991 / 1.000 at 1024 | yes |
| The kit's own launch of the triangle multiplication (`LAUNCH_TRIMUL` empty) | 1.004 / 0.999 at 512, 1.003 / 0.995 at 1024 | yes (the same speed: stay with the kit) |
| `dit_gemm`, the whole table of the tile sweep | 0.997 / 0.995 at 64, 1.018 / 0.980 at 128, 1.021 / 1.018 at 256, 1.023 / 1.022 at 512, 1.004 / 1.005 at 1024, 1.004 / 0.998 at 1536, 1.000 / 1.000 at 2048 | no |
| `dit_gemm`, only the cells that gain per seed | see the table above at 65-512 tokens | 65-512 tokens |
| Atom key windows read in place (`ATOM_KEYS=window`) | 1.011 / 1.020 at 256, 1.015 / 1.011 at 512, 1.005 / 1.005 at 1024, 1.003 / 1.003 at 2048 | no |
| 128-wide query block of the row-shared attention (`LAUNCH_ROWATTN bq=128`) | 1.005 / 1.004 at 256, 1.003 / 1.004 at 512, 1.001 / 1.000 at 1024, 1.000 / 0.997 at 2048 | no |
| Pallas rows instead of the kit's compiled triangle attention | 1.019 / 1.019 at 64, 1.009 / 1.006 at 128, 0.986 / 0.992 at 256, 0.937 / 0.943 at 512, 0.882 / 0.882 at 1024 | no |
| Pallas rows instead of the kit's compiled triangle multiplication | 1.001 / 1.003 at 64, 0.999 / 1.000 at 128, 1.012 / 1.011 at 256, 1.002 / 1.000 at 512, 0.999 / 1.000 at 1024 | no |

On the 25 real inputs (128-1216 tokens, 2 seeds x 5 samples) the entry is 1.61x faster than the kit levers alone (1.64x on the 13 inputs with a mean pLDDT of 80 or more); the median CA deviation on those is 0.08 A against 0.53 A between two seeds of the reference, and no input deviates more than its seeds differ.

OpenFold3 weights on the ColabFold build (fullFold CLI, seconds per seed, median of the steady seeds):

| Tokens | 64 | 128 | 256 | 512 | 1024 | 1536 | 2048 |
|---|---|---|---|---|---|---|---|
| default levers before that | 1.31 | 1.74 | 3.06 | 7.33 | 24.39 | 57.35 | 109.76 |
| package defaults | 0.84 | 1.17 | 2.28 | 6.06 | 22.38 | 55.37 | 107.77 |
| with the 8.0 entry | 0.85 | 1.15 | 2.24 | 6.00 | 21.81 | 54.01 | 105.56 |
| defaults over the levers as they were | 1.55x | 1.49x | 1.34x | 1.21x | 1.09x | 1.04x | 1.02x |
| entry over defaults (same chain) | 1.00x | 1.02x | 1.02x | 1.01x | 1.03x | 1.03x | 1.02x |

### Compute capability 10.0: B200

The kit has a tile table for this capability, but its compiled triangle-attention and triangle-multiplication kernels are sm_80 and sm_90a code and do not load on it, so with the kit's levers alone the pair stack runs on the portable (Pallas) rows; at the large sizes that is slower on a B200 than the kit's levers on an H100 SXM5 (last table of this section). The entry was profiled on one NVIDIA B200 (183 GB, 148 SMs), by the same rule as the other cards and with both weights: a lever or setting is taken where it gains 2 % per seed in both passes at one size and no size is more than 1 % slower. Synthetic inputs, 2 seeds after the compiling one up to 1024 tokens and 1 above; up to 1024 tokens the two rows that the entry separates were run twice and the table has the mean.

AlphaFold 3 weights, seconds per seed:

| Tokens | 64 | 128 | 256 | 512 | 1024 | 1536 | 2048 | 3072 | 4096 | 5120 | 6144 | 7168 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| native (`--mode off`) | 1.18 | 1.60 | 2.46 | 5.75 | 19.92 | 46.91 | 91.59 | 247.8 | 532.8 | 996.6 |  |  |
| kit levers only (`--no-extra`) | 0.84 | 1.01 | 1.60 | 3.80 | 13.27 | 30.19 | 66.70 | 174.9 | 384.7 | 754.3 | 1208.3 | 1858.1 |
| defaults without the entry | 0.42 | 0.53 | 1.00 | 2.57 | 10.01 | 25.62 | 56.64 | 155.3 |  |  |  |  |
| with the 10.0 entry (fast mode) | 0.41 | 0.50 | 0.87 | 2.18 | 7.62 | 18.15 | 35.84 | 102.5 | 218.4 | 404.7 | 684.7 | 1061.8 |
| entry over defaults | **1.02x** | **1.07x** | **1.14x** | **1.18x** | **1.31x** | **1.41x** | **1.58x** | **1.51x** |  |  |  |  |
| entry over kit levers only | 2.04x | 2.03x | 1.84x | 1.75x | 1.74x | 1.66x | 1.86x | 1.71x | 1.76x | 1.86x | 1.76x | 1.75x |
| entry over native | 2.86x | 3.24x | 2.81x | 2.64x | 2.61x | 2.58x | 2.56x | 2.42x | 2.44x | 2.46x |  |  |

OpenFold3 weights on the ColabFold build (fullFold CLI), seconds per seed:

| Tokens | 64 | 128 | 256 | 512 | 1024 | 1536 | 2048 | 3072 | 4096 | 5120 | 6144 | 7168 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| native (`--mode off`) | 1.30 | 1.70 | 2.56 | 6.01 | 20.75 | 50.11 | 95.15 | 259.3 | 541.8 | 1016.0 |  |  |
| kit levers only (`--no-extra`) | 0.97 | 1.16 | 1.79 | 4.22 | 14.48 | 32.70 | 71.11 | 185.3 | 399.8 | 780.6 | 1245.5 | 1909.4 |
| defaults without the entry | 0.50 | 0.59 | 1.04 | 2.67 | 10.43 | 25.89 | 57.44 | 154.6 |  |  |  |  |
| with the 10.0 entry (fast mode) | 0.48 | 0.52 | 0.91 | 2.21 | 7.69 | 18.54 | 36.72 | 103.9 | 222.4 | 411.7 | 684.4 | 1116.1 |
| entry over defaults | **1.04x** | **1.14x** | **1.14x** | **1.21x** | **1.36x** | **1.40x** | **1.56x** | **1.49x** |  |  |  |  |
| entry over kit levers only | 2.02x | 2.23x | 1.97x | 1.91x | 1.88x | 1.76x | 1.94x | 1.78x | 1.80x | 1.90x | 1.82x | 1.71x |
| entry over native | 2.73x | 3.27x | 2.82x | 2.72x | 2.70x | 2.70x | 2.59x | 2.50x | 2.44x | 2.47x |  |  |

The ladder was run to 5120 tokens in every configuration, and to 7168 tokens with the kit's levers and in fast mode; the card's largest size was not sought. Above 5315 tokens the unroll plan for this card's memory is the inner loop only, and 7168 tokens is above the bound on the resident token logits of the OpenFold3 build (7081 tokens on this card), so in that run the token transformer's pair logits are not kept resident. "Defaults without the entry" is the same package with the 10.0 entry removed from `gpu_profiles.json` (`--gpu-profile default` is not that: it keeps the capability's attention rows and `dit_gemm` table).

What was tried (speed-up per pass over the same set without it; the starting point was the package defaults with the sm_100 attention row from 400 tokens):

| Candidate | Per seed (AlphaFold 3; OpenFold3) | In the entry |
|---|---|---|
| The kit's sm_80 CUDA triangle-attention kernel (`cuda_80`) compiled for sm_100, from 400 tokens, over the defaults without an entry | 1.073 / 1.074 / 1.069 / 1.065 at 512; OpenFold3 1.073 / 1.070 / 1.065 / 1.065 at 512; first pass 1.183 at 1024 (AlphaFold 3), 1.186 at 1024 (OpenFold3) | from 256 tokens |
| That row from 256 instead of 384 tokens (the entry as a whole) | 1.046 at 256, 1.010 at 320; OpenFold3 1.051 at 256, 1.011 at 320 | 256 |
| Its 2 x 64 tile (three CTAs per SM) against the kit's 4 x 64, the row serving from 64 tokens | 1.028 / 1.011 at 256, 1.039 / 1.051 at 320, 1.018 / 1.019 at 384, 1.031 / 1.036 at 448, 1.010 / 1.002 at 512, 1.003 / 1.000 at 768; OpenFold3 1.023 / 1.030 at 256, 1.046 / 1.044 at 320, 1.013 / 1.010 at 384, 1.038 / 1.042 at 448, 1.004 / 1.006 at 512, 1.002 / 1.002 at 768 | yes, up to 1280 tokens |
| Up to 200 tokens: no CUDA row and tokamax's Triton attention first, as without an entry, over the CUDA row's fallback | 1.012 / 1.046 / 1.038 at 64, 1.053 / 1.057 / 1.059 at 128, 1.091 / 1.098 / 1.093 at 192; OpenFold3 1.041 / 1.061 / 1.032 at 64, 1.012 / 1.109 / 1.016 at 128, 1.046 / 1.051 / 1.056 at 192 | yes |
| `dit_gemm`, only the SwiGLU cells | 1.006 / 1.004 at 64, 1.043 / 1.045 at 128, 1.069 / 1.071 at 192, 1.065 / 1.071 at 256, 1.044 / 1.046 at 384, 1.044 / 1.040 at 512, 1.037 / 1.032 at 768, 1.007 / 1.006 at 1024; OpenFold3 1.016 / 0.989 at 64, 1.085 / 1.142 at 128, 1.046 / 1.054 at 192, 1.066 / 1.064 at 256, 1.044 / 1.050 at 384, 1.035 / 1.045 at 512, 1.037 / 1.032 at 768, 1.006 / 1.006 at 1024 | 65-768 tokens |
| The same table on the final set (the entry over the entry without the table; one pass over the mean of two) | 0.995 at 64, 1.057 at 128, 1.037 at 192, 1.074 at 256, 1.048 at 384, 1.041 at 512, 1.035 at 768, 0.996 at 1024; OpenFold3 1.006 at 64, 1.051 at 128, 1.032 at 192, 1.053 at 256, 1.044 at 384, 1.043 at 512, 1.034 at 768, 1.001 at 1024 | yes |
| `dit_gemm`, the whole table of the tile sweep | 0.939 / 0.946 at 64, 0.984 / 0.999 at 128, 1.030 / 1.023 at 192, 1.045 / 1.039 at 256, 1.038 / 1.033 at 512, 0.999 / 0.996 at 1024; OpenFold3 0.944 / 0.954 at 64, 1.089 / 0.944 at 128, 1.013 / 1.003 at 192, 1.045 / 1.037 at 256, 1.037 / 1.035 at 512, 1.002 / 0.999 at 1024 | no |
| `dit_rowshared` | 1.015 / 1.015 at 256, 1.043 / 1.038 at 384, 1.021 / 1.024 at 512, 1.045 at 768, 1.018 / 1.019 at 1024, 1.020 / 1.021 at 2048, 1.017 at 3072; OpenFold3 1.017 / 1.019 at 256, 1.039 / 1.038 at 384, 1.022 / 1.028 at 512, 1.043 at 768, 1.017 / 1.018 at 1024, 1.020 / 1.020 at 2048, 1.016 at 3072; on top of the entry's other parts 1.010 at 64, 1.001 at 128, 1.014 at 192, 1.019 at 256; OpenFold3 1.020 at 64, 0.985 at 128, 1.006 at 192, 1.014 at 256 | from 256 tokens |
| Unroll plan bounded by memory (`1024:full,mem400:full,*:inner`: 5315 tokens on this card) | 1.047 / 1.047 at 1280, 1.039 / 1.039 at 1536, 1.032 / 1.033 at 2048, 1.022 at 3072; OpenFold3 1.003 at 1280, 1.001 at 1536, 1.002 at 2048, 1.000 at 3072 | yes |
| The kit's own launch of the pair transition (`LAUNCH_TRANSITION` empty) | 1.005 at 256, 0.999 / 0.994 at 512, 0.997 / 0.995 at 1024, 0.994 at 2048; OpenFold3 1.022 at 256, 1.020 / 1.023 at 512, 1.028 / 1.027 at 1024, 1.019 at 2048 | yes |
| The kit's own launch of the triangle multiplication (`LAUNCH_TRIMUL` empty) | 0.995 at 512, 0.992 at 1024, 0.996 at 2048; OpenFold3 0.997 at 512, 0.992 at 1024, 0.997 at 2048 | no |
| Both launches the kit's own | 0.994 / 0.994 at 256, 0.994 / 0.994 at 512, 0.991 / 0.988 at 1024, 0.995 / 0.993 at 2048; OpenFold3 1.017 / 1.012 at 256, 1.017 / 1.019 at 512, 1.025 / 1.021 at 1024, 1.020 / 1.018 at 2048 | no |
| Atom key windows read in place (`ATOM_KEYS=window`) | 1.002 at 256, 1.006 at 512, 1.005 at 1024, 1.001 at 2048; OpenFold3 1.012 at 256, 1.005 at 512, 1.003 at 1024, 1.001 at 2048 | no |
| 128-wide query block of the row-shared attention (`LAUNCH_ROWATTN bq=128`) | 0.995 at 256, 0.999 at 512, 1.000 at 1024, 1.000 at 2048; OpenFold3 1.002 at 256, 1.002 at 512, 0.999 at 1024, 1.000 at 2048 | no |
| The kit's sm_90a CUDA kernel with the TMA ring (`cuda_sm90a`) compiled for sm_100, ahead of `cuda_80` from 256 tokens, over the entry with `cuda_80` alone | 0.987 / 1.001 / 0.990 / 0.994 at 256, 0.991 at 320, 1.014 / 1.015 / 1.012 / 1.013 at 384, 1.013 at 448, 1.032 / 1.025 / 1.034 / 1.031 at 512, 1.071 / 1.065 at 768, 1.094 / 1.093 / 1.090 / 1.094 / 1.095 at 1024, 1.163 / 1.157 / 1.157 / 1.155 / 1.158 at 2048, 1.173 at 3072; OpenFold3 0.997 / 1.003 / 0.994 / 1.001 at 256, 0.999 at 320, 1.009 / 1.014 / 1.016 / 1.009 at 384, 1.015 at 448, 1.032 / 1.031 / 1.035 / 1.029 at 512, 1.065 / 1.062 at 768, 1.091 / 1.090 / 1.089 / 1.087 / 1.090 at 1024, 1.159 / 1.157 / 1.151 / 1.152 / 1.155 at 2048, 1.170 at 3072 | from 384 tokens |

The entry has two triangle-attention rows, both kernels of the kit compiled for sm_100 by af3-faster (`bin/cuda/sm_100`, nvcc 13.4). From 384 tokens the row is `cuda_sm90a`, the kit's sm_90a kernel with a TMA + mbarrier ring that stages the bias, K and V tiles (`tools/build_triattn_mw_sm100.py`). It uses `mma.sync`, not `wgmma`, so its device code compiles for compute_100 unchanged; the kit's other sm_90a kernel (`triattn_native`, the first row on an H100) is `wgmma` code and cannot be built for this capability. The one change is on the host side: the driver's `cuTensorMapEncodeTiled` is asked for by API version 12.0, so that a library built with a newer toolkit than the driver loads. Behind it is `cuda_80`, the kit's sm_80 kernel (`mma.sync`, `ldmatrix`, a `cp.async` ring; `tools/build_triattn_sm100.py`; nvcc 13.4 gives a 3-4 % faster kernel per call than 12.9 and 13.1 on this card), which serves from 256 to 383 tokens and wherever `cuda_sm90a` refuses a call. `cuda_80` has one change to the kit's geometry, the one the sm_120 build has: up to 1280 tokens the head dim 32 tile is 2 pair rows x 64 queries per CTA, here with three CTAs per SM, instead of 4 x 64; above 1280 tokens the tile is the kit's (per call the two are the same there). The two rows give the same output sum per call at every size and key mask measured, and deviate 0.19 % rms from a float32 reference (bf16 rounding). Up to 200 tokens the attention cell's own first row serves, as it does without an entry (`cells_own_row_to`): the CUDA row's fallback is slower there. tokamax rows are not ranked as later candidates on this capability (`cells_drop_rows`): the provider calls a fallback candidate without its setting, and tokamax's own choice on a B200 is a Mosaic kernel that fails to trace on jax 0.10 (`TypeError` in `load()`).

Per seed, the entry with `cuda_80` alone against the same entry with `cuda_sm90a` ahead of it from 256 tokens (seconds; mean of the passes). The entry takes the row from 384 tokens, which is also the kit's bound for it on 9.0: at 256-320 tokens it gains nothing, and one AlphaFold 3 pass was 1.3 % slower at 256.

| Tokens | AlphaFold 3: `cuda_80` | `cuda_sm90a` | speed-up | OpenFold3: `cuda_80` | `cuda_sm90a` | speed-up | passes (old / new) |
|---|---|---|---|---|---|---|---|
| 256 | 0.87 | 0.88 | 0.99x | 0.90 | 0.91 | 1.00x | 4 / 4; 4 / 4 |
| 320 | 1.35 | 1.36 | 0.99x | 1.39 | 1.39 | 1.00x | 1 / 1; 1 / 1 |
| 384 | 1.42 | 1.40 | 1.01x | 1.45 | 1.43 | 1.01x | 4 / 4; 4 / 4 |
| 448 | 2.16 | 2.13 | 1.01x | 2.21 | 2.17 | 1.02x | 1 / 1; 1 / 1 |
| 512 | 2.25 | 2.19 | 1.03x | 2.29 | 2.22 | 1.03x | 4 / 4; 4 / 4 |
| 768 | 4.53 | 4.24 | 1.07x | 4.57 | 4.30 | 1.06x | 2 / 2; 2 / 2 |
| 1024 | 8.31 | 7.60 | 1.09x | 8.38 | 7.69 | 1.09x | 4 / 5; 4 / 5 |
| 1280 | 13.50 | 12.12 | 1.11x | 13.58 | 12.21 | 1.11x | 1 / 1; 1 / 1 |
| 1536 | 20.69 | 18.15 | 1.14x | 21.02 | 18.54 | 1.13x | 1 / 1; 1 / 1 |
| 2048 | 41.58 | 35.91 | 1.16x | 42.52 | 36.82 | 1.15x | 3 / 5; 3 / 5 |
| 2560 | 76.65 | 66.01 | 1.16x | 77.53 | 66.90 | 1.16x | 1 / 1; 1 / 1 |
| 3072 | 120.3 | 102.5 | 1.17x | 121.6 | 103.9 | 1.17x | 1 / 1; 1 / 1 |
| 4096 | 260.2 | 218.4 | 1.19x | 263.1 | 222.4 | 1.18x | 1 / 1; 1 / 1 |
| 5120 | 479.3 | 404.7 | 1.18x | 482.6 | 411.7 | 1.17x | 1 / 1; 1 / 1 |
| 6144 | 808.4 | 684.7 | 1.18x | 804.5 | 684.4 | 1.18x | 1 / 1; 1 / 1 |
| 7168 | 1247.2 | 1061.8 | 1.17x | 1304.8 | 1116.1 | 1.17x | 1 / 1; 1 / 1 |

The tile of `cuda_sm90a` is the kit's (3 pair rows x 128 queries per CTA, ring depth 4). Per call over it at 256 / 512 / 1024 / 2048 / 3072 tokens (above 1 = slower): 3 rows with ring depth 3 1.01 / 1.00 / 1.00 / 1.00 / 1.00; 4 rows with depth 3 1.03 / 1.03 / 1.05 / 1.05 / 1.06; 2 rows with depth 2 1.11 / 1.52 / 1.77 / 1.85 / 2.00; 4 rows with depth 4 and 3 rows with depth 5 do not fit the 227 KB of shared memory.

Kernels on the Blackwell tensor-core path (`tcgen05.mma` with tensor memory) were written and measured as well, four variants, all correct: none was faster than `cuda_80` from 512 tokens (1024 tokens: 4.4 against 3.9 ms per call with a random key mask), and `cuda_sm90a` is faster again. Staging the keys from global to shared memory and the softmax bound this kernel, not tensor-core throughput; the staging is what the TMA ring of `cuda_sm90a` does better. A compiled triangle multiplication for sm_100 (the kit's `trimul_xla` sources) was at most 0.3 % faster per seed than the Pallas row and is not shipped. The pair-transition launch splits by weights: the kit's own launch is the same with AlphaFold 3 weights and 2-3 % faster with OpenFold3 weights, so the entry takes it; for the triangle multiplication the package's launch stays.

On the 25 real inputs (128-1216 tokens, AlphaFold 3 weights, 2 seeds x 5 samples) the entry is 1.61x faster than the kit levers alone (1.65x on the 13 inputs with a mean pLDDT of 80 or more); the median CA deviation on those is 0.06 A against 0.53 A between two seeds of the reference, and no input deviates more than its seeds differ.

B200 against H100 SXM5 (seconds on the H100 over seconds on the B200; the H100 runs its 9.0 entry and the kit's compiled sm_90a kernels):

| B200 over H100 SXM5 | 256 | 512 | 1024 | 2048 | 3072 | 4096 |
|---|---|---|---|---|---|---|
| AlphaFold 3, native | 1.52x | 1.78x | 1.45x | 1.40x | 1.32x | 1.28x |
| AlphaFold 3, kit levers only | 1.21x | 1.08x | 0.96x | 0.84x | 0.90x | 0.87x |
| AlphaFold 3, fast mode | 1.20x | 1.23x | 1.24x | 1.25x | 1.26x | 1.34x |
| OpenFold3, native | 1.51x | 1.73x | 1.48x | 1.43x | 1.33x | 1.31x |
| OpenFold3, kit levers only | 1.23x | 1.15x | 1.05x | 0.92x | 0.95x | 0.93x |
| OpenFold3, fast mode | 1.17x | 1.22x | 1.24x | 1.25x | 1.28x | 1.29x |

A B200 is not twice an H100 for this model. The native build is 1.28-1.78x faster (OpenFold3 1.31-1.73x), fast mode 1.20-1.34x (1.17-1.29x). The likely reason, from the kernel measurements above: the pair stack's kernels are bound by memory traffic and the softmax, which follow the SM count and the memory bandwidth more than tensor-core throughput.

### One lever set for every GPU

The lever set is the same on every card except compute capability 8.0, 8.6, 8.9, 9.0, 10.0, 12.0 and 12.1, which add `dit_rowshared` from a measured size on (1024 / 512 / 1024 / 640 / 256 / 1280 / 640 tokens), and so are its settings, apart from kernel launch settings, the unroll plan, the atom key mode, the `dit_gemm` tiles measured per GPU generation and the settings for token counts between multiples of 64, which are on where they were measured (8.9 and 12.0). Nothing is selected by card model: where cards of one generation want different tiles (`dit_gemm`), the table is keyed by the number of streaming multiprocessors the driver reports, and a card that was not measured takes the nearest one. `af3_faster/gpu_profiles.json` has three parts:

* `defaults`: the levers and their settings.
* `compute_capability`: what belongs to a GPU generation, keyed by CUDA compute capability. That is kernel tile rows (`tiles_from` another capability, its own measured `tiles`, or both), or a setting measured to differ on that generation (merged over the defaults). The entries are 8.6 (tile rows measured on the RTX 3090 Ti, the unroll plan bounded by memory, `dit_rowshared` from 512 tokens, the kit's CUDA triangle-attention row from 400 and the atom key windows read in place), 8.9 (the same unroll plan, `dit_rowshared` from 1024 tokens, the CUDA row from 400, the key windows read in place and the masked last tile at token counts between multiples of 64), 12.0 (the query block of the row-shared attention core, the same unroll plan, `dit_rowshared` from 1280 tokens, af3-faster's 2 x 128 build of the CUDA row from 256 and the masked last tile at token counts between multiples of 64) and 12.1 (NVIDIA GB10: the 12.0 table with rows measured on the card, the same settings, `dit_rowshared` from 640 tokens and the CUDA row from 960). 8.0 (NVIDIA A100-SXM4-40GB: the same unroll plan, `dit_rowshared` from 1024 tokens, the kit's own launch of the transition and triangle-multiplication kernels, and a `dit_gemm` table for 65-512 tokens; it also names the CUDA row). 9.0 (NVIDIA H100 PCIe: the same unroll plan, `dit_rowshared` from 640 tokens, the kit's own launch of the transition and triangle-multiplication kernels, and a `dit_gemm` table for 257-512 tokens). 10.0 (NVIDIA B200: af3-faster's sm_100 builds of the kit's two CUDA triangle-attention rows, `cuda_sm90a` from 384 tokens and `cuda_80` from 256, the same unroll plan, `dit_rowshared` from 256 tokens, the kit's own launch of the pair-transition kernel, and a `dit_gemm` table for 65-768 tokens). 8.0, 8.6, 8.9, 9.0, 10.0 and 12.0 carry `dit_gemm` tile tables by SM count (108 on 8.0; 84 on 8.6; 46, 56, 66 and 128 on 8.9; 114 on 9.0; 148 on 10.0; 84 and 170 on 12.0); a capability without one (12.1) runs cuBLAS and tokamax's own tile as before. On 12.1 the table of the tile sweep was measured per seed on the GB10 and gained nothing at 64-1024 tokens, so that capability has none.
* `validated_builds`: the levers ported to each AlphaFold 3 build (`alphafold3 3.0.4` and `3.0.5`, `alphafold3-colabfold 3.1.7` to `3.1.21`). On any other build they are skipped with a log line; `AF3_FASTER_EXTRA_FORCE=1` overrides.

| Setting | Default | Meaning |
|---------|---------|---------|
| `UNROLL` | `1024:full,*:inner`; `1024:full,mem400:full,*:inner` on compute capability 8.0, 8.6, 8.9, 9.0, 10.0, 12.0 and 12.1 | Unroll plan: `<max tokens>:<mode>` entries, first match wins. Modes `full`, `inner` (the nested stacks only), `p<outer>-<inner>` (partial) and `off`. Above 1024 tokens the fully unrolled program keeps every block's pair logits resident at once (about 6 GB at 2048 tokens), so only the nested stacks are unrolled there. A bound `mem<k>` is `k * sqrt(GiB)` tokens, with the GiB XLA may use on the card (its memory times the client memory fraction). On 8.6 and 8.9 `mem400` unrolls fully up to 1547 tokens on a 16 GB card and 1915 on a 24 GB card (fullFold's memory fraction): 1.04-1.05x per seed at 1088-1856 tokens on the RTX 3090 Ti and RTX 4070 Ti SUPER, deviation on 12 real-input runs of 1088-2240 tokens 0.00-0.17 A against 0.34-39 A between seeds. Without the bound the largest bucket of either card runs out of memory (2304 and 1664 tokens). The bound is taken from the memory XLA may allocate on the first GPU, not from what is free at that moment: on a card shared with another process, cap it (`mem400max1536`) or set a plan. Not measured on the other capabilities. With OpenFold3 weights (models with per-block pair layer norm) the plan is not used: full unroll gave at most 1.011x at 128-1024 tokens and 0.98-1.00x at 1152-2112 tokens on nine cards (8.6, 8.9, 12.0, 12.1), the first seed takes 2-13 s longer, and the fully unrolled 2112-token program ran out of host memory on the GB10. Those models run the nested stacks only (`*:inner`) at every size; a plan set through `AF3_FASTER_UNROLL` is used as given. |
| `ATOM_KEYS` | `proj`; `window` on compute capability 8.6 and 8.9 | `proj` (LayerNorm and projections per atom, the projected keys and values gathered into the 32 x 128 windows), `window` (the same, but the attention kernel reads each subset's key window in place from the per-atom keys and values; bit-identical to `proj`), `ln` (LayerNorm per atom, projections on the gathered window as stock) or `off`; also accepts a plan like `UNROLL`. |
| `ATOM_ROWS` | `9,12,18` | `atom_rows`: atoms per token the flat atom list may be sized to, smallest first; the first one that holds the input's atoms is used, else the stock 24. `off` keeps the stock list. |
| `MSA_ROWS` | `64,512` | `msa_rows`: row counts the padded MSA features may be cropped to; an alignment deeper than the last one keeps the stock padding. `off` keeps it always. |
| `LOGITS_HOIST_WHEN` | `full` | `token_logits_hoist` (not a default lever): `full` hoists the token transformer's pair logits only where the diffusion step is fully unrolled (no extra memory there), `always` at every size up to `LOGITS_HOIST_MAX_GB` (default 8). Under the fully unrolled step it is skipped above 1708 tokens (see [Padding that was computed](#padding-that-was-computed-atom-rows-and-msa-rows)). |
| `LAUNCH_TRIMUL` | `t1=64,w1=8`; empty on compute capability 8.0 and 9.0 | Tile and warps of the triangle-multiplication prologue. An empty value is the kit's own launch of the kernel (measured the same or 1 % faster there, so the entry stays with the kit). |
| `LAUNCH_TRANSITION` | `t=128,num_warps=8,num_stages=1`; empty on compute capability 8.0, 9.0 and 10.0 | Tile, warps and pipeline stages of the pair-transition kernel; on 12.0 also `t1=16,r1=1024,t2=32,r2=4096`: the residual kernel of the pair stack takes the row tile `t<i>` for a call of up to `r<i>` rows (i from 1 to 3), so a 32-token pair grid (1024 rows) runs on 16-row tiles and a 64-token one on 32-row tiles, where the 128-row tile leaves fewer programs than the card has SMs (RTX 5090: 1.03-1.04x per seed at 32 and 64 tokens, the same output; RTX 4090: 1.00x, not set). An empty value is the kit's own launch of the kernel (measured the same or 1 % faster on 8.0 and 9.0, so the entry stays with the kit; on 10.0 the same with AlphaFold 3 weights and 2-3 % faster with OpenFold3 weights). |
| `LAUNCH_ROWATTN` | unset; `bq=128` on compute capability 12.0, `bq=128,bq1=64,n1=960` on 12.1 | Launch of the row-shared triangle-attention core: query block (`bq`; where it does not divide the token count the kernel masks the short last block, `AF3_FASTER_ROWATTN_BQ_EXACT=1` falls back to 64 there), rows per program (`rows`, `group_rows`), `num_warps`, `num_stages`. `bq1` / `n1`: the query block at a token count that 64 does not divide, up to `n1` tokens (NVIDIA GB10: the 64-wide block at the buckets between multiples of 64 from 544 to 928 tokens, 1.02-1.11x per seed over the 128-wide one there, the same output). The key block sets the summation order and is not a setting. |
| `LAUNCH_TRIMUL_PAD` | unset; `608-695=704` on compute capability 12.1 | `<tokens>=<length>` or `<first tokens>-<last tokens>=<length>` entries, comma-separated, the first that covers the token count wins: the length of the summed axis of the triangle multiplication's batched product (the `cd_trimul` row) at those token counts, in place of the next multiple of 8. The two operand planes are zero beyond the pair grid, so a longer summed axis changes no result and the output is bit-identical; it is for a token count at which the card's BLAS takes a slower routine than at a nearby longer axis (NVIDIA GB10: 3.5 ms per product at 672 tokens, 1.9 ms at 704; 1.03-1.05x per seed at the 608-, 640- and 672-token buckets). The length must be a multiple of 8 and at least the last token count of its range. |
| `ROWATTN_TOKENS` | unset; `224-384` on compute capability 12.1 | `<first tokens>-<last tokens>`: a token range in which the row-shared triangle-attention core serves in place of the row the tile table gives (NVIDIA GB10: in place of `cd_triatt`, 1.10-1.16x per seed from 224 to 384 tokens, 0.02-0.05 A from the entry before). The row-shared kernel must be available at the size; unset or empty leaves the table's row. |
| `PAIR_RAGGED` | `0`; `1` on compute capability 8.6, 8.9, 12.0 and 12.1 | Token counts between multiples of 64 (see [Token buckets between multiples of 64](#token-buckets-between-multiples-of-64)): `1` keeps the fused triangle attention at a pair size its 64-wide prologue and epilogue tiles do not divide: the two kernels then take their tiles across the rows of the pair tensor and mask the one short tile at its end (`extra/triattn_flat.py`; bf16 activations, a float32 model keeps the stock module); `0` runs the stock attention module at such a size, as before. Where the fused triangle multiplication is the `fpf_trimul` row, `1` also runs its prologue and epilogue on such tiles at a size the row's own tiles do not divide (`extra/trimul_flat.py`), where the kit's block zero-pads the activation for the call. Nothing changes at a multiple of 64. |
| `DIT_MIN_TOKENS` | `0`; `1024` on compute capability 8.0, `512` on 8.6, `1024` on 8.9, `640` on 9.0, `256` on 10.0, `1280` on 12.0, `640` on 12.1 | Smallest token count at which `dit_rowshared` serves the diffusion attention; below it the kit's kernel does (only read when the lever is on). |
| `LAUNCH_DITATTN` | `rows=1,bq=64,bk=32,num_warps=4,num_stages=2,group_rows=32` | Launch of the `dit_rowshared` lever's kernel (only read when the lever is on). |
| `DITATTN_RAGGED` | `0`; `1` on compute capability 8.6, 8.9, 12.0 and 12.1 | Token counts between multiples of 64: `1` lets `dit_rowshared` serve a size its query or key block does not divide, the kernel masking its short last block; `0` sends such a size to the kit's kernel, as before. Nothing changes at a multiple of 64, and nothing below `DIT_MIN_TOKENS`. |
| `COND_MERGE_MAX_TOKENS` | `512` | Largest token count at which `dit_cond_merge` merges the conditioning projections. |
| `LAUNCH_DITGEMM` | unset (the capability's tile table) | One tile `bm=..,bn=..,bk=..,num_warps=..,num_stages=..` for every GEMM of `dit_gemm`, whatever the size (experiments). |
| `DITGEMM_MAX_TOKENS` | unset (the tile table decides) | Largest token count `dit_gemm` serves. |
| `DITGEMM_RAGGED` | `0`; `1` on compute capability 8.6, 8.9 and 12.0 | Token counts between multiples of 64: `1` keeps a 64-row tile for the products of `dit_gemm` where 64 does not divide the rows and masks the short last tile; `0` halves the tile to 32 rows and leaves a row count that 32 does not divide to cuBLAS, as before. Nothing changes at a multiple of 64, except on a tile table with `"rows": "keep"` (8.9, 128 SMs; 8.6, 84 SMs), whose row tiles are then not halved at all. `keep` does that for every table (experiments). |
| `OF3_HOIST_MAX_TOKENS` | `mem540res4.6`; `mem604res8.3,mem540res0.7` on compute capability 8.0; `mem540res0.7` on compute capability 9.0; `mem526res3.2` on compute capability 12.0 | OpenFold3 weights (`of3_logits_hoist`): largest token count whose token-transformer pair logits stay resident for the 200 steps (24 blocks x 16 heads x N^2 float32: 12 GiB at 2816 tokens). Above it the atom logits are still hoisted and the token transformer projects its pair logits in the step, as the build does (`dit_cond_merge` and `dit_flat` step aside with it), which is slower and needs less memory. A token count, or `mem<k>res<r>` for `k * sqrt(GiB - r)` tokens of the memory XLA may use, or several of them separated by commas (the smallest applies); empty: no bound. See [the largest OpenFold3 size](#the-largest-openfold3-size). |
| `TRIMUL_XLA_MIN_DRIVER_MIB` | `800` | Compute capability 9.0, where the kit's compiled triangle multiplication (`trimul_xla`) serves: the least memory, in MiB, that must be left outside XLA's pool (card memory x (1 - `XLA_CLIENT_MEM_FRACTION`)) for that kernel to be used. Below it the kernel is switched off by its own word (`MODEL_OPT_LEVERS_OFF=trimul_xla:native_xla`), the Pallas kernel serves those calls and the log says `PROFILE trimul_xla=off ... reason=driver_memory`. Measured on an H100 (81559 MiB): with 636 MiB left (fraction 0.9922, fullFold's default there) the first 512-token job fails while XLA instantiates its CUDA graphs; with 644 MiB (0.9921) the kit levers run but the default set still fails at 2048 and 4096 tokens; with 816 MiB (0.99) everything runs. The compiled kernel is worth about 2 % per seed with the kit's levers alone and nothing with the extra levers (0.5-1 % slower, 512-2048 tokens, OpenFold3). `0` switches the check off. On a host that is not x86-64 the kernel is switched off the same way whatever the memory: on the aarch64 GH200 the driver rejects the shipped cubins (`cuModuleLoadData: device kernel image is invalid`). |
| `DIT_FLAT_MAX_TOKENS` | unset (no bound) | Largest token count `dit_flat` serves. Whatever this says, it steps aside from 1709 tokens (byte offsets into the logits array reach 2^32 there). |
| `DIT_FLAT_LOGITS_GB` | `6` | `dit_flat` keeps each block's pair logits as an array of its own while twice their size fits in this many GB; above it the step reads them from the stacked array, as before. |
| `DIT_FLAT_RUNTIME_INDEX` | `1` | `dit_flat` takes a block's conditioning terms at a run-time index, so the blocks share their compiled kernels (first-seed time); `0` uses constant indices. The output is the same. |
| `ATOM_NATIVE_HOIST` | `1` | ColabFold tree: `atom_keys` computes the atom blocks' conditioning terms once per sample; `0` leaves them in the step. |
| `ATOM_NATIVE_FLAT` | `1` | ColabFold tree: the atom blocks' step as straight-line code over prepared operands; `0` keeps the layer stack. |
| `FEATURE_MODELS` | `alphafold3,openfold3` | ColabFold tree: the models `msa_rows` and `atom_rows` act for (`all`: every model). |

Every setting can be overridden for one run with `AF3_FASTER_<SETTING>`; an empty value gives a launch setting back to the kit. A value that does not parse (`AF3_FASTER_DIT_MIN_TOKENS=off`, `AF3_FASTER_LAUNCH_ROWATTN=bq=`, an unroll plan with a typo) does not stop the run: it is reported once as `[af3-faster] WARNING AF3_FASTER_<SETTING>=... ignored: <reason>. Using <value> (GPU profile)` and the run continues with the profile's value. A malformed value in a profile file is an error.

Launch settings are tile, warp and stage numbers, and most combinations leave the output bit-identical, but not all: the triangle-attention epilogue (`LAUNCH_TRIATTN`) with a 32-row tile and 16 warps (`t2=32,w2=16`, at any stage count) rounds differently on the RTX 5090 and the GB10, while 32 rows with 8 warps, or 64 rows with 16 warps, do not. It is no faster either. `LAUNCH_TRIMUL_PAD` moves the product to another routine of the card's BLAS, which is free to sum in another order: the one entry set (672 tokens at side 704 on the GB10) gives the same output bit for bit, another size or card may not. Run any new combination against the defaults on one input and compare the output before relying on it. The `AF3X_*` names of the old package are still read.

```bash
af3-faster profiles                  # the defaults, the per-capability entries, and what this machine resolves to
af3-faster --no-extra ...            # kit levers only (fast mode as in 0.2)
af3-faster --extra=pairfuse,template_dedup ...
af3-faster --unroll='512:full,*:inner' ...
af3-faster --gpu-profile=default ... # ignore this capability's entry (for example the 8.6 tile rows)
```

`--gpu-profile=default` (or another capability's name) leaves out everything that was measured on this card's generation: its settings and tile rows, and also its CUDA triangle-attention rows (`triattn_xla`) and its `dit_gemm` tile table, since another capability's binaries and tile counts do not carry over. The levers themselves stay on and run on the defaults.

The same switches as environment variables, for callers that import `af3_faster.install` (fullFold): `AF3_FASTER_EXTRA`, `AF3_FASTER_UNROLL`, `AF3_FASTER_GPU_PROFILE`.

### The CUDA triangle-attention row on 8.9, and ptxas builds

The CUDA row serves the pair-stack triangle attention on compute capability 8.9 from 352 tokens (`triattn_xla` in the 8.9 entry; from 400 tokens on 8.6), with af3-faster's 2 x 128 build of the kit's kernel (`bin/cuda/sm_80_2x128`, see [the 2 x 128 builds](#the-2-x-128-builds-of-the-cuda-row-120-89-86)). With the kit's own library the row paid only from 1408 tokens. Per seed with the kit's library against the default set without it (AlphaFold 3 weights, off / on run twice, 3 seeds):

| Card | 1280 | 1408 | 1536 | 1792 | 2048 | 2304 |
|---|---|---|---|---|---|---|
| RTX 4090 | 1.00x (noise) | 1.085x | 1.106x | 1.13x | 1.140x | runs only with the row |
| RTX 4070 Ti SUPER | 0.97x | 1.00x | 1.00x | 1.01x at 1664, its largest bucket | does not fit | does not fit |
| RTX 4070 SUPER | 0.96x | 1.00x | does not fit | | | |
| RTX 4070 | 0.97x | 1.016x | does not fit | | | |

Hence the kit library's threshold of 1408 tokens: below, it is slower on the 12 GB cards; from 1408 it is neutral on the 12 and 16 GB cards and a gain on the RTX 4090. On real inputs (RTX 4090, 2 seeds) the 1472-token bucket goes from 67.2 to 54.6 s and the 2048-token bucket from 140.2 to 123.0 s, with a CA deviation of 0.44 and 0.73 A against 5.6 and 32 A between seeds. The 128-wide query block of the row-shared core (`LAUNCH_ROWATTN`) changes nothing on 8.6 or 8.9, where that core does not serve the pair attention.

With OpenFold3 weights and every stack unrolled, XLA emits one kernel that copies the 24 blocks' pair logits with constant offsets; ptxas miscompiles it on sm_120 / sm_121 once an offset reaches 2^32 (from 1709 tokens). The dumped kernels alone on the RTX 5090, built at the default optimisation level:

| ptxas | 1664 | 1856-2112 tokens |
|---|---|---|
| 12.8.61, 12.8.93 | correct | wrong output / illegal access |
| 12.9.86 (shipped with JAX's CUDA 12 wheels; also the aarch64 build on the GB10) | correct | wrong output / illegal access |
| 13.0.48, 13.0.88 | correct | wrong output / illegal access |
| 13.5.37 | correct | correct |

`-O0` and the driver's PTX compiler are correct with every build. af3-faster keeps the block index a run-time value so that XLA never builds this kernel (`AF3_FASTER_HOIST_INDEX_BARRIER=0` removes that), and OpenFold3 no longer runs fully unrolled by default.

### The 2 x 128 builds of the CUDA row (12.0, 8.9, 8.6)

On the RTX 5090, 4090 and 3090 Ti the kit's `cuda_80` kernel (`mma.sync` / `ldmatrix` / `cp.async` ring) was profiled against what each card can do, and rebuilt with three source patches (`tools/triattn_patches`, applied to a copy of the kit's `triattn_sm80.cuh` by `tools/build_triattn_variant.py`). The card ceilings, `mma.sync` m16n8k16 bf16 with fp32 accumulate and no memory traffic:

| Card (compute capability) | SMs | Ceiling | Shared memory per SM | Power limit as installed (default / maximum) |
|---|---|---|---|---|
| RTX 5090 (12.0) | 170 | 261 TFLOPS, flat from 8 warps per SM | 102,400 B | 500 W (600 / 600 W) |
| RTX 4090 (8.9) | 128 | 348 TFLOPS | 102,400 B | 400 W (450 / 500 W) |
| RTX 3090 Ti (8.6) | 84 | 174 TFLOPS (147-158 with one exponential and one pack per `mma`) | 102,400 B | 450 W (450 / 480 W) |

The RTX 5090 and 4090 run in-model at their power limit (the 5090 at 499-501 W with the clock at 2.6-2.7 GHz against 3.0 GHz for the kernel alone; the 4090 at 396-413 W). All numbers below were measured at those limits.

What changed in the kernel, and what each step is worth per call at 1024 tokens on the RTX 5090:

| Step | Patch | Per call |
|---|---|---|
| Softmax row sums by arithmetic instead of an `mma.sync` against a column of ones, the bf16 pack moved to the end of the exponentials' phase (exponentials and tensor instructions then interleave in the order ptxas emits) | `p1_early_pack.py` | 6 % |
| Pair bias staged and streamed as bf16 in fragment order (exact for the model's bf16 bias), and two independent CTAs of 2 pair rows x 128 queries per SM (49.5 KB each) instead of one of 4 x 128 | `p2_bf16_bias.py`, geometry flags | 4.6 % (neither alone: bf16 bias on 4 x 128 is 5 % slower) |
| The `cp.async` refill of the next key block issued inside the second phase, after its first tensor group, not behind the per-half barrier | `p3_refill_in_phase.py` (`-DTSI_AT=1`) | 2 % on 12.0; nothing on 8.6 / 8.9, where it is left out |

Two libraries result: `bin/cuda/sm_120_2x128` (12.0, all three patches) and `bin/cuda/sm_80_2x128` (8.6 and 8.9, sm_80 code, the first two). Compute capability 8.0 keeps the kit's library and 12.1 (NVIDIA GB10) the `sm_120` build: neither card was available to measure. Accuracy against a float64 reference is that of the kit's kernel (max error 0.010, RMS 0.0013 over six mask and bias cases at 200 and 512 tokens).

Per call, ms (pair-stack attention, 4 heads x 32; the row a card served it with before / the kit's library / the 2 x 128 build):

| Card | 384 | 512 | 768 | 1024 | 1536 | 2048 |
|---|---|---|---|---|---|---|
| RTX 5090 | 0.211 / - / 0.197 | 0.449 / - / 0.415 | 1.487 / - / 1.268 | 3.319 / - / 2.886 | 11.90 / - / 9.76 | 27.05 / - / 23.06 |
| RTX 4090 | 0.239 / 0.295 / 0.229 | 0.503 / 0.589 / 0.426 | 1.561 / 1.708 / 1.307 | 4.066 / 4.063 / 3.187 | 14.05 / 10.62 / 10.63 | 32.78 / 24.83 / 24.96 |
| RTX 3090 Ti | 0.445 / 0.582 / 0.397 | 0.968 / 1.161 / 0.819 | 3.228 / 3.427 / 2.482 | 7.590 / 7.848 / 5.637 | 25.15 / 19.79 / 18.75 | 60.43 / 46.59 / 46.68 |

Per seed against the default before the build (3 seeds, each side run twice; on 12.0 the row was off, on 8.9 the kit's library served from 1408 tokens and on 8.6 from 1280):

| Card, weights | 512 | 768 | 1024 | 1280 | 1536 | 2048 |
|---|---|---|---|---|---|---|
| RTX 5090, AlphaFold 3 | 3.78 -> 3.74 s (1.01x) | 8.32 -> 8.16 s (1.020x) | 15.07 -> 14.59 s (1.033x) | | 37.73 -> 36.20 s (1.042x) | 75.94 -> 72.15 s (1.052x) |
| RTX 5090, OpenFold3 | | 8.36 -> 8.20 s (1.02x) | 15.20 -> 14.70 s (1.034x) | | 38.81 -> 37.48 s (1.035x) | 78.04 -> 74.18 s (1.052x) |
| RTX 4090, AlphaFold 3 | 4.98 -> 4.83 s (1.032x) | 11.61 -> 10.95 s (1.060x) | 20.76 -> 19.02 s (1.092x) | 35.36 -> 31.82 s (1.111x) | 50.29 -> 50.37 s (1.00x) | |
| RTX 4090, OpenFold3 | 5.05 -> 4.91 s (1.028x) | 11.77 -> 11.17 s (1.053x) | 21.34 -> 19.72 s (1.082x) | 36.08 -> 32.86 s (1.098x) | 53.78 -> 53.69 s (1.00x) | |
| RTX 4070 SUPER, AlphaFold 3 | 11.22 -> 11.14 s (1.006x) | 25.21 -> 24.83 s (1.015x) | 45.80 -> 44.79 s (1.022x) | 76.07 -> 73.65 s (1.032x) | | |
| RTX 3090 Ti, AlphaFold 3 | 8.14 -> 7.93 s (1.026x) | 17.87 -> 16.96 s (1.053x) | 31.96 -> 29.43 s (1.086x) | 53.28 -> 48.03 s (1.109x) | 75.66 -> 74.32 s (1.018x) | |
| RTX 3090 Ti, OpenFold3 | 8.17 -> 7.97 s (1.026x) | 17.96 -> 17.03 s (1.055x) | 32.28 -> 29.75 s (1.085x) | 53.83 -> 48.64 s (1.107x) | | |

On 25 real inputs with 2 seeds on the RTX 4090 the build is 1.00-1.24x faster per input (geometric mean 1.08x; 1.21-1.24x at 704, 832, 960, 1088 and 1216 tokens), and no input is further from the default than its own seeds are from each other (median CA RMSD 0.08 A against 2.67 A seed to seed). On the RTX 5090, the same 25 inputs against a fresh run without the row: 1.00-1.04x per input (geometric mean 1.02x; 1.03-1.04x from 704 tokens), none slower, and again no input outside its seed-to-seed spread (median CA RMSD 0.07 A against 1.70 A).

### Output: within seed-to-seed spread

The extra levers do not reproduce fast mode bit for bit. XLA fuses and rounds a rewritten program differently, and differently per card and per size, so bit-identity was dropped as a goal. The aim is a result far inside what a second seed does to the same input.

Measured on 25 to 30 real inputs per card (128 tokens up to what the card holds; the Inputs column gives the range), 2 seeds x 5 diffusion samples, default levers against kit levers only. The deviation is the CA RMSD after superposition between the two configurations, same seed and same sample. The yardstick is the same RMSD between the two seeds of the kit-only run. Both are given for the whole chain and for the confident residues only (CA atoms with pLDDT >= 70 in both structures, superposed on those atoms), because a disordered tail of a well-predicted protein can decide the whole-chain number. The summary columns cover the inputs with a mean pLDDT of 80 or more: a low-confidence prediction differs between seeds by tens of angstroms and cannot show whether a configuration changes anything. The last column counts all inputs.

| Card (compute capability) | Inputs | Speed-up | Inputs with pLDDT >= 80 | Whole chain: deviation, median (largest) | Whole chain: seed-to-seed, median | Confident residues: deviation, median (largest) | Confident residues: seed-to-seed, median | Top-ranked sample, confident residues: deviation / seed-to-seed | Best ranking score: change / seed difference | Inputs with deviation above seed-to-seed: whole chain / confident residues |
|---|---|---|---|---|---|---|---|---|---|---|
| RTX 5090 (12.0) | 30 (128-2240 tokens) | 1.59x | 16 | 0.04 A (0.25 A) | 0.56 A | 0.02 A (0.25 A) | 0.32 A | 0.04 / 0.31 A | 0.0005 / 0.0074 | 0 / 0 |
| RTX 5090 (repeat) (12.0) | 25 (128-1216 tokens) | 1.64x | 13 | 0.03 A (0.21 A) | 0.54 A | 0.02 A (0.11 A) | 0.27 A | 0.02 / 0.26 A | 0.0008 / 0.0060 | 0 / 0 |
| RTX 5080 (12.0) | 25 (128-1216 tokens) | 1.61x | 13 | 0.03 A (0.19 A) | 0.53 A | 0.02 A (0.09 A) | 0.26 A | 0.04 / 0.26 A | 0.0007 / 0.0045 | 0 / 0 |
| RTX 4090 (8.9) | 29 (128-2048 tokens) | 1.68x | 16 | 0.10 A (1.71 A) | 0.58 A | 0.04 A (0.89 A) | 0.31 A | 0.07 / 0.31 A | 0.0026 / 0.0091 | 1 / 0 |
| RTX 4070 Ti SUPER (8.9) | 28 (128-1472 tokens) | 1.56x | 15 | 0.10 A (1.73 A) | 0.58 A | 0.05 A (0.43 A) | 0.30 A | 0.07 / 0.32 A | 0.0017 / 0.0068 | 1 / 0 |
| RTX 4070 SUPER (8.9) | 27 (128-1344 tokens) | 1.61x | 15 | 0.08 A (1.75 A) | 0.58 A | 0.04 A (0.41 A) | 0.30 A | 0.07 / 0.32 A | 0.0032 / 0.0098 | 1 / 0 |
| RTX 4070 (8.9) | 27 (128-1344 tokens) | 1.53x | 15 | 0.10 A (1.69 A) | 0.58 A | 0.04 A (0.33 A) | 0.29 A | 0.04 / 0.31 A | 0.0016 / 0.0075 | 1 / 0 |
| RTX 3090 Ti (8.6) | 29 (128-2048 tokens) | 1.51x | 16 | 0.10 A (1.72 A) | 0.58 A | 0.04 A (1.28 A) | 0.31 A | 0.08 / 0.31 A | 0.0019 / 0.0076 | 1 / 0 |
| NVIDIA GB10 (12.1) | 25 (128-1216 tokens) | 2.01x | 13 | 0.03 A (1.78 A) | 0.49 A | 0.03 A (0.09 A) | 0.27 A | 0.03 / 0.26 A | 0.0006 / 0.0058 | 1 / 0 |

On the confident residues no input on any card deviates more than its seed-to-seed spread. Notes on the table:

* **`dit_flat`** (the rows above include it). Against the default set without it, same inputs: 1.03x to 1.05x per seed over the whole set, a median CA deviation of 0.02-0.03 A on the inputs with pLDDT >= 80 against 0.50-0.56 A between seeds, the largest 0.28 A over the whole chain and 0.28 A on the confident residues, and inputs above their seed-to-seed spread (whole chain / confident residues): 0 / 0.

* **`msa_rows`, `atom_rows` and the key window** (the rows above include them). Against the default set without them, same inputs, all with alignments deeper than 512 rows (so the gain is `atom_rows`, and on 8.6 and 8.9 the key window): 1.06x to 1.14x per seed over the whole set, a median CA deviation of 0.00-0.03 A on the inputs with pLDDT >= 80 against 0.50-0.56 A between seeds, the largest 0.16 A over the whole chain and 0.11 A on the confident residues, and inputs above their seed-to-seed spread (whole chain / confident residues): 0 / 0.

* **`dit_cond_merge` and `dit_gemm`** (the rows above include them). Against the default set without the two, same inputs: 1.01x to 1.08x per seed over the whole set (most of it at 128 to 384 tokens: 1.07-1.18x there on the RTX 5090, 1.01-1.03x from 512), a median CA deviation of 0.02-0.04 A on the inputs with pLDDT >= 80 against 0.53-0.56 A between seeds, the largest 0.23 A, and no input above its seed-to-seed spread on any card, whole chain or confident residues.

* **Compute capability 12.0.** Before `dit_cond_merge` and `dit_gemm` the default set was bit-identical to the kit levers on 16 of the 25 inputs on the RTX 5090; with them it is on none, and the largest deviation is 0.21 A over the whole chain and 0.12 A on the confident residues. The speed-ups are with the 12.0 entry's row-attention query block (`LAUNCH_ROWATTN`), which leaves the output of every input as it was without it. The 12.0 entry also runs the diffusion head fully unrolled above 1024 tokens while memory allows (`mem400`: up to about 2250 tokens on 32 GB) and `dit_rowshared` from 1280 tokens. On the RTX 5090, per seed, off / on twice: the unroll 1.04-1.055x at 1152-2048 tokens, `dit_rowshared` 1.02-1.03x at 1280-2816 (1.00x up to 768, 1.01x at 1024), both 1.08x at 1536 and 2048. On 30 real inputs of 128-2240 tokens that is 1.08-1.13x at 1088-2240 tokens over the defaults before, with a median CA deviation of 0.13 A against 4.2 A between seeds and no input above its seed spread. The card's largest bucket is 2816 tokens (195 s per seed, kit levers 247 s). The table rows above include it (the RTX 5090 row goes to 2240 tokens).
* **Compute capability 12.1 (NVIDIA GB10).** The kit levers alone run on the 12.0 tile table that the 12.1 entry lends them; without it the kit refuses to run on this capability. The default set is bit-identical to the kit levers on 23 of the 25 inputs. The 12.1 entry also runs `dit_rowshared` from 640 tokens and the diffusion head fully unrolled above 1024 tokens while memory allows (`mem400`: up to 4299 tokens on this card). On 12 real inputs of 832-2240 tokens that is 1.06-1.07x per seed at 832-960 tokens and 1.12-1.16x at 1088-2240 over the defaults before, with a median CA deviation of 0.17 A against 29 A between seeds and no input above its seed spread; 4096 tokens runs fully unrolled (2559 s per seed, kit levers 3261 s) and 4608 tokens with the nested stacks only (3555 s). The table rows above were measured before this change. Two more changes: the 128-wide query block also serves token counts that 128 does not divide (half of the 64-token buckets; bit-identical output, 1.03x per seed at 960 and 1088 tokens, 1.05x at 1344, 1.06x at 1856, 1.00x at 704; the same launch applies on 12.0, not measured there yet), and the kit's CUDA triangle-attention row, built for aarch64, serves from 960 tokens (table above). On 7 real inputs of 1088-2240 tokens the row gave 1.03-1.14x per seed against the launch before both changes, with no input above its seed spread on the confident residues. Token buckets between multiples of 64 up to 768 tokens have settings of their own on this entry: see [Token buckets between multiples of 64](#token-buckets-between-multiples-of-64).
* **Compute capability 8.9 and 8.6: one input above its whole-chain spread.** It is the same input on the five cards, PIK3CA (1088 tokens, mean pLDDT 86.7): 1.7 A against 0.7 A. Its last 21 residues (pLDDT 46) are placed elsewhere in three of the ten samples; the other 1044 residues agree to 0.17 A. Two seeds understate the spread of this input, see the ten-seed table below.
* **Top-ranked sample.** Where two samples have nearly equal ranking scores another one can come first. On the 8.9 and 8.6 cards this happens for KRAS: the top-ranked samples differ by 1.9 to 2.6 A over the whole chain and by 0.2 A on the confident residues, at a ranking score that changes by 0.001.
* **RTX 3090 Ti.** The row includes its tile rows: the kit levers alone run the kit's safe rows there (see below).
* **`AF3_FASTER_PAIRFUSE_MODE=stream`** on the 8.9 and 8.6 cards: 1.29x (RTX 4070 Ti SUPER) and 1.45x (RTX 3090 Ti) on the same inputs, largest whole-chain deviation 0.10 A and 0.26 A, no input above its spread.

Ten seeds x 5 samples of four of the high-confidence inputs on the RTX 4090, default set against kit levers only. The spread is the CA RMSD between samples of different seeds:

| Input (tokens, mean pLDDT) | Whole chain: spread, kit levers | Whole chain: spread, default set | Whole chain: default set against kit, same seed and sample | Confident residues: spread, kit levers | Confident residues: default set against kit | Top-ranked sample, whole chain: spread, kit levers | Top-ranked sample: default set against kit |
|---|---|---|---|---|---|---|---|
| hemoglobin tetramer (640, 89.4) | 0.94 A | 0.80 A | 0.27 A | 0.81 A | 0.22 A | 0.91 A | 0.30 A |
| PIK3CA (1088, 86.6) | 2.24 A | 2.88 A | 0.81 A | 0.76 A | 0.18 A | 1.28 A | 1.56 A |
| HSPA8 (704, 85.2) | 1.79 A | 1.75 A | 0.16 A | 0.45 A | 0.04 A | 2.00 A | 0.16 A |
| KRAS (192, 84.0) | 1.66 A | 1.63 A | 0.11 A | 0.19 A | 0.02 A | 1.43 A | 0.96 A |

The kit levers alone place the PIK3CA tail differently from seed to seed as well; its spread is 2.24 A on the RTX 4090, RTX 4070 Ti SUPER and RTX 3090 Ti and 2.48 A on the RTX 5090. The default set is the only configuration where the top-ranked PIK3CA sample deviates more (1.56 A) than the kit's top-ranked samples differ between seeds (1.28 A on the RTX 4090; 2.40 A on the RTX 5090): it ranks a sample with the other tail placement first in 3 of the 10 seeds. Ten seeds do not show whether that is a shift or chance; the residues it concerns have a pLDDT of 46. With `AF3_FASTER_PAIRFUSE_MODE=stream` the PIK3CA samples deviate from the kit by 0.06 A (same seed and sample) and the top-ranked ones by 0.16 A. On the RTX 5090 the default set is bit-identical to the kit on all ten seeds of the first three inputs.

### Tile tables per compute capability

| Compute capability | Cards | Tile table |
|--------------------|-------|------------|
| 8.0, 9.0, 10.0, 10.3 | A100; H100, H200; B200; B300 | kit (8.0 with a `dit_gemm` table measured on the NVIDIA A100-SXM4-40GB; 9.0 with a `dit_gemm` table measured on the NVIDIA H100 PCIe; 10.0 with a `dit_gemm` table measured on the NVIDIA B200) |
| 8.9 | RTX 4090, RTX 4070 Ti SUPER, RTX 4070 SUPER, RTX 4070, RTX 6000 Ada, L40S, L40 | this package, measured on the RTX 4090 |
| 12.0 | RTX 5090, RTX 5080, RTX PRO 6000 | this package, measured on the RTX 5090 |
| 8.6 | RTX 3090 Ti, RTX 3090, RTX A6000 | `gpu_profiles.json`, measured on the RTX 3090 Ti |
| 12.1 | NVIDIA GB10 | the 12.0 table with rows measured on the GB10 (`gpu_profiles.json`) |
| anything else | | the kit's safe rows |

Compute capability 8.6 has no tile table in the kit and used to run the safe rows. Its entry carries rows measured on an RTX 3090 Ti with `tools/sweep_tiles.py`: triangle attention is about 2x faster per call and triangle multiplication 5-9 %, which in the model is 1.03x at 256, 1.19x at 512 and 1.39x at 1024 tokens per seed (kit levers only). Other tiles round differently, which adds to that card's deviation in the table above.

The 12.0 and 8.9 tables were measured to 1024 tokens. Above that they were checked with sweeps at 1280 to 3072 tokens on the RTX 5090, RTX 5080, RTX 4090, RTX 4070 Ti SUPER and RTX 3090 Ti (full grid, the finalists three times) and with model runs at 1536 and 2048 tokens ([Above 1024 tokens](#above-1024-tokens)):

* **12.0.** The triangle-multiplication row is the fastest one to 3072 tokens, and the launch settings of the prologue and the pair transition are the fastest or tied at 1536 and 2048 tokens. Fast mode does not run the table's attention core on this capability: the row-shared core serves (and other kernels of the kit when it is switched off), so faster table rows for that core change nothing in the model and were not added. What gains above 1024 tokens is the row-shared core's query block, `LAUNCH_ROWATTN` in the 12.0 entry: 1.03-1.05x per seed at 1536 and 2048 tokens.
* **8.9.** A 64-wide triangle-multiplication tile with 8 warps is 8-20 % faster per call on the RTX 4090 above 1024 tokens. In the model that is 1.03x per seed at 1536 and 2048 tokens on the RTX 4090. On the RTX 4070 Ti SUPER the 8-warp row is 0.998x at 1536 tokens, and the 4-warp row, which is 4-9 % faster per call there, gives 1.011x (2048 tokens does not fit in its 16 GB). Both rows round differently from the kit's row (the output changes above 1088 tokens), so the kit's row stays on both cards.
* **12.1 (NVIDIA GB10).** The kit has no table for this capability and does not start there, so the entry starts from the 12.0 table and adds rows from tile sweeps on the card (full grid at 256 to 1024 tokens, finalists in three passes with the f32 reference check at 256 to 2048; below 256 and above 2048 tokens the 12.0 rows stay). Triangle multiplication: a 32-wide tile with 4 warps and 2 stages, 1.06-1.28x per call over the 12.0 row at 384 to 2048 tokens. Attention: the 128-wide query block with 3 pipeline stages, 1.03-1.33x per call at 256 to 1920 tokens, and with 2 stages at 2048 tokens (1.52x; 3 stages lose 10 % there). On 12.x the model does not run these kernels (it runs `cd_trimul` and the row-shared core), so the rows change nothing in a fast-mode run: the output is bit-identical and the time is within noise at 512 to 2048 tokens. They serve the kernels outside fast mode. The GB10 repeats identical runs to within 3 % at 512 tokens and 6 % at 2048 tokens, so differences of 1-2 % between single runs there are not resolved.
* **8.6.** The rows above 1024 tokens are the fastest or within 2 % at 1280 to 2560 tokens. In the model they give 1.47x at 1536 and 1.56x at 2048 tokens over the safe rows.

### Adding a compute capability

Write a JSON file with the same layout as `gpu_profiles.json` and point `AF3_FASTER_GPU_PROFILES` at it; it is applied on top of the built-in table.

```json
{"compute_capability": {"7.5": {"tiles_from": "8.6",
                                "settings": {"UNROLL": "512:full,*:inner"}}}}
```

`tiles` gives a capability without a kit tile table its own rows (measure them with `tools/sweep_tiles.py`; see the 8.6 entry), and `tiles_from` lends it another capability's table, from the kit or from this file. With both, the capability's own rows go on top of the borrowed table. A `defaults` block in the file changes the levers or settings for every card. To check a change, run it against `--no-extra` on the same inputs with two seeds and compare the deviation with the seed-to-seed spread.

### fullFold

`fullfold run --mode fast` installs these levers through `af3_faster.install.install_fast`; no hook is needed, and a still-installed `af3x` package is ignored. `msa_rows` and `atom_rows` act during featurisation, and fullFold featurises upcoming seeds in child processes whose features it compares bitwise with the worker's own (it switches that pool off on a difference). The two levers therefore name themselves in `FULLFOLD_FEAT_INIT`, with the row buckets the worker resolved in `AF3_FASTER_FEAT_CHILD`, and the children apply them (`extra/feat_child.py`); `featpool.jsonl` in the run's `_af3sched` directory shows `verify_bitwise: true`. `af3_faster.fullfold.patch_exact_hoists()` restricts fullFold's `--mode default` to the one hoist that is bit-identical to `--mode off`; put `af3_faster/hook` on `PYTHONPATH` to apply it in every fullFold process.

## Rebuild the vendor tree (maintainers)

```bash
python tools/trace_opt_core.py
AF3_FASTER_KIT_REPO=/path/to/uplifting-biomolecular-modeling python tools/build_vendor.py
```

`build_vendor.py` regenerates the kit-derived modules and `_core/`, re-applies the few local changes to kit files (`LOCAL_PATCHES` in the script) and keeps the modules written in this repository (`HANDWRITTEN`: `extra/`, `profiles.py`, `gpu_profiles.json`, `cli.py`, `fullfold.py`, `hook/`, `doctor.py`). If the kit has moved on from a patch anchor the run stops by name and restores the package. The tests check that the patches reproduce the tree: the kernel-side files from the kit at the vendored commit (`AF3_FASTER_KIT_REPO=/path/to/kit pytest tests/test_vendor_tool.py`), the wrapper modules from the files on `main`. The wrapper modules are generated from the kit's `af3_jax/native_fast`, which the public kit checkout does not carry, so a full regeneration needs the tree they were first built from.

`tools/build_triattn_variant.py --variant sm_120_2x128|sm_80_2x128 --kernels <kit>/common/opt_core/opt_core/kernels --nvcc <nvcc>` builds the 2 x 128 libraries of the CUDA triangle-attention row from a patched copy of the kit's kernel source (`tools/triattn_patches`; no GPU needed, build on a host with an old glibc and call nvcc through a neutral path). Copy the `.so` and `.json` to `af3_faster/_core/kernels/triattn_xla/bin/cuda/<variant>/`; the next `build_vendor.py` run lists them in the package's manifest and checksums (`OWN_BINARIES`).

`tools/sweep_tiles.py --out DIR` times the pair kernels' tile configurations on the first GPU and checks each against an f32 reference: the measurement behind a tile table row.

