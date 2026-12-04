# Per-lever speed-ups, card by card

The tables of the README's [Measured per seed](details.md#measured-per-seed), [Measured per lever](details.md#measured-per-lever)
and [Extra levers](details.md#extra-levers) sections for the other measured cards. Same protocol: `alphafold3 3.0.4`, AF3 weights,
one synthetic input per token bucket, 5 diffusion samples, 3 seeds, the time of the last seed. Token buckets 64 / 128 / 256 / 512 / 1024.

* A kit lever's number is the seconds per seed with that one lever switched off, divided by the seconds with all kit levers on.
* An extra lever's number is the seconds per seed with the kit levers only, divided by the seconds with that lever added.
* One input and one timed seed per cell: differences of 1 % are inside the run-to-run noise, and the levers are not additive.
* Native fails in the 64-token bucket on the cards with 99 KB of shared memory per kernel program (see the README).


## RTX 5080 (compute capability 12.0)

Seconds per seed:

| | 64 | 128 | 256 | 512 | 1024 |
|---|---|---|---|---|---|
| native (`--mode off`) | fails | 3.35 | 7.63 | 22.09 | 73.08 |
| kit levers only (`--no-extra`) | 1.52 | 2.15 | 4.28 | 12.01 | 43.79 |
| fast mode (default) | 0.58 | 1.02 | 2.39 | 6.96 | 28.67 |
| kit levers only over native |  | 1.56x | 1.78x | 1.84x | 1.67x |
| fast mode over kit levers only | 2.65x | 2.11x | 1.79x | 1.73x | 1.53x |
| fast mode over native |  | 3.29x | 3.20x | 3.17x | 2.55x |

Kit levers, speed-up of each one inside the kit's fast mode (extra levers off):

| | 64 | 128 | 256 | 512 | 1024 |
|---|---|---|---|---|---|
| Triangle multiplication kernels | 1.00x | 1.01x | 1.03x | 1.09x | 1.10x |
| Triangle attention kernels | 1.00x | 1.01x | 1.04x | 1.08x | 1.07x |
| TTR | 1.00x | 1.00x | 0.99x | 0.99x | 0.98x |
| LNP | 1.00x | 1.00x | 1.00x | 1.00x | 1.00x |
| DATTN | 1.03x | 1.05x | 1.08x | 1.18x | 1.23x |
| ATOM_ATTN | 1.05x | 1.08x | 1.15x | 1.14x | 1.08x |
| SAMPLER_BF16 | 1.29x | 1.46x | 1.44x | 1.51x | 1.44x |
| DIFFUSION_HOIST (with the hoists that need it) | 1.01x | 1.02x | 1.03x | 1.04x | 1.03x |
| ATOM_COND_HOIST | 1.01x | 1.01x | 1.02x | 1.02x | 1.01x |
| COND_SHARE | 1.05x | 1.05x | 1.09x | 1.03x | 1.02x |
| HOIST_LOGITS | 1.00x | 1.00x | 1.00x | 1.00x | 1.00x |

Extra levers, speed-up of each one on top of the kit levers:

| | 64 | 128 | 256 | 512 | 1024 |
|---|---|---|---|---|---|
| `pairfuse` | 1.00x | 1.00x | 1.01x | 1.13x | 1.15x |
| launch settings (on top of `pairfuse`) | 1.00x | 1.01x | 1.01x | 1.02x | 1.03x |
| `diffusion_unroll` | 1.62x | 1.43x | 1.22x | 1.09x | 1.05x |
| `template_dedup` | 1.00x | 1.01x | 1.01x | 1.02x | 1.03x |
| `token_logits_hoist` (not in the defaults) | 1.00x | 1.01x | 1.01x | 1.01x | 1.01x |
| `atom_adaln_hoist` (inside `atom_keys`) | 1.02x | 1.02x | 1.01x | 1.01x | 0.99x |
| `atom_keys` | 1.05x | 1.07x | 1.11x | 1.06x | 1.02x |
| `dit_cond_merge` (on top of the levers above) | 1.08x | 1.05x | 1.02x | 1.01x | 1.00x |
| `dit_gemm` (on top of `dit_cond_merge`) | 1.16x | 1.08x | 1.04x | 1.04x | 1.00x |
| `msa_rows` (on top of the levers above and `token_logits_hoist`; the inputs have a 33-row alignment) | 1.02x | 1.02x | 1.03x | 1.04x | 1.04x |
| `atom_rows` (on top) | 1.07x | 1.09x | 1.11x | 1.09x | 1.06x |
| `atom_keys` window mode (on top; not a default on this capability) | 1.01x | 1.01x | 1.01x | 1.01x | 1.01x |
| `dit_flat` (on top of the defaults with the levers above; another run, twice) | 1.12x | 1.06x | 1.03x | 1.03x | 1.02x |
| **defaults together** | 2.65x | 2.11x | 1.79x | 1.73x | 1.53x |

## RTX 4070 Ti SUPER (compute capability 8.9)

Seconds per seed:

| | 64 | 128 | 256 | 512 | 1024 |
|---|---|---|---|---|---|
| native (`--mode off`) | fails | 4.59 | 11.11 | 33.15 | 112.48 |
| kit levers only (`--no-extra`) | 1.80 | 2.69 | 5.64 | 15.09 | 55.70 |
| fast mode (default) | 0.63 | 1.22 | 2.85 | 9.24 | 37.37 |
| kit levers only over native |  | 1.71x | 1.97x | 2.20x | 2.02x |
| fast mode over kit levers only | 2.84x | 2.21x | 1.98x | 1.63x | 1.49x |
| fast mode over native |  | 3.77x | 3.89x | 3.59x | 3.01x |

Kit levers, speed-up of each one inside the kit's fast mode (extra levers off):

| | 64 | 128 | 256 | 512 | 1024 |
|---|---|---|---|---|---|
| Triangle multiplication kernels | 1.00x | 1.01x | 1.05x | 1.11x | 1.12x |
| Triangle attention kernels | 1.00x | 1.01x | 1.06x | 1.12x | 1.12x |
| TTR | 1.00x | 1.00x | 0.99x | 0.98x | 0.99x |
| LNP | 1.00x | 1.00x | 1.01x | 1.02x | 1.02x |
| DATTN | 1.03x | 1.05x | 1.09x | 1.21x | 1.23x |
| ATOM_ATTN | 1.05x | 1.13x | 1.18x | 1.15x | 1.08x |
| SAMPLER_BF16 | 1.34x | 1.50x | 1.46x | 1.56x | 1.44x |
| DIFFUSION_HOIST (with the hoists that need it) | 1.01x | 1.03x | 1.04x | 1.04x | 1.03x |
| ATOM_COND_HOIST | 1.01x | 1.02x | 1.02x | 1.02x | 1.01x |
| COND_SHARE | 1.03x | 1.05x | 1.05x | 1.04x | 1.03x |
| HOIST_LOGITS | 1.00x | 1.00x | 1.00x | 1.00x | 1.00x |

Extra levers, speed-up of each one on top of the kit levers:

| | 64 | 128 | 256 | 512 | 1024 |
|---|---|---|---|---|---|
| `pairfuse` | 1.00x | 1.01x | 1.06x | 1.10x | 1.11x |
| launch settings (on top of `pairfuse`) | 0.99x | 1.00x | 1.00x | 1.00x | 1.00x |
| `diffusion_unroll` | 1.87x | 1.49x | 1.23x | 1.11x | 1.06x |
| `template_dedup` | 1.01x | 1.01x | 1.01x | 1.03x | 1.04x |
| `token_logits_hoist` (not in the defaults) | 1.00x | 1.00x | 1.01x | 1.01x | 1.01x |
| `atom_adaln_hoist` (inside `atom_keys`) | 1.02x | 1.01x | 1.01x | 1.01x | 1.00x |
| `atom_keys` | 1.05x | 1.08x | 1.12x | 1.06x | 1.03x |
| `dit_cond_merge` (on top of the levers above) | 1.06x | 1.02x | 1.01x | 1.00x | 1.00x |
| `dit_gemm` (on top of `dit_cond_merge`) | 1.03x | 1.01x | 1.01x | 1.00x | 1.00x |
| `msa_rows` (on top of the levers above and `token_logits_hoist`; the inputs have a 33-row alignment) | 1.03x | 1.02x | 1.04x | 1.04x | 1.04x |
| `atom_rows` (on top) | 1.08x | 1.15x | 1.15x | 1.10x | 1.05x |
| `atom_keys` window mode (on top; the 8.6 / 8.9 plan) | 1.01x | 1.00x | 1.01x | 1.02x | 1.01x |
| `dit_flat` (on top of the defaults with the levers above; another run, twice) | 1.14x | 1.08x | 1.04x | 1.02x | 1.04x |
| **defaults together** | 2.84x | 2.21x | 1.98x | 1.63x | 1.49x |

## RTX 3090 Ti (compute capability 8.6)

Seconds per seed:

| | 64 | 128 | 256 | 512 | 1024 |
|---|---|---|---|---|---|
| native (`--mode off`) | fails | 4.73 | 10.31 | 26.91 | 133.78 |
| kit levers only (`--no-extra`) | 1.97 | 2.92 | 5.35 | 12.55 | 44.52 |
| fast mode (default) | 0.71 | 1.26 | 2.79 | 8.26 | 32.14 |
| kit levers only, without this capability's tile rows | 1.94 | 2.92 | 5.46 | 14.95 | 61.48 |
| tile rows of this capability (kit levers only) | 1.00x | 1.01x | 1.03x | 1.19x | 1.39x |
| kit levers only over native |  | 1.62x | 1.93x | 2.14x | 3.00x |
| fast mode over kit levers only | 2.76x | 2.32x | 1.92x | 1.52x | 1.39x |
| fast mode over native |  | 3.76x | 3.70x | 3.26x | 4.16x |

Kit levers, speed-up of each one inside the kit's fast mode (extra levers off):

| | 64 | 128 | 256 | 512 | 1024 |
|---|---|---|---|---|---|
| Triangle multiplication kernels | 1.00x | 1.01x | 1.05x | 1.09x | 1.13x |
| Triangle attention kernels | 1.01x | 1.00x | 1.08x | 1.14x | 1.15x |
| TTR | 1.00x | 0.98x | 0.99x | 0.98x | 0.99x |
| LNP | 1.00x | 1.00x | 1.01x | 1.02x | 1.01x |
| DATTN | 1.03x | 1.06x | 1.14x | 1.20x | 1.20x |
| ATOM_ATTN | 1.08x | 1.10x | 1.11x | 1.12x | 1.07x |
| SAMPLER_BF16 | 1.34x | 1.43x | 1.51x | 1.53x | 1.42x |
| DIFFUSION_HOIST (with the hoists that need it) | 1.02x | 1.02x | 1.03x | 1.04x | 1.03x |
| ATOM_COND_HOIST | 1.02x | 1.01x | 1.02x | 1.01x | 1.01x |
| COND_SHARE | 1.05x | 1.03x | 1.05x | 1.04x | 1.02x |
| HOIST_LOGITS | 1.01x | 1.00x | 1.00x | 1.00x | 1.00x |

Extra levers, speed-up of each one on top of the kit levers:

| | 64 | 128 | 256 | 512 | 1024 |
|---|---|---|---|---|---|
| `pairfuse` | 1.00x | 1.02x | 1.04x | 1.06x | 1.07x |
| launch settings (on top of `pairfuse`) | 1.00x | 1.00x | 1.00x | 1.00x | 1.00x |
| `diffusion_unroll` | 1.66x | 1.41x | 1.23x | 1.11x | 1.05x |
| `template_dedup` | 1.00x | 1.01x | 1.01x | 1.03x | 1.04x |
| `token_logits_hoist` (not in the defaults) | 1.00x | 1.01x | 1.01x | 1.01x | 1.01x |
| `atom_adaln_hoist` (inside `atom_keys`) | 1.03x | 1.02x | 1.02x | 1.01x | 1.00x |
| `atom_keys` | 1.08x | 1.10x | 1.11x | 1.05x | 1.03x |
| `dit_cond_merge` (on top of the levers above) | 1.07x | 1.03x | 1.01x | 1.01x | 1.00x |
| `dit_gemm` (on top of `dit_cond_merge`) | 1.07x | 1.12x | 1.06x | 1.01x | 1.01x |
| `msa_rows` (on top of the levers above and `token_logits_hoist`; the inputs have a 33-row alignment) | 1.03x | 1.03x | 1.03x | 1.03x | 1.03x |
| `atom_rows` (on top) | 1.11x | 1.13x | 1.13x | 1.09x | 1.05x |
| `atom_keys` window mode (on top; the 8.6 / 8.9 plan) | 1.02x | 1.02x | 1.02x | 1.01x | 1.01x |
| `dit_flat` (on top of the defaults with the levers above; another run, twice) | 1.09x | 1.06x | 1.04x | 1.02x | 1.02x |
| **defaults together** | 2.76x | 2.32x | 1.92x | 1.52x | 1.39x |

## RTX A6000 (compute capability 8.6)

It runs the 8.6 entry measured on the RTX 3090 Ti unchanged, and
nothing in the entry was changed for it. The whole size ladder was run with both weights (synthetic inputs, 3 seeds up to 1024 tokens and 2 above,
mean of the seeds after the compiling one).

AlphaFold 3 weights, seconds per seed:

| | 64 | 128 | 256 | 512 | 1024 | 1536 | 2048 | 2560 | 3072 |
|---|---|---|---|---|---|---|---|---|---|
| native (`--mode off`) |  | 6.25 | 14.06 | 36.80 | 175.9 | 414.2 | 780.9 | 789.3 | 1254.4 |
| kit levers only (`--no-extra`) | 2.54 | 3.72 | 6.97 | 16.84 | 59.61 | 149.4 | 321.5 | 603.0 | 965.7 |
| fast mode (default) | 0.91 | 1.54 | 3.56 | 10.48 | 41.36 | 101.2 | 193.7 | 351.7 | 582.8 |
| kit levers only over native |  | 1.68x | 2.02x | 2.18x | 2.95x | 2.77x | 2.43x | 1.31x | 1.30x |
| fast mode over kit levers only | 2.78x | 2.42x | 1.96x | 1.61x | 1.44x | 1.48x | 1.66x | 1.71x | 1.66x |
| fast mode over native |  | 4.07x | 3.95x | 3.51x | 4.25x | 4.09x | 4.03x | 2.24x | 2.15x |

OpenFold3 weights on the ColabFold build (fullFold CLI), seconds per seed:

| | 64 | 128 | 256 | 512 | 1024 | 1536 | 2048 | 2560 | 3072 |
|---|---|---|---|---|---|---|---|---|---|
| native (`--mode off`) | 4.14 | 6.58 | 14.39 | 40.22 | 182.3 | 425.3 | 785.6 | 849.0 | 1331.6 |
| kit levers only (`--no-extra`) | 2.74 | 4.13 | 7.94 | 20.01 | 71.47 | 176.1 | 369.4 | 675.8 | 1070.6 |
| fast mode (default) | 1.11 | 1.57 | 3.60 | 10.58 | 42.10 | 105.6 | 201.9 | 360.8 | 569.6 |
| kit levers only over native | 1.51x | 1.59x | 1.81x | 2.01x | 2.55x | 2.42x | 2.13x | 1.26x | 1.24x |
| fast mode over kit levers only | 2.47x | 2.64x | 2.20x | 1.89x | 1.70x | 1.67x | 1.83x | 1.87x | 1.88x |
| fast mode over native | 3.74x | 4.20x | 3.99x | 3.80x | 4.33x | 4.03x | 3.89x | 2.35x | 2.34x |

Native mode takes about as long at 2560 tokens as at 2048 with both weights (the RTX 3090 Ti shows the same step between 768 and 1024 tokens; the
cause has not been looked into), which is why fast mode over native drops from 4x to 2.2-2.4x above 2048 tokens.

Largest size on a 64-token grid (the next size fails with an out-of-memory error): AlphaFold 3 native 3840, kit levers 3072, fast mode 3456;
OpenFold3 native 3712, kit levers 3072, fast mode 3392.

The default set with one lever left out (speed-up the lever gives; one pass, the whole set run twice: 41.3 / 41.5 s and 193.6 / 193.9 s for
AlphaFold 3, 42.0 / 42.1 s and 201.7 / 201.6 s for OpenFold3):

| | AlphaFold 3, 1024 | AlphaFold 3, 2048 | OpenFold3, 1024 | OpenFold3, 2048 |
|---|---|---|---|---|
| `atom_keys` | 1.02x | 1.01x | 1.03x | 1.01x |
| `atom_rows` | 1.05x | 1.02x | 1.04x | 1.02x |
| `diffusion_unroll` | 1.10x | 1.06x | 1.00x | 1.00x |
| `dit_cond_merge` | 1.00x | 1.00x | 1.00x | 1.00x |
| `dit_flat` | 1.02x | 1.01x | 1.03x | 1.00x |
| `dit_gemm` | 1.00x | 1.00x | 1.00x | 1.00x |
| `dit_rowshared` | 1.03x | 1.03x | 1.03x | 1.03x |
| `msa_rows` | 1.02x | 1.01x | 1.03x | 1.02x |
| `of3_logits_hoist` | 1.00x | 1.00x | 1.35x | 1.25x |
| `pairfuse` | 1.11x | 1.09x | 1.10x | 1.09x |
| `template_dedup` | 1.06x | 1.07x | 1.06x | 1.07x |
| `triattn_rows` | 1.00x | 1.32x | 1.00x | 1.31x |

`triattn_rows` is the kit's CUDA triangle-attention row, which the 8.6 entry names from 1408 tokens. `diffusion_unroll` shows nothing for OpenFold3
because that build's sampler is unrolled by `of3_logits_hoist`. The `dit_gemm` row does not measure the tile table: with the lever left out the table
stays in the profile and `dit_flat` reads it itself (measured on the B200, below).

`dit_rowshared` from 512 tokens (`DIT_MIN_TOKENS`, as on the RTX 3090 Ti) was checked against two other bounds, two passes each:

| `DIT_MIN_TOKENS` | Tokens | AlphaFold 3 | OpenFold3 | |
|---|---|---|---|---|
| 0 against 768 | 512 | 1.022x / 1.024x | 1.021x / 1.022x | the lever gains 2 % at 512 tokens: the entry's bound holds |
| 0 against 768 | 640 | 1.038x / 1.045x | 1.038x / 1.044x | |
| 0 against 512 | 256 | 1.011x / 1.006x | 1.007x / 1.015x | below 2 %: the bound stays at 512 |
| 0 against 512 | 384 | 1.008x / 1.008x | 1.004x / 1.013x | |


## NVIDIA GB10 (compute capability 12.1)

The kit has no tile table for compute capability 12.1: on its own, fast mode does not start there (`tiles=none:no-tiles:12.1`, exit code 3). "Kit levers only" below is the kit's levers on the 12.0 table that this package's 12.1 entry lends the card. The kit's own opt-in (`OPT_CORE_PALLAS_ALLOW_FALLBACK_CC=1`, which runs its 9.0 table) gives the same times: 6.79 / 38.55 / 133.03 s per seed at 128 / 512 / 1024 tokens.

Seconds per seed:

| | 64 | 128 | 256 | 512 | 1024 |
|---|---|---|---|---|---|
| native (`--mode off`) | fails | 11.66 | 28.11 | 77.13 | 249.46 |
| kit levers only (`--no-extra`), on the 12.0 tile table | 4.32 | 6.76 | 14.71 | 38.40 | 133.15 |
| fast mode (default) | 1.14 | 2.11 | 6.55 | 18.96 | 68.54 |
| kit levers only over native | | 1.73x | 1.91x | 2.01x | 1.87x |
| fast mode over kit levers only | 3.85x | 3.20x | 2.28x | 2.03x | 1.95x |
| fast mode over native |  | 5.53x | 4.29x | 4.07x | 3.64x |

Kit levers, speed-up of each one inside the kit's fast mode (extra levers off):

| | 64 | 128 | 256 | 512 | 1024 |
|---|---|---|---|---|---|
| Triangle multiplication kernels | 1.00x | 1.01x | 1.07x | 1.09x | 1.11x |
| Triangle attention kernels | 1.13x | 1.04x | 1.07x | 1.17x | 1.12x |
| TTR | 1.00x | 1.02x | 1.02x | 1.01x | 1.02x |
| LNP | 1.01x | 1.00x | 1.01x | 1.01x | 1.01x |
| DATTN | 1.03x | 1.06x | 1.13x | 1.27x | 1.26x |
| ATOM_ATTN | 1.11x | 1.17x | 1.19x | 1.16x | 1.09x |
| SAMPLER_BF16 | 1.39x | 1.48x | 1.48x | 1.57x | 1.44x |
| DIFFUSION_HOIST (with the hoists that need it) | 1.04x | 1.02x | 1.08x | 1.04x | 1.04x |
| ATOM_COND_HOIST | 1.02x | 1.03x | 1.02x | 1.02x | 1.01x |
| COND_SHARE | 1.04x | 1.04x | 1.07x | 1.04x | 1.02x |
| HOIST_LOGITS | 1.01x | 1.00x | 1.01x | 1.02x | 1.00x |

Extra levers, speed-up of each one on top of the kit levers:

| | 64 | 128 | 256 | 512 | 1024 |
|---|---|---|---|---|---|
| `pairfuse` | 1.01x | 1.01x | 1.04x | 1.17x | 1.19x |
| launch settings (on top of `pairfuse`) | 1.01x | 1.00x | 1.03x | 1.06x | 1.10x |
| `diffusion_unroll` | 1.98x | 1.56x | 1.22x | 1.12x | 1.07x |
| `template_dedup` | 1.00x | 1.00x | 1.00x | 1.03x | 1.03x |
| `token_logits_hoist` (not in the defaults) | 0.97x | 1.02x | 1.00x | 1.01x | 1.02x |
| `atom_adaln_hoist` (inside `atom_keys`) | 1.01x | 1.02x | 1.00x | 1.01x | 1.00x |
| `atom_keys` | 1.03x | 1.14x | 1.12x | 1.06x | 1.03x |
| `msa_rows` (on top of the levers above and `token_logits_hoist`; the inputs have a 33-row alignment) |  | 1.03x |  | 1.02x |  |
| `atom_rows` (on top) |  | 1.28x |  | 1.17x |  |
| `atom_keys` window mode (on top; not a default on this capability) |  | 1.04x |  | 1.03x |  |
| `dit_flat` (on top of the defaults with the levers above; another run, twice) | 1.22x | 1.13x | 1.04x | 1.05x | 1.04x |
| `dit_cond_merge` (the defaults against the defaults without it, twice) | 1.00x | 1.00x | 1.01x | 1.00x | 1.00x |
| `dit_gemm` with the tile table of the sweep (the same comparison; the table is not kept on this capability) | 1.01x | 0.99x | 1.00x | 1.00x | 1.00x |
| **defaults together** | 3.85x | 3.20x | 2.28x | 2.03x | 1.95x |


## NVIDIA H100 PCIe (compute capability 9.0)

Measured with the kit's compiled kernels (`triattn_xla`, `trimul_xla`) serving, AlphaFold 3 weights, 3 seeds, every comparison run twice. The native build and the kit's levers one by one were not run on this card.

Seconds per seed:

| | 64 | 128 | 256 | 512 | 1024 | 1536 | 2048 | 2560 | 3072 |
|---|---|---|---|---|---|---|---|---|---|
| kit levers only (`--no-extra`) | 1.23 | 1.57 | 2.58 | 6.02 | 19.85 | 46.45 | 88.40 |  |  |
| defaults without the capability entry | 0.52 | 0.75 | 1.43 | 4.00 | 14.63 | 38.10 | 74.69 | 133.5 | 216.6 |
| fast mode (default, with the entry) | 0.51 | 0.73 | 1.43 | 3.87 | 14.23 | 34.63 | 68.39 | 124.3 | 203.4 |
| fast mode over kit levers only | 2.41x | 2.14x | 1.81x | 1.56x | 1.39x | 1.34x | 1.29x |  |  |

The entry's parts, speed-up of each one over the same set without it:

| | 64 | 128 | 256 | 512 | 1024 | 1536 | 2048 |
|---|---|---|---|---|---|---|---|
| `dit_rowshared` (in the entry from 640 tokens) | 1.04x | 0.99x | 1.00x | 1.00x | 1.02x | 1.02x | 1.02x |
| unroll plan bounded by memory |  |  |  |  |  | 1.06x | 1.06x |
| both together |  |  |  |  |  | 1.09x | 1.08x |
| `dit_gemm`, whole sweep table (not taken; the entry keeps the cells for 257-512 tokens) | 0.94x | 0.95x | 1.00x | 1.03x | 1.00x | 1.00x | 1.00x |
| **the entry as a whole** | **1.01x** | **1.02x** | **1.00x** | **1.03x** | **1.03x** | **1.10x** | **1.09x** |

`dit_rowshared` between 512 and 1024 tokens (two passes, AlphaFold 3 / OpenFold3 weights): 640 tokens 1.015-1.023x / 1.020-1.021x, 768 1.012-1.014x / 1.013-1.015x, 896 1.025-1.026x / 1.023-1.026x on the H100; 1.025x / 1.026x, 1.027x / 1.026x and 1.010x / 1.009x on a GH200. The entry switches it on from 640 tokens.


## NVIDIA H100 SXM5 (compute capability 9.0)

An H100 (NVIDIA H100 80GB HBM3 on an SXM5 module). It runs the 9.0 entry measured on the H100 PCIe unchanged. The whole
size ladder was run in one go with both weights and the package (synthetic inputs, 3 seeds up to 1024 tokens and 2 above, mean of the seeds
after the compiling one). Memory fraction 0.985: the trial at 512 tokens with fullFold's default reservation failed in
all six configurations on this card.

AlphaFold 3 weights, seconds per seed:

| | 64 | 128 | 256 | 512 | 1024 | 1536 | 2048 | 2560 | 3072 | 4096 | 4608 | 4992 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| native (`--mode off`) | 1.35 | 1.87 | 3.74 | 10.26 | 28.87 | 64.35 | 128.4 | 210.9 | 326.5 | 681.2 | 933.3 | 1148.6 |
| kit levers only (`--no-extra`) | 0.97 | 1.18 | 1.94 | 4.13 | 12.74 | 29.16 | 56.21 | 98.49 | 157.2 | 336.2 | 465.6 | 581.5 |
| fast mode (default) | 0.42 | 0.55 | 1.04 | 2.67 | 9.41 | 22.68 | 44.81 | 80.59 | 129.5 | 291.9 | 397.3 | 496.4 |
| kit levers only over native | 1.40x | 1.58x | 1.93x | 2.49x | 2.27x | 2.21x | 2.28x | 2.14x | 2.08x | 2.03x | 2.00x | 1.98x |
| fast mode over kit levers only | 2.31x | 2.13x | 1.86x | 1.54x | 1.35x | 1.29x | 1.25x | 1.22x | 1.21x | 1.15x | 1.17x | 1.17x |
| fast mode over native | 3.23x | 3.37x | 3.58x | 3.84x | 3.07x | 2.84x | 2.87x | 2.62x | 2.52x | 2.33x | 2.35x | 2.31x |

OpenFold3 weights on the ColabFold build (fullFold CLI), seconds per seed:

| | 64 | 128 | 256 | 512 | 1024 | 1536 | 2048 | 2560 | 3072 | 4096 | 4608 | 4992 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| native (`--mode off`) | 1.52 | 1.93 | 3.87 | 10.41 | 30.66 | 68.20 | 135.7 | 224.4 | 343.8 | 709.3 | 973.7 | 1193.2 |
| kit levers only (`--no-extra`) | 1.07 | 1.30 | 2.20 | 4.88 | 15.22 | 34.33 | 65.26 | 112.5 | 176.3 | 370.0 | 509.0 | 632.7 |
| fast mode (default) | 0.47 | 0.57 | 1.06 | 2.71 | 9.51 | 23.34 | 45.87 | 82.35 | 132.8 | 286.9 | 391.2 | 546.5 |
| kit levers only over native | 1.42x | 1.49x | 1.76x | 2.14x | 2.01x | 1.99x | 2.08x | 2.00x | 1.95x | 1.92x | 1.91x | 1.89x |
| fast mode over kit levers only | 2.26x | 2.27x | 2.07x | 1.80x | 1.60x | 1.47x | 1.42x | 1.37x | 1.33x | 1.29x | 1.30x | 1.16x |
| fast mode over native | 3.21x | 3.39x | 3.64x | 3.85x | 3.23x | 2.92x | 2.96x | 2.73x | 2.59x | 2.47x | 2.49x | 2.18x |

Largest size on a 64-token grid (the next size fails with an out-of-memory error): AlphaFold 3 native 4992, kit levers 5440, fast mode 5376;
OpenFold3 native 4992, kit levers 5376, fast mode 5312.


## NVIDIA A100-SXM4-40GB (compute capability 8.0)

Measured with the kit's compiled kernels (`triattn_xla`, `trimul_xla`) serving, AlphaFold 3 weights, 3 seeds, every comparison run twice. The native build and the kit's levers one by one were not run on this card.

Seconds per seed:

| | 64 | 128 | 256 | 512 | 1024 | 1536 | 2048 | 2304 | 2560 | 2816 |
|---|---|---|---|---|---|---|---|---|---|---|
| kit levers only (`--no-extra`) | 1.67 | 2.32 | 4.06 | 9.32 | 32.52 | 78.36 | 160.55 |  |  |  |
| defaults without the capability entry | 0.74 | 1.15 | 2.29 | 6.07 | 22.29 | 57.13 | 109.29 | 150.1 | 195.0 | 246.8 |
| fast mode (default, with the entry) | 0.74 | 1.13 | 2.25 | 5.97 | 21.66 | 52.52 | 101.66 | 140.3 | 191.1 | 241.8 |
| fast mode over kit levers only | 2.26x | 2.05x | 1.81x | 1.56x | 1.50x | 1.49x | 1.58x |  |  |  |

The entry's parts, speed-up of each one over the same set without it:

| | 64 | 128 | 256 | 512 | 1024 | 1536 | 2048 |
|---|---|---|---|---|---|---|---|
| `dit_rowshared` (in the entry from 1024 tokens) | 1.00x | 0.99x | 1.02x | 1.01x | 1.03x | 1.02x | 1.02x |
| unroll plan bounded by memory |  |  |  |  |  | 1.06x | 1.05x |
| both together |  |  |  |  |  | 1.09x | 1.08x |
| `dit_gemm`, whole sweep table (not taken; the entry keeps the cells for 65-512 tokens) | 1.00x | 1.00x | 1.02x | 1.02x | 1.00x | 1.00x | 1.00x |
| **the entry as a whole** | **1.00x** | **1.02x** | **1.02x** | **1.02x** | **1.03x** | **1.09x** | **1.08x** |

## NVIDIA B200 (compute capability 10.0)

Both weights, synthetic inputs, 2 seeds after the compiling one up to 1024 tokens and 1 above. The ladder was run to 5120 tokens in every configuration, and to 7168 tokens with the kit's levers and in fast mode; the card's largest size was not sought. Above 5315 tokens the unroll plan for this card's memory is the inner loop only, and 7168 tokens is above the bound on the resident token logits of the OpenFold3 build (7081 tokens on this card), so in that run the token transformer's pair logits are not kept resident. The README section "Compute capability 10.0: B200" has what was tried for the entry and why.

AlphaFold 3 weights, seconds per seed:

| Tokens | 64 | 128 | 256 | 384 | 512 | 768 | 1024 | 1280 | 1536 | 1792 | 2048 | 2304 | 2560 | 2816 | 3072 | 3584 | 4096 | 4608 | 5120 | 6144 | 7168 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| native (`--mode off`) | 1.18 | 1.60 | 2.46 | 3.97 | 5.75 | 11.39 | 19.92 | 31.79 | 46.91 | 68.17 | 91.59 | 118.5 | 155.4 | 198.0 | 247.8 | 378.5 | 532.8 | 743.1 | 996.6 |  |  |
| kit levers only (`--no-extra`) | 0.84 | 1.01 | 1.60 | 2.38 | 3.80 | 6.97 | 13.27 | 19.84 | 30.19 | 43.77 | 66.70 | 84.26 | 110.5 | 141.4 | 174.9 | 270.7 | 384.7 | 554.6 | 754.3 | 1208.3 | 1858.1 |
| defaults without the entry | 0.42 | 0.53 | 1.00 | 1.63 | 2.57 | 5.25 | 10.01 | 16.55 | 25.62 |  | 56.64 |  | 97.56 |  | 155.3 |  |  |  |  |  |  |
| with the 10.0 entry (fast mode) | 0.41 | 0.50 | 0.87 | 1.40 | 2.18 | 4.25 | 7.62 | 12.12 | 18.15 | 25.88 | 35.84 | 50.81 | 66.01 | 83.47 | 102.5 | 156.0 | 218.4 | 301.0 | 404.7 | 684.7 | 1061.8 |
| entry over defaults | **1.02x** | **1.07x** | **1.14x** | **1.17x** | **1.18x** | **1.24x** | **1.31x** | **1.37x** | **1.41x** |  | **1.58x** |  | **1.48x** |  | **1.51x** |  |  |  |  |  |  |
| entry over kit levers only | 2.04x | 2.03x | 1.84x | 1.71x | 1.75x | 1.64x | 1.74x | 1.64x | 1.66x | 1.69x | 1.86x | 1.66x | 1.67x | 1.69x | 1.71x | 1.74x | 1.76x | 1.84x | 1.86x | 1.76x | 1.75x |
| entry over native | 2.86x | 3.24x | 2.81x | 2.85x | 2.64x | 2.68x | 2.61x | 2.62x | 2.58x | 2.63x | 2.56x | 2.33x | 2.36x | 2.37x | 2.42x | 2.43x | 2.44x | 2.47x | 2.46x |  |  |

OpenFold3 weights on the ColabFold build (fullFold CLI), seconds per seed:

| Tokens | 64 | 128 | 256 | 384 | 512 | 768 | 1024 | 1280 | 1536 | 1792 | 2048 | 2304 | 2560 | 2816 | 3072 | 3584 | 4096 | 4608 | 5120 | 6144 | 7168 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| native (`--mode off`) | 1.30 | 1.70 | 2.56 | 4.21 | 6.01 | 12.25 | 20.75 | 34.10 | 50.11 | 72.45 | 95.15 | 126.0 | 164.9 | 208.2 | 259.3 | 395.4 | 541.8 | 762.9 | 1016.0 |  |  |
| kit levers only (`--no-extra`) | 0.97 | 1.16 | 1.79 | 2.67 | 4.22 | 7.83 | 14.48 | 21.57 | 32.70 | 47.21 | 71.11 | 89.89 | 117.3 | 149.7 | 185.3 | 283.7 | 399.8 | 576.2 | 780.6 | 1245.5 | 1909.4 |
| defaults without the entry | 0.50 | 0.59 | 1.04 | 1.69 | 2.67 | 5.47 | 10.43 | 16.49 | 25.89 |  | 57.44 |  | 96.81 |  | 154.6 |  |  |  |  |  |  |
| with the 10.0 entry (fast mode) | 0.48 | 0.52 | 0.91 | 1.43 | 2.21 | 4.31 | 7.69 | 12.21 | 18.54 | 26.54 | 36.72 | 51.36 | 66.90 | 84.99 | 103.9 | 158.1 | 222.4 | 305.2 | 411.7 | 684.4 | 1116.1 |
| entry over defaults | **1.04x** | **1.14x** | **1.14x** | **1.18x** | **1.21x** | **1.27x** | **1.36x** | **1.35x** | **1.40x** |  | **1.56x** |  | **1.45x** |  | **1.49x** |  |  |  |  |  |  |
| entry over kit levers only | 2.02x | 2.23x | 1.97x | 1.87x | 1.91x | 1.82x | 1.88x | 1.77x | 1.76x | 1.78x | 1.94x | 1.75x | 1.75x | 1.76x | 1.78x | 1.79x | 1.80x | 1.89x | 1.90x | 1.82x | 1.71x |
| entry over native | 2.73x | 3.27x | 2.82x | 2.94x | 2.72x | 2.84x | 2.70x | 2.79x | 2.70x | 2.73x | 2.59x | 2.45x | 2.46x | 2.45x | 2.50x | 2.50x | 2.44x | 2.50x | 2.47x |  |  |

"Defaults without the entry" is the package with the 10.0 entry removed from `gpu_profiles.json`.

The entry's set with one lever left out (speed-up the lever gives; one pass, the whole set run twice: AlphaFold 3 0.88 / 0.87 s at 256, 2.19 / 2.18 s at 512, 7.60 / 7.62 s at 1024, 36.01 / 35.95 s at 2048; OpenFold3 0.91 / 0.90 s at 256, 2.22 / 2.21 s at 512, 7.71 / 7.69 s at 1024, 36.90 / 36.93 s at 2048):

|  | AlphaFold 3, 256 | AlphaFold 3, 512 | AlphaFold 3, 1024 | AlphaFold 3, 2048 | OpenFold3, 256 | OpenFold3, 512 | OpenFold3, 1024 | OpenFold3, 2048 |
|---|---|---|---|---|---|---|---|---|
| `atom_keys` | 1.04x | 1.02x | 1.01x | 1.00x | 1.09x | 1.05x | 1.02x | 1.01x |
| `atom_rows` | 1.06x | 1.06x | 1.04x | 1.01x | 1.06x | 1.05x | 1.04x | 1.02x |
| `diffusion_unroll` | 1.04x | 1.02x | 1.09x | 1.04x | 0.99x | 1.00x | 1.00x | 1.00x |
| `dit_cond_merge` | 1.00x | 1.00x | 1.00x | 1.00x | 1.00x | 1.00x | 1.00x | 1.00x |
| `dit_flat` | 1.03x | 1.01x | 1.03x | 1.01x | 1.08x | 1.04x | 1.03x | 1.00x |
| `dit_gemm` | 1.00x | 1.00x | 1.00x | 0.99x | 1.00x | 1.00x | 1.00x | 1.00x |
| `dit_rowshared` | 1.02x | 1.02x | 1.02x | 1.02x | 1.01x | 1.02x | 1.02x | 1.02x |
| `msa_rows` | 1.03x | 1.02x | 1.01x | 1.00x | 1.02x | 1.02x | 1.01x | 1.00x |
| `of3_logits_hoist` | 1.01x | 1.00x | 1.00x | 0.99x | 1.36x | 1.28x | 1.20x | 1.13x |
| `pairfuse` | 1.02x | 1.04x | 1.04x | 1.02x | 1.01x | 1.03x | 1.03x | 1.02x |
| `template_dedup` | 1.03x | 1.05x | 1.07x | 1.11x | 1.02x | 1.05x | 1.08x | 1.10x |
| `triattn_rows` | 1.06x | 1.11x | 1.30x | 1.52x | 1.05x | 1.11x | 1.30x | 1.51x |

`triattn_rows` is the two sm_100 builds of the kit's CUDA triangle-attention kernels (`cuda_sm90a` from 384 tokens, `cuda_80` behind it), `dit_rowshared` is on from 256 tokens, and `dit_gemm` has cells for 65-768 tokens. The `dit_gemm` row shows nothing because a leave-one-out profile is applied on top of the built-in one: the tile table stays in the profile and `dit_flat` reads it itself. The table is what counts: the entry without it is 1.03-1.07x slower at 128-768 tokens (AlphaFold 3 64: 0.995, 128: 1.057, 192: 1.037, 256: 1.074, 384: 1.048, 512: 1.041, 768: 1.035, 1024: 0.996; OpenFold3 64: 1.006, 128: 1.051, 192: 1.032, 256: 1.053, 384: 1.044, 512: 1.043, 768: 1.034, 1024: 1.001; one pass over the mean of two). `diffusion_unroll` shows nothing for OpenFold3 because that build's sampler is unrolled by `of3_logits_hoist`.

The two triangle-attention rows per call (ms, pair-stack shape, head dim 32; `cuda_80` / `cuda_sm90a`, both sm_100 builds):

| Key mask | 128 | 256 | 320 | 384 | 448 | 512 | 640 | 768 | 1024 | 1280 | 1536 | 2048 | 2560 | 3072 | 4096 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| none | 0.056 / 0.063 (0.89x) | 0.110 / 0.105 (1.05x) | 0.154 / 0.158 (0.97x) | 0.220 / 0.200 (1.10x) | 0.316 / 0.294 (1.07x) | 0.424 / 0.358 (1.18x) | 0.735 / 0.592 (1.24x) | 1.168 / 0.938 (1.25x) | 2.560 / 1.992 (1.29x) | 4.773 / 3.635 (1.31x) | 8.129 / 6.041 (1.35x) | 18.632 / 13.710 (1.36x) | 35.737 / 26.157 (1.37x) | 61.030 / 44.664 (1.37x) | 142.554 / 105.631 (1.35x) |
| last 10 % of the keys (padding) | 0.055 / 0.061 (0.90x) | 0.108 / 0.102 (1.06x) | 0.155 / 0.156 (0.99x) | 0.224 / 0.200 (1.12x) | 0.304 / 0.293 (1.04x) | 0.425 / 0.358 (1.19x) | 0.676 / 0.564 (1.20x) | 1.098 / 0.885 (1.24x) | 2.428 / 1.891 (1.28x) | 4.355 / 3.331 (1.31x) | 7.526 / 5.616 (1.34x) | 17.034 / 12.571 (1.36x) | 32.374 / 23.772 (1.36x) | 56.201 / 41.208 (1.36x) | 129.688 / 96.593 (1.34x) |
| random | 0.059 / 0.072 (0.82x) | 0.119 / 0.120 (0.99x) | 0.183 / 0.197 (0.93x) | 0.262 / 0.261 (1.00x) | 0.377 / 0.398 (0.95x) | 0.518 / 0.487 (1.06x) | 0.923 / 0.833 (1.11x) | 1.523 / 1.351 (1.13x) | 3.370 / 2.889 (1.17x) | 6.381 / 5.383 (1.19x) | 14.232 / 8.978 (1.59x) | 32.932 / 20.685 (1.59x) | 64.120 / 39.548 (1.62x) | 110.128 / 67.463 (1.63x) | 259.733 / 159.503 (1.63x) |

The tile of `cuda_sm90a` is the kit's (3 pair rows x 128 queries per CTA, ring depth 4). Per call over it at 256 / 512 / 1024 / 2048 / 3072 tokens (above 1 = slower): 3 rows with ring depth 3 1.01 / 1.00 / 1.00 / 1.00 / 1.00; 4 rows with depth 3 1.03 / 1.03 / 1.05 / 1.05 / 1.06; 2 rows with depth 2 1.11 / 1.52 / 1.77 / 1.85 / 2.00; 4 rows with depth 4 and 3 rows with depth 5 do not fit the 227 KB of shared memory.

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

The `cuda_80` kernel per call (ms, pair-stack shape, head dim 32; kit tile 4 x 64 / shipped build with the 2 x 64 tile up to 1280 tokens):

| Key mask | 256 | 320 | 448 | 512 | 1024 | 1280 | 1536 | 2048 | 3072 |
|---|---|---|---|---|---|---|---|---|---|
| none | 0.114 / 0.105 | 0.166 / 0.155 | 0.329 / 0.307 | 0.432 / 0.424 | 2.566 / 2.552 | 4.815 / 4.759 | 8.114 / 8.122 | 18.607 / 18.612 | 60.931 / 60.961 |
| last 10 % of the keys (padding) | 0.116 / 0.101 |  |  | 0.436 / 0.421 | 2.444 / 2.412 |  |  | 17.037 / 17.029 | 56.204 / 56.193 |
| random | 0.131 / 0.110 |  |  |  | 3.877 / 3.387 |  |  | 32.963 / 32.908 |  |

The model's key masks are padding masks, so what the tile gains per seed follows the first two rows (1-5 % at 256-448 tokens, under 1 % from 512), not the third. These numbers are from before `cuda_sm90a` was built, when `cuda_80` was the entry's only row.

B200 against H100 SXM5 (seconds on the H100 over seconds on the B200):

| B200 over H100 SXM5 | 256 | 512 | 1024 | 2048 | 3072 | 4096 |
|---|---|---|---|---|---|---|
| AlphaFold 3, native | 1.52x | 1.78x | 1.45x | 1.40x | 1.32x | 1.28x |
| AlphaFold 3, kit levers only | 1.21x | 1.08x | 0.96x | 0.84x | 0.90x | 0.87x |
| AlphaFold 3, fast mode | 1.20x | 1.23x | 1.24x | 1.25x | 1.26x | 1.34x |
| OpenFold3, native | 1.51x | 1.73x | 1.48x | 1.43x | 1.33x | 1.31x |
| OpenFold3, kit levers only | 1.23x | 1.15x | 1.05x | 0.92x | 0.95x | 0.93x |
| OpenFold3, fast mode | 1.17x | 1.22x | 1.24x | 1.25x | 1.28x | 1.29x |

With the kit's levers alone a B200 is slower than an H100 SXM5 at the large sizes: the H100 runs the kit's compiled sm_90a kernels, and the kit has no sm_100 builds of them (the entry's two attention rows are af3-faster's builds).

On the 25 real inputs (128-1216 tokens, AlphaFold 3 weights, 2 seeds x 5 samples) the entry is 1.61x faster than the kit levers alone (1.65x on the 13 inputs with a mean pLDDT of 80 or more); the median CA deviation on those is 0.06 A against 0.53 A between two seeds of the reference, and no input deviates more than its seeds differ.


## OpenFold3 weights on the ColabFold build

`alphafold3-colabfold 3.1.7`, OpenFold3 weights, through the fullFold CLI, the synthetic inputs of the tables above, 3 seeds per run
(the mean of the two steady ones), every chain run twice. "Before" is the build's default lever set as it was that
morning (kit levers, `pairfuse`, `diffusion_unroll`, `template_dedup`, `of3_logits_hoist`, `atom_keys`, `dit_rowshared`,
`triattn_rows`); "now" adds `dit_gemm`, `dit_cond_merge`, `dit_flat`, `msa_rows`, `atom_rows` and the atom blocks' prepared step,
with the key window on compute capability 8.6 and 8.9. See the README's
[OpenFold3 on the ColabFold tree](details.md#openfold3-on-the-colabfold-tree).

### Largest size per card, and the bound on the resident token logits

`OF3_HOIST_MAX_TOKENS`: above the bound the token transformer's pair logits are not kept resident (the atom logits
still are), so the default set fits at least what the kit levers fit. Synthetic inputs on a 64-token grid, one seed of 5 samples
after the compiling one, seconds per seed. "Resident" is the last size that keeps the logits, "without" the sizes above it up to the
largest that fits.

| Card | Memory XLA may use | Bound | Largest: kit levers | Largest: defaults, no bound | Largest: defaults | Resident | Without |
|---|---|---|---|---|---|---|---|
| RTX 5090 | 30.72 GiB | 2760 | 3008 | 2752 | 3008 | 2752: 173.1 | 2816: 216.4, 3008: 262.2 |
| RTX 5090 (repeat) | 30.72 GiB | 2760 | 3008 | 2752 | 3008 | 2752: 173.4 | 2816: 216.8, 3008: 261.3 |
| RTX 5080 | 14.87 GiB | 1796 | 1984 | 1792 | 1984 | 1792: 106.9 | 1856: 148.0, 1920: 155.7, 1984: 170.7 |
| RTX 4090 | 22.90 GiB | 2310 | 2176 | 2304 | 2432 | 2304: 147.4 | 2368: 210.4, 2432: 223.0 |
| RTX 3090 Ti | 22.92 GiB | 2310 | 2176 | 2304 | 2368 | 2304: 210.8 | 2368: 269.8 |
| RTX 4070 Ti SUPER | 14.96 GiB | 1738 | 1664 | 1728 | 1792 | 1728: 134.4 | 1792: 182.0 |
| RTX 4070 SUPER | 10.99 GiB | 1365 | 1408 | 1344 | 1536 | 1344: 99.7 | 1408: 131.3, 1472: 146.2, 1536: 160.5 |
| RTX 4070 | 10.99 GiB | 1365 | 1408 | 1344 | 1536 | 1344: 115.6 | 1408: 144.9, 1472: 162.6, 1536: 176.9 |
| RTX A6000 (8.6) | 43.8 GiB | 3381 | 3072 | not run | 3392 | 3328: 689.0 | 3392: 863.2 |
| A100 40 GB (8.0, `mem604res8.3,mem540res0.7`) | 38.9 GiB | 3336 | 3456 | 3328 | 3456 | 3328: 362.7 | 3392: 445.1, 3456: 463.1 |
| H100 80 GB (9.0, `mem540res0.7`) | 78.5 GiB | 4764 | 5376 | 4736 | 5376 | 4736: 686.6 | 4800: 799.2, 5120: 944.0, 5376: 1077.3 |
| NVIDIA B200 (10.0, fraction 0.99) | 177.3 GiB | 7081 | 7168 run, limit not sought | not run | 7168 run, limit not sought | 6144: 684.4 | 7168: 1116.1 |

Which lever costs the memory, RTX 5090 at 2816 tokens, the default set with one lever left out: without `of3_logits_hoist` it runs
(216.0 s; `dit_cond_merge` and `dit_flat` go with it); without `dit_flat`, `dit_cond_merge`, `dit_gemm`, `dit_rowshared`, `atom_rows`,
`msa_rows`, `atom_keys`, `diffusion_unroll`, `pairfuse` or `template_dedup` it fails on the same 25.7 GiB buffer (26.9 GiB without
`atom_rows`, 25.1 GiB without `atom_keys`). With only the atom part of the hoist: 2752 tokens 206.6 s (173.7 s with both parts),
2816 215.7 s, 3008 258.6 s, 3072 does not fit. A bound one grid step lower (`mem530res4.8`) was tried first and cost 19-31 % at each
card's last resident size (RTX 5090 at 2752: 207.3 s; RTX 5080 at 1792: 132.3 s; RTX 4090 at 2304: 197.6 s; RTX 3090 Ti at 2304:
251.4 s; RTX 4070 Ti SUPER at 1728: 168.8 s; RTX 4070 SUPER at 1344: 130.8 s; RTX 4070 at 1344: 146.1 s).

### RTX 5090 (compute capability 12.0)

| | 64 | 128 | 256 | 512 | 1024 |
|---|---|---|---|---|---|
| default levers before | 0.80 | 1.03 | 2.15 | 4.77 | 17.52 |
| now | 0.50 | 0.72 | 1.43 | 3.80 | 15.21 |
| **now over before** | 1.58x | 1.44x | 1.50x | 1.26x | 1.15x |
| `dit_gemm` | 1.07x | 1.07x | 1.15x | 1.02x | 1.02x |
| `dit_cond_merge` (on top) | 1.11x | 1.08x | 1.04x | 1.02x | 1.00x |
| atom conditioning terms once per sample (on top) | 1.05x | 1.03x | 1.01x | 1.00x | 1.00x |
| `msa_rows` (on top) | 1.01x | 1.02x | 1.03x | 1.03x | 1.03x |
| `atom_rows` (on top) | 1.05x | 1.09x | 1.09x | 1.09x | 1.06x |
| `dit_flat` (on top) | 1.19x | 1.16x | 1.09x | 1.06x | 1.04x |
| the atom blocks' step over prepared operands (on top); 64 / 128 / 256 from four further repeats | 1.04x | 1.03x | 1.02x | 1.01x | 1.00x |
| `atom_keys` window mode (on top); not a default on this capability | 1.01x | 1.05x | 1.00x | 1.01x | 1.01x |

### RTX 5090 (repeat) (compute capability 12.0)

| | 64 | 128 | 256 | 512 | 1024 |
|---|---|---|---|---|---|
| default levers before | 0.83 | 1.08 | 2.16 | 4.71 | 17.63 |
| now | 0.50 | 0.69 | 1.44 | 3.71 | 15.09 |
| **now over before** | 1.65x | 1.56x | 1.50x | 1.27x | 1.17x |
| `dit_gemm`, `dit_cond_merge`, atom terms once per sample, `msa_rows`, `atom_rows` together | 1.33x | 1.31x | 1.34x | 1.18x | 1.12x |
| `dit_flat` and the atom blocks' step over prepared operands (on top) | 1.24x | 1.19x | 1.12x | 1.07x | 1.04x |
| `atom_keys` window mode (on top); not a default on this capability | 1.01x | 1.00x | 1.01x | 1.00x | 1.01x |

### RTX 5080 (compute capability 12.0)

| | 64 | 128 | 256 | 512 | 1024 |
|---|---|---|---|---|---|
| default levers before | 1.10 | 1.61 | 3.27 | 8.84 | 32.93 |
| now | 0.60 | 1.03 | 2.40 | 6.96 | 28.69 |
| **now over before** | 1.83x | 1.56x | 1.36x | 1.27x | 1.15x |
| `dit_gemm`, `dit_cond_merge`, atom terms once per sample, `msa_rows`, `atom_rows` together | 1.38x | 1.28x | 1.21x | 1.20x | 1.09x |
| `dit_flat` and the atom blocks' step over prepared operands (on top) | 1.33x | 1.22x | 1.12x | 1.06x | 1.06x |
| `atom_keys` window mode (on top); not a default on this capability | 0.99x | 1.00x | 1.01x | 1.01x | 1.01x |

### RTX 4090 (compute capability 8.9)

| | 64 | 128 | 256 | 512 | 1024 |
|---|---|---|---|---|---|
| default levers before | 0.93 | 1.27 | 2.33 | 6.78 | 26.43 |
| now | 0.50 | 0.71 | 1.49 | 5.03 | 22.31 |
| **now over before** | 1.86x | 1.78x | 1.56x | 1.35x | 1.18x |
| `dit_gemm` | 1.07x | 1.08x | 1.06x | 1.05x | 1.00x |
| `dit_cond_merge` (on top) | 1.08x | 1.04x | 1.02x | 1.01x | 0.99x |
| atom conditioning terms once per sample (on top) | 1.05x | 1.05x | 1.04x | 1.03x | 1.01x |
| `msa_rows` (on top) | 1.01x | 1.02x | 1.03x | 1.03x | 1.02x |
| `atom_rows` (on top) | 1.07x | 1.10x | 1.11x | 1.10x | 1.09x |
| `dit_flat` (on top) | 1.32x | 1.30x | 1.19x | 1.08x | 1.06x |
| the atom blocks' step over prepared operands (on top); 64 / 128 / 256 from four further repeats | 1.05x | 1.04x | 1.01x | 1.01x | 0.99x |
| `atom_keys` window mode (on top) | 1.03x | 1.00x | 1.00x | 1.00x | 1.01x |

### RTX 4070 Ti SUPER (compute capability 8.9)

| | 64 | 128 | 256 | 512 | 1024 |
|---|---|---|---|---|---|
| default levers before | 1.30 | 1.99 | 4.12 | 11.83 | 43.94 |
| now | 0.75 | 1.29 | 2.87 | 9.32 | 38.23 |
| **now over before** | 1.73x | 1.54x | 1.44x | 1.27x | 1.15x |
| `dit_gemm`, `dit_cond_merge`, atom terms once per sample, `msa_rows`, `atom_rows` together | 1.22x | 1.23x | 1.23x | 1.17x | 1.11x |
| `dit_flat` and the atom blocks' step over prepared operands (on top) | 1.31x | 1.24x | 1.16x | 1.09x | 1.03x |
| `atom_keys` window mode (on top) | 1.08x | 1.01x | 1.00x | 1.00x | 1.00x |

### RTX 4070 SUPER (compute capability 8.9)

| | 64 | 128 | 256 | 512 | 1024 |
|---|---|---|---|---|---|
| default levers before | 1.70 | 2.40 | 5.06 | 14.74 | 54.36 |
| now | 0.99 | 1.50 | 3.41 | 11.35 | 46.76 |
| **now over before** | 1.72x | 1.59x | 1.48x | 1.30x | 1.16x |
| `dit_gemm`, `dit_cond_merge`, atom terms once per sample, `msa_rows`, `atom_rows` together | 1.22x | 1.24x | 1.26x | 1.20x | 1.11x |
| `dit_flat` and the atom blocks' step over prepared operands (on top) | 1.41x | 1.31x | 1.18x | 1.08x | 1.05x |
| `atom_keys` window mode (on top) | 1.00x | 0.98x | 1.00x | 1.00x | 1.00x |

### RTX 4070 (compute capability 8.9)

| | 64 | 128 | 256 | 512 | 1024 |
|---|---|---|---|---|---|
| default levers before | 1.84 | 2.83 | 6.04 | 16.92 | 62.47 |
| now | 1.10 | 1.74 | 4.14 | 13.30 | 54.47 |
| **now over before** | 1.67x | 1.63x | 1.46x | 1.27x | 1.15x |
| `dit_gemm`, `dit_cond_merge`, atom terms once per sample, `msa_rows`, `atom_rows` together | 1.19x | 1.23x | 1.27x | 1.19x | 1.11x |
| `dit_flat` and the atom blocks' step over prepared operands (on top) | 1.41x | 1.28x | 1.15x | 1.07x | 1.03x |
| `atom_keys` window mode (on top) | 1.00x | 1.03x | 1.00x | 1.00x | 1.01x |

### RTX 3090 Ti (compute capability 8.6)

| | 64 | 128 | 256 | 512 | 1024 |
|---|---|---|---|---|---|
| default levers before | 1.42 | 2.20 | 4.15 | 10.32 | 36.73 |
| now | 0.83 | 1.31 | 2.81 | 8.32 | 32.62 |
| **now over before** | 1.70x | 1.68x | 1.48x | 1.24x | 1.13x |
| `dit_gemm`, `dit_cond_merge`, atom terms once per sample, `msa_rows`, `atom_rows` together | 1.29x | 1.33x | 1.29x | 1.15x | 1.09x |
| `dit_flat` and the atom blocks' step over prepared operands (on top) | 1.39x | 1.25x | 1.10x | 1.08x | 1.03x |
| `atom_keys` window mode (on top) | 0.95x | 1.02x | 1.04x | 1.00x | 1.00x |

### NVIDIA GB10 (compute capability 12.1)

| | 64 | 128 | 256 | 512 | 1024 |
|---|---|---|---|---|---|
| default levers before |  | 4.41 |  | 26.09 |  |
| now |  | 2.40 |  | 19.39 |  |
| **now over before** |  | 1.84x |  | 1.35x |  |
| o0 -> o7 |  | 1.84x |  | 1.35x |  |
