# af3-faster

Runs AlphaFold 3 about 3-5x faster on NVIDIA GPUs, with the same weights and results within seed-to-seed variation. It works on top of an AlphaFold 3 install and changes none of its files.

## Install

Linux (x86-64 or ARM), Python 3.12 or newer. Model weights are not included.

```bash
pip install af3-faster                    # AlphaFold 3 is already there: leaves it alone

pip install "af3-faster[alphafold3]"      # no AlphaFold 3 yet, google-deepmind's: its dependencies, then
af3-faster setup                          #   builds AlphaFold 3 3.0.4 (needs a C++ compiler, about 10 minutes once)

pip install "af3-faster[colabfold-jax]"   # no AlphaFold 3 yet, sokrypton's colabfold-jax 3.1.21 (also OpenFold3, OpenBind 0)

af3-faster doctor                         # READY, or what to fix
```

google-deepmind does not publish AlphaFold 3 on PyPI, hence the second step. Both builds use the same `alphafold3` package, so install one per environment.

Tested AlphaFold 3 releases: google-deepmind 3.0.4 and 3.0.5, alphafold3-colabfold 3.1.7 to 3.1.21 (every release; 3.1.11 and 3.1.12 are published for Python 3.13 only). A release not on this list runs with Anthropic's kit levers only. (`alphafold3` on PyPI is an unrelated package.)

## Run

```bash
af3-faster --json_path=in.json --output_dir=out --model_dir=weights
```

All other flags are AlphaFold 3's own (`af3-faster --helpfull`).

| Option | |
|---|---|
| `--mode off` | plain AlphaFold 3 |
| `--model openfold3` | OpenFold3 weights (ColabFold build only) |
| `--model openbind0` | OpenBind 0 weights, the OpenFold3 v0.5.0 release (ColabFold build only) |
| `--no-extra` | only the levers of Anthropic's kit |
| `af3-faster profiles` | the settings this GPU gets |

fullFold uses af3-faster by itself with `fullfold run --mode fast`.

## Speed

Seconds per seed with plain AlphaFold 3 / Anthropic's kit only (`--no-extra`) / **af3-faster**. 5 diffusion samples, synthetic inputs (the first seed also compiles):

AlphaFold 3 weights:

| GPU | 256 tokens | 512 tokens | 1024 tokens |
|---|---|---|---|
| B200 | 2.5 / 1.6 / **0.87** | 5.7 / 3.8 / **2.2** | 19.9 / 13.3 / **7.6** |
| H100 SXM5 | 3.7 / 1.9 / **1.0** | 10.3 / 4.1 / **2.7** | 28.9 / 12.7 / **9.4** |
| A100 40 GB | 7.5 / 4.1 / **2.2** | 19.9 / 9.3 / **5.9** | 66.9 / 32.6 / **21.6** |
| RTX 5090 | 4.2 / 2.6 / **1.3** | 11.3 / 6.4 / **3.6** | 39.0 / 23.7 / **14.0** |
| RTX 4090 | 6.4 / 3.3 / **1.4** | 19.6 / 8.9 / **4.6** | 65.9 / 33.1 / **18.1** |
| RTX 5080 | 7.6 / 4.3 / **2.2** | 22.1 / 12.0 / **6.5** | 73.1 / 43.8 / **26.3** |
| RTX 4070 Ti SUPER | 11.1 / 5.6 / **2.8** | 33.2 / 15.1 / **8.8** | 112 / 55.7 / **35.0** |
| RTX 4070 SUPER | 14.4 / 7.1 / **3.3** | 43.7 / 19.1 / **10.7** | 148 / 71.1 / **42.5** |
| RTX 4070 | 16.2 / 8.1 / **4.0** | 46.4 / 21.3 / **12.5** | 157 / 78.7 / **50.3** |
| RTX 3090 Ti | 10.3 / 5.4 / **2.7** | 26.9 / 12.6 / **7.7** | 134 / 44.5 / **28.5** |
| GB10 (DGX Spark) | 28.1 / 14.7 / **6.2** | 77.1 / 38.4 / **18.8** | 249 / 133 / **66.8** |

OpenFold3 weights (ColabFold build, `--model openfold3`):

| GPU | 256 tokens | 512 tokens | 1024 tokens |
|---|---|---|---|
| B200 | 2.6 / 1.8 / **0.91** | 6.0 / 4.2 / **2.2** | 20.8 / 14.5 / **7.7** |
| H100 SXM5 | 3.9 / 2.2 / **1.1** | 10.4 / 4.9 / **2.7** | 30.7 / 15.2 / **9.5** |
| A100 40 GB | 7.3 / 4.5 / **2.2** | 20.6 / 10.8 / **6.0** | 67.9 / 37.9 / **21.8** |
| RTX 5090 | 4.3 / 2.9 / **1.3** | 12.1 / 7.6 / **3.7** | 42.9 / 28.1 / **14.2** |
| RTX 4090 | 6.4 / 3.7 / **1.5** | 22.0 / 11.1 / **4.7** | 75.5 / 41.3 / **18.5** |
| RTX 5080 | 7.8 / 4.8 / **2.3** | 23.6 / 14.1 / **6.7** | 80.1 / 51.7 / **26.5** |
| RTX 4070 Ti SUPER | 11.2 / 6.5 / **2.9** | 35.4 / 18.2 / **8.9** | 123 / 67.4 / **35.5** |
| RTX 4070 SUPER | 14.7 / 8.2 / **3.4** | 46.8 / 23.5 / **10.8** | 161 / 86.9 / **43.1** |
| RTX 4070 | 16.7 / 9.2 / **4.1** | 49.5 / 25.6 / **12.7** | 169 / 94.0 / **50.6** |
| RTX 3090 Ti | 10.5 / 6.0 / **2.8** | 29.2 / 14.6 / **7.8** | 140 / 52.3 / **29.0** |
| GB10 (DGX Spark) | 30.0 / 17.6 / **6.4** | 85.4 / 46.5 / **19.0** | 280 / 175 / **66.8** |

OpenBind 0 weights (ColabFold build, `--model openbind0`) run at OpenFold3's times:

| GPU | 256 tokens | 512 tokens | 1024 tokens |
|---|---|---|---|
| RTX 5090 | 3.8 / 2.6 / **1.3** | 9.8 / 6.3 / **3.7** | 35.5 / 23.0 / **14.1** |
| RTX 4090 | 5.5 / 3.2 / **1.5** | 17.1 / 8.7 / **4.6** | 60.4 / 30.5 / **18.4** |

Anthropic's kit is set up for the A100, H100 and H200. af3-faster adds tuned kernel tile tables for the RTX 40 and 50 series, the RTX 3090 Ti and the GB10 (measured on the RTX 4090, RTX 5090, RTX 3090 Ti and GB10); the kit-only times of all RTX cards and the GB10 are measured with these tables. The kit has no config for the B200, although its kernel library carries pair-stack tiles for that card; af3-faster adds builds of the kit's two CUDA triangle-attention kernels for that card (the kit's binaries do not load there) and tiles for the SwiGLU products of the diffusion module. On the A100 and H100 the kit's tiles for the pair-stack kernels were as fast as any alternative and are kept; only the tiles for the matrix products of the diffusion module were added there. Settings are chosen by compute capability, not by card name.

## More

- [docs/details.md](https://github.com/DSDD-UCPH/af3-faster/blob/main/docs/details.md): all measurements, what each lever does, every setting, accuracy checks
- [docs/levers_per_card.md](https://github.com/DSDD-UCPH/af3-faster/blob/main/docs/levers_per_card.md): gain per lever and card
- [docs/gpu_optimization_plan.md](https://github.com/DSDD-UCPH/af3-faster/blob/main/docs/gpu_optimization_plan.md): how to tune a new GPU

## Attribution

Most of the speed-up comes from Anthropic's [uplifting-biomolecular-modeling](https://github.com/anthropics/uplifting-biomolecular-modeling) kit. Added here: the pip package, the extra levers, and profiles and kernels for the RTX cards, GB10 and B200. The ColabFold build is [sokrypton/alphafold3](https://github.com/sokrypton/alphafold3); the original is [google-deepmind/alphafold3](https://github.com/google-deepmind/alphafold3), whose `run_alphafold.py` is bundled unchanged (Apache 2.0). Third-party notices: `af3_faster/_core/THIRD_PARTY_NOTICES.md`.
