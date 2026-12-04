# af3-faster

Runs AlphaFold 3 about 3-5x faster on NVIDIA GPUs, with the same weights and results within seed-to-seed variation. It works on top of an AlphaFold 3 install and changes none of its files.

## Install

Linux (x86-64 or ARM), Python 3.12 or newer. Model weights are not included.

```bash
pip install "af3-faster[alphafold3]"   # no AlphaFold 3 yet: installs it too
pip install af3-faster                 # AlphaFold 3 is already there: leaves it alone
af3-faster doctor                      # READY, or what to fix
```

Tested AlphaFold 3 releases: google-deepmind 3.0.4 and 3.0.5, alphafold3-colabfold 3.1.7. (`alphafold3` on PyPI is an unrelated package.)

## Run

```bash
af3-faster --json_path=in.json --output_dir=out --model_dir=weights
```

All other flags are AlphaFold 3's own (`af3-faster --helpfull`).

| Option | |
|---|---|
| `--mode off` | plain AlphaFold 3 |
| `--model openfold3` | OpenFold3 weights (ColabFold build only) |
| `--no-extra` | only the levers of Anthropic's kit |
| `af3-faster profiles` | the settings this GPU gets |

fullFold uses af3-faster by itself with `fullfold run --mode fast`.

## Speed

Seconds per seed with plain AlphaFold 3 / Anthropic's kit only (`--no-extra`) / **af3-faster**. 5 diffusion samples, synthetic inputs (the first seed also compiles):

| GPU | 256 tokens | 512 tokens | 1024 tokens |
|---|---|---|---|
| B200 | 2.5 / 1.6 / **0.87** | 5.7 / 3.8 / **2.2** | 19.9 / 13.3 / **7.6** |
| H100 SXM5 | 3.7 / 1.9 / **1.0** | 10.3 / 4.1 / **2.7** | 28.9 / 12.7 / **9.4** |
| A100 40 GB | 7.5 / 4.1 / **2.2** | 19.9 / 9.3 / **5.9** | 66.9 / 32.6 / **21.6** |
| RTX 5090 | 4.2 / 2.6 / **1.4** | 11.3 / 6.4 / **3.8** | 39.0 / 23.7 / **15.1** |
| RTX 4090 | 6.4 / 3.3 / **1.5** | 19.6 / 8.9 / **5.0** | 65.9 / 33.1 / **20.8** |
| RTX 5080 | 7.6 / 4.3 / **2.4** | 22.1 / 12.0 / **7.0** | 73.1 / 43.8 / **28.7** |
| RTX 4070 Ti SUPER | 11.1 / 5.6 / **2.9** | 33.2 / 15.1 / **9.2** | 112 / 55.7 / **37.4** |
| RTX 4070 SUPER | 14.4 / 7.1 / **3.4** | 43.7 / 19.1 / **11.2** | 148 / 71.1 / **45.7** |
| RTX 4070 | 16.2 / 8.1 / **4.1** | 46.4 / 21.3 / **13.1** | 157 / 78.7 / **53.6** |
| RTX 3090 Ti | 10.3 / 5.4 / **2.8** | 26.9 / 12.6 / **8.3** | 134 / 44.5 / **32.1** |
| GB10 (DGX Spark) | 28.1 / 14.7 / **6.6** | 77.1 / 38.4 / **19.0** | 249 / 133 / **68.5** |

af3-faster adds the kernel tile sizes the kit lacks for the RTX 3090 Ti and GB10; the kit-only times include them. Settings are chosen by compute capability, not by card name.

## More

- [docs/details.md](https://github.com/DSDD-UCPH/af3-faster/blob/main/docs/details.md): all measurements, what each lever does, every setting, accuracy checks
- [docs/levers_per_card.md](https://github.com/DSDD-UCPH/af3-faster/blob/main/docs/levers_per_card.md): gain per lever and card
- [docs/gpu_optimization_plan.md](https://github.com/DSDD-UCPH/af3-faster/blob/main/docs/gpu_optimization_plan.md): how to tune a new GPU

## Attribution

Most of the speed-up comes from Anthropic's [uplifting-biomolecular-modeling](https://github.com/anthropics/uplifting-biomolecular-modeling) kit. Added here: the pip package, the extra levers, and profiles and kernels for the RTX cards, GB10 and B200. The ColabFold build is [sokrypton/alphafold3](https://github.com/sokrypton/alphafold3); the original is [google-deepmind/alphafold3](https://github.com/google-deepmind/alphafold3), whose `run_alphafold.py` is bundled unchanged (Apache 2.0). Third-party notices: `af3_faster/_core/THIRD_PARTY_NOTICES.md`.
