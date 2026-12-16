"""Regenerate the vendored part of af3_faster/ from the kit (native_fast + the pruned opt_core manifest).

    python tools/build_vendor.py                      # kit checkout two levels up (af3-faster inside the kit's af3_jax/)
    AF3_FASTER_KIT_REPO=/path/to/uplifting-biomolecular-modeling python tools/build_vendor.py

Idempotent. Rewrites the wrapper modules and _core/ of the import package from the kit, then re-applies LOCAL_PATCHES (the
few lines this repository changes in kit files). The modules written here (HANDWRITTEN: the extra levers, GPU profiles,
doctor, ...) are kept as they are. Does not touch pyproject.toml, tests/, or this tools/ directory.
"""
from __future__ import annotations

import ast
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
PKG_ROOT = HERE.parent
REPO = Path(os.environ["AF3_FASTER_KIT_REPO"]).resolve() if os.environ.get("AF3_FASTER_KIT_REPO") else PKG_ROOT.parents[1]
FAST_SRC = REPO / "af3_jax" / "native_fast" / "af3_fast"
CORE_SRC = REPO / "common" / "opt_core" / "opt_core"
CORE_PKG = REPO / "common" / "opt_core"
MANIFEST = HERE / "core_manifest.txt"
DST_PKG = PKG_ROOT / "af3_faster"
DST_CORE = DST_PKG / "_core"
NEW_MOD = "af3_faster._core"

OPT_CORE_RE = re.compile(r"(?<![A-Za-z0-9_])opt_core(?![A-Za-z0-9_])")
AF3_FAST_IDENT_RE = re.compile(r"(?<![A-Za-z0-9_])af3_fast(?![A-Za-z0-9_])")

SKIP_NAMES = {"__pycache__", ".pyc"}

# Package paths that are written in this repository, not generated from the kit: kept across a regeneration.
HANDWRITTEN = ("card.py", "data_files.py", "runners", "doctor.py", "cli.py", "profiles.py", "gpu_profiles.json", "fullfold.py", "extra", "hook", "forkargs.py", "setup_cmd.py",
               "_core/kernels/triattn_xla/bin/cuda/sm_100", "_core/kernels/triattn_xla/bin/cuda/sm_120", "_core/kernels/triattn_xla/bin/cuda/sm_120_2x128", "_core/kernels/triattn_xla/bin/cuda/sm_80_2x128",
               "_core/kernels/triattn_xla/bin/launcher/ffi-0.3/aarch64")

# (file, old, new): lines this repository changes in files copied from the kit. Each ``old`` must occur in the fresh copy.
LOCAL_PATCHES = (
    # COND_SHARE re-implements the 3.0.x ``sample`` body: step aside when native sample() gained arguments.
    ("compat.py",
     """def native_has_atom_cond() -> bool:""",
     """def native_sample_has_param(name: str) -> bool:
    try:
        from alphafold3.model.network import diffusion_head as DH
        return native_has_param(DH.sample, name)
    except Exception:
        return False


def native_has_atom_cond() -> bool:"""),
    ("install.py",
     """    if lever == "ATOM_COND_HOIST" and compat.native_has_atom_cond():
        return NATIVE_SKIP[lever]
""",
     """    if lever == "COND_SHARE":
        # Edit the installed native ``sample`` source rather than replacing it with a hardcoded 3.0.x copy
        # (preserves 3.1.x arguments/branches and any custom fork logic; skips cleanly if anchors differ).
        # The reason names why (wrapped, closure, decorated, foreign_module, anchor_missing, ...): the sampler then runs as installed.
        from af3_faster.extra import cond_share_native
        ok, detail = cond_share_native.native_supported()
        return None if ok else "native_sample_unsupported:" + str(detail).split(":")[0]
    if lever == "ATOM_COND_HOIST" and compat.native_has_atom_cond():
        return NATIVE_SKIP[lever]
"""),
    # COND_SHARE: edit the installed native sample() source (the same carry / scan-input split), never replace it with a hardcoded copy.
    ("levers/cond_share.py",
     """    _STATE["stock"] = DH.sample
    DH.sample = _make(DH)
""",
     """    from af3_faster.extra import cond_share_native
    _STATE["stock"] = DH.sample
    DH.sample = cond_share_native.make(DH, DH.sample, _STATE)
"""),
    # ... so the kit's copy of the 3.0.x body is gone from the lever, and its docstring says what is rebound.
    ("levers/cond_share.py",
     'def _make(DH):\n    import haiku as hk\n    import jax\n    import jax.numpy as jnp\n\n    def sample(denoising_step, batch, key, config):\n        """diffusion_head.sample line for line; the carry is (key, positions) per sample, the scan input is (noise_level, noise_level_prev)\n        shared by the samples of a step."""\n        _STATE["traced"] += 1\n        mask = batch.predicted_structure_info.atom_mask\n\n        def apply_denoising_step(carry, levels):\n            key, positions = carry\n            noise_level, noise_level_prev = levels                        # LEVER: both from the schedule (unbatched under hk.vmap), not from the per-sample carry\n            key, key_noise, key_aug = jax.random.split(key, 3)\n            positions = DH.random_augmentation(rng_key=key_aug, positions=positions, mask=mask)\n            gamma = config.gamma_0 * (noise_level > config.gamma_min)\n            t_hat = noise_level_prev * (1 + gamma)\n            noise_scale = config.noise_scale * jnp.sqrt(jnp.maximum(t_hat**2 - noise_level_prev**2, 0.0))\n            noise = noise_scale * jax.random.normal(key_noise, positions.shape)\n            positions_noisy = positions + noise\n            positions_denoised = denoising_step(positions_noisy, t_hat)   # t_hat unbatched: the step\'s conditioning is traced once for the num_samples samples\n            grad = (positions_noisy - positions_denoised) / t_hat\n            d_t = noise_level - t_hat\n            positions_out = positions_noisy + config.step_scale * d_t * grad\n            return (key, positions_out), positions_out\n\n        num_samples = config.num_samples\n        noise_levels = DH.noise_schedule(jnp.linspace(0, 1, config.steps + 1))\n        key, noise_key = jax.random.split(key)\n        positions = jax.random.normal(noise_key, (num_samples,) + mask.shape + (3,))\n        positions *= noise_levels[0]\n        init = (jax.random.split(key, num_samples), positions)\n        step = hk.vmap(apply_denoising_step, in_axes=(0, None), split_rng=(not hk.running_init()))\n        result, _ = hk.scan(step, init, (noise_levels[1:], noise_levels[:-1]), unroll=4)\n        _, positions_out = result\n        final_dense_atom_mask = jnp.tile(mask[None], (num_samples, 1, 1))\n        return {"atom_positions": positions_out, "mask": final_dense_atom_mask}\n\n    sample._cond_share = True\n    return sample\n\n\n',
     ""),
    ("levers/cond_share.py",
     "Scope: ``diffusion_head.sample`` is REPLACED by this module's ``sample`` (same signature, same body but for the carry/input split). It is\ninstalled FIRST among the tree levers",
     "Scope: ``diffusion_head.sample`` is rebound to the INSTALLED sampler's own source with that carry/input split made by exact text edits\n(``af3_faster/extra/cond_share_native.py``): the tree's arguments, branches and ``unroll`` stay, and a sampler the edits do not fit, or\none that is wrapped, decorated, a closure or from another module, is left as it is (the lever is skipped by name). It is\ninstalled FIRST among the tree levers"),
    # cuda_80 on compute capability 10.0 and 12.x: af3-faster's own sm_100 / sm_120 builds of the same kernel (bin/cuda/sm_100, bin/cuda/sm_120), chosen by the device's arch; the kit measured the row on 8.0 only.
    ('_core/kernels/triattn_xla/_sm80.py', 'def lib_entry() -> Optional[dict]:\n    for b in binaries("cuda"):\n        if b.get("role") == "sm80_fwd":\n            return b\n    return None\n', 'def _arch() -> str:\n    """The library arch that serves this device: the 2x128 builds on compute capability 12.0 / 8.6 / 8.9, sm_120 on the other 12.x and sm_100 on 10.x\n    (af3-faster\'s builds of the same kernel), else sm_80 (the kit\'s library)."""\n    try:\n        import jax\n        cc = str(jax.devices()[0].compute_capability)\n        if cc in ARCH_BY_CC:\n            return ARCH_BY_CC[cc]\n        return "sm_120" if cc.startswith("12.") else "sm_100" if cc.startswith("10.") else "sm_80"\n    except Exception:  # noqa: BLE001 - no device: the kit\'s own library\n        return "sm_80"\n\n\ndef lib_entry() -> Optional[dict]:\n    arch = _arch()\n    for b in binaries("cuda"):\n        if b.get("role") == "sm80_fwd" and b.get("arch", "sm_80") == arch:\n            return b\n    return None\n'),
    ("_core/kernels/triattn_xla/_sm80.py", '    if cc != "8.0":\n        return "compute capability %s (the binary is sm_80 and measured on 8.0 only)" % cc\n', '    if cc not in ("8.0", "8.6", "8.9", "10.0", "12.0", "12.1"):\n        return "compute capability %s (the binaries are sm_80 / sm_100 / sm_120, measured on 8.0 / 8.6 / 8.9 / 10.0 / 12.0 / 12.1 only)" % cc\n'),
    # cuda_sm90a on compute capability 10.0: af3-faster's own sm_100 build of the same kernel (bin/cuda/sm_100/libtriattn_mw_cuda.so; the kernel uses mma.sync, TMA and
    # mbarrier but no wgmma, so it compiles for compute_100), chosen by the device's arch; the kit measured the row on 9.0 only. The lse variant has no sm_100 build.
    ("_core/kernels/triattn_xla/_cuda.py", 'def lib_entry(role: str = "fwd") -> Optional[dict]:\n', 'def _arch() -> str:\n    """The library arch that serves this device: sm_100 on compute capability 10.x (af3-faster\'s build of the same kernel), else sm_90a."""\n    try:\n        import jax\n        cc = str(jax.devices()[0].compute_capability)\n        return "sm_100" if cc.startswith("10.") else "sm_90a"\n    except Exception:  # noqa: BLE001 - no device: the kit\'s own library\n        return "sm_90a"\n\n\ndef lib_entry(role: str = "fwd") -> Optional[dict]:\n'),
    ("_core/kernels/triattn_xla/_cuda.py", '    for b in binaries("cuda"):\n        if b.get("role", "fwd") == role:\n            return b\n    return None\n', '    arch = _arch()\n    for b in binaries("cuda"):\n        if b.get("role", "fwd") == role and b.get("arch", "sm_90a") == arch:\n            return b\n    return None\n'),
    ("_core/kernels/triattn_xla/_cuda.py", '    if cc != "9.0":\n        return "compute capability %s (the binary is sm_90a: 9.0 only)" % cc\n', '    if cc not in ("9.0", "10.0"):\n        return "compute capability %s (the binaries are sm_90a and sm_100: 9.0 and 10.0 only)" % cc\n'),
    # host libraries per machine type: the kit ships x86-64 builds only, af3-faster adds aarch64 builds (NVIDIA GB10).
    ("_core/kernels/triattn_xla/__init__.py",
     """def binaries(kind: Optional[str] = None) -> List[dict]:
    return [b for b in manifest().get("binaries", []) if kind is None or b.get("kind") == kind]
""",
     """def machine() -> str:
    \"\"\"This host's machine type as the manifest names it (x86_64, aarch64).\"\"\"
    import platform
    m = platform.machine().lower()
    return {"amd64": "x86_64", "arm64": "aarch64"}.get(m, m)


def binaries(kind: Optional[str] = None) -> List[dict]:
    \"\"\"Manifest entries of a kind. Host libraries (launcher, CUDA libraries) only for this machine type: an entry without 'machine' is an
    x86-64 build (the kit ships no others); af3-faster adds aarch64 builds for the NVIDIA GB10. Cubins are device code and are not filtered.\"\"\"
    here = machine()
    return [b for b in manifest().get("binaries", []) if (kind is None or b.get("kind") == kind)
            and (b.get("kind") not in ("launcher", "cuda") or b.get("machine", "x86_64") == here)]
"""),
    # HOIST_LOGITS: keep the block index a run-time value (ptxas miscompiles the kernel XLA builds from constant offsets, see the comment).
    ("levers/hoist_logits.py",
     """            flat = jnp.reshape(pre, (nsb * sbs,) + tuple(pre.shape[2:]))
""",
     """            flat = jnp.reshape(pre, (nsb * sbs,) + tuple(pre.shape[2:]))
            # With the layer stacks unrolled (extra/diffusion_unroll.py) the block index is a constant and XLA copies all blocks' logits
            # out of `flat` in one kernel with constant byte offsets (loop_dynamic_slice_fusion, 24 outputs). ptxas 12.9.86 miscompiles
            # that kernel at its default optimisation level: run alone on an RTX 5090 with known data, the kernels XLA emitted for 1856,
            # 1984, 2048 and 2112 tokens read or write outside their buffers or leave outputs unwritten (correct with ptxas -O0 and with
            # the driver's PTX compiler), and from about 2144 tokens ptxas segfaults on it. In the model: NaN, or silently wrong logits.
            # A barrier keeps the index a run-time value, so XLA does not build that kernel. AF3_FASTER_HOIST_INDEX_BARRIER=0 removes it.
            word = (os.environ.get("AF3_FASTER_HOIST_INDEX_BARRIER", "") or "").strip().lower()
            index_barrier = word not in OFF_WORDS
            _STATE["index_barrier"] = bool(index_barrier)
"""),
    ("levers/hoist_logits.py",
     """                    lg = jax.lax.dynamic_index_in_dim(flat, i * sbs + j, keepdims=False)
""",
     """                    idx = i * sbs + j
                    if index_barrier:
                        idx = jax.lax.optimization_barrier(jnp.asarray(idx, jnp.int32))
                    lg = jax.lax.dynamic_index_in_dim(flat, idx, keepdims=False)
"""),
    # the CTA geometry table per library arch (the sm_100 and sm_120 builds change head dim 32 small-S).
    ('_core/kernels/triattn_xla/_sm80.py', 'GEOMETRY = {16: {"big": (2, 128), "small": (4, 64)}, 32: {"big": (4, 128), "small": (4, 64)}, 64: {"big": (1, 128), "small": (2, 64)}}\n', 'GEOMETRY = {16: {"big": (2, 128), "small": (4, 64)}, 32: {"big": (4, 128), "small": (4, 64)}, 64: {"big": (1, 128), "small": (2, 64)}}\n# The RTX 5090 build (bin/cuda/sm_120, tools/build_triattn_sm120.py) differs for head dim 32 small-S only: 2 rows x 64 queries per CTA, two CTAs per SM in 49.5 KB each\n# (the kit\'s 4 rows x 64 queries needs 74 KB: one CTA per 102,400-byte SM on that card). Everything else is the kit\'s.\n# The B200 build (bin/cuda/sm_100, tools/build_triattn_sm100.py) has the same head dim 32 small-S tile with three CTAs per SM (233,472 bytes of shared memory each).\n# The 2x128 builds (bin/cuda/sm_120_2x128 for 12.0, bin/cuda/sm_80_2x128 for 8.6 / 8.9; tools/build_triattn_variant.py) serve EVERY size of head dim 32 with one\n# geometry: 2 rows x 128 queries per CTA in 49.5 KB, two independent CTAs per SM, with the kernel\'s row sums by arithmetic, the bias streamed as bf16 and (12.0)\n# the ring refill issued inside the second phase. The kit\'s library stays the one of 8.0, the earlier sm_120 build the one of 12.1 (GB10, built on the card).\n_G2X128 = {**GEOMETRY, 32: {"big": (4, 128), "small": (2, 128)}}\nGEOMETRY_BY_ARCH = {"sm_80": GEOMETRY, "sm_100": {**GEOMETRY, 32: {"big": (4, 128), "small": (2, 64)}}, "sm_120": {**GEOMETRY, 32: {"big": (4, 128), "small": (2, 64)}},\n                    "sm_120_2x128": _G2X128, "sm_80_2x128": _G2X128}\nARCH_BY_CC = {"12.0": "sm_120_2x128", "8.6": "sm_80_2x128", "8.9": "sm_80_2x128"}\n'),
    ("_core/kernels/triattn_xla/_sm80.py", '    g = GEOMETRY[int(D)]\n    return FIX_LIST + 3 * max(tiles(*g["big"]), tiles(*g["small"]))\n', '    g = GEOMETRY_BY_ARCH[_arch()][int(D)]\n    return FIX_LIST + 3 * max(tiles(*g["big"]), tiles(*g["small"]))\n'),
    ("_core/kernels/triattn_xla/_sm80.py", '            if lib.triattn_sm80_xla_geometry(D, small, g) == 0 and (int(g[0]), int(g[4])) != GEOMETRY[D][key]:\n                _STATE["load_error"] = "geometry table mismatch for D %d %s: library (R %d, BM %d) vs module %s" % (D, key, int(g[0]), int(g[4]), GEOMETRY[D][key])\n', '            if lib.triattn_sm80_xla_geometry(D, small, g) == 0 and (int(g[0]), int(g[4])) != GEOMETRY_BY_ARCH[_arch()][D][key]:\n                _STATE["load_error"] = "geometry table mismatch for D %d %s: library (R %d, BM %d) vs module %s" % (D, key, int(g[0]), int(g[4]), GEOMETRY_BY_ARCH[_arch()][D][key])\n'),
    # HOIST_LOGITS: nothing to lift on trees that build the per-block pair LayerNorm inside the block (sokrypton 3.1.7).
    ("levers/hoist_logits.py",
     """    from alphafold3.model.network import diffusion_transformer as DT

    orig = not compat.native_has_conditioning_only()
""",
     """    from alphafold3.model.network import diffusion_transformer as DT

    missing = [n for n in ("_normalized", "_pair_logits_from_normalized", "_stack") if not hasattr(DT, n)]
    if missing:
        # e.g. sokrypton/alphafold3 3.1.7 builds the per-block pair LayerNorm inside the block: nothing to lift.
        _STATE["skipped"] = "diffusion_transformer lacks " + ",".join(missing)
        print(f"{PREFIX} HOIST_LOGITS skipped: {_STATE['skipped']}", flush=True)
        return False

    orig = not compat.native_has_conditioning_only()
"""),
    # GPU profile (tile rows) before, extra levers after, the kit levers.
    ("install.py",
     """def install_fast() -> None:""",
     """def _apply_gpu_profile() -> None:
    \"\"\"Kernel tile rows a GPU profile lends to a card without a table of its own, and the driver-memory guard of the compiled
    triangle multiplication (both before any pair kernel is installed).\"\"\"
    from af3_faster import profiles
    word = profiles.apply_tiles(profiles.resolve())
    if word not in ("default", "kit"):
        print(f"{PREFIX} PROFILE tiles={word}", flush=True)
    guard = profiles.guard_trimul_xla(profiles.resolve())
    if guard:
        why = "host_cpu" if "machine=" in guard else "driver_memory (a smaller XLA_CLIENT_MEM_FRACTION keeps the compiled kernel)"
        print(f"{PREFIX} PROFILE trimul_xla={guard.replace(' ', ' trimul_xla_')} reason={why}", flush=True)


def _install_extra() -> None:
    \"\"\"The extra levers (af3_faster.extra): after the kit levers, before the model is first traced.\"\"\"
    from af3_faster import extra
    extra.install()


def install_fast() -> None:"""),
    ("install.py",
     """    atexit.register(lambda: R.print_report(_TREE, _HOIST, _SKIPS))
    _install_cache_key()
""",
     """    atexit.register(lambda: R.print_report(_TREE, _HOIST, _SKIPS))
    _apply_gpu_profile()
    _install_cache_key()
"""),
    ("install.py",
     """    _install_tree(late=True)
    _count_hoist()
    R.refuse_held()
""",
     """    _install_tree(late=True)
    _count_hoist()
    R.refuse_held()
    _install_extra()
"""),
    # CLI: the ``profiles`` subcommand and the extra-lever flags (af3_faster.cli).
    ("__main__.py",
     """    _reexec_if_needed()
    mode, rest = _split_mode(argv)
    rest = _consume_fast_flags(rest)
""",
     """    if argv and argv[0] == "profiles":
        _reexec_if_needed()
        from af3_faster.cli import profiles_main
        profiles_main(argv[1:])
        return
    _reexec_if_needed()
    mode, rest = _split_mode(argv)
    rest = _consume_fast_flags(rest)
    from af3_faster import cli
    rest = cli.consume(rest)
"""),
    ("__main__.py",
     """``--model openfold3|openbind0`` needs alphafold3-colabfold; google-deepmind orig is AF3 only.
\"\"\"""",
     """``--model openfold3|openbind0`` needs alphafold3-colabfold; google-deepmind orig is AF3 only.

Extra levers (af3_faster.extra; one set for every GPU, ``af3-faster profiles`` prints it):
``--extra=none|all|<names>`` (``--no-extra``), ``--gpu-profile=<compute capability>``, ``--unroll=<plan>``.
\"\"\""""),
    # plain pip install: card detection before JAX, --help without AlphaFold 3, the bundled run_alphafold.py
    ('__main__.py',
     'from af3_faster import compat\n',
     'from af3_faster import card as cards\nfrom af3_faster import compat\n'),
    ('__main__.py',
     '    os.environ.setdefault("XLA_FLAGS", XLA_DEFAULT)\n    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "true")\n    os.environ.setdefault("XLA_CLIENT_MEM_FRACTION", "0.90")\n',
     '    cards.apply_env(cards.detect(cards.index_from(sys.argv)), XLA_DEFAULT)\n    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "true")\n'),
    ('__main__.py',
     '    if argv and argv[0] == "doctor":',
     '    if not argv or argv[0] in ("-h", "--help", "help"):\n        print(__doc__.strip() + "\\n\\n    af3-faster doctor      is this machine ready, and what is missing\\n"\n'
     '              "    af3-faster setup       install google-deepmind AlphaFold 3 3.0.4 (after pip install af3-faster[alphafold3])\\n"\n'
     '              "    af3-faster --helpfull  every flag of AlphaFold 3 itself")\n        return\n'
     '    if argv[0] == "setup":\n        from af3_faster.setup_cmd import main as setup_main\n        sys.exit(setup_main(argv[1:]))\n'
     '    if argv[0] == "doctor":'),
    ('__main__.py',
     '    if mode == "fast" or (\n',
     '    from af3_faster import data_files\n    data_files.ensure()\n    gpu = cards.detect(cards.index_from(rest))\n    if gpu and gpu.cc < cards.NATIVE_BELOW:\n        if mode == "fast":\n            print(f"{PREFIX} compute capability {gpu.cc}: no bf16 tensor cores, AlphaFold 3 runs without the fast kernels", flush=True)\n        mode = "off"\n        if not any(t.startswith("--flash_attention_implementation") for t in rest):\n            rest = ["--flash_attention_implementation=xla", *rest]\n    if mode == "fast" or (\n'),
    ('compat.py',
     '        here = parent\n    raise FileNotFoundError(',
     '        here = parent\n    from af3_faster import profiles, runners\n    build = profiles.alphafold3_build()\n    bundled = runners.path(build)\n    if bundled and os.path.isfile(bundled):\n        return bundled\n    raise FileNotFoundError('),
    ('compat.py',
     'cannot find run_alphafold.py next to alphafold3; set',
     "cannot find run_alphafold.py for {build or 'alphafold3'}; set"),
    ('__main__.py',
     '    if not compat.of3_supported():\n        rest = compat.drop_model_flag(rest)\n',
     '    if not compat.of3_supported():\n        rest = compat.drop_model_flag(rest)\n    else:\n        data_files.accept_unpacked_weights()\n        rest = [*data_files.cache_flag(rest), *rest]\n    data_files.preinit_tokamax()\n'),
    # one archive per architecture instead of 160 files (pack_k2b)
    ('_core/kernels/triattn_xla/_k2b.py',
     '        with open(os.path.join(PKG_DIR, m["file"]), "rb") as fh:\n            data = fh.read()\n        why = binary_refusal(',
     '        folder, name = os.path.split(m["file"])\n        with zipfile.ZipFile(os.path.join(PKG_DIR, folder + ".zip")) as pack:      # tools/build_vendor.py pack_k2b: one archive per architecture\n            data = pack.read(name)\n        why = binary_refusal('),
    ('_core/kernels/triattn_xla/_k2b.py', 'import os\n', 'import os\nimport zipfile\n'),
    # HOIST_LOGITS: alphafold3-colabfold 3.1.12 and 3.1.13 precomputed the diffusion transformer's pair logits itself (and its head returns them):
    # the lever's job is done natively there, and its head wrapper expects the two values of the other releases.
    ('install.py',
     '    if lever == "DIFFUSION_HOIST" and compat.native_has_conditioning_only():\n        return "native_pair_atom_cond"\n',
     '    if lever == "DIFFUSION_HOIST" and compat.native_has_conditioning_only():\n        return "native_pair_atom_cond"\n'
     '    if lever == "HOIST_LOGITS" and compat.native_precomputes_pair_logits():\n        return "native_pair_logits_precompute"\n'),
    ('compat.py',
     'def native_sample_has_param(name: str) -> bool:',
     'def native_precomputes_pair_logits() -> bool:\n'
     '    """alphafold3-colabfold 3.1.12 and 3.1.13: the diffusion transformer precomputes its pair logits once per sample (gone again in 3.1.14).\n'
     '    Asked of every class beneath the name: once levers are bound over the stock class, the name\'s own ``__call__`` is theirs."""\n'
     '    try:\n'
     '        from alphafold3.model.network import diffusion_transformer as DT\n'
     '        return any(native_has_param(c.__dict__["__call__"], "precompute_pair_logits")\n'
     '                   for c in DT.Transformer.__mro__ if "__call__" in c.__dict__)\n'
     '    except Exception:\n'
     '        return False\n'
     '\n'
     '\n'
     'def native_sample_has_param(name: str) -> bool:'),
    # FlashPairformer failed to import: the tree levers bound before it (TRIMUL_CD, TTR, TRIATT_XLA) still run, and on
    # alphafold3-colabfold >= 3.1.15 they are called with residual= (af3_faster.forkargs; otherwise wrapped at the end of extra.install()).
    ('install.py',
     '        return\n    _install_tree(late=True)\n',
     '        from af3_faster import forkargs\n'
     '        forkargs.wrap_installed()                  # the tree levers bound above still have to take newer builds\' layer arguments\n'
     '        return\n    _install_tree(late=True)\n'),
)

EXTRA_LICENSES = (
    (CORE_PKG / "LICENSE", DST_CORE / "LICENSE"),
    (CORE_PKG / "THIRD_PARTY_NOTICES.md", DST_CORE / "THIRD_PARTY_NOTICES.md"),
    (CORE_PKG / "third_party_licenses" / "jax-xla-ffi.Apache-2.0.txt", DST_CORE / "third_party_licenses" / "jax-xla-ffi.Apache-2.0.txt"),
    (CORE_PKG / "third_party_licenses" / "Triton.MIT.txt", DST_CORE / "third_party_licenses" / "Triton.MIT.txt"),
    (CORE_PKG / "LICENSE", PKG_ROOT / "LICENSE"),
)


def die(msg: str) -> None:
    print(f"build_vendor: {msg}", file=sys.stderr)
    raise SystemExit(1)


def load_manifest() -> list[str]:
    if not MANIFEST.is_file():
        die(f"missing {MANIFEST}; run tools/trace_opt_core.py first")
    out = []
    for line in MANIFEST.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        out.append(s)
    return out


def rewrite_opt_core(text: str) -> str:
    return OPT_CORE_RE.sub(NEW_MOD, text)


def rewrite_wrapper(text: str) -> str:
    text = text.replace("af3-fast", "af3-faster")
    text = AF3_FAST_IDENT_RE.sub("af3_faster", text)
    text = text.replace("AF3_FAST_BOOTED", "AF3_FASTER_BOOTED")
    text = text.replace("AF3_FAST_REPO", "AF3_FASTER_REPO")
    text = rewrite_opt_core(text)
    return text


def copy_file(src: Path, dst: Path, rewriter) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if src.suffix == ".py":
        text = src.read_text(encoding="utf-8")
        dst.write_text(rewriter(text), encoding="utf-8")
    else:
        shutil.copy2(src, dst)


def copy_wrapper() -> None:
    if not FAST_SRC.is_dir():
        die(f"missing {FAST_SRC}")
    for src in FAST_SRC.rglob("*"):
        if not src.is_file():
            continue
        if "__pycache__" in src.parts or src.suffix == ".pyc":
            continue
        rel = src.relative_to(FAST_SRC)
        copy_file(src, DST_PKG / rel, rewrite_wrapper)


# Pre-compiled kernels of the kit (Apache-2.0, built by the kit from its own sources with nvcc / Triton; see kernels/triattn_xla/NOTICE): the XLA-FFI
# packages ``triattn_xla`` (CUDA triangle attention for cc 9.0 and 8.0, Triton cubins for sm_80 / sm_90, the launcher) and ``trimul_xla`` (the CUDA
# triangle-multiplication cubins for cc 9.0). Without them the lever rows that use them refuse by name and the portable Pallas rows serve instead (about 1.2x
# slower per seed on an H100). Copied byte for byte; every file is listed with its sha256 in the package's own manifest / SHA256SUMS.
BINARY_TREES = ("kernels/triattn_xla/bin", "kernels/trimul_xla/pkg/v1/build")
BINARY_FILES = ("kernels/trimul_xla/pkg/v1/CELLS.json", "kernels/trimul_xla/pkg/v1/VERSION", "kernels/trimul_xla/pkg/v1/SHA256SUMS",
                "kernels/trimul_xla/pkg/v1/README.md")


# af3-faster's own builds of the kit's kernels (from the kit's sources, the 2x128 builds with tools/triattn_patches; kept in this repository, never copied from the kit). The kit's manifest.json
# and SHA256SUMS of the package do not list them, so register_own_binaries() adds them after every copy of those two files.
OWN_BINARIES = ("kernels/triattn_xla/bin/cuda/sm_100/libtriattn_sm80_xla.so",
                "kernels/triattn_xla/bin/cuda/sm_100/libtriattn_mw_cuda.so",
                "kernels/triattn_xla/bin/cuda/sm_120/libtriattn_sm80_xla.so",
                "kernels/triattn_xla/bin/cuda/sm_120/aarch64/libtriattn_sm80_xla.so",
                "kernels/triattn_xla/bin/cuda/sm_120_2x128/libtriattn_sm80_xla.so",
                "kernels/triattn_xla/bin/cuda/sm_80_2x128/libtriattn_sm80_xla.so",
                "kernels/triattn_xla/bin/launcher/ffi-0.3/aarch64/libtriattn_xla_launch.so")


def register_own_binaries() -> None:
    for rel in OWN_BINARIES:
        so = DST_CORE / rel
        if not so.is_file():
            die(f"own binary missing: {so}")
        pkg = DST_CORE / rel.split("/bin/")[0]
        brel = "bin/" + rel.split("/bin/")[1]
        sha = sha256_file(so)
        meta = json.loads(so.with_suffix(".json").read_text(encoding="utf-8"))
        meta.update({"file": brel, "sha256": sha, "bytes": so.stat().st_size})
        man = json.loads((pkg / "manifest.json").read_text(encoding="utf-8"))
        man["binaries"] = [b for b in man["binaries"] if b.get("file") != brel] + [meta]
        (pkg / "manifest.json").write_text(json.dumps(man, indent=1, sort_keys=True) + "\n", encoding="utf-8")
        lines = [l for l in (pkg / "SHA256SUMS").read_text(encoding="utf-8").splitlines() if not l.endswith(brel)]
        (pkg / "SHA256SUMS").write_text("\n".join(lines + [f"{sha}  {brel}"]) + "\n", encoding="utf-8")


K2B = "kernels/triattn_xla/bin/k2b"


def pack_k2b() -> None:
    """The kit's 80 small Triton kernels as one archive per architecture. Their digests stay in SHA256SUMS, one per kernel, and are checked
    at load; the .json next to each repeats its manifest.json entry and is left out. Same input, same bytes (fixed dates and order)."""
    import zipfile
    for folder in sorted(p for p in (DST_CORE / K2B).iterdir() if p.is_dir()):
        with zipfile.ZipFile(folder.with_suffix(".zip"), "w", zipfile.ZIP_DEFLATED, compresslevel=9) as pack:
            for f in sorted(folder.glob("*.cubin")):
                pack.writestr(zipfile.ZipInfo(f.name), f.read_bytes(), zipfile.ZIP_DEFLATED, 9)
        shutil.rmtree(folder)


def own_files() -> list[str]:
    return list(OWN_BINARIES) + [r.replace(".so", ".json") for r in OWN_BINARIES]


def binary_files() -> list[str]:
    out = list(BINARY_FILES)
    for tree in BINARY_TREES:
        out += sorted(str(p.relative_to(CORE_SRC)) for p in (CORE_SRC / tree).rglob("*") if p.is_file() and "__pycache__" not in p.parts)
    return out


def copy_core(files: list[str]) -> None:
    files = list(files) + binary_files()
    missing = [r for r in files if not (CORE_SRC / r).is_file()]
    if missing:
        die("manifest paths missing in opt_core:\n  " + "\n  ".join(missing[:20]))
    for rel in files:
        src = CORE_SRC / rel
        copy_file(src, DST_CORE / rel, rewrite_opt_core)
    (DST_CORE / "py.typed").write_text("", encoding="utf-8")
    for src, dst in EXTRA_LICENSES:
        if src.is_file():
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_info() -> dict:
    def run(args):
        try:
            return subprocess.check_output(args, cwd=REPO, text=True).strip()
        except (subprocess.CalledProcessError, FileNotFoundError):
            return ""

    sha = run(["git", "rev-parse", "HEAD"])
    dirty = run(["git", "diff", "--name-only", "--", "common/opt_core"])
    ver_src = (CORE_SRC / "__init__.py").read_text(encoding="utf-8")
    m = re.search(r'__version__\s*=\s*"([^"]+)"', ver_src)
    return {
        "git_sha": sha,
        "dirty_opt_core_files": [l for l in dirty.splitlines() if l.strip()],
        "upstream_version": m.group(1) if m else "unknown",
    }


def write_vendored(files: list[str]) -> None:
    info = git_info()
    digest = {rel: sha256_file(DST_CORE / rel) for rel in list(files) + binary_files() + own_files() + [f"{K2B}/{a}.zip" for a in ("sm_80", "sm_90")] if (DST_CORE / rel).is_file()}
    doc = {
        "upstream_package": "opt_core",
        "upstream_version": info["upstream_version"],
        "git_sha": info["git_sha"],
        "folded_uncommitted": [
            "kernels/fpf_pallas_serve.py TILE_TABLES own:8.9 (RTX 4090) and own:12.0 (RTX 5090)",
            "kernels/pallas/serve.py probe: eager_constant_folding(False) instead of ensure_compile_time_eval",
        ],
        "dirty_opt_core_files": info["dirty_opt_core_files"],
        "files": digest,
    }
    (DST_CORE / "VENDORED.json").write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def apply_wrapper_extras() -> None:
    """Native discovery, doctor, and version checks on top of the copied af3-fast sources."""
    compat = DST_PKG / "compat.py"
    text = compat.read_text(encoding="utf-8")
    if "ENV_RUN" not in text:
        text = text.replace(
            'ENV_REPO = "AF3_FASTER_REPO"',
            'ENV_REPO = "AF3_FASTER_REPO"\nENV_RUN = "AF3_RUN_ALPHAFOLD"\nMIN_NATIVE = (3, 1, 7)\n'
            'FLAVOR_COLABFOLD = "colabfold"\nFLAVOR_ORIG = "orig"\nFLAVOR_MISSING = "missing"',
        )
    old_find = '''def find_run_alphafold(environ=os.environ) -> str:
    """Native ``run_alphafold.py``. Editable install: walk up from alphafold3.__file__."""
    for key in (ENV_REPO, "AF3_JAX_REPO"):
        root = (environ.get(key) or "").strip()
        if root:
            p = os.path.join(os.path.abspath(root), "run_alphafold.py")
            if os.path.isfile(p):
                return p
'''
    new_find = '''def find_run_alphafold(environ=os.environ) -> str:
    """Native ``run_alphafold.py``. Editable install: walk up from alphafold3.__file__."""
    explicit = (environ.get(ENV_RUN) or "").strip()
    if explicit:
        p = os.path.abspath(explicit)
        if os.path.isfile(p):
            return p
        raise FileNotFoundError(f"{PREFIX} {ENV_RUN}={explicit} is not a file")
    for key in (ENV_REPO, "AF3_FAST_REPO", "AF3_JAX_REPO"):
        root = (environ.get(key) or "").strip()
        if root:
            p = os.path.join(os.path.abspath(root), "run_alphafold.py")
            if os.path.isfile(p):
                return p
'''
    if old_find not in text:
        die("compat.find_run_alphafold preamble not found for overlay")
    text = text.replace(old_find, new_find)
    text = text.replace(
        'f"{PREFIX} cannot find run_alphafold.py next to alphafold3; set {ENV_REPO} to the native checkout"',
        'f"{PREFIX} cannot find run_alphafold.py next to alphafold3; set {ENV_RUN} to the native script (or {ENV_REPO} to the checkout)"',
    )
    old_ok = '''def native_stack_ok() -> tuple[bool, str]:
    """Whether the importable alphafold3 is the colabfold tree (decoded_ccd + cpp)."""
    try:
        import alphafold3  # noqa: F401
    except Exception as e:
        return False, f"alphafold3_missing:{type(e).__name__}:{e}"
    try:
        from alphafold3.constants import decoded_ccd  # noqa: F401
    except Exception:
        return False, "alphafold3_not_native:missing_decoded_ccd"
    try:
        import alphafold3.cpp  # noqa: F401
    except Exception as e:
        return False, f"alphafold3_cpp_missing:{type(e).__name__}"
    return True, getattr(alphafold3, "__file__", "imported")
'''
    new_ok = '''def _version_tuple(text: str) -> tuple[int, ...]:
    parts = []
    for tok in re.split(r"[^0-9]+", str(text or "").strip()):
        if tok.isdigit():
            parts.append(int(tok))
    return tuple(parts or (0,))


def native_version() -> str:
    """Installed alphafold3 version (colabfold dist, orig dist, or alphafold3.version)."""
    try:
        import importlib.metadata as md
        for name in ("alphafold3-colabfold", "alphafold3"):
            try:
                return md.version(name)
            except Exception:
                continue
    except Exception:
        pass
    try:
        from alphafold3.version import __version__ as ver
        if ver:
            return str(ver)
    except Exception:
        pass
    try:
        import alphafold3
        ver = getattr(alphafold3, "__version__", None)
        if ver:
            return str(ver)
    except Exception:
        pass
    return "0"


def native_has_decoded_ccd() -> bool:
    try:
        from alphafold3.constants import decoded_ccd  # noqa: F401
        return True
    except Exception:
        return False


def native_flavor() -> str:
    """``colabfold`` (sokrypton OF3 fork), ``orig`` (google-deepmind), or ``missing``."""
    try:
        import alphafold3  # noqa: F401
    except Exception:
        return FLAVOR_MISSING
    if native_has_decoded_ccd():
        return FLAVOR_COLABFOLD
    return FLAVOR_ORIG


def of3_supported(flavor: Optional[str] = None) -> bool:
    """OF3 / openbind0 exist only on alphafold3-colabfold (``--model`` + decoded_ccd)."""
    return (flavor or native_flavor()) == FLAVOR_COLABFOLD


def native_stack_ok() -> tuple[bool, str]:
    """Importable alphafold3 with cpp + jax/haiku/tokamax. Colabfold also needs decoded_ccd at >= 3.1.7."""
    import importlib
    try:
        import alphafold3  # noqa: F401
    except Exception as e:
        return False, f"alphafold3_missing:{type(e).__name__}:{e}"
    flavor = native_flavor()
    ver = native_version()
    if flavor == FLAVOR_COLABFOLD and _version_tuple(ver) < MIN_NATIVE:
        return False, f"alphafold3_too_old:{ver}<3.1.7"
    try:
        import alphafold3.cpp  # noqa: F401
    except Exception as e:
        return False, f"alphafold3_cpp_missing:{type(e).__name__}"
    for name in ("jax", "haiku", "tokamax"):
        try:
            importlib.import_module(name)
        except Exception as e:
            return False, f"{name}_missing:{type(e).__name__}:{e}"
    return True, f"{flavor}:{getattr(alphafold3, '__file__', 'imported')}"
'''
    if "import re" not in text.split("def ", 1)[0]:
        text = text.replace("import inspect\nimport os\n", "import inspect\nimport os\nimport re\n")
    if old_ok not in text:
        die("compat.native_stack_ok not found for overlay")
    text = text.replace(old_ok, new_ok)
    old_param = '''def native_has_param(fn, name: str) -> bool:
    try:
        return name in inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False


def native_has_conditioning_only() -> bool:
'''
    new_param = '''def native_has_param(fn, name: str) -> bool:
    try:
        return name in inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False


def call_native(fn, *args, **kwargs):
    """Call ``fn``, dropping kwargs the native signature does not accept."""
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return fn(*args, **kwargs)
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()):
        return fn(*args, **kwargs)
    accepted = {
        name
        for name, p in sig.parameters.items()
        if p.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
    }
    return fn(*args, **{k: v for k, v in kwargs.items() if k in accepted})


def native_has_conditioning_only() -> bool:
'''
    if old_param not in text:
        die("compat.native_has_param not found for overlay")
    text = text.replace(old_param, new_param, 1)
    if "def drop_model_flag(" not in text:
        text = text.rstrip() + '''


def drop_model_flag(argv: list[str]) -> list[str]:
    """Orig has no ``--model``; strip it so absl does not see an unknown flag."""
    out = []
    i = 0
    while i < len(argv):
        tok = argv[i]
        if tok.startswith("--model=") and not tok.startswith("--model_dir"):
            i += 1
            continue
        if tok == "--model" and i + 1 < len(argv) and not argv[i + 1].startswith("-"):
            i += 2
            continue
        out.append(tok)
        i += 1
    return out
'''
        text += "\n"
    compat.write_text(text, encoding="utf-8")

    main_py = DST_PKG / "__main__.py"
    mtext = main_py.read_text(encoding="utf-8")
    needle = '''def main(argv: list[str] | None = None) -> None:
    argv = list(sys.argv[1:] if argv is None else argv)
    _reexec_if_needed()
'''
    insert = '''def main(argv: list[str] | None = None) -> None:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "doctor":
        _reexec_if_needed()
        from af3_faster.doctor import main as doctor_main
        doctor_main(argv[1:])
        return
    _reexec_if_needed()
'''
    if needle not in mtext:
        die("__main__.main preamble not found for overlay")
    mtext = mtext.replace(needle, insert, 1)
    old_script = """    script = compat.find_run_alphafold()
    repo = os.path.dirname(script)
"""
    new_script = """    try:
        script = compat.find_run_alphafold()
    except FileNotFoundError as e:
        print(f"{e}; exit {EXIT_NOT_ACTIVE}", flush=True)
        sys.exit(EXIT_NOT_ACTIVE)
    repo = os.path.dirname(script)
"""
    if old_script not in mtext:
        die("__main__ find_run_alphafold call not found for overlay")
    mtext = mtext.replace(old_script, new_script, 1)
    mtext = mtext.replace(
        "from af3_faster import EXIT_NOT_ACTIVE, FAST_MODELS, PREFIX",
        "from af3_faster import EXIT_NOT_ACTIVE, FAST_MODELS, OF3_MODELS, PREFIX",
        1,
    )
    old_gate = '''def _gate_model(argv: list[str]) -> str:
    model = compat.parse_model_flag(argv)
    if not compat.fast_allowed(model):
'''
    new_gate = '''def _gate_model(argv: list[str]) -> str:
    model = compat.parse_model_flag(argv)
    flavor = compat.native_flavor()
    if model in OF3_MODELS and not compat.of3_supported(flavor):
        print(
            f"{PREFIX} NOT ACTIVE: model={model} OF3 weights are not available on google-deepmind alphafold3 "
            f"(use alphafold3-colabfold for --model {'|'.join(OF3_MODELS)}); "
            f"exit {EXIT_NOT_ACTIVE}",
            flush=True,
        )
        sys.exit(EXIT_NOT_ACTIVE)
    if not compat.fast_allowed(model):
'''
    if old_gate not in mtext:
        die("__main__._gate_model not found for overlay")
    mtext = mtext.replace(old_gate, new_gate, 1)
    old_fast = '''    if mode == "fast":
        model = _gate_model(rest)
'''
    new_fast = '''    if mode == "fast" or (
        compat.parse_model_flag(rest) in OF3_MODELS and not compat.of3_supported()
    ):
        model = _gate_model(rest)
'''
    if old_fast not in mtext:
        die("__main__ fast gate call not found for overlay")
    mtext = mtext.replace(old_fast, new_fast, 1)
    old_stack = '''            f"{PREFIX} NOT ACTIVE: {where}; pip install -e the native checkout "
            f"(AF3_FASTER_REPO={repo}) so importable alphafold3 matches {script}; "
            f"exit {EXIT_NOT_ACTIVE}",
'''
    new_stack = '''            f"{PREFIX} NOT ACTIVE: {where}; pip install -e the native checkout "
            f"(google-deepmind/alphafold3 or alphafold3-colabfold; AF3_FASTER_REPO={repo}) "
            f"so importable alphafold3 matches {script}; "
            f"exit {EXIT_NOT_ACTIVE}",
'''
    if old_stack not in mtext:
        die("__main__ native_stack_ok message not found for overlay")
    mtext = mtext.replace(old_stack, new_stack, 1)
    old_off = '''        sys.exit(EXIT_NOT_ACTIVE)
    if mode == "off":
'''
    new_off = '''        sys.exit(EXIT_NOT_ACTIVE)
    if not compat.of3_supported():
        rest = compat.drop_model_flag(rest)
    if mode == "off":
'''
    if old_off not in mtext:
        die("__main__ drop_model_flag insertion point not found for overlay")
    mtext = mtext.replace(old_off, new_off, 1)
    main_py.write_text(mtext, encoding="utf-8")

    init_py = DST_PKG / "__init__.py"
    itext = init_py.read_text(encoding="utf-8")
    itext = itext.replace('__version__ = "0.1.0"', '__version__ = "0.4.2"')
    init_py.write_text(itext, encoding="utf-8")

    sbf = DST_PKG / "levers" / "sampler_bf16.py"
    st = sbf.read_text(encoding="utf-8")
    if "from af3_faster import compat" not in st:
        st = st.replace("from af3_faster import PREFIX\n", "from af3_faster import PREFIX\nfrom af3_faster import compat\n", 1)
    st = st.replace(
        "return stock_aln(x, single_cond, name, global_config=global_config, atom=atom, **kwargs)",
        "return compat.call_native(\n                stock_aln, x, single_cond, name, global_config=global_config, atom=atom, **kwargs\n            )",
        1,
    )
    st = st.replace(
        "return stock_azi(x, num_channels, single_cond, global_config, name, project=project, atom=atom, **kwargs)",
        "return compat.call_native(\n                stock_azi, x, num_channels, single_cond, global_config, name, project=project, atom=atom, **kwargs\n            )",
        1,
    )
    st = st.replace(
        '"compute_dtype": U.compute_dtype,',
        '"compute_dtype": getattr(U, "compute_dtype", None),\n        "utils": U,',
        1,
    )
    st = st.replace(
        "U.compute_dtype = _force_sampler_f32(U.compute_dtype)",
        "if _STATE[\"stock\"][\"compute_dtype\"] is not None:\n        U.compute_dtype = _force_sampler_f32(_STATE[\"stock\"][\"compute_dtype\"])",
        1,
    )
    st = st.replace(
        "U.compute_dtype = st[\"compute_dtype\"]",
        "if st.get(\"compute_dtype\") is not None:\n        st[\"utils\"].compute_dtype = st[\"compute_dtype\"]",
        1,
    )
    sbf.write_text(st, encoding="utf-8")

    dattn = DST_PKG / "levers" / "dattn.py"
    dt = dattn.read_text(encoding="utf-8")
    if "from af3_faster import compat" not in dt:
        dt = dt.replace("import os\nimport re\n", "import os\nimport re\n\nfrom af3_faster import compat\n", 1)
    dt = dt.replace(
        "x = DT.adaptive_layernorm(x, single_cond, name=name, global_config=global_config)",
        "x = compat.call_native(DT.adaptive_layernorm, x, single_cond, name=name, global_config=global_config)",
        1,
    )
    dattn.write_text(dt, encoding="utf-8")

    atom = DST_PKG / "levers" / "atom_attn.py"
    at = atom.read_text(encoding="utf-8")
    if "from af3_faster import compat" not in at:
        at = at.replace(
            "import importlib.util\nimport os\nimport sys\n",
            "import importlib.util\nimport os\nimport sys\n\nfrom af3_faster import compat\n",
            1,
        )
    at = at.replace(
        'x_q = DT.adaptive_layernorm(x_q, single_cond_q, name=f"{name}q", global_config=global_config, atom=True)',
        'x_q = compat.call_native(DT.adaptive_layernorm, x_q, single_cond_q, name=f"{name}q", global_config=global_config, atom=True)',
        1,
    )
    at = at.replace(
        'x_k = DT.adaptive_layernorm(x_k, single_cond_k, name=f"{name}k", global_config=global_config, atom=True)',
        'x_k = compat.call_native(DT.adaptive_layernorm, x_k, single_cond_k, name=f"{name}k", global_config=global_config, atom=True)',
        1,
    )
    at = at.replace(
        "return DT.adaptive_zero_init(weighted_avg, x_q.shape[-1], single_cond_q, global_config, name, atom=True)",
        "return compat.call_native(DT.adaptive_zero_init, weighted_avg, x_q.shape[-1], single_cond_q, global_config, name, atom=True)",
        1,
    )
    atom.write_text(at, encoding="utf-8")


def apply_local_patches() -> None:
    """LOCAL_PATCHES on the freshly copied kit files; a patch whose anchor is gone stops the build by name."""
    for rel, old, new in LOCAL_PATCHES:
        path = DST_PKG / rel
        text = path.read_text(encoding="utf-8")
        if old not in text:
            die(f"local patch anchor not found in {rel}: {old.strip().splitlines()[0]!r}")
        path.write_text(text.replace(old, new, 1), encoding="utf-8")


def stash_handwritten(tmp: Path) -> None:
    for rel in HANDWRITTEN:
        src = DST_PKG / rel
        if not src.exists():
            die(f"handwritten path missing: {src}")
        (tmp / rel).parent.mkdir(parents=True, exist_ok=True)
        if src.is_dir():
            shutil.copytree(src, tmp / rel, ignore=shutil.ignore_patterns("__pycache__"))
        else:
            shutil.copy2(src, tmp / rel)


def restore_handwritten(tmp: Path) -> None:
    for rel in HANDWRITTEN:
        src, dst = tmp / rel, DST_PKG / rel
        if dst.is_dir():
            shutil.rmtree(dst)
        elif dst.exists():
            dst.unlink()
        if src.is_dir():
            shutil.copytree(src, dst)
        else:
            shutil.copy2(src, dst)


def leftover_opt_core(root: Path) -> list[str]:
    hits = []
    for p in root.rglob("*.py"):
        if "__pycache__" in p.parts:
            continue
        text = p.read_text(encoding="utf-8")
        for i, line in enumerate(text.splitlines(), 1):
            if OPT_CORE_RE.search(line):
                hits.append(f"{p.relative_to(root)}:{i}:{line.strip()[:160]}")
    return hits


def unresolved_lazy_imports(root: Path) -> list[str]:
    """import_module('af3_faster._core....') must resolve to a vendored file."""
    bad = []
    pkg = "af3_faster._core"
    for p in root.rglob("*.py"):
        if "__pycache__" in p.parts:
            continue
        try:
            tree = ast.parse(p.read_text(encoding="utf-8"))
        except SyntaxError as e:
            bad.append(f"{p}: syntax {e}")
            continue
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            is_imp = (isinstance(func, ast.Attribute) and func.attr == "import_module") or (
                isinstance(func, ast.Name) and func.id in {"__import__", "import_module"}
            )
            if not is_imp or not node.args:
                continue
            arg0 = node.args[0]
            if not isinstance(arg0, ast.Constant) or not isinstance(arg0.value, str):
                continue
            name = arg0.value
            if not name.startswith(pkg):
                continue
            rel = name[len(pkg) :].lstrip(".").replace(".", "/")
            if not rel:
                continue
            if not ((root / (rel + ".py")).is_file() or (root / rel / "__init__.py").is_file()):
                bad.append(f"{p.relative_to(DST_PKG)}:{node.lineno} import_module({name!r}) not vendored")
    return bad


def main() -> int:
    files = load_manifest()
    if not FAST_SRC.is_dir():
        die(f"missing {FAST_SRC} (set AF3_FASTER_KIT_REPO to the kit checkout)")
    with tempfile.TemporaryDirectory() as tmp:
        stash_handwritten(Path(tmp) / "handwritten")
        backup = Path(tmp) / "package"
        shutil.copytree(DST_PKG, backup, ignore=shutil.ignore_patterns("__pycache__"))
        try:
            shutil.rmtree(DST_PKG)
            DST_PKG.mkdir(parents=True)
            copy_wrapper()
            copy_core(files)
            apply_wrapper_extras()
            apply_local_patches()
            restore_handwritten(Path(tmp) / "handwritten")
            register_own_binaries()          # after the restore: the binaries are kept in this repository (HANDWRITTEN), then listed in the kit's manifest / sums
            pack_k2b()
        except BaseException:
            # A step that stops (e.g. a kit that moved on from a LOCAL_PATCHES anchor) must not leave half a package behind.
            shutil.rmtree(DST_PKG, ignore_errors=True)
            shutil.copytree(backup, DST_PKG)
            print("build_vendor: package restored to its state before this run", file=sys.stderr)
            raise
    write_vendored(files)
    hits = leftover_opt_core(DST_PKG)
    if hits:
        die("leftover opt_core references:\n  " + "\n  ".join(hits[:40]))
    lazy = unresolved_lazy_imports(DST_CORE)
    if lazy:
        die("lazy import to unvendored module:\n  " + "\n  ".join(lazy[:40]))
    n_py = sum(1 for p in DST_PKG.rglob("*.py") if "__pycache__" not in p.parts)
    size = sum(p.stat().st_size for p in DST_PKG.rglob("*") if p.is_file())
    print(f"vendored {DST_PKG}  py={n_py} bytes={size} (~{size/1e6:.1f}MB)  core_files={len(files)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
