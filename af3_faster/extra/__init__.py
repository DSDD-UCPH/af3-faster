"""Extra inference levers on top of the kit's fast mode (the former ``af3x`` package).

  TOKEN_LOGITS_HOIST  diffusion token-transformer pair logits once per sample (token_logits_hoist.py); opt-in, see below
  PAIRFUSE            no triangle-attention transposes + residual adds fused into kernel epilogues (pairfuse.py)
  DIFFUSION_UNROLL    unroll the diffusion head's layer stacks: no per-step slice copies (diffusion_unroll.py)
  TEMPLATE_DEDUP      embed identical (e.g. all-dummy) template slots once (template_dedup.py)
  OF3_LOGITS_HOIST    ColabFold: the kit's pair-logit hoist where it skips that tree on its own, its precompute in a private RNG sequence;
                      steps aside on 3.1.12 and 3.1.13, which precompute the logits themselves (of3_logits_hoist.py)
  ATOM_ADALN_HOIST    the atom transformers' conditioning projections once per sample, not per step (atom_adaln_hoist.py)
  ATOM_KEYS           the atom transformers' key side per atom, gathered after projection or read in place (atom_keys.py, atom_window.py)
  TRIATTN_ROWS        the kit's pre-compiled CUDA triangle-attention row on the cards whose provider tables leave it out (A100, RTX 5090; triattn_rows.py)
  DIT_ROWSHARED       the diffusion transformer's attention on the row-shared kernel, float32 pair bias kept (dit_rowshared.py)
  DIT_COND_MERGE      the 48 conditioning projections of a denoising step as one GEMM (dit_cond_merge.py)
  DIT_GEMM            the diffusion transformer's plain matrix products on a Pallas GEMM (dit_gemm.py)
  DIT_FLAT            the diffusion token transformer's step over operands prepared once per sample; ColabFold tree (dit_flat.py)
  MSA_ROWS            the MSA module on the rows the alignment has, not on 1024 rows of mostly padding (msa_rows.py)
  ATOM_ROWS           the flat atom list sized to the input's atoms, not to 24 per token (atom_rows.py)

They are same-math rewrites of fast mode: the same operations, done once instead of many times or in fewer passes. XLA fuses and
rounds a rewritten program differently, so their output is not bit-identical to fast mode without them; the yardstick is the spread
between two seeds of the same input, measured on real cases (see README). The lever set and its settings are the same on every GPU
(``defaults`` in ``gpu_profiles.json``; ``af3_faster.profiles``), restricted to the levers ported to the installed AlphaFold 3 build.
A lever without a measurable gain is not in the defaults (TOKEN_LOGITS_HOIST: at most 1.7 % at 64-1024 tokens on eight cards, on no
card 2 % in both repeats), so that fast mode stays as close to the kit as the speed allows; ``AF3_FASTER_EXTRA`` can still name it.

MSA_ROWS and ATOM_ROWS act during featurisation: the model is compiled for the rows the features have. A process that featurises
for this one has to apply them too; fullFold's look-ahead featurisation children do (``feat_child.py``).

``install()`` runs after the kit levers (``af3_faster.install.install_fast`` calls it), before the model is first traced.

  AF3_FASTER_EXTRA          default (unset) | none | all | comma list        (legacy: AF3X_LEVERS)
  AF3_FASTER_EXTRA_FORCE=1  also install levers not validated for this AlphaFold 3 build (experiments; legacy: AF3X_FORCE)
  AF3_FASTER_GPU_PROFILE    use the entry of this compute capability instead of the device's
"""
from __future__ import annotations

import atexit
import importlib
import sys

from af3_faster import PREFIX
from af3_faster import profiles
from af3_faster.extra import config

LEVERS = ("token_logits_hoist", "pairfuse", "diffusion_unroll", "template_dedup", "of3_logits_hoist", "atom_adaln_hoist", "atom_keys", "dit_rowshared",
          "triattn_rows", "dit_cond_merge", "dit_gemm", "dit_flat", "msa_rows", "atom_rows")
_STATE = {"installed": None, "profile": None, "skipped": (), "aside": ()}


def selection(environ=None):
    """The raw lever selection: ``None`` (profile default) or a tuple of names."""
    raw = config.from_env("EXTRA", environ)
    if raw is None:
        raw = config.from_env("LEVERS", environ)                 # AF3X_LEVERS (AF3_FASTER_LEVERS is accepted too)
    if raw is None:
        return None
    raw = raw.strip().lower()
    if raw in ("default", "auto"):
        return None
    if raw in ("none", "off", "0", ""):
        return ()
    if raw == "all":
        return LEVERS
    names = tuple(x.strip() for x in raw.split(",") if x.strip())
    unknown = [n for n in names if n not in LEVERS]
    if unknown:
        raise ValueError(f"af3-faster: unknown extra lever(s) {unknown}; choose from {LEVERS}")
    # installed in the order of LEVERS whatever order they were named in: some levers build on the classes others install
    # (dit_cond_merge on token_logits_hoist's transformer; named the other way round it would be covered up and do nothing)
    names = tuple(n for n in LEVERS if n in names)
    return names


def plan(environ=None, profile=None):
    """``(profile, wanted, skipped)``: the levers to install and those dropped because they are not validated for this build."""
    profile = profile or profiles.resolve(environ=environ)
    chosen = selection(environ)
    wanted = tuple(profile.levers) if chosen is None else chosen
    if config.flag("EXTRA_FORCE", False, environ) or config.flag("FORCE", False, environ):
        return profile, wanted, ()
    allowed = profiles.validated_levers(profile.build)
    return profile, tuple(n for n in wanted if n in allowed), tuple(n for n in wanted if n not in allowed)


def _retire_legacy_af3x() -> None:
    """A separately installed ``af3x`` (its fullFold hook calls ``af3x.install()`` right after fast mode) would patch the same
    functions a second time. Make that call a no-op: the levers are installed from here."""
    legacy = sys.modules.get("af3x")
    if legacy is None:
        try:
            legacy = importlib.import_module("af3x")
        except Exception:  # noqa: BLE001  (not installed: nothing to retire)
            return
    if getattr(getattr(legacy, "install", None), "_af3_faster", False):
        return

    def install(*_a, **_k):
        print(f"{PREFIX} EXTRA legacy af3x.install() ignored: its levers are part of af3-faster", flush=True)
        return list(_STATE["installed"] or ())

    install._af3_faster = True
    legacy.install = install


def install(environ=None) -> list:
    """Install the profile's extra levers into this process. Idempotent."""
    if _STATE["installed"] is not None:
        return list(_STATE["installed"])
    profile, wanted, skipped = plan(environ)
    config.set_profile(profile.settings)
    importlib.import_module("af3_faster.extra.smem_fix").install()   # tile-memory cap for tokamax's GLU default (64 tokens on 99 KiB cards); no-op elsewhere
    done, aside = [], []
    from af3_faster import forkargs
    try:
        for name in wanted:
            if importlib.import_module(f"af3_faster.extra.{name}").install() is not False:
                done.append(name)
            else:
                aside.append(name)                      # False: the lever stepped aside by name (it says why on its own line)
    finally:
        forkargs.wrap_installed()                       # last rebinding is done (or a lever raised): the replacement layers bound so far take newer builds' arguments
    _STATE.update(installed=tuple(done), profile=profile, skipped=skipped, aside=tuple(aside))
    dev = profiles.device()
    print(f"{PREFIX} EXTRA profile={profile.id} "
          f"gpu={dev.name.replace(' ', '_') or 'none'} cc={dev.cc or 'none'} build={profile.build or 'none'} "
          f"installed={','.join(done) or 'none'}" + (f" stepped_aside={','.join(aside)}" if aside else ""), flush=True)
    if skipped:
        print(f"{PREFIX} EXTRA skipped={','.join(skipped)} reason=not_validated_for_{profile.build or 'this_build'} "
              f"(AF3_FASTER_EXTRA_FORCE=1 overrides)", flush=True)
    _retire_legacy_af3x()
    if done:
        atexit.register(print_report)
    return done


def report() -> dict:
    out = {}
    for name in _STATE["installed"] or ():
        out[name] = importlib.import_module(f"af3_faster.extra.{name}").report()
    return out


def print_report() -> None:
    def word(v):
        if isinstance(v, dict):
            return "{" + ",".join(f"{k}:{word(x)}" for k, x in sorted(v.items())) + "}"
        if isinstance(v, (list, tuple)):
            return "[" + ",".join(word(x) for x in v) + "]"
        return str(v).replace(" ", "_")
    try:
        parts = [f"{name}={word({k: v for k, v in rep.items() if k != 'installed'})}" for name, rep in report().items()]
        print(f"{PREFIX} EXTRA report {' '.join(parts)}", flush=True)
    except Exception as e:  # noqa: BLE001  (a report line must never fail the run)
        print(f"{PREFIX} EXTRA report error={type(e).__name__}", flush=True)


def installed() -> tuple:
    return tuple(_STATE["installed"] or ())


__all__ = ["LEVERS", "install", "installed", "plan", "report", "selection"]
