"""ATOM_KEYS: the atom transformers' key side computed per atom, then gathered.

Each block of the diffusion head's atom encoder / decoder attends from subsets of 32 query atoms to the 128-atom window around them.
Stock gathers the window's activations first and then runs the keys' adaptive LayerNorm and the k and v projections on the gathered
rows: 128 key rows per 32 atoms, so every atom is normalised and projected about four times per block. Both are per-row functions.
This lever runs them once per atom (the queries layout) and gathers the projected k and v into the windows: a quarter of the LayerNorm
and GEMM rows, and a gather of bf16 projections in place of the f32 activations.

Modes:
  ``proj``  project per atom, gather k and v. Same math, but not the same GEMM: the projections run on a quarter of the rows,
            and cuBLAS may serve that shape with a kernel that rounds differently (RTX 4090: bit-identical at 128 and 256 tokens, not at 512).
  ``window`` as ``proj``, but the attention kernel reads each subset's key window (128 consecutive atoms) from the per-atom k and v
            in place (``atom_window.py``): the gathered copies of k and v are never made. Same operands as ``proj``.
  ``ln``    normalise per atom, gather, project the gathered window as stock does: the GEMMs keep their shape.
  ``off``   stock order.
Plan (setting ``ATOM_KEYS``, normally from the GPU profile): ``"<max tokens>:<mode>,...,*:<mode>"`` like the unroll plan, e.g.
``256:proj,*:ln``; a bare mode word applies to every size. Which mode is bit-identical at which size is measured per card, not implied.
A plan's bounds are read off the atom list (subsets x 32 / 24), so with ``atom_rows`` (a list of 9 atoms per token for a protein)
a bound stands for about three eighths of the tokens it names; the profiles use one mode for every size.
``window`` gave 2 % per seed in both repeats on 8.6 and 8.9 cards (their profiles' plan) and at most 1.2 % on 12.0 (``proj`` there).

Built on atom_adaln_hoist's block (this lever installs it): the key-side conditioning terms are then precomputed per atom as well.
Needs the kit's ATOM_ATTN kernel, ATOM_COND_HOIST and SAMPLER_BF16 (fast mode on the google-deepmind tree).
"""
from __future__ import annotations

from af3_faster.extra import atom_adaln_hoist as BASE
from af3_faster.extra import config as xcfg

MODES = ("window", "proj", "ln", "off")
DEFAULT_PLAN = "*:proj"
ATOM_SLOTS_PER_TOKEN, QUERIES_PER_SUBSET = 24, 32          # AlphaFold 3's dense atom layout: tokens = subsets * 32 / 24


def parse_plan(spec: str):
    """``"256:proj,*:ln"`` (or a bare mode) -> ``[(256, "proj"), (inf, "ln")]``."""
    import math
    spec = (spec or DEFAULT_PLAN).strip().lower()
    if spec in MODES:
        spec = f"*:{spec}"
    plan = []
    for part in spec.split(","):
        bound, _, mode = part.strip().partition(":")
        if mode not in MODES:
            raise ValueError(f"atom_keys: unknown mode in plan {spec!r} (modes: {MODES})")
        plan.append((math.inf if bound.strip() in ("*", "inf", "") else int(bound), mode))
    if [b for b, _ in plan] != sorted(b for b, _ in plan):
        raise ValueError(f"atom_keys: plan bounds must increase: {spec!r}")
    return plan


def mode_for_subsets(subsets: int, plan) -> str:
    tokens = subsets * QUERIES_PER_SUBSET // ATOM_SLOTS_PER_TOKEN
    for bound, mode in plan:
        if tokens <= bound:
            return mode
    return "off"

_STATE = {"installed": False}


def install() -> bool:
    if _STATE["installed"]:
        return True
    spec = xcfg.get("ATOM_KEYS", DEFAULT_PLAN)
    try:
        plan = parse_plan(spec)
    except ValueError as e:
        if xcfg.from_env("ATOM_KEYS") is None:
            raise
        xcfg.ignored("ATOM_KEYS", spec, e, DEFAULT_PLAN)            # a malformed plan in the environment: the GPU profile's is used
        spec = xcfg.fallback("ATOM_KEYS", DEFAULT_PLAN)
        plan = parse_plan(spec)
    from af3_faster import compat
    if compat.native_has_atom_cond():
        # sokrypton 3.1.x (OpenFold3 weights): the native code hoists the atom conditioning itself, there is no kit ATOM_COND_HOIST transformer for
        # atom_adaln_hoist to build on; the key side is done per atom by its own implementation (atom_keys_native.py).
        from af3_faster.extra import atom_keys_native as NATIVE
        if not NATIVE.install():
            return False
        _STATE["native"] = True
    else:
        if not BASE.install():
            return False
        BASE._OPTIONS["keys_from_queries"] = lambda subsets: mode_for_subsets(subsets, plan)
    _STATE["plan"] = spec
    _STATE["installed"] = True
    return True


def uninstall() -> None:
    if _STATE.get("native"):
        from af3_faster.extra import atom_keys_native as NATIVE
        NATIVE.uninstall()
        _STATE["native"] = False
    BASE._OPTIONS["keys_from_queries"] = False
    _STATE["installed"] = False


def report() -> dict:
    if _STATE.get("native"):
        from af3_faster.extra import atom_keys_native as NATIVE
        return {"plan": _STATE.get("plan"), "native": True, **NATIVE.report()}
    return {"installed": _STATE["installed"], "plan": _STATE.get("plan"), "blocks": BASE._STATE["traced"].get("keys_from_queries", 0),
            "modes": sorted(BASE._STATE.get("key_modes", ()))}
