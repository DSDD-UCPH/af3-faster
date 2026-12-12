"""OF3_LOGITS_HOIST: run af3-faster's HOIST_LOGITS on ColabFold 3.1.7 (pair-logit projections once per sample, not per step).

OpenFold3 weights give the diffusion token transformer 24 *per-block* pair LayerNorms + Linears over the [N, N, 128] pair
conditioning (``model_config.PER_BLOCK_PAIR_LAYER_NORM``). The conditioning does not depend on the noisy positions or the
noise level, but sokrypton/alphafold3 3.1.7 recomputes all 24 projections inside every one of the 200 denoising steps (HRH1,
RTX 5090: OF3 costs +0.97 s/seed over AF3 weights on this tree, results/of3_gpu).

af3-faster's ``levers/hoist_logits.py`` lifts them out of the step loop, but it refuses to install on 3.1.7 because that tree builds
the LayerNorm and projection inline in the block, without the two helpers (``DT._normalized``, ``DT._pair_logits_from_normalized``)
that the later ColabFold trees (3.1.14) have. This lever supplies the two helpers with the same math and the same Haiku parameter
names as 3.1.7's inline code, then calls af3-faster's installer:

  * ``_normalized(x)`` is the identity, and ``_pair_logits_from_normalized(x, ...)`` is ``hm.Linear(hm.LayerNorm(x))`` with the
    block's own module names, so the hoisted computation is op for op the one 3.1.7 runs in the step (3.1.14's helper folds the
    LayerNorm scale into the weights instead: a different rounding);
  * the precompute then runs the 24 projections once per sample and the step indexes the resident [24, H, N, N] logits.

Nothing here applies to models without ``PER_BLOCK_PAIR_LAYER_NORM`` (AF3 weights): af3-faster's transformer checks that at run time
and calls the native code. The stash is 24 * 16 * N^2 * 4 bytes (1.6 GiB at N=1024, 6.4 GiB at N=2048).

``OF3_HOIST_MAX_TOKENS`` bounds the token count whose token logits are kept resident: above it the atom logits are still hoisted and the
token transformer projects its pair logits in the step, as the build does (the levers that add to the precompute fall back with it).
Without a bound the program with the stash needs more memory than the kit levers alone and its largest size is smaller (RTX 5090,
synthetic inputs: 2752 tokens against 3008). The value is a token count, or ``mem<k>res<r>`` for ``k * sqrt(GiB - r)`` tokens of the
memory XLA may use (no bound when that is unknown); empty is no bound.
"""
from __future__ import annotations

import inspect
import math

from af3_faster.extra import config as xcfg

_STATE = {"installed": False, "shimmed": [], "af3_faster": None, "max_tokens": None, "skipped_size": 0}


def parse_max_tokens(raw, mem_gib=None):
    """``OF3_HOIST_MAX_TOKENS`` -> the largest token count that keeps its token logits resident (``math.inf``: no bound).

    ``""`` is no bound, ``"2048"`` a token count, ``"mem520res5.3"`` (or ``"mem520"``) ``int(520 * sqrt(mem_gib - 5.3))`` tokens; a memory
    bound is no bound while ``mem_gib`` is ``None`` (the memory XLA may use is not known). Several bounds separated by commas: the
    smallest applies (two lines through the measured sizes of a capability whose cards do not lie on one)."""
    raw = str(raw or "").strip().lower()
    if not raw:
        return math.inf

    def one(term):
        if term.startswith("mem"):
            k, _, reserve = term[3:].partition("res")
            k, reserve = float(k), (float(reserve) if reserve else 0.0)
            if k <= 0 or reserve < 0:
                raise ValueError(term)
            if mem_gib is None:
                return math.inf
            return int(k * math.sqrt(max(float(mem_gib) - reserve, 0.0)))
        value = float(term)
        if value < 0 or value != int(value):
            raise ValueError(term)
        return int(value)

    try:
        return min(one(term.strip()) for term in raw.split(","))
    except ValueError:
        raise ValueError(f"af3-faster: OF3_HOIST_MAX_TOKENS: {raw!r} is not a token count or mem<k>[res<GiB>], or several of them "
                         "separated by commas") from None


def max_tokens():
    """The bound for this process, resolved once at the first trace (a memory bound reads the GPU's memory limit then)."""
    if _STATE["max_tokens"] is None:
        mem = None
        raws = (xcfg.from_env("OF3_HOIST_MAX_TOKENS"), xcfg.fallback("OF3_HOIST_MAX_TOKENS", ""))   # a malformed first falls to the second
        if any("mem" in str(r or "").lower() for r in raws):
            from af3_faster.extra import diffusion_unroll as DU
            mem = DU.memory_gib()
        _STATE["max_tokens"] = xcfg.resolve("OF3_HOIST_MAX_TOKENS", lambda r: parse_max_tokens(r, mem), "")
    return _STATE["max_tokens"]


def native_seam():
    """``levers/hoist_logits`` when it is installed on a tree whose own diffusion head hoists its conditioning (a ``conditioning_only``
    call: the ColabFold tree), else ``None``. The levers that add work to that per-sample precompute (``dit_cond_merge``, ``dit_flat``,
    ``atom_keys``) ask here.

    The head class is looked at through every wrapper. A lever's subclass may take ``*args, **kwargs`` and so hide the native signature
    (``diffusion_unroll``'s does): reading ``DiffusionHead.__call__`` as it is rebound says "no conditioning_only" on this tree in a real
    run. That is also why the kit's lever runs its google-deepmind precompute on this tree as well (``HL._STATE["orig"]``): harmless, the
    native precompute comes after it in every sample and replaces the stash."""
    try:
        from af3_faster.levers import hoist_logits as HL
        from alphafold3.model.network import diffusion_head as DH
        from alphafold3.model.network import diffusion_transformer as DT
    except Exception:  # noqa: BLE001
        return None
    if not HL._STATE.get("installed") or not hasattr(DT, "_stack"):
        return None
    for cls in DH.DiffusionHead.__mro__:
        fn = cls.__dict__.get("__call__")
        try:
            if fn is not None and "conditioning_only" in inspect.signature(fn).parameters:
                return HL
        except (TypeError, ValueError):
            continue
    return None


def _shim_helpers(DT) -> list:
    import jax.numpy as jnp
    hm = DT.hm
    added = []
    if not hasattr(DT, "_normalized"):
        def _normalized(x, eps=1e-5):
            return x        # the LayerNorm runs inside _pair_logits_from_normalized, exactly as 3.1.7 builds it in the block

        DT._normalized = _normalized
        added.append("_normalized")
    if not hasattr(DT, "_pair_logits_from_normalized"):
        def _pair_logits_from_normalized(pair_hat, num_head, dtype, create_offset):
            pair_act = hm.LayerNorm(name="pair_input_layer_norm", use_fast_variance=False, create_offset=create_offset)(pair_hat)
            return hm.Linear(num_head, name="pair_logits_projection")(pair_act)

        DT._pair_logits_from_normalized = _pair_logits_from_normalized
        added.append("_pair_logits_from_normalized")
    return added


def _isolate_rng(HL) -> str:
    """Run af3-faster's precompute in a private Haiku RNG sequence (see the module docstring); ``AF3_FASTER_OF3HL_PARTS`` token|atom limits what is stashed
    (diagnostics). Idempotent."""
    if _STATE.get("wrapped"):
        return _STATE["wrapped"]
    import haiku as hk
    import jax
    part = xcfg.get("OF3HL_PARTS", "both").strip().lower()
    stock_pre = HL._precompute

    def _precompute(head, pair_cond, atom_cond):
        # The precompute opens layer stacks (token logits), and every layer_stack takes a key from the surrounding Haiku RNG
        # sequence. Left alone that shifts the key stream the sampler draws its noise from, so every sample would be a different
        # (statistically equivalent) draw than without the hoist. A private dummy sequence keeps the outer one untouched.
        with hk.with_rng(jax.random.PRNGKey(0)):
            stock_pre(head, pair_cond, atom_cond)
        if pair_cond is not None and "token" in HL._STASH and int(pair_cond.shape[0]) > max_tokens():
            # too large to keep 24 blocks of pair logits resident: the step projects them, and the stash traced above is dead code
            HL._STASH.pop("token", None)
            _STATE["skipped_size"] += 1
        if part == "atom":
            HL._STASH.pop("token", None)
        elif part == "token":
            HL._STASH["atom"] = {}

    HL._precompute = _precompute
    _STATE["wrapped"] = part
    return part


def install() -> bool:
    if _STATE["installed"]:
        return True
    from alphafold3.model.network import diffusion_transformer as DT
    from af3_faster.levers import hoist_logits as HL
    if HL._STATE.get("installed"):
        # Trees that have the helpers (ColabFold 3.1.14): af3-faster installed its hoist itself; only the RNG isolation is missing there.
        _isolate_rng(HL)
        _STATE.update(installed=True, af3_faster="installed by af3-faster; the extra lever isolated its RNG use")
        print("[af3-faster] EXTRA of3_logits_hoist: af3-faster HOIST_LOGITS was already active; its precompute now runs in a private RNG sequence", flush=True)
        return True
    from af3_faster import compat
    if compat.native_precomputes_pair_logits():
        # alphafold3-colabfold 3.1.12 and 3.1.13 precompute these pair logits themselves (and their head hands them on): nothing left to hoist
        _STATE.update(installed=False, af3_faster="stepped aside: native_pair_logits_precompute")
        print("[af3-faster] EXTRA of3_logits_hoist: stepped aside (this build precomputes the pair logits itself)", flush=True)
        return False
    if not hasattr(DT, "_stack"):
        raise RuntimeError("of3_logits_hoist: diffusion_transformer has no _stack")
    _STATE["shimmed"] = _shim_helpers(DT)
    HL._STATE["skipped"] = ""
    ok = bool(HL.install())
    if ok:
        _isolate_rng(HL)
    _STATE.update(installed=ok, af3_faster="installed by the extra lever" if ok else "af3-faster refused: " + str(HL._STATE.get("skipped")))
    if not ok:
        raise RuntimeError("of3_logits_hoist: " + _STATE["af3_faster"])
    print(f"[af3-faster] EXTRA of3_logits_hoist: shimmed {','.join(_STATE['shimmed']) or 'nothing'}; af3-faster HOIST_LOGITS active", flush=True)
    return True


def report() -> dict:
    from af3_faster.levers import hoist_logits as HL
    return {"installed": _STATE["installed"], "shimmed": _STATE["shimmed"], "max_tokens": _STATE["max_tokens"],
            "skipped_size": _STATE["skipped_size"], "traced": dict(HL._STATE.get("traced", {}))}
