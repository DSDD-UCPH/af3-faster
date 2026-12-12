"""DIFFUSION_UNROLL: unroll the layer stacks inside the diffusion head (inference only).

Why (nsys, RTX 4090, 1024 tokens, fast mode): the diffusion transformer runs its 24 blocks as
``hk.experimental.layer_stack`` loops (6 super-blocks x 4 blocks), so every block slices its pair-logit bias
(f32[16, N, N], 64 MB at N=1024) and its weights (e.g. f32[768, 3072]) out of the stacked arrays with the loop
index. XLA emits those dynamic slices as device-to-device copies, re-done at every one of the 200 denoising
steps: per seed ~68k copies, ~545 GB, 1.15 s on the 4090 (copy engine, serialised with the kernels; the GPU is
only ~89% busy in the sampler) and ~0.6 s of memcpy kernels on the 5090.

With ``unroll=num_layers`` the scan runs once with static per-layer indices: weight slices become loop-invariant
(XLA hoists them out of the step loop) and each block's bias is a static slice. Parameter names and shapes are
unchanged (same layer_stack scopes) and the arithmetic is the same, but unrolling changes XLA's fusion decisions,
so whether the result is bit-for-bit that of the loop depends on the GPU and on the token count.

Modes
  ``full``     every stack unrolled.
  ``inner``    only the nested 4-block stacks; the super-block loop stays (above ~1024 tokens the fully unrolled program hoists
               every block's pair logits out of the step loop at once: ~6 GB at 2048 tokens).
  ``p<O>-<I>`` partial: outer stacks ``O`` layers per loop iteration, nested stacks ``I`` (``partial`` = ``p3-4``: half of the six
               super-blocks, all three layers of the atom stacks, every block of a super-block).
  ``off``      the stock loop.

Plan (setting ``UNROLL``, normally from the GPU profile): ``"<max tokens>:<mode>,...,*:<mode>"``, first entry whose bound holds the
token count wins, e.g. ``447:p3-4,1024:full,*:inner``. Sizes beyond the last bound keep the loop. The default is the same on every
GPU: ``1024:full,*:inner``. A bound may also follow the memory XLA may use: ``mem<k>`` stands for ``k * sqrt(GiB)`` tokens (the pair
logits grow with the square of the token count), e.g. ``1024:full,mem400:full,*:inner`` is 1568 tokens with 15.4 GiB and 1935 with
23.4 GiB; ``mem<k>max<n>`` caps that bound at ``n`` tokens; such an entry is skipped when the memory limit is unknown or when its bound falls below the entry before it. (The unrolled program is not bit-identical to the loop at every size and card; the partial and inner modes
exist because they were, where the full one was not.)

Scope: only layer stacks traced inside ``DiffusionHead.__call__`` (the diffusion transformer, its atom cross-attention
transformers, and token_logits_hoist's step / precompute stacks). The trunk's 48-block pairformer stack is
untouched (unrolling it would only add compile time).
"""
from __future__ import annotations

import functools
import math

from af3_faster import PREFIX
from af3_faster.extra import config as xcfg

DEFAULT_PLAN = "1024:full,*:inner"                      # every stack up to 1024 tokens; above, the nested stacks only (memory)
LEGACY_KEYS = ("UNROLL_MIN_N", "UNROLL_INNER_MAX_N", "UNROLL_SMALL", "UNROLL_BIG", "UNROLL_MAX_N")
_STATE = {"installed": False, "active": 0, "unrolled": 0, "stock": None}


def parse_mode(word: str):
    """``"full" | "inner" | "off" | "partial" | "p<O>-<I>"`` -> ``(mode, (outer, inner) | None)``."""
    w = (word or "").strip().lower()
    if w in ("full", "inner", "off"):
        return w, None
    if w == "partial":
        return "partial", (3, 4)
    if w.startswith("p") and "-" in w:
        outer, inner = w[1:].split("-", 1)
        return "partial", (int(outer), int(inner))
    raise ValueError(f"diffusion_unroll: unknown mode {word!r} (full | inner | off | partial | p<outer>-<inner>)")


def memory_gib():
    """The memory XLA may use on the first GPU, in GiB (its allocator's limit: the card's memory times the client memory fraction), or ``None``."""
    try:
        import jax
        dev = next(d for d in jax.local_devices() if d.platform == "gpu")
        limit = (dev.memory_stats() or {}).get("bytes_limit")
        return float(limit) / 2 ** 30 if limit else None
    except Exception:  # noqa: BLE001
        return None


def parse_plan(spec: str, mem_gib=None):
    """``"447:p3-4,1024:full,*:inner"`` -> ``[(447, ("partial", (3, 4))), (1024, ("full", None)), (inf, ("inner", None))]``.

    A ``mem<k>`` bound is ``int(k * sqrt(mem_gib))`` tokens; the entry is skipped when ``mem_gib`` is ``None`` or the bound is below the entry before
    it, and a fixed bound that a memory bound before it already covers is skipped too (so a plan is valid or not whatever the card's memory)."""
    plan = []
    from_mem = []
    for part in (spec or "").split(","):
        part = part.strip()
        if not part:
            continue
        bound, _, word = part.partition(":")
        bound = bound.strip().lower()
        mode = parse_mode(word)
        if bound.startswith("mem"):
            k, _, cap = bound[3:].partition("max")                 # mem400max2048: the memory bound, at most 2048 tokens
            try:
                k, cap = float(k), (int(cap) if cap else None)
            except ValueError:
                raise ValueError(f"diffusion_unroll: bad memory bound {bound!r} in {spec!r} (mem<k> or mem<k>max<tokens>)") from None
            if mem_gib is None:
                continue
            n = min(int(k * math.sqrt(mem_gib)), cap) if cap else int(k * math.sqrt(mem_gib))
            if plan and n < plan[-1][0]:
                continue
            plan.append((n, mode))
            from_mem.append(len(plan) - 1)
            continue
        try:
            n = math.inf if bound in ("*", "inf", "") else int(bound)
        except ValueError:
            raise ValueError(f"diffusion_unroll: bad bound {bound!r} in {spec!r} (a token count, mem<k> or *)") from None
        if plan and from_mem and from_mem[-1] == len(plan) - 1 and n <= plan[-1][0]:
            continue                                               # the memory bound reaches past this fixed one: first match wins
        plan.append((n, mode))
    if [b for b, _ in plan] != sorted(b for b, _ in plan):
        raise ValueError(f"diffusion_unroll: plan bounds must increase: {spec!r}")
    return plan


def legacy_plan(get=xcfg.from_env):
    """The plan spec equivalent to the five size knobs used before 0.3 (``AF3X_UNROLL_MIN_N`` ...), or ``None`` when none is set."""
    if all(get(k) is None for k in LEGACY_KEYS):
        return None
    min_n = int(get("UNROLL_MIN_N") or 448)
    inner_max = int(get("UNROLL_INNER_MAX_N") or 320)
    small = (get("UNROLL_SMALL") or "inner").strip().lower()
    big = (get("UNROLL_BIG") or "off").strip().lower()
    max_n = int(get("UNROLL_MAX_N") or 1024)
    parts = []
    small_top = min(inner_max, min_n - 1)
    if small_top >= 1:
        parts.append(f"{small_top}:{small}")
    if min_n - 1 > small_top:
        parts.append(f"{min_n - 1}:off")
    if max_n >= min_n:
        parts.append(f"{max_n}:full")
    parts.append(f"*:{big}")
    return ",".join(parts)


def plan_spec() -> str:
    """The plan in force: ``AF3_FASTER_UNROLL`` from the environment, else the pre-0.3 size knobs if any is set, else the GPU profile's, else DEFAULT_PLAN."""
    spec = xcfg.from_env("UNROLL")
    if spec is None:
        spec = legacy_plan()
    if spec is None:
        spec = xcfg.get("UNROLL", DEFAULT_PLAN)
    return spec


OPENFOLD3_PLAN = [(math.inf, ("inner", None))]          # per-block pair-LN models (see plan_for_model)


def explicit_plan() -> bool:
    """True when the plan comes from the environment (``AF3_FASTER_UNROLL`` or a pre-0.3 size knob), not from the GPU profile."""
    return xcfg.from_env("UNROLL") is not None or legacy_plan() is not None


def per_block_pair_ln(model) -> bool:
    """Models whose token transformer normalises the pair conditioning in every block (OpenFold3 weights on the ColabFold build)."""
    try:
        from alphafold3.model import model_config
        return model is not None and model in getattr(model_config, "PER_BLOCK_PAIR_LAYER_NORM", ())
    except Exception:  # noqa: BLE001
        return False


def plan_for_model(per_block_ln: bool, plan, plan_no_mem, explicit: bool):
    """The plan a diffusion head uses. The profiles' plans were measured with AlphaFold 3 weights. With per-block pair-LN weights
    (OpenFold3) full unroll gave at most 1.011x at 128-1024 tokens and 0.98-1.00x above (8.6, 8.9, 12.0, 12.1) while the first seed
    takes 2-13 s longer, it costs memory (the GB10 ran out of host memory at 2112 tokens) and above 1708 tokens it builds the
    24-output slice kernel that ptxas 12.8-13.0 miscompiles. Those models run the nested stacks only, unless the plan was set
    through the environment (``plan_no_mem`` is unused then, kept for callers that pass it)."""
    return OPENFOLD3_PLAN if (per_block_ln and not explicit) else plan


def mode_for(n: int, plan):
    for bound, mode in plan:
        if n <= bound:
            return mode
    return "off", None


def install() -> bool:
    if _STATE["installed"]:
        return True
    import haiku as hk
    import jax
    from alphafold3.model.network import diffusion_head as DH

    spec = plan_spec()
    explicit = explicit_plan()
    mem = memory_gib() if "mem" in spec.lower() else None
    try:
        plan = parse_plan(spec, mem)
    except ValueError as e:
        if not explicit:
            raise
        # a malformed plan in the environment: reported, and the run goes on with the GPU profile's plan
        xcfg.ignored("UNROLL", spec, e, DEFAULT_PLAN)
        spec, explicit = xcfg.fallback("UNROLL", DEFAULT_PLAN), False
        mem = memory_gib() if "mem" in spec.lower() else None
        plan = parse_plan(spec, mem)
    plan_no_mem = parse_plan(spec, None)
    if mem is not None:
        _STATE["plan_resolved"] = ",".join(f"{'*' if b == math.inf else b}:{m[0] if m[1] is None else 'p%d-%d' % m[1]}" for b, m in plan)
    verbose = xcfg.flag("UNROLL_VERBOSE", False)
    _STATE["plan"] = spec
    stock_ls = hk.experimental.layer_stack
    trunk_unroll = [w.strip() for w in (xcfg.get("TRUNK_UNROLL", "") or "").split(",") if w.strip()]

    def _fenced(f):
        # A loop iteration boundary materialises the carry; without it XLA may fuse across blocks (and elide
        # f32->bf16->f32 rounding pairs). An optimization_barrier on the carry, in and out, keeps each block's fusion
        # context as in the scanned loop while the per-layer slices stay static.
        @functools.wraps(f)
        def g(carry, *rest):
            carry = jax.lax.optimization_barrier(carry)
            out = f(carry, *rest)
            if isinstance(out, tuple) and len(out) == 2 and rest:
                return (jax.lax.optimization_barrier(out[0]), out[1])
            return jax.lax.optimization_barrier(out)
        return g

    def _tracked(stacked):
        # Count layer-stack nesting while a stacked function is being traced (inner / partial modes treat nested stacks differently).
        @functools.wraps(stacked)
        def h(*a, **k):
            _STATE["depth"] = _STATE.get("depth", 0) + 1
            try:
                return stacked(*a, **k)
            finally:
                _STATE["depth"] -= 1
        return h

    @functools.wraps(stock_ls)
    def layer_stack(num_layers, *args, **kwargs):
        if not (_STATE["active"] and kwargs.get("unroll", 1) == 1):
            # experimental (TRUNK_UNROLL=<layers>): stacks outside the diffusion head with that many layers (48: the trunk's
            # pairformer) fully unrolled, to measure what the per-block weight slices of the loop cost
            if not _STATE["active"] and kwargs.get("unroll", 1) == 1 and str(num_layers) in trunk_unroll:
                kwargs["unroll"] = int(num_layers)
                _STATE["trunk_unrolled"] = _STATE.get("trunk_unrolled", 0) + 1
                return lambda f: stock_ls(num_layers, *args, **kwargs)(_fenced(f))
            return stock_ls(num_layers, *args, **kwargs)
        mode, partial = _STATE["mode"]
        outer = _STATE.get("depth", 0) == 0
        if verbose:
            print(f"{PREFIX} EXTRA layer_stack n={num_layers} depth={_STATE.get('depth', 0)} scope={hk.experimental.current_name()}", flush=True)
        if mode == "inner" and outer:
            deco = stock_ls(num_layers, *args, **kwargs)          # outer stack stays a loop
            return lambda f: _tracked(deco(f))
        kwargs["unroll"] = int(num_layers)
        if mode == "partial":
            kwargs["unroll"] = max(1, min(int(num_layers), int(partial[0] if outer else partial[1])))
        _STATE["unrolled"] += 1
        deco = stock_ls(num_layers, *args, **kwargs)
        return lambda f: _tracked(deco(_fenced(f)))

    Base = DH.DiffusionHead                       # the kit's HoistDiffusionHead in fast mode (installed before the extra levers)

    def _tokens(args, kwargs):
        emb = kwargs.get("embeddings", args[3] if len(args) > 3 else None)
        try:
            return int(emb["single"].shape[0])
        except Exception:  # noqa: BLE001
            return None

    class UnrolledDiffusionHead(Base):
        def __call__(self, *args, **kwargs):
            n = _tokens(args, kwargs)
            ln = per_block_pair_ln(getattr(getattr(self, "global_config", None), "model", None))
            if ln and not explicit:
                _STATE["plan_per_block_ln"] = "*:inner"            # its own report key: the plan of the other models stays in plan_resolved
            mode = mode_for(n, plan_for_model(ln, plan, plan_no_mem, explicit)) if n is not None else ("off", None)
            if mode[0] == "off":
                _STATE["skipped_size"] = _STATE.get("skipped_size", 0) + 1
                return super().__call__(*args, **kwargs)
            prev = _STATE.get("mode")
            _STATE["mode"] = mode
            label = mode[0] if mode[1] is None else f"p{mode[1][0]}-{mode[1][1]}"
            _STATE["modes"] = sorted(set(_STATE.get("modes", [])) | {label})
            _STATE["active"] += 1
            try:
                return super().__call__(*args, **kwargs)
            finally:
                _STATE["active"] -= 1
                _STATE["mode"] = prev

    UnrolledDiffusionHead.__name__ = Base.__name__
    UnrolledDiffusionHead.__qualname__ = Base.__qualname__
    UnrolledDiffusionHead.__module__ = Base.__module__
    _STATE["stock"] = (hk.experimental, stock_ls, DH, Base)
    hk.experimental.layer_stack = layer_stack
    DH.DiffusionHead = UnrolledDiffusionHead
    _STATE["installed"] = True
    return True


def uninstall() -> None:
    if not _STATE["installed"]:
        return
    exp, stock_ls, DH, Base = _STATE["stock"]
    exp.layer_stack = stock_ls
    DH.DiffusionHead = Base
    _STATE["installed"] = False


def report() -> dict:
    return {"installed": _STATE["installed"], "plan": _STATE.get("plan"), "plan_resolved": _STATE.get("plan_resolved"), "plan_per_block_ln": _STATE.get("plan_per_block_ln"), "unrolled_stacks": _STATE["unrolled"],
            "skipped_size": _STATE.get("skipped_size", 0), "modes": _STATE.get("modes", [])}
