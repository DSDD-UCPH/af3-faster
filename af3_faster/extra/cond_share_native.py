"""COND_SHARE via targeted edits to the installed ``diffusion_head.sample`` source.

The kit's ``levers/cond_share.py`` originally replaced ``diffusion_head.sample`` with a hardcoded copy of the 3.0.x body. That drops
extra arguments/branches in newer releases (e.g. alphafold3-colabfold 3.1.7 ``global_config``, chai/realign samplers) and silently
overwrites custom sampler code in modified 3.0.x forks (e.g. guided diffusion or post-diffusion geometry polish).

Both 3.0.x (``unroll=4``) and 3.1.7 (``unroll=1``) carry ``noise_level_prev`` per sample (``jnp.tile`` of a schedule value), so
``t_hat`` is batched and the per-step conditioning (noise embedding, single transitions, 24 x 2 AdaLN projections) is traced once per
sample instead of once per step.

This module makes the exact carry / scan-input split directly on the installed ``sample`` source: the scan input becomes
``(noise_level, noise_level_prev) = (noise_levels[1:], noise_levels[:-1])`` and the carry becomes ``(key, positions)``, preserving
the installed ``unroll`` setting and any extra logic in ``sample``. If any anchor is missing or appears more than once,
``native_supported`` reports the miss and ``COND_SHARE`` is skipped rather than replacing ``sample``. The same holds for a ``sample``
that cannot be rebuilt from its text without losing behaviour: one that is wrapped or decorated, closes over variables, or comes from
another module (``not_editable``). The edited function runs on the module's live globals.
"""
from __future__ import annotations

import functools

EDITS = (
    ("    key, positions, noise_level_prev = carry\n", "    key, positions = carry\n    noise_level, noise_level_prev = noise_level   # LEVER: both unbatched scan inputs\n"),
    ("    return (key, positions_out, noise_level), positions_out\n", "    return (key, positions_out), positions_out\n"),
    ("      jnp.tile(noise_levels[None, 0], (num_samples,)),\n", ""),
    ("hk.scan(apply_denoising_step, init, noise_levels[1:], ", "hk.scan(apply_denoising_step, init, (noise_levels[1:], noise_levels[:-1]), "),
    ("  _, positions_out, _ = result\n", "  _, positions_out = result\n"),
)


def not_editable(fn, module=None) -> str | None:
    """Why ``fn`` cannot be rebuilt from its source without losing behaviour, or ``None``.

    ``inspect.getsource`` reads through ``functools.wraps`` to the innermost function, and a function rebuilt from text has no closure: a
    wrapped or decorated ``sample``, one that closes over variables, or one that lives in another module than ``module`` would lose
    code or names. Those are left as they are (the lever steps aside by name)."""
    import types
    if not isinstance(fn, types.FunctionType):
        return "not_a_function"
    if hasattr(fn, "__wrapped__"):
        return "wrapped"
    if fn.__closure__:
        return "closure"
    if module is not None and fn.__globals__ is not vars(module):
        return "foreign_module"
    return None


def edited_source(fn, edits=EDITS, module=None):
    """The native ``sample`` source with the edits applied: ``(source, None)`` or ``(None, reason)``."""
    import inspect
    import textwrap
    why = not_editable(fn, module)
    if why:
        return None, why
    try:
        src = textwrap.dedent(inspect.getsource(fn))
    except (OSError, TypeError):
        return None, "source_unavailable"
    if not src.startswith("def "):                            # decorator lines (or an async def): the text is not the function alone
        return None, "decorated"
    for old, new in edits:
        if src.count(old) != 1:
            return None, "anchor_missing:" + old.strip()[:40]
        src = src.replace(old, new)
    return src, None


def _stock_sample(DH):
    """The sampler the edits apply to: the one found at install time once the lever is in (later levers wrap ``DH.sample``), else ``DH.sample``."""
    fn = DH.sample
    for _ in range(16):
        if getattr(fn, "_native", False) and hasattr(fn, "_stock"):
            return fn._stock
        nxt = getattr(fn, "__wrapped__", None)
        if nxt is None:
            break
        fn = nxt
    try:
        from af3_faster.levers import cond_share
        st = cond_share._STATE
        if st.get("installed") and st.get("stock") is not None:
            return st["stock"]
    except Exception:  # noqa: BLE001 - the lever module is optional here
        pass
    return DH.sample


def native_supported() -> tuple[bool, str | None]:
    """Whether the installed native ``sample`` can be edited: ``(True, None)`` or ``(False, reason)``."""
    try:
        from alphafold3.model.network import diffusion_head as DH
    except Exception as e:  # noqa: BLE001
        return False, type(e).__name__
    src, why = edited_source(_stock_sample(DH), module=DH)
    return (src is not None), why


def make(DH, stock, state: dict):
    """The edited sampler as a drop-in for ``DH.sample`` (same signature); ``state['traced']`` counts the traced calls.

    The edited function is rebuilt on the module's LIVE globals (``stock.__globals__``): a module-level name changed after install
    (a fork's guidance scale, another lever's rebind of a helper) is seen by it, as it is by the stock sampler."""
    import types
    src, why = edited_source(stock, module=DH)
    if src is None:
        raise RuntimeError(f"COND_SHARE: native sample not editable ({why})")
    live = stock.__globals__
    flags = getattr(live.get("annotations"), "compiler_flag", 0)   # ``from __future__ import annotations`` of the module, if any
    ns = dict(live)                                               # defaults and annotations are evaluated here, once, as at import
    exec(compile(src, "<af3_faster cond_share native sample>", "exec", flags=flags), ns)   # noqa: S102 - the installed module's own source, five exact edits
    built = ns[stock.__name__]
    edited = types.FunctionType(built.__code__, live, built.__name__, built.__defaults__, built.__closure__)
    edited.__kwdefaults__ = built.__kwdefaults__
    edited.__annotations__ = dict(built.__annotations__)
    edited.__doc__, edited.__module__, edited.__qualname__ = built.__doc__, stock.__module__, stock.__qualname__

    @functools.wraps(stock)
    def sample(*args, **kw):
        state["traced"] += 1
        return edited(*args, **kw)

    sample._cond_share = True
    sample._native = True
    sample._stock = stock
    return sample
