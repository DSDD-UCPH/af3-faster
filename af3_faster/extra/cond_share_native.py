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
``native_supported`` reports the miss and ``COND_SHARE`` is skipped rather than replacing ``sample``.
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


def edited_source(fn, edits=EDITS):
    """The native ``sample`` source with the edits applied: ``(source, None)`` or ``(None, reason)``."""
    import inspect
    import textwrap
    try:
        src = textwrap.dedent(inspect.getsource(fn))
    except (OSError, TypeError):
        return None, "source_unavailable"
    for old, new in edits:
        if src.count(old) != 1:
            return None, "anchor_missing:" + old.strip()[:40]
        src = src.replace(old, new)
    return src, None


def native_supported() -> tuple[bool, str | None]:
    """Whether the installed native ``sample`` can be edited: ``(True, None)`` or ``(False, reason)``."""
    try:
        from alphafold3.model.network import diffusion_head as DH
    except Exception as e:  # noqa: BLE001
        return False, type(e).__name__
    src, why = edited_source(getattr(DH.sample, "_stock", DH.sample))
    return (src is not None), why


def make(DH, stock, state: dict):
    """The edited sampler as a drop-in for ``DH.sample`` (same signature); ``state['traced']`` counts the traced calls."""
    src, why = edited_source(stock)
    if src is None:
        raise RuntimeError(f"COND_SHARE: native sample not editable ({why})")
    ns = dict(vars(DH))
    flags = getattr(getattr(DH, "annotations", None), "compiler_flag", 0)
    exec(compile(src, "<af3_faster cond_share native sample>", "exec", flags=flags), ns)   # noqa: S102 - the installed module's own source, five exact edits
    edited = ns["sample"]

    @functools.wraps(stock)
    def sample(*args, **kw):
        state["traced"] += 1
        return edited(*args, **kw)

    sample._cond_share = True
    sample._native = True
    sample._stock = stock
    return sample
