"""COND_SHARE on alphafold3-colabfold 3.1.7 (sokrypton fork, OpenFold3 weights): the kit lever's change made on the NATIVE sampler source.

The kit's ``levers/cond_share.py`` replaces ``diffusion_head.sample`` with a copy of the 3.0.x body. The 3.1.7 ``sample`` has more arguments
(``global_config``) and more branches (chai / realign samplers, ``max_sigma``), so a copy would drop them. It already takes the current noise level as an
unbatched scan input, but still carries ``noise_level_prev`` per sample (``jnp.tile`` of a schedule value): ``t_hat`` is therefore batched, and the
single conditioning of every denoising step (noise embedding, single transitions, the 24 x 2 adaptive LayerNorm / scale / bias / zero projections of
the diffusion transformer) is traced once per sample instead of once per step.

The same change as the kit lever, on the installed module's own source, by exact text edits: the scan input becomes the pair
(noise_level, noise_level_prev) = (noise_levels[1:], noise_levels[:-1]) and the carry is (key, positions). The numbers are the ones the carry held;
only the batching changes. An edit whose anchor is no longer in the native source stops the lever by name (``native_supported``).
"""
from __future__ import annotations

import functools

EDITS = (
    ("    key, positions, noise_level_prev = carry\n", "    key, positions = carry\n    noise_level, noise_level_prev = noise_level   # LEVER: both unbatched scan inputs\n"),
    ("    return (key, positions_out, noise_level), positions_out\n", "    return (key, positions_out), positions_out\n"),
    ("      jnp.tile(noise_levels[None, 0], (num_samples,)),\n", ""),
    ("hk.scan(apply_denoising_step, init, noise_levels[1:], unroll=1)", "hk.scan(apply_denoising_step, init, (noise_levels[1:], noise_levels[:-1]), unroll=1)"),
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
    exec(compile(src, "<af3_faster cond_share native sample>", "exec"), ns)   # noqa: S102 - the installed module's own source, five exact edits
    edited = ns["sample"]

    @functools.wraps(stock)
    def sample(*args, **kw):
        state["traced"] += 1
        return edited(*args, **kw)

    sample._cond_share = True
    sample._native = True
    sample._stock = stock
    return sample
