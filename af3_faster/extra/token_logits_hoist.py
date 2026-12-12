"""TOKEN_LOGITS_HOIST: compute the AF3 diffusion token-transformer pair logits once per sample, not per step.

AF3's diffusion transformer (24 blocks = 6 super-blocks x 4) runs, inside every one of the 200 denoising
steps, ``LayerNorm(pair_cond)`` and six ``Linear(128 -> 4 x 16)`` projections over the [N, N] pair
conditioning, in f32. ``pair_cond`` does not depend on the noisy positions or the noise level (af3-faster's
DIFFUSION_HOIST already computes it once per sample). af3-faster hoists these logits only for the OF3
per-block layout; for the AF3 ("official") layout its FPF hoist returns None and the projection stays in
the step. This lever fills that gap through the same seam: ``af3_faster.fpf.diffusion_hoist.HoistTransformer``
gets an AF3-layout ``precompute`` (logits [6, 4, 16, N, N] f32) and ``step`` (blocks fed from the stash).

Same parameters (``transformer/pair_input_layer_norm``, ``transformer/__layer_stack_with_per_layer/
pair_logits_projection``), same ops and dtypes: same math as the in-step projection.

What it removes in practice (nsys, RTX 5090, 512 tokens, fully unrolled step): XLA already shares the projection between the four
steps of a loop iteration, but it does not move it out of the loop, so the LayerNorm of the pair conditioning and the six
[N^2, 128] x [128, 64] products run 50 times per seed instead of once: 0.045 s of a 4.3 s seed; per seed 1.013x at 512 tokens with
bit-identical output.

Memory: the stash is 6 * 64 * N^2 * 4 bytes (1.5 GiB at N=1024). The fully unrolled step (``diffusion_unroll`` mode ``full``) holds
the logits of all 24 blocks at once anyway, so there the hoist costs nothing; where the super-block loop is kept the step holds a
sixth of it. ``LOGITS_HOIST_WHEN`` = ``full`` (default: hoist only under the fully unrolled step) | ``always`` (every size up to
``AF3_FASTER_LOGITS_HOIST_MAX_GB``, default 8; above it the in-step path is kept).

Not above 1708 tokens under the fully unrolled step. There every block index is a constant and XLA copies the 24 blocks' logits out
of the stash in one kernel with constant byte offsets; once an offset reaches 2^32 (block 23 from 1709 tokens) ptxas 12.8-13.0
miscompiles that kernel or crashes on it (the defect ``levers/hoist_logits.py`` documents for OpenFold3; seen with this lever on an
RTX 5090 at 2048 tokens: ptxas exits with signal 11 and the model does not compile). The in-step projection has no such kernel, so
above that bound the hoist is skipped (``skipped_offset`` in the report); see ``slice_kernel_unsafe``.
"""
from __future__ import annotations

from af3_faster.extra import config as xcfg

_STATE = {"installed": False, "stock": None, "traced": {"precompute": 0, "step": 0, "skipped_mem": 0}}


def _max_bytes():
    return float(xcfg.get("LOGITS_HOIST_MAX_GB", "8")) * 2**30


WHEN_WORDS = ("full", "always")


def parse_when(text) -> str:
    word = str(text or "").strip().lower()
    if word not in WHEN_WORDS:
        raise ValueError(f"af3-faster: LOGITS_HOIST_WHEN: {text!r} is not one of {WHEN_WORDS}")
    return word


def _step_fully_unrolled() -> bool:
    """True while a diffusion head is traced whose layer stacks are all unrolled (``diffusion_unroll`` mode ``full``). That program
    holds the pair logits of all 24 blocks at once whether they are hoisted or not, so hoisting them costs no memory there; with the
    super-block loop kept (``inner``, ``off``) the step holds four blocks' logits and the stash would be six times that."""
    try:
        from af3_faster.extra import diffusion_unroll as DU
        return bool(DU._STATE.get("installed") and DU._STATE.get("active") and (DU._STATE.get("mode") or ("off", None))[0] == "full")
    except Exception:  # noqa: BLE001
        return False


def _blocks_at_constant_offsets(nsb: int, sbs: int) -> int:
    """How many consecutive blocks one iteration of the token transformer's block loop reads from the stash at offsets that are
    constants in the compiled program: all of them fully unrolled, a super-block's with the nested stacks unrolled, one in the
    stock loops (partial unroll: the super-blocks of one outer iteration, taken whole)."""
    try:
        from af3_faster.extra import diffusion_unroll as DU
        if not (DU._STATE.get("installed") and DU._STATE.get("active")):
            return 1
        mode, partial = DU._STATE.get("mode") or ("off", None)
    except Exception:  # noqa: BLE001
        return 1
    if mode == "full":
        return nsb * sbs
    if mode == "inner":
        return sbs
    if mode == "partial" and partial:
        return max(1, min(nsb, int(partial[0]))) * sbs
    return 1


def slice_kernel_unsafe(blocks: int, heads: int, tokens: int) -> bool:
    """True where copying ``blocks`` consecutive blocks' f32 logits [heads, N, N] out of the stash at constant offsets needs a byte
    offset of 2^32 or more: the kernel ptxas 12.8-13.0 miscompiles (24 blocks x 16 heads: from 1709 tokens)."""
    return (int(blocks) - 1) * int(heads) * int(tokens) * int(tokens) * 4 >= 2**32


def install() -> bool:
    if _STATE["installed"]:
        return True
    from af3_faster import PREFIX, compat
    if compat.native_has_conditioning_only():
        # The ColabFold tree: its diffusion head hoists its own conditioning, DIFFUSION_HOIST is skipped and the HoistTransformer this
        # lever extends is never bound. Say so instead of reporting a lever that serves no call.
        _STATE["skipped"] = "this build's diffusion head hoists its own conditioning (no DIFFUSION_HOIST seam); HOIST_LOGITS serves the token logits"
        print(f"{PREFIX} EXTRA token_logits_hoist not installed: {_STATE['skipped']}", flush=True)
        return False
    import haiku as hk
    import jax
    import jax.numpy as jnp
    from af3_faster.compat import is_of3
    from af3_faster.fpf import diffusion_hoist as FH
    from alphafold3.model.components import haiku_modules as hm
    from alphafold3.model.network import diffusion_transformer as DT

    Base = FH.HoistTransformer
    when = _STATE["when"] = xcfg.resolve("LOGITS_HOIST_WHEN", parse_when, "full")
    # The precompute's LayerNorm gets its own operand (an optimization barrier, numerically a no-op). The atom encoder's
    # diffusion_lnorm_trunk_pair_cond (computed once per sample by ATOM_COND_HOIST) reads the very same pair_cond tensor; once both
    # LayerNorms sit in one XLA computation, XLA can compile the atom one differently from the program without this lever (seen on
    # compute capability 8.9: another reduction tree, 1-ulp changes in the atom pair conditioning that the 200 steps amplify).

    class TokenLogitsHoistTransformer(Base):
        def __call__(self, act, mask, single_cond, pair_cond, mode="stock", pair_logits_pre=None):
            if is_of3(self.global_config) or mode == "stock" or pair_cond is None:
                return super().__call__(act, mask, single_cond, pair_cond, mode=mode, pair_logits_pre=pair_logits_pre)
            nsb = self.config.num_blocks // self.config.super_block_size
            sbs = self.config.super_block_size
            nh = self.config.attention.num_head
            if mode == "precompute":
                n = pair_cond.shape[0]
                if when == "full" and not _step_fully_unrolled():
                    _STATE["traced"]["skipped_loop"] = _STATE["traced"].get("skipped_loop", 0) + 1
                    return None
                if nsb * sbs * nh * n * n * 4 > _max_bytes():
                    _STATE["traced"]["skipped_mem"] += 1
                    return None
                if slice_kernel_unsafe(_blocks_at_constant_offsets(nsb, sbs), nh, n):
                    _STATE["traced"]["skipped_offset"] = _STATE["traced"].get("skipped_offset", 0) + 1
                    return None
                # Native Transformer.__call__ lines, outside the step: shared LN, one projection per super-block.
                pair_cond = jax.lax.optimization_barrier(pair_cond)
                pair_act = hm.LayerNorm(name='pair_input_layer_norm', use_fast_variance=False, create_offset=False)(pair_cond)

                def super_block(c):
                    lg = hm.Linear((sbs, nh), name='pair_logits_projection')(pair_act)
                    return c, jnp.transpose(lg, [2, 3, 0, 1])          # [sbs, H, N, N]

                _, logits = hk.experimental.layer_stack(nsb, with_per_layer_inputs=True)(super_block)(jnp.zeros((), jnp.float32))
                _STATE["traced"]["precompute"] += 1
                return logits                                           # [nsb, sbs, H, N, N]
            if mode == "step" and pair_logits_pre is not None:
                def block(act, pair_logits):
                    act += DT.self_attention(act, mask, pair_logits, self.config.attention, self.global_config, single_cond, name=self.name)
                    act += DT.transition_block(act, self.config.num_intermediate_factor, self.global_config, single_cond, name=self.name)
                    return act, None

                def super_block(act, lgs):
                    return hk.experimental.layer_stack(sbs, with_per_layer_inputs=True)(block)(act, lgs)

                _STATE["traced"]["step"] += 1
                return hk.experimental.layer_stack(nsb, with_per_layer_inputs=True)(super_block)(act, pair_logits_pre)[0]
            return super().__call__(act, mask, single_cond, pair_cond, mode=mode, pair_logits_pre=pair_logits_pre)

    TokenLogitsHoistTransformer.__name__ = TokenLogitsHoistTransformer.__qualname__ = "HoistTransformer"
    _STATE["stock"] = (FH, Base)
    FH.HoistTransformer = TokenLogitsHoistTransformer
    _STATE["installed"] = True
    return True


def uninstall() -> None:
    if _STATE["installed"]:
        FH, Base = _STATE["stock"]
        FH.HoistTransformer = Base
        _STATE["installed"] = False


def report() -> dict:
    return {"installed": _STATE["installed"], **_STATE["traced"]}
