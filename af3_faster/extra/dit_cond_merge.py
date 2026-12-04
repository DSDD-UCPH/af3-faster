"""DIT_COND_MERGE: the 48 conditioning projections of a denoising step as one GEMM.

Each of the 24 diffusion-transformer blocks modulates its activations twice per step (before the attention and before the
transition) with an adaptive LayerNorm: ``LayerNorm(single_cond) -> Linear -> scale`` and ``-> Linear -> bias``. The conditioning
changes with the step's noise level, so the projections cannot leave the loop, but all 48 read the same [N, 384] tensor: per step
48 LayerNorm kernels and 48 GEMMs of [N, 384] x [384, 1536], each far below the size at which a GEMM launch pays for itself. Up to
512 tokens the sampler is bound by the number of kernels it launches, not by their arithmetic (RTX 5090, 64 tokens: 160 000
launches per seed, 3.8 us each).

This lever normalises the conditioning once per step and multiplies it with one [384, 48 x 1536] matrix that holds every block's
scale and bias weights, with each block's LayerNorm gain folded into its rows. The matrix is built once per sample, where the kit
precomputes the step-invariant conditioning. The blocks read their slice of the product.

Numerics: stock rounds ``gain * normalised`` to bf16 and multiplies with the bf16 weights; here ``normalised`` and
``gain * weights`` are rounded. Same class of change as the kit's SAMPLER_BF16 (bf16 operands, f32 accumulation); not bit-identical.

Per seed (off / on run twice, 3 seeds): 1.085 / 1.064 / 1.031 / 1.012x at 64 / 128 / 256 / 512 tokens on an RTX 5090 and
1.082 / 1.047 / 1.026 / 1.006x on an RTX 5080; nothing at 768 and 1024 tokens (1.00x), where the launches it removes no longer
count. It is therefore on up to 512 tokens (``COND_MERGE_MAX_TOKENS``; the product is N x 147 456 bf16, 151 MB at 512 tokens with the
conditioning shared by the samples, as COND_SHARE makes it; five times that if every sample carries its own).

Two seams, one per tree. On the google-deepmind tree the kit's diffusion hoist (``fpf.diffusion_hoist``): its transformer has a
precompute and a step mode. On the ColabFold tree (3.1.7) the head hoists its conditioning itself and the kit's HOIST_LOGITS
(``levers/hoist_logits.py``, through ``of3_logits_hoist``) runs the token transformer's precompute and its step for the models with a
pair LayerNorm per block; there the lever serves OpenFold3 weights: the matrix is built inside that precompute call (same module,
same parameter names) and the step is the kit's step with each block's slice of the product handed to its two adaptive LayerNorms.
Both need SAMPLER_BF16. Other models of the ColabFold tree keep their own step. Where ``dit_flat`` is installed it serves that step
(the same merged projections, and the rest of the block's operands prepared too) and this lever leaves the ColabFold seam to it.
"""
from __future__ import annotations

import contextlib
import functools
import inspect
import os

from af3_faster import PREFIX
from af3_faster.extra import config as xcfg

_STATE = {"installed": False, "stock": None, "skipped": None, "max_tokens": None,
          "traced": {"precompute": 0, "step": 0, "aln": 0, "skipped_size": 0}}
_ACTIVE = []                    # stack of {name: (scale_w, bias_w, scale_b)} for the block being traced
_CTX = {"channels": None}       # token channels of the diffusion head being traced
_NATIVE = {}                    # ColabFold tree: {"merged": (w, b, the logits stash it was built next to)} of the sample being traced
NATIVE_MODELS = ("openfold3",)  # the models of the ColabFold tree whose step this lever transcribes
DEFAULT_MAX_TOKENS = "512"      # no gain measured above (see the module docstring)


def parse_max_tokens(raw) -> int:
    raw = str(raw or "").strip()
    try:
        value = float(raw)
        if value < 0 or value != int(value):
            raise ValueError(raw)
        return int(value)
    except ValueError:
        raise ValueError(f"af3-faster: COND_MERGE_MAX_TOKENS: {raw!r} is not a whole number of tokens") from None


def max_tokens() -> int:
    """``COND_MERGE_MAX_TOKENS``: the largest token count the lever serves. A malformed environment value is reported and ignored."""
    return xcfg.resolve("COND_MERGE_MAX_TOKENS", parse_max_tokens, DEFAULT_MAX_TOKENS)


@contextlib.contextmanager
def _block_terms(terms):
    _ACTIVE.append(terms)
    try:
        yield
    finally:
        _ACTIVE.pop()


def _flat_installed() -> bool:
    try:
        from af3_faster.extra import dit_flat
        return bool(dit_flat._STATE.get("installed"))
    except Exception:  # noqa: BLE001
        return False


def install() -> bool:
    if _STATE["installed"]:
        return True
    import haiku as hk
    import jax
    import jax.numpy as jnp
    from af3_faster import compat
    from af3_faster.compat import is_of3
    from af3_faster.levers import sampler_bf16 as SB
    from alphafold3.model.components import haiku_modules as hm
    from alphafold3.model.network import diffusion_head as DH
    from alphafold3.model.network import diffusion_transformer as DT
    try:
        from af3_faster.fpf import diffusion_hoist as FH
    except Exception:  # noqa: BLE001
        FH = None

    Head = DH.DiffusionHead
    gdm = FH is not None and issubclass(Head, FH.HoistDiffusionHead)
    HL = None
    if not gdm:
        from af3_faster.extra import of3_logits_hoist
        HL = of3_logits_hoist.native_seam()
    if not SB._STATE.get("installed") or not (gdm or HL is not None):
        _STATE["skipped"] = ("needs SAMPLER_BF16 and either the diffusion hoist of the google-deepmind tree or HOIST_LOGITS on a tree "
                             "whose head hoists its own conditioning")
        print(f"{PREFIX} EXTRA dit_cond_merge not installed: {_STATE['skipped']}", flush=True)
        return False
    limit = _STATE["max_tokens"] = max_tokens()
    LOW = jnp.bfloat16
    Base = FH.HoistTransformer if gdm else DT.Transformer
    _STATE["native"] = not gdm
    foreign = getattr(SB, "_foreign_ada", lambda gc, atom: False)

    class _Gain(hk.Module):
        """The gain of a LayerNorm of the same name (``hm.LayerNorm`` keeps it as the vector ``scale``)."""
        def __call__(self, channels):
            return hk.get_parameter("scale", (channels,), jnp.float32, init=hk.initializers.Constant(1.0))

    class CondMergeTransformer(Base):
        def __call__(self, act, mask, single_cond, pair_cond, mode="stock", pair_logits_pre=None):
            if not _STATE["installed"]:                 # uninstalled while something built on this class: the class it replaced
                return super().__call__(act, mask, single_cond, pair_cond, mode=mode, pair_logits_pre=pair_logits_pre)
            gc = self.global_config
            name = self.name
            nsb = self.config.num_blocks // self.config.super_block_size
            sbs = self.config.super_block_size
            if mode == "precompute":
                base = super().__call__(act, mask, single_cond, pair_cond, mode=mode, pair_logits_pre=pair_logits_pre)
                ch = _CTX["channels"]
                if is_of3(gc) or foreign(gc, False) or pair_cond is None or not ch:
                    return base
                if int(pair_cond.shape[0]) > limit:
                    _STATE["traced"]["skipped_size"] += 1
                    return base

                def blk(c):
                    ws, bs = [], []
                    for site in (name, f"{name}ffw_"):
                        w_s, b_s = hm.haiku_linear_get_params(_CTX["cond_spec"], num_output=ch, use_bias=True, initializer="zeros",
                                                              name=f"{site}single_cond_scale")
                        w_b, _ = hm.haiku_linear_get_params(_CTX["cond_spec"], num_output=ch, initializer="zeros", name=f"{site}single_cond_bias")
                        gain = _Gain(name=f"{site}single_cond_layer_norm")(int(w_s.shape[0]))
                        ws.append(gain[:, None] * jnp.concatenate([w_s, w_b], axis=1).astype(jnp.float32))
                        bs.append(b_s.astype(jnp.float32))
                    return c, (jnp.concatenate(ws, axis=1), jnp.stack(bs))

                def sb(c):
                    return hk.experimental.layer_stack(sbs, with_per_layer_inputs=True)(blk)(c)

                # A layer stack draws from the Haiku RNG sequence; a private one keeps every later draw where it was.
                with hk.with_rng(jax.random.PRNGKey(0)):
                    _, (w, b) = hk.experimental.layer_stack(nsb, with_per_layer_inputs=True)(sb)(jnp.zeros((), jnp.float32))
                # w: [nsb, sbs, C, 4 ch] -> [C, blocks * 4 ch]; b: [nsb, sbs, 2, ch] -> [blocks, 2, ch]
                w = jnp.reshape(jnp.transpose(w, (2, 0, 1, 3)), (w.shape[2], -1)).astype(LOW)
                b = jnp.reshape(b, (nsb * sbs, 2, ch)).astype(LOW)
                _STATE["traced"]["precompute"] += 1
                return {"cond_merge": (w, b), "base": base}

            merged = pair_logits_pre.get("cond_merge") if isinstance(pair_logits_pre, dict) and "cond_merge" in pair_logits_pre else None
            if isinstance(pair_logits_pre, dict) and "cond_merge" in pair_logits_pre:
                pair_logits_pre = pair_logits_pre["base"]
            usable = (merged is not None and mode == "step" and act is not None and single_cond is not None and SB._STATE["depth"] > 0
                      and act.dtype == jnp.float32 and single_cond.dtype == jnp.float32)
            if not usable:
                return super().__call__(act, mask, single_cond, pair_cond, mode=mode, pair_logits_pre=pair_logits_pre)

            w, b = merged
            ch = act.shape[-1]
            # hm.LayerNorm(use_fast_variance=False) without gain or offset, once for the 48 sites
            mean = jnp.mean(single_cond, axis=-1, keepdims=True)
            var = jnp.var(single_cond, axis=-1, keepdims=True)
            normed = ((single_cond - mean) * jax.lax.rsqrt(var + 1e-5)).astype(LOW)
            terms = jnp.dot(normed, w)                                              # [N, blocks * 4 ch] bf16
            terms = jnp.reshape(terms, terms.shape[:-1] + (nsb * sbs, 2, 2 * ch))   # [N, block, site, scale | bias]
            block_axis = terms.ndim - 3

            def block(act, inp):
                pair_logits, idx = inp
                t = jax.lax.dynamic_index_in_dim(terms, idx, axis=block_axis, keepdims=False)
                bb = jax.lax.dynamic_index_in_dim(b, idx, axis=0, keepdims=False)
                sites = {name: (t[..., 0, :ch], t[..., 0, ch:], bb[0]), f"{name}ffw_": (t[..., 1, :ch], t[..., 1, ch:], bb[1])}
                with _block_terms(sites):
                    act += DT.self_attention(act, mask, pair_logits, self.config.attention, gc, single_cond, name=name)
                    act += DT.transition_block(act, self.config.num_intermediate_factor, gc, single_cond, name=name)
                return act, None

            pair_act = None
            if pair_logits_pre is None and pair_cond is not None:
                # the native step: one LayerNorm of the pair conditioning, one logits projection per super-block
                pair_act = hm.LayerNorm(name="pair_input_layer_norm", use_fast_variance=False, create_offset=False)(pair_cond)

            def super_block(act, inp):
                i, lgs = inp
                if lgs is None and pair_act is not None:
                    lgs = hm.Linear((sbs, self.config.attention.num_head), name="pair_logits_projection")(pair_act)
                    lgs = jnp.transpose(lgs, [2, 3, 0, 1])
                idx = i * sbs + jnp.arange(sbs, dtype=jnp.int32)
                return hk.experimental.layer_stack(sbs, with_per_layer_inputs=True)(block)(act, (lgs, idx))

            _STATE["traced"]["step"] += 1
            outer = (jnp.arange(nsb, dtype=jnp.int32), pair_logits_pre)
            return hk.experimental.layer_stack(nsb, with_per_layer_inputs=True)(super_block)(act, outer)[0]

    CondMergeTransformer.__name__ = CondMergeTransformer.__qualname__ = "HoistTransformer"

    class NativeCondMergeTransformer(Base):
        """ColabFold tree: the kit's HOIST_LOGITS transformer (precompute while ``_STASH["pre"]``, else the step that indexes the
        resident logits), with the merged conditioning matrix built in the same precompute call and used by the same step."""
        def __call__(self, act, mask, single_cond, pair_cond, extra_pair_bias=None):
            gc = self.global_config
            name = self.name
            nsb = self.config.num_blocks // self.config.super_block_size
            sbs = self.config.super_block_size
            mine = (_STATE["installed"] and compat.model_name(gc) in NATIVE_MODELS and compat.per_block_pair_ln(gc) and not foreign(gc, False)
                    and pair_cond is not None)
            if HL._STASH.get("pre"):
                logits = super().__call__(act, mask, single_cond, pair_cond, extra_pair_bias=extra_pair_bias)
                _NATIVE.pop("merged", None)
                ch = _CTX["channels"]
                if not (mine and ch) or _flat_installed():        # dit_flat prepares the same projections and runs the step itself
                    return logits
                if int(pair_cond.shape[0]) > limit:
                    _STATE["traced"]["skipped_size"] += 1
                    return logits

                def blk(c, _i):
                    ws, bs = [], []
                    for site in (name, f"{name}ffw_"):
                        w_s, b_s = hm.haiku_linear_get_params(_CTX["cond_spec"], num_output=ch, use_bias=True, initializer="zeros",
                                                              name=f"{site}single_cond_scale")
                        w_b, _ = hm.haiku_linear_get_params(_CTX["cond_spec"], num_output=ch, initializer="zeros", name=f"{site}single_cond_bias")
                        gain = _Gain(name=f"{site}single_cond_layer_norm")(int(w_s.shape[0]))
                        ws.append(gain[:, None] * jnp.concatenate([w_s, w_b], axis=1).astype(jnp.float32))
                        bs.append(b_s.astype(jnp.float32))
                    return c, (jnp.concatenate(ws, axis=1), jnp.stack(bs))

                def sb(c, _i):
                    return DT._stack(sbs, blk, self.config.block_remat, with_per_layer_inputs=True, name=HL.LS)(c, jnp.arange(sbs, dtype=jnp.int32))

                # the stacks draw from the Haiku RNG sequence: a private one keeps every later draw where it was
                with hk.with_rng(jax.random.PRNGKey(0)):
                    _, (w, b) = DT._stack(nsb, sb, False, with_per_layer_inputs=True, name=HL.LS)(jnp.zeros((), jnp.float32),
                                                                                                jnp.arange(nsb, dtype=jnp.int32))
                w = jnp.reshape(jnp.transpose(w, (2, 0, 1, 3)), (w.shape[2], -1)).astype(LOW)       # [C, blocks * 4 ch]
                b = jnp.reshape(b, (nsb * sbs, 2, ch)).astype(LOW)                                   # [blocks, 2, ch]
                _NATIVE["merged"] = (w, b, logits)
                _STATE["traced"]["precompute"] += 1
                return logits

            merged = _NATIVE.get("merged")
            pre = HL._STASH.get("token")
            usable = (mine and merged is not None and pre is not None and merged[2] is pre and act is not None and single_cond is not None
                      and SB._STATE["depth"] > 0 and act.dtype == jnp.float32 and single_cond.dtype == jnp.float32)
            if not usable:
                return super().__call__(act, mask, single_cond, pair_cond, extra_pair_bias=extra_pair_bias)

            w, b, _ = merged
            ch = act.shape[-1]
            mean = jnp.mean(single_cond, axis=-1, keepdims=True)
            var = jnp.var(single_cond, axis=-1, keepdims=True)
            normed = ((single_cond - mean) * jax.lax.rsqrt(var + 1e-5)).astype(LOW)
            terms = jnp.dot(normed, w)                                              # [N, blocks * 4 ch] bf16
            terms = jnp.reshape(terms, terms.shape[:-1] + (nsb * sbs, 2, 2 * ch))   # [N, block, site, scale | bias]
            block_axis = terms.ndim - 3
            # The kit's step for these models (levers/hoist_logits.py), line for line, plus the block's terms.
            flat = jnp.reshape(pre, (nsb * sbs,) + tuple(pre.shape[2:]))
            index_barrier = (os.environ.get("AF3_FASTER_HOIST_INDEX_BARRIER", "") or "").strip().lower() not in HL.OFF_WORDS
            trans_mask = DT._trans_mask(gc, mask) if hasattr(DT, "_trans_mask") else None

            def super_block(act, i):
                def block(act, j):
                    idx = i * sbs + j
                    if index_barrier:           # a run-time block index: no constant-offset copy of every block's logits (see the kit's step)
                        idx = jax.lax.optimization_barrier(jnp.asarray(idx, jnp.int32))
                    lg = jax.lax.dynamic_index_in_dim(flat, idx, keepdims=False)
                    if extra_pair_bias is not None:
                        lg = lg + extra_pair_bias[None].astype(lg.dtype)
                    t = jax.lax.dynamic_index_in_dim(terms, idx, axis=block_axis, keepdims=False)
                    bb = jax.lax.dynamic_index_in_dim(b, idx, axis=0, keepdims=False)
                    sites = {name: (t[..., 0, :ch], t[..., 0, ch:], bb[0]), f"{name}ffw_": (t[..., 1, :ch], t[..., 1, ch:], bb[1])}
                    with _block_terms(sites):
                        act += DT.self_attention(act, mask, lg, self.config.attention, gc, single_cond, name=name, kq_norm=False,
                                                 use_gating_query=True)
                        act += compat.call_native(DT.transition_block, act, self.config.num_intermediate_factor, gc, single_cond,
                                                  name=name, mask=trans_mask)
                    return act, None

                act, _ = DT._stack(sbs, block, self.config.block_remat, with_per_layer_inputs=True, name=HL.LS)(act, jnp.arange(sbs, dtype=jnp.int32))
                return act, None

            act, _ = DT._stack(nsb, super_block, False, with_per_layer_inputs=True, name=HL.LS)(act, jnp.arange(nsb, dtype=jnp.int32))
            _STATE["traced"]["step"] += 1
            return act

    NativeCondMergeTransformer.__name__ = Base.__name__
    NativeCondMergeTransformer.__qualname__ = Base.__qualname__
    NativeCondMergeTransformer.__module__ = Base.__module__

    class CondMergeDiffusionHead(Head):
        """Tells the transformer the width of the token stream and of the conditioning (it builds the merged matrix before it sees either)."""
        @functools.wraps(Head.__call__)
        def __call__(self, *args, **kwargs):
            prev = dict(_CTX)
            _CTX["channels"] = int(self.config.per_token_channels)
            _CTX["cond_spec"] = jax.ShapeDtypeStruct((1, int(self.config.conditioning.seq_channel)), jnp.float32)
            try:
                return super().__call__(*args, **kwargs)
            finally:
                _CTX.clear()
                _CTX.update(prev)

    CondMergeDiffusionHead.__name__ = Head.__name__
    CondMergeDiffusionHead.__qualname__ = Head.__qualname__
    CondMergeDiffusionHead.__module__ = Head.__module__
    try:
        CondMergeDiffusionHead.__call__.__signature__ = inspect.signature(Head.__call__)     # callers read the native signature off the class
    except (TypeError, ValueError):
        pass

    prev_aln = DT.adaptive_layernorm

    def adaptive_layernorm(x, single_cond, name, global_config=None, atom=False, **kwargs):
        terms = _ACTIVE[-1].get(name) if _ACTIVE and _STATE["installed"] else None
        if terms is None or atom or SB._STATE["depth"] <= 0 or x.dtype != jnp.float32 or single_cond is None:
            return prev_aln(x, single_cond, name, global_config=global_config, atom=atom, **kwargs)
        _STATE["traced"]["aln"] += 1
        scale_w, bias_w, scale_b = terms
        x = hm.LayerNorm(name=f"{name}layer_norm", use_fast_variance=False, create_scale=False, create_offset=False)(x)
        x = jax.nn.sigmoid(scale_w + scale_b) * x + bias_w
        return x.astype(LOW)

    if gdm:
        _STATE["stock"] = (FH, "HoistTransformer", Base, DH, Head, DT, prev_aln, (CondMergeTransformer, CondMergeDiffusionHead, adaptive_layernorm))
        FH.HoistTransformer = CondMergeTransformer
    else:
        _STATE["stock"] = (DT, "Transformer", Base, DH, Head, DT, prev_aln, (NativeCondMergeTransformer, CondMergeDiffusionHead, adaptive_layernorm))
        DT.Transformer = NativeCondMergeTransformer
    DH.DiffusionHead = CondMergeDiffusionHead
    DT.adaptive_layernorm = adaptive_layernorm
    _STATE["installed"] = True
    return True


def uninstall() -> None:
    if not _STATE["installed"]:
        return
    owner, attr, Base, DH, Head, DT, prev_aln, mine = _STATE["stock"]
    # only what is still this lever's: something installed after it keeps its own wrapper (which then passes through ours, inert)
    if getattr(owner, attr) is mine[0]:
        setattr(owner, attr, Base)
    _NATIVE.clear()
    if DH.DiffusionHead is mine[1]:
        DH.DiffusionHead = Head
    if DT.adaptive_layernorm is mine[2]:
        DT.adaptive_layernorm = prev_aln
    _STATE["installed"] = False


def report() -> dict:
    return {"installed": _STATE["installed"], "max_tokens": _STATE["max_tokens"], **_STATE["traced"], "skipped": _STATE["skipped"],
            **({"native": True} if _STATE.get("native") else {})}
