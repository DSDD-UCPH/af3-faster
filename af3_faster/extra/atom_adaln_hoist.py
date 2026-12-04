"""ATOM_ADALN_HOIST: the atom transformers' conditioning projections once per sample, not once per denoising step.

Every block of the diffusion head's atom encoder and decoder (3 + 3 per step, 200 steps) modulates its activations with projections of
the per-atom single conditioning: the adaptive LayerNorms of the queries, the keys and the transition input
(``LayerNorm(cond) -> Linear -> scale, bias``) and the two adaptive-zero gates (``Linear(cond)``). The conditioning comes from the
reference structure and the trunk only -- the kit's ATOM_COND_HOIST already builds it once per sample -- but its projections were still
recomputed inside every step: per block a LayerNorm over the keys' conditioning [subsets, 128, 128], a GEMM over it, and the smaller
ones for the queries (nsys, RTX 5090, 512 tokens: ~90 us of each ~700 us atom block; ~5 % of the sampler).

This lever computes them where the kit computes the atom pair logits (the transformer's ``precompute`` mode, once per sample) and hands
them to the blocks as per-layer inputs. The lines are the kit's SAMPLER_BF16 ``adaptive_layernorm`` / ``adaptive_zero_init`` split at
the point where the conditioning meets the activations: same parameters, same operands and dtypes, same GEMMs; only when they run changes.

Seams: the kit's atom transformer class is a closure variable of its encoder / decoder; it is replaced, in that closure cell, by a
subclass with the two extra duties. ``diffusion_transformer.adaptive_layernorm`` / ``adaptive_zero_init`` are wrapped: inside a block
that has precomputed terms they use them, everywhere else they are the functions that were installed before.

Needs the kit's ATOM_COND_HOIST and SAMPLER_BF16 (fast mode on the google-deepmind tree); otherwise the lever is not installed.
Memory: the keys' scale and bias are the large part (2 x blocks x subsets x 128 x 128 bf16 per transformer: ~150 MB at 512 tokens,
linear in atoms); above ``AF3_FASTER_ADALN_HOIST_MAX_GB`` (default 3) the lever leaves that sample's steps as they were.
"""
from __future__ import annotations

import contextlib

from af3_faster import PREFIX
from af3_faster.extra import config as xcfg

_STATE = {"installed": False, "stock": None, "traced": {"precompute": 0, "step": 0, "aln": 0, "azi": 0, "skipped_mem": 0}, "skipped": None}
_ACTIVE = []                    # stack of {"aln": {name: (scale, bias)}, "azi": {name: cond}} for the block being traced
_OPTIONS = {"keys_from_queries": None}       # None, or subsets -> "window" | "proj" | "ln" | "off": set by the atom_keys lever (atom_keys.py)


def _closure_cell(fn, class_name):
    """The closure cell of ``fn`` that holds the class called ``class_name`` (one cell is shared by every function closing over it)."""
    for cell in getattr(fn, "__closure__", None) or ():
        try:
            value = cell.cell_contents
        except ValueError:
            continue
        if isinstance(value, type) and value.__name__ == class_name:
            return cell
    return None


@contextlib.contextmanager
def _block_terms(terms):
    _ACTIVE.append(terms)
    try:
        yield
    finally:
        _ACTIVE.pop()


def install() -> bool:
    if _STATE["installed"]:
        return True
    import haiku as hk
    import jax
    import jax.numpy as jnp
    from af3_faster.levers import atom_attn as AA
    from af3_faster.levers import atom_cond_hoist as ACH
    from af3_faster.levers import sampler_bf16 as SB
    from alphafold3.model.atom_layout import atom_layout
    from alphafold3.model.network import atom_cross_attention as ACA
    from alphafold3.model.network import diffusion_transformer as DT

    hm = DT.hm
    LOW = jnp.bfloat16
    cell = _closure_cell(ACA.atom_cross_att_encoder, "HoistCrossAttTransformer")
    if not (ACH._STATE.get("installed") and SB._STATE.get("installed") and cell is not None):
        _STATE["skipped"] = "needs ATOM_COND_HOIST and SAMPLER_BF16"
        print(f"{PREFIX} EXTRA atom_adaln_hoist not installed: {_STATE['skipped']}", flush=True)
        return False
    Base = cell.cell_contents
    foreign = getattr(SB, "_foreign_ada", lambda gc, atom: False)
    max_bytes = float(xcfg.get("ADALN_HOIST_MAX_GB", "3")) * 2**30

    def _aln_terms(single_cond, name):
        # SAMPLER_BF16's adaptive_layernorm, the lines that read only the conditioning.
        cond = hm.LayerNorm(name=f"{name}single_cond_layer_norm", use_fast_variance=False, create_offset=False)(single_cond)
        cond = cond.astype(LOW)
        channels = single_cond.shape[-1]
        scale = hm.Linear(channels, initializer="zeros", use_bias=True, name=f"{name}single_cond_scale")(cond)
        bias = hm.Linear(channels, initializer="zeros", name=f"{name}single_cond_bias")(cond)
        return scale, bias

    def _azi_term(single_cond, name):
        # SAMPLER_BF16's adaptive_zero_init, the gate projection.
        return hm.Linear(single_cond.shape[-1], initializer="zeros", use_bias=True, bias_init=-2.0, name=f"{name}adaptive_zero_cond")(single_cond.astype(LOW))

    class AdaHoistCrossAttTransformer(Base):
        def __call__(self, queries_act, queries_mask, queries_to_keys, keys_mask, queries_single_cond, keys_single_cond, pair_cond,
                     mode="stock", pair_logits_pre=None):
            name = self.name
            if mode == "precompute":
                logits = super().__call__(queries_act, queries_mask, queries_to_keys, keys_mask, queries_single_cond, keys_single_cond, pair_cond,
                                          mode="precompute")
                usable = (queries_single_cond is not None and keys_single_cond is not None and queries_single_cond.dtype == jnp.float32
                          and not foreign(self.global_config, True))
                nbytes = self.config.num_blocks * 2 * (2 * keys_single_cond.size + 6 * queries_single_cond.size) if usable else 0
                if not usable or nbytes > max_bytes:
                    _STATE["traced"]["skipped_mem"] += int(usable)
                    return logits

                # atom_keys: the key-side terms per atom (queries layout); the blocks gather the projected keys, not their inputs.
                pick = _OPTIONS["keys_from_queries"]
                key_mode = pick(int(queries_single_cond.shape[-3])) if pick else "off"
                keys_cond = queries_single_cond if key_mode != "off" else keys_single_cond

                def pre_block(carry):
                    terms = {"aln": {f"{name}q": _aln_terms(queries_single_cond, f"{name}q"), f"{name}k": _aln_terms(keys_cond, f"{name}k"),
                                     f"{name}ffw_": _aln_terms(queries_single_cond, f"{name}ffw_")},
                             "azi": {name: _azi_term(queries_single_cond, name), f"{name}ffw_": _azi_term(queries_single_cond, f"{name}ffw_")}}
                    return carry, terms

                # A layer stack draws from the Haiku RNG sequence; a private one keeps the sampler's noise stream where it was.
                with hk.with_rng(jax.random.PRNGKey(0)):
                    _, terms = hk.experimental.layer_stack(self.config.num_blocks, with_per_layer_inputs=True)(pre_block)(jnp.zeros((), jnp.float32))
                _STATE["traced"]["precompute"] += 1
                _STATE["key_modes"] = set(_STATE.get("key_modes", ())) | {key_mode}
                out = {"pair_logits": logits, "ada": terms, "keys_from_queries": key_mode}
                if key_mode == "window":
                    # the windowed kernel loads rows start .. start + 127 of the per-atom keys: a layout whose atoms are not consecutive
                    # rows must not pass silently (NaN logits make every coordinate NaN)
                    from af3_faster.extra import atom_window as AW
                    start, pad, pad_row, ok = AW.window_plan(queries_to_keys.gather_idxs, queries_to_keys.gather_mask, keys_mask,
                                                             int(queries_single_cond.shape[-3]) * int(queries_single_cond.shape[-2]))
                    out["pair_logits"] = jnp.where(ok, logits, jnp.nan)
                    out["window"] = (start, pad, pad_row)
                return out
            if not (mode == "step" and isinstance(pair_logits_pre, dict) and "ada" in pair_logits_pre):
                return super().__call__(queries_act, queries_mask, queries_to_keys, keys_mask, queries_single_cond, keys_single_cond, pair_cond,
                                        mode=mode, pair_logits_pre=pair_logits_pre)

            att = self.config.attention
            H, kd, vd = att.num_head, att.key_dim // att.num_head, att.value_dim // att.num_head
            kmod = AA._load_kernel() if AA._STATE.get("installed") else None
            from_queries = pair_logits_pre.get("keys_from_queries", "off") != "off" and kmod is not None and queries_act.dtype == jnp.float32
            if from_queries:
                S, Q = queries_act.shape[-3], queries_act.shape[-2]
                K = keys_mask.shape[-1]
                from_queries = not kmod.eligible((S, Q, H, kd), (S, K, H, kd), (S, K, H, vd), tuple(pair_logits_pre["pair_logits"].shape[1:]))
            window = False
            if from_queries and pair_logits_pre["keys_from_queries"] == "window":
                from af3_faster.extra import atom_window as AW
                S, Q = queries_act.shape[-3], queries_act.shape[-2]
                window = kd == vd and not AW.eligible((S, Q, H, kd), (S * Q, 2 * H, kd), int(keys_mask.shape[-1]))
                if not window:
                    _STATE["traced"]["window_aside"] = _STATE["traced"].get("window_aside", 0) + 1

            def cross_attention_from_queries(queries_act, pair_logits):
                # The kit's ATOM_ATTN cross_attention with the key side computed per atom: the keys' adaptive LayerNorm and the k / v
                # projections are per-row functions, so normalising and projecting the 32 query atoms of a subset and gathering the results
                # to the 128-key window is the computation stock does on the gathered window (window slots without an atom are zero in
                # both: the gather zero-fills them, and stock's key path maps a zero activation with zero conditioning to zero k and v).
                gc = self.global_config
                x_q = DT.adaptive_layernorm(queries_act, queries_single_cond, name=f"{name}q", global_config=gc, atom=True)
                x_k = DT.adaptive_layernorm(queries_act, queries_single_cond, name=f"{name}k", global_config=gc, atom=True)
                q = hm.Linear((H, kd), use_bias=True, name=f"{name}q_projection")(x_q)
                if pair_logits_pre["keys_from_queries"] == "ln":
                    # gather the normalised atoms: the k / v projections keep stock's shape (the same GEMM, hence the same cuBLAS kernel)
                    x_k = atom_layout.convert(queries_to_keys, x_k, layout_axes=(-3, -2))
                    k = hm.Linear((H, kd), use_bias=False, name=f"{name}k_projection")(x_k)
                    v = hm.Linear((H, vd), use_bias=False, name=f"{name}v_projection")(x_k)
                elif window:
                    # project per atom, k and v as one product (what XLA makes of the two projections anyway), and let the attention
                    # kernel read each subset's window of consecutive atoms in place: no gathered copy of k and v
                    w_k, _ = hm.haiku_linear_get_params(x_k, num_output=(H, kd), name=f"{name}k_projection")
                    w_v, _ = hm.haiku_linear_get_params(x_k, num_output=(H, vd), name=f"{name}v_projection")
                    kv = jnp.einsum("...a,ahi->...hi", x_k, jnp.concatenate([w_k, w_v], axis=1))          # [S, Q, 2 H, D]
                    S, Q = x_k.shape[-3], x_k.shape[-2]
                    kv = jnp.reshape(kv, (S * Q, 2 * H, kd))
                    weighted_avg = AW.atom_attn_window(q, kv, queries_mask, keys_mask, pair_logits_pre["window"], pair_logits,
                                                       scale=float(kd) ** -0.5)
                    _STATE["traced"]["window"] = _STATE["traced"].get("window", 0) + 1
                else:
                    # project per atom and gather k and v: a quarter of the GEMM rows
                    k = hm.Linear((H, kd), use_bias=False, name=f"{name}k_projection")(x_k)
                    v = hm.Linear((H, vd), use_bias=False, name=f"{name}v_projection")(x_k)
                    k = atom_layout.convert(queries_to_keys, k, layout_axes=(-4, -3))
                    v = atom_layout.convert(queries_to_keys, v, layout_axes=(-4, -3))
                if not window:
                    weighted_avg = kmod.atom_attn(q, k, v.astype(q.dtype), queries_mask, keys_mask, pair_logits, scale=float(kd) ** -0.5)
                weighted_avg = jnp.asarray(weighted_avg, dtype=x_q.dtype)
                gate_logits = hm.Linear(H * vd, bias_init=1.0, initializer="zeros", name=f"{name}gating_query")(x_q)
                weighted_avg *= jax.nn.sigmoid(gate_logits)
                AA._STATE["traced"] += 1
                site = AA._site(name)
                AA._STATE["sites"][site] = AA._STATE["sites"].get(site, 0) + 1
                _STATE["traced"]["keys_from_queries"] = _STATE["traced"].get("keys_from_queries", 0) + 1
                return DT.adaptive_zero_init(weighted_avg, x_q.shape[-1], queries_single_cond, gc, name, atom=True)

            keys_terms_per_atom = pair_logits_pre.get("keys_from_queries", "off") != "off"

            def block(queries_act, pair_logits, terms):
                # The kit's step block, with this block's precomputed conditioning terms in reach of the two adaptive functions.
                if keys_terms_per_atom and not from_queries:
                    # the key-side terms were precomputed per atom but this call keeps stock's key path (the attention kernel does not
                    # tile it): that path computes its own terms on the gathered window
                    terms = {"aln": {k_: v_ for k_, v_ in terms["aln"].items() if k_ != f"{name}k"}, "azi": terms["azi"]}
                with _block_terms(terms):
                    if from_queries:
                        queries_act += cross_attention_from_queries(queries_act, pair_logits)
                    else:
                        keys_act = atom_layout.convert(queries_to_keys, queries_act, layout_axes=(-3, -2))
                        queries_act += DT.cross_attention(x_q=queries_act, x_k=keys_act, mask_q=queries_mask, mask_k=keys_mask, config=att,
                                                          global_config=self.global_config, pair_logits=pair_logits, single_cond_q=queries_single_cond,
                                                          single_cond_k=keys_single_cond, name=name)
                    queries_act += DT.transition_block(queries_act, self.config.num_intermediate_factor, self.global_config, queries_single_cond, name=name)
                return queries_act, None

            _STATE["traced"]["step"] += 1
            return hk.experimental.layer_stack(self.config.num_blocks, with_per_layer_inputs=True)(block)(
                queries_act, pair_logits_pre["pair_logits"], pair_logits_pre["ada"])[0]

    AdaHoistCrossAttTransformer.__name__ = Base.__name__
    AdaHoistCrossAttTransformer.__qualname__ = Base.__qualname__
    AdaHoistCrossAttTransformer.__module__ = Base.__module__

    prev_aln, prev_azi = DT.adaptive_layernorm, DT.adaptive_zero_init

    def adaptive_layernorm(x, single_cond, name, global_config=None, atom=False, **kwargs):
        terms = _ACTIVE[-1]["aln"].get(name) if _ACTIVE else None
        if terms is None or SB._STATE["depth"] <= 0 or x.dtype != jnp.float32 or single_cond is None or foreign(global_config, atom):
            return prev_aln(x, single_cond, name, global_config=global_config, atom=atom, **kwargs)
        _STATE["traced"]["aln"] += 1
        scale, bias = terms
        x = hm.LayerNorm(name=f"{name}layer_norm", use_fast_variance=False, create_scale=False, create_offset=False)(x)
        x = jax.nn.sigmoid(scale) * x + bias
        return x.astype(LOW)

    def adaptive_zero_init(x, num_channels, single_cond, global_config, name, project=True, atom=False, **kwargs):
        cond = _ACTIVE[-1]["azi"].get(name) if _ACTIVE else None
        if (cond is None or not project or SB._STATE["depth"] <= 0 or single_cond is None or single_cond.dtype != jnp.float32 or x.dtype != LOW
                or foreign(global_config, atom)):
            return prev_azi(x, num_channels, single_cond, global_config, name, project=project, atom=atom, **kwargs)
        _STATE["traced"]["azi"] += 1
        output = hm.Linear(num_channels, name=f"{name}transition2")(x)
        return jax.nn.sigmoid(cond) * output

    _STATE["stock"] = (cell, Base, DT, prev_aln, prev_azi)
    cell.cell_contents = AdaHoistCrossAttTransformer
    DT.adaptive_layernorm, DT.adaptive_zero_init = adaptive_layernorm, adaptive_zero_init
    _STATE["installed"] = True
    return True


def uninstall() -> None:
    if not _STATE["installed"]:
        return
    cell, Base, DT, prev_aln, prev_azi = _STATE["stock"]
    cell.cell_contents = Base
    DT.adaptive_layernorm, DT.adaptive_zero_init = prev_aln, prev_azi
    _STATE["installed"] = False


def report() -> dict:
    return {"installed": _STATE["installed"], **_STATE["traced"], "skipped": _STATE["skipped"]}
