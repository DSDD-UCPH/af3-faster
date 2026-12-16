"""ATOM_KEYS on alphafold3-colabfold 3.1.7 (sokrypton fork: OpenFold3 / AlphaFold 3 weights): the atom transformers' key side per atom, then gathered.

Same idea and same math as ``atom_keys.py`` (see there): each block of the diffusion head's atom encoder / decoder attends from subsets of 32 query atoms
to the 128-atom window around them; stock gathers the window's activations and then runs the keys' adaptive LayerNorm and the k and v projections on the
gathered rows (about four times per atom). Both are per-row functions, so this lever runs them once per atom (the queries layout) and gathers the projected
k and v into the windows.

What differs from the google-deepmind tree: the 3.1.7 native code already hoists the position-independent atom conditioning
(``atom_cross_att_encoder(conditioning_only=...)``), so there is no kit ATOM_COND_HOIST transformer to build on. Seams instead:
  * ``diffusion_transformer.CrossAttTransformer`` is rebound to a subclass of the same name whose ``__call__`` records the key gather of the call
    (``queries_to_keys``) and otherwise runs the code that was installed before;
  * ``diffusion_transformer.cross_attention`` (the native function, or the kit's ATOM_ATTN rebinding of it) is wrapped: inside the diffusion sampler's bf16
    scope (SAMPLER_BF16), for an AlphaFold 3 / OpenFold3 atom call the kernel's shapes tile, it computes the keys per atom with the kit's ATOM_ATTN
    kernel; every other call, and a shape the kernel does not tile, goes to the function that was installed before (counted by reason).
Modes (setting ``ATOM_KEYS``, the same plan syntax as atom_keys.py): ``proj`` (project per atom, gather k and v), ``window`` (as ``proj``, the attention
kernel reads each subset's key window in place: ``atom_window.py``), ``ln`` (normalise per atom, gather, project the gathered window as stock), ``off``.

The conditioning projections once per sample (what ``atom_adaln_hoist`` does on the other tree). The per-atom single conditioning does not change with
the denoising step, but every block still projected it in every step: the adaptive LayerNorms of the queries, the keys and the transition input
(``LayerNorm(cond) -> Linear -> scale, bias``) and the two adaptive-zero gates. Where the kit's HOIST_LOGITS is installed (``levers/hoist_logits.py``: it
computes the atom pair logits once per sample from the head's ``conditioning_only`` call), this lever computes those terms in the same call, from the
conditioning the head hands to that call, and runs the kit's step block with each block's terms as a per-layer input. The window plan of ``window`` mode
is made there too. ``AF3_FASTER_ATOM_NATIVE_HOIST=0`` leaves the projections in the step (and ``window`` falls back to ``proj``).

The step as straight-line code (``proj`` and ``window``). With the terms hoisted, a block still slices its weights out of the stacked parameters, casts
them and copies its pair logits and its terms out of stacked arrays in every step: the three blocks are a layer stack, and XLA does not move loop-invariant
work out of a loop (kernel profile, RTX 5090, OpenFold3 weights: 37 kernels per atom block and step). The same precompute call therefore also prepares each
block's weights as the kernels take them and keeps each block's terms and logits as arrays of their own; the step is a Python loop over the three blocks
with the lines of the block above. ``AF3_FASTER_ATOM_NATIVE_FLAT=0`` keeps the layer stack.
Not bit-identical to stock (the projections run on a quarter of the rows: another GEMM kernel); the same numerical class as the kit levers.
"""
from __future__ import annotations

import contextlib

from af3_faster.extra import config as xcfg

_STATE = {"installed": False, "stock": None, "traced": 0, "modes": set(), "fallback": {}, "skipped": None,
          "hoist": {"precompute": 0, "step": 0, "aln": 0, "azi": 0, "skipped_mem": 0, "window": 0, "window_aside": 0, "flat": 0, "flat_aside": 0}}
_GATHER = []                       # stack of the queries_to_keys of the CrossAttTransformer calls being traced
_WINDOW = []                       # stack of the window plan (start, pad, pad_row) of those calls, or None
_ACTIVE = []                       # stack of {"aln": {name: (scale, bias)}, "azi": {name: gate}} for the block being traced
_PRE = {"atom_cond": None}         # the head's atom conditioning while its precompute runs
_TERMS = {}                        # transformer name -> {"terms", "logits" (the stash it belongs to), "window", "mode"} of the sample being traced
PLAIN_MODELS = ("alphafold3", "openfold3", "openbind0")


def _fallback(reason: str) -> None:
    _STATE["fallback"][reason] = _STATE["fallback"].get(reason, 0) + 1


@contextlib.contextmanager
def _pushed(stack, value):
    stack.append(value)
    try:
        yield
    finally:
        stack.pop()


def install() -> bool:
    if _STATE["installed"]:
        return True
    import haiku as hk
    import jax
    import jax.numpy as jnp
    import tokamax
    from af3_faster import PREFIX
    from af3_faster import compat
    from af3_faster.extra import atom_keys as AK
    from af3_faster.extra import atom_window as AW
    from af3_faster.levers import atom_attn as AA
    from af3_faster.levers import sampler_bf16 as SB
    from alphafold3.model.atom_layout import atom_layout
    from alphafold3.model.network import diffusion_transformer as DT

    if not (AA._STATE.get("installed") and SB._STATE.get("installed")):
        _STATE["skipped"] = "needs ATOM_ATTN and SAMPLER_BF16"
        print(f"{PREFIX} EXTRA atom_keys not installed: {_STATE['skipped']}", flush=True)
        return False
    kmod = AA._load_kernel()
    hm = DT.hm
    LOW = jnp.bfloat16
    plan = AK.parse_plan(xcfg.get("ATOM_KEYS", AK.DEFAULT_PLAN))
    Stock = DT.CrossAttTransformer
    prev = DT.cross_attention
    foreign = getattr(SB, "_foreign_ada", lambda gc, atom: False)
    HL = None
    if xcfg.flag("ATOM_NATIVE_HOIST", True):
        from af3_faster.extra import of3_logits_hoist
        HL = of3_logits_hoist.native_seam()
    _STATE["hoist_seam"] = HL is not None
    max_bytes = float(xcfg.get("ADALN_HOIST_MAX_GB", "3")) * 2**30
    hoist = _STATE["hoist"]
    flat_on = xcfg.flag("ATOM_NATIVE_FLAT", True)

    def _block_weights(name, channels, heads, kd, vd, factor):
        """Inside a layer-stack body: one block's weights as the step's kernels take them (bf16; k | v side by side for the window kernel)."""
        tok = jax.ShapeDtypeStruct((1, channels), jnp.float32)
        val = jax.ShapeDtypeStruct((1, heads * vd), jnp.float32)
        hid = jax.ShapeDtypeStruct((1, factor * channels), jnp.float32)
        wq, bq = hm.haiku_linear_get_params(tok, num_output=(heads, kd), use_bias=True, name=f"{name}q_projection")
        wk, _ = hm.haiku_linear_get_params(tok, num_output=(heads, kd), name=f"{name}k_projection")
        wv, _ = hm.haiku_linear_get_params(tok, num_output=(heads, vd), name=f"{name}v_projection")
        wg, _ = hm.haiku_linear_get_params(tok, num_output=heads * vd, initializer="zeros", bias_init=1.0, name=f"{name}gating_query")
        wo, _ = hm.haiku_linear_get_params(val, num_output=channels, name=f"{name}transition2")
        wglu, _ = hm.haiku_linear_get_params(tok, num_output=2 * factor * channels, initializer="relu", name=f"{name}ffw_transition1")
        wt, _ = hm.haiku_linear_get_params(hid, num_output=channels, name=f"{name}ffw_transition2")
        out = {"wq": wq.astype(LOW), "bq": bq.astype(LOW), "wk": wk.astype(LOW), "wv": wv.astype(LOW), "wg": wg.astype(LOW), "wo": wo.astype(LOW),
               "wglu": jnp.reshape(wglu, (channels, 2, factor * channels)).astype(LOW), "wt": wt.astype(LOW)}
        if kd == vd:
            out["wkv"] = jnp.concatenate([wk, wv], axis=1).astype(LOW)
        return out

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

    def _plain(gc) -> bool:
        return compat.model_name(gc) in PLAIN_MODELS and not foreign(gc, True)

    class KeysGatherTransformer(Stock):
        def __call__(self, queries_act, queries_mask, queries_to_keys, keys_mask=None, queries_single_cond=None, keys_single_cond=None,
                     pair_cond=None, pair_mask=None, rope_q=None, rope_k=None):
            name = self.name
            gc = self.global_config

            def native():
                with _pushed(_GATHER, queries_to_keys), _pushed(_WINDOW, None):
                    return super(KeysGatherTransformer, self).__call__(queries_act, queries_mask, queries_to_keys, keys_mask, queries_single_cond,
                                                                       keys_single_cond, pair_cond, pair_mask=pair_mask, rope_q=rope_q, rope_k=rope_k)

            if HL is None or not _STATE["installed"]:
                return native()
            if HL._STASH.get("pre"):
                # The kit's precompute call (everything None but the pair conditioning): its pair logits, and next to them, in the same module
                # scope, this transformer's conditioning terms and the window plan, from the conditioning the head built for this sample.
                logits = native()
                _TERMS.pop(name, None)
                cond = _PRE["atom_cond"]
                qc = cond.get("queries_single_cond") if isinstance(cond, dict) else None
                kc = cond.get("keys_single_cond") if isinstance(cond, dict) else None
                usable = (HL._atom_key(name) and qc is not None and kc is not None and qc.dtype == jnp.float32 and _plain(gc)
                          and cond.get("rope_q") is None and cond.get("swa_mask") is None and cond.get("same_token_mask") is None)
                if not usable:
                    return logits
                S, Q = int(qc.shape[-3]), int(qc.shape[-2])
                mode = AK.mode_for_subsets(S, plan)
                keys_cond = qc if mode != "off" else kc                   # the key-side terms per atom where the keys are computed per atom
                if self.config.num_blocks * 2 * (2 * keys_cond.size + 6 * qc.size) > max_bytes:
                    hoist["skipped_mem"] += 1
                    return logits

                att = self.config.attention
                heads, kd, vd = att.num_head, att.key_dim // att.num_head, att.value_dim // att.num_head
                flat = flat_on and mode in ("proj", "window")

                def pre_block(carry):
                    terms = {"aln": {f"{name}q": _aln_terms(qc, f"{name}q"), f"{name}k": _aln_terms(keys_cond, f"{name}k"),
                                     f"{name}ffw_": _aln_terms(qc, f"{name}ffw_")},
                             "azi": {name: _azi_term(qc, name), f"{name}ffw_": _azi_term(qc, f"{name}ffw_")}}
                    ops = _block_weights(name, int(qc.shape[-1]), heads, kd, vd, self.config.num_intermediate_factor) if flat else {}
                    return carry, (terms, ops)

                # A layer stack draws from the Haiku RNG sequence; a private one keeps the sampler's noise stream where it was.
                with hk.with_rng(jax.random.PRNGKey(0)):
                    _, (terms, ops) = hk.experimental.layer_stack(self.config.num_blocks, with_per_layer_inputs=True)(pre_block)(
                        jnp.zeros((), jnp.float32))
                entry = {"terms": terms, "mode": mode, "per_atom_keys": mode != "off", "window": None, "blocks": None}
                q2k, kmask = cond.get("queries_to_keys"), cond.get("keys_mask")
                if mode == "window" and q2k is not None and kmask is not None:
                    # the windowed kernel loads rows start .. start + 127 of the per-atom keys: a layout whose atoms are not consecutive
                    # rows must not pass silently (NaN logits make every coordinate NaN)
                    start, pad, pad_row, ok = AW.window_plan(q2k.gather_idxs, q2k.gather_mask, kmask, S * Q)
                    logits = jnp.where(ok, logits, jnp.nan)
                    entry["window"] = (start, pad, pad_row)
                entry["logits"] = logits
                if flat:
                    # one array per block and operand: loop constants of the step (three blocks, a few MB each: plain slices)
                    take = lambda tree, b: jax.tree_util.tree_map(lambda v: v[b], tree)  # noqa: E731
                    entry["blocks"] = [{"terms": take(terms, b), "ops": take(ops, b), "logits": logits[b]} for b in range(self.config.num_blocks)]
                _TERMS[name] = entry
                hoist["precompute"] += 1
                return logits

            entry = _TERMS.get(name)
            pre = (HL._STASH.get("atom") or {}).get(name)
            usable = (entry is not None and pre is not None and entry["logits"] is pre and queries_act is not None and SB._STATE.get("depth", 0) > 0
                      and queries_act.dtype == jnp.float32 and pair_mask is None and rope_q is None and rope_k is None and _plain(gc))
            if not usable:
                return native()
            trans_mask = DT._trans_mask(gc, queries_mask) if hasattr(DT, "_trans_mask") else None
            if entry["blocks"] is not None:
                att = self.config.attention
                heads, kd, vd = att.num_head, att.key_dim // att.num_head, att.value_dim // att.num_head
                S, Q, K = int(queries_act.shape[-3]), int(queries_act.shape[-2]), int(keys_mask.shape[-1])
                if kmod.eligible((S, Q, heads, kd), (S, K, heads, kd), (S, K, heads, vd), tuple(pre.shape[1:])):
                    hoist["flat_aside"] += 1                          # the kernel does not tile these shapes: the layer-stack step and its fallbacks
                else:
                    window = (entry["mode"] == "window" and entry["window"] is not None and kd == vd
                              and not AW.eligible((S, Q, heads, kd), (S * Q, 2 * heads, kd), K))
                    x = queries_act
                    for blk in entry["blocks"]:
                        t, o = blk["terms"], blk["ops"]
                        # the attention: SAMPLER_BF16's adaptive LayerNorm with the block's terms (queries and keys normalise the same rows)
                        ln = hm.LayerNorm(name=f"{name}qlayer_norm", use_fast_variance=False, create_scale=False, create_offset=False)(x)
                        xq = (jax.nn.sigmoid(t["aln"][f"{name}q"][0]) * ln + t["aln"][f"{name}q"][1]).astype(LOW)
                        xk = (jax.nn.sigmoid(t["aln"][f"{name}k"][0]) * ln + t["aln"][f"{name}k"][1]).astype(LOW)
                        q = jnp.einsum("...a,ahi->...hi", xq, o["wq"]) + o["bq"]
                        if window:
                            kv = jnp.reshape(jnp.einsum("...a,ahi->...hi", xk, o["wkv"]), (S * Q, 2 * heads, kd))
                            weighted = AW.atom_attn_window(q, kv, queries_mask, keys_mask, entry["window"], blk["logits"], scale=float(kd) ** -0.5)
                            hoist["window"] += 1
                        else:
                            k = atom_layout.convert(queries_to_keys, jnp.einsum("...a,ahi->...hi", xk, o["wk"]), layout_axes=(-4, -3))
                            v = atom_layout.convert(queries_to_keys, jnp.einsum("...a,ahi->...hi", xk, o["wv"]), layout_axes=(-4, -3))
                            weighted = kmod.atom_attn(q, k, v.astype(q.dtype), queries_mask, keys_mask, blk["logits"], scale=float(kd) ** -0.5)
                        weighted = jnp.asarray(weighted, dtype=xq.dtype) * jax.nn.sigmoid(jnp.dot(xq, o["wg"]))
                        attn = jax.nn.sigmoid(t["azi"][name]) * jnp.dot(weighted, o["wo"])
                        # the transition on the post-attention activations: adaptive LayerNorm, SwiGLU, output projection, gate, mask
                        ln = hm.LayerNorm(name=f"{name}ffw_layer_norm", use_fast_variance=False, create_scale=False, create_offset=False)(x + attn)
                        xf = (jax.nn.sigmoid(t["aln"][f"{name}ffw_"][0]) * ln + t["aln"][f"{name}ffw_"][1]).astype(LOW)
                        trans = jax.nn.sigmoid(t["azi"][f"{name}ffw_"]) * jnp.dot(
                            tokamax.gated_linear_unit(x=xf, weights=o["wglu"], activation=jax.nn.swish), o["wt"])
                        if trans_mask is not None:
                            trans = trans * trans_mask[..., None].astype(trans.dtype)
                        x = x + attn + trans
                        _STATE["traced"] += 1
                    _STATE["modes"].add("window" if window else "proj")
                    hoist["step"] += 1
                    hoist["flat"] += 1
                    return x

            def block(queries_act, pair_logits, terms):
                # The kit's step block for these models (levers/hoist_logits.py), with this block's terms in reach of the adaptive functions.
                block_in = queries_act
                keys_act = atom_layout.convert(queries_to_keys, queries_act, layout_axes=(-3, -2))       # unused (and dropped) on the per-atom path
                with _pushed(_ACTIVE, terms):
                    attn = compat.call_native(DT.cross_attention, x_q=queries_act, x_k=keys_act, mask_q=queries_mask, mask_k=keys_mask,
                                              config=self.config.attention, global_config=gc, pair_logits=pair_logits,
                                              single_cond_q=queries_single_cond, single_cond_k=keys_single_cond, name=name,
                                              pair_mask=pair_mask, rope_q=rope_q, rope_k=rope_k)
                    trans = compat.call_native(DT.transition_block, queries_act + attn, self.config.num_intermediate_factor, gc, queries_single_cond,
                                               name=name, atom=True, mask=trans_mask)
                return block_in + attn + trans, None

            hoist["step"] += 1
            with _pushed(_GATHER, queries_to_keys), _pushed(_WINDOW, entry):
                stacked, _ = hk.experimental.layer_stack(self.config.num_blocks, with_per_layer_inputs=True)(block)(queries_act, pre, entry["terms"])
            return stacked

    KeysGatherTransformer.__name__ = Stock.__name__
    KeysGatherTransformer.__qualname__ = Stock.__qualname__
    KeysGatherTransformer.__module__ = Stock.__module__

    def cross_attention(x_q, x_k, mask_q, mask_k, config, global_config, pair_logits=None, single_cond_q=None, single_cond_k=None, name="",
                        kq_norm=False, pair_mask=None, keys_from_queries=None, rope_q=None, rope_k=None):
        entry = _WINDOW[-1] if _WINDOW else None

        def stock(why):
            if why:
                _fallback(why)
            call = lambda: prev(x_q, x_k, mask_q, mask_k, config, global_config, pair_logits=pair_logits, single_cond_q=single_cond_q,  # noqa: E731
                                single_cond_k=single_cond_k, name=name, kq_norm=kq_norm, pair_mask=pair_mask, keys_from_queries=keys_from_queries,
                                rope_q=rope_q, rope_k=rope_k)
            if _ACTIVE and entry is not None and entry.get("per_atom_keys"):
                # this call keeps the gathered key path: the key-side terms were made per atom and do not fit it; it computes its own
                terms = _ACTIVE[-1]
                with _pushed(_ACTIVE, {"aln": {k_: v_ for k_, v_ in terms["aln"].items() if k_ != f"{name}k"}, "azi": terms["azi"]}):
                    return call()
            return call()

        if not _GATHER or SB._STATE.get("depth", 0) <= 0:
            return stock(None)                                      # the evoformer's atom encoder and any call outside the sampler's bf16 scope
        if (global_config.model not in PLAIN_MODELS or kq_norm or pair_mask is not None or keys_from_queries is not None or rope_q is not None
                or pair_logits is None or single_cond_q is None or single_cond_k is None or x_q.dtype != jnp.float32):
            return stock("variant")
        subsets = int(x_q.shape[-3])
        mode = entry["mode"] if entry is not None else AK.mode_for_subsets(subsets, plan)
        if mode == "off":
            return stock(None)
        H, kd, vd = config.num_head, config.key_dim // config.num_head, config.value_dim // config.num_head
        S, Q, K = x_q.shape[-3], x_q.shape[-2], mask_k.shape[-1]
        if kmod.eligible((S, Q, H, kd), (S, K, H, kd), (S, K, H, vd), tuple(pair_logits.shape)):          # '' when the kernel tiles these shapes
            return stock("kernel_shape")
        window = False
        if mode == "window":
            window = entry is not None and entry.get("window") is not None and kd == vd and not AW.eligible((S, Q, H, kd), (S * Q, 2 * H, kd), int(K))
            if not window:
                hoist["window_aside"] += 1
                mode = "proj"                                          # no plan for this call (the hoist is off or stepped aside): gather the projected keys
        queries_to_keys = _GATHER[-1]
        # The kit's ATOM_ATTN cross_attention with the key side computed per atom; adaptive_layernorm / adaptive_zero_init are resolved through the
        # module at call time, so SAMPLER_BF16's (and any later) rebinding of them composes.
        gc = global_config
        x_qn = DT.adaptive_layernorm(x_q, single_cond_q, name=f"{name}q", global_config=gc, atom=True)
        x_kn = DT.adaptive_layernorm(x_q, single_cond_q, name=f"{name}k", global_config=gc, atom=True)
        q = hm.Linear((H, kd), use_bias=True, name=f"{name}q_projection")(x_qn)
        if window:
            # project per atom, k and v as one product, and let the attention kernel read each subset's window of consecutive atoms in place
            w_k, _ = hm.haiku_linear_get_params(x_kn, num_output=(H, kd), name=f"{name}k_projection")
            w_v, _ = hm.haiku_linear_get_params(x_kn, num_output=(H, vd), name=f"{name}v_projection")
            kv = jnp.einsum("...a,ahi->...hi", x_kn, jnp.concatenate([w_k, w_v], axis=1))                  # [S, Q, 2 H, D]
            kv = jnp.reshape(kv, (S * Q, 2 * H, kd))
            weighted_avg = AW.atom_attn_window(q, kv, mask_q, mask_k, entry["window"], pair_logits, scale=float(kd) ** -0.5)
            hoist["window"] += 1
        else:
            if mode == "ln":
                x_kg = atom_layout.convert(queries_to_keys, x_kn, layout_axes=(-3, -2))
                k = hm.Linear((H, kd), use_bias=False, name=f"{name}k_projection")(x_kg)
                v = hm.Linear((H, vd), use_bias=False, name=f"{name}v_projection")(x_kg)
            else:
                k = hm.Linear((H, kd), use_bias=False, name=f"{name}k_projection")(x_kn)
                v = hm.Linear((H, vd), use_bias=False, name=f"{name}v_projection")(x_kn)
                k = atom_layout.convert(queries_to_keys, k, layout_axes=(-4, -3))
                v = atom_layout.convert(queries_to_keys, v, layout_axes=(-4, -3))
            weighted_avg = kmod.atom_attn(q, k, v.astype(q.dtype), mask_q, mask_k, pair_logits, scale=float(kd) ** -0.5)
        weighted_avg = jnp.asarray(weighted_avg, dtype=x_qn.dtype)
        gate_logits = hm.Linear(H * vd, bias_init=1.0, initializer="zeros", name=f"{name}gating_query")(x_qn)
        weighted_avg *= jax.nn.sigmoid(gate_logits)
        _STATE["traced"] += 1
        _STATE["modes"].add("window" if window else mode)
        return DT.adaptive_zero_init(weighted_avg, x_qn.shape[-1], single_cond_q, gc, name, project=True, atom=True)

    cross_attention._atom_keys_native = True
    prev_aln, prev_azi = DT.adaptive_layernorm, DT.adaptive_zero_init

    def adaptive_layernorm(x, single_cond, name, global_config=None, atom=False, **kwargs):
        terms = _ACTIVE[-1]["aln"].get(name) if _ACTIVE and _STATE["installed"] else None
        if terms is None or SB._STATE.get("depth", 0) <= 0 or x.dtype != jnp.float32 or single_cond is None or foreign(global_config, atom):
            return prev_aln(x, single_cond, name, global_config=global_config, atom=atom, **kwargs)
        hoist["aln"] += 1
        scale, bias = terms
        x = hm.LayerNorm(name=f"{name}layer_norm", use_fast_variance=False, create_scale=False, create_offset=False)(x)
        x = jax.nn.sigmoid(scale) * x + bias
        return x.astype(LOW)

    def adaptive_zero_init(x, num_channels, single_cond, global_config, name, project=True, atom=False, **kwargs):
        cond = _ACTIVE[-1]["azi"].get(name) if _ACTIVE and _STATE["installed"] else None
        if (cond is None or not project or SB._STATE.get("depth", 0) <= 0 or single_cond is None or single_cond.dtype != jnp.float32 or x.dtype != LOW
                or foreign(global_config, atom)):
            return prev_azi(x, num_channels, single_cond, global_config, name, project=project, atom=atom, **kwargs)
        hoist["azi"] += 1
        output = hm.Linear(num_channels, name=f"{name}transition2")(x)
        return jax.nn.sigmoid(cond) * output

    stock_pre = HL._precompute if HL is not None else None
    if HL is not None:
        def _precompute(head, pair_cond, atom_cond):
            # the head's atom conditioning for the transformers' precompute calls, which the kit makes without it
            _PRE["atom_cond"] = atom_cond
            _TERMS.clear()
            try:
                stock_pre(head, pair_cond, atom_cond)
            finally:
                _PRE["atom_cond"] = None

        HL._precompute = _precompute
        DT.adaptive_layernorm, DT.adaptive_zero_init = adaptive_layernorm, adaptive_zero_init
        mine_pre = _precompute
    else:
        mine_pre = None
    _STATE["stock"] = (DT, Stock, prev, HL, stock_pre, mine_pre, prev_aln, prev_azi, (KeysGatherTransformer, cross_attention, adaptive_layernorm,
                                                                                     adaptive_zero_init))
    DT.CrossAttTransformer = KeysGatherTransformer
    DT.cross_attention = cross_attention
    _STATE["installed"] = True
    return True


def uninstall() -> None:
    if not _STATE["installed"]:
        return
    DT, Stock, prev, HL, stock_pre, mine_pre, prev_aln, prev_azi, mine = _STATE["stock"]
    # only what is still this lever's: something installed after it keeps its own wrapper (which passes through ours, inert once uninstalled)
    if DT.CrossAttTransformer is mine[0]:
        DT.CrossAttTransformer = Stock
    if DT.cross_attention is mine[1]:
        DT.cross_attention = prev
    if HL is not None:
        if HL._precompute is mine_pre:
            HL._precompute = stock_pre
        if DT.adaptive_layernorm is mine[2]:
            DT.adaptive_layernorm = prev_aln
        if DT.adaptive_zero_init is mine[3]:
            DT.adaptive_zero_init = prev_azi
    _TERMS.clear()
    _STATE["installed"] = False


def report() -> dict:
    out = {"installed": _STATE["installed"], "blocks": _STATE["traced"], "modes": sorted(_STATE["modes"]), "fallback": dict(_STATE["fallback"]),
           "skipped": _STATE["skipped"]}
    if _STATE.get("hoist_seam"):
        out["hoist"] = {k: v for k, v in _STATE["hoist"].items() if v}
    return out
