"""TEMPLATE_DEDUP: embed identical template slots once (inference only, exact).

``TemplateEmbedding`` embeds every one of the (4) template slots with the full template stack (a 2-block pairformer
at c=64 over N x N) and sums them in an ``hk.scan``. For template-free chains every slot is the same dummy template,
and the per-slot random key is not used by the embedder, so all 4 embeddings are identical. On the RTX 4090 at
1024 tokens the template stack costs ~1.8 s per seed (11 trunk passes), ~1.0 s on the 5090.

Here, at run time (``jax.lax.cond`` inside the jit, on a transparent-lifted pure embedder): if every template feature is identical across slots, the slot-0
embedding is computed once and the stock accumulation is replayed in the same ``hk.scan`` form
(``carry + embedding`` per slot, same carry dtype), so the sum is the same bits; otherwise the stock scan runs.
Inputs with real templates pay only the equality check.

GPUs where stock XLA chains bf16 adds in f32 (RTX 4090, cc 8.9): stock fuses the output LayerNorm of each slot embedding with the slot sum, so the
embedding is never rounded to bf16 before it is added; a once-computed bf16 embedding is therefore not bitwise (0.4 of the elements differ by one bf16
ulp). Mode ``f32tail`` (auto there) takes the embedder's output LayerNorm result in f32 (the cast back to bf16 skipped) and adds it as stock does (f32 add,
one rounding of the carry). Verified bitwise on the 4090 (tests/check_template_dedup_gpu.py: AF3 3.0.4 and 3.1.7/OF3 configs, N=128..768, identical and
distinct slots; full model: HRH1, OF3 weights, bucket 512, 20/20 samples). At 1024 tokens the module test shows the opposite regime (plain dedup
bitwise, f32tail not); the lever runs there all the same (bit-identity is not the bar), and ``AF3_FASTER_TEMPLATE_DEDUP_F32TAIL_MAX_N`` can cap it.
"""
from __future__ import annotations

from af3_faster.extra import config as xcfg

_STATE = {"installed": False, "traced": 0, "stock": None}


def _with_f32_output_norm(fn):
    """Wrap a SingleTemplateEmbedding call so its ``output_layer_norm`` returns the f32 value before the cast back to the activation dtype
    (hm.LayerNorm upcasts 16-bit inputs, normalises in f32 and casts the result back; here the last cast is skipped). Same parameters, same math."""
    def wrapped(*a, **k):
        import jax.numpy as jnp
        from alphafold3.model.components import haiku_modules as hm
        orig = hm.LayerNorm

        class _LN(orig):
            def __call__(self, x):
                if self.name.endswith("output_layer_norm") and x.dtype in (jnp.bfloat16, jnp.float16):
                    return orig.__call__(self, x.astype(jnp.float32))
                return orig.__call__(self, x)

        hm.LayerNorm = _LN
        try:
            return fn(*a, **k)
        finally:
            hm.LayerNorm = orig
    return wrapped


def install() -> bool:
    if _STATE["installed"]:
        return True
    import haiku as hk
    import jax
    import jax.numpy as jnp
    from alphafold3.model.components import haiku_modules as hm
    from alphafold3.model.network import template_modules as TM

    Stock = TM.TemplateEmbedding

    from af3_faster.extra import pairstream as PST
    # On GPUs where stock XLA keeps bf16 residual chains in f32 (cc 8.9: excess precision), it fuses the output LayerNorm of each slot
    # embedding with the ``carry + embedding`` of the slot sum, so the per-slot embedding is never rounded to bf16 before it is added.
    # An embedding computed once and handed on as a bf16 array is rounded, so the plain dedup is not bitwise there. Mode "f32tail"
    # hands on the LayerNorm output before its final cast (f32) and adds it as stock does (f32 add, one rounding of the carry).
    # AF3_FASTER_TEMPLATE_DEDUP_MODE = auto | round | f32tail | off; auto picks f32tail on f32-chained GPUs and round elsewhere.
    mode = xcfg.get("TEMPLATE_DEDUP_MODE", "auto").strip().lower()
    chained = PST.stock_adds_are_f32_chained()
    if mode == "auto":
        mode = "f32tail" if chained else "round"
    if mode == "off" or (chained and mode == "round" and xcfg.get("TEMPLATE_DEDUP_FORCE", "0") != "1"):
        _STATE["skipped"] = "off" if mode == "off" else "f32_chained_adds"
        _STATE["mode"] = None
        _STATE["installed"] = True
        return True
    _STATE["mode"] = mode
    f32tail = mode == "f32tail"
    # f32tail was verified bitwise on the RTX 4090 up to 768 tokens (module test, N=512/768; full model, HRH1 at bucket 512). At 1024 tokens the module
    # test shows the opposite regime (plain dedup bitwise, f32tail not: XLA fuses the tail differently). No size cap by default; the setting can impose one.
    f32tail_max_n = int(xcfg.get("TEMPLATE_DEDUP_F32TAIL_MAX_N", "100000"))

    import inspect
    # ColabFold 3.1.x: TemplateEmbedding / SingleTemplateEmbedding take ``use_dropout`` (3.0.4 has no such argument).
    takes_dropout = "use_dropout" in inspect.signature(TM.SingleTemplateEmbedding.__call__).parameters

    class TemplateEmbedding(Stock):
        def __call__(self, query_embedding, templates, padding_mask_2d, multichain_mask_2d, key, use_dropout=False):
            if getattr(self.global_config, "model", None) == "chai1":     # ColabFold 3.1.x: chai divides by the number of real templates
                return super().__call__(query_embedding, templates, padding_mask_2d, multichain_mask_2d, key, use_dropout) \
                    if takes_dropout else super().__call__(query_embedding, templates, padding_mask_2d, multichain_mask_2d, key)
            c = self.config
            num_residues = query_embedding.shape[0]
            if f32tail and num_residues > f32tail_max_n:
                return super().__call__(query_embedding, templates, padding_mask_2d, multichain_mask_2d, key, use_dropout) \
                    if takes_dropout else super().__call__(query_embedding, templates, padding_mask_2d, multichain_mask_2d, key)
            num_templates = templates.aatype.shape[0]
            query_num_channels = query_embedding.shape[2]
            assert padding_mask_2d.shape == (num_residues, num_residues)
            subkeys = jnp.array(jax.random.split(key, num_templates))
            scan_init = jnp.zeros((num_residues, num_residues, c.num_channels), dtype=query_embedding.dtype)
            cfg_, gc_ = self.config, self.global_config

            # The embedder as a pure function with the stock parameter names (transparent_lift), so the slot loop and the
            # dedup branch can use jax.lax control flow: haiku's stateful scan/cond reserve RNG keys, and any extra
            # reservation shifts the Haiku RNG sequence seen downstream (e.g. the diffusion noise).
            if takes_dropout:
                single = lambda q, t, pm, mm, k: TM.SingleTemplateEmbedding(cfg_, gc_)(q, t, pm, mm, k, use_dropout)  # noqa: E731
            else:
                single = lambda q, t, pm, mm, k: TM.SingleTemplateEmbedding(cfg_, gc_)(q, t, pm, mm, k)  # noqa: E731
            if f32tail:
                single = _with_f32_output_norm(single)
            inner = hk.transform(single)
            t0 = jax.tree_util.tree_map(lambda x: x[0], templates)
            params = hk.experimental.transparent_lift(inner.init)(jax.random.PRNGKey(0), query_embedding, t0, padding_mask_2d,
                                                                  multichain_mask_2d, subkeys[0])
            # 3.1.x: the no-op dropout of the template stack draws a key even at rate 0, so apply needs an rng (the slot key; its values are unused).
            apply = (lambda q, t, pm, mm, k: inner.apply(params, k, q, t, pm, mm, k)) if takes_dropout else \
                (lambda q, t, pm, mm, k: inner.apply(params, None, q, t, pm, mm, k))  # noqa: E731
            # RNG: the stock slot loop is an hk.scan whose body draws Haiku keys: the embedder's template-stack
            # hk.experimental.layer_stack calls maybe_next_rng_key() twice per call in apply (haiku layer_stack.py: the
            # params/state path and _get_rng_stack). Replay exactly that consumption with an hk.scan of the same length
            # that only draws the keys, so the Haiku RNG sequence downstream (the diffusion noise) is unchanged.
            draws = int(xcfg.get("TEMPLATE_DEDUP_RNG_DRAWS", "2"))

            def _rng_only(carry, _):
                for _i in range(draws):
                    hk.maybe_next_rng_key()
                return carry, None

            hk.scan(_rng_only, jnp.zeros((), jnp.int32), subkeys)

            def full(operands):
                q, tmpl, pm, mm = operands
                if f32tail:
                    return jax.lax.scan(lambda carry, x: ((carry.astype(jnp.float32) + apply(q, x[0], pm, mm, x[1]).astype(jnp.float32)).astype(carry.dtype), None),
                                        scan_init, (tmpl, subkeys))[0]
                return jax.lax.scan(lambda carry, x: (carry + apply(q, x[0], pm, mm, x[1]), None), scan_init, (tmpl, subkeys))[0]

            def dedup(operands):
                q, tmpl, pm, mm = operands
                e = apply(q, jax.tree_util.tree_map(lambda x: x[0], tmpl), pm, mm, subkeys[0])
                if f32tail:   # e is the f32 LayerNorm output; stock adds it in f32 and rounds the carry
                    return jax.lax.scan(lambda carry, _: ((carry.astype(e.dtype) + e).astype(carry.dtype), None), scan_init, subkeys)[0]
                return jax.lax.scan(lambda carry, _: (carry + e, None), scan_init, subkeys)[0]   # the stock accumulation

            leaves = [x for x in jax.tree_util.tree_leaves(templates) if hasattr(x, "shape") and x.ndim >= 1 and x.shape[0] == num_templates]
            same = jnp.all(jnp.stack([jnp.all(x == x[:1]) for x in leaves])) if leaves else jnp.array(False)
            _STATE["traced"] += 1
            summed = jax.lax.cond(same, dedup, full, (query_embedding, templates, padding_mask_2d, multichain_mask_2d))

            embedding = summed / (1e-7 + num_templates)
            embedding = jax.nn.relu(embedding)
            embedding = hm.Linear(query_num_channels, initializer='relu', name='output_linear')(embedding)
            assert embedding.shape == (num_residues, num_residues, query_num_channels)
            return embedding

    TemplateEmbedding.__name__ = Stock.__name__
    TemplateEmbedding.__qualname__ = Stock.__qualname__
    TemplateEmbedding.__module__ = Stock.__module__
    _STATE["stock"] = (TM, Stock)
    TM.TemplateEmbedding = TemplateEmbedding
    _STATE["installed"] = True
    return True


def uninstall() -> None:
    if _STATE["installed"] and _STATE["stock"]:
        TM, Stock = _STATE["stock"]
        TM.TemplateEmbedding = Stock
        _STATE["installed"] = False


def report() -> dict:
    return {"installed": _STATE["installed"], "traced": _STATE["traced"], "skipped": _STATE.get("skipped"), "mode": _STATE.get("mode")}
