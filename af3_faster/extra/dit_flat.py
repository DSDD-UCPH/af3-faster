"""DIT_FLAT: the diffusion token transformer's step as straight-line code over operands prepared once per sample.

The 24 blocks of the token transformer are a layer stack: one traced block, run 24 times with its parameters taken out of stacked
arrays. Inside a denoising step that costs more than the arithmetic at small sizes. A kernel profile of OpenFold3 weights on the
ColabFold tree with every kernel attributed to its source (RTX 5090) shows, per block and step, next to the five kernels
that do the work (the q / k / v / gate product, the attention, its output product, the SwiGLU and the transition's output product):

  * the block's weights sliced out of the stacked parameters, cast to bf16 and (q | k | v | gate, scale | bias) concatenated again,
  * the conditioning normalised, cast and projected per site (two adaptive LayerNorms and two adaptive-zero gates per block),
  * the block's pair logits copied out of the resident [24, H, N, N] array.

None of it depends on the step except the conditioning's values, and XLA does not move loop-invariant work out of a loop. At 128 tokens
a block is 22 kernels of which 9 do the work: 37 % of the token transformer's time, a quarter of a seed; at 512 tokens 17 % and 6 %.

This lever prepares every block's operands once per sample: the weights as the kernels take them (bf16, q | k | v | gate side by
side, the SwiGLU's as [K, 2, N]), every block's pair logits as an array of its own, and two matrices that hold the conditioning
projections of all blocks ([C, 24 x 4 ch] for the adaptive LayerNorms with each LayerNorm gain folded into its rows, as
``dit_cond_merge`` does, and [C, 24 x 2 ch] for the adaptive-zero gates). The step is then a Python loop over the blocks: two
conditioning products for the whole step, and per block the kernels that do the work, each reading arrays that are loop constants.
The products run on ``dit_gemm``'s GEMM with its tile table (cuBLAS where the table has no entry), the SwiGLU on tokamax's kernel with
the table's tile, the attention on whatever DATTN serves the diffusion site with.

Same parameters and the same operations as the step it replaces (SAMPLER_BF16's adaptive LayerNorm and adaptive-zero gate, DATTN's
attention core, ``dit_gemm``'s products). Not bit-identical: the conditioning projections are two products instead of 96 (another
accumulation order), as with ``dit_cond_merge``.

Two seams:

  * The ColabFold tree (3.1.7) with the kit's HOIST_LOGITS (``of3_logits_hoist``), for the models whose token transformer has a
    pair LayerNorm per block and the plain AlphaFold 3 block (OpenFold3). The operands are prepared where HOIST_LOGITS computes the
    pair logits. Memory: the per-block logits are a second copy of the stash while it is made; above ``DIT_FLAT_LOGITS_GB``
    (default 6) the step reads each block's logits from the stash as before and keeps everything else. Where a byte offset into the
    stash reaches 2^32 (from 1709 tokens) the lever steps aside for the kit's step: that is the size from which ptxas 12.8-13.0
    miscompiles a kernel that copies blocks out of the stash at constant offsets, and only the kit's four-blocks-per-kernel form is
    measured there.
  * The google-deepmind tree with the kit's diffusion hoist (``fpf/diffusion_hoist.py``: the transformer's ``precompute`` call once
    per sample, its ``step`` call per denoising step), AlphaFold 3 weights. There ``diffusion_unroll`` already makes the step
    straight-line code, and XLA shares the weight slices, the q | k | v | gate concatenations and the six pair-logit projections
    between the four steps of a loop iteration, but it leaves them inside the loop: 50 times per seed instead of once (kernel
    profile, RTX 5090: 0.035 s of a 0.66 s seed at 128 tokens, 0.09 s of 3.9 s at 512). The precompute call prepares
    the operands, with the pair logits made the way the native step makes them (one LayerNorm of the pair conditioning, one
    projection per super-block) and kept as one array per block; no stacked array of all blocks exists, so the offset bound above
    does not apply. Memory: the step holds the pair logits of all blocks, which the fully unrolled step does anyway; where
    ``diffusion_unroll`` keeps the super-block loop (its memory plan above 1024 tokens) the lever steps aside, as it does without
    ``diffusion_unroll`` once the logits exceed 1 GiB.

Any other model, and a call outside the sampler's bf16 scope, runs the step that was installed before. ``DIT_FLAT_MAX_TOKENS`` bounds
the token count served (default: none).
"""
from __future__ import annotations

import functools
import inspect
import math

from af3_faster import PREFIX
from af3_faster.extra import config as xcfg

_STATE = {"installed": False, "stock": None, "skipped": None, "max_tokens": None, "seam": None,
          "traced": {"precompute": 0, "step": 0, "blocks": 0, "skipped_size": 0, "logits_from_stash": 0}}
_CTX = {"channels": None, "cond_spec": None}        # widths of the diffusion head being traced
_PREP = {}                                          # {"prep": the prepared operands of the sample being traced}
_PRE = {}                                           # {"plain": True} while this lever's own precompute call runs (ColabFold tree)
NATIVE_MODELS = ("openfold3",)                      # ColabFold tree, a pair LayerNorm per block: the models whose block this transcribes
PLAIN_MODELS = ("alphafold3", "openbind0")          # ColabFold tree, the AlphaFold 3 layout (one pair LayerNorm for the stack; OpenBind 0 has it too): the same
LOOP_LOGITS_BYTES = 2**30                           # google-deepmind tree, super-block loop kept: all blocks' logits at most this
RUNTIME_BLOCK_INDEX = xcfg.get("DIT_FLAT_RUNTIME_INDEX", "1") != "0"     # a block's conditioning terms at a run-time index (see flat_step)


def parse_max_tokens(raw):
    raw = str(raw or "").strip()
    if not raw:
        return math.inf
    try:
        value = float(raw)
        if value < 0 or value != int(value):
            raise ValueError(raw)
        return int(value)
    except ValueError:
        raise ValueError(f"af3-faster: DIT_FLAT_MAX_TOKENS: {raw!r} is not a whole number of tokens") from None


def _step_fully_unrolled() -> bool:
    """True while a diffusion head is traced whose layer stacks ``diffusion_unroll`` unrolls completely: that step holds the pair
    logits of all blocks at once whatever this lever does."""
    try:
        from af3_faster.extra import diffusion_unroll as DU
        return bool(DU._STATE.get("installed") and DU._STATE.get("active") and (DU._STATE.get("mode") or ("off", None))[0] == "full")
    except Exception:  # noqa: BLE001
        return False


def install() -> bool:
    if _STATE["installed"]:
        return True
    import haiku as hk
    import jax
    import jax.numpy as jnp
    from af3_faster import compat
    from af3_faster import profiles
    from af3_faster.extra import dit_gemm as DG
    from af3_faster.levers import dattn as DA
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
    if not (SB._STATE.get("installed") and DA._STATE.get("installed") and (gdm or HL is not None)):
        _STATE["skipped"] = ("needs SAMPLER_BF16, DATTN and either the diffusion hoist of the google-deepmind tree or HOIST_LOGITS on a "
                             "tree whose head hoists its own conditioning")
        print(f"{PREFIX} EXTRA dit_flat not installed: {_STATE['skipped']}", flush=True)
        return False
    limit = _STATE["max_tokens"] = xcfg.resolve("DIT_FLAT_MAX_TOKENS", parse_max_tokens, "")
    logits_bytes = float(xcfg.get("DIT_FLAT_LOGITS_GB", "6")) * 2**30
    # the products and the SwiGLU as dit_gemm serves them: its tile table for this card, cuBLAS / tokamax's own tile without an entry
    table = DG._STATE.get("table")
    if table is None:
        try:
            entry = profiles.card_entry("dit_gemm")[1]
            table = DG.table_for(entry, DG.device_cores()) if entry is not None else {}
        except Exception:  # noqa: BLE001
            table = {}
    forced = DG.forced_cfg()
    interpret = xcfg.get("DITGEMM_INTERPRET", "0") == "1"            # CPU tests only
    product = {kind: DG.make_product(kind, table, forced, interpret) for kind in DG.GEMMS}
    glu = DG.make_glu(table)
    LOW = jnp.bfloat16
    foreign = getattr(SB, "_foreign_ada", lambda gc, atom: False)
    traced = _STATE["traced"]

    class _Gain(hk.Module):
        """The gain of a LayerNorm of the same name (``hm.LayerNorm`` keeps it as the vector ``scale``)."""
        def __call__(self, channels):
            return hk.get_parameter("scale", (channels,), jnp.float32, init=hk.initializers.Constant(1.0))

    def block_operands(name, ch, cond_spec, heads, key_dim, value_dim, factor):
        """Inside a layer-stack body: one block's parameters as the step's kernels take them."""
        tok = jax.ShapeDtypeStruct((1, ch), jnp.float32)
        val = jax.ShapeDtypeStruct((1, heads * value_dim), jnp.float32)
        hid = jax.ShapeDtypeStruct((1, factor * ch), jnp.float32)
        wq, bq = hm.haiku_linear_get_params(tok, num_output=(heads, key_dim), use_bias=True, name=f"{name}q_projection")
        wk, _ = hm.haiku_linear_get_params(tok, num_output=(heads, key_dim), name=f"{name}k_projection")
        wv, _ = hm.haiku_linear_get_params(tok, num_output=(heads, value_dim), name=f"{name}v_projection")
        wg, _ = hm.haiku_linear_get_params(tok, num_output=heads * value_dim, initializer="zeros", bias_init=1.0, name=f"{name}gating_query")
        w_out, _ = hm.haiku_linear_get_params(val, num_output=ch, name=f"{name}transition2")
        w_glu, _ = hm.haiku_linear_get_params(tok, num_output=2 * factor * ch, initializer="relu", name=f"{name}ffw_transition1")
        w_trans, _ = hm.haiku_linear_get_params(hid, num_output=ch, name=f"{name}ffw_transition2")
        cond_w, cond_b, zero_w, zero_b = [], [], [], []
        for site in (name, f"{name}ffw_"):
            w_s, b_s = hm.haiku_linear_get_params(cond_spec, num_output=ch, use_bias=True, initializer="zeros", name=f"{site}single_cond_scale")
            w_b, _ = hm.haiku_linear_get_params(cond_spec, num_output=ch, initializer="zeros", name=f"{site}single_cond_bias")
            gain = _Gain(name=f"{site}single_cond_layer_norm")(int(w_s.shape[0]))
            cond_w.append(gain[:, None] * jnp.concatenate([w_s, w_b], axis=1).astype(jnp.float32))
            cond_b.append(b_s.astype(jnp.float32))
            w_z, b_z = hm.haiku_linear_get_params(cond_spec, num_output=ch, use_bias=True, initializer="zeros", bias_init=-2.0,
                                                  name=f"{site}adaptive_zero_cond")
            zero_w.append(w_z.astype(jnp.float32))
            zero_b.append(b_z.astype(jnp.float32))
        return {"qkvg": jnp.concatenate([jnp.reshape(p, (ch, -1)) for p in (wq, wk, wv, wg)], axis=1).astype(LOW),
                "bq": bq.astype(LOW), "out": w_out.astype(LOW), "glu": jnp.reshape(w_glu, (ch, 2, factor * ch)).astype(LOW),
                "trans": w_trans.astype(LOW), "cond_w": jnp.concatenate(cond_w, axis=1), "cond_b": jnp.stack(cond_b).astype(LOW),
                "zero_w": jnp.concatenate(zero_w, axis=1), "zero_b": jnp.stack(zero_b).astype(LOW)}

    def prepared(stacked, nb, heads, key_dim, value_dim):
        """The stacks' output [super-blocks, blocks per super-block, ...] as the step takes it: one array per block and operand, the
        conditioning projections of every block side by side."""
        flat = {key: jnp.reshape(value, (nb,) + tuple(value.shape[2:])) for key, value in stacked.items()}
        prep = {"blocks": nb, "heads": heads, "key_dim": key_dim, "value_dim": value_dim, "logits": None, "logits_list": None}
        # one array per block and operand: loop constants of the step, nothing sliced there
        for key in ("qkvg", "bq", "out", "glu", "trans", "cond_b", "zero_b"):
            prep[key] = [flat[key][b] for b in range(nb)]
        # [C, blocks * 4 ch] and [C, blocks * 2 ch]
        prep["cond_w"] = jnp.reshape(jnp.transpose(flat["cond_w"], (1, 0, 2)), (flat["cond_w"].shape[1], -1)).astype(LOW)
        prep["zero_w"] = jnp.reshape(jnp.transpose(flat["zero_w"], (1, 0, 2)), (flat["zero_w"].shape[1], -1)).astype(LOW)
        return prep

    # ``DIT_FLAT_RESLN`` = "<rows per program>,<warps>[,<from tokens>]", e.g. "1,1,128": a block's residual add and the adaptive LayerNorm
    # that follows it as one two-output kernel (the new activation in float32, the normed one in bfloat16), the samples folded into
    # the rows, the gate and the conditioning terms read at a run-time offset from the step's two products. Close to the XLA lines,
    # not bit for bit: the gate and the scale are made in float32, the moments are summed in three 256-channel parts.
    resln_cfg = [int(v) for v in str(xcfg.get("DIT_FLAT_RESLN", "") or "").split(",") if v.strip()]
    if resln_cfg and resln_cfg[0] <= 0:      # "0" turns it off, as the empty string does
        resln_cfg = []
    # ``DIT_FLAT_RESLN_MASKED=1``: also under a transition mask (OpenFold3 lineage). The transition's gated output is multiplied by
    # the tokens' 0 / 1 mask in the kernel before the add, as the stock lines do.
    resln_masked = str(xcfg.get("DIT_FLAT_RESLN_MASKED", "0") or "0").strip() == "1"

    def _resln_stock(x, o, terms, zero, zb, cb, idx, tm=None):
        ch = x.shape[-1]
        z = jax.lax.dynamic_slice_in_dim(zero, idx[0], ch, axis=-1)
        g = jax.nn.sigmoid(z + zb) * o
        if tm is not None:
            g = g * tm[..., None].astype(g.dtype)
        r = x + g
        tt = jax.lax.dynamic_slice_in_dim(terms, idx[1], 2 * ch, axis=-1)
        mean = jnp.mean(r, axis=-1, keepdims=True)
        n = (r - mean) * jax.lax.rsqrt(jnp.var(r, axis=-1, keepdims=True) + 1e-5)
        return r, (jax.nn.sigmoid(tt[..., :ch] + cb) * n + tt[..., ch:]).astype(LOW)

    def _resln_kernel(x, o, terms, zero, zb, cb, idx, tm=None):
        from jax.experimental import pallas as pl
        from jax.experimental.pallas import triton as plgpu
        bm, warps = resln_cfg[0], (resln_cfg[1] if len(resln_cfg) > 1 else 4)
        m, ch = x.shape
        mt = terms.shape[0]
        part = 256
        f32 = jnp.float32

        def kernel(x_ref, o_ref, t_ref, z_ref, zb_ref, cb_ref, i_ref, *rest):
            m_ref, r_ref, n_ref = rest if tm is not None else (None,) + rest
            zo, to = i_ref[0], i_ref[1]
            keep = None if m_ref is None else m_ref[...].astype(f32)[:, None]
            rs, total = [], jnp.zeros((bm,), f32)
            for j in range(ch // part):
                c = pl.ds(j * part, part)
                g = jax.nn.sigmoid(plgpu.load(z_ref.at[:, pl.ds(zo + j * part, part)]).astype(f32) + zb_ref[c].astype(f32)[None, :])
                go = g * o_ref[:, c].astype(f32)
                r = x_ref[:, c] + (go if keep is None else go * keep)
                r_ref[:, c] = r
                rs.append(r)
                total = total + jnp.sum(r, axis=1)
            mean = (total / ch)[:, None]
            rs = [r - mean for r in rs]
            sq = jnp.zeros((bm,), f32)
            for d in rs:
                sq = sq + jnp.sum(d * d, axis=1)
            inv = jax.lax.rsqrt(sq / ch + 1e-5)[:, None]
            for j, d in enumerate(rs):
                c = pl.ds(j * part, part)
                s = jax.nn.sigmoid(plgpu.load(t_ref.at[:, pl.ds(to + j * part, part)]).astype(f32) + cb_ref[c].astype(f32)[None, :])
                bias = plgpu.load(t_ref.at[:, pl.ds(to + ch + j * part, part)]).astype(f32)
                n_ref[:, c] = (s * (d * inv) + bias).astype(n_ref.dtype)

        rows = pl.BlockSpec((bm, ch), lambda p: (p, 0))
        per = mt // bm
        cond = lambda width: pl.BlockSpec((bm, width), lambda p: (p % per, 0))
        vec = pl.BlockSpec((ch,), lambda p: (0,))
        in_specs = [rows, rows, cond(terms.shape[1]), cond(zero.shape[1]), vec, vec, pl.BlockSpec((2,), lambda p: (0,))]
        args = [x, o, terms, zero, zb, cb, idx]
        if tm is not None:
            per_m = tm.shape[0] // bm
            in_specs.append(pl.BlockSpec((bm,), lambda p: (p % per_m,)))
            args.append(tm.astype(f32))
        return pl.pallas_call(
            kernel, name="af3x_dit_resln" + ("_masked" if tm is not None else ""), grid=(m // bm,),
            in_specs=in_specs,
            out_specs=[rows, rows], out_shape=[jax.ShapeDtypeStruct((m, ch), f32), jax.ShapeDtypeStruct((m, ch), LOW)],
            compiler_params=plgpu.CompilerParams(num_warps=warps, num_stages=1), interpret=interpret)(*args)

    def _resln_fits(m, mt, ch):
        return bool(resln_cfg) and ch % 256 == 0 and m % resln_cfg[0] == 0 and mt % resln_cfg[0] == 0

    @jax.custom_batching.custom_vmap
    def resln(x, o, terms, zero, zb, cb, idx):
        if _resln_fits(x.shape[0], terms.shape[0], x.shape[1]):
            traced["resln"] = traced.get("resln", 0) + 1
            return _resln_kernel(x, o, terms, zero, zb, cb, idx)
        traced["resln_aside"] = traced.get("resln_aside", 0) + 1
        return _resln_stock(x, o, terms, zero, zb, cb, idx)

    @resln.def_vmap
    def resln_vmap(axis_size, in_batched, x, o, terms, zero, zb, cb, idx):
        xb, ob, tb, zrb = in_batched[:4]
        n, ch = x.shape[-2], x.shape[-1]
        if any(in_batched[4:]) or not (xb and ob) or tb != zrb or not _resln_fits(axis_size * n, n, ch):
            traced["resln_aside"] = traced.get("resln_aside", 0) + 1
            axes = tuple(0 if b else None for b in in_batched)
            return jax.vmap(_resln_stock, in_axes=axes)(x, o, terms, zero, zb, cb, idx), (True, True)
        fold = lambda a: a.reshape((axis_size * n,) + a.shape[2:])
        traced["resln"] = traced.get("resln", 0) + 1
        r, xn = _resln_kernel(fold(x), fold(o), fold(terms) if tb else terms, fold(zero) if tb else zero, zb, cb, idx)
        return (r.reshape((axis_size, n, ch)), xn.reshape((axis_size, n, ch))), (True, True)

    @jax.custom_batching.custom_vmap
    def resln_m(x, o, terms, zero, zb, cb, idx, tm):
        if _resln_fits(x.shape[0], terms.shape[0], x.shape[1]) and tm.shape[0] % resln_cfg[0] == 0:
            traced["resln"] = traced.get("resln", 0) + 1
            return _resln_kernel(x, o, terms, zero, zb, cb, idx, tm)
        traced["resln_aside"] = traced.get("resln_aside", 0) + 1
        return _resln_stock(x, o, terms, zero, zb, cb, idx, tm)

    @resln_m.def_vmap
    def resln_m_vmap(axis_size, in_batched, x, o, terms, zero, zb, cb, idx, tm):
        xb, ob, tb, zrb = in_batched[:4]
        n, ch = x.shape[-2], x.shape[-1]
        if any(in_batched[4:]) or not (xb and ob) or tb != zrb or not _resln_fits(axis_size * n, n, ch) or tm.shape[0] % resln_cfg[0]:
            traced["resln_aside"] = traced.get("resln_aside", 0) + 1
            axes = tuple(0 if b else None for b in in_batched)
            return jax.vmap(_resln_stock, in_axes=axes)(x, o, terms, zero, zb, cb, idx, tm), (True, True)
        fold = lambda a: a.reshape((axis_size * n,) + a.shape[2:])
        traced["resln"] = traced.get("resln", 0) + 1
        r, xn = _resln_kernel(fold(x), fold(o), fold(terms) if tb else terms, fold(zero) if tb else zero, zb, cb, idx, tm)
        return (r.reshape((axis_size, n, ch)), xn.reshape((axis_size, n, ch))), (True, True)

    def flat_step(act, mask, single_cond, prep, name, trans_mask, logits_of):
        """The stack as straight-line code. ``logits_of(b)``: block ``b``'s pair logits [H, N, N]."""
        ch = act.shape[-1]
        nb = prep["blocks"]
        heads, key_dim, value_dim = prep["heads"], prep["key_dim"], prep["value_dim"]
        # hm.LayerNorm(use_fast_variance=False) of the conditioning without gain or offset, once for all sites (the gains are in cond_w)
        mean = jnp.mean(single_cond, axis=-1, keepdims=True)
        var = jnp.var(single_cond, axis=-1, keepdims=True)
        normed = ((single_cond - mean) * jax.lax.rsqrt(var + 1e-5)).astype(LOW)
        terms = jnp.dot(normed, prep["cond_w"])                                    # [N, blocks * 4 ch]: per block attention | transition, scale | bias
        terms_flat = terms
        terms = jnp.reshape(terms, terms.shape[:-1] + (nb, 2, 2 * ch))
        zero = jnp.dot(single_cond.astype(LOW), prep["zero_w"])                    # [N, blocks * 2 ch]: per block the two gates
        zero_flat = zero
        zero = jnp.reshape(zero, zero.shape[:-1] + (nb, 2, ch))
        o1, o2, o3 = heads * key_dim, 2 * heads * key_dim, 2 * heads * key_dim + heads * value_dim
        block_axis = terms.ndim - 3

        def of_block(x, b):
            """Block ``b``'s part of a per-step product. With a constant index every block's fused kernels would differ in one
            offset, and XLA compiles each: 24 kernels per site where one serves (first seed at 64 tokens on the RTX 5090: 48 s
            against 23 s without the lever). A run-time index makes them the same program; the values read are the same."""
            if not RUNTIME_BLOCK_INDEX:
                return jax.lax.index_in_dim(x, b, axis=block_axis, keepdims=False)
            return jax.lax.dynamic_index_in_dim(x, jax.lax.optimization_barrier(jnp.asarray(b, jnp.int32)), axis=block_axis, keepdims=False)

        def adaptive_ln(x, t, b, site):
            x = hm.LayerNorm(name=f"{name}layer_norm", use_fast_variance=False, create_scale=False, create_offset=False)(x)
            x = jax.nn.sigmoid(t[..., site, :ch] + prep["cond_b"][b][site]) * x + t[..., site, ch:]
            return x.astype(LOW)

        def gate(output, z, b, site):
            return jax.nn.sigmoid(z[..., site, :] + prep["zero_b"][b][site]) * output

        mask_ok = trans_mask is None or (resln_masked and trans_mask.ndim == 1 and trans_mask.shape[0] == act.shape[0])
        fused = (bool(resln_cfg) and mask_ok and act.dtype == jnp.float32
                 and int(act.shape[0]) >= (resln_cfg[2] if len(resln_cfg) > 2 else 0))

        def res_ln(x, o, b, site):
            """x + gate(o) of (b, site) and the adaptive LayerNorm of the site after it (the next block's first for site 1)."""
            nxt = 2 * b + site + 1
            idx = jnp.asarray([(2 * b + site) * ch, nxt * 2 * ch], jnp.int32)
            ops = (x, o.astype(LOW), terms_flat, zero_flat, prep["zero_b"][b][site], prep["cond_b"][nxt // 2][nxt % 2], idx)
            if site == 1 and trans_mask is not None:          # only the transition's update is masked
                return resln_m(*ops, trans_mask)
            return resln(*ops)

        xn_next = None
        for b in range(nb):
            # attention: dit_gemm's self_attention with this block's prepared operands
            t, z = of_block(terms, b), of_block(zero, b)
            xn = adaptive_ln(act, t, b, 0) if xn_next is None else xn_next
            y = product["qkvg"](xn, prep["qkvg"][b])
            q = jnp.reshape(y[:, :o1], (-1, heads, key_dim)) + prep["bq"][b]
            k = jnp.reshape(y[:, o1:o2], (-1, heads, key_dim))
            v = jnp.reshape(y[:, o2:o3], (-1, heads, value_dim))
            lg = logits_of(b)
            weighted = DA.attention_core(q, k, v, lg, mask, key_dim, site="diffusion")
            if weighted is None:
                weighted = DA.stock_core(q, k, v, lg, mask, key_dim, xn.dtype)
            weighted = jnp.asarray(weighted, dtype=xn.dtype)
            weighted = jnp.reshape(weighted, weighted.shape[:-2] + (-1,)) * jax.nn.sigmoid(y[:, o3:])
            if fused:
                act, xn = res_ln(act, product["out"](weighted, prep["out"][b]), b, 0)
            else:
                act = act + gate(product["out"](weighted, prep["out"][b]), z, b, 0)
                # transition: the SwiGLU on its tile, the output projection, the gate, OpenFold3's transition mask
                xn = adaptive_ln(act, t, b, 1)
            if fused and b + 1 < nb:
                act, xn_next = res_ln(act, product["trans"](glu(xn, prep["glu"][b]), prep["trans"][b]), b, 1)
            else:
                out = gate(product["trans"](glu(xn, prep["glu"][b]), prep["trans"][b]), z, b, 1)
                if trans_mask is not None:
                    out = out * trans_mask[..., None].astype(out.dtype)
                act = act + out
            traced["blocks"] += 1
        return act

    def widths(config):
        heads = config.attention.num_head
        ch = _CTX["channels"]
        key_dim = (config.attention.key_dim if config.attention.key_dim is not None else ch) // heads
        value_dim = (config.attention.value_dim if config.attention.value_dim is not None else ch) // heads
        return heads, key_dim, value_dim, config.num_intermediate_factor

    def plain_prepare(config, name, pair_cond, store=None):
        """Inside the transformer's ``__call__``, once per sample. The AlphaFold 3 layout (one LayerNorm of the pair conditioning, one
        logits projection per super-block): every block's operands, and its pair logits as an array of its own, made with the native
        step's lines. None where the lever steps aside (counted)."""
        ch = _CTX["channels"]
        if not ch:
            return None
        nsb = config.num_blocks // config.super_block_size
        sbs = config.super_block_size
        n = int(pair_cond.shape[0])
        if n > limit:
            traced["skipped_size"] += 1
            return None
        heads, key_dim, value_dim, factor = widths(config)
        # The step will hold the pair logits of every block. The fully unrolled step does so already; with the super-block loop kept
        # it holds a super-block's, and this lever must not be what fills the card.
        itemsize = jnp.dtype(store if store is not None else pair_cond.dtype).itemsize
        if not _step_fully_unrolled() and nsb * sbs * heads * n * n * itemsize > LOOP_LOGITS_BYTES:
            traced["skipped_loop"] = traced.get("skipped_loop", 0) + 1
            return None
        pair_spec = jax.ShapeDtypeStruct((1, int(pair_cond.shape[-1])), jnp.float32)

        def blk(c):
            return c, block_operands(name, ch, _CTX["cond_spec"], heads, key_dim, value_dim, factor)

        def sb(c):
            w_lg, _ = hm.haiku_linear_get_params(pair_spec, num_output=(sbs, heads), name="pair_logits_projection")
            c, ops = hk.experimental.layer_stack(sbs, with_per_layer_inputs=True)(blk)(c)
            return c, (ops, w_lg)

        # A layer stack draws from the Haiku RNG sequence; a private one keeps every later draw where it was.
        with hk.with_rng(jax.random.PRNGKey(0)):
            _, (stacked, w_lg) = hk.experimental.layer_stack(nsb, with_per_layer_inputs=True)(sb)(jnp.zeros((), jnp.float32))
        prep = prepared(stacked, nsb * sbs, heads, key_dim, value_dim)
        # the LayerNorm on an operand of its own: see token_logits_hoist.py
        pair_act = hm.LayerNorm(name="pair_input_layer_norm", use_fast_variance=False, create_offset=False)(
            jax.lax.optimization_barrier(pair_cond))
        logits = []
        for i in range(nsb):
            lg = jnp.einsum("...a, ahi->...hi", pair_act, w_lg[i].astype(pair_act.dtype))          # hm.Linear((sbs, heads))
            for j in range(sbs):
                block_logits = jnp.transpose(lg[..., j, :], (2, 0, 1))
                logits.append(block_logits if store is None else block_logits.astype(store))
        prep["logits_list"] = logits
        prep["layout"] = "plain"
        prep["tokens"] = n
        traced["precompute"] += 1
        return prep

    def plain_usable(prep, act, single_cond, pair_cond):
        return (prep is not None and prep.get("layout") == "plain" and act is not None and single_cond is not None and pair_cond is not None
                and prep["tokens"] == int(pair_cond.shape[0]) and SB._STATE["depth"] > 0 and act.ndim == 2 and act.dtype == jnp.float32
                and single_cond.dtype == jnp.float32)

    if gdm:
        from af3_faster.compat import is_of3
        Base = FH.HoistTransformer

        class FlatTransformer(Base):
            """google-deepmind tree: the kit's hoisted transformer. Its precompute call also prepares the blocks' operands and pair
            logits and hands them to the step next to whatever the classes below hoisted; its step is the loop above."""
            def __call__(self, act, mask, single_cond, pair_cond, mode="stock", pair_logits_pre=None):
                if not _STATE["installed"]:                 # uninstalled while something built on this class: the class it replaced
                    return super().__call__(act, mask, single_cond, pair_cond, mode=mode, pair_logits_pre=pair_logits_pre)
                gc = self.global_config
                name = self.name
                if mode == "precompute":
                    base = super().__call__(act, mask, single_cond, pair_cond, mode=mode, pair_logits_pre=pair_logits_pre)
                    if is_of3(gc) or foreign(gc, False) or pair_cond is None:
                        return base
                    prep = plain_prepare(self.config, name, pair_cond)
                    return base if prep is None else {"dit_flat": prep, "base": base}

                prep = None
                if isinstance(pair_logits_pre, dict) and "dit_flat" in pair_logits_pre:
                    prep, pair_logits_pre = pair_logits_pre["dit_flat"], pair_logits_pre["base"]
                if not (mode == "step" and plain_usable(prep, act, single_cond, pair_cond)):
                    return super().__call__(act, mask, single_cond, pair_cond, mode=mode, pair_logits_pre=pair_logits_pre)
                traced["step"] += 1
                return flat_step(act, mask, single_cond, prep, name, None, prep["logits_list"].__getitem__)

        FlatTransformer.__name__ = FlatTransformer.__qualname__ = "HoistTransformer"
    else:
        Base = DT.Transformer

        class FlatTransformer(Base):
            """ColabFold tree: the kit's HOIST_LOGITS transformer; its precompute call also prepares the blocks' operands, and its step
            is the loop above where this lever serves the model."""
            def __call__(self, act, mask, single_cond, pair_cond, extra_pair_bias=None):
                gc = self.global_config
                name = self.name
                nsb = self.config.num_blocks // self.config.super_block_size
                sbs = self.config.super_block_size
                mine = (_STATE["installed"] and compat.model_name(gc) in NATIVE_MODELS and compat.per_block_pair_ln(gc) and not foreign(gc, False)
                        and pair_cond is not None and extra_pair_bias is None)
                plain = (_STATE["installed"] and compat.model_name(gc) in PLAIN_MODELS and not compat.per_block_pair_ln(gc)
                         and not foreign(gc, False) and pair_cond is not None and extra_pair_bias is None)
                if HL._STASH.get("pre") and _PRE.get("plain"):
                    # this lever's own precompute call (below): the kit makes none for this layout, so nothing is passed on
                    _PREP.pop("prep", None)
                    if plain:
                        _PREP["prep"] = plain_prepare(self.config, name, pair_cond, store=HL._store_dtype())
                    return None
                if HL._STASH.get("pre"):
                    logits = super().__call__(act, mask, single_cond, pair_cond, extra_pair_bias=extra_pair_bias)
                    _PREP.pop("prep", None)
                    ch = _CTX["channels"]
                    if not (mine and ch):
                        return logits
                    n = int(pair_cond.shape[0])
                    if n > limit:
                        traced["skipped_size"] += 1
                        return logits
                    if (nsb * sbs - 1) * int(logits.shape[-3]) * n * n * logits.dtype.itemsize >= 2**32:
                        # Byte offsets into the stash reach 2^32 (24 blocks x 16 heads of float32: from 1709 tokens). A kernel that copies
                        # several blocks out at constant offsets of that size is the one ptxas 12.8-13.0 miscompiles; the kit's step, which
                        # takes four blocks per kernel at a run-time index, is the measured path there, and the step-invariant work this
                        # lever removes is below 1 % of a seed at such sizes anyway.
                        traced["skipped_offset"] = traced.get("skipped_offset", 0) + 1
                        return logits
                    heads, key_dim, value_dim, factor = widths(self.config)

                    def blk(c, _i):
                        return c, block_operands(name, ch, _CTX["cond_spec"], heads, key_dim, value_dim, factor)

                    def sb(c, _i):
                        return DT._stack(sbs, blk, self.config.block_remat, with_per_layer_inputs=True, name=HL.LS)(c, jnp.arange(sbs, dtype=jnp.int32))

                    # the stacks draw from the Haiku RNG sequence: a private one keeps every later draw where it was
                    with hk.with_rng(jax.random.PRNGKey(0)):
                        _, stacked = DT._stack(nsb, sb, False, with_per_layer_inputs=True, name=HL.LS)(jnp.zeros((), jnp.float32),
                                                                                                    jnp.arange(nsb, dtype=jnp.int32))
                    nb = nsb * sbs
                    prep = prepared(stacked, nb, heads, key_dim, value_dim)
                    prep["logits"] = logits
                    if 2 * logits.size * logits.dtype.itemsize <= logits_bytes:
                        # Each block's logits as an array of its own. The index stays a run-time value: with constant indices XLA copies
                        # all blocks out of the stash in one kernel with constant byte offsets, which ptxas 12.8-13.0 miscompiles once an
                        # offset reaches 2^32 (see levers/hoist_logits.py).
                        stash = jnp.reshape(logits, (nb,) + tuple(logits.shape[2:]))
                        prep["logits_list"] = [jax.lax.dynamic_index_in_dim(stash, jax.lax.optimization_barrier(jnp.asarray(b, jnp.int32)), keepdims=False)
                                               for b in range(nb)]
                    else:
                        traced["logits_from_stash"] += 1
                    _PREP["prep"] = prep
                    traced["precompute"] += 1
                    return logits

                prep = _PREP.get("prep")
                if plain:
                    if not plain_usable(prep, act, single_cond, pair_cond):
                        return super().__call__(act, mask, single_cond, pair_cond, extra_pair_bias=extra_pair_bias)
                    trans_mask = DT._trans_mask(gc, mask) if hasattr(DT, "_trans_mask") else None
                    traced["step"] += 1
                    return flat_step(act, mask, single_cond, prep, name, trans_mask, prep["logits_list"].__getitem__)
                pre = HL._STASH.get("token")
                usable = (mine and prep is not None and pre is not None and prep["logits"] is pre and act is not None and single_cond is not None
                          and SB._STATE["depth"] > 0 and act.ndim == 2 and act.dtype == jnp.float32 and single_cond.dtype == jnp.float32)
                if not usable:
                    return super().__call__(act, mask, single_cond, pair_cond, extra_pair_bias=extra_pair_bias)
                if prep["logits_list"] is not None:
                    logits_of = prep["logits_list"].__getitem__
                else:
                    stash = jnp.reshape(pre, (prep["blocks"],) + tuple(pre.shape[2:]))

                    def logits_of(b):
                        return jax.lax.dynamic_index_in_dim(stash, jax.lax.optimization_barrier(jnp.asarray(b, jnp.int32)), keepdims=False)

                trans_mask = DT._trans_mask(gc, mask) if hasattr(DT, "_trans_mask") else None
                traced["step"] += 1
                return flat_step(act, mask, single_cond, prep, name, trans_mask, logits_of)

        FlatTransformer.__name__ = Base.__name__
        FlatTransformer.__qualname__ = Base.__qualname__
        FlatTransformer.__module__ = Base.__module__

        kit_precompute = HL._precompute

        def precompute(head, pair_cond, atom_cond):
            """The kit's per-sample precompute, then this lever's for the AlphaFold 3 layout: the kit hoists the token transformer's pair
            logits only where each block has its own pair LayerNorm, so for this layout the transformer is not called at all."""
            _PREP.pop("prep", None)
            kit_precompute(head, pair_cond, atom_cond)
            gc = head.global_config
            if not (_STATE["installed"] and pair_cond is not None and compat.model_name(gc) in PLAIN_MODELS
                    and not compat.per_block_pair_ln(gc)):
                return
            from alphafold3.model.components import utils as U
            dtype = U.compute_dtype(gc, sampler=True) if hasattr(U, "compute_dtype") else pair_cond.dtype
            HL._STASH["pre"] = True
            _PRE["plain"] = True
            try:
                DT.Transformer(head.config.transformer, gc)(None, None, None, jnp.asarray(pair_cond, dtype=dtype))
            finally:
                HL._STASH.pop("pre", None)
                _PRE.pop("plain", None)

        precompute.__wrapped__ = kit_precompute
        HL._precompute = precompute
        _STATE["precompute"] = (HL, kit_precompute, precompute)

    class FlatDiffusionHead(Head):
        """Tells the transformer the width of the token stream and of the conditioning (it prepares the operands before it sees either)."""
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

    FlatDiffusionHead.__name__ = Head.__name__
    FlatDiffusionHead.__qualname__ = Head.__qualname__
    FlatDiffusionHead.__module__ = Head.__module__
    try:
        FlatDiffusionHead.__call__.__signature__ = inspect.signature(Head.__call__)       # callers read the native signature off the class
    except (TypeError, ValueError):
        pass

    owner, attr = (FH, "HoistTransformer") if gdm else (DT, "Transformer")
    _STATE["stock"] = (owner, attr, Base, DH, Head, (FlatTransformer, FlatDiffusionHead))
    _STATE["seam"] = "diffusion_hoist" if gdm else "hoist_logits"
    setattr(owner, attr, FlatTransformer)
    DH.DiffusionHead = FlatDiffusionHead
    _STATE["installed"] = True
    return True


def uninstall() -> None:
    if not _STATE["installed"]:
        return
    owner, attr, Base, DH, Head, mine = _STATE["stock"]
    # only what is still this lever's: something installed after it keeps its own wrapper (which then passes through ours, inert)
    if getattr(owner, attr) is mine[0]:
        setattr(owner, attr, Base)
    if DH.DiffusionHead is mine[1]:
        DH.DiffusionHead = Head
    hooked = _STATE.pop("precompute", None)
    if hooked is not None and hooked[0]._precompute is hooked[2]:
        hooked[0]._precompute = hooked[1]
    _PREP.clear()
    _PRE.clear()
    _STATE["installed"] = False


def report() -> dict:
    return {"installed": _STATE["installed"], "seam": _STATE["seam"], "max_tokens": _STATE["max_tokens"], **_STATE["traced"],
            "skipped": _STATE["skipped"]}
