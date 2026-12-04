"""Atom cross-attention that reads its key window in place (the kernel behind ATOM_KEYS mode ``window``).

The 128 keys of a query subset are a run of consecutive atoms of the flat atom list (AlphaFold 3 centres the window on the subset and
shifts it into the real atoms; ``features.AtomCrossAtt.compute_features``). With the keys projected per atom (ATOM_KEYS ``proj``), the
window of subset ``s`` is rows ``start[s] .. start[s] + 127`` of the per-atom k and v. ``proj`` still copies those rows into
[subsets, 128, H, D] arrays, k and v, for every block and step: at 512 tokens 126 MB written and read back per block (RTX 5090: 68 us
of a 390 us atom block, more than the attention itself).

Here the kernel takes the per-atom array and loads the 128 rows itself. Same program as the kit's ATOM_ATTN ``hgrid`` kernel
(``levers/af3_jax_atom_attn_pallas._atom_kernel_h``: one program per (subset, head), f32 logits, plain softmax over the window, P.V in
f32) apart from how k and v arrive. What a key slot holds follows the model's gather info exactly (``window_plan``):

* a slot with an atom: the row ``start + slot``;
* a slot without an atom that the gather still points somewhere (an input with fewer atoms than a window: AlphaFold 3 matches an empty
  key slot with the last empty slot of the flat list): that row, as the gather reads it. Such slots can come before the atoms, so a
  start can be negative; rows outside the list are never read;
* a slot the gather masks: zero.

Operands: q [S, Q, H, D]; kv [S * Q, 2 H, D] per atom, heads 0..H-1 = k, H..2H-1 = v (one GEMM output, read twice, no slicing);
mask_q [S, Q], mask_k [S, K] (f32); plan = (start [S] int32, pad [S, K] f32, pad_row [S] int32); pair_logits [S, H, Q, K]. A leading
sample axis arrives through vmap on q and kv.
"""
from __future__ import annotations

import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import triton as plgpu

from af3_faster._core.kernels.pallas.rowshared_flash_pallas import _load

F32, BF16 = jnp.float32, jnp.bfloat16
_CP = getattr(plgpu, "CompilerParams", None) or getattr(plgpu, "TritonCompilerParams")
DEFAULT_CFG = dict(qk_prec="f32", skip=True, num_warps=2, num_stages=2)


def _kernel(mq_ref, mk_ref, ps_ref, st_ref, pr_ref, q_ref, k_ref, v_ref, b_ref, o_ref, *, scale, qk_prec, skip, n_keys, interpret):
    """One program per (subset, head [, sample]): q [Q, D]; k_ref / v_ref the head's per-atom rows [A, D]; bias [Q, K]."""
    mq = mq_ref[...]

    def window(ref, live, pad):
        dim = ref.shape[-1]
        if interpret:                                                    # the interpreter clamps a slice into range: index the rows instead
            rows = jnp.clip(st_ref[...] + jnp.arange(n_keys, dtype=jnp.int32), 0, ref.shape[0] - 1)
            x = jnp.where(live, jnp.take(ref[...], rows, axis=0), 0.0).astype(ref.dtype)
            row = jnp.take(ref[...], pr_ref[...][None], axis=0)
        else:
            x = _load(ref, (pl.dslice(st_ref[...], n_keys), slice(None)), mask=live, other=0.0)     # rows without an atom are not read
            row = _load(ref, (pl.dslice(pr_ref[...], 1), slice(None)))
        return jnp.where(pad, jnp.broadcast_to(row, (n_keys, dim)), x)

    def compute():
        mk = mk_ref[...]
        mb = 1e9 * (mq - 1.0)[:, None] * (mk - 1.0)[None, :]
        dim = k_ref.shape[-1]
        live_key = jnp.broadcast_to((mk > 0.0)[:, None], (n_keys, dim))
        pad_key = jnp.broadcast_to((ps_ref[...] > 0.0)[:, None], (n_keys, dim))
        qh = q_ref[...]
        kh = window(k_ref, live_key, pad_key)
        vh = window(v_ref, live_key, pad_key)
        if qk_prec == "bf16":
            sc = jnp.dot((qh.astype(F32) * scale).astype(BF16), kh.astype(BF16).T, preferred_element_type=F32)
        elif qk_prec == "f32hi":
            sc = jnp.dot(qh.astype(F32) * scale, kh.astype(F32).T, preferred_element_type=F32, precision=jax.lax.Precision.HIGHEST)
        else:
            sc = jnp.dot(qh.astype(F32) * scale, kh.astype(F32).T, preferred_element_type=F32)
        sc = sc + mb + b_ref[...].astype(F32)
        m = jnp.max(sc, axis=1)
        p = jnp.exp(sc - m[:, None])
        l = jnp.sum(p, axis=1)
        w = (p / l[:, None]).astype(vh.dtype)
        o_ref[...] = jnp.dot(w, vh, preferred_element_type=F32).astype(o_ref.dtype)

    if skip:
        live = jnp.max(mq) > 0.0
        pl.when(live)(compute)

        @pl.when(jnp.logical_not(live))
        def _():
            o_ref[...] = jnp.zeros(o_ref.shape, o_ref.dtype)
    else:
        compute()


def eligible(q_shape, kv_shape, n_keys: int) -> str:
    """'' when the kernel serves q [S, Q, H, D] with kv [S * Q, 2 H, D] and windows of ``n_keys``, else the reason."""
    if len(q_shape) != 4 or len(kv_shape) != 3:
        return f"rank(q{len(q_shape)},kv{len(kv_shape)})"
    S, Q, H, D = q_shape
    if tuple(kv_shape) != (S * Q, 2 * H, D):
        return f"kv{tuple(kv_shape)}"
    if n_keys > S * Q:
        return f"window{n_keys}>atoms{S * Q}"
    return ""


def atom_attn_window(q, kv, mask_q, mask_k, plan, pair_logits, *, scale=None, qk_prec=None, skip=None, num_warps=None, num_stages=None,
                     interpret=False):
    """-> [S, Q, H * D] in q's dtype: the kit's atom attention with the keys of each subset read from kv as ``plan`` says
    (``window_plan``'s start, pad and pad_row)."""
    cfg = dict(DEFAULT_CFG)
    cfg.update({k_: v_ for k_, v_ in dict(qk_prec=qk_prec, skip=skip, num_warps=num_warps, num_stages=num_stages).items() if v_ is not None})
    start, pad, pad_row = plan
    S, nq, nh, d = q.shape
    nk = mask_k.shape[-1]
    A = kv.shape[0]
    scale = float(d) ** -0.5 if scale is None else float(scale)
    kern = functools.partial(_kernel, scale=scale, qk_prec=cfg["qk_prec"], skip=bool(cfg["skip"]), n_keys=nk, interpret=bool(interpret))
    kw = dict(interpret=True) if interpret else dict(compiler_params=_CP(num_warps=int(cfg["num_warps"]), num_stages=int(cfg["num_stages"])))
    per_subset = pl.BlockSpec((None,), lambda s, h: (s,))
    per_key = pl.BlockSpec((None, nk), lambda s, h: (s, 0))
    out = pl.pallas_call(
        kern, out_shape=jax.ShapeDtypeStruct((S, nq, nh, d), q.dtype), grid=(S, nh),
        in_specs=[pl.BlockSpec((None, nq), lambda s, h: (s, 0)), per_key, per_key, per_subset, per_subset,
                  pl.BlockSpec((None, nq, None, d), lambda s, h: (s, 0, h, 0)),
                  pl.BlockSpec((A, None, d), lambda s, h: (0, h, 0)),
                  pl.BlockSpec((A, None, d), lambda s, h: (0, h + nh, 0)),
                  pl.BlockSpec((None, None, nq, nk), lambda s, h: (s, h, 0, 0))],
        out_specs=pl.BlockSpec((None, nq, None, d), lambda s, h: (s, 0, h, 0)),
        name=f"af3x_atom_attn_window_q{nq}k{nk}h{nh}d{d}", **kw,
    )(mask_q.astype(F32), mask_k.astype(F32), pad.astype(F32), start.astype(jnp.int32), pad_row.astype(jnp.int32), q, kv, kv, pair_logits)
    return jnp.reshape(out, (S, nq, nh * d))


def window_plan(gather_idxs, gather_mask, keys_mask, atoms: int):
    """What the kernel reads for each key slot, from the model's ``queries_to_keys`` gather info and its key mask [S, K]:

      start [S] int32      slot ``j`` of a window holds flat atom ``start + j`` wherever it holds an atom (``keys_mask > 0``)
      pad [S, K] f32       1 where a slot holds no atom but the gather points at a row anyway (unmasked): the stock gather reads that row
      pad_row [S] int32    that row, the same for the whole list (0 when there is no such slot)
      ok                   scalar bool: the atoms of every window are consecutive rows inside the list, and the slots of ``pad`` all
                           point at one row. That is what the kernel can reproduce; the lever turns ``ok == False`` into NaN logits,
                           never into a silently different window."""
    idx = jnp.asarray(gather_idxs).astype(jnp.int32)
    msk = jnp.asarray(gather_mask).astype(bool)
    live = jnp.asarray(keys_mask) > 0
    n_keys = idx.shape[-1]
    first = jnp.argmax(live, axis=-1)
    at_first = jnp.take_along_axis(idx, first[..., None], axis=-1)[..., 0]
    start = jnp.where(jnp.any(live, axis=-1), at_first - first.astype(jnp.int32), 0)
    at = start[..., None] + jnp.arange(n_keys, dtype=jnp.int32)
    pad = msk & ~live
    row = jnp.max(jnp.where(pad, idx, 0))
    ok = jnp.all(~live | (msk & (idx == at) & (at >= 0) & (at < atoms)))
    ok = ok & jnp.all(~pad | (idx == row)) & (row >= 0) & (row < atoms)
    return start, pad.astype(F32), jnp.full(start.shape, row, jnp.int32), ok
