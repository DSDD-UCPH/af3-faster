"""Row-shared triangle-attention forward that reads/writes the module layout [B, S, H, D] directly.

af3-faster's TRIATT_XLA serves triangle attention with the ``rowshared`` row (kopt_rowattn), whose kernel
takes [B, H, S, D]; the serve layer therefore swapaxes q, k, v in and o out -- four full pair-sized
transposes per attention call. Here the SAME kernel body (``rowshared_flash_pallas._fwd_kernel``) is
launched with BlockSpecs that pick [R, bq, D] / [R, Sk, D] tiles straight out of [B, S, H, D] (head axis
squeezed), so the per-row arithmetic is unchanged and only the addressing differs.
"""
from __future__ import annotations

import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl

from af3_faster._core.kernels.pallas import rowshared_flash_pallas as RS


def _call(q, k, v, bias, kmask, *, sm_scale, bq, bk, num_warps, num_stages, rows, order, group_rows, interpret=False):
    B, Sq, H, D = q.shape
    Sk = k.shape[1]
    R = int(rows)
    nrb = -(-B // R)
    nq = pl.cdiv(Sq, bq)
    if order == "legacy":
        gb, ngroups = nrb, 1
        grid = (nq, H, nrb)
        rowmap = lambda i, h, b: (b, h, i)
    else:
        gb = max(1, min(nrb, int(group_rows) // R))
        ngroups = -(-nrb // gb)
        grid = (gb, nq, H * ngroups)
        rowmap = lambda r0, i, hg: (jnp.minimum((hg % ngroups) * gb + r0, nrb - 1), hg // ngroups, i)

    def spec_q(*g):
        rb, h, i = rowmap(*g)
        return (rb, i, h, 0)

    def spec_kv(*g):
        rb, h, i = rowmap(*g)
        return (rb, 0, h, 0)

    def spec_bias(*g):
        rb, h, i = rowmap(*g)
        return (h, i, 0)

    def spec_mask(*g):
        rb, h, i = rowmap(*g)
        return (rb, 0)

    def spec_lse(*g):
        rb, h, i = rowmap(*g)
        return (rb, h, i)

    kern = functools.partial(RS._fwd_kernel, sm_scale=sm_scale, bq=bq, bk=bk, sq=Sq, sk=Sk, rows=R, nb=B, nrb=nrb,
                             order=order, gb=gb, ngroups=ngroups, f32p="ieee")
    kw = dict(interpret=True) if interpret else dict(compiler_params=RS._CP(num_warps=num_warps, num_stages=num_stages))     # interpret: CPU tests
    o, _ = pl.pallas_call(
        kern, grid=grid,
        in_specs=[pl.BlockSpec((R, bq, None, D), spec_q),
                  pl.BlockSpec((R, Sk, None, D), spec_kv),
                  pl.BlockSpec((R, Sk, None, D), spec_kv),
                  pl.BlockSpec((None, bq, Sk), spec_bias),
                  pl.BlockSpec((R, Sk), spec_mask)],
        out_specs=[pl.BlockSpec((R, bq, None, D), spec_q),
                   pl.BlockSpec((R, None, bq), spec_lse)],
        out_shape=[jax.ShapeDtypeStruct((B, Sq, H, D), q.dtype), jax.ShapeDtypeStruct((B, H, Sq), jnp.float32)],
        name=f"af3x_rowattn_bshd_r{R}_{order}",
        **kw,
    )(q, k, v, bias, kmask)
    return o


def rowshared_attention_bshd(q, k, v, bias, kmask, sm_scale=None, *, bq=64, bk=64, num_warps=4, num_stages=2,
                             rows=2, order="grouped", group_rows=32, keep_bias_dtype=False, interpret=False):
    """q, k, v [B, S, H, D] bf16; bias [H, S, S] shared over B; kmask [B, S] bool -> o [B, S, H, D].

    The bias is rounded to q's dtype unless ``keep_bias_dtype`` (the diffusion attention's float32 pair logits: the kernel reads the tile
    as it is and adds it to the float32 logits)."""
    B, S, H, D = q.shape
    if D < 16:
        raise RS.RowAttnRefusal("head_dim_lt_16", f"D={D}")
    if bias.ndim == 4:
        bias = bias.reshape(bias.shape[-3:])
    scale = D ** -0.5 if sm_scale is None else sm_scale
    chunk = RS.check_index_space(B, H, S, S, D)
    kw = dict(sm_scale=scale, bq=bq, bk=bk, num_warps=num_warps, num_stages=num_stages, rows=rows, order=order,
              group_rows=group_rows, interpret=interpret)
    bias = bias if keep_bias_dtype else bias.astype(q.dtype)
    if chunk >= B:
        return _call(q, k, v, bias, kmask, **kw)
    chunk = max(rows, (chunk // rows) * rows)
    return jnp.concatenate([_call(q[s:s + chunk], k[s:s + chunk], v[s:s + chunk], bias, kmask[s:s + chunk], **kw)
                            for s in range(0, B, chunk)], axis=0)
