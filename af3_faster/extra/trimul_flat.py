"""TRIMUL_FLAT: the fused triangle multiplication's prologue and epilogue (the ``fpf_trimul`` row) for pair sizes their tiles do
not divide.

The kit's two kernels give each program ``t`` pixels of one pair row, or of one pair column for the incoming update (grid
``(N, N // t)``), so ``t`` has to divide the pair size. At any other size the kit's block zero-pads the activation to the next tile
multiple for the call and slices the result back: a copy in, a copy out, the kernels and the contraction at the padded size, and the
residual added by a separate pass, because the padded call cannot take pairfuse's residual request (RTX 4090, 1068 tokens in a
1072-token bucket, 32-wide tiles: 24.1 s per seed against 22.9 s in the 1088-token bucket).

These are the same kernel bodies over the pair tensor viewed as [N x N, C] pixels and the planes viewed as [C, N x N]: a program
takes ``t`` consecutive entries of the flat plane index, across row boundaries, and only the last program of the grid is short (its
loads and stores are masked). For the incoming update the pixels are read transposed, by index, where the kit's kernel reads them
with a stride. Where ``t`` divides ``N`` a program holds the pixels the kit's program holds and computes the same lines on them.
The contraction between the two kernels is XLA's, on planes of the size itself (the padded call contracts planes with zero rows
and columns appended: the same sums, and at some sizes another order of them in the library's product, a difference at the last
bit of some bfloat16 entries).

Used by ``af3_faster.extra.pairfuse`` at the pair sizes the row's tiles do not divide (setting ``PAIR_RAGGED``); every other size
keeps the kit's kernels.
"""
from __future__ import annotations

import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import triton as plgpu

from af3_faster.extra import triattn_flat as TF

F32, BF16 = jnp.float32, jnp.bfloat16
_A = slice(None)


def _cols(ref, g0, t, valid, dense):
    """``ref[:, g0 : g0 + t]`` of a channel-major plane [C, N x N] and the mask of its entries that exist. ``dense`` (the CPU tests):
    all-array indices, see ``triattn_flat._at``; the entries past the end point at entry 0 there (interpret mode reads a masked
    entry and writes it back)."""
    if dense:
        cols = jnp.where(valid, g0 + jnp.arange(t), 0)
        return ref.at[jnp.arange(ref.shape[0])[:, None], cols[None, :]], jnp.broadcast_to(valid[None, :], (ref.shape[0], t))
    return ref.at[_A, pl.ds(g0, t)], valid[None, :]


def _prologue_kernel(x_ref, m_ref, s_ref, o_ref, wpa_ref, wga_ref, wpb_ref, wgb_ref, a_ref, b_ref, *, K, n, t, transposed, dense):
    g0, valid, rows = TF._tile(n, t, transposed)                 # g: the planes' flat index; rows: the pixel each entry is computed from
    x = TF._rows(x_ref, rows, valid, dense).astype(F32)
    xn = K._ln(x, s_ref[...], o_ref[...]).astype(BF16)           # the kit's _k1_kernel from here
    m = plgpu.load(m_ref.at[rows], mask=valid, other=0.0).astype(F32)[:, None]
    a = K._dot(xn, wpa_ref[...]) * jax.nn.sigmoid(K._dot(xn, wga_ref[...])) * m
    at, live = _cols(a_ref, g0, t, valid, dense)
    plgpu.store(at, a.T.astype(a_ref.dtype), mask=live)
    b = K._dot(xn, wpb_ref[...]) * jax.nn.sigmoid(K._dot(xn, wgb_ref[...])) * m
    at, live = _cols(b_ref, g0, t, valid, dense)
    plgpu.store(at, b.T.astype(b_ref.dtype), mask=live)


def prologue(K, act, mask, ln_scale, ln_offset, wpa, wga, wpb, wgb, *, transpose_out, t=64, num_warps=4, num_stages=2, interpret=False):
    """The kit's ``prologue`` (``K`` = its module) at any pair size: act [N, N, C], mask [N, N] -> planes A, B [C, N, N];
    ``transpose_out`` False: A[c, i, j] = a(pixel i, j); True: A[c, j, i] = a(pixel i, j)."""
    N, _, C = act.shape
    G = N * N
    sd = jax.ShapeDtypeStruct
    a, b = pl.pallas_call(
        functools.partial(_prologue_kernel, K=K, n=N, t=t, transposed=bool(transpose_out), dense=bool(interpret)), grid=(pl.cdiv(G, t),),
        in_specs=[TF._full(G, C), TF._full(G), TF._full(C), TF._full(C), TF._full(C, C), TF._full(C, C), TF._full(C, C), TF._full(C, C)],
        out_specs=[TF._full(C, G), TF._full(C, G)], out_shape=[sd((C, G), act.dtype), sd((C, G), act.dtype)],
        name="af3x_trimul_prologue_flat", **TF._run(K, num_warps, num_stages, interpret),
    )(act.reshape(G, C), mask.reshape(G), ln_scale, ln_offset, wpa, wga, wpb, wgb)
    return a.reshape(C, N, N), b.reshape(C, N, N)


def _epilogue_kernel(t_ref, x_ref, si_ref, oi_ref, sc_ref, oc_ref, wo_ref, wg_ref, out_ref, *, K, n, t, residual, dense):
    g0, valid, seq = TF._tile(n, t, False)
    at, live = _cols(t_ref, g0, t, valid, dense)
    tt = plgpu.load(at, mask=live, other=0.0).astype(F32).T      # the kit's _k2_kernel from here
    y = K._ln(tt, sc_ref[...], oc_ref[...]).astype(BF16)
    z = K._dot(y, wo_ref[...])
    x = TF._rows(x_ref, seq, valid, dense)
    xn = K._ln(x.astype(F32), si_ref[...], oi_ref[...]).astype(BF16)
    g = jax.nn.sigmoid(K._dot(xn, wg_ref[...]))
    d = (z * g).astype(out_ref.dtype)
    if residual:                                                 # pairstream's _tail on the module input: act + delta, rounded once
        d = (x.astype(F32) + d.astype(F32)).astype(out_ref.dtype)
    TF._put(out_ref, seq, d, valid, dense)


def epilogue(K, tri, act, ln_in_scale, ln_in_offset, ln_c_scale, ln_c_offset, w_out, w_gate, *, residual=False, t=64, num_warps=4,
             num_stages=2, interpret=False):
    """The kit's ``epilogue`` at any pair size: tri [C, N, N] the contraction, act [N, N, C] the module input -> the module's output
    [N, N, C] (``residual``: act + output, the output rounded to the activation dtype first and the sum rounded once)."""
    N, _, C = act.shape
    G = N * N
    out = pl.pallas_call(
        functools.partial(_epilogue_kernel, K=K, n=N, t=t, residual=bool(residual), dense=bool(interpret)), grid=(pl.cdiv(G, t),),
        in_specs=[TF._full(C, G), TF._full(G, C), TF._full(C), TF._full(C), TF._full(C), TF._full(C), TF._full(C, C), TF._full(C, C)],
        out_specs=TF._full(G, C), out_shape=jax.ShapeDtypeStruct((G, C), act.dtype),
        name="af3x_trimul_epilogue_res_flat" if residual else "af3x_trimul_epilogue_flat", **TF._run(K, num_warps, num_stages, interpret),
    )(tri.reshape(C, G), act.reshape(G, C), ln_in_scale, ln_in_offset, ln_c_scale, ln_c_offset, w_out, w_gate)
    return out.reshape(N, N, C)


def triangle_multiplication_fused(K, act, mask, p, *, equation, cfg=None, residual=False, interpret=False):
    """``K.triangle_multiplication_fused`` line for line with the two kernels above and XLA's contraction (``ein`` "xla"; the Pallas
    contraction needs its own tiles to divide the size). ``residual``: act + the module output."""
    cfg = {**K.DEFAULT_CFG, **(cfg or {})}
    assert equation in ("ikc,jkc->ijc", "kjc,kic->ijc"), equation
    incoming = equation == "kjc,kic->ijc"
    dt = act.dtype
    wpa, wga, wpb, wgb = [w.astype(dt) for w in K.split_glu_weights(p["w_proj"], p["w_gate"])]
    A, B = prologue(K, act, mask.astype(dt), p["ln_in_scale"].astype(F32), p["ln_in_offset"].astype(F32), wpa, wga, wpb, wgb,
                    transpose_out=incoming, t=cfg["t1"], num_warps=cfg["w1"], num_stages=cfg["s1"], interpret=interpret)
    P, Q = (B, A) if incoming else (A, B)
    if cfg.get("f32_tri"):
        tri = jnp.einsum("cik,cjk->cij", P, Q, preferred_element_type=F32)
    else:
        tri = jnp.einsum("cik,cjk->cij", P, Q)
    return epilogue(K, tri, act, p["ln_in_scale"].astype(F32), p["ln_in_offset"].astype(F32), p["ln_c_scale"].astype(F32),
                    p["ln_c_offset"].astype(F32), p["w_out"].astype(dt), p["w_gl"].astype(dt), residual=residual, t=cfg["t2"],
                    num_warps=cfg["w2"], num_stages=cfg["s2"], interpret=interpret)
