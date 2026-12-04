"""TRIATTN_FLAT: the fused triangle-attention block's prologue and epilogue for pair sizes their tiles do not divide.

The kit's two kernels give each program ``t`` pixels of one pair row (grid ``(N, N // t)``), so ``t`` has to divide the pair size:
with the 64-wide tiles of the tile tables that is every multiple of 64. At any other size the fused block stepped aside to the stock
module, and a table row with 32-wide tiles serves such a size at 4.6-4.9 % of a seed (RTX 5090, 384 and 576 tokens).

These are the same kernel bodies over the pair tensor viewed as [N x N, C] pixels: a program takes ``t`` consecutive pixels of the
flat index, across row boundaries, and only the last program of the grid is short (its loads and stores are masked). It is the
tiling of the kit's triangle-multiplication row (``_core/kernels/pallas/cd_trimul``). For the ending-node attention the pixels are
read and written transposed, by index, where the kit's kernels read them with a stride. Where ``t`` divides ``N`` a program holds
the pixels the kit's program holds and computes the same lines on them.

Used by ``af3_faster.extra.pairfuse`` at the pair sizes the tiles do not divide (setting ``PAIR_RAGGED``); every other size keeps
the kit's kernels.
"""
from __future__ import annotations

import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import triton as plgpu

F32, BF16 = jnp.float32, jnp.bfloat16
_A = slice(None)


def _full(*shape):
    return pl.BlockSpec(tuple(shape), lambda g: (0,) * len(shape))


def _tile(n: int, t: int, transposed: bool):
    """The ``t`` pixels of this program in the attention's [batch row, sequence] order (flat index g = b * N + s), which of them exist,
    and where each sits in the pair tensor viewed [N x N, C]: the same pixel, or the transposed one (s, b) for the ending-node
    attention (0 for the pixels past the end; their loads and stores are masked)."""
    g0 = pl.program_id(0) * t
    g = g0 + jnp.arange(t)
    valid = g < n * n
    if not transposed:
        return g0, valid, pl.ds(g0, t)
    return g0, valid, jnp.where(valid, (g % n) * n + g // n, 0)


def _at(ref, rows, dense):
    """``ref[rows, :]``. ``dense`` (the CPU tests): Pallas' interpret mode takes all-slice or all-array indices, never the two mixed,
    so the channels of rows given by index are indexed by array there too."""
    if dense and not isinstance(rows, pl.Slice):
        return ref.at[rows[:, None], jnp.arange(ref.shape[1])[None, :]]
    return ref.at[rows, _A]


def _rows(ref, rows, valid, dense=False):
    return plgpu.load(_at(ref, rows, dense), mask=valid[:, None], other=0.0)


def _put(ref, rows, value, valid, dense=False):
    plgpu.store(_at(ref, rows, dense), value, mask=jnp.broadcast_to(valid[:, None], value.shape) if dense else valid[:, None])


def _prologue_kernel(x_ref, s_ref, o_ref, wq_ref, wk_ref, wv_ref, wb_ref, q_ref, k_ref, v_ref, b_ref, *, A, n, t, transposed, dense):
    g0, valid, rows = _tile(n, t, transposed)
    xn = A._ln(_rows(x_ref, rows, valid, dense).astype(F32), s_ref[...], o_ref[...]).astype(BF16)   # the kit's _pa1_kernel from here
    seq = pl.ds(g0, t)
    _put(q_ref, seq, A._dot(xn, wq_ref[...]).astype(q_ref.dtype), valid)
    _put(k_ref, seq, A._dot(xn, wk_ref[...]).astype(k_ref.dtype), valid)
    _put(v_ref, seq, A._dot(xn, wv_ref[...]).astype(v_ref.dtype), valid)
    _put(b_ref, rows, A._dot(xn, wb_ref[...]).astype(b_ref.dtype), valid, dense)                # pair-bias logits at the un-transposed pixel


def _run(A, num_warps, num_stages, interpret):
    return dict(interpret=True) if interpret else dict(compiler_params=A._CP(num_warps=num_warps, num_stages=num_stages))     # interpret: CPU tests


def attn_prologue(A, act, ln_scale, ln_offset, wq_t, wk_t, wv2, wb16, *, transpose, t=64, num_warps=4, num_stages=2, interpret=False):
    """The kit's ``attn_prologue`` (``A`` = its module) at any pair size: act [N, N, C] -> q, k, v [N, N, HD] in the attention's
    [batch, sequence] layout and the raw pair bias [N, N, NB] at the un-transposed pixel."""
    N, _, C = act.shape
    HD, NB = wq_t.shape[1], wb16.shape[1]
    G = N * N
    sd = jax.ShapeDtypeStruct
    q, k, v, b = pl.pallas_call(
        functools.partial(_prologue_kernel, A=A, n=N, t=t, transposed=bool(transpose), dense=bool(interpret)), grid=(pl.cdiv(G, t),),
        in_specs=[_full(G, C), _full(C), _full(C), _full(C, HD), _full(C, HD), _full(C, HD), _full(C, NB)],
        out_specs=[_full(G, HD), _full(G, HD), _full(G, HD), _full(G, NB)],
        out_shape=[sd((G, HD), act.dtype), sd((G, HD), act.dtype), sd((G, HD), act.dtype), sd((G, NB), act.dtype)],
        name="af3x_triattn_prologue_flat", **_run(A, num_warps, num_stages, interpret),
    )(act.reshape(G, C), ln_scale, ln_offset, wq_t, wk_t, wv2, wb16)
    return q.reshape(N, N, HD), k.reshape(N, N, HD), v.reshape(N, N, HD), b.reshape(N, N, NB)


def _epilogue_kernel(o_ref, x_ref, s_ref, off_ref, wg_ref, wo_ref, out_ref, *, A, n, t, transposed, residual, dense):
    g0, valid, rows = _tile(n, t, transposed)
    x = _rows(x_ref, rows, valid, dense).astype(F32)
    xn = A._ln(x, s_ref[...], off_ref[...]).astype(BF16)                                        # the kit's _pa2_kernel from here
    g = jax.nn.sigmoid(A._dot(xn, wg_ref[...]))
    wa = (_rows(o_ref, pl.ds(g0, t), valid).astype(F32) * g).astype(BF16)
    y = A._dot(wa, wo_ref[...]).astype(out_ref.dtype)
    if residual:                                                                                # pairfuse's _pa2_res_kernel: act + delta, rounded once
        y = (x + y.astype(F32)).astype(out_ref.dtype)
    _put(out_ref, rows, y, valid, dense)


def attn_epilogue(A, o, act, ln_scale, ln_offset, wg_t, wo, *, transpose, residual=False, t=64, num_warps=4, num_stages=2,
                  interpret=False):
    """The kit's ``attn_epilogue`` (``residual``: pairfuse's ``attn_epilogue_res``) at any pair size: o [N, N, HD] in the attention's
    layout -> the module's output [N, N, C] (``residual``: act + output) in the pair tensor's own frame."""
    N, _, C = act.shape
    HD = o.shape[-1]
    G = N * N
    out = pl.pallas_call(
        functools.partial(_epilogue_kernel, A=A, n=N, t=t, transposed=bool(transpose), residual=bool(residual), dense=bool(interpret)),
        grid=(pl.cdiv(G, t),),
        in_specs=[_full(G, HD), _full(G, C), _full(C), _full(C), _full(C, HD), _full(HD, C)],
        out_specs=_full(G, C), out_shape=jax.ShapeDtypeStruct((G, C), act.dtype),
        name="af3x_triattn_epilogue_res_flat" if residual else "af3x_triattn_epilogue_flat", **_run(A, num_warps, num_stages, interpret),
    )(o.reshape(G, HD), act.reshape(G, C), ln_scale, ln_offset, wg_t, wo)
    return out.reshape(N, N, C)
