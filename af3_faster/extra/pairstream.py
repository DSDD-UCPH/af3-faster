"""Stream-mode epilogues for PAIRFUSE: the pair residual stream carried in f32 through a PairFormerIteration.

Why: on GPUs where XLA has no native bf16 elementwise arithmetic (e.g. cc 8.9), the stock block's five
``act += delta`` adds are normalised to f32 and, with excess precision allowed, every residual fusion recomputes
the chain from the block input without intermediate rounding: the k-th kernel's input is
``bf16(act0 + d1 + ... + dk)`` summed in f32 (each ``dk`` is the bf16 module output). Folding a bf16 ``act + d``
into an epilogue cannot reproduce that, so here each epilogue reads the f32 running sum ``S_{k-1}`` (or the bf16
block input for the first update), adds its own bf16-rounded delta in f32, and writes ``act_k = bf16(S_k)`` for
the next kernel plus ``S_k`` (f32) for the next update. Same additions in the same order as stock XLA -> bitwise.

Kernels (each a copy of af3-faster's kernel body with the residual tail added):
  * trimul_epilogue_stream   -- FPF trimul K2 epilogue (fpf_trimul row)
  * attn_epilogue_stream     -- FPF triangle-attention epilogue (fused_with_core)
  * mlp_transition_stream    -- mlp_transition swiglu kernel (the transition is the block's last update: act only)
"""
from __future__ import annotations

import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl

F32, BF16 = jnp.float32, jnp.bfloat16


def _tail(y, sp, out_refs):
    """y: the module output as the stock kernel computes it (f32 before its store); sp: S_{k-1} (f32 or bf16 act0)."""
    act_ref = out_refs[0]
    s = sp.astype(F32) + y.astype(act_ref.dtype).astype(F32)     # delta rounded exactly where the stock kernel stores it
    act_ref[...] = s.astype(act_ref.dtype)
    if len(out_refs) > 1:
        out_refs[1][...] = s


def _outs(shape, dt, spec, want_s):
    out_shape = [jax.ShapeDtypeStruct(shape, dt)] + ([jax.ShapeDtypeStruct(shape, F32)] if want_s else [])
    return out_shape, [spec] * len(out_shape)


def _ret(res, want_s):
    return (res[0], res[1]) if want_s else (res[0], None)


# ------------------------------------------------------------------------------------------------ FPF trimul K2 epilogue
def trimul_epilogue_stream(K, tri, act, sprev, ln_in_scale, ln_in_offset, ln_c_scale, ln_c_offset, w_out, w_gate, *, want_s,
                           t=64, num_warps=4, num_stages=2):
    """K = the carried trimul_pallas module. sprev None -> S_{k-1} is act itself. Returns (act_k, S_k | None)."""
    N, _, C = act.shape
    assert tri.shape == (C, N, N) and N % t == 0

    def kern(t_ref, x_ref, si_ref, oi_ref, sc_ref, oc_ref, wo_ref, wg_ref, *rest):
        sp_ref, outs = (None, rest) if sprev is None else (rest[0], rest[1:])
        tt = t_ref[...].astype(F32).T
        y = K._ln(tt, sc_ref[...], oc_ref[...]).astype(BF16)
        z = K._dot(y, wo_ref[...])
        x = x_ref[...]
        xn = K._ln(x.astype(F32), si_ref[...], oi_ref[...]).astype(BF16)
        g = jax.nn.sigmoid(K._dot(xn, wg_ref[...]))
        _tail(z * g, x if sp_ref is None else sp_ref[...], outs)

    vec = pl.BlockSpec((C,), lambda i, jb: (0,))
    mat = pl.BlockSpec((C, C), lambda i, jb: (0, 0))
    xs = pl.BlockSpec((None, t, C), lambda i, jb: (i, jb, 0))
    in_specs = [pl.BlockSpec((C, None, t), lambda i, jb: (0, i, jb)), xs, vec, vec, vec, vec, mat, mat] + ([] if sprev is None else [xs])
    args = [tri, act, ln_in_scale, ln_in_offset, ln_c_scale, ln_c_offset, w_out, w_gate] + ([] if sprev is None else [sprev])
    out_shape, out_specs = _outs((N, N, C), act.dtype, xs, want_s)
    res = pl.pallas_call(kern, grid=(N, N // t), in_specs=in_specs, out_specs=out_specs, out_shape=out_shape,
                         compiler_params=K._CP(num_warps=num_warps, num_stages=num_stages), name="af3x_trimul_epilogue_stream")(*args)
    return _ret(res, want_s)


def trimul_fused_stream(K, act, mask, p, sprev, *, equation, cfg, want_s):
    """K.triangle_multiplication_fused line for line with the stream epilogue."""
    cfg = {**K.DEFAULT_CFG, **(cfg or {})}
    incoming = equation == "kjc,kic->ijc"
    dt = act.dtype
    wpa, wga, wpb, wgb = [w.astype(dt) for w in K.split_glu_weights(p["w_proj"], p["w_gate"])]
    A, B = K.prologue(act, mask.astype(dt), p["ln_in_scale"].astype(F32), p["ln_in_offset"].astype(F32), wpa, wga, wpb, wgb,
                      transpose_out=incoming, t=cfg["t1"], num_warps=cfg["w1"], num_stages=cfg["s1"])
    P, Q = (B, A) if incoming else (A, B)
    if cfg["ein"] == "pallas":
        tri = K.einsum_pallas(P, Q, tm=cfg["tm"], tn=cfg["tn"], tk=cfg["tk"], num_warps=cfg["we"], num_stages=cfg["se"])
    elif cfg.get("f32_tri"):
        tri = jnp.einsum("cik,cjk->cij", P, Q, preferred_element_type=F32)
    else:
        tri = jnp.einsum("cik,cjk->cij", P, Q)
    return trimul_epilogue_stream(K, tri, act, sprev, p["ln_in_scale"].astype(F32), p["ln_in_offset"].astype(F32),
                                  p["ln_c_scale"].astype(F32), p["ln_c_offset"].astype(F32), p["w_out"].astype(dt), p["w_gl"].astype(dt),
                                  want_s=want_s, t=cfg["t2"], num_warps=cfg["w2"], num_stages=cfg["s2"])


# ------------------------------------------------------------------------------------------------ FPF triangle-attention epilogue
def attn_epilogue_stream(A, o, act, sprev, ln_scale, ln_offset, wg_t, wo, *, transpose, want_s, t=64, num_warps=4, num_stages=2):
    """A = triattn_pallas. o (N,N,HD) attention output [b,s,(h d)]; outputs in the original (un-transposed) frame."""
    N, _, C = act.shape
    HD = o.shape[-1]

    def kern(o_ref, x_ref, s_ref, off_ref, wg_ref, wo_ref, *rest):
        sp_ref, outs = (None, rest) if sprev is None else (rest[0], rest[1:])
        x = x_ref[...]
        xn = A._ln(x.astype(F32), s_ref[...], off_ref[...]).astype(BF16)
        g = jax.nn.sigmoid(A._dot(xn, wg_ref[...]))
        wa = (o_ref[...].astype(F32) * g).astype(BF16)
        _tail(A._dot(wa, wo_ref[...]), x if sp_ref is None else sp_ref[...], outs)

    o_spec = pl.BlockSpec((None, t, HD), lambda i, jb: (i, jb, 0))
    if not transpose:
        xs = pl.BlockSpec((None, t, C), lambda i, jb: (i, jb, 0))
    else:
        xs = pl.BlockSpec((t, None, C), lambda i, jb: (jb, i, 0))
    vec = pl.BlockSpec((C,), lambda i, jb: (0,))
    in_specs = [o_spec, xs, vec, vec, pl.BlockSpec((C, HD), lambda i, jb: (0, 0)), pl.BlockSpec((HD, C), lambda i, jb: (0, 0))]
    args = [o, act, ln_scale, ln_offset, wg_t, wo]
    if sprev is not None:
        in_specs.append(xs)
        args.append(sprev)
    out_shape, out_specs = _outs((N, N, C), act.dtype, xs, want_s)
    res = pl.pallas_call(kern, grid=(N, N // t), in_specs=in_specs, out_specs=out_specs, out_shape=out_shape,
                         compiler_params=A._CP(num_warps=num_warps, num_stages=num_stages), name="af3x_triattn_epilogue_stream")(*args)
    return _ret(res, want_s)


# ------------------------------------------------------------------------------------------------ mlp_transition (swiglu, bf16)
def mlp_transition_stream(MT, x, sprev, ln_scale, ln_offset, w1, w2, *, want_s, eps=None, fast_variance=False, cfg=None):
    """MT = mlp_transition_pallas. MT._kernel (swiglu, no biases, bf16 route) with the stream tail. Raises MT.NotServed like stock."""
    eps = MT.LN_EPS if eps is None else eps
    cfg = {**MT.DEFAULT_CFG, **(cfg or {})}
    C = int(x.shape[-1])
    if w1.ndim == 3:
        wa, wb = w1[:, 0, :], w1[:, 1, :]
    else:
        F2 = w1.shape[1]
        wa, wb = w1[:, : F2 // 2], w1[:, F2 // 2:]
    F = int(wa.shape[1])
    ok, why = MT.supported(x.shape, x.dtype, F, cfg, "swiglu")
    if not ok:
        raise MT.NotServed(why.split(":")[0], why)
    dt = x.dtype
    t, tf = int(cfg["t"]), int(cfg["tf"])
    lead = x.shape[:-1]
    M = 1
    for d in lead:
        M *= int(d)
    nf = F // tf

    def kern(x_ref, s_ref, o_ref, wa_ref, wb_ref, w2_ref, *rest):
        sp_ref, outs = (None, rest) if sprev is None else (rest[0], rest[1:])
        rows = pl.program_id(0) * t + jnp.arange(t, dtype=jnp.int32)
        valid = rows < M
        xr = MT._load(x_ref, (slice(None), slice(None)), mask=valid[:, None], other=0.0)
        xn = MT._layer_norm(xr.astype(F32), s_ref[...], o_ref[...], eps, fast_variance).astype(dt)

        def body(f, acc):
            fs = pl.ds(f * tf, tf)
            a = MT._dot(xn, wa_ref[:, fs], None)
            h = a * jax.nn.sigmoid(a) * MT._dot(xn, wb_ref[:, fs], None)
            return acc + MT._dot(h.astype(dt), w2_ref[fs, :], None)

        acc = jax.lax.fori_loop(0, nf, body, jnp.zeros((t, C), F32))
        sp = xr if sp_ref is None else MT._load(sp_ref, (slice(None), slice(None)), mask=valid[:, None], other=0.0)
        s = sp.astype(F32) + acc.astype(dt).astype(F32)
        MT._store(outs[0], (slice(None), slice(None)), s.astype(dt), mask=valid[:, None])
        if len(outs) > 1:
            MT._store(outs[1], (slice(None), slice(None)), s, mask=valid[:, None])

    full = lambda *shape: pl.BlockSpec(shape, lambda i: (0,) * len(shape))
    rs = pl.BlockSpec((t, C), lambda i: (i, 0))
    s = jnp.ones((C,), F32) if ln_scale is None else ln_scale.astype(F32)
    o = jnp.zeros((C,), F32) if ln_offset is None else ln_offset.astype(F32)
    args = [x.reshape(M, C), s, o, wa.astype(dt), wb.astype(dt), w2.astype(dt)]
    in_specs = [rs, full(C), full(C), full(C, F), full(C, F), full(F, C)]
    if sprev is not None:
        args.append(sprev.reshape(M, C))
        in_specs.append(rs)
    out_shape, out_specs = _outs((M, C), dt, rs, want_s)
    res = pl.pallas_call(kern, grid=(pl.cdiv(M, t),), in_specs=in_specs, out_specs=out_specs, out_shape=out_shape,
                         compiler_params=MT._CP(num_warps=int(cfg["num_warps"]), num_stages=int(cfg["num_stages"])),
                         name="af3x_mlp_transition_stream")(*args)
    a, sk = _ret(res, want_s)
    return a.reshape(*lead, C), (None if sk is None else sk.reshape(*lead, C))


# ------------------------------------------------------------------------------------------------ mode detection
@functools.lru_cache(maxsize=None)
def stock_adds_are_f32_chained() -> bool:
    """True if this backend computes a bf16 residual chain ``(a + b) + c`` without rounding the intermediate (stream mode).

    a = 1, b = c = 0.75 * 2^-8: rounding after each add gives 1 (each add is below half an ulp of 1 in bf16); an f32
    chain gives 1 + 1.5 * 2^-8, which rounds to 1 + 2^-7. The intermediate is also returned, as the block's act_k is."""
    f = jax.jit(lambda a, b, c: ((a + b) + c, a + b))
    one = jnp.ones((4,), BF16)
    d = jnp.full((4,), 0.75 * 2 ** -8, BF16)
    r, _ = f(one, d, d)
    return bool(jnp.all(r.astype(F32) > 1.0))
