"""PAIRFUSE: remove the pair-tensor glue traffic around af3-faster's pairformer kernels (inference only).

Two changes, both on top of af3-faster's fast mode (its kernels, tiles and parameters are reused unchanged):

1. Triangle attention without transposes. af3-faster's TRIATT_XLA serves the attention core with the
   ``rowshared`` row, whose kernel wants [B, H, S, D]; the serve layer swapaxes q, k, v in and o out
   (four pair-sized transposes per call, 8 per pairformer block). ``fused_with_core`` is replaced by a
   copy that launches the same kernel body in the prologue's [B, S, H, D] layout (af3_faster.extra.rowshared_bshd).

2. Residual adds folded into the epilogues. ``PairFormerIteration`` does ``act += Module(act)`` five times;
   each is a separate read-read-write pass over the [N, N, 128] pair tensor. The three epilogue kernels
   (trimul K3, triattn epilogue, fused transition) already load ``act`` to recompute its LayerNorm, so
   they can write ``act + delta`` for free. A PairFormerIteration subclass requests that per module; a
   module that does not take the fused path (any fallback) returns the plain delta and the caller adds it.

Numerics: the delta is rounded to bf16 exactly where the module output was, then added in f32 and rounded
once, as XLA's separate bf16 add does. Verified bitwise against af3-faster fast mode for single trunk and
template blocks and for the full model end to end. Residual fusion is applied only at channel width >= 128
by default (``AF3_FASTER_PAIRFUSE_RES_MINC``): at the c=64 template stack the full-model result changed even when
the residual add was plain XLA moved inside af3-faster's forward_only custom_vjp (an XLA program-context
effect, same order as toggling ``--xla_allow_excess_precision``), so those cheap sites stay stock.

Numerics modes (``AF3_FASTER_PAIRFUSE_MODE`` = auto | round | rounded | stream). Every default path writes bf16(act + delta) after
each pair update, which is how the model defines the residual; the modes differ in the kernel family and in what they reproduce:
  * round   (auto where XLA rounds after every bf16 add, e.g. cc 12.0): wrappers of the cd_trimul / fpf_transition rows and the
    triangle-attention epilogue. Bit-identical to fast mode without pairfuse there. The triangle-attention residuals are folded
    only when the neighbouring updates are folded too (trimul before, a Pallas transition after); otherwise the stock adds stay.
  * rounded (auto where XLA chains bf16 adds in f32, e.g. cc 8.6 and 8.9): the stream kernels of the fpf_trimul / mlp_transition
    rows (af3_faster.extra.pairstream), each update rounded to bf16, no running sum carried. Not bit-identical to fast mode without
    pairfuse there, whose XLA program skips the intermediate rounding; validated against seed variance on real inputs instead.
  * stream  (opt-in): the same kernels carrying XLA's f32 running sum (k-th kernel input = bf16(act0 + d1 + ... + dk)) -- the same
    additions in the same order as stock on those cards, bitwise, at 3-8 % of a seed.
  The family is picked by af3_faster.extra.pairstream.stock_adds_are_f32_chained() (a three-element bf16 add chain compiled on the
  device): a probe of the device's behaviour, never a card name.

Gotcha handled: af3-faster's serve layer probes an inherited row once per process by calling the kernel
function EAGERLY on concrete zeros; only traced calls may consume a residual request (``_take``).
"""
from __future__ import annotations

import contextlib
import functools
import os

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import triton as plgpu

from af3_faster.extra import config as xcfg

F32, BF16 = jnp.float32, jnp.bfloat16
_STATE = {"installed": False, "stream": False, "stock": {},
          "counts": {"res_used": {}, "res_fallback": {}, "bshd": 0, "bshd_aside": 0, "ragged": 0, "ragged_core": {}, "ragged_trimul": 0, "trimul_pad": {}, "rowattn_tokens": {}}}


# ------------------------------------------------------------------------------------------------ residual request
class _Req:
    kind = None
    used = False
    fallback_seen = False      # a pair update in the current block kept the stock XLA add (see PairFormerIteration)
    mode = "round"             # "round": the wrapper returns bf16 act + delta; "stream": see af3_faster.extra.pairstream
    stream = None              # stream mode: S_{k-1} (f32 running sum) or None (= the module input act)
    want_s = False             # stream mode: the caller needs S_k back (all but the block's last update)
    out_s = None               # stream mode: S_k written by the wrapper that took the request
    shape = None               # stream mode: the module input's shape (a padded kernel call must not take the request)
    mask = None                # round mode, kind "transition": the pair mask the stock block multiplies the update by before the residual add
    logits = None              # round mode, kind "transition" (experimental, LAUNCH_TRANSITION pl=1): (ln scale, ln offset, w [C, H]) of the
                               # single track's pair logits; the wrapper that takes the request may write them from the same kernel
    out_logits = None          # ... [H, N, N] written by that wrapper (read and cleared by PairFormerIteration)


_REQ = _Req()


@contextlib.contextmanager
def _request(kind, mode="round", stream=None, want_s=False, shape=None, mask=None, logits=None):
    _REQ.kind, _REQ.used, _REQ.mode, _REQ.stream, _REQ.want_s, _REQ.out_s = kind, False, mode, stream, want_s, None
    _REQ.shape, _REQ.mask, _REQ.logits, _REQ.out_logits = shape, mask, logits, None
    try:
        yield _REQ
    finally:
        _REQ.kind, _REQ.mode, _REQ.stream, _REQ.mask, _REQ.logits = None, "round", None, None, None


def _take(kind, x, mode="round") -> bool:
    """Called by a kernel wrapper at trace time: True if the caller asked this module for act + delta.

    Only a traced call may take the request: af3-faster's serve layer probes an inherited row once per
    process by re-entering the face EAGERLY on concrete zeros (serve._walk); that probe must not consume it.
    """
    if not isinstance(x, jax.core.Tracer):
        return False
    if _REQ.kind == kind and _REQ.mode == mode and not _REQ.used:
        _REQ.used = True
        if xcfg.get("DEBUG"):
            import traceback
            print(f"[af3-faster] EXTRA debug take {kind} shape={tuple(x.shape)} dtype={x.dtype}", flush=True)
            if xcfg.get("DEBUG") == "2":
                traceback.print_stack(limit=14)
        return True
    return False


def _stream_fits(x) -> bool:
    """Stream mode only engages when the running sum lines up with this call's activation (no padded kernel sizes)."""
    return _REQ.mode == "stream" and _REQ.shape is not None and tuple(x.shape) == tuple(_REQ.shape)


def _bump(key, name):
    d = _STATE["counts"][key]
    d[name] = d.get(name, 0) + 1


def _on(name):
    return (xcfg.get(name, "1") or "").strip().lower() not in ("0", "off", "false", "no")


def ragged_mode() -> str:
    """``PAIR_RAGGED``: ``0`` (default) the fused triangle-attention block serves the pair sizes its prologue / epilogue tiles divide
    and every other size steps aside to the stock module; ``1`` those other sizes are served too, through the kernels of
    ``af3_faster.extra.triattn_flat`` (the same kernel bodies on tiles that run across row boundaries); ``all`` those kernels at every
    size (experiments: what the other tiling costs where both serve). The same setting, the same way, for the fpf_trimul row's block
    (``_make_trimul_block``): ``0`` a size its tiles do not divide is zero-padded to the next tile multiple for the call, as the kit
    does; ``1`` it runs the kernels of ``af3_faster.extra.trimul_flat`` at the size itself; ``all`` those kernels at every size."""
    v = (xcfg.get("PAIR_RAGGED", "0") or "").strip().lower()
    return v if v in ("1", "all") else "0"


def rowattn_launch(n: int) -> dict:
    """``LAUNCH_ROWATTN`` for a pair grid of ``n`` tokens: rows / group_rows / bq / num_warps / num_stages of the row-shared
    triangle-attention core. A query block ``bq`` that does not divide ``n`` is served too, the kernel masks the short last block
    (loads and stores); ``AF3_FASTER_ROWATTN_BQ_EXACT=1`` falls back to the kernel's 64-wide block at such sizes, as before.
    ``bq1`` / ``n1``: the query block of a token count that 64 does not divide, up to ``n1`` tokens (a bucket between two multiples
    of 64; NVIDIA GB10, 544-736 tokens: the 128-wide block with its short last block is 2-11 % per seed slower there than the
    64-wide one)."""
    every = xcfg.launch("ROWATTN")
    rl = {k: v for k, v in every.items() if k in ("rows", "group_rows", "bq", "num_warps", "num_stages")}
    if rl.get("bq") and n % rl["bq"] and os.environ.get("AF3_FASTER_ROWATTN_BQ_EXACT") == "1":
        rl.pop("bq")
    if every.get("bq1") and n % 64 and n <= every.get("n1", 0):
        rl["bq"] = every["bq1"]
    return rl


def rowattn_tokens() -> tuple:
    """``ROWATTN_TOKENS`` ``"224-384"`` -> ``(224, 384)``: in this token range the row-shared kernel stands in for the
    triangle-attention core also where the provider serves another row for the call (NVIDIA GB10: its lent table serves ``cd_triatt``
    from 224 to 384 tokens, the row-shared kernel is 1.13-1.16x per seed faster there). Another kernel, so the output is close, not
    bit-identical, to the run without it. Empty or unset -> ``(0, 0)``: only where the provider itself serves the row-shared kernel."""
    def parse(raw):
        raw = str(raw or "").strip()
        if not raw:
            return (0, 0)
        lo, _, hi = raw.partition("-")
        try:
            lo, hi = int(lo), int(hi)
            if not 0 < lo <= hi:
                raise ValueError
        except ValueError:
            raise ValueError(f"af3-faster: ROWATTN_TOKENS must be <first tokens>-<last tokens>, got {raw!r}") from None
        return (lo, hi)
    return xcfg.resolve("ROWATTN_TOKENS", parse, "")


def trimul_pad(n: int) -> int:
    """``LAUNCH_TRIMUL_PAD`` ``"608-695=704"`` (or ``"640=704"``; several entries comma-separated, the first match counts) -> the
    length of the summed axis of the cd_trimul row's batched product at ``n`` tokens, 0 where no entry covers ``n``. The two operand
    planes are then written (C, M, K) with M the kit's plane side and K this length, zero beyond the pair grid, so the product has
    the same operands and K - M more zero terms per sum; its output stays (C, M, M). For a card whose BLAS takes a faster routine
    from some length of the summed axis on (NVIDIA GB10: from 696). K must be a multiple of 8 and at least the plane side."""
    def parse(text):
        out = []
        for part in (text or "").split(","):
            if not part.strip():
                continue
            span, _, side = part.strip().partition("=")
            lo, _, hi = span.partition("-")
            try:
                lo, hi, side = int(lo), int(hi or lo), int(side)
            except ValueError:
                raise ValueError(f"af3-faster: LAUNCH_TRIMUL_PAD: {part.strip()!r} is not <tokens>[-<tokens>]=<length>") from None
            if side % 8 or side < -(-hi // 8) * 8 or lo > hi:
                raise ValueError(f"af3-faster: LAUNCH_TRIMUL_PAD: the length for {lo}-{hi} tokens must be a multiple of 8 and at least the plane side, got {side}")
            out.append((lo, hi, side))
        return out
    for lo, hi, side in xcfg.resolve("LAUNCH_TRIMUL_PAD", parse, ""):
        if lo <= n <= hi:
            return side
    return 0


def _ragged_take(act) -> bool:
    """The predicate ``af3_faster.fpf.patch`` asks at a pair size the tiles do not divide (its other tests passed and the attention
    core comes from the provider). The flat kernels are the bf16 kernel bodies: a float32 activation keeps the stock module there."""
    return bool(_STATE["installed"]) and ragged_mode() != "0" and jnp.dtype(act.dtype) == BF16


def _masked_delta(delta, mask):
    """The stock update with the pair mask applied (sokrypton 3.1.x, OpenFold3 lineage: the transition output times the mask, then the add)."""
    return delta if mask is None else delta * mask[..., None].astype(delta.dtype)


def _residual_call(kind, fn, act, mask=None, logits=None):
    kinds = xcfg.get("PAIRFUSE_RES_KINDS", "trimul,triatt,transition").split(",")
    if not _on("PAIRFUSE_RES") or kind not in kinds or act.shape[-1] < int(xcfg.get("PAIRFUSE_RES_MINC", "128")):
        _REQ.fallback_seen = True
        return act + _masked_delta(fn(), mask)
    with _request(kind, mask=mask, logits=logits) as r:
        out = fn()
        used = r.used
    if not used:
        _REQ.out_logits = None
    if used:
        _bump("res_used", kind)
        return out
    _bump("res_fallback", kind)
    _REQ.fallback_seen = True
    return act + _masked_delta(out, mask)


# ------------------------------------------------------------------------------------------------ trimul (cd_trimul row)
def _make_trimul():
    from af3_faster._core.kernels.pallas.cd_trimul import trimul_pallas as CM

    def _k3r_kernel(t_ref, x_ref, s1_ref, o1_ref, s2_ref, o2_ref, wo_ref, bo_ref, wg_ref, bg_ref, z_ref, y_ref, *, n, npad, t, acls):
        # CM._k3_kernel with the residual added before the single store.
        g0, inside, valid, rows = CM._tile(n, npad, t, False)
        io = y_ref.dtype
        x = CM._rows_load(x_ref, rows, valid).astype(F32)
        xhat, _ = CM._ln_rows(x)
        xn = (xhat * s1_ref[...][None, :] + o1_ref[...][None, :]).astype(io)
        sg = CM._sigmoid((CM._mm(xn, wg_ref[...], 1, 0) + bg_ref[...].astype(F32)[None, :]))
        tt = CM._load(t_ref, (CM._A, CM._t3_cols(g0, t, acls, z_ref)), mask=inside[None, :], other=0.0).astype(F32)
        that, _ = CM._ln_cols(tt)
        tnT = (that * s2_ref[...][:, None] + o2_ref[...][:, None]).astype(io)
        o = (CM._mm(tnT, wo_ref[...], 0, 0) + bo_ref[...].astype(F32)[None, :])
        y = (o * sg).astype(io).astype(F32)
        CM._store(y_ref, (rows, CM._A), (x + y).astype(io), mask=valid[:, None])

    def epilogue_res(t3f, xf, n, s1, o1, s2, o2, wo, bo, wg, bg, *, t, num_warps):
        NP, CZ = xf.shape
        C, G = t3f.shape
        full = lambda *shape: pl.BlockSpec(tuple(shape), lambda i: (0,) * len(shape))
        return pl.pallas_call(
            functools.partial(_k3r_kernel, n=n, npad=CM._pad8(n), t=t, acls=CM._acls(n)), grid=(pl.cdiv(G, t),),
            in_specs=[full(C, G), full(NP, CZ), full(CZ), full(CZ), full(C), full(C), full(C, CZ), full(CZ), full(CZ, CZ), full(CZ), full(1)],
            out_specs=full(NP, CZ), out_shape=jax.ShapeDtypeStruct((NP, CZ), xf.dtype),
            compiler_params=CM._CP(num_warps=num_warps), name="af3x_trimul_k3_epilogue_res",
        )(t3f, xf, s1, o1, s2, o2, wo, bo, wg, bg, CM._ZERO)

    def _k1s_kernel(x_ref, m_ref, s_ref, o_ref, wpp_ref, bpp_ref, wgp_ref, bgp_ref, wpq_ref, bpq_ref, wgq_ref, bgq_ref, p_ref, q_ref, *,
                    n, npad, t, transposed, sc):
        # CM._k1_kernel with the output channels of each plane taken in `sc` chunks: [C/sc, T] accumulators instead of [C, T], so the
        # program needs fewer registers per thread (LAUNCH_TRIMUL sc1=<chunks>; the 12.0 entry runs sc1=2 with 4 warps).
        g0, inside, valid, rows = CM._tile(n, npad, t, transposed)
        io = p_ref.dtype
        x = CM._rows_load(x_ref, rows, valid).astype(F32)
        xhat, _ = CM._ln_rows(x)
        xn = (xhat * s_ref[...][None, :] + o_ref[...][None, :]).astype(io)
        m = CM._load(m_ref, (rows,), mask=valid, other=0.0).astype(F32)[None, :]
        c = p_ref.shape[0]
        cs = c // sc
        for wp_ref, bp_ref, wg_ref, bg_ref, out_ref in ((wpp_ref, bpp_ref, wgp_ref, bgp_ref, p_ref), (wpq_ref, bpq_ref, wgq_ref, bgq_ref, q_ref)):
            for j in range(sc):
                ch = pl.ds(j * cs, cs)
                gT = CM._mm(CM._load(wg_ref, (CM._A, ch)), xn, 0, 1) + CM._load(bg_ref, (ch,)).astype(F32)[:, None]
                sg = CM._sigmoid(gT)
                pT = CM._mm(CM._load(wp_ref, (CM._A, ch)), xn, 0, 1) + CM._load(bp_ref, (ch,)).astype(F32)[:, None]
                CM._store(out_ref, (ch, pl.ds(g0, t)), ((m * pT) * sg).astype(io), mask=inside[None, :])

    def prologue_split(xf, mf, n, s1, o1, wp_p, bp_p, wg_p, bg_p, wp_q, bp_q, wg_q, bg_q, *, transposed, t, num_warps, sc, num_stages=None):
        NP, CZ = xf.shape
        C = wp_p.shape[1]
        G = CM._pad8(n) ** 2
        full = lambda *shape: pl.BlockSpec(tuple(shape), lambda i: (0,) * len(shape))
        plane = jax.ShapeDtypeStruct((C, G), xf.dtype)
        cp = dict(num_warps=num_warps) if not num_stages else dict(num_warps=num_warps, num_stages=num_stages)
        return pl.pallas_call(
            functools.partial(_k1s_kernel, n=n, npad=CM._pad8(n), t=t, transposed=transposed, sc=sc), grid=(pl.cdiv(G, t),),
            in_specs=[full(NP, CZ), full(NP), full(CZ), full(CZ)] + [full(CZ, C), full(C)] * 4,
            out_specs=[full(C, G)] * 2, out_shape=[plane, plane],
            compiler_params=CM._CP(**cp), name="af3x_trimul_k1_prologue_split",
        )(xf, mf, s1, o1, wp_p, bp_p, wg_p, bg_p, wp_q, bp_q, wg_q, bg_q)

    def prologue_rect(xf, mf, n, s1, o1, wp_p, bp_p, wg_p, bg_p, wp_q, bp_q, wg_q, bg_q, *, transposed, t, num_warps, kside, sc=1, num_stages=None):
        # CM.prologue / prologue_split with the planes written (C, M, K): M = the kit's plane side rows of K = kside positions each. The
        # kernels address a plane by its row length alone (flat g = i * K + k), so they are the same kernels with npad = K on a grid of
        # M * K positions (t must divide M * K: every program's positions are inside the buffer).
        NP, CZ = xf.shape
        C = wp_p.shape[1]
        G = CM._pad8(n) * kside
        full = lambda *shape: pl.BlockSpec(tuple(shape), lambda i: (0,) * len(shape))
        plane = jax.ShapeDtypeStruct((C, G), xf.dtype)
        cp = dict(num_warps=num_warps) if not num_stages else dict(num_warps=num_warps, num_stages=num_stages)
        kern = (functools.partial(CM._k1_kernel, n=n, npad=kside, t=t, transposed=transposed) if sc == 1
                else functools.partial(_k1s_kernel, n=n, npad=kside, t=t, transposed=transposed, sc=sc))
        return pl.pallas_call(
            kern, grid=(G // t,),
            in_specs=[full(NP, CZ), full(NP), full(CZ), full(CZ)] + [full(CZ, C), full(C)] * 4,
            out_specs=[full(C, G)] * 2, out_shape=[plane, plane],
            compiler_params=CM._CP(**cp), name="af3x_trimul_k1_prologue_rect",
        )(xf, mf, s1, o1, wp_p, bp_p, wg_p, bg_p, wp_q, bp_q, wg_q, bg_q)

    def _prologue(c, n=0):
        sc = int(c.get("sc1", 1) or 1)
        sc = sc if (sc > 1 and 128 % sc == 0) else 1
        m, k = CM._pad8(n), (trimul_pad(n) if n else 0)
        if k > m and (m * k) % c["t1"] == 0:                # LAUNCH_TRIMUL_PAD: a longer summed axis for the product
            _STATE["counts"]["trimul_pad"][n] = k                # reported: token count -> length of the summed axis in use
            return functools.partial(prologue_rect, kside=k, sc=sc, num_stages=int(c.get("s1", 0) or 0)), k
        if sc > 1:
            return functools.partial(prologue_split, sc=sc, num_stages=int(c.get("s1", 0) or 0)), m
        return CM.prologue, m

    stock = CM.triangle_multiplication

    def triangle_multiplication(x, mask, params, *, equation, cfg=None):
        launch = xcfg.launch("TRIMUL")                     # t1 / w1: the prologue's pixels per program and warps (bitwise for any value)
        if not _take("trimul", x):
            kit = {k: v for k, v in launch.items() if k not in ("sc1", "s1")}        # the split prologue is this wrapper's only
            return stock(x, mask, params, equation=equation, cfg=({**(cfg or {}), **kit} or None))
        # CM._forward with the residual epilogue (forward only: inference never differentiates the trunk).
        c = {**CM.DEFAULT_CFG, **(cfg or {}), **launch}
        transposed = equation == CM.EQ_IN
        w = CM.split_params(params, equation, x.dtype)
        N, _, CZ = x.shape
        xf, mf = x.reshape(N * N, CZ), mask.astype(x.dtype).reshape(N * N)
        pro, K = _prologue(c, N)
        Pf, Qf = pro(xf, mf, N, w["s1"], w["o1"], *w["p"], *w["q"], transposed=transposed, t=c["t1"], num_warps=c["w1"])
        C, M = Pf.shape[0], CM._pad8(N)
        t3 = jnp.einsum("cik,cjk->cij", Pf.reshape(C, M, K), Qf.reshape(C, M, K))
        yf = epilogue_res(t3.reshape(C, M * M), xf, N, w["s1"], w["o1"], w["s2"], w["o2"], w["wo"], w["bo"], w["wg"], w["bg"],
                          t=c["t3"], num_warps=c["w3"])
        return yf.reshape(N, N, CZ)

    triangle_multiplication.prologue_split = prologue_split
    triangle_multiplication.prologue_rect = prologue_rect
    return CM, stock, triangle_multiplication


# ------------------------------------------------------------------------------------------------ trimul (fpf_trimul row) between tile multiples
def _make_trimul_block():
    """The fpf_trimul row's block (``fpf_pallas_serve.trimul_block``) at a pair size its tiles do not divide. The kit zero-pads the
    activation to the next tile multiple for the call and slices the result back; the padded call cannot take the residual request,
    so the caller adds the update in a separate pass. Under ``PAIR_RAGGED`` such a size runs the kernels of
    ``af3_faster.extra.trimul_flat`` at the size itself (the kit's kernel bodies on tiles of the flat pixel index) and the epilogue
    writes act + delta when asked. Kept to what those kernels are: bfloat16, no biases, XLA's contraction; anything else, and every
    size the tiles divide, is the kit's block unchanged."""
    from af3_faster._core.kernels import fpf_pallas_bias as FB
    from af3_faster._core.kernels import fpf_pallas_serve as FS
    stock = FS.trimul_block

    def trimul_block(act, mask, params, *, equation, cfg=None, cc=None, precision="std", pad=True):
        def kit():
            return stock(act, mask, params, equation=equation, cfg=cfg, cc=cc, precision=precision, pad=pad)

        mode = ragged_mode()
        if (mode == "0" or not pad or not _STATE["installed"] or len(act.shape) != 3 or jnp.dtype(act.dtype) != BF16
                or equation not in FS.EQUATIONS or FB.has_bias(params, "trimul") is not False):
            return kit()
        try:
            cc_ = FS._refuse_unserved("trimul", act, mask, cc=cc, pad=True)       # every test of the serve layer but the size
        except FS.Refusal:
            return kit()                                                        # the kit's block refuses it by name
        n = int(act.shape[0])
        nk = FS.kernel_n("trimul", n, cc_, act.dtype)
        c = FS.trimul_cfg(nk, cc_, cfg, dtype=act.dtype)                        # the table row of the size the kit would run
        if (nk == n and mode != "all") or c.get("ein") != "xla":
            return kit()
        from af3_faster.extra import trimul_flat as TMF
        c["f32_tri"] = precision == "hi"
        # The residual folded in, as in fused_with_core: on a round-mode request, and on a stream-family request that starts from the
        # bf16 act and wants no running sum back ("rounded"). A request that carries the float32 sum is left to the caller.
        res = _take("trimul", act)
        if not res and _stream_fits(act) and _REQ.stream is None and not _REQ.want_s and _take("trimul", act, "stream"):
            res, _REQ.out_s = True, None
        _STATE["counts"]["ragged_trimul"] += 1
        return TMF.triangle_multiplication_fused(FS.kernels()[0], act, mask, params, equation=FS.EQUATIONS[equation], cfg=c, residual=res,
                                                 interpret=xcfg.get("PAIRFUSE_INTERPRET") == "1").astype(act.dtype)

    return FS, stock, trimul_block


def _make_fpf_prologue():
    """``LAUNCH_TRIMUL`` fsc=<chunks>[,ft=<tile>,fw=<warps>,fs=<stages>] (the 8.9 entry runs fsc=4 on a 64-wide tile): the fpf_trimul row's prologue with each
    plane's output channels in ``fsc`` chunks (two [T, C / fsc] accumulators live instead of two [T, C]; the planes are the kit's bit
    for bit) and, where given, another tile / warp / stage count than the row's table. -> (module, stock, new) or None when unset."""
    c = xcfg.launch("TRIMUL")
    sc = int(c.get("fsc", 0) or 0)
    if sc < 2:
        return None
    from af3_faster._core.kernels import fpf_pallas_serve as FS
    K = FS.kernels()[0]
    stock = K.prologue

    def _k1s(x_ref, m_ref, s_ref, o_ref, wpa_ref, wga_ref, wpb_ref, wgb_ref, a_ref, b_ref, *, cs, sc):
        x = x_ref[...].astype(F32)
        xn = K._ln(x, s_ref[...], o_ref[...]).astype(BF16)
        m = m_ref[...].astype(F32)[:, None]
        for wp, wg, out in ((wpa_ref, wga_ref, a_ref), (wpb_ref, wgb_ref, b_ref)):
            for j in range(sc):
                ch = pl.ds(j * cs, cs)
                a = K._dot(xn, wp[:, ch]) * jax.nn.sigmoid(K._dot(xn, wg[:, ch])) * m
                out[ch, :] = a.T.astype(out.dtype)

    def prologue(act, mask, ln_scale, ln_offset, wpa, wga, wpb, wgb, *, transpose_out, t=64, num_warps=4, num_stages=2):
        N, _, C = act.shape
        t2, w2, s2 = int(c.get("ft", t)), int(c.get("fw", num_warps)), int(c.get("fs", num_stages))
        if act.dtype != BF16 or C % sc or (C // sc) % 16 or N % t2:
            return stock(act, mask, ln_scale, ln_offset, wpa, wga, wpb, wgb, transpose_out=transpose_out, t=t, num_warps=num_warps,
                         num_stages=num_stages)
        if not transpose_out:
            xs, ms = pl.BlockSpec((None, t2, C), lambda i, jb: (i, jb, 0)), pl.BlockSpec((None, t2), lambda i, jb: (i, jb))
        else:
            xs, ms = pl.BlockSpec((t2, None, C), lambda j, kb: (kb, j, 0)), pl.BlockSpec((t2, None), lambda j, kb: (kb, j))
        os_ = pl.BlockSpec((C, None, t2), lambda i, jb: (0, i, jb))
        vec, mat = pl.BlockSpec((C,), lambda i, jb: (0,)), pl.BlockSpec((C, C), lambda i, jb: (0, 0))
        plane = jax.ShapeDtypeStruct((C, N, N), act.dtype)
        _bump("res_used", "fpf_prologue_split")
        return pl.pallas_call(
            functools.partial(_k1s, cs=C // sc, sc=sc), grid=(N, N // t2), in_specs=[xs, ms, vec, vec, mat, mat, mat, mat],
            out_specs=[os_, os_], out_shape=[plane, plane], compiler_params=K._CP(num_warps=w2, num_stages=s2),
            name="af3x_trimul_prologue_split")(act, mask, ln_scale, ln_offset, wpa, wga, wpb, wgb)

    return K, stock, prologue


# ------------------------------------------------------------------------------------------------ fused transition (fpf_transition row)
def _make_transition():
    from af3_faster._core.kernels.fpf_pallas import transition_pallas as FT

    def _ttr_res_kernel(x_ref, *refs, masked, nf, tf, eps, reload=False, tanh=False, logits=False):
        # experimental (LAUNCH_TRANSITION rx=1 / at=1): reload = x is read again for the residual instead of being held in
        # registers across the feature loop; tanh = the swish gate through the GPU's approximate tanh
        # refs: [m_ref,] s_ref, o_ref, wa_ref, wb_ref, w2_ref, out_ref; m_ref (masked) is the pair mask of the rows (0 / 1)
        # logits (experimental, pl=1): refs end with ls_ref, lo_ref, wl_ref | out_ref, lg_ref; lg [H, T] = LN(act + delta) @ wl
        if logits:
            *refs, lg_ref = refs
            refs = list(refs)
            ls_ref, lo_ref, wl_ref = refs[-4:-1]
            refs = refs[:-4] + refs[-1:]
        m_ref, (s_ref, o_ref, wa_ref, wb_ref, w2_ref, out_ref) = (refs[0], refs[1:]) if masked else (None, refs)
        x = x_ref[...].astype(F32)
        xn = FT._ln(x, s_ref[...], o_ref[...], eps).astype(BF16)
        T, C = x.shape

        def body(f, acc):
            fs = pl.ds(f * tf, tf)
            a = FT._dot(xn, wa_ref[:, fs])
            b = FT._dot(xn, wb_ref[:, fs])
            sg = (0.5 + 0.5 * plgpu.approx_tanh(0.5 * a)) if tanh else jax.nn.sigmoid(a)
            c = (a * sg * b).astype(BF16)
            return acc + FT._dot(c, w2_ref[fs, :])

        acc = jax.lax.fori_loop(0, nf, body, jnp.zeros((T, C), F32))
        y = acc.astype(out_ref.dtype).astype(F32)
        if masked:
            y = y * m_ref[...].astype(F32)[:, None]        # the stock block's bf16 update times the 0 / 1 mask: exact
        if reload:
            x = x_ref[...].astype(F32)
        r = (x + y).astype(out_ref.dtype)
        out_ref[...] = r
        if logits:
            rn = FT._ln(r.astype(F32), ls_ref[...], lo_ref[...], eps).astype(BF16)
            lg_ref[...] = FT._dot(rn, wl_ref[...]).T.astype(lg_ref.dtype)

    stock = FT.fused_transition

    def _launch(x, cfg, small=False):
        # t / num_warps / num_stages from the profile; a row tile that does not divide this call's rows keeps the kernel's own tile.
        # ``small`` (the residual kernel of the pair stack): up to r1 rows the row tile t1, up to r2 rows t2, up to r3 rows t3, where
        # the profile lists them. A pair grid of 32 or 64 tokens has fewer programs of the profile's tile than the card has SMs; a
        # smaller tile fills it.
        c = {**FT.STATE["cfg"], **(cfg or {})}
        every = xcfg.launch("TRANSITION")
        launch = {k: v for k, v in every.items() if k in ("t", "num_warps", "num_stages")}
        rows = 1
        for d in x.shape[:-1]:
            rows *= int(d)
        if small and launch.get("t"):
            for r, t in (("r1", "t1"), ("r2", "t2"), ("r3", "t3")):
                if every.get(r) and every.get(t) and rows <= every[r] and rows % every[t] == 0:
                    launch["t"] = every[t]
                    break
        if launch.get("t") and rows % launch["t"]:
            launch = {}
        return {**c, **launch}

    def fused_transition(x, ln_scale, ln_offset, w1, w2, b2=None, *, eps=FT.LN_EPS, cfg=None):
        m = _REQ.mask if _REQ.kind == "transition" else None
        if b2 is not None or (m is not None and tuple(m.shape) != tuple(x.shape[:-1])) or not _take("transition", x):
            return stock(x, ln_scale, ln_offset, w1, w2, b2, eps=eps, cfg=(_launch(x, cfg) if x.dtype == BF16 else cfg))
        if xcfg.get("PAIRFUSE_RES_XLAADD"):          # debug: stock kernel + XLA add under the same request
            return x + _masked_delta(stock(x, ln_scale, ln_offset, w1, w2, b2, eps=eps, cfg=cfg), m)
        c = _launch(x, cfg, small=True)
        extra = xcfg.launch("TRANSITION")
        if extra.get("tf"):
            c["tf"] = extra["tf"]
        C = x.shape[-1]
        if w1.ndim == 3:
            wa, wb = w1[:, 0, :], w1[:, 1, :]
        else:
            F2 = w1.shape[1]
            wa, wb = w1[:, : F2 // 2], w1[:, F2 // 2:]
        F = wa.shape[1]
        ok, why = FT.supported(x, C, F, c)
        if not ok:
            raise ValueError(f"fused_transition: shape not served ({why}); the caller routes to stock by name")
        t, tf = c["t"], c["tf"]
        lead = x.shape[:-1]
        M = 1
        for d in lead:
            M *= int(d)
        dt = x.dtype
        s = jnp.ones((C,), F32) if ln_scale is None else ln_scale.astype(F32)
        o = jnp.zeros((C,), F32) if ln_offset is None else ln_offset.astype(F32)
        masked = m is not None
        mask_spec = [pl.BlockSpec((t,), lambda i: (i,))] if masked else []
        mask_arg = [m.reshape(M).astype(dt)] if masked else []
        run = dict(interpret=True) if xcfg.get("PAIRFUSE_INTERPRET") == "1" else dict(compiler_params=FT._CP(num_warps=c["num_warps"], num_stages=c["num_stages"]))
        lg = _REQ.logits if (extra.get("pl") and dt == BF16) else None      # experimental: the single track's pair logits from this kernel
        lg_spec, lg_arg, out_spec, out_shape = [], [], pl.BlockSpec((t, C), lambda i: (i, 0)), jax.ShapeDtypeStruct((M, C), dt)
        if lg is not None:
            H = int(lg[2].shape[-1])
            lg_spec = [pl.BlockSpec((C,), lambda i: (0,)), pl.BlockSpec((C,), lambda i: (0,)), pl.BlockSpec((C, H), lambda i: (0, 0))]
            lg_arg = [lg[0].astype(F32), lg[1].astype(F32), lg[2].astype(dt)]
            out_spec, out_shape = [out_spec, pl.BlockSpec((H, t), lambda i: (0, i))], [out_shape, jax.ShapeDtypeStruct((H, M), dt)]
        out = pl.pallas_call(
            functools.partial(_ttr_res_kernel, masked=masked, nf=F // tf, tf=tf, eps=eps, reload=bool(extra.get("rx")),
                              tanh=bool(extra.get("at")), logits=lg is not None), grid=(M // t,),
            in_specs=[pl.BlockSpec((t, C), lambda i: (i, 0))] + mask_spec + [pl.BlockSpec((C,), lambda i: (0,)), pl.BlockSpec((C,), lambda i: (0,)),
                      pl.BlockSpec((C, F), lambda i: (0, 0)), pl.BlockSpec((C, F), lambda i: (0, 0)), pl.BlockSpec((F, C), lambda i: (0, 0))] + lg_spec,
            out_specs=out_spec, out_shape=out_shape,
            name=("af3x_fused_transition_res_mask" if masked else "af3x_fused_transition_res") + ("_logits" if lg is not None else ""), **run,
        )(x.reshape(M, C), *mask_arg, s, o, wa.astype(dt), wb.astype(dt), w2.astype(dt), *lg_arg)
        if lg is not None:
            out, plane = out
            _REQ.out_logits = plane.reshape(H, *lead)
        return out.reshape(*lead, C)

    return FT, stock, fused_transition


# ------------------------------------------------------------------------------------------------ triangle attention (FPF fused path)
def _make_triattn():
    from af3_faster.fpf import patch as FP
    from af3_faster._core.kernels.fpf_pallas import triattn_pallas as A
    from af3_faster.extra.rowshared_bshd import rowshared_attention_bshd

    def _pa2_res_kernel(o_ref, x_ref, s_ref, off_ref, wg_ref, wo_ref, out_ref):
        x = x_ref[...].astype(F32)
        xn = A._ln(x, s_ref[...], off_ref[...]).astype(BF16)
        g = jax.nn.sigmoid(A._dot(xn, wg_ref[...]))
        wa = (o_ref[...].astype(F32) * g).astype(BF16)
        y = A._dot(wa, wo_ref[...]).astype(out_ref.dtype).astype(F32)
        out_ref[...] = (x + y).astype(out_ref.dtype)

    def attn_epilogue_res(o, act, ln_scale, ln_offset, wg_t, wo, *, transpose, t=64, num_warps=4, num_stages=2):
        N, _, C = act.shape
        HD = o.shape[-1]
        o_spec = pl.BlockSpec((None, t, HD), lambda i, jb: (i, jb, 0))
        if not transpose:
            x_spec = pl.BlockSpec((None, t, C), lambda i, jb: (i, jb, 0))
        else:
            x_spec = pl.BlockSpec((t, None, C), lambda i, jb: (jb, i, 0))
        vec = pl.BlockSpec((C,), lambda i, jb: (0,))
        return pl.pallas_call(
            _pa2_res_kernel, grid=(N, N // t),
            in_specs=[o_spec, x_spec, vec, vec, pl.BlockSpec((C, HD), lambda i, jb: (0, 0)), pl.BlockSpec((HD, C), lambda i, jb: (0, 0))],
            out_specs=x_spec, out_shape=jax.ShapeDtypeStruct((N, N, C), act.dtype),
            compiler_params=A._CP(num_warps=num_warps, num_stages=num_stages), name="af3x_triattn_epilogue_res",
        )(o, act, ln_scale, ln_offset, wg_t, wo)

    def _rowshared_cfg(N, H, D, dt):
        # Only stand in for the core when af3-faster's provider would itself serve this call with the rowshared row (same kernel body,
        # same rows/order); other rows (e.g. cd_triatt at small N) have different arithmetic, so the stock core keeps those calls.
        from af3_faster._core.kernels.pallas import serve as S
        from af3_faster.levers import triatt_xla as TX
        try:
            sel = S.resolve("attn", S.family("attn", kind="tri", heads=H, head_dim=D, n_seq=None), dt, N, word=TX.word(), key_masked=True)
        except Exception:  # noqa: BLE001
            return None
        if sel.row == "triattn_xla":
            # A prebuilt row heads the order (extra/triattn_rows.py). Where it refuses this size (below its min_S) the provider would serve its
            # next row with the row's own launch numbers; stand in for that row here, so that the profile's launch (LAUNCH_ROWATTN) holds
            # below the threshold too (NVIDIA GB10, 512 tokens: 26.9 s per seed without this, 24.1 s with it, same bits).
            try:
                from af3_faster._core.kernels import pallas as P
                from af3_faster._core.kernels import triattn_xla as KX
                try:
                    KX.select(S.running_cc(), jnp.dtype(dt).name, D, N, N=N, H=H, has_mask=True)
                    return None                                              # the prebuilt row serves: the provider's core keeps the call
                except KX.Refused:
                    rest = tuple(sorted({P.parse_arm(a)[0] for a in sel.candidates} - {"triattn_xla"}))
                    sel = S.resolve("attn", S.family("attn", kind="tri", heads=H, head_dim=D, n_seq=None), dt, N, word=TX.word(), key_masked=True,
                                    prefer=rest)
            except Exception:  # noqa: BLE001
                return None
        if sel.row == "rowshared":
            return dict(sel.config)
        lo, hi = rowattn_tokens()
        if lo <= N <= hi:                                                    # ROWATTN_TOKENS: the row-shared kernel in place of the row the provider serves
            try:
                alt = S.resolve("attn", S.family("attn", kind="tri", heads=H, head_dim=D, n_seq=None), dt, N, word=TX.word(), key_masked=True,
                                prefer=("rowshared",))
            except Exception:  # noqa: BLE001
                return None
            if alt.row == "rowshared":
                _bump("rowattn_tokens", N)
                return dict(alt.config)
        return None

    stock = FP.fused_with_core

    def fused_with_core(act, pair_mask, kp, core, *, transpose, ending_bias_transposed=True, cfg=None):
        # FP.fused_with_core line for line, with the core launched in the prologue's layout and an optional residual epilogue.
        N, _, C = act.shape
        H, D = kp["H"], kp["D"]
        # Launch numbers from the profile (bitwise for any value: rows and pixels are independent): t1 / w1 / s1 the prologue's pixels per
        # program, warps and stages; t2 / w2 / s2 the epilogue's. A tile that does not divide N keeps the table's tile.
        launch = {k_: v_ for k_, v_ in xcfg.launch("TRIATTN").items() if not (k_ in ("t1", "t2") and N % v_)}
        c = {"s1": 2, "s2": 2, **A.DEFAULT_ATTN_CFG, **A.ATTN_CFG_BY_N.get(N, {}), **(cfg or {}), **launch}
        # A pair size the tile does not divide (the gate lets it through under PAIR_RAGGED only): the same kernel body on tiles of the
        # flat pixel index, the short last one masked (af3_faster.extra.triattn_flat). Every other size: the kit's kernels, as before.
        every = ragged_mode() == "all"
        flat1, flat2 = bool(N % c["t1"]) or every, bool(N % c["t2"]) or every
        if flat1 or flat2:
            from af3_faster.extra import triattn_flat as TF
            _STATE["counts"]["ragged"] += 1
            interp = xcfg.get("PAIRFUSE_INTERPRET") == "1"                    # the Pallas kernels in interpret mode (CPU tests)
        if flat1:
            q, k, v, braw = TF.attn_prologue(A, act, kp["ln_scale"], kp["ln_offset"], kp["wq_t"], kp["wk_t"], kp["wv2"], kp["wb16"],
                                             transpose=transpose, t=c["t1"], num_warps=c["w1"], num_stages=c["s1"], interpret=interp)
        else:
            q, k, v, braw = A.attn_prologue(act, kp["ln_scale"], kp["ln_offset"], kp["wq_t"], kp["wk_t"], kp["wv2"], kp["wb16"],
                                            transpose=transpose, t=c["t1"], num_warps=c["w1"], num_stages=c["s1"])
        bias = jnp.transpose(braw[:, :, :H], (2, 0, 1))
        if transpose and ending_bias_transposed:
            bias = jnp.swapaxes(bias, -1, -2)
        mask2 = jnp.swapaxes(pair_mask, -1, -2) > 0
        q4, k4, v4 = q.reshape(N, N, H, D), k.reshape(N, N, H, D), v.reshape(N, N, H, D)
        o = None
        rs = _rowshared_cfg(N, H, D, q4.dtype) if (q4.dtype == BF16 and H * D > 64 and D >= 16 and _on("PAIRFUSE_BSHD")) else None
        if rs is not None:
            try:
                # rows / group_rows / bq / num_warps / num_stages from the profile: launch grouping only (each row keeps its own softmax
                # state and walks the same key blocks; measured bitwise). bk, the key block, sets the summation order: never changed here.
                o = rowshared_attention_bshd(q4, k4, v4, bias, mask2, **{"rows": rs.get("rows", 2), "order": rs.get("order", "grouped"), **rowattn_launch(N)})
                _STATE["counts"]["bshd"] += 1
            except Exception:  # noqa: BLE001 - any refusal: fall back to af3-faster's own core below
                o = None
        if o is None:
            _STATE["counts"]["bshd_aside"] += 1
            o = core(q4, k4, v4, bias, mask2)
            if o is None and (N % c["bq"] or N % c["bk"]):
                # The provider stepped aside at a size the kit's Pallas core does not take (its blocks must divide N): the row-shared
                # kernel at its own defaults (short query / key blocks masked), else the kit's float32 reference lines. Counted.
                try:
                    o = rowshared_attention_bshd(q4, k4, v4, bias, mask2)
                    _bump("ragged_core", "rowshared")
                except Exception:  # noqa: BLE001 - a refusal of that kernel (head dim, index space)
                    o = A.reference_attention_bshd(q4, k4, v4, bias, mask2).astype(q4.dtype)
                    _bump("ragged_core", "reference")
            if o is None:
                o = A.flash_attention_bshd(q4, k4, v4, bias[None], mask2, bq=c["bq"], bk=c["bk"], num_warps=c["wa"], num_stages=c["sa"],
                                           out_dtype=(A.F32 if c.get("f32_o") else None))
        o = o.reshape(N, N, H * D)
        if not flat2 and _stream_fits(act) and _take("triatt", act, "stream"):
            from af3_faster.extra import pairstream as PS
            a, _REQ.out_s = PS.attn_epilogue_stream(A, o, act, _REQ.stream, kp["ln_scale"], kp["ln_offset"], kp["wg_t"], kp["wo"],
                                                    transpose=transpose, want_s=_REQ.want_s, t=c["t2"], num_warps=c["w2"])
            return a
        if flat2:
            # The residual folded in: on a round-mode request, and on a stream-family request that starts from the bf16 act and wants
            # no running sum back ("rounded": the stream epilogue then writes bf16(act + delta) too, the same lines). A request that
            # carries the float32 sum ("stream") is left alone: this call returns the plain update and the caller adds it.
            res = _take("triatt", act)
            if not res and _stream_fits(act) and _REQ.stream is None and not _REQ.want_s and _take("triatt", act, "stream"):
                res, _REQ.out_s = True, None
            return TF.attn_epilogue(A, o, act, kp["ln_scale"], kp["ln_offset"], kp["wg_t"], kp["wo"], transpose=transpose,
                                    residual=res, t=c["t2"], num_warps=c["w2"], num_stages=c["s2"], interpret=interp)
        if _take("triatt", act):
            return attn_epilogue_res(o, act, kp["ln_scale"], kp["ln_offset"], kp["wg_t"], kp["wo"], transpose=transpose, t=c["t2"],
                                     num_warps=c["w2"], num_stages=c["s2"])
        return A.attn_epilogue(o, act, kp["ln_scale"], kp["ln_offset"], kp["wg_t"], kp["wo"], transpose=transpose, t=c["t2"],
                               num_warps=c["w2"], num_stages=c["s2"])

    fused_with_core.epilogue_res = attn_epilogue_res
    return FP, stock, fused_with_core


# ------------------------------------------------------------------------------------------------ stream-mode rebinds (af3_faster.extra.pairstream)
def _make_stream():
    """(module, attribute, new) triples for the stream-mode call sites reached through af3-faster's provider:
    the fpf_trimul row's carried trimul kernel module, the mlp_transition row's kernel, and serve.forward_only
    (a custom_vjp that only refuses differentiation; while a stream request is active it is bypassed so the
    wrapper's S_k can leave the call -- inference never differentiates)."""
    from af3_faster._core.kernels import fpf_pallas_serve as FS
    from af3_faster._core.kernels.pallas import serve as SV
    from af3_faster._core.kernels.pallas.mlp_transition import mlp_transition_pallas as MT
    from af3_faster.extra import pairstream as PS
    K = FS.kernels()[0]
    k_stock, mt_stock, fo_stock = K.triangle_multiplication_fused, MT.fused_transition, SV.forward_only

    def triangle_multiplication_fused(act, mask, p, *, equation, cfg=None):
        if not (act.dtype == BF16 and _stream_fits(act) and _take("trimul", act, "stream")):
            return k_stock(act, mask, p, equation=equation, cfg=cfg)
        a, _REQ.out_s = PS.trimul_fused_stream(K, act, mask, p, _REQ.stream, equation=equation, cfg=cfg, want_s=_REQ.want_s)
        return a

    def fused_transition(x, ln_scale, ln_offset, w1, w2, b1=None, b2=None, *, activation="relu", eps=MT.LN_EPS, fast_variance=False,
                         cfg=None, f32_precision=None, sentinel=False, interpret=False):
        plain = (activation == "swiglu" and b1 is None and b2 is None and not sentinel and not interpret and x.dtype == BF16)
        m = _REQ.mask if _REQ.kind == "transition" else None
        plain = plain and (m is None or tuple(m.shape) == tuple(x.shape[:-1]))
        if not (plain and _stream_fits(x) and _take("transition", x, "stream")):
            return mt_stock(x, ln_scale, ln_offset, w1, w2, b1, b2, activation=activation, eps=eps, fast_variance=fast_variance, cfg=cfg,
                            f32_precision=f32_precision, sentinel=sentinel, interpret=interpret)
        if _REQ.logits is not None:
            a, _REQ.out_s, _REQ.out_logits = PS.mlp_transition_stream(MT, x, _REQ.stream, ln_scale, ln_offset, w1, w2, want_s=_REQ.want_s,
                                                                      eps=eps, fast_variance=fast_variance, cfg=cfg, logits=_REQ.logits,
                                                                      mask=m)
            return a
        a, _REQ.out_s = PS.mlp_transition_stream(MT, x, _REQ.stream, ln_scale, ln_offset, w1, w2, want_s=_REQ.want_s, eps=eps,
                                                 fast_variance=fast_variance, cfg=cfg, mask=m)
        return a

    def forward_only(fn, row, fallback):
        if _REQ.kind is not None and _REQ.mode == "stream":
            return fn
        return fo_stock(fn, row, fallback)

    return [(K, "triangle_multiplication_fused", triangle_multiplication_fused), (MT, "fused_transition", fused_transition),
            (SV, "forward_only", forward_only)]


def _stream_mode():
    """False (round: the wrappers of the cd_trimul / fpf_transition rows), "rounded" (the stream kernels of the fpf_trimul /
    mlp_transition rows, rounded to bf16 after every update) or "stream" (the same kernels carrying XLA's f32 chain).

    auto: every card rounds each pair update to bf16, as the model defines it; only the kernel family differs. The probe picks the
    family by how the device's XLA adds bf16 (the measured cards that chain the adds in f32 -- cc 8.6, 8.9 -- are the ones whose
    tables serve the fpf_trimul / mlp_transition rows). "stream" reproduces fast mode without pairfuse bit for bit on those cards
    and costs 3-8 % of a seed at 256-1024 tokens for it (RTX 4090, 4070 Ti SUPER, 3090 Ti), so it is opt-in."""
    m = xcfg.get("PAIRFUSE_MODE", "auto").strip().lower()
    if m == "round":
        return False
    if m in ("stream", "rounded"):
        return m
    from af3_faster.extra import pairstream as PS
    return "rounded" if PS.stock_adds_are_f32_chained() else False


def _stream_update(kind, fn, act, S, *, last, logits=None, mask=None):
    """One pair update in stream mode. Returns (act_k, S_k); S_k is None after the last update when it was folded.

    ``mask`` (kind "transition", OpenFold3 lineage): ``fn`` returns the unmasked update; the wrapper that takes the request applies
    the pair mask in its kernel, and so does this function where nobody took it.

    "rounded" mode (only exact when the stock adds round after every add, e.g. --xla_allow_excess_precision=false):
    every update starts from the bf16 act (S = None) and nobody needs S back -- the epilogue writes bf16(act + delta)."""
    if _STATE["stream"] == "rounded":
        S, last = None, True
    kinds = xcfg.get("PAIRFUSE_RES_KINDS", "trimul,triatt,transition").split(",")
    if kind is not None and kind in kinds:
        with _request(kind, mode="stream", stream=S, want_s=not last, shape=act.shape, logits=logits, mask=mask) as r:
            out = fn()
            used, sk = r.used, r.out_s
        if used:
            _bump("res_used", kind)
            return out, sk
        _bump("res_fallback", kind)
    else:
        out = fn()
    out = _masked_delta(out, mask)
    if _STATE["stream"] == "rounded":
        return act + out, None
    s = (act.astype(F32) if S is None else S) + out.astype(F32)      # the stock chain: f32 sum of the bf16 deltas
    return s.astype(act.dtype), s


# ------------------------------------------------------------------------------------------------ PairFormerIteration
def _transition_is_pallas(act, factor) -> bool:
    """True if af3-faster's provider serves this pair transition with the Pallas fpf_transition row.

    The stock ``act + pair_attention2(act)`` add is bf16, but when the transition that consumes it runs as XLA ops
    (e.g. mlp_transition on cc 8.9) XLA fuses the add into the transition's LayerNorm with excess precision (no bf16
    rounding in-fusion). A residual folded into the attention epilogue is always rounded, so it is only bitwise when
    the consumer is a Pallas kernel."""
    from af3_faster._core.kernels.pallas import serve as S
    from af3_faster.levers import ttr as TTR
    try:
        fam = S.family("transition", form=TTR.FORM, activation=TTR.ACTIVATION, c=int(act.shape[-1]), factor=int(factor))
        return S.resolve("transition", fam, act.dtype, int(act.shape[-2]), word=TTR.word()).row == "fpf_transition"
    except Exception:  # noqa: BLE001
        return False


def _pair_ln_reads_stream(act) -> bool:
    """True if the single track's pair LayerNorm (single_pair_logits_norm) is served by af3-faster's LNP lever with its 'xla' row.

    Then stock XLA fuses the block's residual chain into that LayerNorm and, with excess precision, it reads the unrounded
    f32 sum rather than bf16(act). Seen on cc 8.9 from N=1024 on: LNP serves the pair LayerNorm with the cd_ln kernel up
    to N=768 and with the 'xla' row above (a Pallas row reads the rounded act, which the stream path already provides)."""
    try:
        from af3_faster.levers import lnp as LNP
        from af3_faster._core.kernels import pallas as P
        from af3_faster._core.kernels.pallas import serve as PS
        if not LNP._STATE.get("installed"):
            return False
        fam = P.family("ln", unit="pair", c=int(act.shape[-1]), n_seq=None, t=None)
        return PS.resolve("ln", fam, act.dtype, int(act.shape[-2]), word=LNP._STATE.get("word") or LNP.word(), direction="fwd").row == "xla"
    except Exception:  # noqa: BLE001
        return False


def _xla_layer_norm_of_stream(s, out_dtype):
    """single_pair_logits_norm as stock XLA evaluates it in stream mode: the provider's XLA statement (reference_layer_norm,
    the 'xla' row) on the f32 sum, with the module's own scale/offset parameters (stock names, f32), output rounded to bf16."""
    import haiku as hk
    from af3_faster._core.kernels.pallas import serve as PS
    C = int(s.shape[-1])

    class _LN(hk.Module):
        def __call__(self, x):
            scale = hk.get_parameter("scale", (C,), F32, init=jnp.ones)
            offset = hk.get_parameter("offset", (C,), F32, init=jnp.zeros)
            return PS.reference_layer_norm(x, scale, offset).astype(out_dtype)

    return _LN(name="single_pair_logits_norm")(s)


def _pair_logit_params(C, H, dtype):
    """(scale, offset) of ``single_pair_logits_norm`` and the weights [C, H] of ``single_pair_logits_projection``, under the stock names."""
    import haiku as hk

    class _LN(hk.Module):
        def __call__(self):
            return hk.get_parameter("scale", (C,), F32, init=jnp.ones), hk.get_parameter("offset", (C,), F32, init=jnp.zeros)

    class _W(hk.Module):
        def __call__(self):
            return hk.get_parameter("weights", (C, H), dtype, init=jnp.zeros)

    s, o = _LN(name="single_pair_logits_norm")()
    return s, o, _W(name="single_pair_logits_projection")()


def _make_pairformer(modules):
    import haiku as hk
    import inspect
    Stock = modules.PairFormerIteration
    hm = modules.hm
    # sokrypton/alphafold3 3.1.x: PairFormerIteration.__call__(..., use_dropout, extra_pair_bias) with a dropout that is always in the
    # graph (an exact identity when off: it consumes one rng key and multiplies by an all-ones mask), and for the OpenFold3 lineage
    # the transition output is multiplied by the pair mask before the residual add.
    FORK = "use_dropout" in inspect.signature(Stock.__call__).parameters

    def _dropout_key():
        if FORK:
            hk.next_rng_key()      # stock _pair_dropout draws one key per site; keep the key stream of the surrounding stack unchanged

    def _masked_transitions(block) -> bool:
        return FORK and block.global_config.model in modules.model_config.MASK_TRANSITIONS

    def _masked(block, pair_mask, delta):
        if _masked_transitions(block):
            delta = delta * pair_mask[..., None].astype(delta.dtype)
        return delta

    class PairFormerIteration(Stock):
        """modules.PairFormerIteration.__call__ verbatim, except each pair update asks for act + delta."""

        def _fork_plain(self, use_dropout, extra_pair_bias) -> bool:
            """sokrypton/alphafold3 3.1.x PairFormerIteration in its plain AF3/OF3 form: no dropout, no extra bias, serial updates."""
            return (FORK and use_dropout is False and extra_pair_bias is None and self.global_config.model != "chai1"
                    and self.with_pair_attention and not self.config.pair_attention.dual_output)

        def __call__(self, act, pair_mask, single_act=None, seq_mask=None, **fork_args):
            use_dropout, extra_pair_bias = fork_args.get("use_dropout", False), fork_args.get("extra_pair_bias")
            # An argument this body does not read (a newer build's, or keep_mask with the build's PAD_KEEP kernels) changes what the
            # iteration computes: the build's own iteration serves that call. (af3_faster.forkargs drops keep_mask while PAD_KEEP is off.)
            newer = sorted(set(fork_args) - {"use_dropout", "extra_pair_bias"})
            if FORK and (newer or not self._fork_plain(use_dropout, extra_pair_bias)):
                _bump("res_fallback", "fork_args:" + ",".join(newer) if newer else "fork_variant")
                return super().__call__(act, pair_mask, single_act, seq_mask, **fork_args)
            num_residues = act.shape[0]
            lg = fused_logits = None
            if _STATE["stream"] and act.dtype == BF16 and _on("PAIRFUSE_RES") and \
                    act.shape[-1] >= int(xcfg.get("PAIRFUSE_RES_MINC", "128")):
                ln_s = self.with_single and _pair_ln_reads_stream(act)
                if _STATE["stream"] == "rounded" and self.with_single and act.ndim == 3 and xcfg.launch("TRANSITION").get("pl"):
                    lg = _pair_logit_params(int(act.shape[-1]), self.config.single_attention.num_head, act.dtype)
                act, s_last = self._pair_stream(act, pair_mask, num_residues, keep_s=ln_s, logits=lg)
                fused_logits, _REQ.out_logits = (_REQ.out_logits if lg is not None else None), None
            else:
                if self.with_single and act.ndim == 3 and xcfg.launch("TRANSITION").get("pl"):
                    # experimental: the pair logits of the single track from the transition's kernel. Their parameters are read here
                    # under the stock names (once: a second module of the same name would get another name).
                    lg = _pair_logit_params(int(act.shape[-1]), self.config.single_attention.num_head, act.dtype)
                act, s_last = self._pair_round(act, pair_mask, num_residues, logits=lg), None
                fused_logits, _REQ.out_logits = (_REQ.out_logits if lg is not None else None), None

            if self.with_single:
                assert self.config.single_attention is not None
                if s_last is None and lg is not None:
                    if fused_logits is not None:
                        _bump("res_used", "pair_logits")
                        pair_logits = fused_logits
                    else:                   # the kernel did not take the request: the same lines in XLA with the parameters already read
                        from af3_faster._core.kernels.pallas import serve as PS
                        ln = PS.reference_layer_norm(act.astype(F32), lg[0], lg[1]).astype(act.dtype)
                        pair_logits = jnp.transpose(jnp.einsum("...a,ah->...h", ln, lg[2]), [2, 0, 1])
                else:
                    if s_last is not None:      # stream mode, XLA-served LayerNorm: stock XLA fuses the residual chain into it (see _pair_ln_reads_stream)
                        ln = _xla_layer_norm_of_stream(s_last, act.dtype)
                    else:
                        ln = hm.LayerNorm(name='single_pair_logits_norm')(act)
                    pair_logits = hm.Linear(self.config.single_attention.num_head, name='single_pair_logits_projection')(ln)
                    pair_logits = jnp.transpose(pair_logits, [2, 0, 1])
                if FORK:
                    attn = modules.diffusion_transformer.self_attention(
                        single_act, seq_mask, pair_logits=pair_logits, config=self.config.single_attention,
                        global_config=self.global_config, name='single_attention_', gate_bias=0.0)
                    single_act = single_act + attn
                    single_act = single_act + modules.TransitionBlock(
                        self.config.single_transition, self.global_config, name='single_transition')(
                            single_act, broadcast_dim=None,
                            mask=(seq_mask if (seq_mask is not None and self.global_config.model in modules.model_config.MASK_TRANSITIONS)
                                  else None))
                else:
                    single_act += modules.diffusion_transformer.self_attention(
                        single_act, seq_mask, pair_logits=pair_logits, config=self.config.single_attention,
                        global_config=self.global_config, name='single_attention_')
                    single_act += modules.TransitionBlock(self.config.single_transition, self.global_config,
                                                          name='single_transition')(single_act, broadcast_dim=None)
                return act, single_act
            return act

        @hk.transparent
        def _pair_round(self, act, pair_mask, num_residues, logits=None):
            _REQ.fallback_seen = False
            act = _residual_call("trimul", lambda: modules.TriangleMultiplication(
                self.config.triangle_multiplication_outgoing, self.global_config,
                name='triangle_multiplication_outgoing')(act, pair_mask), act)
            _dropout_key()
            act = _residual_call("trimul", lambda: modules.TriangleMultiplication(
                self.config.triangle_multiplication_incoming, self.global_config,
                name='triangle_multiplication_incoming')(act, pair_mask), act)
            _dropout_key()
            # A residual folded into a kernel epilogue is always rounded to bf16; a stock XLA add next to another XLA add or an
            # XLA consumer may be fused with excess precision (no intermediate rounding). So the triangle-attention residuals are
            # only folded when the trimul updates before them were folded too (Pallas producers) and the transition after them is
            # a Pallas kernel; otherwise (e.g. cc 8.9: fpf_trimul / mlp_transition) the stock adds are kept.
            fold_att = not _REQ.fallback_seen and _transition_is_pallas(act, self.config.pair_transition.num_intermediate_factor)
            att1 = lambda: modules.GridSelfAttention(  # noqa: E731
                self.config.pair_attention, self.global_config, name='pair_attention1', transpose=False)(act, pair_mask)
            act = _residual_call("triatt", att1, act) if fold_att else act + att1()
            _dropout_key()
            shard = (modules.get_shard_size(num_residues, self.global_config.pair_transition_shard_spec)
                     if self.config.shard_transition_blocks else None)
            att2 = lambda: modules.GridSelfAttention(  # noqa: E731
                self.config.pair_attention, self.global_config, name='pair_attention2', transpose=True)(act, pair_mask)
            if fold_att:
                act = _residual_call("triatt", att2, act)
            else:
                act = act + att2()
            _dropout_key()

            transition_block = modules.TransitionBlock(self.config.pair_transition, self.global_config, name='pair_transition')
            if shard is not None:
                act = act + _masked(self, pair_mask, modules.mapping.sharded_apply(transition_block, shard)(act))
            else:
                # a masked block (OpenFold3 lineage) multiplies its update by the pair mask before the add: the request carries the mask
                act = _residual_call("transition", lambda: transition_block(act), act, mask=(pair_mask if _masked_transitions(self) else None),
                                     logits=logits)

            return act

        @hk.transparent
        def _pair_stream(self, act, pair_mask, num_residues, keep_s=False, logits=None):
            # Stream mode (af3_faster.extra.pairstream): the five updates carry the residual stream S in f32, as stock XLA does on this GPU.
            S = None
            act, S = _stream_update("trimul", lambda: modules.TriangleMultiplication(
                self.config.triangle_multiplication_outgoing, self.global_config,
                name='triangle_multiplication_outgoing')(act, pair_mask), act, S, last=False)
            _dropout_key()
            act, S = _stream_update("trimul", lambda: modules.TriangleMultiplication(
                self.config.triangle_multiplication_incoming, self.global_config,
                name='triangle_multiplication_incoming')(act, pair_mask), act, S, last=False)
            _dropout_key()
            act, S = _stream_update("triatt", lambda: modules.GridSelfAttention(
                self.config.pair_attention, self.global_config, name='pair_attention1', transpose=False)(act, pair_mask), act, S, last=False)
            _dropout_key()
            act, S = _stream_update("triatt", lambda: modules.GridSelfAttention(
                self.config.pair_attention, self.global_config, name='pair_attention2', transpose=True)(act, pair_mask), act, S, last=False)
            _dropout_key()
            transition_block = modules.TransitionBlock(self.config.pair_transition, self.global_config, name='pair_transition')
            shard = (modules.get_shard_size(num_residues, self.global_config.pair_transition_shard_spec)
                     if self.config.shard_transition_blocks else None)
            masked = _masked_transitions(self)
            if shard is not None or (masked and xcfg.get("PAIRFUSE_STREAM_MASKED", "0") != "1"):
                act, S = _stream_update(None, lambda: _masked(self, pair_mask, modules.mapping.sharded_apply(transition_block, shard)(act)
                                                              if shard is not None else transition_block(act)), act, S, last=not keep_s)
            else:
                # PAIRFUSE_STREAM_MASKED=1: a masked block (OpenFold3 lineage) keeps the stream kernel, which applies the pair mask
                act, S = _stream_update("transition", lambda: transition_block(act), act, S, last=not keep_s, logits=logits,
                                        mask=(pair_mask if masked else None))
            return act, (S if keep_s else None)

    PairFormerIteration.__module__ = Stock.__module__
    return Stock, PairFormerIteration


def install() -> bool:
    if _STATE["installed"]:
        return True
    import alphafold3.model.network.modules as modules
    CM, cm_stock, cm_new = _make_trimul()
    FT, ft_stock, ft_new = _make_transition()
    FP, fp_stock, fp_new = _make_triattn()
    pf_stock, pf_new = _make_pairformer(modules)
    TB, tb_stock, tb_new = _make_trimul_block()
    _STATE["stock"] = dict(cm=(CM, cm_stock), ft=(FT, ft_stock), fp=(FP, fp_stock), pf=pf_stock, tb=(TB, tb_stock))
    CM.triangle_multiplication = cm_new
    TB.trimul_block = tb_new
    FT.fused_transition = ft_new
    FP.fused_with_core = fp_new
    FP.RAGGED["triattn"] = _ragged_take
    modules.PairFormerIteration = pf_new
    _STATE["stream"] = _stream_mode()
    _STATE["stream_rebinds"] = []
    if _STATE["stream"]:
        for mod, attr, new in _make_stream():
            _STATE["stream_rebinds"].append((mod, attr, getattr(mod, attr)))
            setattr(mod, attr, new)
    if not _STATE["stream"] and xcfg.launch("TRANSITION").get("pl"):
        # experimental pair logits: the second output leaves the transition's call through the request, as S_k does in stream mode,
        # so the provider's forward-only wrapper (a custom_vjp that only refuses differentiation) is bypassed for that call
        from af3_faster._core.kernels.pallas import serve as SV
        fo_stock = SV.forward_only
        _STATE["stream_rebinds"].append((SV, "forward_only", fo_stock))
        SV.forward_only = lambda fn, row, fallback: fn if (_REQ.kind == "transition" and _REQ.logits is not None) else fo_stock(fn, row, fallback)
    fpf = _make_fpf_prologue()
    if fpf is not None:
        _STATE["stream_rebinds"].append((fpf[0], "prologue", fpf[1]))
        fpf[0].prologue = fpf[2]
    _STATE["installed"] = True
    return True


def uninstall() -> None:
    if not _STATE["installed"]:
        return
    import alphafold3.model.network.modules as modules
    st = _STATE["stock"]
    st["cm"][0].triangle_multiplication = st["cm"][1]
    st["tb"][0].trimul_block = st["tb"][1]
    st["ft"][0].fused_transition = st["ft"][1]
    st["fp"][0].fused_with_core = st["fp"][1]
    st["fp"][0].RAGGED["triattn"] = None
    modules.PairFormerIteration = st["pf"]
    for mod, attr, old in _STATE.get("stream_rebinds", []):
        setattr(mod, attr, old)
    _STATE["installed"] = False


def report() -> dict:
    return {"installed": _STATE["installed"], "mode": _STATE["stream"] or "round", **_STATE["counts"]}
