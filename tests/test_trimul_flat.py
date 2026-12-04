"""trimul_flat: the fused triangle multiplication's prologue and epilogue on tiles of the flat pixel index give what the kit's
kernels give, at pair sizes the tile divides and at sizes it does not, for both equations and with a pair mask."""
import numpy as np
import pytest

jax = pytest.importorskip("jax")
jnp = pytest.importorskip("jax.numpy")

from af3_faster._core.kernels.fpf_pallas import trimul_pallas as K  # noqa: E402
from af3_faster.extra import trimul_flat as TMF  # noqa: E402

C = 32
BF = jnp.bfloat16
EQS = ("ikc,jkc->ijc", "kjc,kic->ijc")


def _inputs(n, seed=0):
    rng = np.random.default_rng(seed)
    bf = lambda *shape, sc=1.0: jnp.asarray(sc * rng.normal(size=shape), BF)
    act = bf(n, n, C)
    mask = np.ones((n, n), np.float32)
    mask[:, n - 2:] = 0.0                                        # two padded tokens: their columns and rows are masked
    mask[n - 2:, :] = 0.0
    f = lambda sc, off: jnp.asarray(off + sc * rng.normal(size=C), jnp.float32)
    p = dict(ln_in_scale=f(0.1, 1.0), ln_in_offset=f(0.1, 0.0), w_proj=bf(C, 2 * C, sc=0.2), w_gate=bf(C, 2 * C, sc=0.2),
             ln_c_scale=f(0.1, 1.0), ln_c_offset=f(0.1, 0.0), w_out=bf(C, C, sc=0.2), w_gl=bf(C, C, sc=0.2))
    return act, jnp.asarray(mask), p


def _f32(a):
    return np.asarray(a.astype(jnp.float32))


def _interpreted(fn, *args, **kw):
    """One of the kit's kernels in Pallas interpret mode (they take no switch for it)."""
    from jax.experimental import pallas as pl
    real = pl.pallas_call

    def call(kernel, *a, **k):
        k.pop("compiler_params", None)
        return real(kernel, *a, interpret=True, **k)

    pl.pallas_call = call
    try:
        return fn(*args, **kw)
    finally:
        pl.pallas_call = real


@pytest.mark.parametrize("n,t,kit_t", [(12, 16, 4), (10, 16, 2), (8, 8, 8), (9, 16, 3)])
def test_flat_kernels_match_the_kits_kernels_in_interpret_mode(n, t, kit_t):
    """12 x 12 pixels on 16-pixel tiles: tiles run across row boundaries, none is short. 10 x 10: the last tile holds 4 pixels.
    8 x 8 on 8: the kit's own tiling. 9 x 9 on 16: the last tile holds one pixel. Reference: the kit's kernels on a tile that divides
    the size."""
    act, mask, p = _inputs(n, seed=n)
    dt = act.dtype
    f32 = jnp.float32
    wpa, wga, wpb, wgb = [w.astype(dt) for w in K.split_glu_weights(p["w_proj"], p["w_gate"])]
    for eq in EQS:
        incoming = eq == EQS[1]
        ref = _interpreted(K.prologue, act, mask.astype(dt), p["ln_in_scale"], p["ln_in_offset"], wpa, wga, wpb, wgb, transpose_out=incoming, t=kit_t)
        new = TMF.prologue(K, act, mask.astype(dt), p["ln_in_scale"], p["ln_in_offset"], wpa, wga, wpb, wgb, transpose_out=incoming, t=t,
                           interpret=True)
        for name, a, b in zip("ab", new, ref):
            np.testing.assert_array_equal(_f32(a), _f32(b), err_msg=f"plane {name} n={n} {eq}")
        tri = jnp.einsum("cik,cjk->cij", *((ref[1], ref[0]) if incoming else ref))
        want = _interpreted(K.epilogue, tri, act, p["ln_in_scale"], p["ln_in_offset"], p["ln_c_scale"], p["ln_c_offset"], p["w_out"], p["w_gl"], t=kit_t)
        got = TMF.epilogue(K, tri, act, p["ln_in_scale"], p["ln_in_offset"], p["ln_c_scale"], p["ln_c_offset"], p["w_out"], p["w_gl"], t=t,
                           interpret=True)
        np.testing.assert_array_equal(_f32(got), _f32(want), err_msg=f"epilogue n={n} {eq}")
        res = TMF.epilogue(K, tri, act, p["ln_in_scale"], p["ln_in_offset"], p["ln_c_scale"], p["ln_c_offset"], p["w_out"], p["w_gl"],
                           residual=True, t=t, interpret=True)
        np.testing.assert_array_equal(_f32(res), _f32((act.astype(f32) + want.astype(f32)).astype(BF)))   # rounded output, float32 add, one rounding
        assert res.shape == act.shape and res.dtype == act.dtype


@pytest.mark.parametrize("n", [10, 12])
def test_the_whole_block_matches_the_kits_block_and_its_reference(n):
    """The module on flat 16-pixel tiles against the kit's module on a dividing tile (same bits) and against the kit's float32
    reference lines (bf16 accuracy), both equations; the residual form is act + that output."""
    act, mask, p = _inputs(n, seed=100 + n)
    for eq in EQS:
        kit = _interpreted(K.triangle_multiplication_fused, act, mask, p, equation=eq, cfg=dict(t1=2, t2=2))
        new = TMF.triangle_multiplication_fused(K, act, mask, p, equation=eq, cfg=dict(t1=16, t2=16), interpret=True)
        np.testing.assert_array_equal(_f32(new), _f32(kit), err_msg=eq)
        ref = K.triangle_multiplication_reference(act, mask, p, equation=eq)
        err = np.abs(_f32(new) - _f32(ref))
        assert err.max() < 0.06 * max(1.0, float(np.abs(_f32(ref)).max())), (eq, float(err.max()))
        res = TMF.triangle_multiplication_fused(K, act, mask, p, equation=eq, cfg=dict(t1=16, t2=16), residual=True, interpret=True)
        np.testing.assert_array_equal(_f32(res), _f32((act.astype(jnp.float32) + kit.astype(jnp.float32)).astype(BF)))


def test_the_rows_block_runs_the_flat_kernels_where_the_kit_would_pad(monkeypatch):
    """The fpf_trimul row's block as pairfuse rebinds it, on the 8.9 table (32-pixel tiles), 12 x 12 pixels: the kit pads the call to
    32 x 32; under PAIR_RAGGED the flat kernels run at 12 x 12 and give the same module output. The residual is folded in on a
    round-mode request and on a stream-family request that wants no running sum back, and left to the caller on one that does."""
    pytest.importorskip("haiku")
    pytest.importorskip("alphafold3.model.network.modules")
    from af3_faster._core.kernels import fpf_pallas_serve as FS
    from af3_faster.extra import pairfuse as PF
    n, cc = 12, "8.9"
    assert FS.kernel_n("trimul", n, cc, BF) == 32 and FS.trimul_cfg(32, cc, None, dtype=BF)["ein"] == "xla"
    act, mask, p = _inputs(n, seed=7)
    monkeypatch.setattr(PF.xcfg, "_PROFILE", {})
    monkeypatch.setenv("AF3_FASTER_PAIR_RAGGED", "1")
    monkeypatch.setenv("AF3_FASTER_PAIRFUSE_INTERPRET", "1")
    monkeypatch.setitem(PF._STATE, "installed", True)
    monkeypatch.setitem(PF._STATE, "counts", dict(PF._STATE["counts"], ragged_trimul=0))
    _, stock, block = PF._make_trimul_block()
    for eq in ("outgoing", "incoming"):
        want = _interpreted(stock, act, mask, p, equation=eq, cc=cc)                 # the kit's way: padded to 32 x 32, sliced back
        summed = (act.astype(jnp.float32) + want.astype(jnp.float32)).astype(BF)
        got = block(act, mask, p, equation=eq, cc=cc)
        np.testing.assert_array_equal(_f32(got), _f32(want), err_msg=eq)
        traced = jax.jit(lambda a: block(a, mask, p, equation=eq, cc=cc))            # a request is taken by a traced call only
        with PF._request("trimul") as r:
            got = traced(act)
            assert r.used
        np.testing.assert_array_equal(_f32(got), _f32(summed), err_msg=f"round request, {eq}")
        traced = jax.jit(lambda a: block(a, mask, p, equation=eq, cc=cc))
        with PF._request("trimul", mode="stream", stream=None, want_s=False, shape=act.shape) as r:
            got = traced(act)
            assert r.used and r.out_s is None
        np.testing.assert_array_equal(_f32(got), _f32(summed), err_msg=f"stream-family request, {eq}")
        traced = jax.jit(lambda a: block(a, mask, p, equation=eq, cc=cc))
        with PF._request("trimul", mode="stream", stream=None, want_s=True, shape=act.shape) as r:   # the caller keeps the float32 sum
            got = traced(act)
            assert not r.used
        np.testing.assert_array_equal(_f32(got), _f32(want), err_msg=f"running-sum request, {eq}")
    assert PF._STATE["counts"]["ragged_trimul"] == 8


def test_the_rows_block_stays_the_kits_everywhere_else(monkeypatch):
    """Setting off, a size the tile divides, float32, biases, an unpadded call, a table with another contraction, pairfuse not
    installed: the kit's block, with the caller's arguments."""
    pytest.importorskip("haiku")
    pytest.importorskip("alphafold3.model.network.modules")
    from af3_faster._core.kernels import fpf_pallas_serve as FS
    from af3_faster.extra import pairfuse as PF
    calls = []
    monkeypatch.setattr(FS, "trimul_block", lambda act, mask, params, **kw: calls.append(kw) or "kit")
    monkeypatch.setattr(PF.xcfg, "_PROFILE", {})
    monkeypatch.setenv("AF3_FASTER_PAIRFUSE_INTERPRET", "1")
    monkeypatch.setitem(PF._STATE, "installed", True)
    monkeypatch.setitem(PF._STATE, "counts", dict(PF._STATE["counts"], ragged_trimul=0))
    block = PF._make_trimul_block()[2]
    act, mask, p = _inputs(12, seed=8)
    big, big_mask, _ = _inputs(32, seed=9)
    flat = lambda **kw: block(act, mask, p, equation="outgoing", **{"cc": "8.9", **kw})
    monkeypatch.setenv("AF3_FASTER_PAIR_RAGGED", "0")
    assert flat() == "kit" and calls[-1] == dict(equation="outgoing", cfg=None, cc="8.9", precision="std", pad=True)
    monkeypatch.setenv("AF3_FASTER_PAIR_RAGGED", "1")
    assert block(big, big_mask, p, equation="outgoing", cc="8.9") == "kit"           # 32-pixel tiles divide 32
    assert block(act.astype(jnp.float32), mask, p, equation="outgoing", cc="8.9", precision="tf32") == "kit"
    assert calls[-1]["precision"] == "tf32"
    assert block(act, mask, dict(p, b_proj=1, b_gate=1, b_out=1, b_gl=1), equation="outgoing", cc="8.9") == "kit"
    assert flat(pad=False) == "kit" and calls[-1]["pad"] is False
    assert flat(cfg=dict(ein="pallas")) == "kit" and calls[-1]["cfg"] == dict(ein="pallas")
    assert block(act, mask, p, equation="ijk", cc="8.9") == "kit"                    # the kit's block names the refusal
    monkeypatch.setitem(PF._STATE, "installed", False)
    assert flat() == "kit"
    assert PF._STATE["counts"]["ragged_trimul"] == 0 and len(calls) == 8
    monkeypatch.setitem(PF._STATE, "installed", True)
    assert flat().shape == act.shape and PF._STATE["counts"]["ragged_trimul"] == 1   # and the size itself under the setting
    monkeypatch.setenv("AF3_FASTER_PAIR_RAGGED", "all")
    assert block(big, big_mask, p, equation="outgoing", cc="8.9").shape == big.shape and len(calls) == 8
