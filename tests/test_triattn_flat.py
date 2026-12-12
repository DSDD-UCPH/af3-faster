"""triattn_flat: the fused triangle-attention block's prologue and epilogue on tiles of the flat pixel index give what the kit's
kernels give, at pair sizes the tile divides and at sizes it does not; the gate takes those other sizes only under the setting."""
import types

import numpy as np
import pytest

jax = pytest.importorskip("jax")
jnp = pytest.importorskip("jax.numpy")

from af3_faster._core.kernels.fpf_pallas import triattn_pallas as A  # noqa: E402
from af3_faster.extra import triattn_flat as TF  # noqa: E402

C, HD, NB = 32, 32, 16
BF = jnp.bfloat16


def _inputs(n, seed=0):
    rng = np.random.default_rng(seed)
    bf = lambda *shape, sc=1.0: jnp.asarray(sc * rng.normal(size=shape), BF)
    act, o = bf(n, n, C), bf(n, n, HD)
    s, off = jnp.asarray(1 + 0.1 * rng.normal(size=C), jnp.float32), jnp.asarray(0.1 * rng.normal(size=C), jnp.float32)
    w = dict(q=bf(C, HD, sc=0.2), k=bf(C, HD, sc=0.2), v=bf(C, HD, sc=0.2), b=bf(C, NB, sc=0.2), g=bf(C, HD, sc=0.2), o=bf(HD, C, sc=0.2))
    return act, o, s, off, w


def _f32(a):
    return np.asarray(a.astype(jnp.float32))


@pytest.mark.parametrize("n,t,kit_t", [(12, 16, 4), (10, 16, 2), (8, 8, 8), (9, 16, 3)])
def test_flat_kernels_match_the_kits_kernels_in_interpret_mode(n, t, kit_t):
    """12 x 12 pixels on 16-pixel tiles: tiles run across row boundaries, none is short. 10 x 10: the last tile holds 4 pixels.
    8 x 8 on 8: the kit's own tiling. 9 x 9 on 16: the last tile holds one pixel. Reference: the kit's kernels on a tile that divides
    the size. (No case with a single, short tile: interpret mode emulates a masked store by writing back what it read, and the masked
    pixels of the transposed variant alias pixel 0, which such a tile also writes. On the GPU a masked store writes nothing.)"""
    act, o, s, off, w = _inputs(n, seed=n)
    for transpose in (False, True):
        new = TF.attn_prologue(A, act, s, off, w["q"], w["k"], w["v"], w["b"], transpose=transpose, t=t, interpret=True)
        ref = _kit_prologue(act, s, off, w, transpose, kit_t)
        for name, a, b in zip("qkvb", new, ref):
            np.testing.assert_array_equal(_f32(a), _f32(b), err_msg=f"{name} n={n} transpose={transpose}")
        ref = _kit_epilogue(o, act, s, off, w, transpose, kit_t)
        new = TF.attn_epilogue(A, o, act, s, off, w["g"], w["o"], transpose=transpose, t=t, interpret=True)
        np.testing.assert_array_equal(_f32(new), _f32(ref))
        res = TF.attn_epilogue(A, o, act, s, off, w["g"], w["o"], transpose=transpose, residual=True, t=t, interpret=True)
        want = (act.astype(jnp.float32) + ref.astype(jnp.float32)).astype(BF)      # the module output rounded, added in float32, rounded once
        np.testing.assert_array_equal(_f32(res), _f32(want))
        assert res.shape == act.shape and res.dtype == act.dtype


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


def _kit_prologue(act, s, off, w, transpose, t):
    return _interpreted(A.attn_prologue, act, s, off, w["q"], w["k"], w["v"], w["b"], transpose=transpose, t=t)


def _kit_epilogue(o, act, s, off, w, transpose, t):
    return _interpreted(A.attn_epilogue, o, act, s, off, w["g"], w["o"], transpose=transpose, t=t)


def test_the_gate_takes_other_sizes_only_under_the_setting(monkeypatch):
    pytest.importorskip("haiku")
    pytest.importorskip("alphafold3.model.network.modules")
    from af3_faster.extra import pairfuse as PF
    from af3_faster.fpf import patch as FP
    monkeypatch.delenv("AF3_FASTER_PAIR_RAGGED", raising=False)
    monkeypatch.setattr(PF.xcfg, "_PROFILE", {})
    monkeypatch.setattr(FP, "CC", "12.0")                                        # a capability with a tile table (the test host may have no GPU)
    assert PF.ragged_mode() == "0"
    for value, mode in (("1", "1"), ("all", "all"), ("0", "0"), ("yes", "0")):
        monkeypatch.setenv("AF3_FASTER_PAIR_RAGGED", value)
        assert PF.ragged_mode() == mode
    monkeypatch.setenv("AF3_FASTER_PAIR_RAGGED", "1")
    act = types.SimpleNamespace(shape=(352, 352, 128), dtype=jnp.dtype(BF))
    mask = types.SimpleNamespace(shape=(352, 352))
    with_core, without = types.SimpleNamespace(triatt_xla_core=lambda *a, **k: None), types.SimpleNamespace()
    assert not FP._served_common(act, mask, "triattn", num_head=4)               # 64-wide tiles do not divide 352
    monkeypatch.setitem(FP.RAGGED, "triattn", None)
    assert not FP._ragged_served(with_core, act, mask, 4)                        # without pairfuse nothing takes the size
    monkeypatch.setitem(FP.RAGGED, "triattn", PF._ragged_take)
    monkeypatch.setitem(PF._STATE, "installed", True)
    monkeypatch.setitem(PF._STATE, "stream", False)
    assert FP._ragged_served(with_core, act, mask, 4)
    assert not FP._ragged_served(without, act, mask, 4)                          # the kit's own attention core needs its blocks to divide the size
    assert not FP._ragged_served(with_core, types.SimpleNamespace(shape=(352, 352, 120), dtype=act.dtype), mask, 4)   # every other test still holds
    assert not FP._ragged_served(with_core, types.SimpleNamespace(shape=(352, 352, 128), dtype=jnp.dtype("float32")), mask, 4)
    monkeypatch.setitem(PF._STATE, "stream", "rounded")                          # the stream family is served too (its residual: fused_with_core)
    assert FP._ragged_served(with_core, act, mask, 4)
    monkeypatch.setitem(PF._STATE, "stream", False)
    monkeypatch.setenv("AF3_FASTER_PAIR_RAGGED", "0")
    assert not FP._ragged_served(with_core, act, mask, 4)


def _block_reference(act, mask, s, off, w, heads, dim, transpose):
    """The fused block's lines with the kit's kernels on a tile that divides the size and the float32 reference attention."""
    n = act.shape[0]
    q, k, v, braw = _kit_prologue(act, s, off, w, transpose, 2)
    bias = jnp.transpose(braw[:, :, :heads], (2, 0, 1))
    if transpose:
        bias = jnp.swapaxes(bias, -1, -2)
    shape = (n, n, heads, dim)
    o = A.reference_attention_bshd(q.reshape(shape), k.reshape(shape), v.reshape(shape), bias, jnp.swapaxes(mask, -1, -2) > 0).astype(BF)
    return _kit_epilogue(o.reshape(n, n, heads * dim), act, s, off, w, transpose, 2)


def test_the_block_runs_the_flat_kernels_at_a_size_the_tiles_do_not_divide(monkeypatch):
    """10 x 10 pixels, 16-pixel tiles, two heads of 16: the block with the attention core handed in gives the kit's lines; the residual
    is folded in on a round-mode request and on a stream-family request that wants no running sum back, and left to the caller on one
    that does; a core that steps aside is replaced by the row-shared kernel, or by the reference lines where that kernel refuses."""
    pytest.importorskip("haiku")
    pytest.importorskip("alphafold3.model.network.modules")
    from af3_faster.extra import pairfuse as PF
    from af3_faster.extra import rowshared_bshd as RB
    n, heads, dim = 10, 2, 16
    act, _, s, off, w = _inputs(n, seed=3)
    mask = jnp.ones((n, n), jnp.float32).at[2, 7].set(0).at[5, :2].set(0)
    kp = dict(ln_scale=s, ln_offset=off, wq_t=w["q"], wk_t=w["k"], wv2=w["v"], wb16=w["b"], wg_t=w["g"], wo=w["o"], H=heads, D=dim)
    cfg = dict(t1=16, t2=16)
    monkeypatch.setattr(PF.xcfg, "_PROFILE", {})
    monkeypatch.setenv("AF3_FASTER_PAIR_RAGGED", "1")
    monkeypatch.setenv("AF3_FASTER_PAIRFUSE_INTERPRET", "1")
    monkeypatch.setitem(PF._STATE, "stream", False)
    monkeypatch.setitem(PF._STATE, "counts", dict(PF._STATE["counts"], ragged=0, ragged_core={}, bshd=0, bshd_aside=0))
    refused = []

    def no_gpu_kernel(*a, **k):                                                  # the row-shared kernel is a GPU kernel
        refused.append(1)
        raise RuntimeError("refused")

    monkeypatch.setattr(RB, "rowshared_attention_bshd", no_gpu_kernel)
    block = PF._make_triattn()[2]
    core = lambda q, k, v, bias, m: A.reference_attention_bshd(q, k, v, bias, m).astype(q.dtype)
    for transpose in (False, True):
        want = _block_reference(act, mask, s, off, w, heads, dim, transpose)
        summed = (act.astype(jnp.float32) + want.astype(jnp.float32)).astype(BF)
        got = block(act, mask, kp, core, transpose=transpose, cfg=cfg)
        np.testing.assert_array_equal(_f32(got), _f32(want), err_msg=f"transpose={transpose}")
        traced = jax.jit(lambda a: block(a, mask, kp, core, transpose=transpose, cfg=cfg))           # a request is taken by a traced call only
        with PF._request("triatt") as r:
            got = traced(act)
            assert r.used
        np.testing.assert_array_equal(_f32(got), _f32(summed), err_msg=f"round request, transpose={transpose}")
        traced = jax.jit(lambda a: block(a, mask, kp, core, transpose=transpose, cfg=cfg))
        with PF._request("triatt", mode="stream", stream=None, want_s=False, shape=act.shape) as r:
            got = traced(act)
            assert r.used and r.out_s is None
        np.testing.assert_array_equal(_f32(got), _f32(summed), err_msg=f"stream-family request, transpose={transpose}")
        traced = jax.jit(lambda a: block(a, mask, kp, core, transpose=transpose, cfg=cfg))
        with PF._request("triatt", mode="stream", stream=None, want_s=True, shape=act.shape) as r:   # the caller keeps the float32 sum
            got = traced(act)
            assert not r.used
        np.testing.assert_array_equal(_f32(got), _f32(want), err_msg=f"running-sum request, transpose={transpose}")
        aside = block(act, mask, kp, lambda *a: None, transpose=transpose, cfg=cfg)
        np.testing.assert_array_equal(_f32(aside), _f32(want), err_msg=f"core aside, transpose={transpose}")
    assert PF._STATE["counts"]["ragged"] == 10 and PF._STATE["counts"]["ragged_core"] == {"reference": 2} and len(refused) == 2
    monkeypatch.setattr(RB, "rowshared_attention_bshd", lambda q, k, v, bias, m: core(q, k, v, bias, m))
    block = PF._make_triattn()[2]
    aside = block(act, mask, kp, lambda *a: None, transpose=False, cfg=cfg)
    np.testing.assert_array_equal(_f32(aside), _f32(_block_reference(act, mask, s, off, w, heads, dim, False)))
    assert PF._STATE["counts"]["ragged_core"] == {"reference": 2, "rowshared": 1}


def test_the_profile_switches_the_other_sizes_on_where_they_were_measured():
    from af3_faster import profiles
    table = profiles.load({})
    on = {cc for cc, e in table["compute_capability"].items() if (e.get("settings") or {}).get("PAIR_RAGGED") == "1"}
    has = lambda name: {cc for cc, e in table["compute_capability"].items() if (e.get("settings") or {}).get(name) == "1"}  # noqa: E731
    # RTX 5090 / RTX 5080, RTX 4090 / RTX 4070 SUPER and RTX 3090 Ti: all three settings. NVIDIA GB10 (12.1): not DITGEMM_RAGGED, it has
    # no dit_gemm table; DITATTN_RAGGED acts from 640 tokens there, where its dit_rowshared starts (buckets 672 and 736)
    assert on == has("DITATTN_RAGGED") == {"8.6", "8.9", "12.0", "12.1"} and has("DITGEMM_RAGGED") == on - {"12.1"}
    for name in ("DITGEMM_RAGGED", "DITATTN_RAGGED"):
        assert name not in table["defaults"]["settings"]
    assert "dit_gemm" not in table["compute_capability"]["12.1"] and table["compute_capability"]["12.1"]["settings"]["DIT_MIN_TOKENS"] == "640"
    assert "PAIR_RAGGED" not in table["defaults"]["settings"]
    for cc in on:
        e = table["compute_capability"][cc]
        need = {"12.1": ("evidence_buckets_32_to_512", "evidence_buckets_544_to_736"), "8.6": ("evidence_buckets_32_to_512",)}.get(cc, ("evidence_between_64",))
        assert all(e.get(k) for k in need), cc
