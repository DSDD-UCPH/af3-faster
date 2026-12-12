"""atom_keys on the ColabFold tree: the conditioning terms once per sample and the key window read in place give what the step gave."""
import numpy as np
import pytest

hk = pytest.importorskip("haiku")
jax = pytest.importorskip("jax")
jnp = pytest.importorskip("jax.numpy")
DT = pytest.importorskip("alphafold3.model.network.diffusion_transformer")
model_config = pytest.importorskip("alphafold3.model.model_config")
atom_layout = pytest.importorskip("alphafold3.model.atom_layout.atom_layout")

from test_padding_levers import _windows  # noqa: E402  (AlphaFold 3's key windows and their gather info)

S, Q, K, C, H = 6, 32, 128, 32, 4
NAME = "diffusion_atom_transformer_encoder"


def _ref_attn(q, k, v, mask_q, mask_k, pair_logits, *, scale=None, **_):
    """The kit's ATOM_ATTN kernel in plain JAX: f32 logits, softmax over the window, the mask bias of AlphaFold 3's cross attention, and
    zeros for a subset without any atom (the kernel skips it)."""
    f32 = jnp.float32
    scale = float(q.shape[-1]) ** -0.5 if scale is None else scale
    bias = 1e9 * (mask_q.astype(f32) - 1.0)[:, None, :, None] * (mask_k.astype(f32) - 1.0)[:, None, None, :]
    logits = jnp.einsum("sqhd,skhd->shqk", q.astype(f32) * scale, k.astype(f32)) + pair_logits.astype(f32) + bias
    out = jnp.einsum("shqk,skhd->sqhd", jax.nn.softmax(logits, axis=-1), v.astype(f32))
    out = jnp.where((jnp.max(mask_q, axis=-1) > 0)[:, None, None, None], out, 0.0)
    return out.reshape(out.shape[0], out.shape[1], -1).astype(q.dtype)


@pytest.fixture()
def native(monkeypatch):
    """The ColabFold tree as fast mode leaves it: SAMPLER_BF16, ATOM_ATTN (its kernel replaced by plain JAX: no GPU here) and the kit's
    HOIST_LOGITS through of3_logits_hoist."""
    from af3_faster import compat
    from af3_faster.extra import atom_keys_native as NK
    from af3_faster.extra import atom_window as AW
    from af3_faster.extra import of3_logits_hoist as OH
    from af3_faster.levers import atom_attn as AA
    from af3_faster.levers import hoist_logits as HL
    from af3_faster.levers import sampler_bf16 as SB
    if not (hasattr(DT, "_stack") and compat.native_has_conditioning_only()):
        pytest.skip("not the ColabFold tree")
    if compat.native_precomputes_pair_logits():
        pytest.skip("alphafold3-colabfold 3.1.12 and 3.1.13 precompute the pair logits themselves: HOIST_LOGITS, whose seam these tests drive, is not installed there")
    for name in ("AF3_FASTER_ATOM_KEYS", "AF3_FASTER_ATOM_NATIVE_HOIST"):
        monkeypatch.delenv(name, raising=False)
    SB.install()
    AA.install()
    OH.install()
    kmod = AA._load_kernel()
    monkeypatch.setattr(kmod, "eligible", lambda *a, **k: "")
    monkeypatch.setattr(kmod, "atom_attn", _ref_attn)
    stock_window = AW.atom_attn_window
    monkeypatch.setattr(AW, "atom_attn_window", lambda *a, **k: stock_window(*a, **dict(k, interpret=True)))
    yield NK, HL, SB
    NK.uninstall()
    HL.uninstall()
    for name in OH._STATE.get("shimmed", ()):
        if hasattr(DT, name):
            delattr(DT, name)
    OH._STATE.update(installed=False, shimmed=[])
    AA.uninstall()
    SB.uninstall()


def _run(NK, HL, SB, params=None, model="openfold3", real=150, samples=0):
    cfg = DT.CrossAttTransformer.Config(num_intermediate_factor=2, num_blocks=3)
    cfg.attention.num_head, cfg.attention.key_dim, cfg.attention.value_dim = H, C, C
    gc = model_config.GlobalConfig()
    gc.model = model
    rng = np.random.default_rng(0)
    idx, msk, has_atom = _windows(S, Q, K, real)                     # the first `real` rows of the flat list are atoms
    q2k = atom_layout.GatherInfo(gather_idxs=jnp.asarray(idx), gather_mask=jnp.asarray(msk), input_shape=jnp.asarray((S, Q)))
    qmask = jnp.asarray((np.arange(S * Q) < real).reshape(S, Q), jnp.float32)
    kmask = jnp.asarray(has_atom, jnp.float32)
    act = jnp.asarray(rng.normal(size=((samples, S, Q, C) if samples else (S, Q, C))), jnp.float32) * qmask[..., None]
    qc = jnp.asarray(rng.normal(size=(S, Q, C)), jnp.float32) * qmask[..., None]
    kc = jnp.asarray(np.asarray(qc).reshape(S * Q, C)[idx] * msk[..., None], jnp.float32)
    pair = jnp.asarray(rng.normal(size=(S, Q, K, 8)), jnp.float32)

    def fn(act):
        with SB.scope():
            cat = DT.CrossAttTransformer(cfg, gc, name=NAME)          # one module for both calls, as the head's two calls resolve to one name
            HL._STASH["atom"] = {}
            HL._STASH["pre"] = True                                    # what HL._precompute does around the transformer's precompute call
            NK._PRE["atom_cond"] = {"queries_single_cond": qc, "keys_single_cond": kc, "queries_to_keys": q2k, "keys_mask": kmask}
            try:
                HL._STASH["atom"][NAME] = cat(None, None, None, None, None, None, pair)
            finally:
                HL._STASH.pop("pre", None)
                NK._PRE["atom_cond"] = None
            step = lambda a: cat(a, qmask, q2k, kmask, qc, kc, pair)  # noqa: E731
            return hk.vmap(step, split_rng=False)(act) if samples else step(act)

    f = hk.transform(fn)
    try:
        if params is None:
            params = f.init(jax.random.PRNGKey(0), act)
            keys = iter(jax.random.split(jax.random.PRNGKey(1), 4096))
            # the conditioning projections are zero-initialised: random values, or every site would be the same
            params = jax.tree_util.tree_map(lambda p: 0.3 * jax.random.normal(next(keys), p.shape, p.dtype), params)
        return params, np.asarray(f.apply(params, jax.random.PRNGKey(2), act), np.float32)
    finally:
        HL._STASH.pop("atom", None)


@pytest.mark.parametrize("plan,flat", [("proj", True), ("proj", False), ("ln", True), ("window", True), ("window", False)])
def test_terms_once_per_sample_give_the_steps_result(native, monkeypatch, plan, flat):
    """Both forms of the hoisted step: straight-line code over per-block operands (proj and window, unless switched off) and the layer
    stack with the terms as per-layer inputs (ln, or ATOM_NATIVE_FLAT=0)."""
    NK, HL, SB = native
    monkeypatch.setenv("AF3_FASTER_ATOM_KEYS", plan)
    monkeypatch.setenv("AF3_FASTER_ATOM_NATIVE_FLAT", "1" if flat else "0")
    monkeypatch.setenv("AF3_FASTER_ATOM_NATIVE_HOIST", "0")              # the port as it was: keys per atom, every projection in the step
    assert NK.install() and "hoist" not in NK.report()
    NK._STATE["modes"].clear()
    params, ref = _run(NK, HL, SB)
    assert NK.report()["modes"] == ["proj" if plan == "window" else plan]      # no plan without the hoist: the projected keys are gathered
    NK.uninstall()
    monkeypatch.delenv("AF3_FASTER_ATOM_NATIVE_HOIST")
    assert NK.install()
    NK._STATE["modes"].clear()
    before = dict(NK._STATE["hoist"])
    _, out = _run(NK, HL, SB, params)
    hoist = NK._STATE["hoist"]
    straight = flat and plan != "ln"
    assert hoist["precompute"] == before["precompute"] + 1 and hoist["step"] == before["step"] + 1
    assert hoist["flat"] == before["flat"] + straight
    if straight:                                                              # the loop applies the terms itself: three blocks traced
        assert hoist["aln"] == before["aln"] and hoist["azi"] == before["azi"]
        assert hoist["window"] == before["window"] + 3 * (plan == "window")
    else:                                                                     # one traced block: q, k, transition input; the two gates
        assert hoist["aln"] == before["aln"] + 3 and hoist["azi"] == before["azi"] + 2
        assert hoist["window"] == before["window"] + (plan == "window")
    assert NK.report()["modes"] == [plan]
    assert np.isfinite(out).all() and np.abs(ref).max() > 0.1
    np.testing.assert_allclose(out, ref, rtol=0, atol=2e-2 * np.abs(ref).max())             # same operands; bf16 products in another association at most
    NK.uninstall()


def test_few_atoms_and_the_samplers_vmap(native, monkeypatch):
    """Fewer atoms than one key window (empty key slots point at the last empty row), under hk.vmap with the conditioning shared."""
    NK, HL, SB = native
    monkeypatch.setenv("AF3_FASTER_ATOM_KEYS", "window")
    monkeypatch.setenv("AF3_FASTER_ATOM_NATIVE_HOIST", "0")
    assert NK.install()
    params, ref = _run(NK, HL, SB, real=70, samples=2)
    NK.uninstall()
    monkeypatch.delenv("AF3_FASTER_ATOM_NATIVE_HOIST")
    assert NK.install()
    _, out = _run(NK, HL, SB, params, real=70, samples=2)
    assert out.shape == ref.shape == (2, S, Q, C) and np.isfinite(out).all()
    np.testing.assert_allclose(out, ref, rtol=0, atol=2e-2 * np.abs(ref).max())
    NK.uninstall()


def test_a_call_the_kernel_does_not_serve_keeps_the_gathered_keys(native, monkeypatch):
    """The kernel refuses the shapes: the gathered key path computes its own key terms (the per-atom ones do not fit it); the terms of the
    queries, of the transition input and the two gates are still the hoisted ones."""
    NK, HL, SB = native
    from af3_faster.levers import atom_attn as AA
    monkeypatch.setattr(AA._load_kernel(), "eligible", lambda *a, **k: "refused")
    monkeypatch.setenv("AF3_FASTER_ATOM_NATIVE_HOIST", "0")
    assert NK.install()
    params, ref = _run(NK, HL, SB)
    NK.uninstall()
    monkeypatch.delenv("AF3_FASTER_ATOM_NATIVE_HOIST")
    assert NK.install()
    before, fallbacks = dict(NK._STATE["hoist"]), NK._STATE["fallback"].get("kernel_shape", 0)
    _, out = _run(NK, HL, SB, params)
    hoist = NK._STATE["hoist"]
    assert NK._STATE["fallback"].get("kernel_shape", 0) == fallbacks + 1 and hoist["step"] == before["step"] + 1
    assert hoist["flat_aside"] == before["flat_aside"] + 1 and hoist["flat"] == before["flat"]    # not the straight-line step either
    assert hoist["aln"] == before["aln"] + 2 and hoist["azi"] == before["azi"] + 2          # q and the transition input; not the keys
    np.testing.assert_allclose(out, ref, rtol=0, atol=2e-2 * np.abs(ref).max())
    NK.uninstall()


def test_uninstalled_is_the_tree_as_it_was(native):
    NK, HL, SB = native
    stock = (DT.CrossAttTransformer, DT.cross_attention, DT.adaptive_layernorm, DT.adaptive_zero_init, HL._precompute)
    assert NK.install()
    assert DT.CrossAttTransformer is not stock[0] and HL._precompute is not stock[4]
    NK.uninstall()
    assert (DT.CrossAttTransformer, DT.cross_attention, DT.adaptive_layernorm, DT.adaptive_zero_init, HL._precompute) == stock
