"""dit_cond_merge: one GEMM for the conditioning projections of all diffusion-transformer blocks gives what the per-block projections give."""
import numpy as np
import pytest

hk = pytest.importorskip("haiku")
jax = pytest.importorskip("jax")
jnp = pytest.importorskip("jax.numpy")
DT = pytest.importorskip("alphafold3.model.network.diffusion_transformer")
DH = pytest.importorskip("alphafold3.model.network.diffusion_head")
model_config = pytest.importorskip("alphafold3.model.model_config")

N, CH, COND, PAIR = 12, 32, 24, 8


@pytest.fixture()
def levers(monkeypatch):
    """The kit's diffusion hoist and SAMPLER_BF16, as fast mode installs them on the google-deepmind tree; undone afterwards."""
    from af3_faster.extra import dit_cond_merge as CM
    from af3_faster.fpf import diffusion_hoist as FH
    from af3_faster.levers import sampler_bf16 as SB
    if not hasattr(DT.Transformer, "Config") or "global_config" in DT.adaptive_layernorm.__code__.co_varnames:
        pytest.skip("not the google-deepmind 3.0.x tree")
    FH.install()
    SB.install()
    yield CM, FH, SB
    CM.uninstall()
    SB.uninstall()
    FH.uninstall()


def _run(CM, FH, SB, params=None):
    cfg = DT.Transformer.Config(num_blocks=6, super_block_size=2, num_intermediate_factor=2)
    cfg.attention.num_head = 4
    gc = model_config.GlobalConfig()
    rng = np.random.default_rng(0)
    act = jnp.asarray(rng.normal(size=(N, CH)), jnp.float32)
    cond = jnp.asarray(rng.normal(size=(N, COND)), jnp.float32)
    pair = jnp.asarray(rng.normal(size=(N, N, PAIR)), jnp.float32)
    mask = jnp.ones((N,), jnp.float32)

    def fn(act, cond, pair):
        CM._CTX.update(channels=CH, cond_spec=jax.ShapeDtypeStruct((1, COND), jnp.float32))
        with SB.scope():
            tr = FH.HoistTransformer(cfg, gc)
            pre = tr(None, None, None, pair, mode="precompute")
            return tr(act, mask, cond, pair, mode="step", pair_logits_pre=pre)

    f = hk.transform(fn)
    if params is None:
        params = f.init(jax.random.PRNGKey(0), act, cond, pair)
        keys = iter(jax.random.split(jax.random.PRNGKey(1), 4096))
        # the conditioning projections are zero-initialised: random values, or every site would be the same
        params = jax.tree_util.tree_map(lambda p: 0.3 * jax.random.normal(next(keys), p.shape, p.dtype), params)
    return params, np.asarray(f.apply(params, jax.random.PRNGKey(2), act, cond, pair), np.float32)


def test_merged_projection_matches_the_per_block_projections(levers, monkeypatch):
    CM, FH, SB = levers
    params, ref = _run(CM, FH, SB)
    assert CM.install() is True
    before = dict(CM._STATE["traced"])
    _, out = _run(CM, FH, SB, params)
    traced = CM._STATE["traced"]
    assert traced["precompute"] == before["precompute"] + 1 and traced["step"] == before["step"] + 1
    assert traced["aln"] == before["aln"] + 2                             # the attention and the transition site; the stacks are loops here, so one block is traced
    assert np.isfinite(out).all() and np.abs(ref).max() > 0.1
    # bf16 operands in both; the merged matrix rounds gain * weights where the per-block path rounds gain * normalised conditioning
    assert np.abs(out - ref).max() < 0.05 * np.abs(ref).max(), np.abs(out - ref).max()
    CM.uninstall()
    _, again = _run(CM, FH, SB, params)
    np.testing.assert_array_equal(again, ref)                             # uninstalled: the per-block program, bit for bit


def test_under_the_samplers_vmap_with_the_layer_stacks_unrolled(levers):
    """The sampler's form: hk.vmap over the samples with the conditioning shared, the stacks unrolled (the block index is static)."""
    CM, FH, SB = levers
    cfg = DT.Transformer.Config(num_blocks=4, super_block_size=2, num_intermediate_factor=2)
    cfg.attention.num_head = 4
    gc = model_config.GlobalConfig()
    rng = np.random.default_rng(3)
    act = jnp.asarray(rng.normal(size=(3, N, CH)), jnp.float32)
    cond = jnp.asarray(rng.normal(size=(N, COND)), jnp.float32)
    pair = jnp.asarray(rng.normal(size=(N, N, PAIR)), jnp.float32)
    mask = jnp.ones((N,), jnp.float32)
    stock_ls = hk.experimental.layer_stack

    def fn(act, cond, pair):
        CM._CTX.update(channels=CH, cond_spec=jax.ShapeDtypeStruct((1, COND), jnp.float32))
        with SB.scope():
            tr = FH.HoistTransformer(cfg, gc)
            pre = tr(None, None, None, pair, mode="precompute")
            return hk.vmap(lambda a: tr(a, mask, cond, pair, mode="step", pair_logits_pre=pre), split_rng=False)(act)

    f = hk.transform(fn)
    params = f.init(jax.random.PRNGKey(0), act, cond, pair)
    keys = iter(jax.random.split(jax.random.PRNGKey(1), 4096))
    params = jax.tree_util.tree_map(lambda p: 0.3 * jax.random.normal(next(keys), p.shape, p.dtype), params)
    try:
        hk.experimental.layer_stack = lambda n, *a, **k: stock_ls(n, *a, **dict(k, unroll=int(n)))
        ref = np.asarray(f.apply(params, jax.random.PRNGKey(2), act, cond, pair), np.float32)
        assert CM.install() is True
        before = dict(CM._STATE["traced"])
        out = np.asarray(f.apply(params, jax.random.PRNGKey(2), act, cond, pair), np.float32)
    finally:
        hk.experimental.layer_stack = stock_ls
    assert CM._STATE["traced"]["step"] == before["step"] + 1
    assert out.shape == ref.shape and np.abs(out - ref).max() < 0.05 * np.abs(ref).max(), np.abs(out - ref).max()


def test_a_wrong_block_order_would_be_seen(levers):
    """The check above has teeth: with the blocks' terms reversed the output moves by far more than the tolerance."""
    CM, FH, SB = levers
    params, ref = _run(CM, FH, SB)
    CM.install()
    stock = jax.lax.dynamic_index_in_dim
    try:
        jax.lax.dynamic_index_in_dim = lambda x, i, axis=0, keepdims=True: stock(x, x.shape[axis] - 1 - i, axis=axis, keepdims=keepdims)
        _, out = _run(CM, FH, SB, params)
    finally:
        jax.lax.dynamic_index_in_dim = stock
    assert np.abs(out - ref).max() > 0.2 * np.abs(ref).max()


def test_steps_aside_above_its_token_bound(levers, monkeypatch):
    CM, FH, SB = levers
    monkeypatch.setenv("AF3_FASTER_COND_MERGE_MAX_TOKENS", str(N - 1))
    params, ref = _run(CM, FH, SB)
    CM.install()
    before = dict(CM._STATE["traced"])
    _, out = _run(CM, FH, SB, params)
    assert CM._STATE["traced"]["skipped_size"] == before["skipped_size"] + 1 and CM._STATE["traced"]["step"] == before["step"]
    np.testing.assert_array_equal(out, ref)


# ------------------------------------------------------------------------------------------------ the ColabFold tree (OpenFold3 weights)
@pytest.fixture()
def native(monkeypatch):
    """The ColabFold tree as fast mode leaves it for OpenFold3 weights: SAMPLER_BF16 and the kit's HOIST_LOGITS (through of3_logits_hoist)."""
    from af3_faster import compat
    from af3_faster.extra import dit_cond_merge as CM
    from af3_faster.extra import of3_logits_hoist as OH
    from af3_faster.levers import hoist_logits as HL
    from af3_faster.levers import sampler_bf16 as SB
    if not (hasattr(DT, "_stack") and compat.native_has_conditioning_only()):
        pytest.skip("not the ColabFold tree")
    if compat.native_precomputes_pair_logits():
        pytest.skip("alphafold3-colabfold 3.1.12 and 3.1.13 precompute the pair logits themselves: HOIST_LOGITS, whose seam these tests drive, is not installed there")
    monkeypatch.delenv("AF3_FASTER_COND_MERGE_MAX_TOKENS", raising=False)
    SB.install()
    OH.install()
    yield CM, HL, SB
    CM.uninstall()
    HL.uninstall()
    for name in OH._STATE.get("shimmed", ()):
        if hasattr(DT, name):
            delattr(DT, name)
    OH._STATE.update(installed=False, shimmed=[])
    SB.uninstall()


def _native_run(CM, HL, SB, params=None, model="openfold3", samples=0, unroll=False):
    cfg = DT.Transformer.Config(num_blocks=6, super_block_size=2, num_intermediate_factor=2)
    cfg.attention.num_head = 4
    gc = model_config.GlobalConfig()
    gc.model = model
    rng = np.random.default_rng(0)
    act = jnp.asarray(rng.normal(size=((samples, N, CH) if samples else (N, CH))), jnp.float32)
    cond = jnp.asarray(rng.normal(size=(N, COND)), jnp.float32)
    pair = jnp.asarray(rng.normal(size=(N, N, PAIR)), jnp.float32)
    mask = jnp.ones((N,), jnp.float32)
    stock_ls = hk.experimental.layer_stack

    def fn(act, cond, pair):
        CM._CTX.update(channels=CH, cond_spec=jax.ShapeDtypeStruct((1, COND), jnp.float32))
        with SB.scope():
            tr = DT.Transformer(cfg, gc)                      # one module for both calls, as the head's two calls resolve to one name
            HL._STASH.pop("token", None)
            HL._STASH["pre"] = True                           # what HL._precompute does around the transformer's precompute call
            try:
                HL._STASH["token"] = tr(None, None, None, pair) if compat_per_block(gc) else None
            finally:
                HL._STASH.pop("pre", None)
            if samples:
                return hk.vmap(lambda a: tr(a, mask, cond, pair), split_rng=False)(act)
            return tr(act, mask, cond, pair)

    f = hk.transform(fn)
    try:
        if unroll:
            hk.experimental.layer_stack = lambda n, *a, **k: stock_ls(n, *a, **dict(k, unroll=int(n)))
        if params is None:
            params = f.init(jax.random.PRNGKey(0), act, cond, pair)
            keys = iter(jax.random.split(jax.random.PRNGKey(1), 4096))
            params = jax.tree_util.tree_map(lambda p: 0.3 * jax.random.normal(next(keys), p.shape, p.dtype), params)
        return params, np.asarray(f.apply(params, jax.random.PRNGKey(2), act, cond, pair), np.float32)
    finally:
        hk.experimental.layer_stack = stock_ls
        HL._STASH.pop("token", None)


def compat_per_block(gc):
    from af3_faster import compat
    return compat.per_block_pair_ln(gc)


def test_native_merged_projection_matches_the_per_block_projections(native):
    CM, HL, SB = native
    params, ref = _native_run(CM, HL, SB)
    assert CM.install() is True and CM.report().get("native") is True
    before = dict(CM._STATE["traced"])
    _, out = _native_run(CM, HL, SB, params)
    traced = CM._STATE["traced"]
    assert traced["precompute"] == before["precompute"] + 1 and traced["step"] == before["step"] + 1
    assert traced["aln"] == before["aln"] + 2                             # the attention and the transition site of the one traced block
    assert np.isfinite(out).all() and np.abs(ref).max() > 0.1
    assert np.abs(out - ref).max() < 0.05 * np.abs(ref).max(), np.abs(out - ref).max()
    CM.uninstall()
    _, again = _native_run(CM, HL, SB, params)
    np.testing.assert_array_equal(again, ref)                             # uninstalled: the kit's step, bit for bit


def test_native_under_the_samplers_vmap_with_the_layer_stacks_unrolled(native):
    CM, HL, SB = native
    params, ref = _native_run(CM, HL, SB, samples=3, unroll=True)
    assert CM.install() is True
    before = dict(CM._STATE["traced"])
    _, out = _native_run(CM, HL, SB, params, samples=3, unroll=True)
    assert CM._STATE["traced"]["step"] == before["step"] + 1
    assert out.shape == ref.shape and np.abs(out - ref).max() < 0.05 * np.abs(ref).max(), np.abs(out - ref).max()


def test_native_a_wrong_block_order_would_be_seen(native):
    CM, HL, SB = native
    params, ref = _native_run(CM, HL, SB)
    CM.install()
    stock = jax.lax.dynamic_index_in_dim
    try:
        # reverse only the conditioning terms (bf16): the logits stash is float32 and keeps its order
        jax.lax.dynamic_index_in_dim = lambda x, i, axis=0, keepdims=True: stock(
            x, (x.shape[axis] - 1 - i) if x.dtype == jnp.bfloat16 else i, axis=axis, keepdims=keepdims)
        _, out = _native_run(CM, HL, SB, params)
    finally:
        jax.lax.dynamic_index_in_dim = stock
    assert np.abs(out - ref).max() > 0.2 * np.abs(ref).max()


def test_native_steps_aside_for_other_models_and_above_its_bound(native, monkeypatch):
    CM, HL, SB = native
    # AlphaFold 3 weights on this tree: one pair LayerNorm for all blocks, the kit's hoist does not serve it and neither does this lever
    params, ref = _native_run(CM, HL, SB, model="alphafold3")
    CM.install()
    before = dict(CM._STATE["traced"])
    _, out = _native_run(CM, HL, SB, params, model="alphafold3")
    assert CM._STATE["traced"] == before
    np.testing.assert_array_equal(out, ref)
    CM.uninstall()
    monkeypatch.setenv("AF3_FASTER_COND_MERGE_MAX_TOKENS", str(N - 1))
    params, ref = _native_run(CM, HL, SB)
    CM.install()
    before = dict(CM._STATE["traced"])
    _, out = _native_run(CM, HL, SB, params)
    assert CM._STATE["traced"]["skipped_size"] == before["skipped_size"] + 1 and CM._STATE["traced"]["step"] == before["step"]
    np.testing.assert_array_equal(out, ref)
