"""dit_flat: the token transformer's step over operands prepared once per sample gives what the layer stack gives (ColabFold tree)."""
import numpy as np
import pytest

hk = pytest.importorskip("haiku")
jax = pytest.importorskip("jax")
jnp = pytest.importorskip("jax.numpy")
DT = pytest.importorskip("alphafold3.model.network.diffusion_transformer")
model_config = pytest.importorskip("alphafold3.model.model_config")

N, CH, COND, PAIR = 12, 32, 24, 8


@pytest.fixture()
def native(monkeypatch):
    """The ColabFold tree as fast mode leaves it for OpenFold3 weights: SAMPLER_BF16, DATTN (no GPU here: its core steps aside and the
    stock statement serves) and the kit's HOIST_LOGITS through of3_logits_hoist."""
    from af3_faster import compat
    from af3_faster.extra import dit_flat as FL
    from af3_faster.extra import of3_logits_hoist as OH
    from af3_faster.levers import dattn as DA
    from af3_faster.levers import hoist_logits as HL
    from af3_faster.levers import sampler_bf16 as SB
    if not (hasattr(DT, "_stack") and compat.native_has_conditioning_only()):
        pytest.skip("not the ColabFold tree")
    if compat.native_precomputes_pair_logits():
        pytest.skip("alphafold3-colabfold 3.1.12 and 3.1.13 precompute the pair logits themselves: HOIST_LOGITS, whose seam these tests drive, is not installed there")
    for name in ("AF3_FASTER_DIT_FLAT_MAX_TOKENS", "AF3_FASTER_DIT_FLAT_LOGITS_GB", "AF3_FASTER_LAUNCH_DITGEMM"):
        monkeypatch.delenv(name, raising=False)
    SB.install()
    DA.install()
    OH.install()
    yield FL, HL, SB
    FL.uninstall()
    HL.uninstall()
    for name in OH._STATE.get("shimmed", ()):
        if hasattr(DT, name):
            delattr(DT, name)
    OH._STATE.update(installed=False, shimmed=[])
    DA.uninstall()
    SB.uninstall()


def _run(FL, HL, SB, params=None, model="openfold3", samples=0, blocks=6):
    from af3_faster import compat
    cfg = DT.Transformer.Config(num_blocks=blocks, super_block_size=2, num_intermediate_factor=2)
    cfg.attention.num_head = 4
    gc = model_config.GlobalConfig()
    gc.model = model
    rng = np.random.default_rng(0)
    act = jnp.asarray(rng.normal(size=((samples, N, CH) if samples else (N, CH))), jnp.float32)
    cond = jnp.asarray(rng.normal(size=(N, COND)), jnp.float32)
    pair = jnp.asarray(rng.normal(size=(N, N, PAIR)), jnp.float32)
    mask = jnp.asarray([1.0] * (N - 2) + [0.0] * 2, jnp.float32)          # two padded tokens: the key mask and OpenFold3's transition mask

    def fn(act, cond, pair):
        FL._CTX.update(channels=CH, cond_spec=jax.ShapeDtypeStruct((1, COND), jnp.float32))
        with SB.scope():
            tr = DT.Transformer(cfg, gc)                      # one module for both calls, as the head's two calls resolve to one name
            HL._STASH.pop("token", None)
            HL._STASH["pre"] = True                           # what HL._precompute does around the transformer's precompute call
            try:
                HL._STASH["token"] = tr(None, None, None, pair) if compat.per_block_pair_ln(gc) else None
            finally:
                HL._STASH.pop("pre", None)
            if samples:
                return hk.vmap(lambda a: tr(a, mask, cond, pair), split_rng=False)(act)
            return tr(act, mask, cond, pair)

    f = hk.transform(fn)
    try:
        if params is None:
            params = f.init(jax.random.PRNGKey(0), act, cond, pair)
            keys = iter(jax.random.split(jax.random.PRNGKey(1), 4096))
            # the conditioning projections are zero-initialised: random values, or every site would be the same
            params = jax.tree_util.tree_map(lambda p: 0.3 * jax.random.normal(next(keys), p.shape, p.dtype), params)
        return params, np.asarray(f.apply(params, jax.random.PRNGKey(2), act, cond, pair), np.float32)
    finally:
        HL._STASH.pop("token", None)


def test_the_seam_is_found_behind_a_subclass_that_hides_the_heads_signature(native, monkeypatch):
    """In a real run diffusion_unroll's head subclass (``*args, **kwargs``) is installed before the kit's hoist: the head as it is
    rebound no longer shows ``conditioning_only``. The levers that build on the per-sample precompute must still find it."""
    FL, HL, SB = native
    from af3_faster import compat
    from af3_faster.extra import atom_keys_native as NK
    from af3_faster.extra import dit_cond_merge as CM
    from af3_faster.extra import of3_logits_hoist as OH
    from af3_faster.levers import atom_attn as AA
    from alphafold3.model.network import diffusion_head as DH

    class Hiding(DH.DiffusionHead):
        def __call__(self, *args, **kwargs):
            return super().__call__(*args, **kwargs)

    monkeypatch.setattr(DH, "DiffusionHead", Hiding)
    assert not compat.native_has_conditioning_only() and OH.native_seam() is HL
    AA.install()
    try:
        assert CM.install() is True and CM.report().get("native") is True
        assert FL.install() is True
        assert NK.install() is True and NK._STATE["hoist_seam"] is True
    finally:
        NK.uninstall()
        FL.uninstall()
        CM.uninstall()
        AA.uninstall()
    HL.uninstall()
    assert OH.native_seam() is None                                      # without the kit's hoist there is no precompute to add to


def test_flat_step_matches_the_layer_stack(native):
    FL, HL, SB = native
    params, ref = _run(FL, HL, SB)
    assert FL.install() is True
    before = dict(FL._STATE["traced"])
    _, out = _run(FL, HL, SB, params)
    traced = FL._STATE["traced"]
    assert traced["precompute"] == before["precompute"] + 1 and traced["step"] == before["step"] + 1
    assert traced["blocks"] == before["blocks"] + 6 and traced["logits_from_stash"] == before["logits_from_stash"]
    assert np.isfinite(out).all() and np.abs(ref).max() > 0.1
    # bf16 operands in both; the conditioning projections are two products here where the stack makes one per site
    assert np.abs(out - ref).max() < 0.05 * np.abs(ref).max(), np.abs(out - ref).max()
    FL.uninstall()
    _, again = _run(FL, HL, SB, params)
    np.testing.assert_array_equal(again, ref)                             # uninstalled: the layer stack, bit for bit


def test_flat_step_under_the_samplers_vmap(native):
    FL, HL, SB = native
    params, ref = _run(FL, HL, SB, samples=3)
    assert FL.install() is True
    before = dict(FL._STATE["traced"])
    _, out = _run(FL, HL, SB, params, samples=3)
    assert FL._STATE["traced"]["step"] == before["step"] + 1
    assert out.shape == ref.shape == (3, N, CH) and np.abs(out - ref).max() < 0.05 * np.abs(ref).max(), np.abs(out - ref).max()


@pytest.mark.parametrize("operand", ["qkvg", "out", "glu", "trans", "cond_b", "zero_b", "logits_list"])
def test_a_wrong_block_order_would_be_seen(native, monkeypatch, operand):
    """The check above has teeth for every prepared operand: with one of them handed to the blocks in reverse order the output moves
    by far more than the tolerance."""
    FL, HL, SB = native
    params, ref = _run(FL, HL, SB)
    FL.install()
    stock_pop = HL._STASH.pop

    class Reversing(dict):
        """HL._STASH with one prepared operand reversed between the precompute and the step."""
        def pop(self, key, *default):
            if key == "pre" and FL._PREP.get("prep") is not None and not FL._PREP["prep"].get("_reversed"):
                FL._PREP["prep"][operand] = list(reversed(FL._PREP["prep"][operand]))
                FL._PREP["prep"]["_reversed"] = True
            return dict.pop(self, key, *default)

    monkeypatch.setattr(HL, "_STASH", Reversing(HL._STASH))
    _, out = _run(FL, HL, SB, params)
    assert stock_pop is not None and np.abs(out - ref).max() > 0.1 * np.abs(ref).max(), (operand, np.abs(out - ref).max() / np.abs(ref).max())   # twice the tolerance


def test_logits_read_from_the_stash_when_a_second_copy_is_too_large(native, monkeypatch):
    FL, HL, SB = native
    FL.install()
    params, listed = _run(FL, HL, SB)
    FL.uninstall()
    monkeypatch.setenv("AF3_FASTER_DIT_FLAT_LOGITS_GB", "0")
    FL.install()
    before = dict(FL._STATE["traced"])
    _, stashed = _run(FL, HL, SB, params)
    assert FL._STATE["traced"]["logits_from_stash"] == before["logits_from_stash"] + 1 and FL._STATE["traced"]["step"] == before["step"] + 1
    np.testing.assert_array_equal(stashed, listed)                        # the same values, copied at another time


def test_steps_aside_for_other_models_and_above_its_bound(native, monkeypatch):
    FL, HL, SB = native
    # AlphaFold 3 weights on this tree: one pair LayerNorm for all blocks, the kit's hoist does not serve it and neither does this lever
    params, ref = _run(FL, HL, SB, model="alphafold3")
    FL.install()
    before = dict(FL._STATE["traced"])
    _, out = _run(FL, HL, SB, params, model="alphafold3")
    assert FL._STATE["traced"] == before
    np.testing.assert_array_equal(out, ref)
    FL.uninstall()
    monkeypatch.setenv("AF3_FASTER_DIT_FLAT_MAX_TOKENS", str(N - 1))
    params, ref = _run(FL, HL, SB)
    FL.install()
    before = dict(FL._STATE["traced"])
    _, out = _run(FL, HL, SB, params)
    assert FL._STATE["traced"]["skipped_size"] == before["skipped_size"] + 1 and FL._STATE["traced"]["step"] == before["step"]
    np.testing.assert_array_equal(out, ref)


def test_steps_aside_where_the_stash_needs_offsets_of_two_to_the_32(native, monkeypatch):
    """24 blocks x 16 heads of float32 logits: block 23 starts at 2^32 bytes from 1709 tokens. The precompute sees the size from the pair
    conditioning; here the stash is replaced by a stand-in of that shape (nothing that large is allocated)."""
    FL, HL, SB = native
    FL.install()

    class Shape:
        def __init__(self, shape, dtype=jnp.float32):
            self.shape, self.dtype = shape, jnp.dtype(dtype)

    seen = {}
    kit = DT.Transformer.__mro__[1]                              # the kit's transformer, which this lever's class calls through super()
    monkeypatch.setattr(kit, "__call__", lambda self, *a, **k: seen.setdefault("logits", Shape((12, 2, 16, 1709, 1709))))
    cfg = DT.Transformer.Config(num_blocks=24, super_block_size=2, num_intermediate_factor=2)
    cfg.attention.num_head = 16
    gc = model_config.GlobalConfig()
    gc.model = "openfold3"
    before = dict(FL._STATE["traced"])

    def fn():
        FL._CTX.update(channels=CH, cond_spec=jax.ShapeDtypeStruct((1, COND), jnp.float32))
        HL._STASH["pre"] = True
        try:
            out = DT.Transformer(cfg, gc)(None, None, None, Shape((1709, 1709, PAIR)))
        finally:
            HL._STASH.pop("pre", None)
        assert out is seen["logits"]
        return jnp.zeros(())

    hk.transform(fn).init(jax.random.PRNGKey(0))
    traced = FL._STATE["traced"]
    assert traced.get("skipped_offset", 0) == before.get("skipped_offset", 0) + 1 and traced["precompute"] == before["precompute"]
    assert FL._PREP.get("prep") is None


# ------------------------------------------------------------------------------------------------ the google-deepmind tree (AlphaFold 3 weights)

@pytest.fixture()
def hoisted(monkeypatch):
    """The google-deepmind tree as fast mode leaves it: the kit's diffusion hoist, SAMPLER_BF16 and DATTN (no GPU here: its core steps
    aside and the stock statement serves); undone afterwards."""
    from af3_faster.extra import dit_flat as FL
    from af3_faster.fpf import diffusion_hoist as FH
    from af3_faster.levers import dattn as DA
    from af3_faster.levers import sampler_bf16 as SB
    if not hasattr(DT.Transformer, "Config") or "global_config" in DT.adaptive_layernorm.__code__.co_varnames:
        pytest.skip("not the google-deepmind 3.0.x tree")
    for name in ("AF3_FASTER_DIT_FLAT_MAX_TOKENS", "AF3_FASTER_DIT_FLAT_LOGITS_GB", "AF3_FASTER_LAUNCH_DITGEMM"):
        monkeypatch.delenv(name, raising=False)
    FH.install()
    SB.install()
    DA.install()
    yield FL, FH, SB
    FL.uninstall()
    DA.uninstall()
    SB.uninstall()
    FH.uninstall()


def _hoisted_run(FL, FH, SB, params=None, samples=0, blocks=6, between=None, unroll=False):
    """The kit's hoisted transformer as its head calls it: precompute once, then the step (under the sampler's vmap with ``samples``).
    ``between(pre)`` sees what the precompute handed to the step; ``unroll`` unrolls every layer stack, as diffusion_unroll does."""
    cfg = DT.Transformer.Config(num_blocks=blocks, super_block_size=2, num_intermediate_factor=2)
    cfg.attention.num_head = 4
    gc = model_config.GlobalConfig()
    rng = np.random.default_rng(0)
    act = jnp.asarray(rng.normal(size=((samples, N, CH) if samples else (N, CH))), jnp.float32)
    cond = jnp.asarray(rng.normal(size=(N, COND)), jnp.float32)
    pair = jnp.asarray(rng.normal(size=(N, N, PAIR)), jnp.float32)
    mask = jnp.asarray([1.0] * (N - 2) + [0.0] * 2, jnp.float32)          # two padded tokens: the key mask

    def fn(act, cond, pair):
        FL._CTX.update(channels=CH, cond_spec=jax.ShapeDtypeStruct((1, COND), jnp.float32))
        with SB.scope():
            tr = FH.HoistTransformer(cfg, gc)
            pre = tr(None, None, None, pair, mode="precompute")
            if between is not None:
                between(pre)
            if samples:
                return hk.vmap(lambda a: tr(a, mask, cond, pair, mode="step", pair_logits_pre=pre), split_rng=False)(act)
            return tr(act, mask, cond, pair, mode="step", pair_logits_pre=pre)

    f = hk.transform(fn)
    stock_ls = hk.experimental.layer_stack
    try:
        if unroll:
            hk.experimental.layer_stack = lambda n, *a, **k: stock_ls(n, *a, **dict(k, unroll=int(n)))
        if params is None:
            params = f.init(jax.random.PRNGKey(0), act, cond, pair)
            keys = iter(jax.random.split(jax.random.PRNGKey(1), 4096))
            # the conditioning projections are zero-initialised: random values, or every site would be the same
            params = jax.tree_util.tree_map(lambda p: 0.3 * jax.random.normal(next(keys), p.shape, p.dtype), params)
        return params, np.asarray(f.apply(params, jax.random.PRNGKey(2), act, cond, pair), np.float32)
    finally:
        hk.experimental.layer_stack = stock_ls


def test_hoisted_flat_step_matches_the_layer_stack(hoisted):
    FL, FH, SB = hoisted
    params, ref = _hoisted_run(FL, FH, SB)
    assert FL.install() is True and FL.report()["seam"] == "diffusion_hoist"
    before = dict(FL._STATE["traced"])
    seen = {}
    _, out = _hoisted_run(FL, FH, SB, params, between=lambda pre: seen.update(pre=pre))
    traced = FL._STATE["traced"]
    assert traced["precompute"] == before["precompute"] + 1 and traced["step"] == before["step"] + 1
    assert traced["blocks"] == before["blocks"] + 6
    prep = seen["pre"]["dit_flat"]
    assert len(prep["logits_list"]) == 6 and prep["logits_list"][0].shape == (4, N, N) and seen["pre"]["base"] is None
    assert np.isfinite(out).all() and np.abs(ref).max() > 0.1
    # bf16 operands in both; the conditioning projections are two products here where the stack makes one per site
    assert np.abs(out - ref).max() < 0.05 * np.abs(ref).max(), np.abs(out - ref).max()
    FL.uninstall()
    _, again = _hoisted_run(FL, FH, SB, params)
    np.testing.assert_array_equal(again, ref)                             # uninstalled: the layer stack, bit for bit


def test_hoisted_same_parameters_as_the_layer_stack(hoisted):
    """The operands are fetched under the names the native stack gives its parameters: the lever creates none of its own."""
    FL, FH, SB = hoisted
    params, _ = _hoisted_run(FL, FH, SB)
    FL.install()
    mine, _ = _hoisted_run(FL, FH, SB)
    assert {m: sorted(v) for m, v in mine.items()} == {m: sorted(v) for m, v in params.items()}
    assert all(mine[m][k].shape == params[m][k].shape for m in params for k in params[m])


def test_hoisted_flat_step_under_the_samplers_vmap_with_the_layer_stacks_unrolled(hoisted):
    FL, FH, SB = hoisted
    params, ref = _hoisted_run(FL, FH, SB, samples=3, unroll=True)
    assert FL.install() is True
    before = dict(FL._STATE["traced"])
    _, out = _hoisted_run(FL, FH, SB, params, samples=3, unroll=True)
    assert FL._STATE["traced"]["step"] == before["step"] + 1
    assert out.shape == ref.shape == (3, N, CH) and np.abs(out - ref).max() < 0.05 * np.abs(ref).max(), np.abs(out - ref).max()


@pytest.mark.parametrize("operand", ["qkvg", "out", "glu", "trans", "cond_b", "zero_b", "logits_list"])
def test_hoisted_a_wrong_block_order_would_be_seen(hoisted, operand):
    """The check above has teeth for every prepared operand: with one of them handed to the blocks in reverse order the output moves
    by far more than the tolerance."""
    FL, FH, SB = hoisted
    params, ref = _hoisted_run(FL, FH, SB)
    FL.install()

    def reverse(pre):
        pre["dit_flat"][operand] = list(reversed(pre["dit_flat"][operand]))

    _, out = _hoisted_run(FL, FH, SB, params, between=reverse)
    assert np.abs(out - ref).max() > 0.1 * np.abs(ref).max(), (operand, np.abs(out - ref).max() / np.abs(ref).max())   # twice the tolerance


def test_hoisted_on_top_of_the_merged_conditioning(hoisted, monkeypatch):
    """Fast mode installs dit_cond_merge before this lever. Where this one serves the step the other's step is not traced; where this
    one steps aside the other still gets what its precompute made."""
    FL, FH, SB = hoisted
    from af3_faster.extra import dit_cond_merge as CM
    params, ref = _hoisted_run(FL, FH, SB)
    try:
        assert CM.install() is True and FL.install() is True
        cm, fl = dict(CM._STATE["traced"]), dict(FL._STATE["traced"])
        CM._CTX.update(channels=CH, cond_spec=jax.ShapeDtypeStruct((1, COND), jnp.float32))
        _, out = _hoisted_run(FL, FH, SB, params)
        assert FL._STATE["traced"]["step"] == fl["step"] + 1 and CM._STATE["traced"]["step"] == cm["step"]
        assert np.abs(out - ref).max() < 0.05 * np.abs(ref).max()
        monkeypatch.setattr(FL, "LOOP_LOGITS_BYTES", 0)                   # the super-block loop is kept here: now too large to hold
        cm, fl = dict(CM._STATE["traced"]), dict(FL._STATE["traced"])
        _, out = _hoisted_run(FL, FH, SB, params)
        assert FL._STATE["traced"]["step"] == fl["step"] and FL._STATE["traced"]["skipped_loop"] == fl.get("skipped_loop", 0) + 1
        assert CM._STATE["traced"]["step"] == cm["step"] + 1
        assert np.abs(out - ref).max() < 0.05 * np.abs(ref).max()
    finally:
        CM._CTX.update(channels=None, cond_spec=None)
        FL.uninstall()
        CM.uninstall()


def test_hoisted_steps_aside_above_its_bounds(hoisted, monkeypatch):
    FL, FH, SB = hoisted
    params, ref = _hoisted_run(FL, FH, SB)
    # the super-block loop kept and the blocks' logits above the bound: the step that was installed before, bit for bit
    monkeypatch.setattr(FL, "LOOP_LOGITS_BYTES", 0)
    FL.install()
    before = dict(FL._STATE["traced"])
    _, out = _hoisted_run(FL, FH, SB, params)
    assert FL._STATE["traced"].get("skipped_loop", 0) == before.get("skipped_loop", 0) + 1 and FL._STATE["traced"]["step"] == before["step"]
    np.testing.assert_array_equal(out, ref)
    # ... but under the fully unrolled step, which holds every block's logits anyway, the size does not matter
    monkeypatch.setattr(FL, "_step_fully_unrolled", lambda: True)
    before = dict(FL._STATE["traced"])
    _, out = _hoisted_run(FL, FH, SB, params)
    assert FL._STATE["traced"]["step"] == before["step"] + 1 and np.abs(out - ref).max() < 0.05 * np.abs(ref).max()
    FL.uninstall()
    monkeypatch.setenv("AF3_FASTER_DIT_FLAT_MAX_TOKENS", str(N - 1))
    FL.install()
    before = dict(FL._STATE["traced"])
    _, out = _hoisted_run(FL, FH, SB, params)
    assert FL._STATE["traced"]["skipped_size"] == before["skipped_size"] + 1 and FL._STATE["traced"]["step"] == before["step"]
    np.testing.assert_array_equal(out, ref)


# ------------------------------------------------------------------------------------------------ the ColabFold tree, AlphaFold 3 weights

def _plain_run(FL, HL, SB, params=None, model="alphafold3", samples=0, blocks=6, between=None):
    """The ColabFold tree's head in two calls, as the sampler makes them: the kit's per-sample precompute (which makes no transformer
    call for the AlphaFold 3 layout: this lever adds its own there), then the step. ``between()`` runs between the two."""
    import types
    cfg = DT.Transformer.Config(num_blocks=blocks, super_block_size=2, num_intermediate_factor=2)
    cfg.attention.num_head = 4
    gc = model_config.GlobalConfig()
    gc.model = model
    rng = np.random.default_rng(0)
    act = jnp.asarray(rng.normal(size=((samples, N, CH) if samples else (N, CH))), jnp.float32)
    cond = jnp.asarray(rng.normal(size=(N, COND)), jnp.float32)
    pair = jnp.asarray(rng.normal(size=(N, N, PAIR)), jnp.float32)
    mask = jnp.asarray([1.0] * (N - 2) + [0.0] * 2, jnp.float32)

    class Head(hk.Module):
        def __init__(self):
            super().__init__(name="diffusion_head")
            self.global_config = gc
            self.config = types.SimpleNamespace(transformer=cfg)

        def __call__(self, act, cond, pair, pre):
            if pre:
                HL._precompute(self, pair, None)
                return None
            tr = DT.Transformer(cfg, gc)
            if samples:
                return hk.vmap(lambda a: tr(a, mask, cond, pair), split_rng=False)(act)
            return tr(act, mask, cond, pair)

    def fn(act, cond, pair):
        FL._CTX.update(channels=CH, cond_spec=jax.ShapeDtypeStruct((1, COND), jnp.float32))
        with SB.scope():
            head = Head()
            head(act, cond, pair, True)
            if between is not None:
                between()
            return head(act, cond, pair, False)

    f = hk.transform(fn)
    try:
        if params is None:
            params = f.init(jax.random.PRNGKey(0), act, cond, pair)
            keys = iter(jax.random.split(jax.random.PRNGKey(1), 4096))
            params = jax.tree_util.tree_map(lambda p: 0.3 * jax.random.normal(next(keys), p.shape, p.dtype), params)
        return params, np.asarray(f.apply(params, jax.random.PRNGKey(2), act, cond, pair), np.float32)
    finally:
        HL._STASH.pop("token", None)
        FL._PREP.clear()


def test_plain_layout_flat_step_matches_the_layer_stack(native):
    """AlphaFold 3 weights on this tree: one pair LayerNorm for all blocks, a logits projection per super-block. The kit's hoist makes
    no transformer call for it; the lever's own precompute call prepares the operands and the pair logits."""
    FL, HL, SB = native
    params, ref = _plain_run(FL, HL, SB)
    assert FL.install() is True and FL.report()["seam"] == "hoist_logits"
    before = dict(FL._STATE["traced"])
    seen = {}
    _, out = _plain_run(FL, HL, SB, params, between=lambda: seen.update(prep=FL._PREP.get("prep")))
    traced = FL._STATE["traced"]
    assert traced["precompute"] == before["precompute"] + 1 and traced["step"] == before["step"] + 1
    assert traced["blocks"] == before["blocks"] + 6
    assert seen["prep"]["layout"] == "plain" and len(seen["prep"]["logits_list"]) == 6 and seen["prep"]["logits_list"][0].shape == (4, N, N)
    assert np.isfinite(out).all() and np.abs(ref).max() > 0.1
    assert np.abs(out - ref).max() < 0.05 * np.abs(ref).max(), np.abs(out - ref).max()
    mine, _ = _plain_run(FL, HL, SB)                                      # initialised with the lever: the same parameters, none added
    assert {m: sorted(v) for m, v in mine.items()} == {m: sorted(v) for m, v in params.items()}
    FL.uninstall()
    assert HL._precompute.__name__ == "_precompute"                       # the kit's own again
    _, again = _plain_run(FL, HL, SB, params)
    np.testing.assert_array_equal(again, ref)                             # uninstalled: the layer stack, bit for bit


def test_plain_layout_under_the_samplers_vmap(native):
    FL, HL, SB = native
    params, ref = _plain_run(FL, HL, SB, samples=3)
    FL.install()
    before = dict(FL._STATE["traced"])
    _, out = _plain_run(FL, HL, SB, params, samples=3)
    assert FL._STATE["traced"]["step"] == before["step"] + 1
    assert out.shape == ref.shape == (3, N, CH) and np.abs(out - ref).max() < 0.05 * np.abs(ref).max(), np.abs(out - ref).max()


@pytest.mark.parametrize("operand", ["qkvg", "glu", "cond_b", "logits_list"])
def test_plain_layout_a_wrong_block_order_would_be_seen(native, operand):
    FL, HL, SB = native
    params, ref = _plain_run(FL, HL, SB)
    FL.install()

    def reverse():
        FL._PREP["prep"][operand] = list(reversed(FL._PREP["prep"][operand]))

    _, out = _plain_run(FL, HL, SB, params, between=reverse)
    assert np.abs(out - ref).max() > 0.1 * np.abs(ref).max(), (operand, np.abs(out - ref).max() / np.abs(ref).max())


def test_plain_layout_steps_aside_above_its_bounds_and_for_per_block_models_keeps_their_path(native, monkeypatch):
    FL, HL, SB = native
    params, ref = _plain_run(FL, HL, SB)
    monkeypatch.setattr(FL, "LOOP_LOGITS_BYTES", 0)                       # the super-block loop is kept here: too large to hold
    FL.install()
    before = dict(FL._STATE["traced"])
    _, out = _plain_run(FL, HL, SB, params)
    assert FL._STATE["traced"].get("skipped_loop", 0) == before.get("skipped_loop", 0) + 1 and FL._STATE["traced"]["step"] == before["step"]
    np.testing.assert_array_equal(out, ref)
    monkeypatch.setattr(FL, "LOOP_LOGITS_BYTES", 2**30)
    # OpenFold3 through the same two head calls: the kit's precompute makes the transformer call, the per-block seam serves the step
    FL.uninstall()
    params3, ref3 = _plain_run(FL, HL, SB, model="openfold3")
    FL.install()
    before = dict(FL._STATE["traced"])
    seen = {}
    _, out3 = _plain_run(FL, HL, SB, params3, model="openfold3", between=lambda: seen.update(prep=FL._PREP.get("prep")))
    assert FL._STATE["traced"]["step"] == before["step"] + 1 and seen["prep"].get("layout") is None and seen["prep"]["logits"] is not None
    assert np.abs(out3 - ref3).max() < 0.05 * np.abs(ref3).max()


def test_of3_hoist_bound_parses():
    """OF3_HOIST_MAX_TOKENS: a token count, or a bound from the memory XLA may use (no bound while that is unknown)."""
    import math

    from af3_faster.extra import of3_logits_hoist as OH
    assert OH.parse_max_tokens("") == math.inf and OH.parse_max_tokens(None) == math.inf
    assert OH.parse_max_tokens("2048") == 2048 and OH.parse_max_tokens("0") == 0
    assert OH.parse_max_tokens("mem400", 16.0) == 1600
    assert OH.parse_max_tokens("mem520res5.3", 30.72) == int(520 * math.sqrt(30.72 - 5.3))
    assert OH.parse_max_tokens("MEM520RES5.3", None) == math.inf                 # the memory is not known: no bound
    assert OH.parse_max_tokens("mem520res5.3", 4.0) == 0                         # less memory than the reserve: never resident
    assert OH.parse_max_tokens("mem400, 1500", 16.0) == 1500 and OH.parse_max_tokens("mem400,1700", 16.0) == 1600   # several: the smallest
    assert OH.parse_max_tokens("mem604res8.3,mem540res0.7", 22.9) == int(604 * math.sqrt(22.9 - 8.3))
    assert OH.parse_max_tokens("mem604res8.3,mem540res0.7", 78.5) == int(540 * math.sqrt(78.5 - 0.7))
    assert OH.parse_max_tokens("mem400,mem300", None) == math.inf
    for bad in ("x", "-1", "1.5", "mem", "memxres1", "mem-5", "mem5res-1", "mem400,", ",", "mem400,x"):
        with pytest.raises(ValueError):
            OH.parse_max_tokens(bad, 16.0)


def test_of3_hoist_bound_drops_the_token_stash_above_it(native, monkeypatch):
    """Above the bound the per-sample precompute keeps the atom logits and drops the token logits: the step then projects them itself
    (the kit's transformer and the levers on top of it check for the stash and run the native block without it)."""
    FL, HL, SB = native
    from af3_faster.extra import of3_logits_hoist as OH

    def kit_precompute(head, pair_cond, atom_cond):
        HL._STASH["token"] = "token logits"
        HL._STASH["atom"] = {"enc": "atom logits"}

    monkeypatch.setattr(HL, "_precompute", kit_precompute)
    monkeypatch.setitem(OH._STATE, "wrapped", None)
    monkeypatch.delenv("AF3_FASTER_OF3HL_PARTS", raising=False)
    assert OH._isolate_rng(HL) == "both"

    def trace(n, bound):
        monkeypatch.setitem(OH._STATE, "max_tokens", None)
        monkeypatch.setenv("AF3_FASTER_OF3_HOIST_MAX_TOKENS", bound)
        HL._STASH.clear()
        hk.transform(lambda: HL._precompute(None, jnp.zeros((n, n, PAIR)), None)).apply({}, jax.random.PRNGKey(0))
        stash = dict(HL._STASH)
        HL._STASH.clear()
        return stash

    before = OH._STATE["skipped_size"]
    assert trace(N, str(N)) == {"token": "token logits", "atom": {"enc": "atom logits"}} and OH._STATE["skipped_size"] == before
    assert trace(N, str(N - 1)) == {"atom": {"enc": "atom logits"}} and OH._STATE["skipped_size"] == before + 1
    assert OH.report()["max_tokens"] == N - 1 and OH.report()["skipped_size"] == before + 1
    assert trace(N, "") == {"token": "token logits", "atom": {"enc": "atom logits"}}            # unset: no bound
    monkeypatch.setitem(OH._STATE, "max_tokens", None)
    # without the stash dit_flat steps aside too: the step is the one the kit's transformer runs without a stash, bit for bit
    params, ref = _run(FL, HL, SB)
    assert FL.install() is True
    cfg = DT.Transformer.Config(num_blocks=6, super_block_size=2, num_intermediate_factor=2)
    cfg.attention.num_head = 4
    gc = model_config.GlobalConfig()
    gc.model = "openfold3"
    rng = np.random.default_rng(0)
    act = jnp.asarray(rng.normal(size=(N, CH)), jnp.float32)
    cond = jnp.asarray(rng.normal(size=(N, COND)), jnp.float32)
    pair = jnp.asarray(rng.normal(size=(N, N, PAIR)), jnp.float32)
    mask = jnp.asarray([1.0] * (N - 2) + [0.0] * 2, jnp.float32)

    def fn(act, cond, pair):
        FL._CTX.update(channels=CH, cond_spec=jax.ShapeDtypeStruct((1, COND), jnp.float32))
        with SB.scope():
            tr = DT.Transformer(cfg, gc)
            HL._STASH["pre"] = True
            try:
                tr(None, None, None, pair)                    # the precompute call is traced, its logits are not kept
            finally:
                HL._STASH.pop("pre", None)
            HL._STASH.pop("token", None)
            return tr(act, mask, cond, pair)

    step = FL._STATE["traced"]["step"]
    out = np.asarray(hk.transform(fn).apply(params, jax.random.PRNGKey(2), act, cond, pair), np.float32)
    assert FL._STATE["traced"]["step"] == step
    FL.uninstall()
    kit = np.asarray(hk.transform(fn).apply(params, jax.random.PRNGKey(2), act, cond, pair), np.float32)
    np.testing.assert_array_equal(out, kit)                               # the kit's transformer without a stash: the native block
    assert np.abs(out - ref).max() < 0.05 * np.abs(ref).max()             # and close to the step that reads the stash
