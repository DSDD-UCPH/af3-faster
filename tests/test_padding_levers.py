"""msa_rows, atom_rows and the windowed atom attention: padding that is not computed, and key windows read in place."""
import dataclasses

import numpy as np
import pytest

from af3_faster.extra import atom_rows as AR
from af3_faster.extra import msa_rows as MR


@pytest.fixture()
def one_model_tree(monkeypatch):
    """The model gate as on the google-deepmind tree (no model registry: the levers always act), whatever tree the tests run on."""
    from af3_faster.extra import model_gate as MG
    monkeypatch.delenv("AF3_FASTER_FEATURE_MODELS", raising=False)
    monkeypatch.setattr(MG, "_STATE", {"hooked": False, "registry": False, "stock": None, "model": None, "listeners": [], "announced": 0})


def test_msa_row_buckets():
    assert MR.parse_buckets("16,64,256,512") == (16, 64, 256, 512) and MR.parse_buckets("off") == () and MR.parse_buckets("") == ()
    for bad in ("16,x", "64,16", "0,16", "16,16"):
        with pytest.raises(ValueError, match="msa_rows"):
            MR.parse_buckets(bad)
    b = (16, 64, 256, 512)
    assert MR.bucket_for(1, b, 16384) == 16 and MR.bucket_for(16, b, 16384) == 16 and MR.bucket_for(17, b, 16384) == 64
    assert MR.bucket_for(512, b, 16384) == 512 and MR.bucket_for(513, b, 16384) is None      # deeper than the last bucket: stock padding
    assert MR.bucket_for(40, b, 64) is None                                                  # nothing to crop: the features are that small already
    mask = np.zeros((32, 7), bool)
    assert MR.depth(mask) == 1                                                               # no row at all: the query row is kept
    mask[0, :3] = mask[4, 6] = True
    assert MR.depth(mask) == 5                                                               # up to the last row with an unmasked position


def test_msa_rows_crops_the_features_and_the_model_takes_what_is_there(monkeypatch, one_model_tree):
    features = pytest.importorskip("alphafold3.model.features")
    featurization = pytest.importorskip("alphafold3.model.network.featurization")
    jnp = pytest.importorskip("jax.numpy")

    def fake_msa(rows, real, tokens=5):
        mask = np.zeros((rows, tokens), bool)
        mask[:real] = True
        return features.MSA(rows=np.arange(rows * tokens, dtype=np.int8).reshape(rows, tokens), mask=mask,
                            deletion_matrix=np.zeros((rows, tokens), np.int8), profile=np.zeros((tokens, 3), np.float32),
                            deletion_mean=np.zeros((tokens,), np.float32), num_alignments=np.array(real, np.int32))

    made = {}
    monkeypatch.setattr(features.MSA, "compute_features", classmethod(lambda cls, real, rows=2048: made.setdefault("msa", fake_msa(rows, real))))
    monkeypatch.setattr(MR, "_STATE", {"installed": False, "stock": None, "cropped": {}, "kept": 0, "traced": {}})
    monkeypatch.setenv("AF3_FASTER_MSA_ROWS", "16,64")
    assert MR.install()
    try:
        made.clear()
        shallow = features.MSA.compute_features(33)
        assert shallow.rows.shape == (64, 5) and shallow.mask.shape == (64, 5) and shallow.deletion_matrix.shape == (64, 5)
        assert np.array_equal(shallow.rows, made["msa"].rows[:64]) and int(shallow.mask.any(axis=1).sum()) == 33
        made.clear()
        deep = features.MSA.compute_features(700)
        assert deep.rows.shape == (2048, 5)                                                  # beyond the last bucket: untouched
        taken = featurization.truncate_msa_batch(shallow, 1024)
        assert taken.rows.shape == (64, 5) and np.array_equal(np.asarray(taken.rows), shallow.rows)
        assert featurization.truncate_msa_batch(deep, 1024).rows.shape == (1024, 5)          # the model's own limit still applies
        assert MR.report()["cropped"] == {64: 1} and MR.report()["kept"] == 1
    finally:
        MR.uninstall()
    assert featurization.truncate_msa_batch.__module__ == featurization.__name__


def test_atom_row_buckets():
    assert AR.parse_buckets("9,12,18") == (9.0, 12.0, 18.0) and AR.parse_buckets("off") == ()
    for bad in ("9,x", "12,9", "0,9"):
        with pytest.raises(ValueError, match="atom_rows"):
            AR.parse_buckets(bad)
    b = (9.0, 12.0, 18.0)
    assert AR.bucket_for(4171, 512, 12288, 32, 128, b) == 4608                               # a protein: 9 atoms per token, whole subsets
    assert AR.bucket_for(4609, 512, 12288, 32, 128, b) == 6144 and AR.bucket_for(9000, 512, 12288, 32, 128, b) == 9216
    assert AR.bucket_for(9217, 512, 12288, 32, 128, b) is None                               # nucleic acids: the stock 24 per token
    assert AR.bucket_for(20, 4, 96, 32, 128, b) is None                                      # a key window does not fit below the stock list
    assert AR.bucket_for(60, 8, 192, 32, 128, b) == 128                                      # never below one key window
    assert AR.bucket_for(100, 16, 384, 32, 128, (9.0,)) == 160                               # rounded up to whole subsets (144 -> 160)


def test_atom_rows_hands_the_featuriser_a_shorter_atom_list(monkeypatch, one_model_tree):
    features = pytest.importorskip("alphafold3.model.features")
    seen = {}

    @dataclasses.dataclass(frozen=True)
    class Layout:
        atom_name: np.ndarray

    def stock(cls, all_token_atoms_layout, queries_subset_size, keys_subset_size, padding_shapes):
        seen["atoms"] = padding_shapes.num_atoms
        return "features"

    monkeypatch.setattr(features.AtomCrossAtt, "compute_features", classmethod(stock))
    monkeypatch.setattr(AR, "_STATE", {"installed": False, "stock": None, "cropped": {}, "kept": 0})
    monkeypatch.delenv("AF3_FASTER_ATOM_ROWS", raising=False)
    assert AR.install()
    try:
        shapes = features.PaddingShapes(num_tokens=64, msa_size=16384, num_chains=1, num_templates=4, num_atoms=1536)
        names = np.full((64, 24), "", object)
        names[:, :8] = "CA"                                                                  # 512 atoms: 8 per token
        out = features.AtomCrossAtt.compute_features(all_token_atoms_layout=Layout(names), queries_subset_size=32, keys_subset_size=128,
                                                     padding_shapes=shapes)
        assert out == "features" and seen["atoms"] == 576                                    # 9 per token
        names[:, :20] = "CA"                                                                 # 1280 atoms: above 18 per token
        features.AtomCrossAtt.compute_features(Layout(names), 32, 128, shapes)
        assert seen["atoms"] == 1536 and AR.report()["cropped"] == {576: 1} and AR.report()["kept"] == 1
    finally:
        AR.uninstall()


def _windows(subsets, queries, keys, real):
    """AlphaFold 3's key windows and their gather info (features.AtomCrossAtt.compute_features, atom_layout.compute_gather_idxs): centred
    on the subset and shifted into the real atoms; an index below zero wraps to the end of the padded list. A slot that lands on padding
    is matched with the last empty slot of the list (every empty slot has the same identity), so the gather mask stays True there; the
    model's key mask, which is gathered from the atom mask, is what says the slot holds no atom."""
    atoms = subsets * queries
    idx = (np.arange(queries / 2, atoms, queries)[:, None] + np.arange(-keys / 2, keys / 2)[None, :]).astype(int)
    for r in range(subsets):
        if idx[r, 0] < 0:
            idx[r] -= idx[r, 0]
        elif idx[r, -1] > real - 1:
            idx[r] -= idx[r, -1] - (real - 1)
    idx = idx % atoms
    has_atom = idx < real
    gather_idx = np.where(has_atom, idx, atoms - 1)
    gather_mask = np.ones_like(has_atom) if real < atoms else has_atom                       # no empty slot in the list: nothing to match
    return gather_idx, gather_mask, has_atom.astype(np.float32)


@pytest.mark.parametrize("real", [70, 20, 96])     # 20: fewer atoms than one window, empty slots first; 96: the list is full, no empty slot
def test_windowed_atom_attention_equals_the_gathered_one_in_interpret_mode(real):
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    from af3_faster.extra import atom_window as AW
    S, Q, K, H, D, B = 6, 16, 32, 2, 16, 2
    rng = np.random.default_rng(0)
    idx, gmask, mask_k = _windows(S, Q, K, real)
    mask_q = (np.arange(S * Q) < real).reshape(S, Q).astype(np.float32)
    q = jnp.asarray(rng.normal(size=(B, S, Q, H, D)), jnp.bfloat16)
    kv = jnp.asarray(rng.normal(size=(B, S * Q, 2 * H, D)), jnp.bfloat16)                    # the empty slots hold values too: the gather reads them
    bias = jnp.asarray(rng.normal(size=(S, H, Q, K)), jnp.float32)
    start, pad, pad_row, ok = AW.window_plan(jnp.asarray(idx), jnp.asarray(gmask), jnp.asarray(mask_k), S * Q)
    assert bool(ok)
    if real == 20:
        assert int(np.asarray(start).min()) == real - K and float(np.asarray(pad).sum()) > 0 and int(pad_row[0]) == S * Q - 1
    if real == 96:
        assert float(np.asarray(pad).sum()) == 0
    assert not AW.eligible((S, Q, H, D), (S * Q, 2 * H, D), K) and AW.eligible((S, Q, H, D), (S * Q, H, D), K)

    out = jax.vmap(lambda q, kv: AW.atom_attn_window(q, kv, jnp.asarray(mask_q), jnp.asarray(mask_k), (start, pad, pad_row), bias, interpret=True))(q, kv)
    out = np.asarray(out, np.float32).reshape(B, S, Q, H, D)

    # the gathered computation, in float32: softmax(q k / sqrt(D) + mask term + bias) v over each subset's gathered window
    q32, kv32 = np.asarray(q, np.float32), np.asarray(kv, np.float32)
    kvg = kv32[:, idx] * gmask[None, :, :, None, None]                                       # [B, S, K, 2H, D], as atom_layout.convert gathers
    k, v = kvg[:, :, :, :H], kvg[:, :, :, H:]
    logits = np.einsum("bsqhd,bskhd->bshqk", q32 * D ** -0.5, k) + np.asarray(bias)[None]
    logits = logits + 1e9 * (mask_q - 1.0)[None, :, None, :, None] * (mask_k - 1.0)[None, :, None, None, :]
    w = np.exp(logits - logits.max(-1, keepdims=True))
    w = w / w.sum(-1, keepdims=True)
    ref = np.einsum("bshqk,bskhd->bsqhd", w, v)
    live = mask_q.max(axis=1) > 0                                                            # subsets without an atom write zeros
    assert np.abs(out[:, live] - ref[:, live]).max() <= 0.02 * np.abs(ref).max()
    assert not out[:, ~live].any()

    # layouts the kernel cannot reproduce must not be served silently
    plan_ok = lambda i, g, m: bool(AW.window_plan(jnp.asarray(i), jnp.asarray(g), jnp.asarray(m), S * Q)[3])
    r0 = int(np.flatnonzero(mask_k[1] > 0)[-1])
    shuffled = idx.copy(); shuffled[1, r0] -= 2
    assert not plan_ok(shuffled, gmask, mask_k)                                              # atoms of a window not consecutive
    assert not plan_ok(idx + S * Q, gmask, mask_k)                                           # rows beyond the atom list
    if real == 20:
        two = idx.copy(); two[2, 0] = S * Q - 2
        assert not plan_ok(two, gmask, mask_k)                                               # empty slots pointing at two different rows


def test_msa_rows_keeps_a_query_keeping_subsample_within_the_rows_there_are(monkeypatch):
    """ColabFold build: ``subsample_msa_keep_query`` draws ``num_msa - 1`` rows next to the query; asked for more rows than the cropped
    alignment has, it would reach the query a second time."""
    pytest.importorskip("alphafold3.model.features")
    featurization = pytest.importorskip("alphafold3.model.network.featurization")
    asked = []

    class Msa:
        rows = np.zeros((64, 5), np.int8)

    monkeypatch.setattr(featurization, "subsample_msa_keep_query", lambda key, msa, num_msa: asked.append(num_msa) or (msa, key), raising=False)
    monkeypatch.setattr(MR, "_STATE", {"installed": False, "stock": None, "cropped": {}, "kept": 0, "traced": {}})
    assert MR.install()
    try:
        featurization.subsample_msa_keep_query("key", Msa(), 1024)
        featurization.subsample_msa_keep_query("key", Msa(), 16)
        assert asked == [64, 16]
    finally:
        MR.uninstall()
    featurization.subsample_msa_keep_query("key", Msa(), 1024)
    assert asked[-1] == 1024                                                                 # uninstalled: the function that was there


def test_token_logits_hoist_follows_the_fully_unrolled_step(monkeypatch):
    from af3_faster.extra import diffusion_unroll as DU
    from af3_faster.extra import token_logits_hoist as TLH
    assert TLH.parse_when("full") == "full" and TLH.parse_when(" Always ") == "always"
    with pytest.raises(ValueError, match="LOGITS_HOIST_WHEN"):
        TLH.parse_when("sometimes")
    monkeypatch.setattr(DU, "_STATE", {"installed": True, "active": 1, "mode": ("full", None)})
    assert TLH._step_fully_unrolled()                                                         # all 24 blocks' logits are resident anyway
    for state in ({"installed": True, "active": 1, "mode": ("inner", None)}, {"installed": True, "active": 0, "mode": ("full", None)},
                  {"installed": False, "active": 1, "mode": ("full", None)}, {"installed": True, "active": 1, "mode": ("partial", (3, 4))},
                  {"installed": True, "active": 1}):
        monkeypatch.setattr(DU, "_STATE", state)
        assert not TLH._step_fully_unrolled(), state


def test_token_logits_hoist_keeps_clear_of_the_slice_kernel_ptxas_miscompiles(monkeypatch):
    """Fully unrolled, the 24 blocks' logits are copied out of the stash at constant byte offsets; from 2^32 on (block 23 at 1709
    tokens) ptxas 12.8-13.0 miscompiles that kernel or crashes on it. The hoist must not be built there."""
    from af3_faster.extra import diffusion_unroll as DU
    from af3_faster.extra import token_logits_hoist as TLH
    assert not TLH.slice_kernel_unsafe(24, 16, 1708) and TLH.slice_kernel_unsafe(24, 16, 1709) and TLH.slice_kernel_unsafe(24, 16, 2048)
    assert not TLH.slice_kernel_unsafe(4, 16, 2365) and not TLH.slice_kernel_unsafe(1, 16, 10**4)   # nested stacks only / stock loops
    assert not TLH.slice_kernel_unsafe(12, 16, 2365) and TLH.slice_kernel_unsafe(12, 16, 2471)      # half of the super-blocks per iteration
    for state, blocks in (({"installed": True, "active": 1, "mode": ("full", None)}, 24), ({"installed": True, "active": 1, "mode": ("inner", None)}, 4),
                          ({"installed": True, "active": 1, "mode": ("partial", (3, 4))}, 12), ({"installed": True, "active": 1, "mode": ("partial", (9, 4))}, 24),
                          ({"installed": True, "active": 1, "mode": ("off", None)}, 1), ({"installed": True, "active": 0, "mode": ("full", None)}, 1),
                          ({"installed": False, "active": 1, "mode": ("full", None)}, 1), ({"installed": True, "active": 1}, 1)):
        monkeypatch.setattr(DU, "_STATE", state)
        assert TLH._blocks_at_constant_offsets(6, 4) == blocks, state


def test_feature_side_levers_are_exported_to_fullfold_featurisation_children():
    """fullFold featurises ahead in child processes and switches that pool off when their features differ from the worker's: the
    levers that change the features name themselves, with the buckets the worker resolved, for the children to apply."""
    import json

    from af3_faster.extra import feat_child as FC
    env = {}
    FC.export("msa_rows", "64,512", env)
    assert json.loads(env[FC.ENV]) == {"msa_rows": "64,512"} and env[FC.HOOKS] == FC.HOOK
    FC.export("msa_rows", "16,64", env)                                                      # again: replaced, the hook stays single
    assert FC.exported(env) == {"msa_rows": "16,64"} and env[FC.HOOKS] == FC.HOOK
    FC.withdraw("msa_rows", env)
    assert env == {}
    env = {FC.HOOKS: "other.pkg:setup"}                                                      # somebody else's hook is kept, ours is added
    FC.export("atom_rows", "9.0,12.0", env)
    FC.export("msa_rows", "off", env)
    assert env[FC.HOOKS] == "other.pkg:setup," + FC.HOOK and FC.exported(env) == {"atom_rows": "9.0,12.0", "msa_rows": "off"}
    FC.withdraw("atom_rows", env)
    assert FC.HOOK in env[FC.HOOKS] and FC.exported(env) == {"msa_rows": "off"}
    FC.withdraw("msa_rows", env)
    assert env == {FC.HOOKS: "other.pkg:setup"}
    assert FC.exported({FC.ENV: "not json"}) == {} and FC.exported({FC.ENV: '["msa_rows"]'}) == {}
    assert FC.exported({FC.ENV: '{"msa_rows": "64", "pairfuse": "x"}'}) == {"msa_rows": "64"}      # only levers with a feature side
    assert MR.parse_buckets(MR.spec_of((16, 64))) == (16, 64) and MR.spec_of(()) == "off" and MR.parse_buckets("off") == ()
    assert AR.parse_buckets(AR.spec_of((9.0, 12.5))) == (9.0, 12.5) and AR.spec_of(()) == "off"


def test_a_featurisation_child_applies_the_feature_side_only(monkeypatch, one_model_tree):
    import os

    features = pytest.importorskip("alphafold3.model.features")
    featurization = pytest.importorskip("alphafold3.model.network.featurization")
    from af3_faster.extra import feat_child as FC
    for name in (FC.ENV, FC.HOOKS, "AF3_FASTER_MSA_ROWS", "AF3_FASTER_ATOM_ROWS"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(MR, "_STATE", {"installed": False, "stock": None, "cropped": {}, "kept": 0, "traced": {}})
    monkeypatch.setattr(AR, "_STATE", {"installed": False, "stock": None, "cropped": {}, "kept": 0})
    stock = (features.MSA.__dict__["compute_features"], features.AtomCrossAtt.__dict__["compute_features"], featurization.truncate_msa_batch)
    # the worker: both levers install from the settings and export what they resolved
    monkeypatch.setenv("AF3_FASTER_MSA_ROWS", "16,64")
    assert MR.install() and AR.install()
    try:
        assert FC.exported() == {"msa_rows": "16,64", "atom_rows": "9.0,12.0,18.0"} and os.environ[FC.HOOKS] == FC.HOOK
        assert featurization.truncate_msa_batch is not stock[2]
    finally:
        MR.uninstall()
        AR.uninstall()
    assert FC.ENV not in os.environ and FC.HOOKS not in os.environ
    # a child: the exported buckets, whatever its own settings would say; the features are patched, the model and the environment are not
    monkeypatch.setenv(FC.ENV, '{"msa_rows": "16,64", "atom_rows": "12.0"}')
    monkeypatch.setenv("AF3_FASTER_MSA_ROWS", "off")
    assert FC.install() == ["msa_rows", "atom_rows"]
    try:
        assert MR._STATE["buckets"] == (16, 64) and AR._STATE["buckets"] == (12.0,)
        assert features.MSA.__dict__["compute_features"] is not stock[0] and features.AtomCrossAtt.__dict__["compute_features"] is not stock[1]
        assert featurization.truncate_msa_batch is stock[2]
        assert os.environ[FC.ENV] == '{"msa_rows": "16,64", "atom_rows": "12.0"}' and FC.HOOKS not in os.environ
    finally:
        MR.uninstall()
        AR.uninstall()
    assert features.MSA.__dict__["compute_features"] is stock[0] and features.AtomCrossAtt.__dict__["compute_features"] is stock[1]
    assert os.environ[FC.ENV] == '{"msa_rows": "16,64", "atom_rows": "12.0"}'                # a child's uninstall withdraws nothing


class _Spec:
    """A model registry entry as the ColabFold tree has it: configure() names the model in the configuration."""
    def __init__(self, name):
        self.name = name

    def configure(self, config):
        config["model"] = self.name
        return config


def _gate_state(registry):
    return {"hooked": False, "registry": registry, "stock": None, "model": None, "listeners": [], "announced": 0}


def test_model_gate_follows_the_trees_model_registry(monkeypatch):
    import types

    from af3_faster.extra import model_gate as MG
    monkeypatch.delenv("AF3_FASTER_FEATURE_MODELS", raising=False)
    monkeypatch.setattr(MG, "_STATE", _gate_state(False))                                    # the google-deepmind tree: one model
    assert MG.allowed() and MG.install() is False and MG.model() is None
    stock = _Spec.configure
    monkeypatch.setattr(MG, "_STATE", _gate_state(types.SimpleNamespace(ModelSpec=_Spec)))   # a tree that serves several
    try:
        assert not MG.allowed()                                                              # nobody has said which model yet
        assert MG.install() and MG.install() and _Spec.configure is not stock
        seen = []
        MG.on_change(lambda: seen.append(MG.model()))
        assert _Spec("openfold3").configure({}) == {"model": "openfold3"} and MG.allowed() and seen == ["openfold3"]
        _Spec("alphafold3").configure({})
        assert MG.allowed()
        _Spec("boltz2").configure({})
        assert not MG.allowed() and seen == ["openfold3", "alphafold3", "boltz2"]
        monkeypatch.setenv("AF3_FASTER_FEATURE_MODELS", "boltz2, chai1")
        assert MG.allowed() and MG.allowed_models() == ("boltz2", "chai1")
        monkeypatch.setenv("AF3_FASTER_FEATURE_MODELS", "all")
        _Spec("opendde").configure({})
        assert MG.allowed()
    finally:
        MG.uninstall()
    assert _Spec.configure is stock and MG.model() is None


def test_openbind0_is_served_like_the_models_it_shares_a_layout_with(monkeypatch):
    """OpenBind 0 (OpenFold3 v0.5.0, ``--model openbind0``): OpenFold3's features and atom blocks, AlphaFold 3's token block
    (one pair LayerNorm for the whole diffusion stack). Each lever that names its models has to name it on the right side."""
    import types

    from af3_faster import FAST_MODELS, OF3_MODELS, compat
    from af3_faster.extra import atom_keys_native, dit_cond_merge, dit_flat, dit_gemm
    from af3_faster.extra import model_gate as MG
    assert "openbind0" in FAST_MODELS and "openbind0" in OF3_MODELS
    assert "openbind0" in MG.VALIDATED and "openbind0" in atom_keys_native.PLAIN_MODELS and "openbind0" in dit_gemm.PLAIN_MODELS
    assert "openbind0" in dit_flat.PLAIN_MODELS and "openbind0" not in dit_flat.NATIVE_MODELS        # the AlphaFold 3 layout of the block
    assert "openbind0" not in dit_cond_merge.NATIVE_MODELS and compat.per_block_pair_ln(types.SimpleNamespace(model="openbind0")) is False
    monkeypatch.delenv("AF3_FASTER_FEATURE_MODELS", raising=False)
    monkeypatch.setattr(MG, "_STATE", _gate_state(types.SimpleNamespace(ModelSpec=_Spec)))
    try:
        assert MG.install() and not MG.allowed()
        _Spec("openbind0").configure({})
        assert MG.allowed() and MG.model() == "openbind0"
    finally:
        MG.uninstall()


def test_feature_levers_act_for_validated_models_only_where_the_tree_serves_several(monkeypatch):
    import os
    import types

    features = pytest.importorskip("alphafold3.model.features")
    pytest.importorskip("alphafold3.model.network.featurization")
    from af3_faster.extra import feat_child as FC
    from af3_faster.extra import model_gate as MG
    for name in (FC.ENV, FC.HOOKS, "AF3_FASTER_MSA_ROWS", "AF3_FASTER_ATOM_ROWS", "AF3_FASTER_FEATURE_MODELS"):
        monkeypatch.delenv(name, raising=False)
    seen = {}

    @dataclasses.dataclass(frozen=True)
    class Layout:
        atom_name: np.ndarray

    def stock_atoms(cls, all_token_atoms_layout, queries_subset_size, keys_subset_size, padding_shapes):
        seen["atoms"] = padding_shapes.num_atoms
        return "features"

    monkeypatch.setattr(features.AtomCrossAtt, "compute_features", classmethod(stock_atoms))
    monkeypatch.setattr(AR, "_STATE", {"installed": False, "stock": None, "cropped": {}, "kept": 0})
    monkeypatch.setattr(MR, "_STATE", {"installed": False, "stock": None, "cropped": {}, "kept": 0, "traced": {}})
    monkeypatch.setattr(MG, "_STATE", _gate_state(types.SimpleNamespace(ModelSpec=_Spec)))
    shapes = features.PaddingShapes(num_tokens=64, msa_size=16384, num_chains=1, num_templates=4, num_atoms=1536)
    names = np.full((64, 24), "", object)
    names[:, :8] = "CA"

    def atoms():
        features.AtomCrossAtt.compute_features(Layout(names), 32, 128, shapes)
        return seen["atoms"]

    assert AR.install() and MR.install()
    try:
        assert FC.exported() == {} and FC.HOOKS not in os.environ                            # no model announced: nothing for the children
        assert atoms() == 1536 and AR.report()["gated"] == 1                                 # and the worker's features are stock
        _Spec("openfold3").configure({})
        assert FC.exported() == {"atom_rows": "9.0,12.0,18.0", "msa_rows": "64,512"} and atoms() == 576
        _Spec("opendde").configure({})                                                       # structural tokens: not measured, left alone
        assert FC.exported() == {} and FC.HOOKS not in os.environ and atoms() == 1536 and AR.report()["gated"] == 2
        _Spec("alphafold3").configure({})
        assert set(FC.exported()) == {"atom_rows", "msa_rows"} and atoms() == 576
    finally:
        AR.uninstall()
        MR.uninstall()
        MG.uninstall()
    assert FC.exported() == {} and MG._STATE["listeners"] == []
