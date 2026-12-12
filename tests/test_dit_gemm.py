"""dit_gemm: the diffusion transformer's q/k/v/gate and output projections on the Pallas GEMM give what the Linear layers give."""
import math

import numpy as np
import pytest

from af3_faster import profiles
from af3_faster.extra import dit_gemm as GM

hk = pytest.importorskip("haiku")
jax = pytest.importorskip("jax")
jnp = pytest.importorskip("jax.numpy")
DT = pytest.importorskip("alphafold3.model.network.diffusion_transformer")
model_config = pytest.importorskip("alphafold3.model.model_config")

N, CH, COND, PAIR, SAMPLES = 64, 64, 32, 8, 3
TILE = dict(bm=32, bn=32, bk=32, num_warps=4, num_stages=3)


def test_table_entries_parse_and_pick_by_rows():
    table = GM.parse_table({"qkvg": [[320, "32,128,32,4,3"], [1280, None], ["*", [128, 64, 32, 8, 3]]], "out": [[640, [64, 64, 64, 4, 3]]]})   # a tile as text or as a list
    assert table["trans"] == [] and table["glu"] == [] and table["qkvg"][2][0] == math.inf
    glu = GM.parse_table({"glu": [[320, [32, 64, 32, 4, 4]], [1920, None], ["*", [128, 64, 32, 4, 4]]]})
    assert GM.pick("glu", 320, 768, 1536, glu)["bn"] == 64 and GM.pick("glu", 960, 768, 1536, glu) is None
    assert GM.pick("glu", 2000, 768, 1536, glu)["bm"] == 128                       # tokamax masks partial tiles: no halving, no divisibility
    assert GM.pick("glu", 320, 768, 1536, glu, dict(bm=64, bn=64, bk=32, num_warps=4, num_stages=3))["bm"] == 32   # LAUNCH_DITGEMM is the GEMM's
    assert GM.pick("qkvg", 320, 768, 3072, table) == dict(bm=32, bn=128, bk=32, num_warps=4, num_stages=3)
    assert GM.pick("qkvg", 640, 768, 3072, table) is None                          # a null entry: cuBLAS for that range
    assert GM.pick("qkvg", 2560, 768, 3072, table)["bm"] == 128
    assert GM.pick("qkvg", 1600, 768, 3072, table)["bm"] == 64                     # 128 does not divide 1600 rows: halved
    assert GM.pick("out", 640, 768, 768, table)["bk"] == 64 and GM.pick("out", 960, 768, 768, table) is None      # beyond the last bound
    assert GM.pick("trans", 320, 1536, 768, table) is None                         # no entries for the product
    assert GM.pick("out", 100, 768, 768, table) is None                            # rows no tile divides
    # DITGEMM_RAGGED: the halving stops at 64 rows and a short last row tile is masked; rows that are a multiple of 64 get the same tile
    assert GM.pick("qkvg", 1760, 768, 3072, table)["bm"] == 32 and GM.pick("qkvg", 1760, 768, 3072, table, ragged=True)["bm"] == 64
    assert GM.pick("out", 100, 768, 768, table, ragged=True)["bm"] == 64 and GM.pick("out", 100, 768, 800, table, ragged=True) is None
    for rows in (320, 1600, 1920, 2560, 4480):
        assert GM.pick("qkvg", rows, 768, 3072, table, ragged=True) == GM.pick("qkvg", rows, 768, 3072, table)
    # DITGEMM_RAGGED=keep: the table's row tile is not halved (its short last tile is masked); rows it divides get the same tile
    assert GM.pick("qkvg", 1760, 768, 3072, table, ragged="keep")["bm"] == 128 and GM.pick("qkvg", 1600, 768, 3072, table, ragged="keep")["bm"] == 128
    assert GM.pick("out", 100, 768, 800, table, ragged="keep") is None             # the columns must divide as before
    for rows in (320, 1920, 2560):
        assert GM.pick("qkvg", rows, 768, 3072, table, ragged="keep") == GM.pick("qkvg", rows, 768, 3072, table)
    # a table that lists "rows": "keep" keeps its row tiles under DITGEMM_RAGGED=1 (the 8.9 table for 128 SMs); without the setting it halves as before
    kept = GM.parse_table({"rows": "keep", "qkvg": [["*", [128, 64, 32, 8, 3]]]})
    assert kept["rows"] == "keep" and "rows" not in table
    assert GM.pick("qkvg", 1760, 768, 3072, kept, ragged=True)["bm"] == 128 and GM.pick("qkvg", 1760, 768, 3072, kept, ragged=False)["bm"] == 32
    with pytest.raises(ValueError, match="rows"):
        GM.parse_table({"rows": "halve"})
    by = profiles.load({})["compute_capability"]
    assert by["8.9"]["dit_gemm"]["by_cores"]["128"]["rows"] == "keep"           # RTX 4090: 1.02-1.06x per seed at 192-480 tokens
    assert by["8.6"]["dit_gemm"]["by_cores"]["84"]["rows"] == "keep"            # RTX 3090 Ti: 1.01-1.03x per seed at 192-480 tokens
    assert not any("rows" in t for c, t in by["8.9"]["dit_gemm"]["by_cores"].items() if c != "128")   # RTX 4070 SUPER: 1.00x
    assert not any("rows" in t for t in by["12.0"]["dit_gemm"]["by_cores"].values())                  # RTX 5090: 1.00x
    forced = dict(bm=64, bn=64, bk=32, num_warps=4, num_stages=3)
    assert GM.pick("trans", 5120, 1536, 768, table, forced) == forced              # LAUNCH_DITGEMM: one tile everywhere
    for bad in ({"out": [[640, [64, 64, 64, 4]]]}, {"out": [[640, [64, 64, 0, 4, 3]]]}, {"out": [[640, None], [320, None]]}, {"out": [[640, "64,64,x,4,3"]]},
                {"outt": [[640, None]]}, {"out": [[640.5, None]]}, {"out": [[640]]}):
        with pytest.raises(ValueError, match="dit_gemm table"):
            GM.parse_table(bad)


def test_a_capability_holds_one_table_per_sm_count():
    entry = {"by_cores": {"84": {"out": [[320, "32,64,32,4,3"]]}, "170": {"out": [[320, "64,32,32,4,4"]], "glu": [[320, "32,64,32,4,4"]]}},
             "evidence": "x"}
    assert GM.table_for(entry, 170)["out"][0][1]["bm"] == 64 and GM.table_for(entry, 84)["out"][0][1]["bm"] == 32
    assert GM.table_for(entry, 176)["glu"] and not GM.table_for(entry, 80)["glu"]             # the nearest count
    assert GM.table_for(entry, 118)["out"][0][1]["bm"] == 32 and GM.table_for(entry, 122)["out"][0][1]["bm"] == 64   # ratio-wise (84 x 170 = 119.5 squared)
    assert GM.table_for(entry, None)["out"][0][1]["bm"] == 32                                   # unknown: the smallest card's table
    assert GM.table_for({"out": [[320, "64,32,32,4,4"]]}, 50)["out"][0][1]["bn"] == 32         # an entry without by_cores is one table
    for keys in ("0", "084", "many"):
        with pytest.raises(ValueError, match="by_cores"):
            GM.table_for({"by_cores": {keys: {}}}, 84)


def test_profile_tables_are_well_formed():
    """Every capability's table parses, its tiles divide the model's widths, and the lever is validated for both trees (on the ColabFold
    tree, where dit_flat runs its products)."""
    table = profiles.load()
    assert all("dit_gemm" in levers for levers in table["validated_builds"].values())
    for cc, entry in table["compute_capability"].items():
        if "dit_gemm" not in entry:
            continue
        assert entry["dit_gemm"].get("evidence"), cc
        tables = [GM.parse_table(t) for t in entry["dit_gemm"].get("by_cores", {"-": entry["dit_gemm"]}).values()]
        assert tables and all(int(c) > 0 for c in entry["dit_gemm"].get("by_cores", {}))
        for parsed in tables:
          for kind, (k, n) in (("qkvg", (768, 3072)), ("out", (768, 768)), ("trans", (1536, 768)), ("glu", (768, 1536))):
            for bound, tile in parsed[kind]:
                assert tile is None or (n % tile["bn"] == 0 and k % tile["bk"] == 0 and tile["bm"] in (32, 64, 128)), (cc, kind, tile)


def test_gemm_kernel_matches_a_float32_product_in_interpret_mode():
    rng = np.random.default_rng(0)
    x = jnp.asarray(rng.normal(size=(128, 64)), jnp.bfloat16)
    w = jnp.asarray(0.1 * rng.normal(size=(64, 96)), jnp.bfloat16)
    cfg = dict(bm=64, bn=32, bk=32, num_warps=4, num_stages=3)
    out = np.asarray(GM.gemm(x, w, interpret=True, **cfg), np.float32)
    ref = np.asarray(x, np.float32) @ np.asarray(w, np.float32)
    assert np.abs(out - ref).max() <= 0.01 * np.abs(ref).max()                    # one bf16 rounding of a float32 sum
    assert GM.divides(128, 64, 96, cfg) and not GM.divides(100, 64, 96, cfg) and not GM.divides(128, 64, 100, cfg)
    # the batching rule folds a vmapped sample axis into the rows (the tile is picked for 3 x 128 rows): the same numbers, one call
    product = GM.make_product("out", {"out": [(128, None), (math.inf, cfg)]}, interpret=True)
    before = GM._STATE["traced"]["vmapped"]
    xs = jnp.stack([x, -x, 2 * x])
    folded = np.asarray(jax.vmap(lambda a: product(a, w))(xs), np.float32)
    assert GM._STATE["traced"]["vmapped"] == before + 1 and GM._STATE["served"].get("out:384:64-32-32-4-3")
    np.testing.assert_array_equal(folded[0], out)
    np.testing.assert_array_equal(folded[1], -out)
    one = np.asarray(product(x, w), np.float32)                                    # 128 rows: the null entry, XLA's product
    assert GM._STATE["served"].get("out:128:cublas") and np.abs(one - ref).max() <= 0.01 * np.abs(ref).max()


def test_gemm_kernel_masks_a_short_last_row_tile(monkeypatch):
    """Rows the tile does not divide: the rows that exist get the bits of the same rows in a product padded to a tile multiple."""
    rng = np.random.default_rng(1)
    cfg = dict(bm=64, bn=32, bk=32, num_warps=4, num_stages=3)
    w = jnp.asarray(0.1 * rng.normal(size=(64, 96)), jnp.bfloat16)
    for rows in (100, 63, 130):
        x = jnp.asarray(rng.normal(size=(rows, 64)), jnp.bfloat16)
        padded = jnp.zeros((-(-rows // 64) * 64, 64), jnp.bfloat16).at[:rows].set(x)
        out = np.asarray(GM.gemm(x, w, interpret=True, **cfg), np.float32)
        assert out.shape == (rows, 96)
        np.testing.assert_array_equal(out, np.asarray(GM.gemm(padded, w, interpret=True, **cfg), np.float32)[:rows])
    # the setting reaches the product builder: 100 rows have no tile without it (XLA's product) and the 64-row tile with it
    table = {"out": [(math.inf, cfg)]}
    x = jnp.asarray(rng.normal(size=(100, 64)), jnp.bfloat16)
    ref = np.asarray(x, np.float32) @ np.asarray(w, np.float32)
    monkeypatch.delenv("AF3_FASTER_DITGEMM_RAGGED", raising=False)
    assert not GM.ragged_rows()
    np.asarray(GM.make_product("out", table, interpret=True)(x, w))
    assert GM._STATE["served"].get("out:100:cublas")
    monkeypatch.setenv("AF3_FASTER_DITGEMM_RAGGED", "1")
    assert GM.ragged_rows()
    got = np.asarray(GM.make_product("out", table, interpret=True)(x, w), np.float32)
    assert GM._STATE["served"].get("out:100:64-32-32-4-3") and np.abs(got - ref).max() <= 0.01 * np.abs(ref).max()


@pytest.fixture()
def levers(monkeypatch):
    from af3_faster.fpf import diffusion_hoist as FH
    from af3_faster.levers import dattn as DA
    from af3_faster.levers import sampler_bf16 as SB
    if "global_config" in DT.adaptive_layernorm.__code__.co_varnames:
        pytest.skip("not the google-deepmind 3.0.x tree")
    monkeypatch.setenv("AF3_FASTER_DITGEMM_INTERPRET", "1")
    FH.install()
    SB.install()
    DA.install()
    yield GM, FH, SB
    GM.uninstall()
    DA.uninstall()
    SB.uninstall()
    FH.uninstall()


def _run(FH, SB, params=None):
    cfg = DT.Transformer.Config(num_blocks=4, super_block_size=2, num_intermediate_factor=2)
    cfg.attention.num_head = 4
    gc = model_config.GlobalConfig()
    rng = np.random.default_rng(0)
    act = jnp.asarray(rng.normal(size=(SAMPLES, N, CH)), jnp.float32)
    cond = jnp.asarray(rng.normal(size=(N, COND)), jnp.float32)
    pair = jnp.asarray(rng.normal(size=(N, N, PAIR)), jnp.float32)
    mask = jnp.ones((N,), jnp.float32)

    def fn(act, cond, pair):
        with SB.scope():
            tr = FH.HoistTransformer(cfg, gc)
            pre = tr(None, None, None, pair, mode="precompute")
            one = lambda a: tr(a, mask, cond, pair, mode="step", pair_logits_pre=pre)
            return hk.vmap(one, split_rng=False)(act)                              # the sampler's vmap over its samples

    f = hk.transform(fn)
    if params is None:
        params = f.init(jax.random.PRNGKey(0), act, cond, pair)
        keys = iter(jax.random.split(jax.random.PRNGKey(1), 4096))
        params = jax.tree_util.tree_map(lambda p: 0.2 * jax.random.normal(next(keys), p.shape, p.dtype), params)
    return params, np.asarray(f.apply(params, jax.random.PRNGKey(2), act, cond, pair), np.float32)


def test_blocks_on_the_pallas_gemm_match_the_linear_layers(levers):
    GM_, FH, SB = levers
    params, ref = _run(FH, SB)
    rows = SAMPLES * N
    table = {kind: [(rows, TILE)] for kind in GM.GEMMS}
    assert GM.install(table) is True
    before = dict(GM._STATE["traced"])
    _, out = _run(FH, SB, params)                                                  # same parameter names: nothing new is created
    traced = GM._STATE["traced"]
    assert traced["qkvg"] == before["qkvg"] + 1 and traced["out"] == before["out"] + 2 and traced["vmapped"] == before["vmapped"] + 3
    tile = "-".join(str(TILE[f]) for f in GM.FIELDS)
    assert all(GM._STATE["served"].get(f"{kind}:{rows}:{tile}") for kind in GM.GEMMS)      # each product, at samples x tokens rows
    assert np.isfinite(out).all() and np.abs(ref).max() > 0.1
    assert np.abs(out - ref).max() < 0.01 * np.abs(ref).max(), np.abs(out - ref).max()      # 0.2 % here; a dropped q bias is 4.5 %
    GM.uninstall()
    _, again = _run(FH, SB, params)
    np.testing.assert_array_equal(again, ref)


def test_the_swiglu_wrapper_and_both_levers_together(levers):
    """The transition block's SwiGLU through this lever (the tiled kernel has no CPU path: it is refused by name and tokamax's own
    serves), and dit_cond_merge underneath: the per-block program's numbers."""
    from af3_faster.extra import dit_cond_merge as CM
    GM_, FH, SB = levers
    params, ref = _run(FH, SB)
    rows = SAMPLES * N
    table = {kind: [(rows, TILE)] for kind in GM.GEMMS}
    table["glu"] = [(rows, dict(bm=32, bn=32, bk=32, num_warps=4, num_stages=3))]
    CM._CTX.update(channels=CH, cond_spec=jax.ShapeDtypeStruct((1, COND), jnp.float32))
    try:
        assert CM.install() is True and GM.install(table) is True
        before, cm_before = dict(GM._STATE["traced"]), dict(CM._STATE["traced"])
        GM._STATE["served"].clear()
        _, out = _run(FH, SB, params)
        assert GM._STATE["traced"]["glu"] == before["glu"] + 1 and GM._STATE["served"].get(f"glu:{rows}:32-32-32-4-3")
        assert GM._STATE["aside"].get("glu_refused")                               # CPU: the tile is refused, the result is tokamax's
        assert CM._STATE["traced"]["step"] == cm_before["step"] + 1 and CM._STATE["traced"]["aln"] == cm_before["aln"] + 2
        assert np.abs(out - ref).max() < 0.03 * np.abs(ref).max(), np.abs(out - ref).max()
    finally:
        GM.uninstall()
        CM.uninstall()
        CM._CTX.update(channels=None)
    _, again = _run(FH, SB, params)
    np.testing.assert_array_equal(again, ref)                                      # both gone, whatever the order they were installed in


def test_a_wrapper_left_in_the_chain_stays_off_after_a_reinstall(levers, monkeypatch):
    GM_, FH, SB = levers
    params, ref = _run(FH, SB)
    rows = SAMPLES * N
    assert GM.install({kind: [(rows, TILE)] for kind in GM.GEMMS}) is True
    inner = DT.self_attention
    monkeypatch.setattr(DT, "self_attention", lambda *a, **k: inner(*a, **k))      # something wraps the lever's function
    GM.uninstall()                                                                 # ... so it cannot be taken out of the chain
    monkeypatch.setenv("AF3_FASTER_DITGEMM_MAX_TOKENS", str(N - 1))
    assert GM.install({kind: [(rows, TILE)] for kind in GM.GEMMS}) is True         # a new install that serves nothing at this size
    before = dict(GM._STATE["traced"])
    _, out = _run(FH, SB, params)
    assert GM._STATE["traced"] == before                                           # the first install's wrapper did not come back to life
    np.testing.assert_array_equal(out, ref)


def test_sizes_without_a_tile_run_xlas_product(levers, monkeypatch):
    GM_, FH, SB = levers
    params, ref = _run(FH, SB)
    rows = SAMPLES * N
    assert GM.install({kind: [(rows - 1, TILE)] for kind in GM.GEMMS}) is True     # the table ends below this size
    GM._STATE["served"].clear()
    _, out = _run(FH, SB, params)
    # (the batching rule also traces the product for one sample, 64 rows; only the folded call is in the program)
    assert sorted(k for k in GM._STATE["served"] if f":{rows}:" in k) == sorted(f"{kind}:{rows}:cublas" for kind in GM.GEMMS)
    assert np.abs(out - ref).max() < 0.03 * np.abs(ref).max()
    GM.uninstall()
    monkeypatch.setenv("AF3_FASTER_DITGEMM_MAX_TOKENS", str(N - 1))               # the token bound: the Linear layers, untouched
    assert GM.install({kind: [(rows, TILE)] for kind in GM.GEMMS}) is True
    before = dict(GM._STATE["traced"])
    _, out = _run(FH, SB, params)
    assert GM._STATE["traced"] == before
    np.testing.assert_array_equal(out, ref)


def test_no_table_for_the_capability_means_no_lever(monkeypatch):
    monkeypatch.setattr(profiles, "device", lambda: profiles.Device(name="x", cc="7.5"))
    assert GM.install() is False and not GM._STATE["installed"]
    monkeypatch.setenv("AF3_FASTER_LAUNCH_DITGEMM", "bm=64,bn=64")                 # an incomplete tile: reported, ignored
    assert GM.forced_cfg() is None
    monkeypatch.setenv("AF3_FASTER_LAUNCH_DITGEMM", "bm=64,bn=64,bk=32,num_warps=4,num_stages=3")
    assert GM.forced_cfg() == dict(bm=64, bn=64, bk=32, num_warps=4, num_stages=3)


def test_table_builder_picks_one_tile_for_the_cards_of_a_capability(tmp_path):
    """tools/make_dit_gemm_table.py: the tile closest to every card's own best; a cell that is slower on one card stays on the reference."""
    import importlib.util
    import json
    import pathlib
    tool = pathlib.Path(__file__).resolve().parents[1] / "tools" / "make_dit_gemm_table.py"
    if not tool.exists():
        pytest.skip("not a source tree")
    spec = importlib.util.spec_from_file_location("make_dit_gemm_table", tool)
    T = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(T)

    def rec(product, rows, ref, tiles):
        return "JSON " + json.dumps({"tokens": rows // 5, "product": product, "rows": rows, "reference_us": ref, "tiles": tiles})

    a = [64, 64, 32, 4, 3]
    b = [128, 128, 32, 8, 3]
    card1 = [rec("out", 320, 10.0, [[6.0, *a, 0.0], [9.0, *b, 0.0]]),             # 128 does not divide 320 rows: tile b is not a candidate
             rec("out", 640, 12.0, [[8.0, *b, 0.0], [8.4, *a, 0.0]]),
             rec("out", 1280, 20.0, [[21.0, *a, 0.0], [30.0, *b, 0.0]]),           # 0.95x on this card: slower than the reference
             rec("trans", 320, 10.0, [[9.95, *a, 0.0]]),                           # 1.005x here, 1.5x on the other card: kept
             rec("glu", 320, 28.0, [[19.0, 32, 64, 32, 4, 4, 0.0], [5.0, 32, 32, 32, 4, 4, 9.0]])]   # the fastest tile is wrong (deviation 9)
    card2 = [rec("out", 320, 11.0, [[7.0, *a, 0.0]]),
             rec("out", 640, 12.0, [[11.0, *b, 0.0], [8.0, *a, 0.0]]),
             rec("out", 1280, 30.0, [[15.0, *a, 0.0]]),
             rec("trans", 320, 15.0, [[10.0, *a, 0.0]]),
             rec("glu", 320, 20.0, [[16.0, 32, 64, 32, 4, 4, 0.0]])]
    p1, p2 = tmp_path / "card1.log", tmp_path / "card2.log"
    p1.write_text("noise\n" + "\n".join(card1) + "\n")
    p2.write_text("\n".join(card2) + "\n")
    table, notes = T.build(T.read([str(p1), str(p2)]))
    assert table["out"] == [[640, a]]                                              # 320 and 640 merged; 1280 dropped (trailing reference cell)
    assert table["glu"] == [[320, [32, 64, 32, 4, 4]]] and table["qkvg"] == [] and table["trans"] == [[320, a]]
    assert any("-> reference" in n for n in notes)
    parsed = GM.parse_table(table)                                                 # what the builder prints is what the lever reads
    assert GM.pick("out", 640, 768, 768, parsed) == dict(zip(GM.FIELDS, a)) and GM.pick("out", 1280, 768, 768, parsed) is None
