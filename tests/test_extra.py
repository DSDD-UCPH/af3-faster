"""CPU tests of the extra levers' plumbing: profile table, settings lookup, unroll and atom-key plans, CLI flags. No GPU needed."""
from __future__ import annotations

import json
import math

import pytest

from af3_faster import cli, profiles
from af3_faster.extra import config
from af3_faster.extra import diffusion_unroll as DU
from af3_faster import extra

B304 = "alphafold3==3.0.4"
B317 = "alphafold3-colabfold==3.1.7"
DEV = {
    "5090": profiles.Device("NVIDIA GeForce RTX 5090", "12.0"),
    "5080": profiles.Device("NVIDIA GeForce RTX 5080", "12.0"),
    "4090": profiles.Device("NVIDIA GeForce RTX 4090", "8.9"),
    "4070tis": profiles.Device("NVIDIA GeForce RTX 4070 Ti SUPER", "8.9"),
    "3090ti": profiles.Device("NVIDIA GeForce RTX 3090 Ti", "8.6"),
    "h100": profiles.Device("NVIDIA H100", "9.0"),
    "a100": profiles.Device("NVIDIA A100-SXM4-40GB", "8.0"),
    "none": profiles.Device(),
}
DC = ("h100", "a100")   # data-center cards whose capability has an entry


def test_profile_table_is_well_formed():
    from af3_faster.extra import atom_keys as AK
    table = profiles.load({})
    assert set(table) >= {"defaults", "compute_capability", "validated_builds"}
    for entry in [table["defaults"]] + list(table["compute_capability"].values()):
        assert set(entry.get("levers", ())) <= set(extra.LEVERS)
        s = entry.get("settings", {})
        if "UNROLL" in s:
            DU.parse_plan(s["UNROLL"])
        if "ATOM_KEYS" in s:
            AK.parse_plan(s["ATOM_KEYS"])
        assert "match" not in entry and "name" not in entry            # keyed by compute capability, never by card model
    for cc in table["compute_capability"]:
        assert cc.replace(".", "").isdigit(), cc
    for levers in table["validated_builds"].values():
        assert set(levers) <= set(extra.LEVERS)
    assert table["defaults"]["levers"] and "UNROLL" in table["defaults"]["settings"]


def test_same_levers_on_every_gpu_and_only_launch_settings_differ():
    ref = profiles.resolve(DEV["none"], B304, {})
    assert ref.id == "default"
    for key, dev in DEV.items():
        p = profiles.resolve(dev, B304, {})
        differs = {k for k in set(p.settings) | set(ref.settings) if p.settings.get(k) != ref.settings.get(k)}
        mem_unroll = {"UNROLL"} if p.id in ("8.0", "8.6", "8.9", "9.0", "12.0", "12.1") else set()    # measured there: full unroll above 1024 tokens, bounded by memory
        dit = {"DIT_MIN_TOKENS"} if p.id in ("8.0", "8.6", "8.9", "9.0", "12.0", "12.1") else set()   # dit_rowshared with its size bound
        assert set(p.levers) - set(ref.levers) == ({"dit_rowshared"} if dit else set()) and set(ref.levers) <= set(p.levers), key
        keys = {"ATOM_KEYS"} if p.id in ("8.6", "8.9") else set()                        # the atom key window read in place: 2 % per seed there
        hoist = {"OF3_HOIST_MAX_TOKENS"} if p.id in ("8.0", "9.0", "12.0") else set()    # OpenFold3's resident token logits: these fit more per GiB
        between = {"PAIR_RAGGED", "DITGEMM_RAGGED", "DITATTN_RAGGED"} if p.id in ("8.6", "8.9", "12.0") else set()   # token counts between multiples of 64 on the fused path: measured there
        between = {"PAIR_RAGGED", "DITATTN_RAGGED"} if p.id == "12.1" else between       # GB10: no dit_gemm table; measured at buckets 32-736 in steps of 32
        core = {"ROWATTN_TOKENS"} if p.id == "12.1" else set()                           # GB10: the row-shared core where its lent table serves cd_triatt
        resln = {"DIT_FLAT_RESLN"} if p.id in ("8.6", "8.9", "12.0", "12.1") else set()   # dit_flat's residual + adaptive LayerNorm kernel: measured there
        assert differs & {"DIT_FLAT_RESLN"} == resln, (key, differs)
        masked = {"PAIRFUSE_STREAM_MASKED", "DIT_FLAT_RESLN_MASKED"} if p.id == "8.9" else set()   # OpenFold3's masked transitions on the fused kernels: 2-4 % per seed there
        assert differs & {"PAIRFUSE_STREAM_MASKED", "DIT_FLAT_RESLN_MASKED"} == masked, (key, differs)
        assert all(k.startswith("LAUNCH_") for k in differs - mem_unroll - dit - keys - hoist - between - core - resln - masked), (key, differs)   # otherwise an entry only changes how a kernel is launched
        assert ("ROWATTN_TOKENS" in differs) == bool(core), (key, differs)
        assert ("ATOM_KEYS" in differs) == bool(keys) and ("OF3_HOIST_MAX_TOKENS" in differs) == bool(hoist), (key, differs)
        assert differs & {"PAIR_RAGGED", "DITGEMM_RAGGED", "DITATTN_RAGGED"} == between, (key, differs)
        assert p.settings["UNROLL"] == ("1024:full,mem400:full,*:inner" if mem_unroll else "1024:full,*:inner"), key
    p = profiles.resolve(DEV["5090"], B304, {})
    assert p.id == "12.0" and p.settings["LAUNCH_ROWATTN"] == "bq=128"         # measured on 12.0: the wider query block
    assert p.settings["DIT_MIN_TOKENS"] == "1280"                              # RTX 5090: dit_rowshared pays from 1280 tokens
    assert profiles.resolve(DEV["5080"], B304, {}).settings == p.settings      # by compute capability, not by card
    gb10 = profiles.resolve(profiles.Device("NVIDIA GB10", "12.1"), B304, {})
    assert gb10.tiles_from == "12.0" and gb10.settings["LAUNCH_ROWATTN"]       # settings do not follow tiles_from: its own entry
    # 12.0 and 12.1 have another lever set: the diffusion attention on the row-shared kernel, from 1280 and from 640 tokens (RTX 5090, GB10)
    assert set(gb10.levers) - set(ref.levers) == {"dit_rowshared"} and set(ref.levers) <= set(gb10.levers)
    assert gb10.settings["DIT_MIN_TOKENS"] == "640" and "DIT_MIN_TOKENS" not in ref.settings
    assert gb10.settings["UNROLL"] == "1024:full,mem400:full,*:inner"          # 4299 tokens on the GB10: 4096 runs fully unrolled
    assert gb10.settings["PAIR_RAGGED"] == gb10.settings["DITATTN_RAGGED"] == "1" and gb10.settings.get("DITGEMM_RAGGED", "0") == "0"
    # the GB10 between multiples of 64: the 64-wide query block up to 959 tokens (the row-shared core's range), the product's summed
    # axis at 704 from 608 to 695 tokens, and the row-shared core where the lent table serves cd_triatt (224-384 tokens)
    assert gb10.settings["LAUNCH_ROWATTN"] == "bq=128,bq1=64,n1=960" and gb10.settings["LAUNCH_TRIMUL_PAD"] == "608-695=704"
    assert gb10.settings["ROWATTN_TOKENS"] == "224-384"
    assert not any("ROWATTN_TOKENS" in profiles.resolve(d, B304, {}).settings for k, d in DEV.items() if d.cc != "12.1")
    assert gb10.settings["LAUNCH_TRANSITION"] == "t=128,num_warps=8,num_stages=1,pl=1"   # the fused pair logits; the 12.0 row-tile steps gave nothing there
    for key in ("4090", "3090ti"):
        dit_from = {"4090": "1024", "3090ti": "512"}                           # 8.9 / 8.6: where dit_rowshared reaches 2 % per seed
        want = dict(ref.settings, UNROLL="1024:full,mem400:full,*:inner", DIT_MIN_TOKENS=dit_from[key], ATOM_KEYS="window")   # the key window read in place
        want.update(PAIR_RAGGED="1", DITGEMM_RAGGED="1", DITATTN_RAGGED="1", DIT_FLAT_RESLN="1,1")                     # 8.9 (RTX 4090, RTX 4070 SUPER) and 8.6 (RTX 3090 Ti): buckets between multiples of 64
        want.update(LAUNCH_TRIMUL="t1=64,w1=8,fsc=4,ft=64,fw=4,fs=1")          # 8.9 and 8.6: the fpf_trimul prologue with its output channels in four chunks
        if key == "4090":                                                      # 8.9: the pair transition's kernel also writes the single track's pair logits
            want.update(LAUNCH_TRANSITION="t=128,num_warps=8,num_stages=1,pl=1")
            want.update(PAIRFUSE_STREAM_MASKED="1", DIT_FLAT_RESLN_MASKED="1")   # 8.9: OpenFold3's masked transitions keep both fused kernels
        assert profiles.resolve(DEV[key], B304, {}).settings == want, key
    # the data-center capabilities with a kit table and compiled kit kernels (9.0 measured on an H100, 8.0 on an A100): the kit's own
    # launch of the transition and triangle-multiplication kernels (an empty setting), dit_rowshared from 1024 tokens (640 on 9.0), the memory-bound plan
    for key in DC:
        p = profiles.resolve(DEV[key], B304, {})
        want = dict(ref.settings, UNROLL="1024:full,mem400:full,*:inner", DIT_MIN_TOKENS={"8.0": "1024", "9.0": "640"}[p.id], LAUNCH_TRANSITION="", LAUNCH_TRIMUL="")
        # OpenFold3's token logits fit resident up to 3328 tokens on the A100 and 4736 on the H100: one line, capped at the default's 24 GB value on 8.0
        want["OF3_HOIST_MAX_TOKENS"] = {"8.0": "mem604res8.3,mem540res0.7", "9.0": "mem540res0.7"}[p.id]
        assert p.id == DEV[key].cc and p.settings == want, key
        assert set(p.levers) - set(ref.levers) == {"dit_rowshared"}, key
        assert config.parse_launch("TRIMUL", p.settings["LAUNCH_TRIMUL"]) == {} and config.parse_launch("TRANSITION", p.settings["LAUNCH_TRANSITION"]) == {}, key


def test_lever_without_measured_gain_is_opt_in():
    prof = profiles.resolve(DEV["5090"], B304, {})
    assert "token_logits_hoist" not in prof.levers and "token_logits_hoist" in extra.LEVERS
    assert extra.plan({"AF3_FASTER_EXTRA": "token_logits_hoist,pairfuse"}, prof)[1] == ("token_logits_hoist", "pairfuse")
    assert {"pairfuse", "diffusion_unroll", "template_dedup", "atom_keys"} <= set(extra.plan({}, prof)[1])


def test_padding_levers_are_defaults_and_the_key_window_follows_the_capability():
    """msa_rows and atom_rows remove padded rows on any hardware: every capability, and the defaults an unmeasured one gets. Reading
    the key window in place reached 2 % per seed in both repeats on 8.6 and 8.9 cards only; token_logits_hoist on none."""
    table = profiles.load({})
    assert {"msa_rows", "atom_rows"} <= set(table["defaults"]["levers"]) and table["defaults"]["settings"]["ATOM_KEYS"] == "proj"
    for key, dev in DEV.items():
        prof = profiles.resolve(dev, B304, {})
        assert {"msa_rows", "atom_rows"} <= set(prof.levers) and "token_logits_hoist" not in prof.levers, key
        assert {"msa_rows", "atom_rows"} <= set(extra.plan({}, prof)[1]), key
        assert prof.settings["ATOM_KEYS"] == ("window" if dev.cc in ("8.6", "8.9") else "proj"), key
    assert extra.LEVERS.index("msa_rows") > extra.LEVERS.index("atom_keys")          # installed after the model-side levers they do not touch


def test_compute_capability_entry_carries_generation_data():
    p = profiles.resolve(DEV["3090ti"], B304, {})
    assert p.id == "8.6" and p.tiles and "attn_default" in p.tiles
    assert profiles.resolve(DEV["4090"], B304, {}).tiles is None
    # the same entry for any card of that capability, whatever its name
    assert profiles.resolve(profiles.Device("NVIDIA GeForce RTX 3080", "8.6"), B304, {}).tiles == p.tiles


def test_profile_by_compute_capability_and_unknown():
    assert profiles.resolve(DEV["none"], B304, {"AF3_FASTER_GPU_PROFILE": "8.6"}).id == "8.6"
    assert profiles.resolve(DEV["3090ti"], B304, {"AF3_FASTER_GPU_PROFILE": "default"}).tiles is None
    with pytest.raises(ValueError):
        profiles.resolve(DEV["none"], B304, {"AF3_FASTER_GPU_PROFILE": "7.5"})


def test_user_file_merges_over_the_table(tmp_path):
    f = tmp_path / "mine.json"
    f.write_text(json.dumps({"defaults": {"settings": {"UNROLL": "*:off"}},
                             "compute_capability": {"10.3": {"settings": {"LAUNCH_TRIMUL": "t1=32,w1=4"}, "tiles_from": "8.9"}},
                             "validated_builds": {"alphafold3==9.9.9": ["pairfuse"]}}))
    env = {"AF3_FASTER_GPU_PROFILES": str(f)}
    p = profiles.resolve(profiles.Device("NVIDIA B300", "10.3"), B304, env)   # a capability without an entry in the built-in table
    assert (p.id, p.settings["UNROLL"], p.settings["LAUNCH_TRIMUL"], p.tiles_from) == ("10.3", "*:off", "t1=32,w1=4", "8.9")
    h = profiles.resolve(DEV["h100"], B304, env)                              # a built-in entry's own setting stays over the user's default
    assert h.settings["UNROLL"] == "1024:full,mem400:full,*:inner" and h.settings["LAUNCH_TRIMUL"] == ""
    assert "ATOM_KEYS" in p.settings                                    # the other defaults stay
    assert profiles.resolve(DEV["5090"], B304, env).settings["LAUNCH_TRIMUL"] == profiles.resolve(DEV["5090"], B304, {}).settings["LAUNCH_TRIMUL"]
    assert profiles.resolve(DEV["3090ti"], B304, env).tiles                # built-in entries are kept
    assert profiles.validated_levers("alphafold3==9.9.9", profiles.load(env)) == ("pairfuse",)


def test_tiles_from_borrows_kit_tables_and_table_entries(tmp_path):
    f = tmp_path / "mine.json"
    f.write_text(json.dumps({"compute_capability": {"7.5": {"tiles_from": "8.6"}, "8.7": {"tiles_from": "8.9"}}}))
    env = {"AF3_FASTER_GPU_PROFILES": str(f)}
    own = profiles.resolve(DEV["3090ti"], B304, env).tiles
    p = profiles.resolve(profiles.Device("x", "7.5"), B304, env)
    assert (p.id, p.tiles_from) == ("7.5", "8.6") and p.tiles == own          # 8.6's rows live in this table: they come along
    q = profiles.resolve(profiles.Device("y", "8.7"), B304, env)
    assert q.tiles is None and q.tiles_from == "8.9"                          # 8.9's table is the kit's: looked up at install


def test_profile_tiles_expand_over_the_safe_rows():
    from af3_faster._core.kernels import fpf_pallas_serve as S
    prof = profiles.resolve(DEV["3090ti"], B304, {})
    table = profiles.expand_tiles(prof.tiles, S.SAFE_TABLE)
    assert set(S.SAFE_TABLE) <= set(table) and "source" not in table
    assert table["trimul_f32"] == S.SAFE_TABLE["trimul_f32"]                    # unmeasured rows stay the safe ones
    assert table["attn_default"]["bk"] == 32 and S.SAFE_TABLE["attn_default"]["bq"] == 32      # the base is not modified
    by_n = table["attn_by_n"]
    assert by_n[1024] == {"bq": 128, "bk": 32, "sa": 3} and 960 not in by_n and 1472 not in by_n
    assert by_n[1600] == {"bk": 64} and by_n[2048] == {"bq": 128, "bk": 64} and by_n[5120] == {"bq": 128, "bk": 64}
    for n in (256, 320, 1024, 1536, 1600, 2048):                                # every row must be a tile set that divides 64-multiples
        row = {**table["attn_default"], **by_n.get(n, {})}
        assert all(n % row[k] == 0 for k in ("t1", "t2", "bq", "bk")), (n, row)
    assert profiles.apply_tiles(profiles.resolve(DEV["4090"], B304, {}), DEV["4090"]) == "kit"       # 8.9 has an entry (a setting), no tile rows
    assert profiles.apply_tiles(prof, profiles.Device("x", "8.9")) == "kit"      # a capability with a kit table keeps it


def test_own_rows_go_on_top_of_a_borrowed_table(tmp_path):
    from af3_faster._core.kernels import fpf_pallas_serve as S
    f = tmp_path / "mine.json"
    rows = {"source": "test", "trimul": {"t1": 32, "w1": 4, "s1": 2, "t2": 32, "w2": 4, "s2": 2, "ein": "xla"},
            "attn_by_n": {"1536-2048/256": {"bq": 128, "sa": 2}}}
    f.write_text(json.dumps({"compute_capability": {"12.7": {"tiles_from": "9.0", "tiles": rows}, "12.8": {"tiles_from": "9.0"},
                                                    "12.9": {"tiles_from": "12.7", "tiles": {"attn_by_n": {"2048": {"bk": 64}}}}}}))
    env = {"AF3_FASTER_GPU_PROFILES": str(f)}
    lender = json.dumps(S.TILE_TABLES["9.0"], sort_keys=True)
    try:
        dev = profiles.Device("x", "12.7")
        assert profiles.apply_tiles(profiles.resolve(dev, B304, env), dev) == "profile:12.7"
        table = S.TILE_TABLES["12.7"]
        assert table["trimul"]["t1"] == 32                                       # the entry's own row
        assert table["attn_default"] == S.TILE_TABLES["9.0"]["attn_default"]     # a row it does not name: the borrowed table's
        assert sorted(table["attn_by_n"]) == [1024, 1536, 1792, 2048]            # its pair sizes are added to the borrowed ones
        assert table["attn_by_n"][1024] == S.TILE_TABLES["9.0"]["attn_by_n"][1024]
        dev = profiles.Device("y", "12.8")
        assert profiles.apply_tiles(profiles.resolve(dev, B304, env), dev) == "from:9.0"
        assert S.TILE_TABLES["12.8"] == S.TILE_TABLES["9.0"]
        dev = profiles.Device("z", "12.9")                                       # a chain: 9.0's table, 12.7's rows, then its own
        assert profiles.apply_tiles(profiles.resolve(dev, B304, env), dev) == "profile:12.9"
        assert S.TILE_TABLES["12.9"]["trimul"]["t1"] == 32 and S.TILE_TABLES["12.9"]["attn_by_n"][2048] == {"bk": 64}
        assert S.TILE_TABLES["12.9"]["attn_by_n"][1536] == {"bq": 128, "sa": 2}
    finally:
        for cc in ("12.7", "12.8", "12.9"):
            S.TILE_TABLES.pop(cc, None)
            S.TILE_TABLES_SOURCE.pop(cc, None)
    assert json.dumps(S.TILE_TABLES["9.0"], sort_keys=True) == lender            # the lender's table is not modified


def test_built_in_12x_entries():
    from af3_faster._core.kernels import fpf_pallas_serve as S
    base = S.TILE_TABLES["12.0"]
    before = json.dumps(base, sort_keys=True)
    assert profiles.apply_tiles(profiles.resolve(DEV["5090"], B304, {}), DEV["5090"]) == "kit"    # 12.0: a setting, no rows
    assert S.TILE_TABLES["12.0"] is base
    gb10 = profiles.Device("NVIDIA GB10", "12.1")
    try:
        assert profiles.apply_tiles(profiles.resolve(gb10, B304, {}), gb10) == "profile:12.1"     # the 12.0 table with the GB10's own rows
        t = S.TILE_TABLES["12.1"]
        assert t["trimul"]["t1"] == 32 and base["trimul"]["t1"] == 64
        assert t["attn_default"] == base["attn_default"] and t["attn_f32_default"] == base["attn_f32_default"]   # rows it does not name: 12.0's
        by_n, tri_by_n = t["attn_by_n"], t["trimul_by_n"]
        assert by_n[1024] == base["attn_by_n"][1024]                                  # 12.0's row at 1024 is kept
        assert by_n[256]["bq"] == 128 and by_n[1792] == {"bq": 128, "bk": 32, "wa": 4, "sa": 3} and by_n[2048]["sa"] == 2
        assert all(n not in by_n for n in (320, 1152, 2176))                            # between the measured rows the default row serves
        assert tri_by_n[128] == base["trimul"] and tri_by_n[2112] == base["trimul"]    # 12.0's trimul row below 256 and above 2048 tokens
        assert all(n not in tri_by_n for n in (256, 1024, 2048))
        for n in range(64, 5121, 64):                                                  # every row must be a tile set that divides the pair size
            attn = {**t["attn_default"], **by_n.get(n, {})}
            tri = {**t["trimul"], **tri_by_n.get(n, {})}
            assert all(n % attn[k] == 0 for k in ("t1", "t2", "bq", "bk")), (n, attn)
            assert all(n % tri[k] == 0 for k in ("t1", "t2")), (n, tri)
    finally:
        S.TILE_TABLES.pop("12.1", None)
        S.TILE_TABLES_SOURCE.pop("12.1", None)
    assert json.dumps(S.TILE_TABLES["12.0"], sort_keys=True) == before                # the 12.0 table is not modified


def test_entry_rows_extend_a_capability_with_a_kit_table(tmp_path):
    from af3_faster._core.kernels import fpf_pallas_serve as S
    f = tmp_path / "mine.json"
    f.write_text(json.dumps({"compute_capability": {"9.0": {"tiles_from": "8.0", "tiles": {"source": "test rows",
                                                                                       "attn_by_n": {"2048-2176/64": {"bk": 32}}}}}}))
    env = {"AF3_FASTER_GPU_PROFILES": str(f)}
    dev = DEV["h100"]
    kit_table, kit_source = S.TILE_TABLES["9.0"], S.TILE_TABLES_SOURCE["9.0"]
    try:
        for _ in range(2):                                                       # applying twice gives the same table
            assert profiles.apply_tiles(profiles.resolve(dev, B304, env), dev) == "profile:9.0"
            table = S.TILE_TABLES["9.0"]
            assert table["trimul"] == kit_table["trimul"] and table["attn_default"] == kit_table["attn_default"]   # tiles_from is not used:
            assert sorted(table["attn_by_n"]) == [1024, 2048, 2112, 2176]                                          # it has its own kit table
            assert S.TILE_TABLES_SOURCE["9.0"] == f"{kit_source}; test rows"
        assert sorted(kit_table["attn_by_n"]) == [1024]                          # the kit's table object is not edited
        assert profiles.apply_tiles(profiles.resolve(dev, B304, {**env, "AF3_FASTER_GPU_PROFILE": "default"}), dev) == "default"
    finally:
        S.TILE_TABLES["9.0"], S.TILE_TABLES_SOURCE["9.0"] = kit_table, kit_source


def test_validated_levers_gate_the_plan():
    prof = profiles.resolve(DEV["5090"], B304, {})
    _, wanted, skipped = extra.plan({}, prof)
    assert "of3_logits_hoist" in skipped and "of3_logits_hoist" not in wanted and "pairfuse" in wanted and "atom_keys" in wanted
    prof317 = profiles.resolve(DEV["5090"], B317, {})
    _, wanted317, skipped317 = extra.plan({}, prof317)
    assert {"atom_keys", "dit_rowshared", "of3_logits_hoist"} <= set(wanted317)                      # measured with OpenFold3 weights,
    # every default lever serves the ColabFold build (measured with OpenFold3 weights; msa_rows / atom_rows act for
    # AlphaFold 3, OpenFold3 and OpenBind 0 weights only there: extra/model_gate.py), and dit_flat has a seam on each tree
    assert set(skipped317) == set() and {"dit_cond_merge", "dit_gemm", "dit_flat", "msa_rows", "atom_rows"} <= set(wanted317)
    assert {"dit_cond_merge", "dit_gemm", "dit_flat"} <= set(wanted) and set(skipped) == {"of3_logits_hoist"}
    prof = profiles.resolve(DEV["5090"], "alphafold3==0.0.1", {})
    assert extra.plan({}, prof)[1] == ()                                   # unknown build: nothing installed ...
    assert extra.plan({"AF3_FASTER_EXTRA_FORCE": "1"}, prof)[1] == prof.levers   # ... unless forced


def test_selection_names_and_legacy_variable():
    assert extra.selection({}) is None
    assert extra.selection({"AF3_FASTER_EXTRA": "none"}) == ()
    assert extra.selection({"AF3X_LEVERS": "none"}) == ()
    assert extra.selection({"AF3_FASTER_EXTRA": "all"}) == extra.LEVERS
    assert extra.selection({"AF3X_LEVERS": "pairfuse, template_dedup"}) == ("pairfuse", "template_dedup")
    assert extra.selection({"AF3_FASTER_EXTRA": "default", "AF3X_LEVERS": "none"}) is None       # the new name wins
    with pytest.raises(ValueError):
        extra.selection({"AF3_FASTER_EXTRA": "msa_bucket"})


def test_settings_precedence():
    config.set_profile({"UNROLL": "from-profile"})
    try:
        assert config.get("UNROLL", "d", {}) == "from-profile"
        assert config.get("UNROLL", "d", {"AF3X_UNROLL": "legacy"}) == "legacy"
        assert config.get("UNROLL", "d", {"AF3X_UNROLL": "legacy", "AF3_FASTER_UNROLL": "new"}) == "new"
        assert config.get("OTHER", "d", {}) == "d"
        assert config.flag("X", True, {"AF3_FASTER_X": "0"}) is False and config.flag("X", False, {"AF3X_X": "1"}) is True
    finally:
        config.set_profile({})


def test_launch_settings_parse():
    config.set_profile({"LAUNCH_TRIMUL": "t1=64,w1=8"})
    try:
        assert config.launch("TRIMUL", {}) == {"t1": 64, "w1": 8}
        assert config.launch("TRIMUL", {"AF3_FASTER_LAUNCH_TRIMUL": "t1=32"}) == {"t1": 32}       # the environment replaces the profile's
        assert config.launch("TRIMUL", {"AF3_FASTER_LAUNCH_TRIMUL": ""}) == {}                    # ... and can switch it off
        assert config.launch("ROWATTN", {}) == {}
    finally:
        config.set_profile({})
    defaults = profiles.load({})["defaults"]["settings"]
    config.set_profile(defaults)
    try:
        for key in defaults:
            if key.startswith("LAUNCH_"):
                assert config.launch(key[len("LAUNCH_"):], {})
    finally:
        config.set_profile({})


def test_unroll_plan():
    plan = DU.parse_plan("447:p3-4,1024:full,*:inner")
    assert DU.mode_for(64, plan) == ("partial", (3, 4))
    assert DU.mode_for(447, plan) == ("partial", (3, 4))
    assert DU.mode_for(448, plan) == ("full", None) and DU.mode_for(1024, plan) == ("full", None)
    assert DU.mode_for(2048, plan) == ("inner", None)
    assert DU.mode_for(2048, DU.parse_plan("1024:full")) == ("off", None)       # beyond the last bound: the loop
    assert DU.parse_plan("*:partial") == [(math.inf, ("partial", (3, 4)))]
    default = DU.parse_plan(DU.DEFAULT_PLAN)
    assert all(DU.mode_for(n, default) == ("full", None) for n in (64, 128, 256, 512, 1024)) and DU.mode_for(1088, default) == ("inner", None)
    mem = "1024:full,mem400:full,*:inner"                                        # a bound from the memory XLA may use: 400 * sqrt(GiB) tokens
    assert DU.mode_for(1536, DU.parse_plan(mem, 15.4)) == ("full", None) and DU.mode_for(1600, DU.parse_plan(mem, 15.4)) == ("inner", None)
    assert DU.mode_for(1920, DU.parse_plan(mem, 23.4)) == ("full", None) and DU.mode_for(2048, DU.parse_plan(mem, 23.4)) == ("inner", None)
    cap = "1024:full,mem400max2048:full,*:inner"                                 # the same bound, at most 2048 tokens
    assert DU.parse_plan(cap, 15.4) == DU.parse_plan(mem, 15.4) and DU.parse_plan(cap, 31.0)[1] == (2048, ("full", None)) and DU.parse_plan(cap) == default
    assert DU.parse_plan(mem) == default and DU.parse_plan(mem, 4.0) == default   # unknown limit, or a bound below 1024: the entry is skipped
    mixed = "1024:full,mem400:full,2048:inner,*:off"                                # valid on every card: 15.4 GiB -> 1569, 31 GiB -> 2227 tokens
    assert [b for b, _ in DU.parse_plan(mixed, 15.4)] == [1024, 1569, 2048, math.inf]
    assert [b for b, _ in DU.parse_plan(mixed, 31.0)] == [1024, 2227, math.inf] and DU.mode_for(2100, DU.parse_plan(mixed, 31.0)) == ("full", None)
    assert [b for b, _ in DU.parse_plan(mixed)] == [1024, 2048, math.inf]
    for bad in ("memx:full,*:inner", "12a:full", "1024:full,512:inner"):
        with pytest.raises(ValueError, match="diffusion_unroll"):
            DU.parse_plan(bad)                                                      # also without a memory limit


def test_dit_min_tokens_and_launch_values_are_checked(monkeypatch):
    from af3_faster.extra import config as C
    from af3_faster.extra import dit_rowshared as DR
    for raw, want in (("640", 640), ("640.0", 640), ("", 0), (" 1024 ", 1024)):
        monkeypatch.setenv("AF3_FASTER_DIT_MIN_TOKENS", raw)
        assert DR.min_tokens() == want
    for raw in ("off", "-1", "640.5"):
        with pytest.raises(ValueError, match="DIT_MIN_TOKENS"):
            DR.parse_min_tokens(raw)
    with pytest.raises(ValueError, match="LAUNCH_DITATTN"):
        C.parse_launch("DITATTN", "bq=")
    with pytest.raises(ValueError, match="LAUNCH_DITATTN"):
        C.parse_launch("DITATTN", "bq")
    assert C.parse_launch("TRIMUL", " t1=64, w1=8 ,") == {"t1": 64, "w1": 8}
    monkeypatch.setenv("AF3_FASTER_LAUNCH_DITATTN", "bq=128,bk=64")
    assert DR.launch_cfg()["bq"] == 128 and DR.launch_cfg()["rows"] == 1
    for bad in ("512:full,256:inner", "64:sideways"):
        with pytest.raises(ValueError):
            DU.parse_plan(bad)


def _legacy_mode(n, env):
    """The size logic of af3x 0.1 (diffusion_unroll.UnrolledDiffusionHead.__call__), kept here as the reference."""
    big = n > int(env.get("AF3X_UNROLL_MAX_N", "1024"))
    small = n < int(env.get("AF3X_UNROLL_MIN_N", "448"))
    if small:
        return env.get("AF3X_UNROLL_SMALL", "inner") if n <= int(env.get("AF3X_UNROLL_INNER_MAX_N", "320")) else "off"
    return env.get("AF3X_UNROLL_BIG", "off") if big else "full"


def test_unroll_plan_per_block_pair_ln(monkeypatch):
    """OpenFold3-type weights run the nested stacks only at every size (no gain measured from full unroll); a plan from the environment is kept."""
    mem = "1024:full,mem400:full,*:inner"
    plan, bare = DU.parse_plan(mem, 31.0), DU.parse_plan(mem, None)
    assert DU.mode_for(1536, DU.plan_for_model(False, plan, bare, False)) == ("full", None)
    assert DU.mode_for(1536, DU.plan_for_model(True, plan, bare, False)) == ("inner", None)
    assert DU.mode_for(1024, DU.plan_for_model(True, plan, bare, False)) == DU.mode_for(64, DU.plan_for_model(True, plan, bare, False)) == ("inner", None)
    assert DU.mode_for(1536, DU.plan_for_model(True, plan, bare, True)) == ("full", None)
    for k in ("AF3_FASTER_UNROLL", "AF3X_UNROLL", *(f"{p}_{x}" for p in ("AF3_FASTER", "AF3X") for x in DU.LEGACY_KEYS)):
        monkeypatch.delenv(k, raising=False)
    assert not DU.explicit_plan()
    monkeypatch.setenv("AF3_FASTER_UNROLL", mem)
    assert DU.explicit_plan()
    assert not DU.per_block_pair_ln(None) and not DU.per_block_pair_ln("alphafold3")
    model_config = pytest.importorskip("alphafold3.model.model_config")
    monkeypatch.setattr(model_config, "PER_BLOCK_PAIR_LAYER_NORM", ("openfold3",), raising=False)
    assert DU.per_block_pair_ln("openfold3") and not DU.per_block_pair_ln("alphafold3") and not DU.per_block_pair_ln(None)


def test_legacy_unroll_knobs_give_the_same_modes():
    assert DU.legacy_plan(lambda k: None) is None
    cases = [
        {"AF3X_UNROLL_MIN_N": "1"},
        {"AF3X_UNROLL_INNER_MAX_N": "256"},
        {"AF3X_UNROLL_BIG": "inner", "AF3X_UNROLL_SMALL": "partial", "AF3X_UNROLL_INNER_MAX_N": "447"},
        {"AF3X_UNROLL_MIN_N": "100000", "AF3X_UNROLL_INNER_MAX_N": "100000", "AF3X_UNROLL_SMALL": "inner"},
        {"AF3X_UNROLL_MAX_N": "2048", "AF3X_UNROLL_SMALL": "off"},
        {"AF3X_UNROLL_MIN_N": "2000", "AF3X_UNROLL_BIG": "inner"},
    ]
    for env in cases:
        plan = DU.parse_plan(DU.legacy_plan(lambda k, env=env: config.from_env(k, env)))
        for n in (1, 64, 256, 257, 320, 321, 447, 448, 1024, 1025, 1999, 2000, 2048, 2049, 5120, 200000):
            want = _legacy_mode(n, env)
            got = DU.mode_for(n, plan)
            assert got == DU.parse_mode(want), (env, n, got, want)


def test_atom_keys_plan():
    from af3_faster.extra import atom_keys as AK
    plan = AK.parse_plan("256:proj,*:ln")
    subsets = lambda tokens: tokens * AK.ATOM_SLOTS_PER_TOKEN // AK.QUERIES_PER_SUBSET
    assert AK.mode_for_subsets(subsets(128), plan) == "proj" and AK.mode_for_subsets(subsets(256), plan) == "proj"
    assert AK.mode_for_subsets(subsets(320), plan) == "ln" and AK.mode_for_subsets(subsets(2048), plan) == "ln"
    assert AK.parse_plan("proj") == AK.parse_plan("*:proj") == AK.parse_plan("")
    assert AK.mode_for_subsets(subsets(1024), AK.parse_plan("512:ln")) == "off"          # beyond the last bound: stock order
    for bad in ("512:fast", "512:ln,256:proj"):
        with pytest.raises(ValueError):
            AK.parse_plan(bad)


def test_lever_modules_exist_for_every_name():
    import importlib.util
    for name in extra.LEVERS:
        assert importlib.util.find_spec(f"af3_faster.extra.{name}") is not None, name


def test_cli_consume_sets_environment():
    env = {}
    rest = cli.consume(["--json_path=a.json", "--extra=pairfuse", "--gpu-profile", "8.9", "--unroll=*:off", "--model_dir", "w"], env)
    assert rest == ["--json_path=a.json", "--model_dir", "w"]
    assert env == {"AF3_FASTER_EXTRA": "pairfuse", "AF3_FASTER_GPU_PROFILE": "8.9", "AF3_FASTER_UNROLL": "*:off"}
    env = {}
    assert cli.consume(["--no-extra", "x"], env) == ["x"] and env == {"AF3_FASTER_EXTRA": "none"}


def test_no_legacy_package_imports_in_sources():
    from pathlib import Path
    import af3_faster
    root = Path(af3_faster.__file__).parent
    for sub in ("extra", "hook"):
        for p in (root / sub).glob("*.py"):
            text = p.read_text()
            assert "from af3x" not in text and "import af3x" not in text.replace('importlib.import_module("af3x")', ""), p


def test_dit_rowshared_serves_only_the_diffusion_site_and_matches_a_float32_reference():
    import os
    import jax
    import jax.numpy as jnp
    import numpy as np
    from af3_faster._core.kernels.pallas import serve as PS
    from af3_faster.extra import dit_rowshared as DR

    assert "dit_rowshared" in extra.LEVERS and "dit_rowshared" in profiles.validated_levers(B304)
    assert "dit_rowshared" in profiles.validated_levers(B317)                   # measured with OpenFold3 weights (RTX 5090, GB10),
    original = PS.attention
    PS.attention = lambda *a, **k: "stock"
    os.environ["AF3_FASTER_DIT_ROWSHARED_INTERPRET"] = "1"                      # the Pallas kernel in interpret mode on the CPU
    try:
        assert DR.launch_cfg() == {"rows": 1, "bq": 64, "bk": 32, "num_warps": 4, "num_stages": 2, "group_rows": 32}
        os.environ["AF3_FASTER_LAUNCH_DITATTN"] = "rows=5,bq=128"
        assert DR.launch_cfg()["rows"] == 5 and DR.launch_cfg()["bq"] == 128 and DR.launch_cfg()["bk"] == 32
        del os.environ["AF3_FASTER_LAUNCH_DITATTN"]
        assert DR.install() is True
        B, N, H, D = 2, 64, 2, 48                                                # the model's head dim: zero-padded to 64 inside
        kq, kk, kv, kb = jax.random.split(jax.random.PRNGKey(0), 4)
        q, k, v = (jax.random.normal(x, (B, N, H, D), jnp.bfloat16) for x in (kq, kk, kv))
        bias = 2.0 * jax.random.normal(kb, (H, N, N), jnp.float32)
        mask = jnp.ones((B, N), jnp.bool_).at[1, 50:].set(False)
        call = lambda qq, *a, **kw: PS.attention(qq, k, v, bias, mask, 1.0 if a else D ** -0.5,
                                                 **{"word": "fast", "kind": "af3_dit", "direction": "fwd", "layout": "BSHD", **kw})
        out = call(q)
        assert out.shape == (B, N, H, D) and out.dtype == jnp.bfloat16 and not isinstance(out, str)
        qf, kf, vf = (x.astype(jnp.float32) for x in (q, k, v))
        s = jnp.einsum("bqhd,bkhd->bhqk", qf * D ** -0.5, kf) + bias[None]
        s = jnp.where(mask[:, None, None, :], s, -1e30)
        ref = jnp.einsum("bhqk,bkhd->bqhd", jax.nn.softmax(s, axis=-1), vf)
        assert float(np.abs(np.asarray(out, np.float32) - np.asarray(ref)).max()) < 0.03     # bf16 operands: the kernel's own error class
        assert DR.report()["served"] == 1 and PS.COUNTS.get("served:attention:rowshared@dit") == 1
        # everything else goes to the provider's own function; a diffusion call it cannot take is counted by reason
        assert call(q, 1, kind="af3_single") == "stock" and call(q, 1, word="exact") == "stock"
        assert call(q, 1, layout="BHSD") == "stock"                                                # form
        assert call(q.astype(jnp.float32), 1) == "stock"                                           # dtype
        assert call(jnp.zeros((B, 96, H, D), jnp.bfloat16), 1) == "stock"                          # shape: 96 is not a multiple of the 64-row tile
        assert DR.report()["aside"] == {"form": 1, "dtype": 1, "shape": 1} and DR.report()["served"] == 1
        # the model vectorises the diffusion head over its samples with jax.vmap, handing the function one sample at a time: the batching rule
        # must fold the sample axis into the kernel's rows (one launch, samples side by side) and give the same result as the direct call
        S = 3
        qs, ks, vs = (jax.random.normal(x, (S, 1, N, H, D), jnp.bfloat16) for x in (kq, kk, kv))
        masks = jnp.ones((N,), jnp.bool_).at[40:].set(False)[None]                                    # one mask [1, N], not vmapped
        scale = D ** -0.5
        under_vmap = jax.vmap(lambda a, b, c: PS.attention(a, b, c, bias, masks, scale, word="fast", kind="af3_dit", direction="fwd",
                                                           layout="BSHD"))(qs, ks, vs)
        assert under_vmap.shape == (S, 1, N, H, D) and DR.report()["vmapped"] == 1
        direct = PS.attention(qs[:, 0], ks[:, 0], vs[:, 0], bias, jnp.broadcast_to(masks, (S, N)), scale,
                              word="fast", kind="af3_dit", direction="fwd", layout="BSHD")
        assert float(np.abs(np.asarray(under_vmap[:, 0], np.float32) - np.asarray(direct, np.float32)).max()) == 0.0   # the same launch, the same bits
    finally:
        os.environ.pop("AF3_FASTER_DIT_ROWSHARED_INTERPRET", None)
        os.environ.pop("AF3_FASTER_LAUNCH_DITATTN", None)
        DR.uninstall()
        PS.attention = original
        PS.COUNTS.pop("served:attention:rowshared@dit", None)


def test_dit_rowshared_leaves_sizes_below_its_minimum_to_the_provider(monkeypatch):
    import jax.numpy as jnp
    from af3_faster._core.kernels.pallas import serve as PS
    from af3_faster.extra import dit_rowshared as DR

    monkeypatch.setattr(PS, "attention", lambda *a, **k: "stock")
    monkeypatch.setenv("AF3_FASTER_DIT_MIN_TOKENS", "128")
    try:
        assert DR.install() is True and DR.report()["min_tokens"] == 128
        z = jnp.zeros((1, 64, 2, 48), jnp.bfloat16)
        out = PS.attention(z, z, z, jnp.zeros((2, 64, 64), jnp.float32), jnp.ones((1, 64), jnp.bool_), 1.0,
                           word="fast", kind="af3_dit", direction="fwd", layout="BSHD")
        assert out == "stock" and DR.report()["aside"] == {"below_min": 1} and DR.report()["served"] == 0
    finally:
        DR.uninstall()


def test_dit_rowshared_serves_a_size_its_blocks_do_not_divide_only_under_the_setting(monkeypatch):
    """DITATTN_RAGGED: a token count the query / key block does not divide (a bucket between multiples of 64) is served with the short
    last block masked and matches a float32 reference; without the setting that size goes to the provider's own row, as before."""
    import jax
    import jax.numpy as jnp
    import numpy as np
    from af3_faster._core.kernels.pallas import serve as PS
    from af3_faster.extra import dit_rowshared as DR

    monkeypatch.setattr(PS, "attention", lambda *a, **k: "stock")
    monkeypatch.setenv("AF3_FASTER_DIT_ROWSHARED_INTERPRET", "1")                # the Pallas kernel in interpret mode on the CPU
    monkeypatch.delenv("AF3_FASTER_DITATTN_RAGGED", raising=False)
    B, H, D = 2, 2, 48

    def case(N, seed):
        kq, kk, kv, kb = jax.random.split(jax.random.PRNGKey(seed), 4)
        q, k, v = (jax.random.normal(x, (B, N, H, D), jnp.bfloat16) for x in (kq, kk, kv))
        bias = 2.0 * jax.random.normal(kb, (H, N, N), jnp.float32)
        mask = jnp.ones((B, N), jnp.bool_).at[1, N - 7:].set(False)             # padded keys in the short last block of one sample
        qf, kf, vf = (x.astype(jnp.float32) for x in (q, k, v))
        s = jnp.einsum("bqhd,bkhd->bhqk", qf * D ** -0.5, kf) + bias[None]
        s = jnp.where(mask[:, None, None, :], s, -1e30)
        ref = jnp.einsum("bhqk,bkhd->bqhd", jax.nn.softmax(s, axis=-1), vf)
        call = lambda: PS.attention(q, k, v, bias, mask, D ** -0.5, word="fast", kind="af3_dit", direction="fwd", layout="BSHD")
        return call, np.asarray(ref), (q, k, v, bias, mask)

    try:
        assert DR.install() is True and DR.ragged() is False
        call80, ref80, _ = case(80, 1)                                           # 80 = 64 + 16: a short query block and a short key block
        assert call80() == "stock" and DR.report()["aside"] == {"shape": 1} and DR.report()["served"] == 0
        monkeypatch.setenv("AF3_FASTER_DITATTN_RAGGED", "1")
        assert DR.ragged() is True
        for n, (N, seed) in enumerate(((80, 1), (112, 2), (48, 3)), start=1):    # 112: three key blocks and a half; 48: less than one query block
            call, ref, _ = case(N, seed)
            out = call()
            assert out.shape == (B, N, H, D) and out.dtype == jnp.bfloat16
            assert float(np.abs(np.asarray(out, np.float32) - ref).max()) < 0.03, N          # bf16 operands: the kernel's own error class
            assert DR.report()["served"] == n and DR.report()["ragged"] == n
        call64, ref64, _ = case(64, 4)                                           # a size the blocks divide: served as before, not counted as ragged
        assert float(np.abs(np.asarray(call64(), np.float32) - ref64).max()) < 0.03
        assert DR.report()["served"] == 4 and DR.report()["ragged"] == 3 and DR.report()["aside"] == {"shape": 1}
        # under jax.vmap over the samples (how the model calls it) the batching rule folds the sample axis into the kernel's rows at such a size too
        _, _, (q, k, v, bias, mask) = case(80, 5)
        scale = D ** -0.5
        under_vmap = jax.vmap(lambda a, b, c, m: PS.attention(a[None], b[None], c[None], bias, m[None], scale, word="fast", kind="af3_dit",
                                                              direction="fwd", layout="BSHD")[0])(q, k, v, mask)
        direct = PS.attention(q, k, v, bias, mask, scale, word="fast", kind="af3_dit", direction="fwd", layout="BSHD")
        assert float(np.abs(np.asarray(under_vmap, np.float32) - np.asarray(direct, np.float32)).max()) == 0.0   # the same rows, the same bits
    finally:
        DR.uninstall()
        PS.COUNTS.pop("served:attention:rowshared@dit", None)


def test_pairfuse_transition_takes_the_pair_mask_of_the_openfold3_lineage(monkeypatch):
    """The fused pair transition with a mask (sokrypton 3.1.x: update * pair_mask, then the residual add) equals the stock chain, bit for bit."""
    monkeypatch.setenv("AF3_FASTER_PAIRFUSE_INTERPRET", "1")                     # the Pallas kernel in interpret mode on the CPU
    import jax
    import jax.numpy as jnp
    import numpy as np
    from af3_faster.extra import pairfuse as PF
    FT, _, new = PF._make_transition()
    N, C, F = 32, 128, 256
    k = jax.random.split(jax.random.PRNGKey(0), 3)
    x = jax.random.normal(k[0], (N, N, C), jnp.float32).astype(jnp.bfloat16)
    w1 = (jax.random.normal(k[1], (C, 2, F)) * 0.05).astype(jnp.bfloat16)
    w2 = (jax.random.normal(k[2], (F, C)) * 0.05).astype(jnp.bfloat16)
    s, o = jnp.ones((C,)), jnp.zeros((C,))
    valid = jnp.arange(N) < N - 5
    mask = (valid[:, None] & valid[None, :]).astype(jnp.bfloat16)

    def stock_update(mask):
        xf = x.astype(jnp.float32)
        mu = xf.mean(-1, keepdims=True)
        var = ((xf - mu) ** 2).mean(-1, keepdims=True)
        xn = ((xf - mu) / jnp.sqrt(var + 1e-5) * s + o).astype(jnp.bfloat16)
        a = jnp.einsum("nmc,cf->nmf", xn, w1[:, 0, :], preferred_element_type=jnp.float32)
        b = jnp.einsum("nmc,cf->nmf", xn, w1[:, 1, :], preferred_element_type=jnp.float32)
        c = (a * jax.nn.sigmoid(a) * b).astype(jnp.bfloat16)
        y = jnp.einsum("nmf,fc->nmc", c, w2, preferred_element_type=jnp.float32).astype(jnp.bfloat16)
        return y if mask is None else y * mask[..., None]

    for m in (mask, None):
        taken = []

        @jax.jit
        def f(x):
            with PF._request("transition", mask=m) as r:
                out = new(x, s, o, w1, w2, eps=1e-5)
                taken.append(r.used)
            return out

        got = np.asarray(f(x).astype(jnp.float32))
        want = np.asarray((x.astype(jnp.float32) + stock_update(m).astype(jnp.float32)).astype(jnp.bfloat16).astype(jnp.float32))
        assert taken == [True] and np.array_equal(got, want)
        if m is not None:
            assert np.array_equal(got[-5:], np.asarray(x.astype(jnp.float32))[-5:])      # masked-out rows are the input unchanged


def test_unroll_report_keeps_the_plan_of_the_other_models():
    """A per-block pair-LN model (OpenFold3) used to overwrite plan_resolved for every model traced after it."""
    import inspect
    from af3_faster.extra import diffusion_unroll as DU
    src = inspect.getsource(DU.install)
    assert '_STATE["plan_per_block_ln"]' in src and '_STATE["plan_resolved"] = "*:inner' not in src
    assert "plan_per_block_ln" in DU.report()


def test_a_malformed_environment_value_warns_and_the_profile_value_is_used(monkeypatch, capsys):
    """The run does not stop on a typo: the value is reported once and the setting is what it would be with the variable unset."""
    from af3_faster.extra import atom_keys as AK
    from af3_faster.extra import config as C
    from af3_faster.extra import diffusion_unroll as DU
    from af3_faster.extra import dit_cond_merge as CM
    from af3_faster.extra import dit_rowshared as DR
    monkeypatch.setattr(C, "WARNED", [])
    monkeypatch.setattr(C, "_PROFILE", {"DIT_MIN_TOKENS": "1280", "LAUNCH_ROWATTN": "bq=128", "UNROLL": "1024:full,*:inner"})
    for raw in ("off", "-1", "640.5"):
        monkeypatch.setenv("AF3_FASTER_DIT_MIN_TOKENS", raw)
        assert DR.min_tokens() == 1280
    monkeypatch.setenv("AF3_FASTER_DIT_MIN_TOKENS", "off")
    assert DR.min_tokens() == 1280                                               # reported once per value
    monkeypatch.setenv("AF3_FASTER_LAUNCH_ROWATTN", "bq=")
    assert C.launch("ROWATTN") == {"bq": 128}
    monkeypatch.setenv("AF3_FASTER_LAUNCH_DITATTN", "bq=0")
    assert DR.launch_cfg() == DR._DEFAULT                                        # refused by the family's own check: the defaults
    monkeypatch.setenv("AF3_FASTER_LAUNCH_DITATTN", "bq=128,bk=64")
    assert DR.launch_cfg()["bq"] == 128
    monkeypatch.setenv("AF3_FASTER_COND_MERGE_MAX_TOKENS", "many")
    assert CM.max_tokens() == int(CM.DEFAULT_MAX_TOKENS)
    out = capsys.readouterr().out
    assert out.count("WARNING") == 6 and "AF3_FASTER_DIT_MIN_TOKENS='640.5' ignored" in out and "Using '1280' (GPU profile)" in out
    assert "AF3_FASTER_COND_MERGE_MAX_TOKENS='many' ignored" in out and "(default)" in out
    assert [n for n, _, _ in C.WARNED] == ["DIT_MIN_TOKENS"] * 3 + ["LAUNCH_ROWATTN", "LAUNCH_DITATTN", "COND_MERGE_MAX_TOKENS"]
    # a malformed profile value is a defect of the table, not a typo: it still raises
    monkeypatch.delenv("AF3_FASTER_DIT_MIN_TOKENS")
    monkeypatch.setattr(C, "_PROFILE", {"DIT_MIN_TOKENS": "soon"})
    with pytest.raises(ValueError, match="DIT_MIN_TOKENS"):
        DR.min_tokens()
    src = "".join(__import__("inspect").getsource(m.install) for m in (DU, AK))
    assert src.count("xcfg.ignored(") == 2 and src.count("xcfg.fallback(") == 2      # the two plans fall back the same way


def test_levers_install_in_table_order_whatever_order_they_are_named_in():
    """dit_cond_merge builds on the transformer token_logits_hoist installs; named first it would be covered up and do nothing."""
    picked = extra.selection({"AF3_FASTER_EXTRA": "dit_gemm,dit_cond_merge,token_logits_hoist,pairfuse"})
    assert picked == ("token_logits_hoist", "pairfuse", "dit_cond_merge", "dit_gemm")
    assert picked == tuple(n for n in extra.LEVERS if n in picked)


def test_trimul_xla_steps_aside_when_driver_memory_is_short():
    """The compiled triangle multiplication needs driver memory outside XLA's pool: below the bound it is switched off by its kit word."""
    h100 = profiles.Device("NVIDIA H100 PCIe", "9.0")
    prof = profiles.resolve(h100, B304, {})
    assert float(prof.settings["TRIMUL_XLA_MIN_DRIVER_MIB"]) > 644          # 636 MiB failed on the H100, 644 MiB ran
    env = {}
    assert profiles.guard_trimul_xla(prof, h100, env, have_mib=636, machine='x86_64').startswith("off have=636MiB")
    assert env["MODEL_OPT_LEVERS_OFF"] == "trimul_xla:native_xla"
    env = {"MODEL_OPT_LEVERS_OFF": "DATTN"}
    assert profiles.guard_trimul_xla(prof, h100, env, have_mib=100, machine='x86_64') and env["MODEL_OPT_LEVERS_OFF"] == "DATTN,trimul_xla:native_xla"
    for dev, have, extra_env in ((h100, 2447, {}),                                              # fraction 0.97 on that card
                                 (h100, None, {}),                                              # unknown: left alone
                                 (profiles.Device("NVIDIA GeForce RTX 5090", "12.0"), 100, {}),   # the row does not serve there anyway
                                 (h100, 100, {"AF3_FASTER_TRIMUL_XLA_MIN_DRIVER_MIB": "0"}),    # switched off by the user
                                 (h100, 100, {"MODEL_OPT_LEVERS_OFF": "trimul_xla"})):          # already off
        env = dict(extra_env)
        if have is None:
            env["XLA_CLIENT_MEM_FRACTION"] = "2"                                                # not a fraction: cannot be told
        assert profiles.guard_trimul_xla(prof, dev, env, have_mib=have, machine='x86_64') == "", (dev, have, extra_env)
        assert env.get("MODEL_OPT_LEVERS_OFF") == extra_env.get("MODEL_OPT_LEVERS_OFF")
    env = {"AF3_FASTER_TRIMUL_XLA_MIN_DRIVER_MIB": "0"}                                           # aarch64 host (GH200): the cubins do not load
    assert profiles.guard_trimul_xla(prof, h100, env, have_mib=5000, machine="aarch64") == "off machine=aarch64"
    assert env["MODEL_OPT_LEVERS_OFF"] == "trimul_xla:native_xla"


def test_rowattn_query_block_between_multiples_of_64_and_the_trimul_plane_side(monkeypatch, capsys):
    """LAUNCH_ROWATTN bq1 / n1: a token count that 64 does not divide takes the query block bq1 up to n1 tokens (NVIDIA GB10, buckets
    544-736); every other size keeps bq. LAUNCH_TRIMUL_PAD: the length of the summed axis of the cd_trimul row's product per token
    range."""
    from af3_faster.extra import config as C
    from af3_faster.extra import pairfuse as PF
    monkeypatch.setattr(C, "WARNED", [])
    for name in ("LAUNCH_ROWATTN", "LAUNCH_TRIMUL_PAD", "ROWATTN_BQ_EXACT"):
        monkeypatch.delenv("AF3_FASTER_" + name, raising=False)
    gb10 = profiles.resolve(profiles.Device("NVIDIA GB10", "12.1"), B304, {}).settings
    assert gb10["LAUNCH_ROWATTN"] == "bq=128,bq1=64,n1=960" and gb10["LAUNCH_TRIMUL_PAD"] == "608-695=704"
    monkeypatch.setattr(C, "_PROFILE", dict(gb10))
    assert [PF.rowattn_launch(n) for n in (544, 608, 672, 736, 800, 864, 928)] == [{"bq": 64}] * 7
    assert [PF.rowattn_launch(n) for n in (512, 576, 640, 704, 768, 1024)] == [{"bq": 128}] * 6      # multiples of 64: the wide block, masked where 128 does not divide
    assert PF.rowattn_launch(992) == {"bq": 128} and PF.rowattn_launch(1056) == {"bq": 128}         # above n1: the CUDA core serves there, unchanged
    assert [PF.trimul_pad(n) for n in (576, 607, 608, 640, 672, 695, 696, 704)] == [0, 0, 704, 704, 704, 704, 0, 0]
    assert PF.rowattn_tokens() == (224, 384)
    monkeypatch.setenv("AF3_FASTER_ROWATTN_BQ_EXACT", "1")
    assert PF.rowattn_launch(704) == {} and PF.rowattn_launch(640) == {"bq": 128} and PF.rowattn_launch(672) == {"bq": 64}
    monkeypatch.delenv("AF3_FASTER_ROWATTN_BQ_EXACT")
    monkeypatch.setattr(C, "_PROFILE", {"LAUNCH_ROWATTN": "bq=128"})                                  # 12.0: no bq1, one block everywhere
    assert PF.rowattn_launch(672) == {"bq": 128} and PF.trimul_pad(672) == 0
    monkeypatch.setattr(C, "_PROFILE", dict(gb10))
    monkeypatch.setenv("AF3_FASTER_LAUNCH_TRIMUL_PAD", "")                                            # empty: the kit's rule
    assert PF.trimul_pad(672) == 0
    monkeypatch.setenv("AF3_FASTER_LAUNCH_TRIMUL_PAD", "576-695=704, 608=720, 700-720=736")          # a range; the first entry that covers the size counts
    assert [PF.trimul_pad(n) for n in (575, 576, 608, 695, 696, 700, 720, 721)] == [0, 704, 704, 704, 0, 736, 736, 0]
    for raw in ("672=700", "672=640", "640-700=696", "700-640=704", "672", "a=b"):                    # no multiple of 8, below the plane side (twice), range reversed, no length, no numbers
        monkeypatch.setenv("AF3_FASTER_LAUNCH_TRIMUL_PAD", raw)
        assert PF.trimul_pad(672) == 704
    out = capsys.readouterr().out
    assert out.count("WARNING") == 6 and "AF3_FASTER_LAUNCH_TRIMUL_PAD='672=700' ignored" in out
    monkeypatch.delenv("AF3_FASTER_LAUNCH_TRIMUL_PAD")
    monkeypatch.setattr(C, "_PROFILE", {"LAUNCH_TRIMUL_PAD": "672=700"})
    with pytest.raises(ValueError, match="LAUNCH_TRIMUL_PAD"):
        PF.trimul_pad(672)


def test_the_trimul_summed_axis_setting_leaves_the_kits_plane_side_alone(monkeypatch):
    """LAUNCH_TRIMUL_PAD lengthens only the summed axis of the product (rectangular operand planes written by pairfuse's own prologue):
    the kit's plane-side rule is not replaced, so the epilogue, the output and every other size are the kit's."""
    pytest.importorskip("haiku")
    pytest.importorskip("alphafold3.model.network.modules")
    from af3_faster._core.kernels.pallas.cd_trimul import trimul_pallas as CM
    from af3_faster.extra import config as C
    from af3_faster.extra import pairfuse as PF
    if PF._STATE["installed"]:
        pytest.skip("pairfuse is installed in this process")
    kit = CM._pad8
    monkeypatch.delenv("AF3_FASTER_LAUNCH_TRIMUL_PAD", raising=False)
    monkeypatch.setattr(C, "_PROFILE", {"LAUNCH_TRIMUL_PAD": "576-695=704"})
    PF.install()
    try:
        assert CM._pad8 is kit and [CM._pad8(n) for n in (672, 670, 100)] == [672, 672, 104]
        assert callable(CM.triangle_multiplication.prologue_rect)
        assert PF.trimul_pad(672) == 704 and PF.trimul_pad(696) == 0
    finally:
        PF.uninstall()
    assert CM._pad8 is kit


def test_rowattn_tokens_is_a_token_range_and_empty_by_default(monkeypatch, capsys):
    """ROWATTN_TOKENS: the token range in which the row-shared kernel stands in for the triangle-attention core where the provider
    serves another row; a malformed value in the environment is ignored with a warning, one in a profile is an error."""
    from af3_faster.extra import config as C
    from af3_faster.extra import pairfuse as PF
    monkeypatch.setattr(C, "WARNED", [])
    monkeypatch.delenv("AF3_FASTER_ROWATTN_TOKENS", raising=False)
    monkeypatch.setattr(C, "_PROFILE", {})
    assert PF.rowattn_tokens() == (0, 0)
    monkeypatch.setattr(C, "_PROFILE", {"ROWATTN_TOKENS": "224-384"})
    assert PF.rowattn_tokens() == (224, 384)
    monkeypatch.setenv("AF3_FASTER_ROWATTN_TOKENS", "")                                               # empty: off
    assert PF.rowattn_tokens() == (0, 0)
    monkeypatch.setenv("AF3_FASTER_ROWATTN_TOKENS", "320-320")
    assert PF.rowattn_tokens() == (320, 320)
    for raw in ("384", "384-224", "0-384", "a-b"):
        monkeypatch.setenv("AF3_FASTER_ROWATTN_TOKENS", raw)
        assert PF.rowattn_tokens() == (224, 384)
    assert capsys.readouterr().out.count("WARNING") == 4
    monkeypatch.delenv("AF3_FASTER_ROWATTN_TOKENS")
    monkeypatch.setattr(C, "_PROFILE", {"ROWATTN_TOKENS": "384"})
    with pytest.raises(ValueError, match="ROWATTN_TOKENS"):
        PF.rowattn_tokens()
