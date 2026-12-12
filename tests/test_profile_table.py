"""gpu_profiles.json is well formed, and the README states the thresholds it holds."""
import json
import pathlib
import re

from af3_faster import profiles
from af3_faster.extra import LEVERS

ROOT = pathlib.Path(__file__).resolve().parents[1]
TABLE = json.loads((ROOT / "af3_faster" / "gpu_profiles.json").read_text())
README = (ROOT / "docs" / "details.md").read_text()
CCS = TABLE["compute_capability"]


def _row(name):
    rows = [ln for ln in README.splitlines() if ln.startswith(f"| `{name}` |")]
    assert len(rows) == 1, (name, len(rows))
    return rows[0]


def test_every_named_lever_exists_and_is_ported_somewhere():
    ported = {n for names in TABLE["validated_builds"].values() for n in names}
    for where, entry in [("defaults", TABLE["defaults"])] + sorted(CCS.items()):
        for name in entry.get("levers", ()):
            assert name in LEVERS, (where, name)
            assert name in ported, (where, name)
    for build, names in TABLE["validated_builds"].items():
        assert not set(names) - set(LEVERS), build


def test_capability_levers_extend_the_defaults():
    base = TABLE["defaults"]["levers"]
    for cc, entry in CCS.items():
        if "levers" in entry:
            # the defaults in their order, plus the levers a capability adds (dit_rowshared, with its size bound)
            assert [n for n in entry["levers"] if n in base] == base and set(entry["levers"]) - set(base) <= {"dit_rowshared"}, cc


def test_settings_parse():
    for where, entry in [("defaults", TABLE["defaults"])] + sorted(CCS.items()):
        st = entry.get("settings", {})
        assert all(isinstance(v, str) for v in st.values()), where
        if "DIT_MIN_TOKENS" in st:
            assert 0 <= int(st["DIT_MIN_TOKENS"]) <= 4096 and "dit_rowshared" in entry["levers"], where
        if "UNROLL" in st:
            parts = [p.split(":") for p in st["UNROLL"].split(",")]
            assert all(len(p) == 2 and re.fullmatch(r"\d+|mem\d+|\*", p[0]) and re.fullmatch(r"full|inner|off|p\d+-\d+", p[1]) for p in parts), where
            assert parts[-1][0] == "*", where                                      # a plan ends with a catch-all
        for k, v in st.items():
            if k.startswith("LAUNCH_") and v:
                assert all(re.fullmatch(r"\w+(-\d+)?=\d+", kv) for kv in v.split(",")), (where, k)   # LAUNCH_TRIMUL_PAD: <tokens>[-<tokens>]=<length>


def test_a_capability_that_runs_dit_rowshared_says_from_which_size():
    for cc, entry in CCS.items():
        if "dit_rowshared" in entry.get("levers", ()):
            assert "DIT_MIN_TOKENS" in entry.get("settings", {}), cc


def test_cuda_row_thresholds_are_consistent():
    for cc, entry in CCS.items():
        rules = entry.get("triattn_xla", {}).get("by_cc", {}).get("rules", {})
        for row, rule in rules.items():
            assert isinstance(rule["min_S"], int) and rule["min_S"] == rule["masked"]["min_S"], (cc, row)
            assert row in entry["triattn_xla"]["by_cc"]["order"], (cc, row)


def test_every_setting_or_lever_of_a_capability_has_evidence():
    for cc, entry in CCS.items():
        if "settings" in entry or "levers" in entry:
            assert any(k.startswith("evidence") for k in entry), cc


def test_resolve_matches_the_table_for_each_capability():
    for cc, entry in CCS.items():
        p = profiles.resolve(profiles.Device(name="x", cc=cc), build="alphafold3==3.0.4", environ={})
        for k, v in entry.get("settings", {}).items():
            assert p.settings[k] == v, (cc, k)
        for k, v in TABLE["defaults"]["settings"].items():
            assert p.settings[k] == entry.get("settings", {}).get(k, v), (cc, k)


def test_readme_states_the_dit_thresholds():
    row = _row("DIT_MIN_TOKENS")
    want = {cc: e["settings"]["DIT_MIN_TOKENS"] for cc, e in CCS.items() if "DIT_MIN_TOKENS" in e.get("settings", {})}
    got = dict((cc, v) for v, cc in re.findall(r"`(\d+)` on (?:compute capability )?(\d+\.\d)", row))
    assert got == want
    said = "on from " + ", ".join(f"from {v} on {cc}" for cc, v in sorted(want.items(), key=lambda kv: float(kv[0])))
    said = said.replace("on from from ", "on from ", 1)
    first = sorted(want, key=float)[0]
    said = said.replace(f"{want[first]} on {first}", f"{want[first]} tokens on compute capability {first}", 1)
    assert said in README, said


def test_readme_states_the_atom_key_plans_and_the_padding_buckets():
    from af3_faster.extra import atom_rows, msa_rows
    row = _row("ATOM_KEYS")
    default = TABLE["defaults"]["settings"]["ATOM_KEYS"]
    assert row.split("|")[2].strip().startswith(f"`{default}`")
    other = {cc: e["settings"]["ATOM_KEYS"] for cc, e in CCS.items() if e.get("settings", {}).get("ATOM_KEYS", default) != default}
    assert set(other.values()) <= {"window"}
    if other:
        said = "`window` on compute capability " + " and ".join(sorted(other, key=float))
        assert said in row.split("|")[2], said
    assert f"| `{atom_rows.DEFAULT_BUCKETS}` |" in _row("ATOM_ROWS") and f"| `{msa_rows.DEFAULT_BUCKETS}` |" in _row("MSA_ROWS")
    for name in ("msa_rows", "atom_rows"):                                       # hardware-independent: the defaults, hence every capability
        assert name in TABLE["defaults"]["levers"] and name in TABLE["validated_builds"]["alphafold3==3.0.4"], name
        assert len([ln for ln in README.splitlines() if ln.startswith(f"| `{name}` |")]) == 1, name
    assert "token_logits_hoist" not in TABLE["defaults"]["levers"] and "`LOGITS_HOIST_WHEN`" in README


def test_readme_states_the_unroll_plans():
    row = _row("UNROLL")
    assert f"`{TABLE['defaults']['settings']['UNROLL']}`" in row
    for cc, e in CCS.items():
        plan = e.get("settings", {}).get("UNROLL")
        if plan:
            assert f"`{plan}`" in row and cc in row, cc


def test_readme_states_the_cuda_row_thresholds():
    table = README[README.index("| Card (compute capability) | Per call over the Pallas row"):]
    for cc, card in (("8.6", "RTX 3090 Ti (8.6)"), ("12.0", "RTX 5090 (12.0)"), ("12.1", "NVIDIA GB10 (12.1)")):
        ln = next(x for x in table.splitlines() if x.startswith(f"| {card}"))
        assert f"on from {CCS[cc]['triattn_xla']['by_cc']['rules']['cuda_80']['min_S']} tokens |" in ln, cc
    assert f"on compute capability 8.9 from {CCS['8.9']['triattn_xla']['by_cc']['rules']['cuda_80']['min_S']} tokens" in README
    assert "default" not in CCS["12.0"]["triattn_xla"] and "opt-in (`AF3_FASTER_TRIATTN_ROWS=1`)" not in table      # on by default since the 2x128 build


def test_readme_settings_table_is_one_table():
    lines = README.splitlines()
    i = lines.index(_row("UNROLL"))
    names = []
    while lines[i].startswith("|"):
        names.append(lines[i].split("`")[1])
        i += 1
    assert {"UNROLL", "ATOM_KEYS", "LAUNCH_TRIMUL", "LAUNCH_TRANSITION", "LAUNCH_ROWATTN", "DIT_MIN_TOKENS", "LAUNCH_DITATTN"} <= set(names)


# OpenFold3 weights, optimized set without a bound, synthetic inputs on a 64-token grid: the memory XLA may use (GiB), the
# capability, the largest size that ran with the token logits resident and the size that ran out of memory
OF3_HOIST_MEASURED = [
    ("RTX 5090", 30.72, "12.0", 2752, 2816),
    ("RTX 5080", 14.87, "12.0", 1792, 1856),
    ("RTX 4090", 22.90, "8.9", 2304, 2368),
    ("RTX 4070 Ti SUPER", 14.96, "8.9", 1728, 1792),
    ("RTX 4070 SUPER / RTX 4070", 10.99, "8.9", 1344, 1408),
    ("RTX 3090 Ti", 22.92, "8.6", 2304, 2368),
    ("NVIDIA A100-SXM4-40GB", 38.87, "8.0", 3328, 3392),             # 3392 and 3456 run without the resident logits
    ("NVIDIA H100 PCIe", 78.54, "9.0", 4736, 4800),                  # at 4800 the first seed ran and the second did not
]


def test_openfold3_hoist_bound_keeps_the_measured_sizes():
    """OF3_HOIST_MAX_TOKENS: every size measured with the token logits resident keeps them, every size that ran out of memory with them
    is above the bound (there the step projects the logits and the program fits again)."""
    from af3_faster.extra import of3_logits_hoist as OH
    default = TABLE["defaults"]["settings"]["OF3_HOIST_MAX_TOKENS"]
    for where, entry in [("defaults", TABLE["defaults"])] + sorted(CCS.items()):
        value = entry.get("settings", {}).get("OF3_HOIST_MAX_TOKENS")
        if value is not None:
            assert all(re.fullmatch(r"\d+|mem\d+(\.\d+)?(res\d+(\.\d+)?)?", term) for term in value.split(",")), where
            assert OH.parse_max_tokens(value, 16.0) > 0, where
    for card, gib, cc, fits, fails in OF3_HOIST_MEASURED:
        p = profiles.resolve(profiles.Device(name=card, cc=cc), build="alphafold3-colabfold==3.1.7", environ={})
        bound = OH.parse_max_tokens(p.settings["OF3_HOIST_MAX_TOKENS"], gib)
        assert fits <= bound < fails, (card, bound)
    # 8.0: no more than the default's bound at 24 GB (not measured there), and the default's slope with the A100's reserve above 40 GB
    v80 = CCS["8.0"]["settings"]["OF3_HOIST_MAX_TOKENS"]
    assert OH.parse_max_tokens(v80, 22.9) <= OH.parse_max_tokens(default, 22.9)
    assert OH.parse_max_tokens(v80, 78.5) == OH.parse_max_tokens(v80.split(",")[1], 78.5) < OH.parse_max_tokens(v80.split(",")[0], 78.5)
    assert v80.split(",")[1] == CCS["9.0"]["settings"]["OF3_HOIST_MAX_TOKENS"]      # one line for the two data-center cards (40 and 80 GB)
    row = _row("OF3_HOIST_MAX_TOKENS").split("|")[2]
    assert row.strip().startswith(f"`{default}`")
    other = {cc: e["settings"]["OF3_HOIST_MAX_TOKENS"] for cc, e in CCS.items()
             if e.get("settings", {}).get("OF3_HOIST_MAX_TOKENS", default) != default}
    for cc, value in other.items():
        assert f"`{value}` on compute capability {cc}" in row, cc
    assert row.count("on compute capability") == len(other)
