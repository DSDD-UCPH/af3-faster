"""triattn_rows: the kit's CUDA triangle-attention row named in the provider's tables for the compute capabilities that have an entry (8.0, 8.6, 8.9, 10.0, 12.0, 12.1; data in gpu_profiles.json)."""
import json
import pathlib

import pytest

from af3_faster import profiles
from af3_faster.extra import triattn_rows as TR

jnp = pytest.importorskip("jax.numpy")
P = pytest.importorskip("af3_faster._core.kernels.pallas")
PS = pytest.importorskip("af3_faster._core.kernels.pallas.serve")
TX = pytest.importorskip("af3_faster._core.kernels.triattn_xla")
FAM = P.family("attn", kind="tri", heads=4, head_dim=32)


def _row(cc, n=1024):
    return PS.resolve("attn", FAM, jnp.bfloat16, n, word="fast", cc=cc, jax_line="0.10").row


@pytest.fixture()
def undo():
    yield
    TR.uninstall()


def test_entries_are_in_the_profile_table_and_the_lever_is_a_default():
    table = profiles.load()
    assert "triattn_rows" in table["defaults"]["levers"]
    for build in table["validated_builds"].values():
        assert "triattn_rows" in build
    assert table["compute_capability"]["8.0"]["triattn_xla"]["bridge_ahead"] == ["cuda_80"]
    assert table["compute_capability"]["12.0"]["triattn_xla"]["by_cc"]["order"] == ["cuda_80"]
    assert table["compute_capability"]["12.0"]["triattn_xla"]["by_cc"]["rules"]["cuda_80"]["min_S"] == 224   # slower below (RTX 5090, 64-192 tokens)


@pytest.mark.parametrize("cc", ["8.0", "12.0"])
def test_the_provider_names_the_bridge_row_after_the_overlay_and_not_before(cc, undo):
    before = _row(cc)
    assert before != "triattn_xla"
    TR.apply(cc, profiles.load()["compute_capability"][cc]["triattn_xla"])
    assert _row(cc) == "triattn_xla"
    TR.uninstall()
    assert _row(cc) == before                                     # undone: the provider's tables as they were


def test_the_overlay_leaves_other_capabilities_alone(undo):
    TR.apply("12.0", profiles.load()["compute_capability"]["12.0"]["triattn_xla"])
    assert _row("9.0") == "triattn_xla"                           # 9.0 keeps the kit's own decision (its own bridge cell names the row)
    assert TR.report()["cc"] == "12.0" and TR.report()["cells"] >= 4
    added = TR._STATE["added_cells"] + TR._STATE["added_bridge"]
    assert added and all("|12.0|" in k for k in added)             # nothing written for another capability


def test_the_cuda_row_serves_12_0_with_the_sm_120_library(monkeypatch, undo):
    from af3_faster._core.kernels.triattn_xla import _sm80
    monkeypatch.setattr(_sm80, "_arch", lambda: "sm_120")
    TR.apply("12.0", profiles.load()["compute_capability"]["12.0"]["triattn_xla"])
    row, info = TX.select("12.0", "bfloat16", 32, 1024)
    assert row == "cuda_80"
    assert _sm80.lib_entry()["arch"] == "sm_120"
    assert _sm80.cannot_serve("12.0", "bf16", 32, 1024, 1024, 1024, 4, 1, True) is None
    why = _sm80.cannot_serve("9.0", "bf16", 32, 1024, 1024, 1024, 4, 1, True)
    assert why and why.startswith("compute capability 9.0")                                       # other capabilities: refused by name, as before


def test_the_2x128_builds_serve_12_0_and_8_6_and_8_9_and_no_other_capability(monkeypatch):
    from af3_faster._core.kernels.triattn_xla import _sm80
    assert _sm80.ARCH_BY_CC == {"12.0": "sm_120_2x128", "8.6": "sm_80_2x128", "8.9": "sm_80_2x128"}    # 8.0 keeps the kit's library, 12.1 the sm_120 build
    for arch in ("sm_120_2x128", "sm_80_2x128"):
        monkeypatch.setattr(_sm80, "_arch", lambda arch=arch: arch)
        ent = _sm80.lib_entry()
        assert ent["arch"] == arch and ent["file"] == f"bin/cuda/{arch}/libtriattn_sm80_xla.so"
        assert _sm80.GEOMETRY_BY_ARCH[arch][32] == {"big": (4, 128), "small": (2, 128)}
        assert "-DTS_SMAX32=1073741824" in ent["nvcc_flags"]                                         # one geometry for every size of head dim 32
        assert ("-DTSI_AT=1" in ent["nvcc_flags"]) == (arch == "sm_120_2x128")                       # the refill inside the phase: 12.0 only


@pytest.mark.parametrize("arch", ["sm_120", "sm_120_2x128", "sm_80_2x128"])
def test_the_sm_120_library_has_the_geometry_the_loader_expects(arch):
    """The loader sizes the fix buffer from GEOMETRY_BY_ARCH at trace time; the library must agree with it (also checked at load on a device)."""
    import ctypes
    from af3_faster._core.kernels.triattn_xla import _sm80
    so = pathlib.Path(_sm80.__file__).parent / "bin" / "cuda" / arch / "libtriattn_sm80_xla.so"
    try:
        lib = ctypes.CDLL(str(so))
    except OSError as e:                                          # a host that cannot load it (no glibc / libstdc++ match): nothing to check here
        pytest.skip(f"cannot load {so.name}: {e}")
    lib.triattn_sm80_xla_geometry.restype = ctypes.c_int
    lib.triattn_sm80_xla_geometry.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_int)]
    for D in (16, 32, 64):
        for small, key in ((0, "big"), (1, "small")):
            g = (ctypes.c_int * 10)()
            assert lib.triattn_sm80_xla_geometry(D, small, g) == 0
            assert (int(g[0]), int(g[4])) == _sm80.GEOMETRY_BY_ARCH[arch][D][key], (D, key)
    g = (ctypes.c_int * 10)()
    lib.triattn_sm80_xla_geometry(32, 1, g)
    assert int(g[5]) <= 51200                                     # two CTAs fit the 5090's 102,400 bytes per SM


def test_the_cuda_rows_serve_10_0_with_the_sm_100_libraries(monkeypatch, undo):
    """10.0 has two CUDA rows, both af3-faster builds for sm_100: cuda_sm90a (the kit's TMA kernel, no wgmma) first from its bound, cuda_80 behind it."""
    from af3_faster._core.kernels.triattn_xla import _cuda, _sm80
    monkeypatch.setattr(_sm80, "_arch", lambda: "sm_100")
    monkeypatch.setattr(_cuda, "_arch", lambda: "sm_100")
    ent = profiles.load()["compute_capability"]["10.0"]["triattn_xla"]
    assert ent["by_cc"]["order"] == ["cuda_sm90a", "cuda_80"] and ent["bridge_ahead"] == ["cuda_sm90a", "cuda_80"]
    TR.apply("10.0", ent)
    first = ent["by_cc"]["rules"]["cuda_sm90a"]["min_S"]
    assert TX.select("10.0", "bfloat16", 32, max(first, 1024))[0] == "cuda_sm90a"
    assert TX.select("10.0", "bfloat16", 32, first)[0] == "cuda_sm90a"
    if first > ent["by_cc"]["rules"]["cuda_80"]["min_S"]:
        assert TX.select("10.0", "bfloat16", 32, first - 1)[0] == "cuda_80"
    assert "head_dim 64" in _cuda.cannot_serve("10.0", "bf16", 64, 1024, 1024, 1024, 4, 1, True)   # the TMA kernel is head dim 32 only
    assert _sm80.lib_entry()["arch"] == "sm_100"
    assert _sm80.cannot_serve("10.0", "bf16", 32, 1024, 1024, 1024, 4, 1, True) is None
    lib = _cuda.lib_entry()
    assert (lib["arch"], lib["file"]) == ("sm_100", "bin/cuda/sm_100/libtriattn_mw_cuda.so")
    assert _cuda.lib_entry("fwd_lse") is None                             # the differentiable row's forward has no sm_100 build
    assert _cuda.cannot_serve("10.0", "bf16", 32, 1024, 1024, 1024, 4, 1, True) is None
    assert "12.0" in _cuda.cannot_serve("12.0", "bf16", 32, 1024, 1024, 1024, 4, 1, True)


def test_the_tma_row_keeps_the_kits_library_on_9_0(monkeypatch):
    from af3_faster._core.kernels.triattn_xla import _cuda
    monkeypatch.setattr(_cuda, "_arch", lambda: "sm_90a")
    assert _cuda.lib_entry()["file"] == "bin/cuda/sm_90a/libtriattn_mw_cuda.so"
    assert _cuda.lib_entry("fwd_lse")["file"] == "bin/cuda/sm_90a/libtriattn_mw_cuda_lse.so"


def test_the_sm_100_tma_library_is_the_one_in_the_manifest():
    import hashlib
    from af3_faster._core.kernels import triattn_xla
    ents = [b for b in triattn_xla.manifest()["binaries"] if b.get("file") == "bin/cuda/sm_100/libtriattn_mw_cuda.so"]
    assert len(ents) == 1 and ents[0]["role"] == "fwd" and ents[0]["kind"] == "cuda" and ents[0]["arch"] == "sm_100"
    so = pathlib.Path(triattn_xla.__file__).parent / ents[0]["file"]
    assert hashlib.sha256(so.read_bytes()).hexdigest() == ents[0]["sha256"]
    assert "arch=compute_100,code=sm_100" in ents[0]["nvcc_flags"]


def test_the_sm_100_library_agrees_with_the_geometry_table():
    import ctypes
    from af3_faster._core.kernels.triattn_xla import _sm80
    table = _sm80.GEOMETRY_BY_ARCH["sm_100"]
    so = pathlib.Path(_sm80.__file__).parent / "bin" / "cuda" / "sm_100" / "libtriattn_sm80_xla.so"
    try:
        lib = ctypes.CDLL(str(so))
    except OSError as e:                                          # a host that cannot load it: nothing to check here
        pytest.skip(f"cannot load {so.name}: {e}")
    lib.triattn_sm80_xla_geometry.restype = ctypes.c_int
    lib.triattn_sm80_xla_geometry.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_int)]
    for D in (16, 32, 64):
        for small, key in ((0, "big"), (1, "small")):
            g = (ctypes.c_int * 10)()
            assert lib.triattn_sm80_xla_geometry(D, small, g) == 0
            assert (int(g[0]), int(g[4])) == table[D][key], (D, key)


def test_the_10_0_cells_never_rank_a_tokamax_row_as_a_later_candidate(undo):
    """A later candidate is called without its implementation setting; tokamax then picks its own Blackwell kernel on 10.0, which does not trace on
    jax 0.10 (TypeError). So a tokamax row may only be the row a cell serves first, where its setting is passed."""
    ent = profiles.load()["compute_capability"]["10.0"]["triattn_xla"]
    assert ent["cells_drop_rows"]
    TR.apply("10.0", ent)
    assert TR._STATE["added_cells"]
    for k in TR._STATE["added_cells"]:
        c = P.CELLS[k]
        assert not [r for r in c["fast_order"][1:] if r.startswith("tokamax")], k
        assert c["fast"] in c["ms"] and c["fast"] in c["fast_order"], k
    assert any(r.startswith("tokamax") for r in P.CELLS["0.10|9.0|bf16|attn|tri_h4_d32|N<=400|fwd"]["fast_order"])   # the source's cells are as they were
    for n in (64, 128, 200, 256, 512, 1024):
        sel = PS.resolve("attn", FAM, jnp.bfloat16, n, word="fast", cc="10.0", jax_line="0.10", key_masked=True)
        assert not [a for a in list(sel.candidates)[1:] if a.startswith("tokamax")], n


def test_the_10_0_cells_up_to_200_tokens_serve_their_own_first_row(undo):
    """Up to 200 tokens tokamax's Triton attention is faster per seed on the B200 than the CUDA row: those cells keep it first, with its setting."""
    ent = profiles.load()["compute_capability"]["10.0"]["triattn_xla"]
    assert ent["cells_own_row_to"] == 200
    before = {n: PS.resolve("attn", FAM, jnp.bfloat16, n, word="fast", cc="10.0", jax_line="0.10", key_masked=True) for n in (64, 200)}
    TR.apply("10.0", ent)
    for n in (64, 200):                                           # as without the entry
        sel = PS.resolve("attn", FAM, jnp.bfloat16, n, word="fast", cc="10.0", jax_line="0.10", key_masked=True)
        assert (sel.arm, sel.config) == (before[n].arm, before[n].config) == ("tokamax@triton", {"implementation": "triton"})
        assert "triattn_xla" not in sel.candidates
    for n in (201, 256, 1024):                                    # above: the CUDA row first
        assert PS.resolve("attn", FAM, jnp.bfloat16, n, word="fast", cc="10.0", jax_line="0.10", key_masked=True).arm == "triattn_xla"


def test_the_12_0_and_8_0_entries_are_on_and_an_entry_marked_default_false_is_opt_in(monkeypatch, undo):
    from af3_faster import profiles as pr
    monkeypatch.delenv("AF3_FASTER_TRIATTN_ROWS", raising=False)
    for cc in ("12.0", "8.0"):
        monkeypatch.setattr(pr, "device", lambda cc=cc: pr.Device(name="x", cc=cc))
        assert TR.install() is True and TR.report()["cc"] == cc
        TR.uninstall()
    doc = json.loads(json.dumps(pr.load()))
    doc["compute_capability"]["12.0"]["triattn_xla"]["default"] = False             # the opt-in form (the 12.0 entry had it until the 2x128 build)
    monkeypatch.setattr(pr, "load", lambda: doc)
    monkeypatch.setattr(pr, "device", lambda: pr.Device(name="x", cc="12.0"))
    assert TR.install() is False and not TR.report()["installed"]
    monkeypatch.setenv("AF3_FASTER_TRIATTN_ROWS", "1")
    assert TR.install() is True and TR.report()["cc"] == "12.0"
    TR.uninstall()


def test_the_8_6_entry_replaces_the_kits_row_table_from_400_tokens_and_restores_it(monkeypatch, undo):
    """The kit lists k2b_aot only for 8.6; the entry puts the CUDA row (the 2x128 build) first from 400 tokens and the kit's table comes back on uninstall."""
    from af3_faster._core.kernels.triattn_xla import _sm80
    kit = json.loads(json.dumps(TX.cells()["by_cc"]["8.6"]))
    assert kit["order"] == ["k2b_aot"]
    ent = profiles.load()["compute_capability"]["8.6"]["triattn_xla"]
    assert ent["by_cc"]["order"] == ["cuda_80"] and ent["by_cc"]["rules"]["cuda_80"]["min_S"] == 400
    TR.apply("8.6", ent)
    assert TX.cells()["by_cc"]["8.6"]["order"] == ["cuda_80"]
    assert _sm80.cannot_serve("8.6", "bf16", 32, 1536, 1536, 1536, 4, 1, True) is None
    assert TX.select("8.6", "bfloat16", 32, 1536)[0] == "cuda_80" and TX.select("8.6", "bfloat16", 32, 512)[0] == "cuda_80"
    with pytest.raises(TX.Refused):                               # below min_S no row of the package serves: the caller takes the provider's own kernel
        TX.select("8.6", "bfloat16", 32, 384)
    TR.uninstall()
    assert TX.cells()["by_cc"]["8.6"] == kit


def test_the_8_9_entry_serves_the_cuda_row_from_352_tokens(monkeypatch, undo):
    """The 2x128 build: RTX 4090 1.03-1.11x per seed at 512-1280 tokens, RTX 4070 SUPER 1.006-1.03x; the kit's library was slower below 1408.
    From 352 tokens: RTX 4090 1.03x at 352 and 384, RTX 4070 SUPER 1.014x and 1.005x."""
    from af3_faster._core.kernels.triattn_xla import _sm80
    ent = profiles.load()["compute_capability"]["8.9"]["triattn_xla"]
    assert ent["by_cc"]["order"] == ["cuda_80"] and ent["by_cc"]["rules"]["cuda_80"]["min_S"] == 352
    TR.apply("8.9", ent)
    assert _sm80.cannot_serve("8.9", "bf16", 32, 448, 448, 448, 4, 1, True) is None
    assert TX.select("8.9", "bfloat16", 32, 448)[0] == "cuda_80" and TX.select("8.9", "bfloat16", 32, 1408)[0] == "cuda_80"
    assert TX.select("8.9", "bfloat16", 32, 352)[0] == "cuda_80" and TX.select("8.9", "bfloat16", 32, 384)[0] == "cuda_80"
    with pytest.raises(TX.Refused):
        TX.select("8.9", "bfloat16", 32, 320)
    TR.uninstall()


def test_host_libraries_are_picked_by_machine_type(monkeypatch):
    """The launcher and the CUDA libraries are host code: x86-64 builds (the kit's, no 'machine' in the manifest) and af3-faster's aarch64 builds for the GB10."""
    from af3_faster._core.kernels.triattn_xla import _sm80
    monkeypatch.setattr(_sm80, "_arch", lambda: "sm_120")
    for mach, sub in (("x86_64", "bin/cuda/sm_120/libtriattn_sm80_xla.so"), ("aarch64", "bin/cuda/sm_120/aarch64/libtriattn_sm80_xla.so")):
        monkeypatch.setattr(TX, "machine", lambda m=mach: m)
        assert _sm80.lib_entry()["file"] == sub
        launchers = {b["ffi_api_version"]: b["file"] for b in TX.binaries("launcher")}
        assert ("aarch64" in launchers["0.3"]) == (mach == "aarch64")
        assert len(TX.binaries("k2b_cubin")) > 40                                  # device code: the same on every host
    monkeypatch.setattr(TX, "machine", lambda: "riscv64")
    assert _sm80.lib_entry() is None and TX.binaries("launcher") == []             # no build: the row steps aside by name


def test_the_cuda_row_serves_12_1_from_960_tokens(monkeypatch, undo):
    from af3_faster._core.kernels.triattn_xla import _sm80
    monkeypatch.setattr(_sm80, "_arch", lambda: "sm_120")
    ent = profiles.load()["compute_capability"]["12.1"]["triattn_xla"]
    assert ent.get("default") is not False and ent["by_cc"]["rules"]["cuda_80"]["min_S"] == 960      # on by default, measured on the GB10
    TR.apply("12.1", ent)
    assert TX.select("12.1", "bfloat16", 32, 1024)[0] == "cuda_80"
    with pytest.raises(TX.Refused, match="S 896 < 960"):                           # below the threshold the row steps aside by name: the row-shared core serves
        TX.select("12.1", "bfloat16", 32, 896)
    assert _sm80.cannot_serve("12.1", "bf16", 32, 1024, 1024, 1024, 4, 1, True) is None


@pytest.mark.parametrize("cc", ["8.0", "8.6", "8.9", "12.0", "12.1"])
def test_uninstall_leaves_every_table_as_it_was(cc):
    """Also the per-row ``x_vs_pallas_core`` of a bridge cell the provider already had."""
    import copy
    ent = profiles.load()["compute_capability"].get(cc, {}).get("triattn_xla")
    if not ent:
        pytest.skip("no entry")
    before = copy.deepcopy((P.CELLS, P.BRIDGE, TX.cells()))
    TR.apply(cc, ent)
    assert (P.CELLS, P.BRIDGE, TX.cells()) != before
    TR.uninstall()
    assert (P.CELLS, P.BRIDGE, TX.cells()) == before
