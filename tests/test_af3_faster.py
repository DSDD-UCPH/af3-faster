"""CPU tests for af3-faster (no GPU)."""
from __future__ import annotations

import os
import re
import types
from pathlib import Path

import pytest

from af3_faster import EXIT_NOT_ACTIVE, FAST_MODELS, PREFIX, __version__, compat, host
from af3_faster.install import FAST_ENV, TREE_LEVERS, apply_fast_env

PKG = Path(__file__).resolve().parents[1] / "af3_faster"


def test_parse_model_flag():
    assert compat.parse_model_flag(["--json_path=x"]) == "alphafold3"
    assert compat.parse_model_flag(["--model=openfold3"]) == "openfold3"
    assert compat.parse_model_flag(["--model", "openbind0", "--out=y"]) == "openbind0"


def test_fork_args_takes_the_layer_arguments_of_newer_colabfold(monkeypatch):
    from af3_faster import forkargs

    class Stock:                                   # a stock layer of colabfold >= 3.1.15: adds the residual itself
        def __call__(self, act, mask, residual=None, keep_mask=None, new_flag=None):
            out = act * 10
            return out if residual is None else residual + out

    class Lower(Stock):                            # an af3-faster replacement written for (act, mask) ...
        def __call__(self, act, mask):
            return act * 10 + 0.25

    class Faster(Lower):                           # ... and one rebound on top of it (FlashPairformer over TRIMUL_CD)
        def __call__(self, act, mask):
            return super().__call__(act, mask) + 0.25

    class OwnResidual(Stock):                      # a replacement that takes the residual itself
        def __call__(self, act, mask, residual=None):
            return act * 10 + (0 if residual is None else residual) + 0.125

    class Helper:                                  # an af3-faster class that replaces no stock layer: left alone
        def __call__(self, x):
            return x

    class KwTop(Lower):                            # takes **kwargs and hands them down (dit_flat over dit_cond_merge)
        def __call__(self, *args, **kwargs):
            return super().__call__(*args, **kwargs) + 0.5

    Stock.__module__ = "alphafold3.model.network.modules"
    monkeypatch.setattr(forkargs, "_ours", lambda cls: cls in (Lower, Faster, OwnResidual, Helper, KwTop))   # stand-ins for af3-faster's
    modules = types.SimpleNamespace(TriangleMultiplication=Faster, GridSelfAttention=Stock, TransitionBlock=OwnResidual, helper=Helper,
                                    OuterProductMean=KwTop)
    assert sorted(forkargs.wrap_installed(modules)) == ["Faster", "KwTop", "Lower", "OwnResidual"]
    assert sorted(forkargs.wrap_installed(modules)) == ["Faster", "KwTop", "Lower", "OwnResidual"]   # idempotent: wrapped once
    assert KwTop()(1, None) == 10.75                               # the stack serves the calls it knows
    assert KwTop()(1, None, new_flag=True) == 10                   # one beneath does not take new_flag: the stock layer serves it
    assert not hasattr(Helper.__call__, "_af3_faster_fork_args")
    assert OwnResidual()(1, None, residual=2) == 12.125            # passed to it, not added a second time
    layer = Faster()
    assert layer(1, None) == 10.5                                  # orig / colabfold 3.1.7: unchanged
    assert layer(1, None, residual=2) == 12.5                      # residual added once to the replacement's output
    assert layer(1, None, keep_mask="km") == 10.5                  # PAD_KEEP off: the build ignores keep_mask too
    monkeypatch.setattr(forkargs, "_pad_keep", lambda: True)
    assert layer(1, None, residual=2, keep_mask="km") == 12        # PAD_KEEP on: down to the stock layer, which adds the residual itself
    monkeypatch.setattr(forkargs, "_pad_keep", lambda: False)
    assert Lower()(1, None, new_flag=True) == 10                   # an argument the replacement does not know: the stock layer
    assert forkargs.FALLBACK[("Lower", "new_flag")] == 1
    assert Stock.__call__.__name__ == "__call__" and not hasattr(Stock.__call__, "_af3_faster_fork_args")


def test_fork_args_knows_af3_faster_classes_by_their_source_file():
    from af3_faster import forkargs

    class Stock:
        def __call__(self, x):
            return x

    Stock.__module__ = "alphafold3.model.network.diffusion_transformer"
    assert not forkargs._ours(Stock) and not forkargs._ours(object)
    cls = type("Named", (Stock,), {"__call__": compat.parse_model_flag})        # a __call__ written in af3_faster/ ...
    cls.__module__ = "alphafold3.model.network.diffusion_transformer"         # ... under AlphaFold 3's module name, as HOIST_LOGITS does
    assert forkargs._ours(cls)


def _in_package(fn):
    """A copy of ``fn`` whose code reads as written in af3_faster/ (what a lever's ``__call__`` is)."""
    return types.FunctionType(fn.__code__.replace(co_filename=str(PKG / "extra" / "a_lever.py")), fn.__globals__, fn.__name__, fn.__defaults__, fn.__closure__)


def test_fork_args_reads_a_lever_class_through_functools_wraps_and_its_own_wrapper():
    """HOIST_LOGITS, dit_cond_merge and dit_flat write ``__call__(self, *args, **kwargs)`` under ``functools.wraps(Stock.__call__)``: the
    class is still af3-faster's (also once wrapped here), and its own parameters are ``**kwargs``, not the stock layer's."""
    import functools
    import inspect
    from af3_faster import forkargs

    class Stock:
        def __call__(self, act, mask, residual=None):
            return act * 10 if residual is None else residual + act * 10

    Stock.__module__ = "alphafold3.model.network.diffusion_head"

    def call(self, *args, **kwargs):
        mode = kwargs.pop("mode", None)                  # the lever's own argument, passed by the lever class above it
        return Stock.__call__(self, *args, **kwargs) + (1.5 if mode == "precompute" else 0.5)

    call = functools.wraps(Stock.__call__)(_in_package(call))
    call.__signature__ = inspect.signature(Stock.__call__)
    Lever = type("DiffusionHead", (Stock,), {"__call__": call, "__module__": Stock.__module__})
    assert call.__wrapped__ is Stock.__call__ and forkargs._own_call(Lever) is call
    assert forkargs._ours(Lever) and not forkargs._ours(Stock)
    assert forkargs._accepts(call) == ({"self"}, True)
    forkargs.wrap(Lever)
    assert forkargs._ours(Lever) and forkargs._own_call(Lever) is call        # a wrapped class is still af3-faster's: a later lever stacks on it
    assert Lever()(1, None) == 10.5
    assert Lever()(1, None, residual=2) == 12.5                               # **kwargs does not name residual: added here, once
    # google-deepmind 3.0.4: dit_cond_merge's head calls the hoist's head beneath it with mode=. Read through functools.wraps that is
    # not a stock parameter, and the stock layer raised on it; the lever takes it in its **kwargs.
    before = dict(forkargs.FALLBACK)
    assert Lever()(1, None, mode="precompute") == 11.5 and forkargs.FALLBACK == before


def test_fork_args_wraps_every_class_of_a_stack_that_shares_one_name(monkeypatch):
    """dit_flat over dit_cond_merge over HOIST_LOGITS all carry the stock class's name (Haiku parameter scopes): told apart by identity.
    The first class that names its arguments decides; an argument only a lever passes to the class beneath it is not a newer build's."""
    from af3_faster import forkargs

    class Stock:
        def __call__(self, act, mask, newer=None):
            return act * 10

    class Hoist(Stock):
        def __call__(self, act, mask):
            return act * 10 + 0.25

    class Merge(Hoist):
        def __call__(self, act, mask, mode="step"):                  # ``mode`` is the lever's own argument; Hoist beneath does not take it
            return super().__call__(act, mask) + (1 if mode == "precompute" else 0)

    class Flat(Merge):
        def __call__(self, *args, **kwargs):
            return super().__call__(*args, **kwargs) + 0.5

    Stock.__module__ = "alphafold3.model.network.diffusion_transformer"
    for c in (Hoist, Merge, Flat):
        c.__name__ = "Transformer"
    monkeypatch.setattr(forkargs, "_ours", lambda cls: cls in (Hoist, Merge, Flat))
    monkeypatch.setattr(forkargs, "FALLBACK", {})
    assert forkargs.wrap_installed(types.SimpleNamespace(Transformer=Flat)) == ["Transformer"] * 3
    assert all(getattr(c.__dict__["__call__"], "_af3_faster_fork_args", False) for c in (Hoist, Merge, Flat))
    assert Flat()(1, None) == 10.75
    assert Flat()(1, None, mode="precompute") == 11.75 and not forkargs.FALLBACK     # named by the first class that names arguments
    assert Flat()(1, None, residual=2) == 12.75                                      # added once, at the top
    assert Flat()(1, None, newer=True) == 10 and forkargs.report() == {"Transformer:newer": 1}


def test_extra_install_wraps_the_bound_layers_even_when_a_lever_fails(monkeypatch):
    from af3_faster import extra, forkargs
    calls = []
    monkeypatch.setattr(extra, "_STATE", {"installed": None, "profile": None, "skipped": (), "aside": ()})
    monkeypatch.setattr(extra, "plan", lambda environ=None: (types.SimpleNamespace(settings={}, id="default", build=""), ("pairfuse",), ()))
    monkeypatch.setattr(extra.config, "set_profile", lambda settings: None)
    monkeypatch.setattr(forkargs, "wrap_installed", lambda *a: calls.append("wrapped"))

    def boom():
        raise RuntimeError("lever")

    monkeypatch.setattr(extra.importlib, "import_module", lambda name: types.SimpleNamespace(install=boom if name.endswith("pairfuse") else (lambda: None)))
    with pytest.raises(RuntimeError):
        extra.install()
    assert calls == ["wrapped"]


def test_extra_line_names_the_levers_that_stepped_aside(monkeypatch, capsys):
    from af3_faster import extra, forkargs
    monkeypatch.setattr(extra, "_STATE", {"installed": None, "profile": None, "skipped": (), "aside": ()})
    monkeypatch.setattr(extra, "plan", lambda environ=None: (types.SimpleNamespace(settings={}, id="8.9", build="b"), ("pairfuse", "dit_flat"), ()))
    monkeypatch.setattr(extra.config, "set_profile", lambda settings: None)
    monkeypatch.setattr(forkargs, "wrap_installed", lambda *a: [])
    monkeypatch.setattr(extra, "_retire_legacy_af3x", lambda: None)
    monkeypatch.setattr(extra.atexit, "register", lambda fn: None)
    monkeypatch.setattr(extra.profiles, "device", lambda: extra.profiles.Device("card", "8.9"))
    monkeypatch.setattr(extra.importlib, "import_module", lambda name: types.SimpleNamespace(install=lambda: not name.endswith("dit_flat")))
    assert extra.install() == ["pairfuse"]
    assert "installed=pairfuse stepped_aside=dit_flat" in capsys.readouterr().out


def test_pairfuse_leaves_a_call_with_an_argument_it_does_not_read_to_the_build(monkeypatch):
    pytest.importorskip("haiku")
    from af3_faster.extra import pairfuse as PF

    class Stock:
        def __call__(self, act, pair_mask, single_act=None, seq_mask=None, use_dropout=False, extra_pair_bias=None, keep_mask=None):
            return "stock", keep_mask

    monkeypatch.setitem(PF._STATE["counts"], "res_fallback", {})
    _, New = PF._make_pairformer(types.SimpleNamespace(PairFormerIteration=Stock, hm=None))
    assert New()("act", "mask", keep_mask="km") == ("stock", "km")           # the PAD_KEEP kernels' mask: the build's own iteration
    assert PF._STATE["counts"]["res_fallback"] == {"fork_args:keep_mask": 1}


def test_doctor_previews_the_levers_as_install_fast_decides_them(monkeypatch, capsys):
    from af3_faster import doctor, install
    reasons = {"HOIST_LOGITS": "native_pair_logits_precompute", "COND_SHARE": "native_sample_unsupported:anchor_missing"}
    monkeypatch.setattr(install, "_skip_reason", lambda lever: reasons.get(lever))
    monkeypatch.setattr(doctor.compat, "native_stack_ok", lambda: (False, "alphafold3_missing"))
    try:
        doctor.main([])
    except SystemExit:
        pass
    out = capsys.readouterr().out
    assert "HOIST_LOGITS:skip:native_pair_logits_precompute" in out and "COND_SHARE:skip:native_sample_unsupported:anchor_missing" in out


def test_pair_logits_precompute_is_read_beneath_the_levers(monkeypatch):
    DT = pytest.importorskip("alphafold3.model.network.diffusion_transformer")

    class Stock:
        def __call__(self, act, mask, precompute_pair_logits=False):
            return act

    class Lever(Stock):
        def __call__(self, *args, **kwargs):
            return super().__call__(*args, **kwargs)

    monkeypatch.setattr(DT, "Transformer", Lever)
    assert compat.native_precomputes_pair_logits()
    monkeypatch.setattr(DT, "Transformer", type("Plain", (), {"__call__": lambda self, act, mask: act}))
    assert not compat.native_precomputes_pair_logits()


def test_cache_flag_without_the_colabfold_distribution_name(monkeypatch):
    from importlib import metadata
    from af3_faster import data_files
    stock = metadata.version

    def version(dist):
        if dist == "alphafold3-colabfold":
            raise metadata.PackageNotFoundError(dist)
        return {"jax": "0.10.2", "tokamax": "0.0.12"}.get(dist) or stock(dist)

    monkeypatch.setattr(metadata, "version", version)
    monkeypatch.setattr(compat, "native_version", lambda: "3.1.21")
    monkeypatch.setenv("XDG_CACHE_HOME", "/c")
    assert data_files.cache_flag(["--json_path=x"]) == ["--cache_dir=/c/af3-faster/3.1.21-0.10.2-0.0.12"]
    assert data_files.cache_flag(["--cache_dir=/mine"]) == []


def test_build_and_card_entry_follow_what_is_installed_and_asked_for(monkeypatch):
    from importlib import metadata
    from af3_faster import profiles, setup_cmd
    both = {"alphafold3-colabfold": "3.1.7", "alphafold3": "3.0.4"}

    def version(dist):
        if dist not in both:
            raise metadata.PackageNotFoundError(dist)
        return both[dist]

    monkeypatch.setattr(profiles.metadata, "version", version)
    monkeypatch.setattr(compat, "native_has_decoded_ccd", lambda: False)        # google-deepmind's package imports; the other is a leftover
    assert profiles.alphafold3_build() == "alphafold3==3.0.4"
    monkeypatch.setattr(compat, "native_has_decoded_ccd", lambda: True)
    assert profiles.alphafold3_build() == "alphafold3-colabfold==3.1.7"
    both.pop("alphafold3-colabfold")
    assert profiles.alphafold3_build() == "alphafold3==3.0.4"
    # the fork under google-deepmind's distribution name is not google-deepmind's: setup does not build over it unasked
    monkeypatch.setattr(setup_cmd, "_version", lambda dist: {"alphafold3": "3.1.21"}.get(dist, ""))
    assert setup_cmd.installed() == ("", "3.1.21")
    monkeypatch.setattr(setup_cmd, "_version", lambda dist: {"alphafold3": "3.0.5"}.get(dist, ""))
    assert setup_cmd.installed() == ("3.0.5", "")
    dev = profiles.Device("NVIDIA GeForce RTX 4090", "8.9")
    assert profiles.card_entry("triattn_xla", {}, dev)[1] and profiles.card_entry("triattn_xla", {"AF3_FASTER_GPU_PROFILE": "8.9"}, dev)[1]
    for other in ("default", "12.0"):                                           # --gpu-profile leaves this card's own tables out
        assert profiles.card_entry("triattn_xla", {"AF3_FASTER_GPU_PROFILE": other}, dev) == ("8.9", None)
        assert profiles.card_entry("dit_gemm", {"AF3_FASTER_GPU_PROFILE": other}, dev) == ("8.9", None)


def test_token_logits_hoist_says_so_where_it_has_no_seam(monkeypatch, capsys):
    from af3_faster.extra import token_logits_hoist as TLH
    monkeypatch.setitem(TLH._STATE, "installed", False)
    monkeypatch.setattr(compat, "native_has_conditioning_only", lambda: True)   # the ColabFold tree
    assert TLH.install() is False and "not installed" in capsys.readouterr().out


def test_fast_allowed():
    assert compat.fast_allowed("alphafold3") and compat.fast_allowed("openfold3")
    assert not compat.fast_allowed("protenix") and not compat.fast_allowed("boltz2")


def test_is_of3_from_model_and_flag():
    gc = types.SimpleNamespace(model="openfold3", of3_weights=False)
    assert compat.is_of3(gc) and compat.model_name(gc) == "openfold3"
    gc2 = types.SimpleNamespace(of3_weights=True)
    assert compat.is_of3(gc2)
    gc3 = types.SimpleNamespace(model="alphafold3", of3_weights=False)
    assert not compat.is_of3(gc3)


def test_ending_bias_transposed_falls_back_without_native():
    gc = types.SimpleNamespace(model="openfold3")
    assert compat.ending_bias_transposed(gc, True) is True
    assert compat.ending_bias_transposed(gc, False) is False
    assert compat.ending_bias_transposed(types.SimpleNamespace(model="alphafold3"), True) is False


def test_kernel_tile_buckets():
    b = host.kernel_tile_buckets()
    assert b[0] == 64 and b[-1] == 5120 and 1024 in b and 32 not in b
    argv, src = host.inject_buckets(["--json_path=x.json"])
    assert src == "kernel_tile" and argv[0].startswith("--buckets=64,128")
    argv2, src2 = host.inject_buckets(["--buckets=256,512", "--json_path=x.json"])
    assert src2 == "caller" and argv2[0].startswith("--buckets=256")


def test_apply_fast_env(monkeypatch):
    monkeypatch.delenv("AF3_FLASHPAIRFORMER", raising=False)
    monkeypatch.delenv("AF3_JAX_SAMPLER_BF16", raising=False)
    monkeypatch.delenv("AF3_JAX_HOIST_LOGITS", raising=False)
    monkeypatch.delenv("AF3_DIFFUSION_HOIST", raising=False)
    monkeypatch.delenv("AF3_JAX_COND_SHARE", raising=False)
    monkeypatch.delenv("AF3_JAX_ATOM_COND_HOIST", raising=False)
    monkeypatch.delenv("MODEL_OPT_LEVERS_OFF", raising=False)
    apply_fast_env()
    assert os.environ["AF3_FLASHPAIRFORMER"] == "both"
    assert os.environ["AF3_DIFFUSION_HOIST"] == "1"
    assert os.environ["AF3_JAX_TTR"] == "fast"
    assert os.environ["AF3_JAX_TRIMUL_CD"] == "fast"
    assert os.environ["AF3_JAX_SAMPLER_BF16"] == "1"
    assert os.environ["AF3_JAX_HOIST_LOGITS"] == "1"
    assert os.environ["AF3_JAX_COND_SHARE"] == "1"
    assert os.environ["AF3_JAX_ATOM_COND_HOIST"] == "1"


def test_sampler_bf16_default_on_can_disable(monkeypatch):
    from af3_faster.install import _skip_reason
    from af3_faster.levers import sampler_bf16 as sbf
    monkeypatch.delenv("AF3_JAX_SAMPLER_BF16", raising=False)
    monkeypatch.delenv("MODEL_OPT_LEVERS_OFF", raising=False)
    apply_fast_env()
    assert sbf.wanted() is True
    assert _skip_reason("SAMPLER_BF16") is None
    monkeypatch.setenv("AF3_JAX_SAMPLER_BF16", "0")
    assert sbf.wanted() is False
    monkeypatch.setenv("AF3_JAX_SAMPLER_BF16", "1")
    monkeypatch.setenv("MODEL_OPT_LEVERS_OFF", "SAMPLER_BF16")
    apply_fast_env()
    assert os.environ["AF3_JAX_SAMPLER_BF16"] == "0"
    assert sbf.wanted() is False


def test_consume_fast_flags_cli(monkeypatch):
    monkeypatch.delenv("AF3_JAX_SAMPLER_BF16", raising=False)
    monkeypatch.delenv("AF3_JAX_HOIST_LOGITS", raising=False)
    from af3_faster.__main__ import _consume_fast_flags
    rest = _consume_fast_flags(["--json_path=a.json", "--no-sampler-bf16", "--output_dir=/tmp"])
    assert rest == ["--json_path=a.json", "--output_dir=/tmp"]
    assert os.environ["AF3_JAX_SAMPLER_BF16"] == "0"
    rest = _consume_fast_flags(["--sampler-bf16", "1", "--model=openfold3"])
    assert rest == ["--model=openfold3"]
    assert os.environ["AF3_JAX_SAMPLER_BF16"] == "1"
    rest = _consume_fast_flags(["--no-hoist-logits", "--json_path=x.json"])
    assert rest == ["--json_path=x.json"]
    assert os.environ["AF3_JAX_HOIST_LOGITS"] == "0"


def test_hoist_logits_default_on_can_disable(monkeypatch):
    from af3_faster.install import _skip_reason
    from af3_faster.levers import hoist_logits as hl
    monkeypatch.delenv("AF3_JAX_HOIST_LOGITS", raising=False)
    monkeypatch.delenv("MODEL_OPT_LEVERS_OFF", raising=False)
    monkeypatch.setattr(compat, "native_precomputes_pair_logits", lambda: False)   # any build but colabfold 3.1.12 / 3.1.13
    apply_fast_env()
    assert os.environ["AF3_JAX_HOIST_LOGITS"] == "1"
    assert hl.wanted() is True
    assert _skip_reason("HOIST_LOGITS") is None
    monkeypatch.setenv("AF3_JAX_HOIST_LOGITS", "0")
    assert hl.wanted() is False
    monkeypatch.setenv("AF3_JAX_HOIST_LOGITS", "1")
    monkeypatch.setenv("MODEL_OPT_LEVERS_OFF", "HOIST_LOGITS")
    apply_fast_env()
    assert os.environ["AF3_JAX_HOIST_LOGITS"] == "0"
    assert hl.wanted() is False


def test_per_block_pair_ln():
    assert compat.per_block_pair_ln(types.SimpleNamespace(model="openfold3")) is True
    assert compat.per_block_pair_ln(types.SimpleNamespace(model="alphafold3")) is False
    assert compat.per_block_pair_ln(types.SimpleNamespace(model="openbind0")) is False


def test_hoist_logits_native_safe_targets(monkeypatch):
    from af3_faster.install import NATIVE_SKIP, _skip_reason
    from af3_faster.levers import hoist_logits as hl
    monkeypatch.setattr(compat, "native_precomputes_pair_logits", lambda: False)
    assert "HOIST_LOGITS" not in NATIVE_SKIP
    assert "ATOM_COND_HOIST" in NATIVE_SKIP
    assert _skip_reason("HOIST_LOGITS") is None
    assert any(t.endswith(":DiffusionHead") for t in hl.REBINDS)
    assert any("Model._sample_diffusion" in t for t in hl.REBINDS)
    assert not any("__call__" in t for t in hl.REBINDS)
    assert hl.INSTALL_AFTER_ADDON is True


def test_force_sampler_f32_wrapper():
    try:
        import jax.numpy as jnp
    except Exception:
        return
    from af3_faster.levers.sampler_bf16 import _force_sampler_f32

    def stock(_gc, sampler=False):
        return jnp.bfloat16

    fn = _force_sampler_f32(stock)
    assert fn(None, sampler=True) == jnp.float32
    assert fn(None, sampler=False) == jnp.bfloat16


def test_tree_lever_order():
    names = [n for n, _ in TREE_LEVERS]
    assert names[0] == "cond_share" and names[-1] == "hoist_logits"
    assert names.index("triatt_xla") < names.index("trimul_cd")
    assert "dattn" in names and "ttr" in names and "lnp" in names


def test_split_mode_roundtrip():
    from af3_faster.__main__ import _split_mode
    mode, rest = _split_mode(["--mode", "off", "--json_path=a.json", "--model=openfold3"])
    assert mode == "off" and rest == ["--json_path=a.json", "--model=openfold3"]
    mode, rest = _split_mode(["--mode=fast", "--output_dir=/tmp"])
    assert mode == "fast" and "--mode" not in rest


def test_opt_core_tile_tables():
    from af3_faster._core.kernels import fpf_pallas_serve as S
    assert "8.9" in S.TILE_TABLES and "12.0" in S.TILE_TABLES
    assert S.tiles_label("8.9") == "own:8.9"
    assert S.tiles_label("12.0") == "own:12.0"
    assert S.attn_cfg(1024, "8.9")["bq"] == 64
    assert S.attn_cfg(1024, "12.0")["bq"] == 128


def test_probe_fix_in_serve_source():
    import inspect
    from af3_faster._core.kernels.pallas import serve as PS
    src = inspect.getsource(PS._walk)
    assert "eager_constant_folding(False)" in src
    assert "with jax.ensure_compile_time_eval():" not in src


def test_prefix():
    assert PREFIX == "[af3-faster]"
    assert EXIT_NOT_ACTIVE == 3
    assert "openfold3" in FAST_MODELS
    assert __version__ == "0.4.1"


def test_gate_refuses_protenix():
    from af3_faster.__main__ import _gate_model
    with pytest.raises(SystemExit) as ei:
        _gate_model(["--model=protenix", "--json_path=x.json"])
    assert ei.value.code == EXIT_NOT_ACTIVE
    if compat.of3_supported():
        assert _gate_model(["--model=openfold3"]) == "openfold3"
    else:
        assert _gate_model(["--json_path=x.json"]) == "alphafold3"


def test_of3_weights_from_dir(tmp_path):
    empty = tmp_path / "empty"
    empty.mkdir()
    ok, where = compat.of3_weights_present("alphafold3", None)
    assert not ok and where == "no --model_dir"
    ok, where = compat.of3_weights_present("alphafold3", str(empty))
    assert not ok and "no_weights_in" in where
    p = tmp_path / "w"
    p.mkdir()
    (p / "openfold3.bin.zst").write_bytes(b"x")
    (p / "af3.bin.zst").write_bytes(b"y")
    ok, where = compat.of3_weights_present("openfold3", str(p))
    assert ok and where.endswith("openfold3.bin.zst")
    ok, where = compat.of3_weights_present("alphafold3", str(p))
    assert ok and where.endswith("af3.bin.zst")


def test_native_has_fix1_from_script(tmp_path):
    script = tmp_path / "run_alphafold.py"
    script.write_text("class ModelRunner:\n    def __init__(self):\n        self._autotune_attempted = False\n")
    assert compat.native_has_fix1(str(script))
    script.write_text("class ModelRunner:\n    pass\n")
    assert not compat.native_has_fix1(str(script))


def test_main_protenix_exits_before_native(monkeypatch):
    monkeypatch.setenv("AF3_FASTER_BOOTED", "1")
    from af3_faster.__main__ import main
    with pytest.raises(SystemExit) as ei:
        main(["--mode", "fast", "--model", "protenix", "--json_path=x.json"])
    assert ei.value.code == EXIT_NOT_ACTIVE


def test_find_run_alphafold_env(tmp_path, monkeypatch):
    (tmp_path / "run_alphafold.py").write_text("# stub\n")
    monkeypatch.setenv("AF3_FASTER_REPO", str(tmp_path))
    monkeypatch.delenv("AF3_RUN_ALPHAFOLD", raising=False)
    assert compat.find_run_alphafold() == str(tmp_path / "run_alphafold.py")


def test_find_run_alphafold_explicit_script(tmp_path, monkeypatch):
    script = tmp_path / "run_alphafold.py"
    script.write_text("# stub\n")
    monkeypatch.setenv("AF3_RUN_ALPHAFOLD", str(script))
    monkeypatch.delenv("AF3_FASTER_REPO", raising=False)
    assert compat.find_run_alphafold() == str(script)


def test_no_opt_core_module_path_in_sources():
    ident = re.compile(r"(?<![A-Za-z0-9_])opt_core(?![A-Za-z0-9_])")
    hits = []
    for p in PKG.rglob("*.py"):
        if "__pycache__" in p.parts:
            continue
        for i, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
            if ident.search(line):
                hits.append(f"{p.relative_to(PKG)}:{i}")
    assert hits == []


def test_vendored_modules_import():
    import importlib
    mods = [
        "af3_faster._core",
        "af3_faster._core.oom",
        "af3_faster._core.gates",
        "af3_faster._core.cell_census",
        "af3_faster._core.kernels",
        "af3_faster._core.kernels.pallas",
        "af3_faster._core.kernels.pallas.serve",
        "af3_faster._core.kernels.fpf_pallas_serve",
        "af3_faster._core.kernels.fpf_pallas",
        "af3_faster._core.mem",
        "af3_faster.doctor",
        "af3_faster.install",
    ]
    for name in mods:
        importlib.import_module(name)


def test_pallas_cells_via_resources():
    import importlib.resources as ir
    root = ir.files("af3_faster._core.kernels.pallas")
    data = (root / "PALLAS_CELLS.json").read_text(encoding="utf-8")
    assert '"cells"' in data and '"rows"' in data
    vend = ir.files("af3_faster._core").joinpath("VENDORED.json").read_text(encoding="utf-8")
    assert "0.5.229.0" in vend


def test_doctor_module_importable():
    from af3_faster.doctor import main as doctor_main
    assert callable(doctor_main)


def test_version_tuple():
    assert compat._version_tuple("3.1.14") >= (3, 1, 7)
    assert compat._version_tuple("3.1.6") < (3, 1, 7)


def test_native_version_reads_installed_dist():
    ver = compat.native_version()
    assert ver and ver != "0"
    if compat.native_flavor() == compat.FLAVOR_COLABFOLD:
        assert compat._version_tuple(ver) >= (3, 1, 7)
    else:
        assert compat._version_tuple(ver) >= (3, 0, 0)


def test_native_flavor_matches_installed_alphafold3():
    flavor = compat.native_flavor()
    assert flavor in (compat.FLAVOR_COLABFOLD, compat.FLAVOR_ORIG)
    assert compat.of3_supported() is (flavor == compat.FLAVOR_COLABFOLD)
    assert compat.native_has_decoded_ccd() is (flavor == compat.FLAVOR_COLABFOLD)


def test_call_native_drops_unknown_kwargs():
    def orig(x, name):
        return (x, name)

    assert compat.call_native(orig, 1, name="n", global_config="gc", atom=True) == (1, "n")

    def colab(x, name, global_config=None, atom=False):
        return (x, name, global_config, atom)

    assert compat.call_native(colab, 1, name="n", global_config="gc", atom=True) == (1, "n", "gc", True)


def test_drop_model_flag_keeps_model_dir():
    argv = ["--json_path=a.json", "--model", "openfold3", "--model_dir=/w", "--output_dir=/o"]
    assert compat.drop_model_flag(argv) == ["--json_path=a.json", "--model_dir=/w", "--output_dir=/o"]
    assert compat.drop_model_flag(["--model=alphafold3", "--model_dir=/w"]) == ["--model_dir=/w"]


def test_gate_refuses_of3_on_orig(monkeypatch):
    monkeypatch.setattr(compat, "native_flavor", lambda: compat.FLAVOR_ORIG)
    from af3_faster.__main__ import _gate_model
    with pytest.raises(SystemExit) as ei:
        _gate_model(["--model=openfold3", "--json_path=x.json"])
    assert ei.value.code == EXIT_NOT_ACTIVE
    assert _gate_model(["--json_path=x.json"]) == "alphafold3"


def test_main_of3_on_orig_exits_before_native(monkeypatch):
    monkeypatch.setenv("AF3_FASTER_BOOTED", "1")
    monkeypatch.setattr(compat, "native_flavor", lambda: compat.FLAVOR_ORIG)
    monkeypatch.setattr(compat, "of3_supported", lambda flavor=None: False)
    from af3_faster.__main__ import main
    with pytest.raises(SystemExit) as ei:
        main(["--mode", "fast", "--model", "openfold3", "--json_path=x.json"])
    assert ei.value.code == EXIT_NOT_ACTIVE


def test_skip_hoist_logits_on_orig(monkeypatch):
    from af3_faster.install import _skip_reason
    monkeypatch.setattr(compat, "native_has_conditioning_only", lambda: False)
    monkeypatch.setattr(compat, "native_precomputes_pair_logits", lambda: False)
    assert _skip_reason("HOIST_LOGITS") is None
    assert _skip_reason("DIFFUSION_HOIST") is None


def test_skip_hoist_logits_where_colabfold_precomputes_them(monkeypatch):
    from af3_faster.install import _skip_reason
    monkeypatch.setattr(compat, "native_precomputes_pair_logits", lambda: True)          # alphafold3-colabfold 3.1.12 and 3.1.13
    assert _skip_reason("HOIST_LOGITS") == "native_pair_logits_precompute"


def test_skip_diffusion_hoist_on_colabfold(monkeypatch):
    from af3_faster.install import _skip_reason
    monkeypatch.setattr(compat, "native_has_conditioning_only", lambda: True)
    assert _skip_reason("DIFFUSION_HOIST") == "native_pair_atom_cond"


def test_main_missing_script_exits(monkeypatch, tmp_path):
    monkeypatch.setenv("AF3_FASTER_BOOTED", "1")
    monkeypatch.setenv("AF3_RUN_ALPHAFOLD", str(tmp_path / "missing_run_alphafold.py"))
    from af3_faster.__main__ import main
    with pytest.raises(SystemExit) as ei:
        main(["--mode", "off", "--json_path=x.json"])
    assert ei.value.code == EXIT_NOT_ACTIVE


def _load_mod(tmp_path: Path, name: str, source: str):
    import importlib.util
    path = tmp_path / f"{name}.py"
    path.write_text(source, encoding="utf-8")
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_SAMPLE_30X_GUIDED = '''
from __future__ import annotations

EVENTS = []


def _custom_guidance(pos, noise_level):
    EVENTS.append(("guide", noise_level))
    return pos + 1


def _custom_polish(pos):
    EVENTS.append(("polish", pos))
    return pos + 10


def sample(denoising_step, batch, key, config):
  def apply_denoising_step(carry, noise_level):
    key, positions, noise_level_prev = carry
    positions_out = denoising_step(positions, noise_level_prev)
    positions_out = _custom_guidance(positions_out, noise_level)
    return (key, positions_out, noise_level), positions_out

  num_samples = 2
  noise_levels = [10, 5, 1]
  positions = 0
  init = (
      [0, 1],
      positions,
      jnp.tile(noise_levels[None, 0], (num_samples,)),
  )
  apply_denoising_step = hk.vmap(apply_denoising_step, in_axes=(0, None), split_rng=True)
  result, _ = hk.scan(apply_denoising_step, init, noise_levels[1:], unroll=4)
  _, positions_out, _ = result
  positions_out = _custom_polish(positions_out)
  return {"atom_positions": positions_out}
'''


_SAMPLE_317 = '''
def sample(denoising_step, batch, key, config, global_config=None):
  def apply_denoising_step(carry, noise_level):
    key, positions, noise_level_prev = carry
    positions_out = denoising_step(positions, noise_level_prev)
    return (key, positions_out, noise_level), positions_out

  init = (
      key,
      positions,
      jnp.tile(noise_levels[None, 0], (num_samples,)),
  )
  result, _ = hk.scan(apply_denoising_step, init, noise_levels[1:], unroll=1)
  _, positions_out, _ = result
  return {"atom_positions": positions_out}
'''


_SAMPLE_INCOMPAT = '''
def sample(denoising_step, batch, key, config):
  def apply_denoising_step(carry, noise_level):
    key, positions, noise_level_prev, extra_state = carry
    return (key, positions, noise_level, extra_state), positions

  result, _ = hk.scan(apply_denoising_step, init, noise_levels[1:], unroll=4)
  return {"atom_positions": result[1]}
'''


def test_cond_share_edits_native_30x_and_317_and_preserves_custom_logic(tmp_path, monkeypatch):
    import sys
    from af3_faster.extra import cond_share_native as CN
    from af3_faster.levers import cond_share as CS

    m30 = _load_mod(tmp_path, "fake_dh_30", _SAMPLE_30X_GUIDED)
    src30, why30 = CN.edited_source(m30.sample)
    assert why30 is None and "unroll=4" in src30 and "_custom_guidance" in src30 and "_custom_polish" in src30

    m317 = _load_mod(tmp_path, "fake_dh_317", _SAMPLE_317)
    src317, why317 = CN.edited_source(m317.sample)
    assert why317 is None and "unroll=1" in src317

    mbad = _load_mod(tmp_path, "fake_dh_bad", _SAMPLE_INCOMPAT)
    src_bad, why_bad = CN.edited_source(mbad.sample)
    assert src_bad is None and why_bad.startswith("anchor_missing:")

    # Execute the installed lever on the guided 3.0.x module: custom guidance & polish must still run,
    # scan input must be the unbatched (noise_levels[1:], noise_levels[:-1]) pair, and unroll=4 must stay.
    scan_calls = []

    class FakeHk:
        @staticmethod
        def vmap(fn, **_kw):
            return fn

        @staticmethod
        def scan(fn, init, xs, unroll=None):
            scan_calls.append((init, xs, unroll))
            carry = init
            for lvl, prev in zip(xs[0], xs[1]):
                carry, _ = fn(carry, (lvl, prev))
            return carry, None

    m30.hk = FakeHk
    m30.jnp = types.SimpleNamespace(tile=lambda *a: (_ for _ in ()).throw(AssertionError("jnp.tile should be removed")))

    for name, mod in (
        ("alphafold3", types.ModuleType("alphafold3")),
        ("alphafold3.model", types.ModuleType("alphafold3.model")),
        ("alphafold3.model.network", types.ModuleType("alphafold3.model.network")),
        ("alphafold3.model.network.diffusion_head", m30),
    ):
        monkeypatch.setitem(sys.modules, name, mod)

    orig_sample = m30.sample
    CS._STATE.update(installed=False, traced=0, stock=None)
    try:
        assert CS.install() is True
        seen_prev = []
        out = m30.sample(lambda pos, t_prev: (seen_prev.append(t_prev) or pos), None, None, None)
        assert scan_calls == [(([0, 1], 0), ([5, 1], [10, 5]), 4)]
        assert seen_prev == [10, 5]
        assert m30.EVENTS == [("guide", 5), ("guide", 1), ("polish", 2)]
        assert out == {"atom_positions": 12}
    finally:
        CS.uninstall()
    assert m30.sample is orig_sample


def test_cond_share_skip_reason_guards_incompatible_sample(monkeypatch):
    from af3_faster.extra import cond_share_native as CN
    from af3_faster.install import _skip_reason

    monkeypatch.setattr(compat, "native_has_cond_share", lambda: True)
    assert _skip_reason("COND_SHARE") == "native_sample_scan_share"

    monkeypatch.setattr(compat, "native_has_cond_share", lambda: False)
    monkeypatch.setattr(CN, "native_supported", lambda: (True, None))
    assert _skip_reason("COND_SHARE") is None

    monkeypatch.setattr(CN, "native_supported", lambda: (False, "anchor_missing:x"))
    assert _skip_reason("COND_SHARE") == "native_sample_unsupported:anchor_missing"     # the reason names the cause, without the anchor text
    monkeypatch.setattr(CN, "native_supported", lambda: (False, "wrapped"))
    assert _skip_reason("COND_SHARE") == "native_sample_unsupported:wrapped"


_SAMPLE_LIVE = '''
SCALE = 1


class hk:
    @staticmethod
    def scan(fn, init, xs, unroll=None):
        carry = init
        for lvl, prev in zip(*xs):
            carry, _ = fn(carry, (lvl, prev))
        return carry, None


def _helper(pos):
    return pos


def sample(denoising_step, batch, key, config, bonus=SCALE):
  def apply_denoising_step(carry, noise_level):
    key, positions, noise_level_prev = carry
    positions_out = _helper(positions) + SCALE
    return (key, positions_out, noise_level), positions_out

  noise_levels = [3, 2, 1]
  positions = 0
  init = (
      key,
      positions,
      jnp.tile(noise_levels[None, 0], (num_samples,)),
  )
  result, _ = hk.scan(apply_denoising_step, init, noise_levels[1:], unroll=4)
  _, positions_out, _ = result
  return {"atom_positions": positions_out + bonus}
'''


def _as_diffusion_head(monkeypatch, mod):
    import sys
    for name, m in (("alphafold3", types.ModuleType("alphafold3")), ("alphafold3.model", types.ModuleType("alphafold3.model")),
                    ("alphafold3.model.network", types.ModuleType("alphafold3.model.network")),
                    ("alphafold3.model.network.diffusion_head", mod)):
        monkeypatch.setitem(sys.modules, name, m)


def test_cond_share_edited_sampler_runs_on_the_live_module_globals(tmp_path):
    """A module-level name changed AFTER the lever is in (a fork's guidance scale, a helper another lever rebinds) reaches the edited sampler."""
    from af3_faster.extra import cond_share_native as CN
    mod = _load_mod(tmp_path, "fake_dh_live", _SAMPLE_LIVE)
    state = {"traced": 0}
    edited = CN.make(mod, mod.sample, state)
    assert edited(None, None, 0, None) == {"atom_positions": 3}     # two steps of +SCALE, plus the default argument
    mod.SCALE = 100                                             # a run-time toggle of the module
    assert edited(None, None, 0, None) == {"atom_positions": 201}   # the steps at the new scale; the default keeps its import-time value
    mod._helper = lambda pos: pos + 1000                        # a later rebind of a helper the sampler calls
    assert edited(None, None, 0, None) == {"atom_positions": 2201}
    assert state["traced"] == 3 and edited._native and edited._stock is mod.sample and edited.__wrapped__ is mod.sample


def test_cond_share_steps_aside_for_a_sampler_it_cannot_rebuild(tmp_path, monkeypatch):
    """Wrapped, decorated, closure and foreign-module samplers: rebuilding them from text would drop code or names, so the lever is skipped."""
    import functools
    from af3_faster.extra import cond_share_native as CN
    from af3_faster.install import _skip_reason

    mod = _load_mod(tmp_path, "fake_dh_guard", _SAMPLE_LIVE)
    inner = mod.sample
    assert CN.edited_source(inner, module=mod)[1] is None

    @functools.wraps(inner)
    def wrapped(*a, **k):                                       # a fork (or another tool) around the sampler: getsource reads through it
        out = inner(*a, **k)
        out["polished"] = True
        return out

    assert CN.edited_source(wrapped) == (None, "wrapped")
    with pytest.raises(RuntimeError, match="wrapped"):
        CN.make(mod, wrapped, {"traced": 0})

    def outer(scale):
        def sample(denoising_step, batch, key, config):
            return scale
        return sample

    assert CN.edited_source(outer(3)) == (None, "closure")
    assert CN.edited_source(functools.partial(inner, None)) == (None, "not_a_function")

    other = _load_mod(tmp_path, "fake_dh_other", _SAMPLE_LIVE)
    assert CN.edited_source(other.sample, module=mod) == (None, "foreign_module")   # defined elsewhere, bound onto the module

    deco = _load_mod(tmp_path, "fake_dh_deco", _SAMPLE_LIVE.replace("def sample(", "def _same(f):\n    return f\n\n\n@_same\ndef sample(", 1))
    assert CN.edited_source(deco.sample, module=deco) == (None, "decorated")

    # through the installer: the wrapped sampler stays bound, and the skip reason names the cause
    mod.sample = wrapped
    _as_diffusion_head(monkeypatch, mod)
    monkeypatch.setattr(compat, "native_has_cond_share", lambda: False)
    assert CN.native_supported() == (False, "wrapped")
    assert _skip_reason("COND_SHARE") == "native_sample_unsupported:wrapped"
    assert mod.sample is wrapped


def test_cond_share_stays_supported_once_installed_and_wrapped_by_later_levers(tmp_path, monkeypatch):
    """After install, ``DH.sample`` is the lever's wrapper and later levers wrap it again: the question is still asked of the stock sampler."""
    from af3_faster.extra import cond_share_native as CN
    from af3_faster.levers import cond_share as CS
    mod = _load_mod(tmp_path, "fake_dh_inst", _SAMPLE_LIVE)
    _as_diffusion_head(monkeypatch, mod)
    stock = mod.sample
    CS._STATE.update(installed=False, traced=0, stock=None)
    try:
        assert CS.install() is True and CN.native_supported() == (True, None)
        inner = mod.sample

        def later_lever(*a, **k):                               # no functools.wraps: only the lever's state leads back to the stock sampler
            return inner(*a, **k)

        mod.sample = later_lever
        assert CN.native_supported() == (True, None)
        assert mod.sample(None, None, 0, None) == {"atom_positions": 3}
    finally:
        CS.uninstall()
    assert mod.sample is stock


def test_setup_builds_google_deepmind_alphafold3_only_where_it_should(monkeypatch, capsys):
    from af3_faster import setup_cmd
    calls = []

    def run(cmd, **kw):
        calls.append((cmd, kw.get("env") or {}))
        out = setup_cmd.DM_VERSION if "print(version('alphafold3'))" in cmd[-1] else ""
        return types.SimpleNamespace(returncode=0, stdout=out + "\n", stderr="")

    monkeypatch.setattr(setup_cmd.subprocess, "run", run)
    monkeypatch.setattr(setup_cmd, "_compiler", lambda: "/usr/bin/c++")
    monkeypatch.setattr(setup_cmd, "installed", lambda: ("", "3.1.21"))
    assert setup_cmd.main([]) == 1 and not calls                         # colabfold-jax here: refuses to overwrite it
    assert "--force" in capsys.readouterr().err
    monkeypatch.setattr(setup_cmd, "installed", lambda: ("", ""))
    monkeypatch.setattr(setup_cmd, "_compiler", lambda: "")
    assert setup_cmd.main([]) == 1 and not calls                         # no compiler: says so before building
    monkeypatch.setattr(setup_cmd, "_compiler", lambda: "/usr/bin/c++")
    assert setup_cmd.main([]) == 0
    pip = [c for c, _ in calls if c[1:4] == ["-m", "pip", "install"]]
    assert pip and pip[0][-1] == setup_cmd.DM_SOURCE and setup_cmd.DM_SOURCE.endswith("v3.0.4.tar.gz")
    assert [e for c, e in calls if c[1:4] == ["-m", "pip", "install"]][0]["SETUPTOOLS_SCM_PRETEND_VERSION_FOR_ALPHAFOLD3"] == "3.0.4"
    assert any("data_files.ensure()" in c[-1] for c, _ in calls)          # then the chemical component data
    calls.clear()
    monkeypatch.setattr(setup_cmd, "installed", lambda: ("3.0.4", ""))
    assert setup_cmd.main([]) == 0
    assert not any(c[1:4] == ["-m", "pip", "install"] for c, _ in calls)  # already there: only the data check
    assert setup_cmd.main(["--bogus"]) == 2


def test_extras_pin_each_alphafold3_build():
    import tomllib
    extras = tomllib.loads((PKG.parent / "pyproject.toml").read_text())["project"]["optional-dependencies"]
    assert "dm-haiku==0.0.16" in extras["alphafold3"] and not any("colabfold" in d for d in extras["alphafold3"])
    assert "alphafold3-colabfold==3.1.21" in extras["colabfold-jax"] and "dm-haiku==0.0.17" in extras["colabfold-jax"]
