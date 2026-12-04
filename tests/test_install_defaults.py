"""What a plain `pip install` has to get right by itself: per-card process settings, the runner script, the doctor's verdict."""
import os

import pytest

from af3_faster import __main__ as cli
from af3_faster import card, doctor, profiles, runners


@pytest.mark.parametrize("gpu,fraction,flag", [
    (card.Card(12.0, False), "0.90", False), (card.Card(8.6, False), "0.90", False), (card.Card(9.0, False), "0.90", False),
    (card.Card(10.0, False), "0.90", False), (card.Card(12.1, True), "0.75", False),       # GB10: the host shares the memory
    (card.Card(7.5, False), "0.90", True), (None, "0.90", False)])
def test_process_settings_per_card(gpu, fraction, flag):
    env = {}
    card.apply_env(gpu, "--x", env)
    assert env["XLA_CLIENT_MEM_FRACTION"] == fraction and env["XLA_FLAGS"].startswith("--x") and (card.XLA_7X in env["XLA_FLAGS"]) == flag


def test_the_callers_memory_share_stays():
    env = {"XLA_PYTHON_CLIENT_MEM_FRACTION": "0.5", "XLA_FLAGS": "--mine"}
    card.apply_env(card.Card(12.1, True), "--x", env)
    assert env == {"XLA_PYTHON_CLIENT_MEM_FRACTION": "0.5", "XLA_FLAGS": "--mine"}         # jaxlib refuses both variables at once


def test_bundled_runner_for_every_validated_build():
    for build in profiles.load({})["validated_builds"]:
        assert os.path.isfile(runners.path(build)), build
    assert runners.path("alphafold3==9.9") == ""


def test_help_needs_no_alphafold3(capsys):
    cli.main(["--help"])
    assert "af3-faster doctor" in capsys.readouterr().out


def test_every_supported_card_has_its_entry():
    """A100, RTX 30 / 40 / 50 and their workstation cards, H100 / GH200, B200, GB10."""
    assert {"8.0", "8.6", "8.9", "9.0", "10.0", "12.0", "12.1"} <= set(profiles.load({})["compute_capability"])


def test_doctor_verdict(monkeypatch):
    monkeypatch.setattr(profiles, "alphafold3_build", lambda: "alphafold3==3.0.4")
    assert doctor.verdict(True, "x", "/r.py", "12.0", {"ok": True}) == ([], [])
    assert "PyPI" not in str(doctor.verdict(False, "alphafold3_missing", "missing:x", "12.0", {"ok": True}))
    assert len(doctor.verdict(False, "alphafold3_missing", "missing:x", "12.0", {"ok": True})[0]) == 1
    assert len(doctor.verdict(True, "x", "/r.py", "none", {})[0]) == 1
    problems, notes = doctor.verdict(True, "x", "/r.py", "7.5", {"ok": False})             # a Turing card runs AlphaFold 3 itself
    assert problems == [] and "without the fast kernels" in notes[0]
