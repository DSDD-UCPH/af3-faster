"""Every data file the package holds is named by pyproject.toml's package-data, so that a wheel carries it (the tests otherwise run from the source tree)."""
import pathlib
import tomllib

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
PKG = ROOT / "af3_faster"


def _covered():
    cfg = tomllib.loads((ROOT / "pyproject.toml").read_text())["tool"]["setuptools"]["package-data"]
    dirs = [PKG] + [d for d in PKG.rglob("*") if d.is_dir() and d.name != "__pycache__"]
    hit = set()
    for pat in cfg["*"]:                                   # every directory is a (namespace) package of packages.find
        for d in dirs:
            hit.update(d.glob(pat))
    for package, pats in cfg.items():
        if package != "*":
            d = ROOT / package.replace(".", "/")
            assert d.is_dir(), package
            for pat in pats:
                hit.update(d.glob(pat))
    return hit


def test_package_data_names_every_data_file():
    if not (ROOT / "pyproject.toml").exists():
        pytest.skip("not a source tree")
    hit = _covered()
    files = [f for f in PKG.rglob("*") if f.is_file() and f.suffix not in (".py", ".pyc") and "__pycache__" not in f.parts]
    missing = sorted(str(f.relative_to(ROOT)) for f in files if f not in hit)
    assert not missing, missing


def test_the_checksum_lists_the_kernels_need_are_packaged():
    hit = {str(f.relative_to(PKG)) for f in _covered()}
    for rel in ("_core/kernels/SHA256SUMS", "_core/kernels/triattn_xla/SHA256SUMS", "_core/VENDORED.json", "gpu_profiles.json"):
        assert rel in hit, rel
    assert sum(r.endswith((".so", ".cubin")) for r in hit) >= 15


def test_no_package_file_is_hidden_by_gitignore():
    """A bare `build/` rule once kept trimul_xla/pkg/v1/build (the Hopper cubins) out of the repository."""
    import shutil
    import subprocess
    if not (ROOT / ".git").exists() or not shutil.which("git"):
        pytest.skip("not a git checkout")
    files = [str(f.relative_to(ROOT)) for f in PKG.rglob("*") if f.is_file() and f.suffix != ".pyc" and "__pycache__" not in f.parts]
    out = subprocess.run(["git", "check-ignore", "--stdin"], input="\n".join(files), capture_output=True, text=True, cwd=ROOT)
    assert out.returncode in (0, 1), out.stderr
    assert not out.stdout.split(), out.stdout
