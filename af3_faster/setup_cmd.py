"""``af3-faster setup``: google-deepmind's AlphaFold 3 3.0.4 in this environment, ready to run.

google-deepmind does not publish AlphaFold 3 on PyPI (``alphafold3`` there is an unrelated package), and PyPI does not let a
package depend on a git URL. So ``pip install "af3-faster[alphafold3]"`` installs the exact versions AlphaFold 3 3.0.4 pins
(JAX, Haiku, tokamax, RDKit), and this command builds AlphaFold 3 itself from google-deepmind's v3.0.4 release (its C++ parts
need a compiler, about 10 minutes once), then makes the chemical component data it cannot start without.

    af3-faster setup            install google-deepmind AlphaFold 3 3.0.4 (nothing to do when it is there)
    af3-faster setup --force    also when another AlphaFold 3 (e.g. alphafold3-colabfold) is installed: replaces it

alphafold3-colabfold (OpenFold3 and the other ported models) comes from PyPI instead: ``pip install "af3-faster[colabfold-jax]"``.
Handwritten (not generated from the kit).
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
from importlib import metadata

from af3_faster import PREFIX

DM_VERSION = "3.0.4"
DM_SOURCE = f"https://github.com/google-deepmind/alphafold3/archive/refs/tags/v{DM_VERSION}.tar.gz"


def _version(dist: str) -> str:
    try:
        return metadata.version(dist)
    except metadata.PackageNotFoundError:
        return ""


def installed() -> tuple:
    """(google-deepmind version or "", version of a colabfold build or "")."""
    dm, cf = _version("alphafold3"), _version("alphafold3-colabfold")
    if dm and not dm.startswith("3."):                  # PyPI's unrelated ``alphafold3`` (0.0.x)
        dm = ""
    if dm and not dm.startswith("3.0."):                # the fork installed under google-deepmind's distribution name (3.1.x): not ours to replace
        dm, cf = "", cf or dm
    return dm, cf


def _compiler() -> str:
    for name in (os.environ.get("CXX") or "", "c++", "g++", "clang++"):
        if name and shutil.which(name):
            return shutil.which(name)
    return ""


def main(argv: list | None = None) -> int:
    argv = list(argv or [])
    if any(a in ("-h", "--help") for a in argv):
        print(__doc__.strip())
        return 0
    force = "--force" in argv
    unknown = [a for a in argv if a != "--force"]
    if unknown:
        print(f"{PREFIX} setup: unknown argument(s) {' '.join(unknown)} (see af3-faster setup --help)", file=sys.stderr)
        return 2
    dm, cf = installed()
    if dm == DM_VERSION and not force:
        print(f"{PREFIX} setup: google-deepmind AlphaFold 3 {dm} is installed", flush=True)
    else:
        if cf and not force:
            print(f"{PREFIX} setup: alphafold3-colabfold {cf} is installed here; google-deepmind AlphaFold 3 would replace it (both are the "
                  f"`alphafold3` package). Use another environment, or `af3-faster setup --force` to replace it.", file=sys.stderr)
            return 1
        if not _compiler():
            print(f"{PREFIX} setup: no C++ compiler found (c++, g++ or clang++); AlphaFold 3's C++ extensions need one "
                  f"(Debian/Ubuntu: apt install build-essential; conda: conda install -c conda-forge cxx-compiler)", file=sys.stderr)
            return 1
        if cf:
            subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "alphafold3-colabfold"], check=False)
        print(f"{PREFIX} setup: building google-deepmind AlphaFold 3 {DM_VERSION} from {DM_SOURCE} (about 10 minutes, once)", flush=True)
        env = dict(os.environ, SETUPTOOLS_SCM_PRETEND_VERSION_FOR_ALPHAFOLD3=DM_VERSION)   # a release tarball has no git metadata
        done = subprocess.run([sys.executable, "-m", "pip", "install", DM_SOURCE], env=env)
        if done.returncode != 0:
            print(f"{PREFIX} setup: pip could not build AlphaFold 3 {DM_VERSION} (exit {done.returncode}); see its output above", file=sys.stderr)
            return done.returncode
        check = subprocess.run([sys.executable, "-c", "from importlib.metadata import version; print(version('alphafold3'))"],
                               capture_output=True, text=True)
        got = check.stdout.strip()
        if got != DM_VERSION:
            print(f"{PREFIX} setup: AlphaFold 3 reports version {got or '?'} after the build, expected {DM_VERSION}", file=sys.stderr)
            return 1
    print(f"{PREFIX} setup: chemical component data", flush=True)
    data = subprocess.run([sys.executable, "-c", "from af3_faster import data_files; data_files.ensure()"])
    if data.returncode != 0:
        return data.returncode
    print(f"{PREFIX} setup: done. Next: af3-faster doctor", flush=True)
    return 0
