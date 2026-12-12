"""The data files AlphaFold 3 cannot start without, made on the first run.

The ``alphafold3-colabfold`` wheel ships neither the PDB's chemical component dictionary nor the tables ``build_data`` makes from it; an
AlphaFold 3 built from source has the dictionary but not the tables until ``build_data`` ran. Nothing happens where both are there.
"""
from __future__ import annotations

import gzip
import importlib.util
import os
import pathlib
import shutil
import site
import subprocess
import sys
import tempfile
import urllib.request

from af3_faster import PREFIX

SOURCES = {                       # components.cif last: it is the file AlphaFold 3 looks for
    "mmcif_ddl.dic": "https://mmcif.wwpdb.org/dictionaries/ascii/mmcif_ddl.dic.gz",
    "mmcif_ma.dic": "https://mmcif.wwpdb.org/dictionaries/ascii/mmcif_ma.dic.gz",
    "mmcif_pdbx.dic": "https://mmcif.wwpdb.org/dictionaries/ascii/mmcif_pdbx_v50.dic.gz",
    "components.cif": "https://files.wwpdb.org/pub/pdb/data/monomers/components.cif.gz",
}


def _package() -> pathlib.Path | None:
    spec = importlib.util.find_spec("alphafold3")
    return pathlib.Path(next(iter(spec.submodule_search_locations))) if spec and spec.submodule_search_locations else None


def missing() -> tuple:
    """(the dictionary is missing, the tables are missing) for the installed AlphaFold 3."""
    pkg = _package()
    if pkg is None:
        return False, False
    dictionary = os.environ.get("LIBCIFPP_DATA_DIR") or any((pathlib.Path(p) / "share/libcifpp/components.cif").exists() for p in site.getsitepackages())
    made = pkg / "constants" / "converters"
    tables = any(made.glob("ccd.*")) and any(p.suffix != ".py" for p in made.glob("chemical_component_sets.*"))
    return not dictionary, not tables


def _download(target: pathlib.Path) -> None:
    target.mkdir(parents=True, exist_ok=True)
    for name, url in SOURCES.items():
        with tempfile.NamedTemporaryFile(dir=target, delete=False) as out:
            try:
                with urllib.request.urlopen(url, timeout=120) as response, gzip.GzipFile(fileobj=response) as data:
                    shutil.copyfileobj(data, out, 1 << 20)
            except BaseException:
                os.unlink(out.name)
                raise
        os.chmod(out.name, 0o644)
        os.replace(out.name, target / name)                  # complete or not there


def ensure() -> None:
    no_dictionary, no_tables = missing()
    if no_dictionary:
        target = pathlib.Path(site.getsitepackages()[0]) / "share" / "libcifpp"
        print(f"{PREFIX} first run: downloading the PDB's chemical component dictionary (121 MB, 530 MB on disk) to {target}", flush=True)
        _download(target)
    if no_tables:
        print(f"{PREFIX} first run: building AlphaFold 3's chemical component tables (a few minutes, once)", flush=True)
        subprocess.run([sys.executable, "-c", "from alphafold3.build_data import build_data; build_data()"], check=True, stdout=subprocess.DEVNULL)


def accept_unpacked_weights() -> None:
    """alphafold3-colabfold looks for ``*.bin.zst`` before it loads anything; its loader reads an unpacked ``*.bin`` as well."""
    from alphafold3.model import weights
    stock = weights.ensure_weights

    def ensure_weights(model_name, model_dir=None, **kw):
        if model_dir and str(model_name) == "alphafold3" and any(pathlib.Path(os.path.expanduser(str(model_dir))).glob("*.bin")):
            return os.path.expanduser(str(model_dir))
        return stock(model_name, model_dir, **kw)

    weights.ensure_weights = ensure_weights


def cache_flag(argv) -> list:
    """``--cache_dir`` for alphafold3-colabfold unless the caller gave one. Its default folder is shared by every install on the machine,
    and a tokamax tuning result written there by another tokamax release stops the run."""
    if any(t.startswith("--cache_dir") for t in argv):
        return []
    from importlib import metadata

    def version(dist):
        try:
            return metadata.version(dist)
        except metadata.PackageNotFoundError:           # e.g. a checkout of the fork installed under another distribution name
            if dist == "alphafold3-colabfold":
                from af3_faster import compat
                return compat.native_version() or "unknown"
            return "unknown"

    versions = "-".join(version(p) for p in ("alphafold3-colabfold", "jax", "tokamax"))
    root = os.environ.get("XDG_CACHE_HOME") or os.path.expanduser("~/.cache")
    return [f"--cache_dir={os.path.join(root, 'af3-faster', versions)}"]


def preinit_tokamax() -> None:
    """tokamax 0.0.12 (what AlphaFold 3 pins) creates a JAX user context inside the first trace of the model. The context is part of the jit
    cache key, so the second seed compiles the whole model again (DeepMind 3.0.4, RTX 5090: 30 s instead of 2.5 s). Create it first."""
    try:
        from tokamax._src.ops import op
        op.get_autotuning_cache_overlay_state()
    except Exception:  # noqa: BLE001  (another tokamax release: nothing to do)
        pass
