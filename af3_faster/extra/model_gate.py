"""Which model this process runs, for levers that act before the model is traced.

A lever of the model code reads ``global_config.model`` when a module is traced. The levers that act during featurisation
(``msa_rows``, ``atom_rows``) have no module to ask: the features are built before the first trace, and on the ColabFold tree
(3.1.7) one install serves about a dozen model families, several of which build their features differently (structural tokens that
compute the atom features a second time with another token count, native adapters that read the flat atom list, self-alignments
with one row). Those levers are measured with AlphaFold 3, OpenFold3 and OpenBind 0 (OpenFold3 v0.5.0) weights only.

The ColabFold tree names the model when the model configuration is made: ``model_registry.ModelSpec.configure`` writes
``config.global_config.model``. This module wraps that method and remembers the name, and tells its listeners. fullFold and
``run_alphafold.py`` configure the model before they featurise anything.

  google-deepmind tree (no registry)       ``allowed()`` is always True: one model
  ColabFold tree, model not announced      False: nobody has said which model the features are for
  ColabFold tree, ``alphafold3`` / ``openfold3`` / ``openbind0``   True
  ColabFold tree, any other model          False
``AF3_FASTER_FEATURE_MODELS`` (comma list, or ``all``) replaces the list of allowed models, for trying a lever on another model.
"""
from __future__ import annotations

from af3_faster.extra import config as xcfg

VALIDATED = ("alphafold3", "openfold3", "openbind0")
_STATE = {"hooked": False, "registry": None, "stock": None, "model": None, "listeners": [], "announced": 0}


def _registry():
    """The ColabFold tree's ``model_registry`` module, or ``False`` on a tree without one. Looked up once."""
    if _STATE["registry"] is None:
        try:
            from alphafold3.model import model_registry
            _STATE["registry"] = model_registry if hasattr(model_registry, "ModelSpec") else False
        except Exception:  # noqa: BLE001
            _STATE["registry"] = False
    return _STATE["registry"]


def allowed_models():
    raw = (xcfg.get("FEATURE_MODELS", "") or "").strip().lower()
    if not raw:
        return VALIDATED
    return ("*",) if raw == "all" else tuple(x.strip() for x in raw.split(",") if x.strip())


def model():
    """The model announced for this process (``None`` before any, and always on a tree without a registry)."""
    return _STATE["model"]


def allowed() -> bool:
    if not _registry():
        return True
    names = allowed_models()
    return _STATE["model"] is not None and ("*" in names or _STATE["model"] in names)


def announce(name) -> None:
    """Record the model the process runs and tell the listeners. Called by the registry hook; a caller that builds its model
    configuration without the registry can call it itself."""
    _STATE["model"] = None if name is None else str(name)
    _STATE["announced"] += 1
    for fn in list(_STATE["listeners"]):
        fn()


def on_change(fn) -> None:
    """Call ``fn()`` whenever the announced model changes (and never before one is announced)."""
    if fn not in _STATE["listeners"]:
        _STATE["listeners"].append(fn)


def off_change(fn) -> None:
    if fn in _STATE["listeners"]:
        _STATE["listeners"].remove(fn)


def install() -> bool:
    """Wrap ``ModelSpec.configure`` of the ColabFold tree (idempotent). False on a tree without a registry: nothing to wrap."""
    reg = _registry()
    if not reg:
        return False
    if _STATE["hooked"]:
        return True
    stock = reg.ModelSpec.configure

    def configure(self, config):
        out = stock(self, config)
        announce(getattr(self, "name", None))
        return out

    configure._af3_faster_model_gate = True
    _STATE["stock"] = stock
    reg.ModelSpec.configure = configure
    _STATE["hooked"] = True
    return True


def uninstall() -> None:
    if _STATE["hooked"]:
        reg = _registry()
        if getattr(reg.ModelSpec.configure, "_af3_faster_model_gate", False):
            reg.ModelSpec.configure = _STATE["stock"]
        _STATE["hooked"] = False
    _STATE.update(model=None, listeners=[], announced=0)


def report() -> dict:
    return {"registry": bool(_registry()), "model": _STATE["model"], "allowed": allowed()}
