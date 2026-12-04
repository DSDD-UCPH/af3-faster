"""Featurisation-side levers in fullFold's look-ahead featurisation processes.

fullFold featurises the upcoming seeds in CPU-only child processes (``fullFold/featpool.py``) and compares the first items bitwise
with what the GPU worker featurises itself; on a difference it switches the pool off and featurises in the worker, next to the JAX
dispatch thread. ``msa_rows`` and ``atom_rows`` change the features (fewer padded rows), so a child has to apply them too, and with
the row buckets the worker resolved: a child sees no GPU, hence no GPU profile.

fullFold calls every ``module:function`` named in ``FULLFOLD_FEAT_INIT`` once in each child. A lever that changes the features calls
``export(name, spec)`` when it installs in the worker: the spec goes into ``AF3_FASTER_FEAT_CHILD`` (JSON, lever -> bucket spec) and
``af3_faster.extra.feat_child:install`` into ``FULLFOLD_FEAT_INIT``. The children are spawned after that and inherit both; ``install``
below then applies each lever's feature side with that spec and nothing else (no model patches, no profile lookup). The pool's own
bitwise check covers a mismatch: it would switch the pool off, not change a result.
"""
from __future__ import annotations

import importlib
import json
import os

ENV = "AF3_FASTER_FEAT_CHILD"
HOOKS = "FULLFOLD_FEAT_INIT"
HOOK = "af3_faster.extra.feat_child:install"
LEVERS = ("msa_rows", "atom_rows")                  # the levers with a feature side; each has install(spec, features_only=True)


def exported(environ=None) -> dict:
    """``{lever: bucket spec}`` a child of this process would apply (empty when nothing is exported or the value is not ours)."""
    env = os.environ if environ is None else environ
    try:
        specs = json.loads(env.get(ENV) or "{}")
    except ValueError:
        return {}
    return {k: str(v) for k, v in specs.items() if k in LEVERS} if isinstance(specs, dict) else {}


def _hooks(env) -> list:
    return [s.strip() for s in (env.get(HOOKS) or "").split(",") if s.strip()]


def export(name: str, spec: str, environ=None) -> None:
    """Make fullFold's featurisation children apply lever ``name`` with bucket spec ``spec``."""
    env = os.environ if environ is None else environ
    specs = exported(env)
    specs[name] = str(spec)
    env[ENV] = json.dumps(specs, sort_keys=True)
    hooks = _hooks(env)
    if HOOK not in hooks:
        env[HOOKS] = ",".join(hooks + [HOOK])


def withdraw(name: str, environ=None) -> None:
    """Undo ``export(name, ...)``; the hook leaves ``FULLFOLD_FEAT_INIT`` with the last lever."""
    env = os.environ if environ is None else environ
    specs = exported(env)
    specs.pop(name, None)
    if specs:
        env[ENV] = json.dumps(specs, sort_keys=True)
        return
    env.pop(ENV, None)
    hooks = [h for h in _hooks(env) if h != HOOK]
    if hooks:
        env[HOOKS] = ",".join(hooks)
    else:
        env.pop(HOOKS, None)


def install() -> list:
    """In a featurisation child: apply the exported levers' feature side. Returns the levers applied."""
    done = []
    for name in LEVERS:                                # a fixed order, as in the worker
        spec = exported().get(name)
        if spec is not None and importlib.import_module(f"af3_faster.extra.{name}").install(spec, features_only=True):
            done.append(name)
    return done
