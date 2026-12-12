"""Layer arguments of newer alphafold3-colabfold releases, for af3-faster's replacement layers.

From alphafold3-colabfold 3.1.15 the pairformer passes ``residual=act`` to TriangleMultiplication and TransitionBlock
(3.1.16: GridSelfAttention too) and expects ``act + update`` back, so that its own fused kernels can add the residual.
With its PAD_KEEP option it also passes ``keep_mask``; 3.1.12 and 3.1.13 alone passed ``precompute_pair_logits`` / ``pair_logits`` to
the diffusion transformer. The replacement layers (the kit's FlashPairformer, TRIMUL_CD, TTR and HOIST_LOGITS classes and
the extra levers' classes) take the arguments of the release they were written for. ``wrap_installed`` wraps every
replacement currently bound in AlphaFold 3's network modules:

* ``residual`` is added to the replacement's output (what the build's own layer returns);
* ``keep_mask`` is ignored while the build's PAD_KEEP is off (the build then ignores it too);
* any other argument that the stack of replacements does not take sends that call to the stock layer itself, counted in
  FALLBACK, named once on stderr and summed up in a ``FORK_ARGS served_by_replaced_layer=`` line at exit, so a newer build
  still runs, at its own speed for that layer.

Builds that pass none of these (google-deepmind 3.0.x, colabfold 3.1.7-3.1.11 and 3.1.14) call the replacement exactly as before.
Handwritten (not generated from the kit), so the kit files stay unpatched.
"""
from __future__ import annotations

import inspect
import os
import sys

from af3_faster import PREFIX

# where af3-faster rebinds layers (modules: pairformer; diffusion_transformer: the diffusion and atom transformers; ...)
NETWORK = ("modules", "diffusion_transformer", "atom_cross_attention", "diffusion_head", "template_modules", "featurization")
FALLBACK: dict = {}
_EXIT_LINE: list = []            # the exit line is registered once


def _pad_keep() -> bool:
    try:
        import alphafold3.model.network.modules as modules
    except ImportError:
        return False
    return bool(getattr(modules, "PAD_KEEP", False))


_PKG = os.path.dirname(os.path.abspath(__file__)) + os.sep


_HAIKU = os.sep + "haiku" + os.sep


def _code_file(fn) -> str:
    return getattr(getattr(fn, "__code__", None), "co_filename", "") or ""


def _own_call(cls):
    """The ``__call__`` written in the class body: beneath this module's wrapper and beneath Haiku's method wrapper, and no further.
    (A lever's ``__call__`` under ``functools.wraps(Stock.__call__)`` carries ``__wrapped__`` too; following that one would end in the
    stock layer's function and take the lever's class for a stock class.)"""
    call = cls.__dict__.get("__call__")
    for _ in range(8):
        beneath = getattr(call, "__wrapped__", None)
        if beneath is None or not (getattr(call, "_af3_faster_fork_args", False) or _HAIKU in _code_file(call)):
            break
        call = beneath
    return call


def _ours(cls) -> bool:
    """A class whose ``__call__`` is written in this package (wrapped by this module or not). Not keyed on ``__module__``: some levers
    give their class AlphaFold 3's module name so that Haiku names its parameters as the checkpoint does."""
    if not isinstance(cls, type):
        return False
    call = _own_call(cls)
    return os.path.abspath(_code_file(call)).startswith(_PKG) or (call is None and (cls.__module__ or "").startswith("af3_faster"))


def _accepts(fn):
    """(parameter names, takes **kwargs) of a function as it is written. Read from its code, not from ``inspect.signature``: that follows
    ``functools.wraps`` and ``__signature__`` to the stock layer's parameters, which a lever's ``(*args, **kwargs)`` only passes on."""
    code = getattr(fn, "__code__", None)
    if code is None:
        params = inspect.signature(fn, follow_wrapped=False).parameters
        return set(params), any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())
    return set(code.co_varnames[:code.co_argcount + code.co_kwonlyargcount]), bool(code.co_flags & inspect.CO_VARKEYWORDS)


def _at_exit() -> None:
    try:
        print(f"{PREFIX} FORK_ARGS served_by_replaced_layer=" + ",".join(f"{k}={n}" for k, n in report().items()), flush=True)
    except Exception:  # noqa: BLE001  (a report line must never fail the run)
        pass


def wrap(cls):
    """Wrap ``cls.__call__`` (a replacement of a stock layer) for the arguments newer builds pass. Idempotent.

    The replacements of one layer stack up (dit_flat over dit_cond_merge over HOIST_LOGITS over the stock class), and a class that takes
    ``**kwargs`` hands them to the one beneath it. So the first replacement in the stack that names its arguments decides: a call with
    an argument it does not name goes to the stock layer itself (the first class of AlphaFold 3 beneath the stack). ``residual`` and
    ``keep_mask`` are passed to a replacement only when it names them; a ``**kwargs`` alone does not say what the classes beneath it
    do with them."""
    inner = cls.__dict__.get("__call__")
    if inner is None or getattr(inner, "_af3_faster_fork_args", False):
        return cls
    chain, root = [], cls
    while _ours(root):
        chain.append(root)
        root = root.__mro__[1]
    accepts = [_accepts(_own_call(c)) for c in chain if "__call__" in c.__dict__]
    known = accepts[0][0]
    own_residual, own_keep = "residual" in known, "keep_mask" in known
    gate = next((names for names, any_kw in accepts if not any_kw), None)   # None: every class hands **kwargs on, down to the stock layer

    def __call__(self, *args, residual=None, keep_mask=None, **kw):
        unknown = sorted(k for k in kw if k not in gate) if gate is not None else ()
        if unknown or (keep_mask is not None and not own_keep and _pad_keep()):
            why = ",".join(unknown) or "keep_mask"
            key = (cls.__name__, why)
            if key not in FALLBACK:
                print(f"{PREFIX} FORK_ARGS {cls.__name__}: {why} -> the replaced layer serves these calls", file=sys.stderr, flush=True)
                if not _EXIT_LINE:
                    import atexit
                    atexit.register(_at_exit)
                    _EXIT_LINE.append(True)
            FALLBACK[key] = FALLBACK.get(key, 0) + 1
            extra = dict(kw)
            if residual is not None:
                extra["residual"] = residual
            if keep_mask is not None:
                extra["keep_mask"] = keep_mask
            return root.__call__(self, *args, **extra)
        if own_residual and residual is not None:
            kw["residual"] = residual
        if own_keep and keep_mask is not None:
            kw["keep_mask"] = keep_mask
        out = inner(self, *args, **kw)
        return out if residual is None or own_residual else residual + out

    __call__._af3_faster_fork_args = True
    __call__.__wrapped__ = inner
    __call__.__doc__ = inner.__doc__
    cls.__call__ = __call__
    return cls


def wrap_installed(*module_objects) -> list:
    """Wrap every af3-faster class bound in AlphaFold 3's network modules (NETWORK) and the af3-faster classes beneath it, when the
    chain ends in a stock layer (a class of AlphaFold 3 that has its own ``__call__``). Returns their names."""
    if not module_objects:
        import importlib
        module_objects = []
        for name in NETWORK:
            try:
                module_objects.append(importlib.import_module(f"alphafold3.model.network.{name}"))
            except ImportError:
                continue
    done, seen = [], set()
    for mod in module_objects:
        for attr in sorted(vars(mod)):
            cls = getattr(mod, attr)
            if not _ours(cls):
                continue
            chain = []
            while _ours(cls):
                chain.append(cls)
                cls = cls.__mro__[1]
            if not isinstance(cls, type) or "__call__" not in vars(cls) or _ours(cls) or not (cls.__module__ or "").startswith("alphafold3"):
                continue                                   # not a replacement of a stock layer
            for c in chain:
                if id(c) not in seen:                      # by identity: stacked levers give their classes the stock class's name
                    seen.add(id(c))
                    wrap(c)
                    done.append(c.__name__)
    return done


def report() -> dict:
    return {f"{c}:{w}": n for (c, w), n in sorted(FALLBACK.items())}
