"""ATOM_ROWS: size the flat atom list to the atoms the input has, not to 24 per token.

The atom transformers of the diffusion sampler (3 + 3 blocks per denoising step) and the trunk's atom encoder work on a flat list of
atoms cut into subsets of 32. AlphaFold 3 pads that list to 24 atoms per token of the bucket (``average_num_atoms_per_token``), which
is right for nucleic acids. A protein has about 8 heavy atoms per residue, so two thirds of the list is padding: at 512 tokens 12288
slots for some 4100 atoms. The attention kernel skips subsets without an atom, but every other atom kernel (adaptive LayerNorms,
projections, SwiGLU, gathers, residual additions) runs over all the slots (nsys, RTX 5090, 512 tokens: the atom blocks are 0.46 s of a
4.4 s seed).

Only ``features.AtomCrossAtt.compute_features`` reads the padded atom count: it lays the atoms out flat, cuts the list into subsets and
builds the gather indices between the flat list and the per-token layout. The key window of a subset is shifted to end at the last real
atom, so no window reaches into the padding, and everything computed for a padded slot is masked before it meets a real atom. A shorter
list therefore runs the same computation on the real atoms; the subsets that fall away held nothing.

How: the lever passes ``compute_features`` a smaller padded atom count, the smallest bucket that holds the input's atoms. Buckets are
atoms per token of the token bucket (setting ``ATOM_ROWS``, default ``9,12,18``; the stock 24 remains the last resort; ``off`` keeps the
stock list). Each (token bucket, atom bucket) pair is its own compiled program. Not bit-identical in general: the per-atom products run
on fewer rows and may be served by another GEMM kernel.

The list is sized during featurisation, so a process that featurises for this one has to apply the lever as well: fullFold's
look-ahead featurisation children do (``feat_child``; without it fullFold would find their features different and switch its pool off).

On the ColabFold tree the lever acts for AlphaFold 3, OpenFold3 and OpenBind 0 weights only (``model_gate``: the tree's other models build
their features in their own ways, which were not measured); for any other model the features are left as they are.
"""
from __future__ import annotations

from af3_faster.extra import config as xcfg
from af3_faster.extra import feat_child
from af3_faster.extra import model_gate

DEFAULT_BUCKETS = "9,12,18"
_STATE = {"installed": False, "stock": None, "cropped": {}, "kept": 0}


def parse_buckets(spec: str):
    """``"9,12,18"`` -> ``(9.0, 12.0, 18.0)`` atoms per token; ``"off"`` / ``""`` -> ``()``. Raises ``ValueError`` on anything else."""
    text = (spec or "").strip().lower()
    if text in ("", "off", "none", "0"):
        return ()
    try:
        out = tuple(float(x) for x in text.split(",") if x.strip())
    except ValueError:
        raise ValueError(f"atom_rows: buckets {spec!r} are not numbers") from None
    if any(b <= 0 for b in out) or list(out) != sorted(set(out)):
        raise ValueError(f"atom_rows: buckets {spec!r} must be positive and increasing")
    return out


def bucket_for(real_atoms: int, tokens: int, padded_atoms: int, subset: int, keys: int, buckets):
    """The padded atom count to use (a multiple of ``subset``, at least one key window, below ``padded_atoms``), or ``None`` to keep it."""
    for per_token in buckets:
        n = -(-int(round(tokens * per_token)) // subset) * subset
        n = max(n, -(-keys // subset) * subset)
        if n >= padded_atoms:
            return None
        if real_atoms <= n:
            return n
    return None


def spec_of(buckets) -> str:
    """The setting text that parses back to ``buckets``."""
    return ",".join(repr(float(b)) for b in buckets) or "off"


def install(spec=None, *, features_only: bool = False) -> bool:
    """``spec`` / ``features_only``: a fullFold featurisation child applies the worker's buckets (``feat_child``). In the worker both
    are left out: the buckets come from the settings and are exported to the children."""
    if _STATE["installed"]:
        return True
    import dataclasses
    import inspect

    import numpy as np
    from alphafold3.model import features

    buckets = parse_buckets(spec) if spec is not None else xcfg.resolve("ATOM_ROWS", parse_buckets, DEFAULT_BUCKETS)
    stock = features.AtomCrossAtt.__dict__["compute_features"]          # the classmethod object
    sig = inspect.signature(stock.__func__)

    def compute_features(cls, *args, **kwargs):
        if not features_only and not model_gate.allowed():             # a child applies what its worker exported: the worker asked
            _STATE["gated"] = _STATE.get("gated", 0) + 1
            return stock.__func__(cls, *args, **kwargs)
        try:
            bound = sig.bind(cls, *args, **kwargs)
            shapes = bound.arguments["padding_shapes"]
            layout = bound.arguments["all_token_atoms_layout"]
            real = int(np.asarray(layout.atom_name).astype(bool).sum())
            keep = bucket_for(real, int(shapes.num_tokens), int(shapes.num_atoms), int(bound.arguments["queries_subset_size"]),
                              int(bound.arguments["keys_subset_size"]), buckets)
        except Exception as e:  # noqa: BLE001  (an unexpected signature or layout: the stock list is always valid)
            _STATE["error"] = type(e).__name__
            return stock.__func__(cls, *args, **kwargs)
        if keep is None:
            _STATE["kept"] += 1
            return stock.__func__(cls, *args, **kwargs)
        _STATE["cropped"][keep] = _STATE["cropped"].get(keep, 0) + 1
        bound.arguments["padding_shapes"] = dataclasses.replace(shapes, num_atoms=keep)
        return stock.__func__(*bound.args, **bound.kwargs)

    _STATE["stock"] = (features, stock)
    features.AtomCrossAtt.compute_features = classmethod(compute_features)
    _STATE["buckets"] = buckets
    _STATE["exported"] = not features_only
    _STATE["installed"] = True
    if not features_only:
        def sync():                                                    # fullFold's featurisation children size the list the same,
            if model_gate.allowed():                                   # while the model is one the lever serves
                feat_child.export("atom_rows", spec_of(buckets))
            else:
                feat_child.withdraw("atom_rows")

        model_gate.install()
        model_gate.on_change(sync)
        _STATE["sync"] = sync
        sync()
    return True


def uninstall() -> None:
    if not _STATE["installed"]:
        return
    features, stock = _STATE["stock"]
    features.AtomCrossAtt.compute_features = stock
    if _STATE.get("exported"):
        model_gate.off_change(_STATE.pop("sync", None))
        feat_child.withdraw("atom_rows")
    _STATE["installed"] = False


def report() -> dict:
    return {"installed": _STATE["installed"], "buckets": list(_STATE.get("buckets", ())), "cropped": dict(_STATE["cropped"]), "kept": _STATE["kept"],
            **({"gated": _STATE["gated"]} if _STATE.get("gated") else {}), **({"error": _STATE["error"]} if "error" in _STATE else {})}
