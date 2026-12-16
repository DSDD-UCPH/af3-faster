"""MSA_ROWS: run the MSA module on the rows the alignment has, not on 1024 rows of which most are padding.

AlphaFold 3 pads the MSA features to 16384 rows and the model takes the first 1024 after a shuffle that puts the real rows first, so the
MSA module (four blocks per recycle) always works on [1024, tokens, 64]: outer product mean (a [tokens*32, 1024] x [1024, tokens*32]
product per block), pair-weighted averaging and the MSA transition. A single-sequence input, or one with a shallow alignment, pays for
1024 rows all the same (nsys, RTX 5090, 512 tokens, a 33-row alignment: the MSA-specific kernels are 0.26 s of a 4.4 s seed; cropped
to 64 rows the seed is 0.15 s shorter, 1.035x, with bit-identical output).

Every one of these steps treats the rows independently or sums over them with the row mask (outer product mean), and the attention's
key mask is the maximum of the mask over the rows; padded rows are zero in the sum and feed nothing else. Dropping them leaves the same
computation. The shuffle draws its random numbers per row, independently of how many rows follow (``_padding_consistent_rng``), so the
real rows keep the order they have in the padded program.

How: the lever crops the padded MSA features (``msa``, ``msa_mask``, ``deletion_matrix``) to a row bucket at the end of featurisation,
and the model's truncation takes ``min(1024, rows)``. Buckets (setting ``MSA_ROWS``, default ``64,512``; ``off`` keeps the padding):
the smallest one that holds the alignment's depth; deeper alignments keep the stock padding, so an input with a deep alignment runs
the program it ran before. Each (token bucket, row bucket) pair is its own compiled program, which is why there are only two buckets.
Not bit-identical in general: the products run over fewer (zero) rows and cuBLAS may serve the smaller shape with another kernel.

The crop is part of featurisation, so a process that featurises for this one has to apply it as well: fullFold's look-ahead
featurisation children do (``feat_child``; without it fullFold would find their features different and switch its pool off).

On the ColabFold tree the lever acts for AlphaFold 3, OpenFold3 and OpenBind 0 weights only (``model_gate``: the tree's other models build
their features in their own ways, which were not measured); for any other model the features are left as they are.
"""
from __future__ import annotations

from af3_faster.extra import config as xcfg
from af3_faster.extra import feat_child
from af3_faster.extra import model_gate

DEFAULT_BUCKETS = "64,512"
_STATE = {"installed": False, "stock": None, "cropped": {}, "kept": 0, "traced": {}}


def parse_buckets(spec: str):
    """``"16,64,256"`` -> ``(16, 64, 256)``; ``"off"`` / ``""`` -> ``()``. Raises ``ValueError`` on anything else."""
    text = (spec or "").strip().lower()
    if text in ("", "off", "none", "0"):
        return ()
    try:
        out = tuple(int(x) for x in text.split(",") if x.strip())
    except ValueError:
        raise ValueError(f"msa_rows: buckets {spec!r} are not whole numbers") from None
    if any(b < 1 for b in out) or list(out) != sorted(set(out)):
        raise ValueError(f"msa_rows: buckets {spec!r} must be positive and increasing")
    return out


def depth(mask) -> int:
    """Rows up to the last one that has an unmasked position (at least 1)."""
    import numpy as np
    mask = np.asarray(mask)
    rows = np.flatnonzero(mask.reshape(mask.shape[0], -1).any(axis=1))
    return int(rows[-1]) + 1 if rows.size else 1


def bucket_for(n: int, buckets, limit: int):
    """The row count to crop to, or ``None`` to keep the padding (deeper than the last bucket, or the bucket is not below the padded size)."""
    for b in buckets:
        if n <= b:
            return b if b < limit else None
    return None


def spec_of(buckets) -> str:
    """The setting text that parses back to ``buckets``."""
    return ",".join(str(b) for b in buckets) or "off"


def install(spec=None, *, features_only: bool = False) -> bool:
    """``spec`` / ``features_only``: a fullFold featurisation child applies the worker's buckets to the features and leaves the model
    alone (``feat_child``). In the worker both are left out: the buckets come from the settings and are exported to the children."""
    if _STATE["installed"]:
        return True
    import dataclasses

    from alphafold3.model import features

    buckets = parse_buckets(spec) if spec is not None else xcfg.resolve("MSA_ROWS", parse_buckets, DEFAULT_BUCKETS)
    stock_compute = features.MSA.__dict__["compute_features"]          # the classmethod object

    def compute_features(cls, *args, **kwargs):
        msa = stock_compute.__func__(cls, *args, **kwargs)
        if not features_only and not model_gate.allowed():             # a child applies what its worker exported: the worker asked
            _STATE["gated"] = _STATE.get("gated", 0) + 1
            return msa
        try:
            rows = int(msa.rows.shape[0])
            keep = bucket_for(depth(msa.mask), buckets, rows)
            if keep is None:
                _STATE["kept"] += 1
                return msa
            _STATE["cropped"][keep] = _STATE["cropped"].get(keep, 0) + 1
            return dataclasses.replace(msa, rows=msa.rows[:keep], mask=msa.mask[:keep], deletion_matrix=msa.deletion_matrix[:keep])
        except Exception as e:  # noqa: BLE001  (an unexpected feature layout: the padded features are what the model expects anyway)
            _STATE["error"] = type(e).__name__
            return msa

    featurization = stock_truncate = stock_keep = None
    if not features_only:
        import jax.numpy as jnp
        from alphafold3.model.network import featurization
        stock_truncate = featurization.truncate_msa_batch

        def truncate_msa_batch(msa, num_msa):
            take = min(int(num_msa), int(msa.rows.shape[0]))
            _STATE["traced"][take] = _STATE["traced"].get(take, 0) + 1
            return msa.index_msa_rows(jnp.arange(take))

        # ColabFold build: models that keep the query row draw ``num_msa - 1`` other rows; with fewer rows than that the draw would
        # reach the query again and place it twice. Asking for as many rows as there are gives the rows of the padded program.
        stock_keep = getattr(featurization, "subsample_msa_keep_query", None)
        if stock_keep is not None:
            def subsample_msa_keep_query(key, msa, num_msa):
                return stock_keep(key, msa, min(int(num_msa), int(msa.rows.shape[0])))
            featurization.subsample_msa_keep_query = subsample_msa_keep_query
        featurization.truncate_msa_batch = truncate_msa_batch

    _STATE["stock"] = (features, stock_compute, featurization, stock_truncate, stock_keep)
    features.MSA.compute_features = classmethod(compute_features)
    _STATE["buckets"] = buckets
    _STATE["installed"] = True
    if not features_only:
        def sync():                                                    # fullFold's featurisation children crop the same rows,
            if model_gate.allowed():                                   # while the model is one the lever serves
                feat_child.export("msa_rows", spec_of(buckets))
            else:
                feat_child.withdraw("msa_rows")

        model_gate.install()
        model_gate.on_change(sync)
        _STATE["sync"] = sync
        sync()
    return True


def uninstall() -> None:
    if not _STATE["installed"]:
        return
    features, stock_compute, featurization, stock_truncate, stock_keep = _STATE["stock"]
    features.MSA.compute_features = stock_compute
    if featurization is not None:
        featurization.truncate_msa_batch = stock_truncate
        if stock_keep is not None:
            featurization.subsample_msa_keep_query = stock_keep
        model_gate.off_change(_STATE.pop("sync", None))
        feat_child.withdraw("msa_rows")
    _STATE["installed"] = False


def report() -> dict:
    return {"installed": _STATE["installed"], "buckets": list(_STATE.get("buckets", ())), "cropped": dict(_STATE["cropped"]), "kept": _STATE["kept"],
            "traced_rows": dict(_STATE["traced"]), **({"gated": _STATE["gated"]} if _STATE.get("gated") else {}),
            **({"error": _STATE["error"]} if "error" in _STATE else {})}
