"""TRIATTN_ROWS: the kit's pre-compiled CUDA triangle-attention row where the provider's tables leave it out for this card.

The kit ships ``triattn_xla`` (pre-compiled triangle-attention kernels, see ``af3_faster/_core/kernels/triattn_xla``). The provider's table
(``PALLAS_CELLS.json``) names that package's row ahead of the Pallas kernel only for a (compute capability, head dim) cell whose bridge entry lists a
row as ``ahead_of_pallas``, and only on a capability that owns measured cells for the attention family (a capability that inherits another's cells never
gets a prebuilt row: those are per-arch binaries). These capabilities are left out:

  * compute capability 8.0 (A100): the bridge cell was measured with the Triton cubins (``k2b_aot``), which are not ahead of the Pallas core, while the
    package's own CUDA row ``cuda_80`` is 1.8-2.3x faster per call at 512-2048 tokens (A100-SXM4-40GB). Per seed (AlphaFold 3 weights): 1.035x at 512,
    1.10x at 1024, 1.24x at 2048 tokens.
  * compute capability 12.0 (RTX 5090): the kit has no tables for it; the package has no binary for it. ``bin/cuda/sm_120_2x128`` is af3-faster's build of the
    kit's ``cuda_80`` kernel for this card (``tools/build_triattn_variant.py``; see that directory's README): two independent CTAs of 2 pair rows x 128 queries
    per SM, row sums by arithmetic, the pair bias streamed as bf16, the ring refill issued inside the second phase. Loaded by the package's own row (``_sm80.py``,
    patched to pick the library by the device's capability). Per call 1.07-1.17x over the row-shared Pallas core at 384-2048 tokens; per seed 1.02x at 768,
    1.033x at 1024, 1.052x at 2048 tokens. 12.1 (NVIDIA GB10) keeps ``bin/cuda/sm_120``, the kit's sources compiled for compute_120 with a 2 x 64 geometry.
  * compute capability 8.6 / 8.9: the kit's tables list ``k2b_aot`` only. ``bin/cuda/sm_80_2x128`` is the same build as sm_80 code without the refill change
    (it gains nothing there), from 400 tokens: per seed 1.03-1.11x at 512-1280 tokens on the RTX 4090 and the RTX 3090 Ti, 1.006-1.03x on the RTX 4070 SUPER.
    The kit's own sm_80 library is slower than the Pallas row below 1280-1408 tokens on these cards.
  * compute capability 10.0 (B200): two rows, both af3-faster builds in ``bin/cuda/sm_100``. ``cuda_sm90a`` first (the kit's sm_90a kernel with the TMA ring; it uses
    no wgmma, so the same sources compile for compute_100) and ``cuda_80`` behind it (the kit's sm_80 sources compiled for compute_100).

The data is in ``gpu_profiles.json`` (``compute_capability.<cc>.triattn_xla``); this lever sets it in the provider's tables in memory at install time
(the generated kit tables stay as they are) and undoes it on ``uninstall``:

  ``by_cc``         a row table for the package's CELLS.json (where it has none for this capability, or, with ``by_cc_replace``, in place of the
                    kit's own: 8.6 / 8.9 list ``k2b_aot`` only)
  ``cells_from``    the capability whose measured attention cells (family ``tri_h4_d32``, forward) are copied to this one, so the provider's
                    "measured cell" condition holds and the row order stays what it was; the numbers in the copy are the source's
  ``cells_own_row_to`` copied cells with a size bucket (``N<=<bound>``) up to this serve the row the source cell ranks first; the CUDA row is refused
                    there by the cell (10.0: 200. Up to 200 tokens the source cells' first row, tokamax's Triton attention, is 4-10 % faster per
                    seed on the B200 than the CUDA row and than the row a refusal of the CUDA row would fall to)
  ``cells_drop_rows`` rows left out of the copied cells wherever they are not the row a cell serves first (10.0: the ``tokamax@...`` rows. As a later
                    candidate of a cell the provider calls tokamax without the row's implementation setting; tokamax 0.0.13 then picks its own
                    Blackwell kernel, which fails to trace on jax 0.10 with a TypeError, so a size the CUDA row refuses would end the run)
  ``bridge_ahead``  the rows the bridge cell lists as ahead of the Pallas core

An entry with ``"default": false`` is opt-in (``AF3_FASTER_TRIATTN_ROWS=1``); no entry is at present. Steps aside by name (``False``) on a card without an entry.
"""
from __future__ import annotations

import copy

from af3_faster import profiles
from af3_faster.extra import config as xcfg

_STATE = {"installed": False, "cc": None, "added_cells": [], "added_bridge": [], "bridge_prev": {}, "rows_prev": {}, "by_cc_added": False, "by_cc_prev": None, "evidence": ""}
FAMILY = "tri_h4_d32"
BRIDGE_SUFFIX = "bf16|D32|H4"
OWN_ROW_WHY = "row_error: on compute capability %s the cell's own first row (%s) measured ahead of the CUDA row at this size (gpu_profiles.json, cells_own_row_to)"


def apply(cc: str, ent: dict) -> dict:
    """Set one entry in the provider's tables (idempotent); returns the report."""
    from af3_faster._core.kernels import pallas as P
    from af3_faster._core.kernels import triattn_xla as TX
    if _STATE["installed"]:
        return report()
    by_cc = TX.cells().setdefault("by_cc", {})
    if ent.get("by_cc") and (cc not in by_cc or ent.get("by_cc_replace")):
        _STATE["by_cc_prev"] = copy.deepcopy(by_cc.get(cc))     # the kit's own entry (8.6 / 8.9 list k2b_aot only), restored on uninstall
        by_cc[cc] = copy.deepcopy(ent["by_cc"])
        _STATE["by_cc_added"] = True
    src = ent.get("cells_from")
    if src:
        for key in list(P.CELLS):
            line, ccs, dtype, op, fam, _bucket, direction = (key.split("|") + [""] * 7)[:7]
            if ccs != src or op != "attn" or fam != FAMILY or direction != "fwd":
                continue
            new = key.replace(f"|{src}|", f"|{cc}|", 1)
            if new not in P.CELLS:
                cell = copy.deepcopy(P.CELLS[key])
                own = int(_bucket.rsplit("=", 1)[-1]) <= int(ent.get("cells_own_row_to", 0))
                first = (cell.get("fast_order") or [None])[0] if own else None
                drop = set(ent.get("cells_drop_rows", ())) - {first}   # rows this capability must not reach as a later candidate
                for name, val in list(cell.items()):
                    if isinstance(val, dict):
                        cell[name] = {r: x for r, x in val.items() if r not in drop}
                    elif isinstance(val, list):
                        cell[name] = [r for r in val if r not in drop]
                for word in ("fast", "big"):                           # a word that named a dropped row takes the next row of the cell's order
                    if cell.get(word) in drop:
                        cell[word] = (cell.get("fast_order") or [cell.get("exact", "xla")])[0]
                if own:                                                # the cell's own first row serves: the CUDA row is not a candidate here
                    cell["refused"] = dict(cell.get("refused") or {}, **{a: OWN_ROW_WHY % (cc, first) for a in ("triattn_xla", "proj+triattn_xla")})
                cell["stack"] = f"{cell.get('stack', '')} (cells of {src}, see af3_faster/extra/triattn_rows.py)".strip()
                P.CELLS[new] = cell
                _STATE["added_cells"].append(new)
    ahead = list(ent.get("bridge_ahead", ()))
    lines = {k.split("|")[0] for k in P.BRIDGE["cells"]}
    for line in sorted(lines):
        key = f"{line}|{cc}|{BRIDGE_SUFFIX}"
        cell = P.BRIDGE["cells"].get(key)
        if cell is None:
            cell = {"stack": f"af3-faster ({cc})", "ms": {}}
            P.BRIDGE["cells"][key] = cell
            _STATE["added_bridge"].append(key)
        else:
            _STATE["bridge_prev"][key] = list(cell.get("ahead_of_pallas") or [])
        cell["ahead_of_pallas"] = ahead
        for row in ahead:
            if key not in _STATE["added_bridge"]:
                _STATE["rows_prev"][(key, row)] = copy.deepcopy(cell.get(row))      # the row's own entry, restored on uninstall
            cell.setdefault(row, {})["x_vs_pallas_core"] = ent.get("x_vs_pallas_core")
    _STATE.update(installed=True, cc=cc, evidence=ent.get("evidence", ""))
    return report()


def install() -> bool:
    dev = profiles.device()
    ent = profiles.load().get("compute_capability", {}).get(dev.cc, {}).get("triattn_xla")
    if not ent or not dev.cc:
        return False                                     # no entry for this card: the provider's tables as they are
    if ent.get("default") is False and not xcfg.flag("TRIATTN_ROWS", False):
        return False                                     # an opt-in entry (AF3_FASTER_TRIATTN_ROWS=1): the provider's tables as they are
    apply(dev.cc, ent)
    return True


def uninstall() -> None:
    if not _STATE["installed"]:
        return
    from af3_faster._core.kernels import pallas as P
    from af3_faster._core.kernels import triattn_xla as TX
    for key in _STATE["added_cells"]:
        P.CELLS.pop(key, None)
    for key in _STATE["added_bridge"]:
        P.BRIDGE["cells"].pop(key, None)
    for key, prev in _STATE["bridge_prev"].items():
        P.BRIDGE["cells"][key]["ahead_of_pallas"] = prev
    for (key, row), prev in _STATE["rows_prev"].items():
        if prev is None:
            P.BRIDGE["cells"][key].pop(row, None)
        else:
            P.BRIDGE["cells"][key][row] = prev
    if _STATE["by_cc_added"]:
        if _STATE["by_cc_prev"] is not None:
            TX.cells().setdefault("by_cc", {})[_STATE["cc"]] = _STATE["by_cc_prev"]
        else:
            TX.cells().get("by_cc", {}).pop(_STATE["cc"], None)
    _STATE.update(installed=False, cc=None, added_cells=[], added_bridge=[], bridge_prev={}, rows_prev={}, by_cc_added=False, by_cc_prev=None, evidence="")


def report() -> dict:
    return {"installed": _STATE["installed"], "cc": _STATE["cc"], "by_cc": _STATE["by_cc_added"], "cells": len(_STATE["added_cells"]),
            "bridge": len(_STATE["added_bridge"]) + len(_STATE["bridge_prev"])}
