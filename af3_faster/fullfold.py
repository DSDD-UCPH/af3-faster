"""fullFold glue.

``fullfold run --mode fast`` calls ``af3_faster.install.install_fast``, which installs the extra levers too: nothing to do here.

``fullfold run --mode default`` installs fullFold's own hoists and documents that mode as exact. Measured on HRH1 (RTX 5090 and
RTX 4090, with and without excess precision, with and without XLA GEMM autotuning): ``atom_cond_hoist`` is bitwise identical to
``--mode off``; ``cond_share`` and ``diffusion_hoist`` are not (trunk embeddings stay bitwise, the diffusion samples differ by
~1.6 A RMSD). ``patch_exact_hoists`` restricts the default mode to the exact one. It is opt-in: call it before fullFold installs
its hoists, or put ``af3_faster/hook`` on ``PYTHONPATH`` (a ``sitecustomize`` that calls it in every fullFold process).

``AF3_FASTER_FF_HOISTS``: ``exact`` (default) | ``all`` (fullFold's own set) | a comma list of hoist names.
"""
from __future__ import annotations

from af3_faster.extra import config as xcfg

EXACT_HOISTS = ("atom_cond_hoist",)


def patch_exact_hoists() -> bool:
    """Make fullFold's ``--mode default`` install only the selected hoists. Returns False without fullFold."""
    try:
        import fullFold.hoists as FH
    except ImportError:
        return False
    if getattr(FH.install, "_af3_faster", False) or getattr(FH.install, "_af3x", False):
        return True
    sel = (xcfg.get("FF_HOISTS", "exact") or "exact").strip().lower()
    if sel == "all":
        return True
    keep = EXACT_HOISTS if sel == "exact" else tuple(x for x in sel.split(",") if x)
    stock = FH.install

    def install(names):
        return stock([n for n in names if n in keep])

    install._af3_faster = True
    FH.install = install
    return True
