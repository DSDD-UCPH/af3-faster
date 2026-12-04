"""AlphaFold 3's own ``run_alphafold.py``, unmodified, per release (Apache License 2.0, see each file's header).

An AlphaFold 3 installed as a wheel comes without this script. ``compat.find_run_alphafold`` takes the copy of exactly the installed release
when no checkout and no ``AF3_RUN_ALPHAFOLD`` gives one. The files are run as scripts, never imported.
"""
import os

BUNDLED = {
    "alphafold3==3.0.4": "orig_3_0_4.py",
    "alphafold3==3.0.5": "orig_3_0_5.py",
    "alphafold3-colabfold==3.1.7": "colabfold_3_1_7.py",
}


def path(build: str) -> str:
    """The bundled runner of ``"<distribution>==<version>"``, or ``""``."""
    name = BUNDLED.get(build)
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), name) if name else ""
