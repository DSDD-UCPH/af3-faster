"""AlphaFold 3's own ``run_alphafold.py``, unmodified, per release (Apache License 2.0, see each file's header).

An AlphaFold 3 installed as a wheel comes without this script. ``compat.find_run_alphafold`` takes the copy of exactly the installed release
when no checkout and no ``AF3_RUN_ALPHAFOLD`` gives one. The files are run as scripts, never imported.
"""
import os

BUNDLED = {
    "alphafold3==3.0.4": "orig_3_0_4.py",
    "alphafold3==3.0.5": "orig_3_0_5.py",
    "alphafold3-colabfold==3.1.7": "colabfold_3_1_7.py",
    "alphafold3-colabfold==3.1.8": "colabfold_3_1_7.py",       # the same script as 3.1.7
    "alphafold3-colabfold==3.1.9": "colabfold_3_1_7.py",
    "alphafold3-colabfold==3.1.10": "colabfold_3_1_10.py",
    "alphafold3-colabfold==3.1.11": "colabfold_3_1_11.py",
    "alphafold3-colabfold==3.1.12": "colabfold_3_1_12.py",
    "alphafold3-colabfold==3.1.13": "colabfold_3_1_13.py",
    "alphafold3-colabfold==3.1.14": "colabfold_3_1_13.py",     # the same script as 3.1.13
    "alphafold3-colabfold==3.1.15": "colabfold_3_1_15.py",
    "alphafold3-colabfold==3.1.16": "colabfold_3_1_15.py",     # the same script as 3.1.15
    "alphafold3-colabfold==3.1.17": "colabfold_3_1_17.py",
    "alphafold3-colabfold==3.1.18": "colabfold_3_1_18.py",
    "alphafold3-colabfold==3.1.19": "colabfold_3_1_19.py",
    "alphafold3-colabfold==3.1.20": "colabfold_3_1_21.py",     # the same script as 3.1.21
    "alphafold3-colabfold==3.1.21": "colabfold_3_1_21.py",
}


def path(build: str) -> str:
    """The bundled runner of ``"<distribution>==<version>"``, or ``""``."""
    name = BUNDLED.get(build)
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), name) if name else ""
