"""Optional fullFold hook: put this directory on PYTHONPATH (worker processes inherit it) to restrict
``fullfold run --mode default`` to the bitwise-exact hoist (see af3_faster.fullfold). ``AF3_FASTER_HOOK=0`` disables it.

Fast mode needs no hook: af3-faster installs its extra levers itself.
"""
import os

if os.environ.get("AF3_FASTER_HOOK", "1") != "0":
    try:
        from af3_faster.fullfold import patch_exact_hoists
        patch_exact_hoists()
    except ImportError:
        pass
