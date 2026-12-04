"""Command-line flags of the extra levers and the ``profiles`` subcommand (the kit's own flags stay in ``__main__``)."""
from __future__ import annotations

import os

from af3_faster import PREFIX

# flag -> environment variable it sets (value flags take ``--flag=value`` or ``--flag value``)
VALUE_FLAGS = {
    "--extra": "AF3_FASTER_EXTRA",                 # default | none | all | comma list of extra levers
    "--gpu-profile": "AF3_FASTER_GPU_PROFILE",     # a compute capability from ``af3-faster profiles`` (e.g. 8.9), or default
    "--unroll": "AF3_FASTER_UNROLL",               # diffusion unroll plan, e.g. 447:p3-4,1024:full,*:inner
}
SWITCHES = {
    "--no-extra": ("AF3_FASTER_EXTRA", "none"),
}


def consume(argv: list[str], environ=None) -> list[str]:
    """Strip the extra-lever flags from ``argv`` and set their environment variables. Native never sees these."""
    env = os.environ if environ is None else environ
    out = []
    i = 0
    while i < len(argv):
        tok = argv[i]
        name, eq, value = tok.partition("=")
        if tok in SWITCHES:
            key, val = SWITCHES[tok]
            env[key] = val
        elif name in VALUE_FLAGS and eq:
            env[VALUE_FLAGS[name]] = value
        elif tok in VALUE_FLAGS and i + 1 < len(argv):
            env[VALUE_FLAGS[tok]] = argv[i + 1]
            i += 1
        else:
            out.append(tok)
        i += 1
    return out


def profiles_main(_argv: list[str] | None = None) -> None:
    """``af3-faster profiles``: the profile table and the one this process resolves to."""
    from af3_faster import extra, profiles
    for line in profiles.describe():
        print(f"{PREFIX} PROFILE {line}", flush=True)
    dev = profiles.device()
    prof, wanted, skipped = extra.plan()
    print(f"{PREFIX} PROFILE active={prof.id} gpu={dev.name.replace(' ', '_') or 'none'} "
          f"cc={dev.cc or 'none'} build={prof.build or 'none'} levers={','.join(wanted) or 'none'} "
          f"skipped={','.join(skipped) or 'none'} tiles={'own' if prof.tiles else prof.tiles_from or 'kit'} "
          f"settings={','.join(f'{k}={v}' for k, v in sorted(prof.settings.items())) or 'none'}", flush=True)
    print(f"{PREFIX} PROFILE evidence={prof.evidence}", flush=True)
