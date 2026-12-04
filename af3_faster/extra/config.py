"""Settings of the extra levers: one lookup, three sources.

``get("UNROLL")`` answers, in this order:

1. the environment variable ``AF3_FASTER_UNROLL``,
2. its legacy name ``AF3X_UNROLL`` (the levers lived in a separate ``af3x`` package before af3-faster 0.3),
3. the GPU profile resolved for this process (``af3_faster.profiles``), and
4. the default the caller passes.

So a lever never asks which GPU it runs on: per-GPU values live in ``gpu_profiles.json`` and reach the lever through this module.
"""
from __future__ import annotations

import os

PREFIXES = ("AF3_FASTER_", "AF3X_")
_PROFILE: dict = {}


def set_profile(settings: dict) -> None:
    """Install the resolved GPU profile's settings (replaces the previous ones)."""
    _PROFILE.clear()
    _PROFILE.update({str(k): v for k, v in (settings or {}).items()})


def profile_settings() -> dict:
    return dict(_PROFILE)


def from_env(name: str, environ=None):
    """The environment's value of setting ``name`` (new prefix first, then the legacy one), or ``None``."""
    env = os.environ if environ is None else environ
    for prefix in PREFIXES:
        if prefix + name in env:
            return env[prefix + name]
    return None


def get(name: str, default=None, environ=None):
    value = from_env(name, environ)
    if value is not None:
        return value
    if name in _PROFILE and _PROFILE[name] is not None:
        return str(_PROFILE[name])
    return default


WARNED: list = []           # (setting, value, reason) of every environment value that was ignored


def resolve(name: str, parse, default=None, environ=None):
    """Setting ``name`` through ``parse`` (which raises ``ValueError`` on a malformed value).

    A malformed value in the environment does not stop the run: it is reported once (a ``WARNING`` line and ``WARNED``) and the GPU
    profile's value, or the default, is used as if the variable were unset. A malformed profile value or default is an error."""
    raw = from_env(name, environ)
    if raw is not None:
        try:
            return parse(raw)
        except ValueError as e:
            ignored(name, raw, e, default)
    return parse(fallback(name, default))


def fallback(name: str, default=None):
    """What setting ``name`` is without the environment: the GPU profile's value, else ``default``."""
    return str(_PROFILE[name]) if _PROFILE.get(name) is not None else default


def ignored(name: str, raw, reason, default=None) -> None:
    """Report, once per value, that the environment's value of ``name`` is not used."""
    if (name, raw) in [(n, v) for n, v, _ in WARNED]:
        return
    WARNED.append((name, raw, str(reason)))
    print(f"[af3-faster] WARNING {PREFIXES[0]}{name}={raw!r} ignored: {reason}. Using {fallback(name, default)!r} "
          f"({'GPU profile' if _PROFILE.get(name) is not None else 'default'}).", flush=True)


def parse_launch(name: str, text) -> dict:
    """``"t1=64,w1=8"`` -> ``{"t1": 64, "w1": 8}``; raises ``ValueError`` naming ``LAUNCH_<NAME>`` on anything else."""
    out = {}
    for part in (text or "").split(","):
        if not part.strip():
            continue
        key, eq, value = part.strip().partition("=")
        try:
            if not (eq and key.strip()):
                raise ValueError
            out[key.strip()] = int(value)
        except ValueError:
            raise ValueError(f"af3-faster: LAUNCH_{name}: {part.strip()!r} is not <key>=<whole number>") from None
    return out


def launch(name: str, environ=None, check=None) -> dict:
    """Launch configuration of one kernel family: setting ``LAUNCH_<NAME>`` = ``"t1=64,w1=8"`` -> ``{"t1": 64, "w1": 8}`` (empty when unset).
    ``check(dict)`` may raise ``ValueError`` for values the family cannot use. A malformed or refused value in the environment is
    reported and the GPU profile's is used (see ``resolve``).

    These are tile / warp / pipeline-stage / launch-grouping numbers of the pair kernels: how a kernel's programs are laid out on the card,
    so the fastest values differ per GPU and live in the GPU profile. The values in the profiles leave the output bit-identical, but that
    is not a property of every combination: the triangle-attention epilogue with a 32-row tile and 16 warps (``LAUNCH_TRIATTN`` t2=32,
    w2=16, any stage count) rounds differently (RTX 5090 and GB10, 256-1536 tokens). Check a new combination for identical output."""
    def parse(text):
        out = parse_launch(name, text)
        if check is not None:
            check(out)
        return out
    return resolve("LAUNCH_" + name, parse, "", environ)


def flag(name: str, default: bool = False, environ=None) -> bool:
    value = get(name, None, environ)
    if value is None:
        return default
    return str(value).strip().lower() not in ("", "0", "off", "false", "no")
