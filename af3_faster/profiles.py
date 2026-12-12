"""Settings of the extra levers: one set for every GPU, plus what is tied to a CUDA compute capability.

The extra levers (``af3_faster.extra``) run with one lever set (``defaults`` in ``gpu_profiles.json``). Only data that belongs to a
GPU generation is keyed, by compute capability, never by card model: kernel tile rows (on top of the kit's table for that
capability, of a borrowed one, or of the safe rows), a setting measured to differ on that generation (kernel launch settings,
which leave the output bit-identical in every combination the profiles use, and the unroll plan), or another lever list
(``levers``; in the built-in table 12.0 and 12.1, where ``dit_rowshared`` is on from 1280 and from 640 tokens).

    resolve()                 -> Profile for this process's first GPU and the installed AlphaFold 3
    AF3_FASTER_GPU_PROFILE    use the entry of this compute capability (e.g. ``8.9``) instead of the device's
    AF3_FASTER_GPU_PROFILES   extra JSON file(s) (os.pathsep separated), same layout, applied on top of the built-in table
"""
from __future__ import annotations

import dataclasses
import json
import os
from importlib import metadata, resources
from typing import Optional

DISTRIBUTIONS = ("alphafold3-colabfold", "alphafold3")


@dataclasses.dataclass(frozen=True)
class Device:
    name: str = ""                 # e.g. "NVIDIA GeForce RTX 4090" (for the log only)
    cc: str = ""                   # CUDA compute capability, e.g. "8.9"


@dataclasses.dataclass(frozen=True)
class Profile:
    id: str                        # the compute capability whose entry applies, or "default"
    levers: tuple
    settings: dict
    evidence: str = ""
    build: str = ""                # "<distribution>==<version>" the profile was resolved for
    tiles_from: str = ""           # the capability whose kernel tile table this one starts from (it has none in the kit)
    tiles: Optional[dict] = None   # the entry's own measured rows (for a pure borrow: the lender's rows in this table)
    tile_layers: tuple = ()        # ((capability, its rows or None), ...): what the tile table is built from, lender first


def device() -> Device:
    """The first JAX device's name and compute capability (empty strings without a GPU)."""
    try:
        import jax
        d = jax.local_devices()[0]
        return Device(name=str(getattr(d, "device_kind", "") or ""), cc=str(getattr(d, "compute_capability", "") or ""))
    except Exception:  # noqa: BLE001  (no jax / no GPU: the defaults)
        return Device()


def alphafold3_build() -> str:
    """``"<distribution>==<version>"`` of the installed AlphaFold 3, or ``""``. Both distributions provide the ``alphafold3`` package;
    with the metadata of both in one environment (one of them a leftover), the package that imports decides, as in ``compat``."""
    found = {}
    for name in DISTRIBUTIONS:
        try:
            found[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            continue
    if len(found) == 2 and found["alphafold3"].startswith("3."):          # not PyPI's unrelated ``alphafold3`` 0.0.x
        from af3_faster import compat
        name = DISTRIBUTIONS[0] if compat.native_has_decoded_ccd() else "alphafold3"
        return f"{name}=={found[name]}"
    for name in DISTRIBUTIONS:
        if name in found:
            return f"{name}=={found[name]}"
    return ""


def _read(path: Optional[str] = None) -> dict:
    if path is None:
        text = resources.files("af3_faster").joinpath("gpu_profiles.json").read_text(encoding="utf-8")
    else:
        with open(path, encoding="utf-8") as fh:
            text = fh.read()
    return json.loads(text)


def _merge(base: dict, over: dict) -> dict:
    out = dict(base)
    for key, value in over.items():
        out[key] = {**base.get(key, {}), **value} if key == "settings" else value
    return out


def load(environ=None) -> dict:
    """The built-in table with the ``AF3_FASTER_GPU_PROFILES`` files applied on top (defaults, per-capability entries, validated builds)."""
    env = os.environ if environ is None else environ
    table = _read()
    table.setdefault("compute_capability", {})
    for path in [p for p in (env.get("AF3_FASTER_GPU_PROFILES") or "").split(os.pathsep) if p]:
        extra = _read(path)
        table["defaults"] = _merge(table["defaults"], extra.get("defaults", {}))
        for cc, entry in extra.get("compute_capability", {}).items():
            table["compute_capability"][cc] = _merge(table["compute_capability"].get(cc, {}), entry)
        table["validated_builds"].update(extra.get("validated_builds", {}))
    return table


def validated_levers(build: Optional[str] = None, table: Optional[dict] = None) -> tuple:
    """Levers ported to and checked on this AlphaFold 3 build. Every lever re-implements a function of the AlphaFold 3 source, so
    on any other build its copy may no longer be the same computation."""
    table = table or load()
    return tuple(table["validated_builds"].get(alphafold3_build() if build is None else build, ()))


def resolve(dev: Optional[Device] = None, build: Optional[str] = None, environ=None) -> Profile:
    env = os.environ if environ is None else environ
    table = load(env)
    dev = dev or device()
    build = alphafold3_build() if build is None else build
    want = (env.get("AF3_FASTER_GPU_PROFILE") or "").strip()
    if want and want != "default" and want not in table["compute_capability"]:
        raise ValueError(f"af3-faster: no entry for compute capability {want!r}; known: {sorted(table['compute_capability'])} (or 'default')")
    cc = want or dev.cc
    entry = {} if cc == "default" else table["compute_capability"].get(cc, {})
    merged = _merge(table["defaults"], entry)
    tiles, tiles_from = merged.get("tiles"), merged.get("tiles_from", "")
    if tiles is None and tiles_from:        # borrowing from a capability whose rows live in this table, not in the kit's
        tiles = table["compute_capability"].get(tiles_from, {}).get("tiles")
    return Profile(id=cc if entry else "default", levers=tuple(merged.get("levers", ())), settings=dict(merged.get("settings", {})),
                   evidence=" ".join(x for x in (table["defaults"].get("evidence", ""), entry.get("evidence", "")) if x), build=build,
                   tiles_from=tiles_from, tiles=tiles, tile_layers=_tile_layers(table["compute_capability"], cc) if entry else ())


def card_entry(key: str, environ=None, dev: Optional[Device] = None):
    """``(compute capability, its <key> entry)`` for a table measured on the card itself (``triattn_xla``: the CUDA triangle-attention
    rows; ``dit_gemm``: GEMM tiles by SM count), or ``(capability, None)`` without one. No entry either while ``AF3_FASTER_GPU_PROFILE``
    (``--gpu-profile``) names ``default`` or another capability: the override asks for this card's entry to be left out, and another
    card's binaries and tile counts do not carry over."""
    env = os.environ if environ is None else environ
    cc = (dev or device()).cc or ""
    want = (env.get("AF3_FASTER_GPU_PROFILE") or "").strip()
    if not cc or (want and want != cc):
        return cc, None
    table = load() if environ is None else load(environ)
    return cc, table.get("compute_capability", {}).get(cc, {}).get(key)


def _tile_layers(entries: dict, cc: str) -> tuple:
    """What a capability's tile table is built from, base first: ``((capability, its own rows or None), ...)``. A capability
    borrows through ``tiles_from``; the chain ends at one that borrows from nobody."""
    chain, seen = [], set()
    while cc and cc not in seen:
        seen.add(cc)
        entry = entries.get(cc, {})
        chain.append((cc, entry.get("tiles")))
        cc = entry.get("tiles_from", "")
    return tuple(reversed(chain))


def expand_tiles(tiles: dict, base: dict) -> dict:
    """An entry's ``tiles`` as a kernel tile table: ``base`` (the kit's table for the capability, a borrowed table or the safe
    rows) with the entry's rows on top. A row the entry names (``trimul``, ``attn_default``) replaces the base's; a ``*_by_n`` map
    adds its pair sizes to the base's map. Keys of the ``*_by_n`` maps are a pair size (``"1024"``) or a range
    ``"<lo>-<hi>/<step>"`` (``"1536-5120/128"``); later keys win."""
    table = {k: (dict(v) if isinstance(v, dict) else v) for k, v in base.items()}
    for key, value in tiles.items():
        if key.endswith("_by_n"):
            rows = {int(n): dict(row) for n, row in table.get(key, {}).items()}
            for span, row in value.items():
                if "-" in span:
                    bounds, _, step = span.partition("/")
                    lo, hi = (int(x) for x in bounds.split("-"))
                    sizes = range(lo, hi + 1, int(step or 64))
                else:
                    sizes = (int(span),)
                for n in sizes:
                    rows[n] = dict(row)
            table[key] = rows
        elif key != "source":
            table[key] = dict(value)
    return table


_KIT_TABLES: dict = {}             # the kit's tile tables and their source words as first seen (apply_tiles replaces a
_KIT_SOURCES: dict = {}            # capability's table, never edits one, so applying twice gives the same table)


def _kit_tables(S) -> dict:
    if not _KIT_TABLES:
        _KIT_TABLES.update(S.TILE_TABLES)
        _KIT_SOURCES.update(S.TILE_TABLES_SOURCE)
    return _KIT_TABLES


def apply_tiles(profile: Profile, dev: Optional[Device] = None) -> str:
    """Install this card's kernel tile table as its capability's entry defines it. Must run before the pair kernels are installed.

    * A capability with a table in the kit keeps that table; the rows of its own entry (``tiles``) go on top, e.g. pair sizes
      the kit's table was not measured at.
    * A capability without one starts from the table of the capability it borrows from (``tiles_from``; the kit's table with
      that capability's own rows on top), or from the safe rows, and gets its own rows on top.

    Returns the word for the log: ``kit`` (the kit's table as it is) / ``profile:<cc>`` (rows of the profile table applied) /
    ``from:<cc>`` (another capability's kit table as it is) / ``default`` (no entry, nothing applied)."""
    dev = dev or device()
    if not dev.cc or not profile.tile_layers:
        return "default"
    from af3_faster._core.kernels import fpf_pallas_serve as S
    kit = _kit_tables(S)
    layers = profile.tile_layers
    if dev.cc in kit:
        layers = tuple(layer for layer in layers[-1:] if layer[0] == dev.cc)       # only its own entry's rows, on its own table
        root = dev.cc
    else:
        root = layers[0][0]
    rows = [(cc, r) for cc, r in layers if r]
    if not rows:
        if root == dev.cc:
            return "kit" if dev.cc in kit else "default"
        if root not in kit:
            return "default"
        S.TILE_TABLES[dev.cc] = kit[root]
        S.TILE_TABLES_SOURCE[dev.cc] = f"gpu profile {profile.id}: rows of {root}"
        return f"from:{root}"
    table = kit.get(root, S.SAFE_TABLE)
    for _, r in rows:
        table = expand_tiles(r, table)
    S.TILE_TABLES[dev.cc] = table
    S.TILE_TABLES_SOURCE[dev.cc] = "; ".join(([_KIT_SOURCES[root]] if root in _KIT_SOURCES else [])
                                             + [r.get("source", f"gpu profile {cc}") for cc, r in rows])
    return f"profile:{profile.id}"


def driver_memory_mib(environ=None) -> Optional[float]:
    """The memory of the first GPU that XLA's allocator leaves to the CUDA driver, in MiB, or ``None`` when it cannot be told.

    XLA's pool is the card's memory times ``XLA_CLIENT_MEM_FRACTION`` (0.75 when unset); the rest holds the CUDA context, the libraries'
    workspaces and the CUDA graphs of XLA's command buffers."""
    env = os.environ if environ is None else environ
    try:
        fraction = float(env.get("XLA_CLIENT_MEM_FRACTION") or 0.75)
        import jax
        dev = next(d for d in jax.local_devices() if d.platform == "gpu")
        limit = (dev.memory_stats() or {}).get("bytes_limit")
        if not limit or not 0 < fraction <= 1:
            return None
        return float(limit) * (1 - fraction) / fraction / 2 ** 20
    except Exception:  # noqa: BLE001
        return None


def guard_trimul_xla(profile: Profile, dev: Optional[Device] = None, environ=None, have_mib=None, machine=None) -> str:
    """Switch the kit's compiled triangle-multiplication kernel (``trimul_xla``, row ``native_xla``) off by name when the memory left
    outside XLA's pool is below ``TRIMUL_XLA_MIN_DRIVER_MIB``, or when the host is not x86-64 (on the aarch64 GH200 the driver rejects
    the shipped cubins: ``cuModuleLoadData: device kernel image is invalid``); the Pallas kernel then serves those calls.

    With that kernel a run needs a few MiB more driver memory than without: on an H100 (81559 MiB) OpenFold3 and AlphaFold 3 fail at the first
    512-token job with 636 MiB left (``XLA_CLIENT_MEM_FRACTION=0.9922``, what fullFold reserves by default) and run with 644 MiB (0.9921).
    Acts only where the kit would serve the row. Returns the word for the log: ``""`` (nothing done), ``off have=..MiB need=..MiB`` or ``off machine=..``."""
    env = os.environ if environ is None else environ
    dev = dev or device()
    raw = None
    for prefix in ("AF3_FASTER_", "AF3X_"):
        raw = env.get(prefix + "TRIMUL_XLA_MIN_DRIVER_MIB", raw) if raw is None else raw
    if raw is None:
        raw = profile.settings.get("TRIMUL_XLA_MIN_DRIVER_MIB")
    try:
        need = float(raw or 0)
    except (TypeError, ValueError):
        need = 0.0
    if not dev.cc:
        return ""
    from af3_faster._core.kernels import trimul_xla as T
    words = [w.strip() for w in (env.get("MODEL_OPT_LEVERS_OFF") or "").replace(",", " ").split() if w.strip()]
    if any(w in ("trimul_xla", "trimul_xla:" + T.ROW, T.ROW) for w in words):
        return ""                                                    # already off
    why = T.cannot_serve(dev.cc, "bfloat16", 128, 128, 512)
    if why is not None and why[0] == "arch":
        return ""                                                    # the row does not serve this capability anyway
    import platform
    cpu = (machine or platform.machine() or "").lower()
    if cpu not in ("x86_64", "amd64"):
        word = f"off machine={cpu or 'unknown'}"                      # the cubins load on x86-64 hosts only (GH200: cuModuleLoadData error 200)
    else:
        have = driver_memory_mib(env) if have_mib is None else have_mib
        if need <= 0 or have is None or have >= need:
            return ""
        word = f"off have={have:.0f}MiB need={need:.0f}MiB"
    words = [w for w in (env.get("MODEL_OPT_LEVERS_OFF") or "").split(",") if w.strip()]
    env["MODEL_OPT_LEVERS_OFF"] = ",".join(words + ["trimul_xla:" + T.ROW])
    return word


def describe(table: Optional[dict] = None) -> list:
    """The table as lines, for ``af3-faster profiles``."""
    table = table or load()
    d = table["defaults"]
    lines = [f"defaults     levers={','.join(d.get('levers', ()))} settings={json.dumps(d.get('settings', {}), sort_keys=True)}"]
    for cc, entry in sorted(table["compute_capability"].items()):
        extras = [k for k in ("tiles", "tiles_from", "levers") if entry.get(k)]
        lines.append(f"cc {cc:<9} settings={json.dumps(entry.get('settings', {}), sort_keys=True)}" + (f" also={','.join(extras)}" if extras else ""))
    return lines
