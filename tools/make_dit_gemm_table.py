"""The ``dit_gemm`` tile table of one compute capability from the sweeps of its cards (tools/sweep_dit_gemm.py).

    python tools/make_dit_gemm_table.py sweep_<card>.log [sweep_<card2>.log ...] [--min-gain 1.03] [--json]

Per (product, rows): the tile that minimises the worst ratio to each card's own best tile. It is kept when it is not slower
than the reference (cuBLAS; for ``glu`` tokamax's own tile choice) on any card (1 % measurement slack) and faster by the minimum
gain on at least one; otherwise the cell is ``null`` (the reference kernel serves). Equal neighbours are merged. An entry's bound
is the largest row count it was measured at; row counts between two measured sizes take the entry of the larger one, and row
counts above the last entry are not served.

Prints the per-cell evidence and the JSON to paste under ``compute_capability.<cc>.dit_gemm`` (add an ``evidence`` string).
"""
import collections
import json
import sys

KINDS = ("qkvg", "out", "trans", "glu")
OLD_NAMES = {"attn_out": "out", "trans_out": "trans"}


def read(paths):
    cells = collections.defaultdict(dict)                       # (kind, rows) -> card -> record
    for path in paths:
        for line in open(path, errors="replace"):
            if line.startswith("JSON "):
                r = json.loads(line[5:])
                kind = OLD_NAMES.get(r["product"], r["product"])
                r["reference_us"] = r.get("reference_us", r.get("cublas_us"))
                r["tiles"] = r.get("tiles", r.get("pallas"))
                cells[(kind, r["rows"])][path] = r
    return cells


def build(cells, min_gain=1.03, max_err=0.05, slack=0.99):
    table = {k: [] for k in KINDS}
    notes = []
    for kind, rows in sorted(cells, key=lambda c: (KINDS.index(c[0]), c[1])):
        per_card = cells[(kind, rows)]
        best, times = {}, collections.defaultdict(dict)
        for card, r in per_card.items():
            ok = [p for p in r["tiles"] if p[6] <= max_err and (kind == "glu" or rows % p[1] == 0)]
            if not ok:
                continue
            best[card] = min(p[0] for p in ok)
            for p in ok:
                times[tuple(p[1:6])][card] = p[0]
        full = {cfg: t for cfg, t in times.items() if len(t) == len(per_card)}
        if not full:
            table[kind].append([rows, None])
            notes.append(f"{kind:5s} rows {rows:6d}  no tile measured on every card -> reference")
            continue
        cfg, t = min(full.items(), key=lambda kv: (max(kv[1][c] / best[c] for c in per_card), sum(kv[1].values())))
        gains = {c: per_card[c]["reference_us"] / t[c] for c in per_card}
        keep = min(gains.values()) >= slack and max(gains.values()) >= min_gain
        notes.append(f"{kind:5s} rows {rows:6d}  tile {list(cfg)}  " + "  ".join(
            f"[{c.rsplit('/', 1)[-1]}: {per_card[c]['reference_us']:.1f} -> {t[c]:.1f} us ({gains[c]:.2f}x; card's best {best[c]:.1f})]"
            for c in per_card) + ("" if keep else "   -> reference"))
        table[kind].append([rows, list(cfg) if keep else None])
    out = {}
    for kind, rows in table.items():
        merged = []
        for bound, tile in rows:
            if merged and merged[-1][1] == tile:
                merged[-1][0] = bound
            else:
                merged.append([bound, tile])
        while merged and merged[-1][1] is None:
            merged.pop()
        out[kind] = merged
    return out, notes


if __name__ == "__main__":
    argv = sys.argv[1:]
    min_gain = 1.03
    if "--min-gain" in argv:
        i = argv.index("--min-gain")
        min_gain = float(argv[i + 1])
        del argv[i:i + 2]
    as_json = "--json" in argv
    paths = [a for a in argv if not a.startswith("--")]
    table, notes = build(read(paths), min_gain)
    if not as_json:
        print("\n".join(notes))
    print(json.dumps(table))
