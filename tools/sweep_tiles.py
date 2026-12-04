"""Jitted bf16 tile sweep of the pair kernels on this machine's first GPU: the measurement behind a TILE_TABLES row.

    CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=<n> python tools/sweep_tiles.py --out DIR [--n 256,512,768,1024] [--grid-n 512,1024]

Ranks trimul_block / tri_attn_block tile configurations (C=128, 4 heads: the pairformer's shapes) with jax.jit and the median of 11
block_until_ready calls after 3 warm-ups, and checks each against an f32 HIGHEST reference. Compile and shared-memory failures are
recorded, not fatal. Writes DIR/sweep.json incrementally and DIR/sweep.md (the 8 fastest per size, and the failures) at the end.
Sizes in --n but not in --grid-n only run the named rows (the other cards' table rows). Run on an otherwise idle card.
(The sweep that produced the RTX 4090 and RTX 5090 rows, made card-independent.)
"""
from __future__ import annotations

import json
import os
import statistics
import sys
import time
import traceback

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))      # the checkout's af3_faster when it is not installed
OUT = MD = None                                                                       # set from --out in main()

NAMED_TRIMUL = {
    "seed32": dict(t1=32, w1=4, s1=1, t2=32, w2=4, s2=1, ein="xla"),
    "a100": dict(t1=64, w1=4, s1=2, t2=64, w2=4, s2=2, ein="xla"),
    "h100": dict(t1=64, w1=8, s1=2, t2=64, w2=8, s2=2, ein="xla"),
    "b200": dict(t1=128, w1=8, s1=2, t2=64, w2=4, s2=3, ein="xla"),
}
NAMED_ATTN = {
    "seed32": dict(t1=32, w1=4, t2=32, w2=4, bq=32, bk=32, wa=4, sa=1),
    "a100": dict(t1=64, w1=4, t2=64, w2=4, bq=64, bk=32, wa=4, sa=3),
    "h100": dict(t1=64, w1=4, t2=64, w2=4, bq=64, bk=64, wa=4, sa=3),
    "h100_n1024": dict(t1=64, w1=4, t2=64, w2=4, bq=128, bk=32, wa=4, sa=3),
    "b200": dict(t1=128, w1=4, t2=128, w2=4, bq=128, bk=32, wa=4, sa=2),
}


def _rel_rms(a, b):
    import jax.numpy as jnp
    a = a.astype(jnp.float32)
    b = b.astype(jnp.float32)
    return float(jnp.sqrt(jnp.mean(jnp.square(a - b))) / (jnp.sqrt(jnp.mean(jnp.square(b))) + 1e-30))


def _divides(n, cfg, kind):
    keys = ("t1", "t2") if kind == "trimul" else ("t1", "t2", "bq", "bk")
    return all(int(n) % int(cfg[k]) == 0 for k in keys if k in cfg)


def _inputs(n, c, seed=0, pad=32):
    import jax
    import jax.numpy as jnp
    k1, k2 = jax.random.split(jax.random.PRNGKey(seed))
    act = jax.random.normal(k1, (n, n, c), jnp.float32).astype(jnp.bfloat16)
    valid = jnp.arange(n) < (n - pad)
    mask = (valid[:, None] & valid[None, :]).astype(jnp.bfloat16)
    return act, mask, k2


def _trimul_params(c, key):
    import jax
    import jax.numpy as jnp
    ks = jax.random.split(key, 4)
    sc = 1.0 / (c ** 0.5)
    w = lambda k, shape: (jax.random.normal(k, shape, jnp.float32) * sc).astype(jnp.bfloat16)
    return dict(
        ln_in_scale=jnp.ones((c,)), ln_in_offset=jnp.zeros((c,)),
        w_proj=w(ks[0], (c, 2 * c)), w_gate=w(ks[1], (c, 2 * c)),
        ln_c_scale=jnp.ones((c,)), ln_c_offset=jnp.zeros((c,)),
        w_out=w(ks[2], (c, c)), w_gl=w(ks[3], (c, c)),
    )


def _attn_pack(n, c, h):
    import jax
    import jax.numpy as jnp
    from af3_faster._core.kernels import fpf_pallas_serve as S
    d = S.head_dim(c, h)
    act, pmask, key = _inputs(n, c, seed=1)
    ks = jax.random.split(key, 6)
    sc = 1.0 / (c ** 0.5)
    w = lambda k, shape, s=sc: (jax.random.normal(k, shape, jnp.float32) * s).astype(jnp.bfloat16)
    mw = dict(
        q_w=w(ks[0], (c, h, d)), k_w=w(ks[1], (c, h, d)), v_w=w(ks[2], (c, h, d)),
        bias_w=w(ks[3], (c, h)), gate_w=w(ks[4], (c, h, d)),
        out_w=w(ks[5], (h, d, c), 1.0 / ((h * d) ** 0.5)),
    )
    ln = dict(ln_scale=jnp.ones((c,)), ln_offset=jnp.zeros((c,)))
    kp = S.attn_params(**ln, **mw)
    flags = dict(ending_bias_transposed=True, key_mask="by_column")
    return act, pmask, ln, mw, kp, flags


def _median_ms(fn, *args, nw=3, nt=11):
    import jax
    for _ in range(nw):
        jax.block_until_ready(fn(*args))
    times = []
    for _ in range(nt):
        t0 = time.perf_counter()
        jax.block_until_ready(fn(*args))
        times.append((time.perf_counter() - t0) * 1e3)
    return statistics.median(times), times


def _save(state):
    with open(OUT, "w") as f:
        json.dump(state, f, indent=2, default=str)


def trimul_grid():
    cfgs = []
    seen = set()
    for name, cfg in NAMED_TRIMUL.items():
        key = tuple(sorted(cfg.items()))
        seen.add(key)
        cfgs.append((name, dict(cfg)))
    for t in (32, 64, 128):
        for w in (4, 8):
            for s in (1, 2, 3):
                cfg = dict(t1=t, w1=w, s1=s, t2=t, w2=w, s2=s, ein="xla")
                key = tuple(sorted(cfg.items()))
                if key in seen:
                    continue
                seen.add(key)
                cfgs.append((f"t{t}_w{w}_s{s}", cfg))
    return cfgs


def attn_grid():
    cfgs = []
    seen = set()
    for name, cfg in NAMED_ATTN.items():
        key = tuple(sorted(cfg.items()))
        seen.add(key)
        cfgs.append((name, dict(cfg)))
    for t in (32, 64, 128):
        for bq in (32, 64, 128):
            for bk in (32, 64, 128):
                for sa in (1, 2, 3):
                    cfg = dict(t1=t, w1=4, t2=t, w2=4, bq=bq, bk=bk, wa=4, sa=sa)
                    key = tuple(sorted(cfg.items()))
                    if key in seen:
                        continue
                    seen.add(key)
                    cfgs.append((f"t{t}_bq{bq}_bk{bk}_sa{sa}", cfg))
    # wa=8 probes of the named rows
    for name, base in NAMED_ATTN.items():
        cfg = dict(base, wa=8)
        key = tuple(sorted(cfg.items()))
        if key in seen:
            continue
        seen.add(key)
        cfgs.append((f"{name}_wa8", cfg))
    return cfgs


def main() -> int:
    import argparse
    global OUT, MD
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", required=True, help="output directory (sweep.json, sweep.md)")
    ap.add_argument("--n", default="256,512,1024", help="pair sizes to time")
    ap.add_argument("--grid-n", default="512,1024", help="sizes that get the full grid; the others only the named rows")
    ap.add_argument("--only", default="", help="comma list of configuration names: time only these (a confirmation run of the finalists)")
    ap.add_argument("--no-reference", action="store_true", help="timing only: skip the f32 reference (large sizes, where it does not fit in memory)")
    ap.add_argument("--reps", type=int, default=11, help="timed calls per configuration (median)")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    OUT, MD = os.path.join(args.out, "sweep.json"), os.path.join(args.out, "sweep.md")

    import jax
    import jax.numpy as jnp
    from af3_faster._core.kernels import fpf_pallas_serve as S

    ns = [int(x) for x in args.n.split(",")]
    grid_ns = [int(x) for x in args.grid_n.split(",")]
    c, h = 128, 4
    try:
        label = S.tiles_label()
    except S.Refusal:
        # A capability with no table and no generation safe rows (the case this sweep is for): the kernels refuse it by name even
        # when every call passes its tiles. Register the safe rows for this process, so that the configurations can be timed.
        S.TILE_TABLES[S.compute_capability()] = S.SAFE_TABLE
        label = "none (safe rows registered for the sweep)"
    state = {
        "device": str(jax.devices()[0]),
        "cc": S.compute_capability(),
        "tiles_label": label,
        "ns": ns,
        "trimul": [],
        "attn": [],
    }
    _save(state)

    # ---- trimul ----
    only = {x for x in args.only.split(",") if x}
    t_cfgs = [c for c in trimul_grid() if not only or c[0] in only]
    for n in ns:
        act, mask, key = _inputs(n, c)
        p = _trimul_params(c, key)
        ref = None
        stock = None
        try:
            if args.no_reference:
                raise RuntimeError("skipped (--no-reference)")
            ref = S.trimul_reference(act, mask, p, equation="outgoing", compute_dtype=jnp.float32, precision=jax.lax.Precision.HIGHEST)
            stock = S.trimul_reference(act, mask, p, equation="outgoing", compute_dtype=jnp.bfloat16)
        except Exception as e:
            print(f"trimul ref N={n} failed: {type(e).__name__}: {e}", flush=True)
        for name, cfg in t_cfgs:
            row = {"kind": "trimul", "n": n, "name": name, "cfg": cfg}
            if n not in grid_ns and name not in NAMED_TRIMUL:
                row["status"] = "skip_n"
                state["trimul"].append(row); _save(state); continue
            if not _divides(n, cfg, "trimul"):
                row["status"] = "skip_tile"
                state["trimul"].append(row); _save(state); continue
            try:
                fused = jax.jit(lambda a, m, _cfg=cfg: S.trimul_block(a, m, p, equation="outgoing", cfg=_cfg, pad=False))
                med, times = _median_ms(fused, act, mask, nt=args.reps)
                out = jax.block_until_ready(fused(act, mask))
                out2 = jax.block_until_ready(fused(act, mask))
                nan = bool(jnp.any(jnp.isnan(out.astype(jnp.float32))))
                bitwise = bool(jnp.all(out == out2))
                e_fused = _rel_rms(out, ref) if ref is not None else None
                e_stock = _rel_rms(stock, ref) if (ref is not None and stock is not None) else None
                in_class = (e_fused is None or e_stock is None) or (e_fused <= 1.25 * e_stock + 1e-6)
                row.update(status="ok", ms=med, times=times, nan=nan, bitwise=bitwise,
                           e_fused=e_fused, e_stock=e_stock, in_class=in_class)
            except Exception as e:
                row.update(status="fail", error=f"{type(e).__name__}: {str(e)[:400]}")
            state["trimul"].append(row)
            _save(state)
            print(f"trimul N={n} {name} {row.get('status')} ms={row.get('ms')} in_class={row.get('in_class')} {row.get('error','')}", flush=True)

    # ---- attn ----
    a_cfgs = [c for c in attn_grid() if not only or c[0] in only]
    for n in ns:
        act, pmask, ln, mw, kp, flags = _attn_pack(n, c, h)
        live = n - 32
        ref = None
        try:
            if args.no_reference:
                raise RuntimeError("skipped (--no-reference)")
            rc = 64 if n >= 768 else None             # the f32 reference in row chunks: unchunked it needs ~7 GB at 768
            ref = S.tri_attn_reference(act, pmask, **ln, **mw, orientation="starting", **flags,
                                       precision=jax.lax.Precision.HIGHEST, row_chunk=rc)
        except Exception as e:
            print(f"attn ref N={n} failed: {type(e).__name__}: {e}", flush=True)
        for name, cfg in a_cfgs:
            row = {"kind": "attn", "n": n, "name": name, "cfg": cfg}
            if n not in grid_ns and name not in NAMED_ATTN:
                row["status"] = "skip_n"
                state["attn"].append(row); _save(state); continue
            if not _divides(n, cfg, "attn"):
                row["status"] = "skip_tile"
                state["attn"].append(row); _save(state); continue
            try:
                fused = jax.jit(lambda a, m, _cfg=cfg: S.tri_attn_block(a, m, kp, orientation="starting", cfg=_cfg, pad=False, **flags))
                med, times = _median_ms(fused, act, pmask, nt=args.reps)
                out = jax.block_until_ready(fused(act, pmask))
                out2 = jax.block_until_ready(fused(act, pmask))
                nan = bool(jnp.any(jnp.isnan(out.astype(jnp.float32))))
                bitwise = bool(jnp.all(out == out2))
                e_live = _rel_rms(out[:live, :live], ref[:live, :live]) if ref is not None else None
                in_class = (e_live is None) or (e_live <= 2.5e-2)
                row.update(status="ok", ms=med, times=times, nan=nan, bitwise=bitwise,
                           e_live=e_live, in_class=in_class)
            except Exception as e:
                row.update(status="fail", error=f"{type(e).__name__}: {str(e)[:400]}")
            state["attn"].append(row)
            _save(state)
            print(f"attn N={n} {name} {row.get('status')} ms={row.get('ms')} in_class={row.get('in_class')} {row.get('error','')}", flush=True)

    _write_md(state)
    print(f"wrote {OUT} {MD}", file=sys.stderr)
    return 0


def _write_md(state):
    lines = [f"# Jitted bf16 tile sweep, compute capability {state.get('cc')}", "",
             f"device: `{state.get('device')}` tiles=`{state.get('tiles_label')}`", ""]
    for kind in ("trimul", "attn"):
        lines.append(f"## {kind}")
        lines.append("")
        lines.append("| N | name | status | ms | vs seed32 | in_class | error |")
        lines.append("|---|---|---|---|---|---|---|")
        by_n = {}
        for row in state[kind]:
            by_n.setdefault(row["n"], []).append(row)
        for n, rows in by_n.items():
            seed = next((r for r in rows if r["name"] == "seed32" and r.get("status") == "ok"), None)
            seed_ms = seed["ms"] if seed else None
            ranked = sorted((r for r in rows if r.get("status") == "ok" and r.get("ms") is not None), key=lambda r: r["ms"])
            shown = ranked[:8] + [r for r in rows if r.get("status") == "fail"][:12]
            seen = set()
            for r in shown:
                if id(r) in seen:
                    continue
                seen.add(id(r))
                vs = f"{seed_ms / r['ms']:.3f}x" if seed_ms and r.get("ms") else ""
                err = (r.get("error") or "")[:80].replace("|", "/")
                lines.append(f"| {n} | {r['name']} | {r.get('status')} | {r.get('ms')} | {vs} | {r.get('in_class')} | {err} |")
        lines.append("")
    with open(MD, "w") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:
        traceback.print_exc()
        sys.exit(2)
