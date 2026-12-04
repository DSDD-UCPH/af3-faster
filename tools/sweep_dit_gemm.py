"""Time the tiles of the diffusion transformer's matrix products on the first GPU: the measurement behind a ``dit_gemm`` table.

    python tools/sweep_dit_gemm.py 64,128,256,384,512,768,1024 [lean|quick|mid|full] [qkvg,out,trans,glu] > sweep_<card>.log
    python tools/make_dit_gemm_table.py sweep_<card>.log [sweep_<other card of the capability>.log ...]

Per token count N (rows = 5 samples x N) and product, inside one compiled program of 64 chained calls (host dispatch is not in
the number):

  qkvg   [5N, 768] x [768, 3072]     cuBLAS through XLA  against  af3_faster.extra.dit_gemm.gemm on every tile of the grid
  out    [5N, 768] x [768, 768]
  trans  [5N, 1536] x [1536, 768]
  glu    [5N, 768] x [768, 2 x 1536] tokamax's SwiGLU as fast mode calls it (jax.vmap over the samples, its own tile)
                                     against the same kernel on the folded rows with every tile of the grid

One ``JSON`` line per (N, product): the reference time, every tile's time and its largest deviation from the reference result.
A tile that does not divide the rows (GEMM) or does not launch on the card is left out.
"""
import json
import sys
import time

import jax
import jax.numpy as jnp
import tokamax
from tokamax._src.ops.gated_linear_unit import pallas_triton as P

from af3_faster.extra import dit_gemm as GM
from af3_faster.extra import smem_fix

NS = [int(x) for x in (sys.argv[1] if len(sys.argv) > 1 else "64,128,256,512,1024").split(",")]
MODE = sys.argv[2] if len(sys.argv) > 2 else "mid"
WANT = (sys.argv[3] if len(sys.argv) > 3 else "qkvg,out,trans,glu").split(",")
GRID = {"lean": ((32, 64, 128), (32, 64, 128), (32, 64), (4,), (3,)),
        "quick": ((32, 64), (64, 128), (32,), (4, 8), (3, 4)),
        "mid": ((32, 64, 128), (32, 64, 128), (32, 64), (4, 8), (3, 4)),
        "full": ((16, 32, 64, 128), (32, 64, 128, 256), (32, 64), (4, 8), (2, 3, 4, 5))}[MODE]
SHAPES = {"qkvg": (768, 3072), "out": (768, 768), "trans": (1536, 768), "glu": (768, 1536)}
SAMPLES, REP = 5, 64
smem_fix.install()              # fast mode's shared-memory cap of tokamax's SwiGLU tile


def chain(step, k, n):
    """REP calls of step(x, w), each feeding the next through one cheap fused kernel (the same for every candidate)."""
    def f(x, w):
        for _ in range(REP):
            y = step(x, w).reshape((-1, n))
            y = y[:, :k] if n >= k else jnp.tile(y, (1, k // n))
            x = (x.astype(jnp.float32) + 1e-3 * y.reshape(x.shape).astype(jnp.float32)).astype(x.dtype)
        return x
    return jax.jit(f)


def timed(f, *a, reps=4):
    f(*a).block_until_ready()
    best = float("inf")
    for _ in range(reps):
        t = time.perf_counter()
        f(*a).block_until_ready()
        best = min(best, (time.perf_counter() - t) * 1e6 / REP)
    return best


def tiles(rows, k, n, exact):
    bms, bns, bks, nws, nss = GRID
    for bm in bms:
        for bn in bns:
            for bk in bks:
                if exact and (rows % bm or n % bn or k % bk):
                    continue
                for nw in nws:
                    for ns in nss:
                        yield dict(bm=bm, bn=bn, bk=bk, num_warps=nw, num_stages=ns)


dev = jax.devices()[0]
print("device", dev, "cores", getattr(dev, "core_count", "?"), flush=True)
for N in NS:
    rows = SAMPLES * N
    for kind in WANT:
        k, n = SHAPES[kind]
        keys = jax.random.split(jax.random.PRNGKey(N), 2)
        x = jax.random.normal(keys[0], (SAMPLES, N, k), jnp.bfloat16)
        if kind == "glu":
            w = (jax.random.normal(keys[1], (k, 2, n), jnp.float32) * 0.03).astype(jnp.bfloat16)   # as the model hands them over
            stock = lambda xs, w: tokamax.gated_linear_unit(x=xs, weights=w, activation=jax.nn.swish)
            reference = lambda x, w: jax.vmap(lambda xs: stock(xs, w))(x)

            def candidate(cfg):
                op = P.PallasTritonGatedLinearUnit(config=P.Config(block_m=cfg["bm"], block_n=cfg["bn"], block_k=cfg["bk"],
                                                                   num_warps=cfg["num_warps"], num_stages=cfg["num_stages"]))
                return lambda x, w: op(x.reshape(rows, k), w, activation=jax.nn.swish)
        else:
            w = (jax.random.normal(keys[1], (k, n), jnp.float32) * 0.03).astype(jnp.bfloat16)
            reference = lambda x, w: jnp.dot(x.reshape(rows, k), w)

            def candidate(cfg):
                return lambda x, w: GM.gemm(x.reshape(rows, k), w, **cfg)
        link = timed(chain(lambda x, w: jnp.zeros((rows, n), x.dtype) + x.reshape(rows, k)[:, :1], k, n), x, w)
        t_ref = timed(chain(reference, k, n), x, w)
        ref = jax.jit(reference)(x, w).reshape(rows, n).astype(jnp.float32)
        res = []
        for cfg in tiles(rows, k, n, exact=kind != "glu"):
            try:
                call = candidate(cfg)
                t = timed(chain(call, k, n), x, w, reps=3)
                err = float(jnp.abs(jax.jit(call)(x, w).reshape(rows, n).astype(jnp.float32) - ref).max())
                res.append([round(t, 2), *(cfg[f] for f in GM.FIELDS), round(err, 5)])
            except Exception:  # noqa: BLE001  (a tile the card cannot launch)
                pass
        res.sort()
        print("JSON " + json.dumps({"tokens": N, "product": kind, "rows": rows, "k": k, "n": n, "link_us": round(link, 2),
                                    "reference_us": round(t_ref, 2), "device": str(getattr(dev, "device_kind", dev)),
                                    "cores": getattr(dev, "core_count", None), "tiles": res}), flush=True)
        top = "  ".join(f"{r[0]:.1f} us ({t_ref / r[0]:.2f}x) m{r[1]} n{r[2]} k{r[3]} w{r[4]} s{r[5]}" for r in res[:3])
        print(f"N={N:5d} {kind:5s} rows {rows:6d}  reference {t_ref:7.1f} us  link {link:4.1f} us  best of {len(res)}: {top}", flush=True)
print("SWEEP_DONE")
