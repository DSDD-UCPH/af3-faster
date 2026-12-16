"""DIT_GEMM: the diffusion transformer's plain matrix products on a Pallas-Triton GEMM.

Each of the 24 diffusion-transformer blocks multiplies its [samples x tokens, 768] activations three times per denoising step
outside the attention and the SwiGLU kernels:

  ``qkvg``   the q / k / v / gate projections (one [768, 3072] product in the compiled program),
  ``out``    the attention's output projection ([768, 768]),
  ``trans``  the transition's output projection ([1536, 768]).

and once in tokamax's SwiGLU kernel (``glu``, [768, 2 x 1536]).

XLA sends them to cuBLAS, whose kernels for these shapes run far below the card's rate: 32-63 TFLOPS at 64 tokens (320 rows) on
an RTX 5080 and 73 TFLOPS for the [768, 768] product at 1024 tokens on an RTX 5090, next to 75-105 and 150-200 TFLOPS for the
SwiGLU of the same block (tokamax's Pallas kernel). The three products are about a quarter of a seed at 64 tokens.

This lever runs them on a GEMM written like the SwiGLU kernel's tile loop (bf16 operands, float32 accumulation over K in steps of
``bk``, one rounding of the result). Which tile is fastest depends on the product, the row count and the card, so the tiles are
data: ``compute_capability.<cc>.dit_gemm`` in ``gpu_profiles.json`` lists, per product, ``[max rows, "bm,bn,bk,warps,stages"]``
entries (first entry whose bound holds the row count; ``null`` or no entry: cuBLAS, as before). The fastest tile follows the
number of streaming multiprocessors (how many tiles run at once), so a capability's entry holds one table per SM count measured
(``by_cores``) and a card takes the table of the nearest count. A capability without an entry does not get the lever. The result equals cuBLAS's bit for bit in most calls (the
accumulation order over K can differ by 1 ulp of bf16 in the others).

The SwiGLU stays on tokamax's kernel, with its tile from the same table. tokamax picks that tile from the rows of the call it
is handed, and under the sampler's ``jax.vmap`` that is one sample: at 64 tokens it takes the tile for 64 rows where the kernel
runs 320 (28.2 against 18.9 us per call on an RTX 5080).

Seams: ``diffusion_transformer.self_attention`` (the token transformer's call: one product for q, k, v and the gate, then the
installed attention core), ``diffusion_transformer.adaptive_zero_init`` (the two output projections) and
``diffusion_transformer.transition_block`` (the SwiGLU's tile). They step aside outside the sampler, for the atom transformers
and for a float32 stream.

The sampler is vectorised over its samples with ``jax.vmap``; a batching rule folds the sample axis into the product's rows, and
the tile is picked for that row count.

Settings: ``LAUNCH_DITGEMM`` = ``bm=..,bn=..,bk=..,num_warps=..,num_stages=..`` forces one tile for every product and size
(experiments); ``DITGEMM_MAX_TOKENS`` bounds the token count served (default: no bound, the table decides); ``DITGEMM_RAGGED`` =
``1`` keeps a 64-row tile where the rows are no multiple of 64 (a token count that is none) and masks the short last tile, where
the default halves the tile to 32 rows (``pick``); ``keep`` does not halve the table's row tile at all and masks its short last
tile (a 128-row tile stays a 128-row tile at 1120 rows).
"""
from __future__ import annotations

import functools
import math

from af3_faster import PREFIX
from af3_faster import profiles
from af3_faster.extra import config as xcfg

GEMMS = ("qkvg", "out", "trans")                # products on this module's GEMM
KINDS = GEMMS + ("glu",)                        # and the SwiGLU, on tokamax's kernel with a tile from the table
FIELDS = ("bm", "bn", "bk", "num_warps", "num_stages")
PLAIN_MODELS = ("alphafold3", "openfold3", "openbind0")   # ColabFold tree: the models whose token block this module transcribes
_STATE = {"installed": False, "stock": None, "forced": None, "max_tokens": None, "table": None,
          "traced": {"qkvg": 0, "out": 0, "glu": 0, "vmapped": 0}, "served": {}, "aside": {}, "skipped": None}


def forced_cfg():
    """``LAUNCH_DITGEMM`` as a full tile, or ``None`` when unset (the table decides)."""
    def check(values):
        unknown = sorted(set(values) - set(FIELDS))
        missing = sorted(set(FIELDS) - set(values)) if values else []
        bad = {k: v for k, v in values.items() if v < 1}
        if unknown or missing or bad:
            raise ValueError(f"af3-faster: LAUNCH_DITGEMM needs positive {', '.join(FIELDS)}; "
                             f"unknown {unknown}, missing {missing}, not positive {bad}")

    values = xcfg.launch("DITGEMM", check=check)
    return dict(values) if values else None


def _aside(reason: str) -> None:
    _STATE["aside"][reason] = _STATE["aside"].get(reason, 0) + 1


def parse_max_tokens(raw):
    raw = str(raw or "").strip()
    if not raw:
        return math.inf
    try:
        value = float(raw)
        if value < 0 or value != int(value):
            raise ValueError(raw)
        return int(value)
    except ValueError:
        raise ValueError(f"af3-faster: DITGEMM_MAX_TOKENS: {raw!r} is not a whole number of tokens") from None


def max_tokens():
    return xcfg.resolve("DITGEMM_MAX_TOKENS", parse_max_tokens, "")


def parse_table(entry) -> dict:
    """A profile entry -> ``{kind: [(max rows, tile dict | None), ...]}`` (bounds ascending; raises ``ValueError`` on a malformed entry)."""
    out = {}
    unknown = sorted(set(entry or {}) - set(KINDS) - {"evidence", "by_cores", "rows"})
    if unknown:
        raise ValueError(f"af3-faster: dit_gemm table: unknown products {unknown}; known: {list(KINDS)}")
    if (entry or {}).get("rows") not in (None, "keep"):
        raise ValueError(f"af3-faster: dit_gemm table: rows is 'keep' or absent, got {entry['rows']!r}")
    if (entry or {}).get("rows"):
        out["rows"] = "keep"          # with DITGEMM_RAGGED=1 this table's row tiles are not halved (pick)
    for kind in KINDS:
        rows = []
        last = 0
        for item in (entry or {}).get(kind, ()):
            try:
                bound, tile = item
                bound = math.inf if bound in ("*", None) else int(bound)
                if bound != math.inf and float(item[0]) != bound:
                    raise ValueError
            except (TypeError, ValueError):
                raise ValueError(f"af3-faster: dit_gemm table: {kind} entry {item!r} is not [max rows, tile]") from None
            if bound <= last:
                raise ValueError(f"af3-faster: dit_gemm table: {kind} bounds must ascend ({bound} after {last})")
            last = bound
            if tile is not None:
                try:
                    values = [int(v) for v in (tile.split(",") if isinstance(tile, str) else tile)]
                except (TypeError, ValueError):
                    values = []
                if len(values) != len(FIELDS) or any(v < 1 for v in values):
                    raise ValueError(f"af3-faster: dit_gemm table: {kind} tile {tile!r} is not {list(FIELDS)}")
                tile = dict(zip(FIELDS, values))
            rows.append((bound, tile))
        out[kind] = rows
    return out


def table_for(entry, cores=None) -> dict:
    """The parsed table of a profile entry for a card with ``cores`` streaming multiprocessors: the ``by_cores`` table of the nearest
    count (ratio-wise; the smaller one on a tie, the smallest when the count is unknown), or the entry itself when it has no ``by_cores``."""
    by = (entry or {}).get("by_cores")
    if not by:
        return parse_table(entry)
    if any(not (str(c).isdigit() and int(c) > 0 and str(int(c)) == str(c)) for c in by):
        raise ValueError(f"af3-faster: dit_gemm table: by_cores keys must be SM counts, got {sorted(by)}")
    counts = sorted(int(c) for c in by)
    if cores:
        near = min(counts, key=lambda c: (abs(math.log(c / float(cores))), c))
    else:
        near = counts[0]
    return parse_table(by[str(near)])


def device_cores():
    """Streaming multiprocessors of the first GPU, or ``None``."""
    try:
        import jax
        return int(jax.devices()[0].core_count)
    except Exception:  # noqa: BLE001
        return None


def divides(m: int, k: int, n: int, cfg: dict) -> bool:
    """The tile covers the product without a partial block (token counts are multiples of 64 in fast mode, the widths of 768)."""
    return m % cfg["bm"] == 0 and n % cfg["bn"] == 0 and k % cfg["bk"] == 0


def ragged_rows():
    """``DITGEMM_RAGGED``: ``1`` a row tile that divides the rows at no width from 64 up keeps 64 rows and the kernel masks the short
    last tile; ``keep`` the table's row tile is not halved at all: it is launched as listed, with its short last tile masked."""
    v = xcfg.get("DITGEMM_RAGGED", "0")
    return "keep" if v == "keep" else v == "1"


def pick(kind: str, m: int, k: int, n: int, table: dict, forced=None, ragged=None):
    """The tile for product ``kind`` of ``m`` rows, or ``None`` (the kernel in use without this lever). For the GEMM a row tile that
    does not divide ``m`` is halved down to 32 and the tile must divide the product. With ``ragged`` (default: the setting
    ``DITGEMM_RAGGED``) the halving stops at 64 rows and a tile that still does not divide ``m`` is launched with its short last row
    tile masked; the columns and K must divide as before. Where the rows are a multiple of 64 (every token count that is one, at any
    sample count) both rules give the same tile. With ``ragged="keep"``, or with ``ragged`` and a table that lists ``"rows": "keep"``,
    the row tile is not halved (the table's tile, last tile masked): on a card whose table holds 128-row tiles the halved 64-row tile
    is the slower one. tokamax's SwiGLU kernel masks partial tiles."""
    cfg = forced if kind in GEMMS else None
    if cfg is None:
        cfg = next((tile for bound, tile in table.get(kind, ()) if m <= bound), None)
    if cfg is None:
        return None
    cfg = dict(cfg)
    if kind not in GEMMS:
        return cfg
    ragged = ragged_rows() if ragged is None else ragged
    if ragged is True and table.get("rows") == "keep":
        ragged = "keep"
    while ragged != "keep" and cfg["bm"] > (64 if ragged else 32) and m % cfg["bm"]:
        cfg["bm"] //= 2
    if ragged:
        return cfg if n % cfg["bn"] == 0 and k % cfg["bk"] == 0 else None
    return cfg if divides(m, k, n, cfg) else None


def split_k():
    """``DITGEMM_SK`` (experimental): ``trans=4:64-64-32-4-4,out=2`` -> ``{kind: (parts, tile dict | None)}``. A product listed here
    is launched with its K range in ``parts`` equal pieces, one program per (row tile, column tile, piece), each writing a float32
    partial sum; the pieces are added and rounded once. More programs than the card has multiprocessors where the plain grid has fewer.
    An optional tile replaces the table's for that product."""
    out = {}
    for part in (xcfg.get("DITGEMM_SK", "") or "").split(","):
        if not part.strip():
            continue
        kind, _, rest = part.strip().partition("=")
        sk, _, tile = rest.partition(":")
        out[kind] = (int(sk), dict(zip(FIELDS, (int(v) for v in tile.split("-")))) if tile else None)
    return out


def gemm_sk(x, w, *, sk: int, bm: int, bn: int, bk: int, num_warps: int, num_stages: int, interpret: bool = False):
    """``gemm`` with K split in ``sk`` pieces (rows a multiple of ``bm``): float32 partials [sk, M, N], summed, one rounding."""
    import jax
    import jax.numpy as jnp
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import triton as plgpu

    m, k = x.shape
    n = w.shape[-1]
    gm, gn, kp = m // bm, n // bn, k // sk

    def kernel(x_ref, w_ref, o_ref):
        k0 = (pl.program_id(0) % sk) * kp

        def body(t, acc):
            ks = pl.ds(k0 + t * bk, bk)
            return acc + jnp.dot(plgpu.load(x_ref.at[:, ks]), plgpu.load(w_ref.at[ks, :]), preferred_element_type=jnp.float32)

        acc = jax.lax.fori_loop(0, kp // bk, body, jnp.zeros((bm, bn), jnp.float32))
        plgpu.store(o_ref.at[0, :, :], acc)

    part = pl.pallas_call(
        kernel,
        name="af3x_dit_gemm_sk",
        grid=(gm * gn * sk,),
        out_shape=jax.ShapeDtypeStruct((sk, m, n), jnp.float32),
        in_specs=[pl.BlockSpec((bm, k), lambda p: (p // (gn * sk), 0)), pl.BlockSpec((k, bn), lambda p: (0, (p // sk) % gn))],
        out_specs=pl.BlockSpec((1, bm, bn), lambda p: (p % sk, p // (gn * sk), (p // sk) % gn)),
        compiler_params=plgpu.CompilerParams(num_warps=num_warps, num_stages=num_stages),
        interpret=interpret,
    )(x, w.astype(x.dtype))
    return jnp.sum(part, axis=0).astype(x.dtype)


def gemm(x, w, *, bm: int, bn: int, bk: int, num_warps: int, num_stages: int, interpret: bool = False):
    """``x [M, K] @ w [K, N]`` in x's dtype: float32 accumulation over K in steps of ``bk``, one rounding. N and K multiples of the
    tile. Where ``bm`` does not divide M the last row tile is short: its loads and its store are masked (the rows that exist are
    computed as in a full tile)."""
    import jax
    import jax.numpy as jnp
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import triton as plgpu

    m, k = x.shape
    n = w.shape[-1]
    gm, gn = -(-m // bm), n // bn
    short = m % bm != 0

    def kernel(x_ref, w_ref, o_ref):
        live = ((pl.program_id(0) // gn) * bm + jnp.arange(bm) < m)[:, None] if short else None

        def body(t, acc):
            ks = pl.ds(t * bk, bk)
            a = plgpu.load(x_ref.at[:, ks], mask=live, other=0.0) if short else plgpu.load(x_ref.at[:, ks])
            b = plgpu.load(w_ref.at[ks, :])
            return acc + jnp.dot(a, b, preferred_element_type=jnp.float32)

        acc = jax.lax.fori_loop(0, k // bk, body, jnp.zeros((bm, bn), jnp.float32))
        if short:
            plgpu.store(o_ref.at[:, :], acc.astype(o_ref.dtype), mask=live)
        else:
            plgpu.store(o_ref.at[:, :], acc.astype(o_ref.dtype))

    return pl.pallas_call(
        kernel,
        name="af3x_dit_gemm",
        grid=(gm * gn,),
        out_shape=jax.ShapeDtypeStruct((m, n), x.dtype),
        in_specs=[pl.BlockSpec((bm, k), lambda p: (p // gn, 0)), pl.BlockSpec((k, bn), lambda p: (0, p % gn))],
        out_specs=pl.BlockSpec((bm, bn), lambda p: (p // gn, p % gn)),
        compiler_params=plgpu.CompilerParams(num_warps=num_warps, num_stages=num_stages),
        interpret=interpret,
    )(x, w.astype(x.dtype))


def make_product(kind: str, table: dict, forced=None, interpret: bool = False):
    """``product(x [M, K], *ws [K, N_i])`` -> ``[M, sum N_i]`` for one kind of product: the weights side by side as one GEMM. The tile
    is picked for the rows the kernel really sees: a vmapped leading axis of x (the sampler's samples) is folded into the rows first.
    Without a tile for that size it is what the model did before: one XLA product (cuBLAS) per weight, nothing concatenated."""
    import jax
    import jax.numpy as jnp
    from jax import custom_batching

    def plain(x, *ws):
        m, k = x.shape
        cfg = pick(kind, int(m), int(k), sum(int(w.shape[-1]) for w in ws), table, forced)
        sk, sk_tile = split_k().get(kind, (1, None))
        if sk > 1:
            c = sk_tile or cfg
            if c is not None and m % c["bm"] == 0 and sum(int(w.shape[-1]) for w in ws) % c["bn"] == 0 and k % (sk * c["bk"]) == 0:
                key = f"{kind}:{m}:sk{sk}:" + "-".join(str(c[f]) for f in FIELDS)
                _STATE["served"][key] = _STATE["served"].get(key, 0) + 1
                w = ws[0] if len(ws) == 1 else jnp.concatenate([w.astype(x.dtype) for w in ws], axis=1)
                return gemm_sk(x, w, sk=sk, interpret=interpret, **c)
        if cfg is None:
            key = f"{kind}:{m}:cublas"
            _STATE["served"][key] = _STATE["served"].get(key, 0) + 1
            outs = [jnp.dot(x, w.astype(x.dtype)) for w in ws]
            return outs[0] if len(outs) == 1 else jnp.concatenate(outs, axis=1)
        key = f"{kind}:{m}:" + "-".join(str(cfg[f]) for f in FIELDS)
        _STATE["served"][key] = _STATE["served"].get(key, 0) + 1
        w = ws[0] if len(ws) == 1 else jnp.concatenate([w.astype(x.dtype) for w in ws], axis=1)
        return gemm(x, w, interpret=interpret, **cfg)

    @custom_batching.custom_vmap
    def product(x, *ws):
        return plain(x, *ws)

    @product.def_vmap
    def product_vmap(axis_size, in_batched, x, *ws):
        xb, wbs = in_batched[0], in_batched[1:]
        if any(wbs) or not xb:
            axes = tuple(0 if b else None for b in in_batched)
            return jax.vmap(plain, in_axes=axes)(x, *ws), True
        s, m = x.shape[0], x.shape[1]
        out = plain(x.reshape((s * m,) + x.shape[2:]), *ws)
        _STATE["traced"]["vmapped"] += 1
        return out.reshape((s, m) + out.shape[1:]), True

    return product


def make_glu(table: dict):
    """``glu(x [M, K], weights [K, 2, N])``: tokamax's SwiGLU. With a tile for the rows the kernel really sees (the vmapped samples
    folded in) it runs on that tile; without one it is the call the model makes anyway (per sample under vmap, tokamax's own tile)."""
    import jax
    import tokamax
    from jax import custom_batching
    from tokamax._src.ops.gated_linear_unit import pallas_triton as P

    def stock(x, w):
        return tokamax.gated_linear_unit(x=x, weights=w, activation=jax.nn.swish)

    def tiled(x, w, cfg):
        op = P.PallasTritonGatedLinearUnit(config=P.Config(block_m=cfg["bm"], block_n=cfg["bn"], block_k=cfg["bk"],
                                                           num_warps=cfg["num_warps"], num_stages=cfg["num_stages"]))
        try:
            return op(x, w, activation=jax.nn.swish)
        except NotImplementedError:              # the kernel is refused here (no Triton backend): tokamax's own choice
            _aside("glu_refused")
            return stock(x, w)

    def note(m, cfg):
        key = f"glu:{m}:" + ("tokamax" if cfg is None else "-".join(str(cfg[f]) for f in FIELDS))
        _STATE["served"][key] = _STATE["served"].get(key, 0) + 1

    def plain(x, w):
        cfg = pick("glu", int(x.shape[0]), int(x.shape[1]), int(w.shape[-1]), table)
        note(int(x.shape[0]), cfg)
        return stock(x, w) if cfg is None else tiled(x, w, cfg)

    @custom_batching.custom_vmap
    def glu(x, w):
        return plain(x, w)

    @glu.def_vmap
    def glu_vmap(axis_size, in_batched, x, w):
        xb, wb = in_batched
        if wb or not xb:
            axes = tuple(0 if b else None for b in in_batched)
            return jax.vmap(stock, in_axes=axes)(x, w), True
        s, m = x.shape[0], x.shape[1]
        cfg = pick("glu", int(s * m), int(x.shape[2]), int(w.shape[-1]), table)
        note(int(s * m), cfg)
        if cfg is None:
            return jax.vmap(lambda xs: stock(xs, w))(x), True
        out = tiled(x.reshape((s * m,) + x.shape[2:]), w, cfg)
        _STATE["traced"]["vmapped"] += 1
        return out.reshape((s, m) + out.shape[1:]), True

    return glu


def install(table=None) -> bool:
    """``table``: a parsed table to use instead of the device's profile entry (tests)."""
    if _STATE["installed"]:
        return True
    import jax
    import jax.numpy as jnp
    from af3_faster import compat
    from af3_faster.levers import dattn as DA
    from af3_faster.levers import sampler_bf16 as SB
    from alphafold3.model.components import haiku_modules as hm
    from alphafold3.model.network import diffusion_transformer as DT

    forced = _STATE["forced"] = forced_cfg()
    if table is None:
        entry = profiles.card_entry("dit_gemm")[1]
        if entry is None and forced is None:
            return False                                 # no tiles measured for this capability: cuBLAS as before
        table = table_for(entry, device_cores())
    if not (SB._STATE.get("installed") and DA._STATE.get("installed")):
        _STATE["skipped"] = "needs SAMPLER_BF16 and DATTN"
        print(f"{PREFIX} EXTRA dit_gemm not installed: {_STATE['skipped']}", flush=True)
        return False
    _STATE["table"] = table
    limit = _STATE["max_tokens"] = max_tokens()
    interpret = xcfg.get("DITGEMM_INTERPRET", "0") == "1"            # CPU tests only
    product = {kind: make_product(kind, table, forced, interpret) for kind in GEMMS}
    glu = make_glu(table) if table.get("glu") else None
    LOW = jnp.bfloat16
    foreign = getattr(SB, "_foreign_ada", lambda gc, atom: False)
    prev_sa, prev_azi, prev_tb = DT.self_attention, DT.adaptive_zero_init, DT.transition_block

    alive = _STATE["alive"] = {"on": True}       # this install's switch: a wrapper an uninstall could not remove stays off for good

    def active(x, dtype) -> bool:
        """A [tokens, channels] row block of the sampler's token stream (one sample under vmap) within the size bound."""
        return alive["on"] and SB._STATE["depth"] > 0 and x.ndim == 2 and x.dtype == dtype and int(x.shape[0]) <= limit

    def plain_model(global_config) -> bool:
        """AlphaFold 3, OpenFold3 or OpenBind 0 weights: the block this module transcribes. The ColabFold tree's other models change it."""
        return compat.model_name(global_config) in PLAIN_MODELS and not foreign(global_config, False)

    # the ColabFold tree's self_attention takes these; at these values it is the AlphaFold 3 block
    sa_defaults = {"kq_norm": False, "gate_bias": 0.0, "use_gating_query": True, "project_output": True, "rope": None}

    def self_attention(x, mask, pair_logits, config, global_config, single_cond=None, name="", **kwargs):
        # dattn's self_attention with the four projections of the normalised activations as one product.
        variant = any(k not in sa_defaults or (v is not sa_defaults[k] and v != sa_defaults[k]) for k, v in kwargs.items())
        if (variant or single_cond is None or not active(x, jnp.float32) or str(name).startswith("single_attention")
                or not plain_model(global_config)):
            return prev_sa(x, mask, pair_logits, config, global_config, single_cond=single_cond, name=name, **kwargs)
        channels = x.shape[-1]
        heads = config.num_head
        key_dim = (config.key_dim if config.key_dim is not None else channels) // heads
        value_dim = (config.value_dim if config.value_dim is not None else channels) // heads
        widths = (heads * key_dim, heads * key_dim, heads * value_dim, heads * value_dim)
        xn = compat.call_native(DT.adaptive_layernorm, x, single_cond, name=name, global_config=global_config)
        if xn.dtype != LOW:
            raise NotImplementedError("dit_gemm: SAMPLER_BF16 did not hand on bf16 activations")
        wq, bq = hm.haiku_linear_get_params(xn, num_output=(heads, key_dim), use_bias=True, name=f"{name}q_projection")
        wk, _ = hm.haiku_linear_get_params(xn, num_output=(heads, key_dim), name=f"{name}k_projection")
        wv, _ = hm.haiku_linear_get_params(xn, num_output=(heads, value_dim), name=f"{name}v_projection")
        wg, _ = hm.haiku_linear_get_params(xn, num_output=heads * value_dim, initializer="zeros", bias_init=1.0, name=f"{name}gating_query")
        y = product["qkvg"](xn, *(jnp.reshape(p, (channels, -1)).astype(LOW) for p in (wq, wk, wv, wg)))
        o1, o2, o3 = widths[0], widths[0] + widths[1], widths[0] + widths[1] + widths[2]
        q = jnp.reshape(y[:, :o1], (-1, heads, key_dim)) + bq.astype(LOW)
        k = jnp.reshape(y[:, o1:o2], (-1, heads, key_dim))
        v = jnp.reshape(y[:, o2:o3], (-1, heads, value_dim))
        gate_logits = y[:, o3:]
        weighted_avg = DA.attention_core(q, k, v, pair_logits, mask, key_dim, site="diffusion")
        if weighted_avg is None:
            weighted_avg = DA.stock_core(q, k, v, pair_logits, mask, key_dim, xn.dtype)
        weighted_avg = jnp.asarray(weighted_avg, dtype=xn.dtype)
        weighted_avg = jnp.reshape(weighted_avg, weighted_avg.shape[:-2] + (-1,))
        weighted_avg *= jax.nn.sigmoid(gate_logits)
        _STATE["traced"]["qkvg"] += 1
        return DT.adaptive_zero_init(weighted_avg, channels, single_cond, global_config, name)

    def adaptive_zero_init(x, num_channels, single_cond, global_config, name, project=True, atom=False, **kwargs):
        # SAMPLER_BF16's adaptive_zero_init with the output projection on the Pallas product.
        if (kwargs or not project or atom or "atom" in str(name) or single_cond is None or single_cond.dtype != jnp.float32
                or not active(x, LOW) or not plain_model(global_config)):
            return prev_azi(x, num_channels, single_cond, global_config, name, project=project, atom=atom, **kwargs)
        w, _ = hm.haiku_linear_get_params(x, num_output=num_channels, name=f"{name}transition2")
        output = product["trans" if str(name).endswith("ffw_") else "out"](x, w.astype(LOW))
        cond = hm.Linear(output.shape[-1], initializer="zeros", use_bias=True, bias_init=-2.0, name=f"{name}adaptive_zero_cond")(single_cond.astype(LOW))
        _STATE["traced"]["out"] += 1
        return jax.nn.sigmoid(cond) * output

    def transition_block(x, num_intermediate_factor, global_config, single_cond=None, use_glu_kernel=True, name="", **kwargs):
        # The stock transition block with the SwiGLU's tile from the table. The ColabFold tree adds ``atom`` and ``mask``
        # (OpenFold3's transition mask: the output times the token mask).
        if (glu is None or set(kwargs) - {"atom", "mask"} or kwargs.get("atom") or not use_glu_kernel or single_cond is None
                or "atom" in str(name) or not active(x, jnp.float32) or not plain_model(global_config)):
            return prev_tb(x, num_intermediate_factor, global_config, single_cond=single_cond, use_glu_kernel=use_glu_kernel, name=name, **kwargs)
        channels = x.shape[-1]
        hidden = num_intermediate_factor * channels
        xn = compat.call_native(DT.adaptive_layernorm, x, single_cond, name=f"{name}ffw_", global_config=global_config)
        weights, _ = hm.haiku_linear_get_params(xn, num_output=hidden * 2, initializer="relu", name=f"{name}ffw_transition1")
        c = glu(xn, jnp.reshape(weights, (len(weights), 2, hidden)))
        _STATE["traced"]["glu"] += 1
        output = DT.adaptive_zero_init(c, channels, single_cond, global_config, f"{name}ffw_")
        if kwargs.get("mask") is not None:
            output = output * kwargs["mask"][..., None].astype(output.dtype)
        return output

    _STATE["stock"] = (DT, prev_sa, prev_azi, prev_tb, self_attention, adaptive_zero_init, transition_block)
    DT.self_attention, DT.adaptive_zero_init, DT.transition_block = self_attention, adaptive_zero_init, transition_block
    _STATE["installed"] = True
    return True


def uninstall() -> None:
    if not _STATE["installed"]:
        return
    DT, prev_sa, prev_azi, prev_tb, sa, azi, tb = _STATE["stock"]
    if DT.transition_block is tb:
        DT.transition_block = prev_tb
    if DT.self_attention is sa:
        DT.self_attention = prev_sa
    if DT.adaptive_zero_init is azi:
        DT.adaptive_zero_init = prev_azi
    _STATE["alive"]["on"] = False        # a wrapper that something else wrapped stays in the chain and passes every call on
    _STATE["installed"] = False


def report() -> dict:
    """``served``: ``<product>:<rows>:<tile | cublas>`` -> traces. Under ``jax.vmap`` the product is traced once for a single sample
    as well (rows = tokens); the call in the compiled program is the folded one (rows = samples x tokens)."""
    return {"installed": _STATE["installed"], "forced": _STATE["forced"], "max_tokens": _STATE["max_tokens"], **_STATE["traced"],
            "served": dict(_STATE["served"]), "aside": dict(_STATE["aside"]), "skipped": _STATE["skipped"]}
