"""DIT_ROWSHARED: the diffusion transformer's attention on the row-shared kernel, with the pair bias kept in float32.

The diffusion transformer attends over the tokens with one pair bias [H, N, N] shared by the 5 diffusion samples (16 heads, head dim 48,
200 steps x 24 blocks per seed). The kit serves it with tokamax's Pallas-Triton flash attention at its default tile (64 x 64, 4 warps, 2 stages
on every card and at every size), one program per (head, query block, sample): every sample reads the whole bias again, and the bias is float32
in the model (1 GB at 4096 tokens). On a bandwidth-bound card that kernel runs at a fraction of the card's matmul rate (NVIDIA GB10: 33 ms per
call at 4096 tokens, 8 TFLOPS, 6 % of a seed).

Here the same attention goes through the row-shared kernel that serves the triangle attention (``rowshared_flash_pallas``: the bias tile is
shared by the batch rows, the launch order ``grouped`` keeps the samples of one (head, query block) together so they hit the bias in cache).
The head dim is zero-padded to the next power of two (48 -> 64: exact, zero columns add nothing to q.k and the padded output columns are dropped),
the bias is NOT rounded to bf16 (the kernel adds the float32 tile to its float32 logits), the softmax statistics stay float32. Measured on the GB10
against tokamax's default: 1.9x at 1024, 3.1x at 2048, 3.0x at 4096 tokens per call, and a smaller error against a float32 reference (0.0080 against
0.0089 at 1024 tokens). Not bit-identical to tokamax (another key-block summation order); the same numerical class.

Only the diffusion site of the fast / big tier words is rerouted (provider kind ``af3_dit``, layout BSHD, forward, bf16, a shared bias, a key mask);
every other call, and a size the tile does not divide, goes to the provider's own row and is counted.

  AF3_FASTER_LAUNCH_DITATTN  rows=1,bq=64,bk=32,num_warps=4,num_stages=2[,group_rows=32]   (default; GPU profile setting)
  AF3_FASTER_DIT_MIN_TOKENS  0   smallest token count the kernel serves; below it the provider's own row runs (GPU profile setting:
                                 640 on compute capability 12.1, where the lever is on by default and gives nothing below that size)
  AF3_FASTER_DITATTN_RAGGED  0   1: a token count the query or key block does not divide is served too (the kernel masks the loads and
                                 stores of its short last block, as it does for the triangle attention); 0: such a size goes to the
                                 provider's own row. Token buckets between multiples of 64 only (GPU profile setting).
"""
from __future__ import annotations

from af3_faster.extra import config as xcfg

_STATE = {"installed": False, "served": 0, "vmapped": 0, "ragged": 0, "aside": {}, "cfg": None, "min_tokens": 0}
_DEFAULT = {"rows": 1, "bq": 64, "bk": 32, "num_warps": 4, "num_stages": 2, "group_rows": 32}
_ARM = "rowshared@dit"
_TIER_WORDS = ("fast", "big")


def launch_cfg() -> dict:
    """The launch configuration: the defaults overridden by ``LAUNCH_DITATTN`` (tile / warps / stages / rows per program / launch grouping)."""
    def positive(values):
        bad = {k: v for k, v in values.items() if k in _DEFAULT and v < 1}
        if bad:
            raise ValueError(f"af3-faster: LAUNCH_DITATTN needs positive numbers, got {bad}")

    cfg = dict(_DEFAULT)
    cfg.update({k: v for k, v in xcfg.launch("DITATTN", check=positive).items() if k in cfg})
    return cfg


def parse_min_tokens(raw) -> int:
    """A whole, non-negative number of tokens (``"640"``, ``"640.0"``; empty is 0); raises ``ValueError`` naming DIT_MIN_TOKENS otherwise."""
    raw = str(raw or "0").strip()
    try:
        value = float(raw)
        if value < 0 or value != int(value):
            raise ValueError
    except ValueError:
        raise ValueError(f"af3-faster: DIT_MIN_TOKENS must be a whole number of tokens, got {raw!r} "
                         "(to switch the lever off, leave dit_rowshared out of AF3_FASTER_EXTRA)") from None
    return int(value)


def min_tokens() -> int:
    """``DIT_MIN_TOKENS``: the smallest token count the lever serves (the count itself included); empty or unset is 0. A malformed
    value in the environment is reported and the GPU profile's is used."""
    return xcfg.resolve("DIT_MIN_TOKENS", parse_min_tokens, "0")


def ragged() -> bool:
    """``DITATTN_RAGGED``: a token count the query / key block does not divide is served with the short last block masked."""
    return xcfg.get("DITATTN_RAGGED", "0") == "1"


def _aside(reason: str) -> None:
    _STATE["aside"][reason] = _STATE["aside"].get(reason, 0) + 1


def install() -> bool:
    if _STATE["installed"]:
        return True
    import jax.numpy as jnp
    from af3_faster._core.kernels.pallas import serve as PS
    from af3_faster.extra import rowshared_bshd as RB

    import jax
    from jax import custom_batching

    cfg = launch_cfg()
    interpret = xcfg.get("DIT_ROWSHARED_INTERPRET", "0") == "1"           # CPU tests only
    stock = PS.attention
    least = min_tokens()
    _STATE["cfg"] = cfg
    _STATE["min_tokens"] = least

    def plain(q, k, v, bias, kmask, scale):
        return RB.rowshared_attention_bshd(q, k, v, bias, kmask, sm_scale=scale, bq=cfg["bq"], bk=cfg["bk"], num_warps=cfg["num_warps"],
                                           num_stages=cfg["num_stages"], rows=cfg["rows"], order="grouped", group_rows=cfg["group_rows"],
                                           keep_bias_dtype=True, interpret=interpret)

    # The diffusion head is vectorised over its 5 samples with jax.vmap, so the model hands this function ONE sample at a time (batch 1) and
    # JAX's batching rule for a Pallas call appends the sample axis as the slowest grid dimension: the samples that share a pair-bias tile are
    # scheduled far apart and each re-reads the whole bias (29 ms per call at 4096 tokens on the GB10 against 7.4 ms with the samples side by side).
    # The custom batching rule below folds the vmapped axis into the kernel's batch rows instead, where the 'grouped' launch order keeps the
    # samples of one (head, query block) together. A vmapped bias (one per sample) takes JAX's own rule.
    cores = {}

    def core_for(scale: float):
        """The batching-aware attention function for one (static) logit scale."""
        if scale in cores:
            return cores[scale]

        @custom_batching.custom_vmap
        def core(q, k, v, bias, kmask):
            return plain(q, k, v, bias, kmask, scale)

        @core.def_vmap
        def core_vmap(axis_size, in_batched, q, k, v, bias, kmask):
            qb, kb, vb, bb, mb = in_batched
            if bb or not (qb and kb and vb):
                axes = tuple(0 if b else None for b in in_batched)
                return jax.vmap(lambda *a: plain(*a, scale), in_axes=axes)(q, k, v, bias, kmask), True
            S, B0 = q.shape[0], q.shape[1]
            flat = lambda x: x.reshape((S * B0,) + x.shape[2:])
            mask = kmask if mb else jnp.broadcast_to(kmask, (S,) + kmask.shape)
            o = plain(flat(q), flat(k), flat(v), bias, flat(mask), scale)
            _STATE["vmapped"] += 1
            return o.reshape((S, B0) + o.shape[1:]), True

        cores[scale] = core
        return core

    def attention(q, k, v, bias, key_mask, scale, *args, **kw):
        if not _STATE["installed"] or kw.get("kind") != "af3_dit" or kw.get("word") not in _TIER_WORDS:
            return stock(q, k, v, bias, key_mask, scale, *args, **kw)
        if kw.get("layout") != "BSHD" or kw.get("direction") != "fwd" or q.ndim != 4 or bias is None or bias.ndim != 3 or key_mask is None:
            _aside("form"); return stock(q, k, v, bias, key_mask, scale, *args, **kw)
        if q.dtype != jnp.bfloat16:
            _aside("dtype"); return stock(q, k, v, bias, key_mask, scale, *args, **kw)
        B, N, H, D = q.shape
        if N < least:                                                     # DIT_MIN_TOKENS itself is served
            _aside("below_min"); return stock(q, k, v, bias, key_mask, scale, *args, **kw)
        short = bool(N % cfg["bq"] or N % cfg["bk"])                      # the last query / key block is short: masked under DITATTN_RAGGED
        if (short and not ragged()) or D < 16 or v.shape[-1] != D:
            _aside("shape"); return stock(q, k, v, bias, key_mask, scale, *args, **kw)
        Dp = 1 << (D - 1).bit_length()                                    # next power of two (48 -> 64); zero columns are exact
        pad = ((0, 0), (0, 0), (0, 0), (0, Dp - D))
        qp, kp, vp = (x if Dp == D else jnp.pad(x, pad) for x in (q, k, v))
        if not isinstance(scale, (int, float)):                           # the kernel needs the scale as a static number
            _aside("scale"); return stock(q, k, v, bias, key_mask, scale, *args, **kw)
        try:
            o = core_for(float(scale))(qp, kp, vp, bias, key_mask)
        except Exception as e:  # noqa: BLE001 - a refusal while tracing (index space, shape rule): the provider's own row serves this call
            _aside("refused:" + type(e).__name__); return stock(q, k, v, bias, key_mask, scale, *args, **kw)
        _STATE["served"] += 1
        _STATE["ragged"] += int(short)
        key = f"served:attention:{_ARM}"
        PS.COUNTS[key] = PS.COUNTS.get(key, 0) + 1                        # the DATTN census reads the arm of the call from these counters
        return o[..., :D]

    attention._af3_faster_dit = True
    attention._stock = stock
    PS.attention = attention
    _STATE["installed"] = True
    return True


def uninstall() -> None:
    """Put the provider's own function back (tests)."""
    if not _STATE["installed"]:
        return
    from af3_faster._core.kernels.pallas import serve as PS
    if getattr(PS.attention, "_af3_faster_dit", False):
        PS.attention = PS.attention._stock
    # otherwise something wrapped the provider after this lever: the wrapper stays in the chain and passes every call on (installed is False)
    _STATE.update(installed=False, served=0, vmapped=0, ragged=0, aside={}, cfg=None, min_tokens=0)


def report() -> dict:
    """``served``: attention calls traced onto the kernel; ``vmapped``: of those, batching rules that folded a vmapped sample axis into the
    kernel's rows; ``ragged``: of the served calls, those at a token count the blocks do not divide (``DITATTN_RAGGED``)."""
    return {"installed": _STATE["installed"], "served": _STATE["served"], "vmapped": _STATE["vmapped"], "ragged": _STATE["ragged"], "aside": dict(_STATE["aside"]),
            "cfg": dict(_STATE["cfg"] or {}), "min_tokens": _STATE["min_tokens"]}
