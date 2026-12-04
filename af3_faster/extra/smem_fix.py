"""Shared-memory cap for tokamax's Triton gated-linear-unit default tile (fixes N=64 on 99 KiB GPUs).

``PallasTritonGatedLinearUnit._get_heuristics_config`` picks (block_m, block_n, block_k, num_stages=4) from the row count m. For
m <= 64 and n >= 512 in float32 it picks block_n = 256 (halved to 128 per RHS), i.e. 3 x (32*32 + 2*32*128) x 4 B = 110,592 B of
shared memory, which does not launch on cards with a 99 KiB per-block limit (RTX 4090 / 5090: "Shared memory size limit exceeded:
requested 110592, available: 101376"). That is the float32 single-track transition at 64 tokens, the smallest bucket. Here the number of
pipeline stages is lowered until the estimate fits. ``num_stages`` only changes memory pipelining; the tile shape and the K loop (block_k)
are untouched, so the accumulation order, and the result, are those of the original tile. Other shapes and cards are not changed.
``AF3_FASTER_SMEM_LIMIT`` (bytes, default 101376; 0 disables).
"""
from __future__ import annotations

import dataclasses

from af3_faster.extra import config as xcfg

_STATE = {"installed": False, "capped": 0}


def install() -> bool:
    if _STATE["installed"]:
        return True
    limit = int(xcfg.get("SMEM_LIMIT", "101376"))
    if limit <= 0:
        return False
    from tokamax._src.ops.gated_linear_unit import pallas_triton as P

    cls = P.PallasTritonGatedLinearUnit
    stock = cls._get_heuristics_config

    def _get_heuristics_config(self, ba):
        cfg = stock(self, ba)
        try:
            x = ba.args[0]
            isz = x.dtype.itemsize
            stages = cfg.num_stages
            est = lambda s: (s - 1) * (cfg.block_m * cfg.block_k + 2 * cfg.block_k * cfg.block_n) * isz   # noqa: E731
            while stages > 2 and est(stages) > limit:
                stages -= 1
            if stages != cfg.num_stages:
                _STATE["capped"] += 1
                cfg = dataclasses.replace(cfg, num_stages=stages)
        except Exception:  # noqa: BLE001  (never break the stock heuristic)
            pass
        return cfg

    cls._get_heuristics_config = _get_heuristics_config
    _STATE["installed"] = True
    return True


def report() -> dict:
    return dict(_STATE)
