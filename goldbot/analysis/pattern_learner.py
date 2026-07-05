"""Adaptive candlestick-pattern learner.

Instead of hardcoding which of the 61 patterns "work" (which overfits to one
account/instrument), the agent LEARNS each pattern's forward edge per symbol
from recent market data, stores it, and refreshes it periodically. The
price-action vote then weights every pattern by its CURRENT learned edge, so:

  * all 61 patterns are always available
  * the agent decides which matter for each instrument, from data
  * it adapts as markets change — and re-learns automatically on a new (e.g.
    real) account from that account's own history

This is online statistical recalibration, not deep RL — the right, robust form
of "learning" for noisy price data. Profile persists to pattern_edges.json.
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

_PROFILE_PATH = "pattern_edges.json"
EDGE_SCALE = 0.20          # forward-% edge that maps to full weight
MIN_SIGNALS = 15           # need this many occurrences to trust a pattern
_CACHE: dict[str, Any] = {"mtime": 0.0, "data": {}}


def _talib():
    try:
        import talib
        return talib
    except Exception:
        return None


def learn_pattern_edges(
    connector,
    symbols: list[str],
    tf: str = "H1",
    bars: int = 1000,
    fwd: int = 8,
    path: str | Path = _PROFILE_PATH,
) -> dict[str, Any]:
    """Measure every pattern's forward edge per symbol and persist the profile.

    Returns {symbol: {pattern_func: {edge, win_rate, signals}}} plus a "_global"
    aggregate used as a fallback for symbols with thin data.
    """
    talib = _talib()
    if talib is None:
        return {}
    funcs = talib.get_function_groups()["Pattern Recognition"]
    profile: dict[str, Any] = {}
    glob: dict[str, dict] = {f: {"signals": 0, "wins": 0, "sum": 0.0} for f in funcs}

    for sym in symbols:
        try:
            candles = connector.get_candles(sym, tf, bars)
        except Exception:
            continue
        if not candles or len(candles) < 100:
            continue
        o = np.array([c["open"] for c in candles], dtype=float)
        h = np.array([c["high"] for c in candles], dtype=float)
        low = np.array([c["low"] for c in candles], dtype=float)
        c = np.array([c["close"] for c in candles], dtype=float)
        n = len(c)
        sym_stat: dict[str, dict] = {}
        for f in funcs:
            try:
                res = np.asarray(getattr(talib, f)(o, h, low, c))[: n - fwd]
            except Exception:
                continue
            idx = np.nonzero(res)[0]
            if idx.size == 0:
                continue
            # forward % return in the pattern's own direction (vectorised)
            fwd_ret = (c[idx + fwd] - c[idx]) / c[idx] * 100.0
            signed = np.where(res[idx] > 0, fwd_ret, -fwd_ret)
            sig = int(signed.size)
            wins = int((signed > 0).sum())
            ssum = float(signed.sum())
            g = glob[f]
            g["signals"] += sig
            g["wins"] += wins
            g["sum"] += ssum
            if sig >= MIN_SIGNALS:
                sym_stat[f] = {
                    "edge": round(ssum / sig, 4),
                    "win_rate": round(wins / sig, 3),
                    "signals": sig,
                }
        if sym_stat:
            profile[sym.upper()] = sym_stat

    profile["_global"] = {
        f: {"edge": round(g["sum"] / g["signals"], 4),
            "win_rate": round(g["wins"] / g["signals"], 3),
            "signals": g["signals"]}
        for f, g in glob.items() if g["signals"] >= MIN_SIGNALS
    }
    profile["_updated"] = time.time()
    try:
        Path(path).write_text(json.dumps(profile, indent=2), encoding="utf-8")
        n_learned = sum(len(v) for k, v in profile.items() if not k.startswith("_"))
        logger.info(
            "Pattern learner: refreshed edges for %d symbols (%d per-symbol pattern "
            "stats, %d global) -> %s",
            len([k for k in profile if not k.startswith("_")]),
            n_learned, len(profile.get("_global", {})), path,
        )
    except Exception as exc:
        logger.debug("Could not persist pattern profile: %s", exc)
    return profile


def load_pattern_edges(path: str | Path = _PROFILE_PATH) -> dict[str, Any]:
    """Cached load of the learned profile. {} if it doesn't exist yet."""
    p = Path(path)
    if not p.exists():
        return {}
    try:
        mtime = p.stat().st_mtime
        if _CACHE["mtime"] == mtime:
            return _CACHE["data"]
        data = json.loads(p.read_text(encoding="utf-8"))
        _CACHE.update({"mtime": mtime, "data": data})
        return data
    except Exception:
        return {}


def pattern_weight(symbol: str | None, func_name: str, edges: dict[str, Any]) -> float:
    """Weight in [0,1] for a pattern, from its LEARNED edge.

    No profile yet  -> 1.0 (all patterns count equally; fresh-account default).
    Learned +edge   -> scaled 0..1 by edge strength.
    Learned <=0     -> 0.0 (the agent learned it doesn't work here — skip it).
    Untested        -> 0.5 (neutral until enough data).
    """
    if not edges:
        return 1.0
    sym_tbl = (edges.get((symbol or "").upper()) or {}) if symbol else {}
    e = sym_tbl.get(func_name) or edges.get("_global", {}).get(func_name)
    if e is None:
        return 0.5
    edge = float(e.get("edge", 0.0))
    if edge <= 0:
        return 0.0
    return float(min(edge / EDGE_SCALE, 1.0))
