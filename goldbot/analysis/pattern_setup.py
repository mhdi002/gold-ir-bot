"""Pattern-primary, indicator-confirmation trade setups.

This is the price-action methodology the user asked for: the candlestick / chart
PATTERN is the trigger and defines the trade geometry (entry, stop, target);
INDICATORS are only a confirmation gate that approves or vetoes the setup.

Flow per pattern:
  1. detect the pattern at a meaningful location (support / resistance)
  2. require a confirmation candle (closes in the trade direction, real body)
  3. derive ENTRY, STOP-LOSS and TAKE-PROFIT from the pattern's own geometry
  4. ask the indicators to CONFIRM (trend / momentum agree) — approve or reject

Returns the single best confirmed setup, or None. Pure price/volume logic; no
dependence on the averaged score. TA-Lib optional (falls back to manual checks).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

try:
    import ta as _ta
except Exception:
    _ta = None
try:
    import talib as _talib
except Exception:
    _talib = None


@dataclass
class PatternSetup:
    pattern: str
    direction: str            # BUY | SELL
    entry: float
    stop_loss: float
    take_profit: float
    rr: float
    confirmations: list[str] = field(default_factory=list)
    rejections: list[str] = field(default_factory=list)
    confirmed: bool = False
    confidence: float = 0.0

    def as_dict(self) -> dict:
        return {
            "pattern": self.pattern, "direction": self.direction,
            "entry": round(self.entry, 5), "stop_loss": round(self.stop_loss, 5),
            "take_profit": round(self.take_profit, 5), "rr": round(self.rr, 2),
            "confirmed": self.confirmed, "confidence": round(self.confidence, 2),
            "confirmations": self.confirmations, "rejections": self.rejections,
        }


# --------------------------------------------------------------------------- #
#  Support / resistance + swing helpers                                        #
# --------------------------------------------------------------------------- #

def _swing_levels(h: np.ndarray, low: np.ndarray, k: int = 3) -> tuple[list[int], list[int]]:
    """Indices of swing highs and swing lows (local extrema with k bars each side)."""
    highs, lows = [], []
    for i in range(k, len(h) - k):
        if h[i] == max(h[i - k:i + k + 1]):
            highs.append(i)
        if low[i] == min(low[i - k:i + k + 1]):
            lows.append(i)
    return highs, lows


def _near(a: float, b: float, tol: float) -> bool:
    return abs(a - b) <= tol


def _sr_levels(h: np.ndarray, low: np.ndarray, atr: float,
               lookback: int = 120, min_touches: int = 2) -> list[tuple[float, int]]:
    """Real horizontal support/resistance: cluster swing highs & lows into price
    zones and keep only those TOUCHED >= min_touches times. Returns
    [(level_price, touch_count)] — the more touches, the stronger the level.
    This is proper S/R (a tested level), not just 'near the recent extreme'.
    """
    hi_idx, lo_idx = _swing_levels(h, low, k=3)
    n = len(h)
    pts = sorted(
        [float(h[i]) for i in hi_idx if i >= n - lookback]
        + [float(low[i]) for i in lo_idx if i >= n - lookback]
    )
    if not pts:
        return []
    tol = 0.6 * atr
    # Density-seeded clustering: start each cluster from the point with the
    # most neighbours within tol (the densest part of a level), not from the
    # lowest sorted point. Greedy-from-lowest fragmented strong levels whose
    # touches spread wider than tol around the true centre.
    neigh = [sum(1 for q in pts if abs(q - p) <= tol) for p in pts]
    order = sorted(range(len(pts)), key=lambda i: neigh[i], reverse=True)
    levels: list[tuple[float, int]] = []
    used = [False] * len(pts)
    for i in order:
        if used[i]:
            continue
        center = pts[i]
        cluster = [q for j, q in enumerate(pts) if not used[j] and abs(q - center) <= tol]
        for j, q in enumerate(pts):
            if not used[j] and abs(q - center) <= tol:
                used[j] = True
        if len(cluster) >= min_touches:
            levels.append((sum(cluster) / len(cluster), len(cluster)))
    # Merge any residual clusters whose centres ended up within tol of each other.
    levels.sort()
    merged: list[tuple[float, int]] = []
    for lvl, t in levels:
        if merged and abs(lvl - merged[-1][0]) <= tol:
            p_lvl, p_t = merged[-1]
            tot = p_t + t
            merged[-1] = ((p_lvl * p_t + lvl * t) / tot, tot)
        else:
            merged.append((lvl, t))
    return merged


def _at_sr(price: float, levels: list[tuple[float, int]], tol: float) -> tuple[float, int] | None:
    """Is `price` at a real (multi-touch) S/R level? Returns (level, touches) or None."""
    best = None
    for lvl, touches in levels:
        if abs(price - lvl) <= tol:
            if best is None or touches > best[1]:
                best = (lvl, touches)
    return best


def _prior_trend(c: np.ndarray, i: int, lb: int = 10) -> int:
    """Trend of the bars LEADING INTO bar i. +1 up, -1 down, 0 flat.

    Nison requires this for reversal candles: a hammer is only a hammer after a
    DECLINE (the same shape after a rally is a bearish hanging man); engulfing
    needs a clearly definable trend (criterion #1). So prior trend is part of
    the pattern's identity, not an add-on.
    """
    j = max(0, i - lb)
    if i - j < 3:
        return 0
    move = c[i] - c[j]
    # Threshold scaled to the market's own volatility: a real trend must net
    # at least ~2.5 typical daily moves over the window. A fixed 0.3% is noise
    # for an asset whose daily range is ~2% — it labelled everything a trend.
    seg = np.abs(np.diff(c[j:i + 1]))
    typ = float(np.median(seg)) if len(seg) else 0.0
    thr = max(2.5 * typ, 0.003 * max(abs(c[j]), 1e-9))
    if move < -thr:
        return -1
    if move > thr:
        return 1
    return 0


# --------------------------------------------------------------------------- #
#  Indicator confirmation gate                                                 #
# --------------------------------------------------------------------------- #

def _confirm(df: pd.DataFrame, direction: str) -> tuple[list[str], list[str]]:
    """Indicators APPROVE or VETO the setup. Returns (confirmations, rejections)."""
    confirms: list[str] = []
    rejects: list[str] = []
    if _ta is None or len(df) < 40:
        return confirms, rejects
    close = df["close"]
    try:
        rsi = float(_ta.momentum.RSIIndicator(close, 14).rsi().iloc[-1])
        macd = _ta.trend.MACD(close)
        hist = macd.macd_diff()
        hist_now, hist_prev = float(hist.iloc[-1]), float(hist.iloc[-2])
        ema20 = float(_ta.trend.EMAIndicator(close, 20).ema_indicator().iloc[-1])
        ema50 = float(_ta.trend.EMAIndicator(close, 50).ema_indicator().iloc[-1])
        price = float(close.iloc[-1])
    except Exception:
        return confirms, rejects

    if direction == "BUY":
        # RSI: at deeply oversold levels the RSI itself is strong evidence of
        # exhaustion at support. MACD lag at bottoms is structural, not a veto.
        if rsi < 30:
            confirms.append(f"RSI {rsi:.0f} — deeply oversold (exhaustion at support)")
            confirms.append("extreme oversold favors mean-reversion bounce")
            # do NOT apply MACD veto — it is always lagging at a bottom
        elif rsi < 45:
            confirms.append(f"RSI {rsi:.0f} — room to rise")
            if hist_now > hist_prev:
                confirms.append("MACD momentum turning up")
            else:
                rejects.append("MACD momentum falling")
        elif rsi > 70:
            rejects.append(f"RSI {rsi:.0f} overbought — not a support bounce")
        else:  # 45–70
            if hist_now > hist_prev:
                confirms.append("MACD momentum turning up")
            else:
                rejects.append("MACD momentum falling")
        if price >= ema20 or ema20 >= ema50:
            confirms.append("price/EMA structure supportive")
    else:  # SELL
        # Symmetric: at deeply overbought tops MACD still rising is structural lag.
        if rsi > 70:
            confirms.append(f"RSI {rsi:.0f} — deeply overbought (exhaustion at resistance)")
            confirms.append("extreme overbought favors mean-reversion correction")
            # do NOT apply MACD veto at a top
        elif rsi > 55:
            confirms.append(f"RSI {rsi:.0f} — room to fall")
            if hist_now < hist_prev:
                confirms.append("MACD momentum turning down")
            else:
                rejects.append("MACD momentum rising")
        elif rsi < 30:
            rejects.append(f"RSI {rsi:.0f} oversold — not a resistance rejection")
        else:  # 30–55
            if hist_now < hist_prev:
                confirms.append("MACD momentum turning down")
            else:
                rejects.append("MACD momentum rising")
        if price <= ema20 or ema20 <= ema50:
            confirms.append("price/EMA structure bearish")
    return confirms, rejects


def _finalize(setup: PatternSetup, df: pd.DataFrame, min_rr: float = 1.5) -> PatternSetup | None:
    """Attach indicator confirmation and decide approval. None if RR too low."""
    risk = abs(setup.entry - setup.stop_loss)
    reward = abs(setup.take_profit - setup.entry)
    if risk <= 0:
        return None
    setup.rr = reward / risk
    if setup.rr < min_rr:
        return None
    setup.confirmations, setup.rejections = _confirm(df, setup.direction)
    # PATTERN triggers; INDICATORS approve. Need >=2 confirms and no veto.
    setup.confirmed = len(setup.confirmations) >= 2 and len(setup.rejections) == 0
    setup.confidence = min(0.55 + 0.12 * len(setup.confirmations), 0.9) if setup.confirmed else 0.0
    return setup


# --------------------------------------------------------------------------- #
#  Candle helpers                                                              #
# --------------------------------------------------------------------------- #

def _body(o, c):
    return abs(c - o)


def _real_body_close(df: pd.DataFrame, direction: str) -> bool:
    """Confirmation candle: closes in the trade direction with a real body."""
    o, c = float(df["open"].iloc[-1]), float(df["close"].iloc[-1])
    h, low = float(df["high"].iloc[-1]), float(df["low"].iloc[-1])
    rng = max(h - low, 1e-9)
    body_frac = _body(o, c) / rng
    if direction == "BUY":
        return c > o and body_frac >= 0.4
    return c < o and body_frac >= 0.4


# --------------------------------------------------------------------------- #
#  Pattern detectors → setups (entry / SL / TP from geometry)                  #
# --------------------------------------------------------------------------- #

def _hammer_at_support(df, o, h, low, c, atr, sr_tol):
    """Hammer/Takuri at support + green confirmation → BUY. SL below low, TP 2R."""
    i = len(c) - 2  # the pattern bar (confirmation is the last bar)
    if i < 1:
        return None
    rng = h[i] - low[i]
    if rng <= 0:
        return None
    lower_wick = min(o[i], c[i]) - low[i]
    upper_wick = h[i] - max(o[i], c[i])
    # Nison: long lower shadow 2-3x the real body, little/no upper shadow.
    is_hammer = lower_wick >= 2 * _body(o[i], c[i]) and upper_wick <= 0.3 * rng
    if not is_hammer:
        return None
    if _prior_trend(c, i) >= 0:                         # Nison: must follow a DECLINE
        return None
    levels = _sr_levels(h[:i + 1], low[:i + 1], atr)    # real multi-touch support
    if _at_sr(low[i], levels, sr_tol) is None:
        return None
    if not _real_body_close(df, "BUY"):                # confirmation candle
        return None
    entry = c[-1]
    sl = low[i] - 0.2 * atr
    tp = entry + 2.2 * (entry - sl)
    return PatternSetup("hammer_at_support", "BUY", entry, sl, tp, 0)


def _shooting_star_at_resistance(df, o, h, low, c, atr, sr_tol):
    """Shooting star at resistance + red confirmation → SELL."""
    i = len(c) - 2
    if i < 1:
        return None
    rng = h[i] - low[i]
    if rng <= 0:
        return None
    upper_wick = h[i] - max(o[i], c[i])
    lower_wick = min(o[i], c[i]) - low[i]
    # Nison: long upper shadow 2-3x the body, little/no lower shadow.
    is_star = upper_wick >= 2 * _body(o[i], c[i]) and lower_wick <= 0.3 * rng
    if not is_star:
        return None
    if _prior_trend(c, i) <= 0:                         # Nison: must follow a RALLY
        return None
    levels = _sr_levels(h[:i + 1], low[:i + 1], atr)    # real multi-touch resistance
    if _at_sr(h[i], levels, sr_tol) is None:
        return None
    if not _real_body_close(df, "SELL"):
        return None
    entry = c[-1]
    sl = h[i] + 0.2 * atr
    tp = entry - 2.2 * (sl - entry)
    return PatternSetup("shooting_star_at_resistance", "SELL", entry, sl, tp, 0)


def _engulfing_at_level(df, o, h, low, c, atr, sr_tol):
    """Bullish engulfing at support → BUY; bearish at resistance → SELL."""
    i = len(c) - 1
    if i < 1:
        return None
    # Nison's 3 criteria: (1) clear prior trend, (2) 2nd body engulfs 1st body,
    # (3) opposite colours. Bullish needs a prior DOWNtrend, bearish an UPtrend.
    bull = c[i] > o[i] and o[i] <= c[i - 1] and c[i] >= o[i - 1] and c[i - 1] < o[i - 1]
    bear = c[i] < o[i] and o[i] >= c[i - 1] and c[i] <= o[i - 1] and c[i - 1] > o[i - 1]
    trend = _prior_trend(c, i - 1)
    levels = _sr_levels(h[:i + 1], low[:i + 1], atr)    # real multi-touch S/R
    if bull and trend < 0 and _at_sr(low[i], levels, sr_tol):
        entry = c[i]
        sl = min(low[i], low[i - 1]) - 0.2 * atr
        tp = entry + 2.0 * (entry - sl)
        return PatternSetup("bullish_engulfing_at_support", "BUY", entry, sl, tp, 0)
    if bear and trend > 0 and _at_sr(h[i], levels, sr_tol):
        entry = c[i]
        sl = max(h[i], h[i - 1]) + 0.2 * atr
        tp = entry - 2.0 * (sl - entry)
        return PatternSetup("bearish_engulfing_at_resistance", "SELL", entry, sl, tp, 0)
    return None


def _double_bottom_top(df, o, h, low, c, atr, sr_tol):
    """Double bottom → BUY (SL below lows, TP = height projected). Double top → SELL."""
    highs, lows = _swing_levels(h, low, k=3)
    last = len(c) - 1
    # Double bottom: two recent swing lows at similar level, with a peak between.
    # Kirkpatrick: the two bottoms must be SEPARATED (>=4 bars) and the middle
    # peak must be meaningful (>=1×ATR above the bottoms) — otherwise adjacent
    # noise wiggles qualify. Entry only on a REAL neckline close-through.
    if len(lows) >= 2:
        l2, l1 = lows[-1], lows[-2]
        if (last - l2 <= 6 and l2 - l1 >= 4
                and _near(low[l1], low[l2], sr_tol * 1.5)):
            mids = h[l1:l2 + 1]
            neckline = float(mids.max()) if len(mids) else h[last]
            bottom = min(low[l1], low[l2])
            if neckline - bottom >= 1.0 * atr and c[last] > neckline:
                entry = c[last]
                sl = bottom - 0.2 * atr
                tp = neckline + (neckline - bottom)     # measured-move target
                return PatternSetup("double_bottom", "BUY", entry, sl, tp, 0)
    # Double top (symmetric rules)
    if len(highs) >= 2:
        h2, h1 = highs[-1], highs[-2]
        if (last - h2 <= 6 and h2 - h1 >= 4
                and _near(h[h1], h[h2], sr_tol * 1.5)):
            mids = low[h1:h2 + 1]
            neckline = float(mids.min()) if len(mids) else low[last]
            top = max(h[h1], h[h2])
            if top - neckline >= 1.0 * atr and c[last] < neckline:
                entry = c[last]
                sl = top + 0.2 * atr
                tp = neckline - (top - neckline)
                return PatternSetup("double_top", "SELL", entry, sl, tp, 0)
    return None


def _head_shoulders(df, o, h, low, c, atr, sr_tol):
    """Head & Shoulders → SELL; Inverse H&S → BUY. SL beyond right shoulder,
    TP = head-to-neckline height projected from the neckline break."""
    highs, lows = _swing_levels(h, low, k=3)
    last = len(c) - 1
    # H&S top: L shoulder < head > R shoulder, shoulders similar; neckline = lows between
    if len(highs) >= 3:
        ls, hd, rs = highs[-3], highs[-2], highs[-1]
        # Head must be PROMINENT: >=0.5×ATR above both shoulders. Without this
        # a "head" one tick above the shoulders qualified — pure noise.
        if (h[hd] - max(h[ls], h[rs]) >= 0.5 * atr
                and _near(h[ls], h[rs], sr_tol * 2) and last - rs <= 6):
            neck = min(low[ls:rs + 1])
            if c[last] < neck:                          # neckline broken down
                entry = c[last]
                sl = h[rs] + 0.2 * atr
                tp = neck - (h[hd] - neck)
                return PatternSetup("head_and_shoulders", "SELL", entry, sl, tp, 0)
    # Inverse H&S bottom (symmetric prominence rule)
    if len(lows) >= 3:
        ls, hd, rs = lows[-3], lows[-2], lows[-1]
        if (min(low[ls], low[rs]) - low[hd] >= 0.5 * atr
                and _near(low[ls], low[rs], sr_tol * 2) and last - rs <= 6):
            neck = max(h[ls:rs + 1])
            if c[last] > neck:                          # neckline broken up
                entry = c[last]
                sl = low[rs] - 0.2 * atr
                tp = neck + (neck - low[hd])
                return PatternSetup("inverse_head_and_shoulders", "BUY", entry, sl, tp, 0)
    return None


# --------------------------------------------------------------------------- #
#  Multi-candle REVERSAL candlesticks (TA-Lib detects, we add Nison context    #
#  + candle-based stop + 2R target). Bullish need a prior decline, bearish a   #
#  prior rally — Nison's defining rule.                                        #
# --------------------------------------------------------------------------- #

def _candle_setup(df, o, h, low, c, atr, name, talib_fn, direction, span=3):
    if _talib is None or len(c) < 6:
        return None
    try:
        res = getattr(_talib, talib_fn)(o, h, low, c)
    except Exception:
        return None
    if res[-1] == 0:                                   # pattern not on the last bar
        return None
    i = len(c) - 1
    pt = _prior_trend(c, i)
    if direction == "BUY" and pt >= 0:                 # bullish reversal needs a decline
        return None
    if direction == "SELL" and pt <= 0:                # bearish reversal needs a rally
        return None
    lo_pat = float(low[max(0, i - span):i + 1].min())
    hi_pat = float(h[max(0, i - span):i + 1].max())
    # Nison confluence: the reversal is stronger at a real (tested) S/R level —
    # bullish reversals at support, bearish at resistance.
    levels = _sr_levels(h[:i + 1], low[:i + 1], atr)
    sr_tol = 0.6 * atr
    edge = lo_pat if direction == "BUY" else hi_pat
    if _at_sr(edge, levels, sr_tol) is None:
        return None
    entry = float(c[-1])
    if direction == "BUY":
        sl = lo_pat - 0.2 * atr
        tp = entry + 2.0 * (entry - sl)
    else:
        sl = hi_pat + 0.2 * atr
        tp = entry - 2.0 * (sl - entry)
    return PatternSetup(name, direction, entry, sl, tp, 0)


def _morning_star(df, o, h, low, c, atr, sr):
    return _candle_setup(df, o, h, low, c, atr, "morning_star", "CDLMORNINGSTAR", "BUY")
def _evening_star(df, o, h, low, c, atr, sr):
    return _candle_setup(df, o, h, low, c, atr, "evening_star", "CDLEVENINGSTAR", "SELL")
def _piercing(df, o, h, low, c, atr, sr):
    return _candle_setup(df, o, h, low, c, atr, "piercing", "CDLPIERCING", "BUY", span=2)
def _dark_cloud(df, o, h, low, c, atr, sr):
    return _candle_setup(df, o, h, low, c, atr, "dark_cloud_cover", "CDLDARKCLOUDCOVER", "SELL", span=2)
def _three_soldiers(df, o, h, low, c, atr, sr):
    return _candle_setup(df, o, h, low, c, atr, "three_white_soldiers", "CDL3WHITESOLDIERS", "BUY")
def _three_crows(df, o, h, low, c, atr, sr):
    return _candle_setup(df, o, h, low, c, atr, "three_black_crows", "CDL3BLACKCROWS", "SELL")
def _harami_bull(df, o, h, low, c, atr, sr):
    s = _candle_setup(df, o, h, low, c, atr, "bullish_harami", "CDLHARAMI", "BUY", span=2)
    # CDLHARAMI returns +100 bullish only; direction already filtered by trend
    return s if (s and _talib and _talib.CDLHARAMI(o, h, low, c)[-1] > 0) else None
def _harami_bear(df, o, h, low, c, atr, sr):
    if _talib is None or _talib.CDLHARAMI(o, h, low, c)[-1] >= 0:
        return None
    return _candle_setup(df, o, h, low, c, atr, "bearish_harami", "CDLHARAMI", "SELL", span=2)


# --------------------------------------------------------------------------- #
#  CHART patterns with measured-move geometry                                  #
# --------------------------------------------------------------------------- #

def _ascending_triangle(df, o, h, low, c, atr, sr):
    """Flat resistance + rising lows; breakout up. TP = triangle height projected."""
    highs, lows = _swing_levels(h, low, k=2)
    last = len(c) - 1
    if len(highs) < 2 or len(lows) < 2:
        return None
    h2, h1 = highs[-1], highs[-2]
    l2, l1 = lows[-1], lows[-2]
    if last - min(h1, l1) < 10:                     # triangle needs real width
        return None
    resistance = max(h[h1], h[h2])
    if not _near(h[h1], h[h2], sr * 1.5):          # flat top
        return None
    if low[l2] <= low[l1]:                          # rising support
        return None
    if c[last] <= resistance + 0.05 * atr:          # breakout above
        return None
    entry = c[last]
    sl = low[l2] - 0.2 * atr
    tp = resistance + (resistance - low[l1])        # measured move
    return PatternSetup("ascending_triangle", "BUY", entry, sl, tp, 0)


def _descending_triangle(df, o, h, low, c, atr, sr):
    """Flat support + falling highs; breakdown. TP = height projected down."""
    highs, lows = _swing_levels(h, low, k=2)
    last = len(c) - 1
    if len(highs) < 2 or len(lows) < 2:
        return None
    h2, h1 = highs[-1], highs[-2]
    l2, l1 = lows[-1], lows[-2]
    if last - min(h1, l1) < 10:                     # triangle needs real width
        return None
    support = min(low[l1], low[l2])
    if not _near(low[l1], low[l2], sr * 1.5):       # flat bottom
        return None
    if h[h2] >= h[h1]:                              # falling resistance
        return None
    if c[last] >= support - 0.05 * atr:             # breakdown below
        return None
    entry = c[last]
    sl = h[h2] + 0.2 * atr
    tp = support - (h[h1] - support)
    return PatternSetup("descending_triangle", "SELL", entry, sl, tp, 0)


def _flag(df, o, h, low, c, atr, sr):
    """Bull/Bear flag: strong pole + tight counter-trend consolidation + breakout
    in the pole's direction. TP = pole height projected from the breakout."""
    last = len(c) - 1
    if last < 22:
        return None
    pole = c[last - 7] - c[last - 18]
    flag_hi = float(h[last - 7:last + 1].max())
    flag_lo = float(low[last - 7:last + 1].min())
    flag_rng = flag_hi - flag_lo
    if flag_rng <= 0 or flag_rng > 0.6 * abs(pole):  # flag must be tight vs pole
        return None
    if pole >= 2 * atr and c[last] > flag_hi - 0.05 * atr:        # bull flag breakout up
        entry = c[last]
        sl = flag_lo - 0.2 * atr
        tp = entry + abs(pole)
        return PatternSetup("bull_flag", "BUY", entry, sl, tp, 0)
    if pole <= -2 * atr and c[last] < flag_lo + 0.05 * atr:       # bear flag breakdown
        entry = c[last]
        sl = flag_hi + 0.2 * atr
        tp = entry - abs(pole)
        return PatternSetup("bear_flag", "SELL", entry, sl, tp, 0)
    return None


def _wedge(df, o, h, low, c, atr, sr):
    """Falling wedge → BUY (converging down-sloping lines, break up). Rising
    wedge → SELL. TP = wedge height at the widest point projected."""
    highs, lows = _swing_levels(h, low, k=2)
    last = len(c) - 1
    if len(highs) < 2 or len(lows) < 2:
        return None
    h2, h1 = highs[-1], highs[-2]
    l2, l1 = lows[-1], lows[-2]
    width0 = h[h1] - low[l1]
    # Falling wedge: lower highs AND lower lows, converging, then break above last high
    if h[h2] < h[h1] and low[l2] < low[l1] and (h[h2] - low[l2]) < width0 and c[last] > h[h2] + 0.05 * atr:
        entry = c[last]
        sl = low[l2] - 0.2 * atr
        tp = entry + width0
        return PatternSetup("falling_wedge", "BUY", entry, sl, tp, 0)
    # Rising wedge: higher highs AND higher lows, converging, then break below last low
    if h[h2] > h[h1] and low[l2] > low[l1] and (h[h2] - low[l2]) < width0 and c[last] < low[l2] - 0.05 * atr:
        entry = c[last]
        sl = h[h2] + 0.2 * atr
        tp = entry - width0
        return PatternSetup("rising_wedge", "SELL", entry, sl, tp, 0)
    return None


def _rectangle(df, o, h, low, c, atr, sr):
    """Horizontal range (equal highs/lows) breakout. TP = range height projected."""
    highs, lows = _swing_levels(h, low, k=2)
    last = len(c) - 1
    if len(highs) < 2 or len(lows) < 2:
        return None
    h2, h1 = highs[-1], highs[-2]
    l2, l1 = lows[-1], lows[-2]
    if not (_near(h[h1], h[h2], sr) and _near(low[l1], low[l2], sr)):
        return None
    top, bot = max(h[h1], h[h2]), min(low[l1], low[l2])
    height = top - bot
    if height <= 0:
        return None
    if c[last] > top + 0.05 * atr:                  # break up
        return PatternSetup("rectangle_breakout", "BUY", c[last], bot - 0.2 * atr, c[last] + height, 0)
    if c[last] < bot - 0.05 * atr:                  # break down
        return PatternSetup("rectangle_breakdown", "SELL", c[last], top + 0.2 * atr, c[last] - height, 0)
    return None


_DETECTORS = [
    # chart patterns (measured-move geometry)
    _head_shoulders, _double_bottom_top, _ascending_triangle, _descending_triangle,
    _flag, _wedge, _rectangle,
    # candlestick reversals (Nison rules + candle-based stop)
    _engulfing_at_level, _hammer_at_support, _shooting_star_at_resistance,
    _morning_star, _evening_star, _piercing, _dark_cloud,
    _three_soldiers, _three_crows, _harami_bull, _harami_bear,
]


def detect_pattern_setup(df: pd.DataFrame, min_rr: float = 1.5) -> PatternSetup | None:
    """Return the single best INDICATOR-CONFIRMED pattern setup, or None.

    Pattern triggers and defines entry/SL/TP; indicators only approve/veto.
    """
    if df is None or len(df) < 50:
        return None
    o = df["open"].to_numpy(float)
    h = df["high"].to_numpy(float)
    low = df["low"].to_numpy(float)
    c = df["close"].to_numpy(float)
    # ATR for buffers + S/R tolerance
    try:
        atr = float(_ta.volatility.AverageTrueRange(
            df["high"], df["low"], df["close"], 14).average_true_range().iloc[-1]) if _ta else 0.0
    except Exception:
        atr = 0.0
    if not atr or atr <= 0:
        atr = float(np.mean(h[-14:] - low[-14:])) or (c[-1] * 0.002)
    sr_tol = 0.5 * atr

    candidates: list[PatternSetup] = []
    for det in _DETECTORS:
        try:
            s = det(df, o, h, low, c, atr, sr_tol)
        except Exception:
            s = None
        if s is None:
            continue
        s = _finalize(s, df, min_rr)
        if s and s.confirmed:
            candidates.append(s)
    if not candidates:
        return None
    # best = highest confidence, then highest RR
    candidates.sort(key=lambda s: (s.confidence, s.rr), reverse=True)
    return candidates[0]
