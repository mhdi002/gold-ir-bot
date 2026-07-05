"""Deterministic multi-indicator, multi-timeframe opportunity scanner.

This is the quantitative core of the agent. It scores EVERY symbol objectively
across many indicators and timeframes, producing a ranked list of the best
trade opportunities. Unlike the LLM, this is reproducible and reliable — it
finds opportunities; the LLM then validates them against real-world news.

Score range: -100 (strong SELL) .. +100 (strong BUY). |score| = conviction.
"""

from __future__ import annotations

import logging
import os
from typing import Any

import numpy as np
import pandas as pd

try:
    import ta as ta_lib
except ImportError:
    ta_lib = None

logger = logging.getLogger(__name__)

# Timeframe weights — H1 is the primary entry frame, H4 sets macro bias
TF_WEIGHTS = {"H4": 0.35, "H1": 0.40, "M30": 0.25}


def _df(candles: list[dict[str, Any]]) -> pd.DataFrame:
    df = pd.DataFrame(candles)
    for col in ("open", "high", "low", "close", "volume"):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df.dropna(subset=["close"]).reset_index(drop=True)


def _last(s: pd.Series) -> float | None:
    s = s.dropna()
    return float(s.iloc[-1]) if not s.empty else None


def _slope(s: pd.Series, n: int = 3) -> float:
    s = s.dropna()
    if len(s) < n + 1:
        return 0.0
    return float(s.iloc[-1] - s.iloc[-1 - n])


def _score_timeframe(candles: list[dict[str, Any]], symbol: str | None = None) -> dict[str, Any]:
    """Score a single timeframe. Returns dict with score [-1,1] and signal list."""
    if ta_lib is None or not candles or len(candles) < 50:
        return {"score": 0.0, "signals": [], "adx": None, "atr": None, "error": "insufficient_data"}

    df = _df(candles)
    if len(df) < 50:
        return {"score": 0.0, "signals": [], "adx": None, "atr": None, "error": "insufficient_bars"}

    close, high, low = df["close"], df["high"], df["low"]
    volume = df["volume"] if "volume" in df.columns else pd.Series(np.ones(len(df)))
    price = float(close.iloc[-1])

    votes: list[tuple[str, float]] = []  # (name, vote in [-1,1])

    # --- Trend: EMA structure ---
    ema20 = ta_lib.trend.EMAIndicator(close, 20).ema_indicator()
    ema50 = ta_lib.trend.EMAIndicator(close, 50).ema_indicator()
    ema200 = ta_lib.trend.EMAIndicator(close, 200).ema_indicator() if len(df) >= 200 else None
    e20, e50 = _last(ema20), _last(ema50)
    if e20 and e50:
        votes.append(("ema20_vs_50", 1.0 if e20 > e50 else -1.0))
    if ema200 is not None and _last(ema200):
        votes.append(("price_vs_ema200", 1.0 if price > _last(ema200) else -1.0))

    # --- ADX trend strength (gate) ---
    adx_ind = ta_lib.trend.ADXIndicator(high, low, close, 14)
    adx = _last(adx_ind.adx())
    plus_di = _last(adx_ind.adx_pos())
    minus_di = _last(adx_ind.adx_neg())
    trend_strength = min(adx / 50.0, 1.0) if adx else 0.3
    if plus_di and minus_di:
        votes.append(("directional_index", (1.0 if plus_di > minus_di else -1.0) * trend_strength))

    # --- MACD ---
    macd = ta_lib.trend.MACD(close)
    hist = macd.macd_diff()
    h_now = _last(hist)
    if h_now is not None:
        v = 1.0 if h_now > 0 else -1.0
        if _slope(hist) * v > 0:  # histogram expanding in trade direction
            v *= 1.0
        else:
            v *= 0.5
        votes.append(("macd_hist", v))

    # --- RSI: position + slope ---
    rsi = ta_lib.momentum.RSIIndicator(close, 14).rsi()
    r = _last(rsi)
    if r is not None:
        pos = (r - 50) / 50.0  # -1..1
        sl = np.sign(_slope(rsi)) * 0.3
        votes.append(("rsi", float(np.clip(pos + sl, -1, 1))))

    # --- Stochastic ---
    stoch = ta_lib.momentum.StochasticOscillator(high, low, close, 14, 3)
    k, d = _last(stoch.stoch()), _last(stoch.stoch_signal())
    if k is not None and d is not None:
        v = 0.0
        if k > d:
            v += 0.5
        else:
            v -= 0.5
        if k < 20:
            v += 0.5  # oversold bounce potential
        elif k > 80:
            v -= 0.5
        votes.append(("stochastic", float(np.clip(v, -1, 1))))

    # --- CCI ---
    cci = _last(ta_lib.trend.CCIIndicator(high, low, close, 20).cci())
    if cci is not None:
        votes.append(("cci", float(np.clip(cci / 200.0, -1, 1))))

    # --- Williams %R ---
    wr = _last(ta_lib.momentum.WilliamsRIndicator(high, low, close, 14).williams_r())
    if wr is not None:
        # -100 (oversold) .. 0 (overbought); map to bullish when oversold
        votes.append(("williams_r", float(np.clip((wr + 50) / 50.0 * -1, -1, 1))))

    # --- ROC momentum ---
    roc = _last(ta_lib.momentum.ROCIndicator(close, 12).roc())
    if roc is not None:
        votes.append(("roc", float(np.clip(roc / 3.0, -1, 1))))

    # --- Bollinger %B (mean reversion at extremes) ---
    bb = ta_lib.volatility.BollingerBands(close, 20, 2)
    hb, lb = _last(bb.bollinger_hband()), _last(bb.bollinger_lband())
    if hb and lb and hb > lb:
        pctb = (price - lb) / (hb - lb)
        # below lower band = bullish reversion; above upper = bearish
        if pctb < 0.0:
            votes.append(("bollinger", 0.6))
        elif pctb > 1.0:
            votes.append(("bollinger", -0.6))

    # --- MFI (money flow) ---
    try:
        mfi = _last(ta_lib.volume.MFIIndicator(high, low, close, volume, 14).money_flow_index())
        if mfi is not None:
            votes.append(("mfi", float(np.clip((mfi - 50) / 50.0, -1, 1))))
    except Exception:
        pass

    # --- OBV slope ---
    try:
        obv = ta_lib.volume.OnBalanceVolumeIndicator(close, volume).on_balance_volume()
        votes.append(("obv_slope", float(np.sign(_slope(obv, 5)))))
    except Exception:
        pass

    # --- Aroon ---
    try:
        aroon = ta_lib.trend.AroonIndicator(high, low, window=25)
        au, ad = _last(aroon.aroon_up()), _last(aroon.aroon_down())
        if au is not None and ad is not None:
            votes.append(("aroon", float(np.clip((au - ad) / 100.0, -1, 1))))
    except Exception:
        pass

    # --- Parabolic SAR ---
    try:
        psar = _last(ta_lib.trend.PSARIndicator(high, low, close).psar())
        if psar is not None:
            votes.append(("psar", 1.0 if price > psar else -1.0))
    except Exception:
        pass

    # --- Supertrend (manual; ta has no direct one) ---
    st_vote = _supertrend_vote(df)
    if st_vote is not None:
        votes.append(("supertrend", st_vote))

    # --- Candlestick patterns ---
    cp = _candle_pattern_vote(df)
    if cp != 0.0:
        votes.append(("candlestick", cp))

    # --- RSI divergence (strong reversal signal) ---
    div = _rsi_divergence(close, rsi)
    if div != 0.0:
        votes.append(("rsi_divergence", div))

    # --- Stochastic RSI (sensitive momentum) ---
    try:
        srsi = _last(ta_lib.momentum.StochRSIIndicator(close, 14).stochrsi())
        if srsi is not None:
            votes.append(("stoch_rsi", float(np.clip((srsi - 0.5) * 2, -1, 1))))
    except Exception:
        pass

    # --- Awesome Oscillator (momentum) ---
    try:
        ao = _last(ta_lib.momentum.AwesomeOscillatorIndicator(high, low).awesome_oscillator())
        if ao is not None:
            votes.append(("awesome_osc", 1.0 if ao > 0 else -1.0))
    except Exception:
        pass

    # --- TSI True Strength Index (trend momentum) ---
    try:
        tsi = _last(ta_lib.momentum.TSIIndicator(close).tsi())
        if tsi is not None:
            votes.append(("tsi", float(np.clip(tsi / 25.0, -1, 1))))
    except Exception:
        pass

    # --- Ultimate Oscillator (multi-period momentum) ---
    try:
        uo = _last(ta_lib.momentum.UltimateOscillator(high, low, close).ultimate_oscillator())
        if uo is not None:
            votes.append(("ultimate_osc", float(np.clip((uo - 50) / 50.0, -1, 1))))
    except Exception:
        pass

    # --- Vortex Indicator (trend direction) ---
    try:
        vi = ta_lib.trend.VortexIndicator(high, low, close, 14)
        vip, vin = _last(vi.vortex_indicator_pos()), _last(vi.vortex_indicator_neg())
        if vip is not None and vin is not None:
            votes.append(("vortex", 1.0 if vip > vin else -1.0))
    except Exception:
        pass

    # --- Chaikin Money Flow (institutional money flow) ---
    try:
        cmf = _last(ta_lib.volume.ChaikinMoneyFlowIndicator(high, low, close, volume, 20).chaikin_money_flow())
        if cmf is not None:
            votes.append(("cmf", float(np.clip(cmf * 5, -1, 1))))
    except Exception:
        pass

    # --- KST Know Sure Thing (trend) ---
    try:
        kst_ind = ta_lib.trend.KSTIndicator(close)
        kst, kst_sig = _last(kst_ind.kst()), _last(kst_ind.kst_sig())
        if kst is not None and kst_sig is not None:
            votes.append(("kst", 1.0 if kst > kst_sig else -1.0))
    except Exception:
        pass

    # --- Donchian breakout (price breaking N-bar range) ---
    try:
        dc = ta_lib.volatility.DonchianChannel(high, low, close, 20)
        dh, dl = _last(dc.donchian_channel_hband()), _last(dc.donchian_channel_lband())
        if dh and dl:
            if price >= dh:
                votes.append(("donchian_breakout", 0.8))
            elif price <= dl:
                votes.append(("donchian_breakout", -0.8))
    except Exception:
        pass

    # --- Keltner Channel position (trend/volatility) ---
    try:
        kc = ta_lib.volatility.KeltnerChannel(high, low, close, 20)
        kh, kl = _last(kc.keltner_channel_hband()), _last(kc.keltner_channel_lband())
        if kh and kl and kh > kl:
            kpos = (price - kl) / (kh - kl)
            votes.append(("keltner", float(np.clip((kpos - 0.5) * 2, -1, 1))))
    except Exception:
        pass

    # --- Hull Moving Average (zero-lag trend) ---
    try:
        hma_v = _hma_vote(close)
        if hma_v != 0.0:
            votes.append(("hma", hma_v))
    except Exception:
        pass

    # --- Double EMA (faster trend filter) ---
    try:
        dema_v = _dema_vote(close)
        if dema_v != 0.0:
            votes.append(("dema", dema_v))
    except Exception:
        pass

    # --- Heikin Ashi candle bias (trend persistence) ---
    try:
        ha_v = _heikin_ashi_vote(df)
        if ha_v != 0.0:
            votes.append(("heikin_ashi", ha_v))
    except Exception:
        pass

    # --- Daily Pivot Points (institutional S/R) ---
    try:
        piv_v, piv_levels = _pivot_points_vote(df)
        if piv_v != 0.0:
            votes.append(("pivot_points", piv_v))
    except Exception:
        pass

    # --- VWAP with deviation bands (institutional price anchor) ---
    try:
        vwap_bands_v = _vwap_bands_vote(close, volume)
        if vwap_bands_v != 0.0:
            votes.append(("vwap_bands", vwap_bands_v))
    except Exception:
        pass

    # --- Volume Profile POC (highest-volume price level = key S/R) ---
    try:
        poc_v = _volume_profile_poc(close, volume)
        if poc_v != 0.0:
            votes.append(("vol_profile_poc", poc_v))
    except Exception:
        pass

    # --- ATR Envelope (dynamic trend channel) ---
    try:
        atr_env_v = _atr_envelope_vote(close, high, low)
        if atr_env_v != 0.0:
            votes.append(("atr_envelope", atr_env_v))
    except Exception:
        pass

    # --- pandas_ta extras (Squeeze Momentum, Fisher, Coppock) ---
    try:
        for name, v in _pandas_ta_votes(df):
            if v != 0.0:
                votes.append((name, v))
    except Exception:
        pass

    # --- Price action: all 61 candlestick patterns, learned-weight + context ---
    try:
        pa_v, _pa_label = _price_action_vote(df, symbol)
        if pa_v != 0.0:
            votes.append(("price_action", pa_v))
    except Exception:
        pass

    # --- Volume confirmation (weight, not standalone vote) ---
    vol_confirm = 1.0
    try:
        vol_ma = volume.rolling(20).mean()
        vr = float(volume.iloc[-1] / vol_ma.iloc[-1]) if vol_ma.iloc[-1] > 0 else 1.0
        if vr < 0.6:
            vol_confirm = 0.85  # thin volume → dampen conviction
        elif vr > 1.5:
            vol_confirm = 1.1   # strong volume → boost conviction
    except Exception:
        pass

    # --- Regime detection ---
    regime = "trending" if (adx and adx >= 25) else "ranging" if (adx and adx < 18) else "transitional"

    # Bollinger bandwidth squeeze detection (volatility compression → breakout imminent)
    has_squeeze = False
    if hb and lb and ema20 is not None:
        bw_series = (bb.bollinger_hband() - bb.bollinger_lband()) / close.replace(0, 1e-9)
        bw_now = _last(bw_series)
        bw_tail = bw_series.dropna().tail(20)
        bw_min = float(bw_tail.min()) if not bw_tail.empty else None
        if bw_now is not None and bw_min is not None and bw_now <= bw_min * 1.15:
            has_squeeze = True

    # --- Ichimoku Cloud (trend structure + dynamic S/R) ---
    ichimoku_sig, ichimoku_strong = _ichimoku_vote(close, high, low)
    if ichimoku_sig != 0.0:
        votes.append(("ichimoku", ichimoku_sig))

    # --- Fibonacci retracement (price at key level) ---
    fib_sig, fib_level = _fibonacci_vote(close, high, low)
    if fib_sig != 0.0:
        votes.append(("fibonacci", fib_sig))

    # --- Chart patterns (multi-candle formations) ---
    try:
        chart_sig, chart_pattern = _chart_patterns(df)
        if chart_sig != 0.0:
            votes.append(("chart_pattern", chart_sig))
    except Exception:
        chart_pattern = "none"

    # --- Smart Money Concepts (institutional order flow) ---
    try:
        smc_score = _smart_money_vote(close, high, low, volume)
        if smc_score != 0.0:
            votes.append(("smc", smc_score))
    except Exception:
        smc_score = 0.0

    # --- MACD divergence (momentum precedes price) ---
    try:
        macd_div = _macd_divergence(close, hist)
        if macd_div != 0.0:
            votes.append(("macd_divergence", macd_div))
    except Exception:
        pass

    # --- VWAP bias (institutional price anchor) ---
    try:
        vwap_v = _vwap_bias(close, volume)
        if vwap_v != 0.0:
            votes.append(("vwap_bias", vwap_v))
    except Exception:
        pass

    # Divergence flag — reuse the RSI divergence already computed above (line ~189)
    div_sig = next((v for n, v in votes if n == "rsi_divergence"), 0.0)
    has_divergence = div_sig != 0.0

    # Regime-specific score boosts
    if regime == "ranging" and r is not None:
        if r < 30:
            votes.append(("range_oversold", 0.8))
        elif r > 70:
            votes.append(("range_overbought", -0.8))

    # Strategy selector — full 10-strategy brain
    strategy = _select_strategy(
        regime, adx, r, has_squeeze,
        chart_pattern=chart_pattern,
        has_divergence=has_divergence,
        fib_level=fib_level,
        smc_score=smc_score,
        ichimoku_strong=ichimoku_strong,
    )

    # Weighted average of all votes → [-1, 1]
    if not votes:
        score = 0.0
    else:
        score = float(np.clip(np.mean([v for _, v in votes]), -1.0, 1.0))

    # Strategy-specific conviction amplifiers
    if strategy in ("trend_follow", "swing"):
        score = float(np.clip(score * 1.20, -1.0, 1.0))
    elif strategy == "momentum":
        score = float(np.clip(score * 1.18, -1.0, 1.0))
    elif strategy == "breakout":
        score = float(np.clip(score * 1.15, -1.0, 1.0))
    elif strategy in ("fibonacci_retracement", "smc"):
        score = float(np.clip(score * 1.12, -1.0, 1.0))
    elif strategy == "mean_reversion":
        score = float(np.clip(score * 1.10, -1.0, 1.0))
    elif strategy == "reversal":
        score = float(np.clip(score * 1.08, -1.0, 1.0))
    elif strategy == "ichimoku":
        score = float(np.clip(score * 1.10, -1.0, 1.0))
    elif strategy == "scalp":
        score = float(np.clip(score * 0.90, -1.0, 1.0))

    # Volume confirmation scales final conviction
    score = float(np.clip(score * vol_confirm, -1.0, 1.0))

    atr = _last(ta_lib.volatility.AverageTrueRange(high, low, close, 14).average_true_range())

    return {
        "score": round(score, 3),
        "signals": [(n, round(v, 2)) for n, v in votes],
        "adx": round(adx, 1) if adx else None,
        "atr": round(atr, 5) if atr else None,
        "rsi": round(r, 1) if r is not None else None,
        "price": round(price, 5),
        "regime": regime,
        "strategy": strategy,
        "chart_pattern": chart_pattern,
        "fib_level": fib_level,
        "smc_score": round(smc_score, 3),
        "ichimoku_strong": ichimoku_strong,
        "has_divergence": has_divergence,
    }


def _supertrend_vote(df: pd.DataFrame, period: int = 10, mult: float = 3.0) -> float | None:
    """Return +1 if price above Supertrend (bullish), -1 if below."""
    if len(df) < period + 1 or ta_lib is None:
        return None
    high, low, close = df["high"], df["low"], df["close"]
    atr = ta_lib.volatility.AverageTrueRange(high, low, close, period).average_true_range()
    hl2 = (high + low) / 2
    upper = hl2 + mult * atr
    lower = hl2 - mult * atr
    price = float(close.iloc[-1])
    u, l = _last(upper), _last(lower)
    if u is None or l is None:
        return None
    if price > u:
        return 1.0
    if price < l:
        return -1.0
    # within bands — use position relative to midline
    return 1.0 if price > float(hl2.iloc[-1]) else -1.0


def _rsi_divergence(close: pd.Series, rsi: pd.Series, lookback: int = 20) -> float:
    """Detect RSI/price divergence — a high-probability reversal signal.

    Bullish: price makes a lower low but RSI makes a higher low → +0.7
    Bearish: price makes a higher high but RSI makes a lower high → -0.7
    """
    c = close.dropna().to_numpy()
    r = rsi.dropna().to_numpy()
    n = min(len(c), len(r), lookback)
    if n < 10:
        return 0.0
    c = c[-n:]
    r = r[-n:]
    half = n // 2
    p1_max, p2_max = c[:half].max(), c[half:].max()
    r1_max, r2_max = r[:half].max(), r[half:].max()
    p1_min, p2_min = c[:half].min(), c[half:].min()
    r1_min, r2_min = r[:half].min(), r[half:].min()
    # Bearish divergence: higher price high, lower RSI high
    if p2_max > p1_max and r2_max < r1_max - 2:
        return -0.7
    # Bullish divergence: lower price low, higher RSI low
    if p2_min < p1_min and r2_min > r1_min + 2:
        return 0.7
    return 0.0


def _candle_pattern_vote(df: pd.DataFrame) -> float:
    """Detect bullish/bearish candlestick patterns: engulfing, hammer, doji, morning/evening star."""
    if len(df) < 3:
        return 0.0
    o1, c1 = float(df["open"].iloc[-2]), float(df["close"].iloc[-2])
    o2, c2 = float(df["open"].iloc[-1]), float(df["close"].iloc[-1])
    h2, l2 = float(df["high"].iloc[-1]), float(df["low"].iloc[-1])
    o0, c0 = float(df["open"].iloc[-3]), float(df["close"].iloc[-3])
    h1, l1 = float(df["high"].iloc[-2]), float(df["low"].iloc[-2])
    body2 = abs(c2 - o2)
    body1 = abs(c1 - o1)
    rng2 = max(h2 - l2, 1e-9)
    upper_wick = h2 - max(o2, c2)
    lower_wick = min(o2, c2) - l2

    # Bullish engulfing
    if c1 < o1 and c2 > o2 and c2 >= o1 and o2 <= c1:
        return 0.75
    # Bearish engulfing
    if c1 > o1 and c2 < o2 and o2 >= c1 and c2 <= o1:
        return -0.75
    # Hammer (bullish reversal — long lower wick at support)
    if lower_wick > 2 * body2 and upper_wick < body2 * 0.5 and c1 < o1:
        return 0.55
    # Shooting star (bearish reversal — long upper wick at resistance)
    if upper_wick > 2 * body2 and lower_wick < body2 * 0.5 and c1 > o1:
        return -0.55
    # Doji (indecision — signals potential reversal)
    if body2 < rng2 * 0.1:
        # Dragonfly doji (bullish) — long lower wick
        if lower_wick > rng2 * 0.6:
            return 0.40
        # Gravestone doji (bearish) — long upper wick
        if upper_wick > rng2 * 0.6:
            return -0.40
    # Morning star (3-candle bullish reversal)
    if (c0 < o0 and body1 < abs(c0 - o0) * 0.4 and c2 > o2 and
            c2 > (o0 + c0) / 2):
        return 0.70
    # Evening star (3-candle bearish reversal)
    if (c0 > o0 and body1 < abs(c0 - o0) * 0.4 and c2 < o2 and
            c2 < (o0 + c0) / 2):
        return -0.70
    # Bullish harami (small candle inside prior bearish)
    if c1 < o1 and c2 > o2 and c2 < o1 and o2 > c1:
        return 0.40
    # Bearish harami (small candle inside prior bullish)
    if c1 > o1 and c2 < o2 and o2 < c1 and c2 > o1:
        return -0.40
    return 0.0


def _ichimoku_vote(
    close: pd.Series, high: pd.Series, low: pd.Series
) -> tuple[float, bool]:
    """Ichimoku Cloud: TK cross, price vs cloud, Kumo twist. Returns (vote, is_strong)."""
    if len(close) < 78:
        return 0.0, False

    tenkan = (high.rolling(9).max() + low.rolling(9).min()) / 2
    kijun = (high.rolling(26).max() + low.rolling(26).min()) / 2
    senkou_a = ((tenkan + kijun) / 2).shift(26)
    senkou_b = ((high.rolling(52).max() + low.rolling(52).min()) / 2).shift(26)

    price = float(close.iloc[-1])
    t, k = _last(tenkan), _last(kijun)
    sa, sb = _last(senkou_a), _last(senkou_b)

    votes: list[float] = []
    is_strong = False

    if t and k:
        votes.append(0.6 if t > k else -0.6)
        # Price vs Kijun (dynamic support/resistance)
        votes.append(0.4 if price > k else -0.4)

    if sa and sb:
        cloud_top = max(sa, sb)
        cloud_bot = min(sa, sb)
        if price > cloud_top:
            votes.append(0.8)
            is_strong = True
        elif price < cloud_bot:
            votes.append(-0.8)
            is_strong = True
        elif sa > sb:
            votes.append(0.2)   # inside bullish cloud
        else:
            votes.append(-0.2)

        # Kumo future color (bullish = SA > SB in recent future)
        sa_fut = senkou_a.dropna()
        sb_fut = senkou_b.dropna()
        if not sa_fut.empty and not sb_fut.empty:
            votes.append(0.25 if float(sa_fut.iloc[-1]) > float(sb_fut.iloc[-1]) else -0.25)

    if not votes:
        return 0.0, False
    return float(np.clip(np.mean(votes), -1.0, 1.0)), is_strong


def _fibonacci_vote(
    close: pd.Series, high: pd.Series, low: pd.Series, lookback: int = 50
) -> tuple[float, str | None]:
    """Return non-zero vote if price is near a key Fibonacci retracement level."""
    if len(close) < lookback:
        return 0.0, None

    h = high.iloc[-lookback:]
    l = low.iloc[-lookback:]
    price = float(close.iloc[-1])

    swing_high = float(h.max())
    swing_low = float(l.min())
    fib_range = swing_high - swing_low
    if fib_range < 1e-9:
        return 0.0, None

    levels = {
        "0.236": swing_high - 0.236 * fib_range,
        "0.382": swing_high - 0.382 * fib_range,
        "0.500": swing_high - 0.500 * fib_range,
        "0.618": swing_high - 0.618 * fib_range,
        "0.786": swing_high - 0.786 * fib_range,
    }
    tolerance = fib_range * 0.015  # within 1.5% of range = "near this level"

    for level_name, level_price in levels.items():
        if abs(price - level_price) <= tolerance:
            trend_up = float(close.iloc[-1]) > float(close.iloc[-lookback // 2])
            return (0.65, level_name) if trend_up else (-0.65, level_name)

    return 0.0, None


def _chart_patterns(df: pd.DataFrame, lookback: int = 40) -> tuple[float, str]:
    """Detect: double top/bottom, head-and-shoulders, triangles, flags, wedges."""
    if len(df) < lookback:
        return 0.0, "none"

    c = df["close"].iloc[-lookback:].to_numpy(dtype=float)
    h = df["high"].iloc[-lookback:].to_numpy(dtype=float)
    l = df["low"].iloc[-lookback:].to_numpy(dtype=float)
    price = c[-1]
    half = lookback // 2
    third = lookback // 3

    # Double Top
    h1_max, h2_max = float(np.max(h[:half])), float(np.max(h[half:]))
    neck_low = float(np.min(c[half // 2: half + half // 2]))
    if abs(h1_max - h2_max) / max(h1_max, 1e-9) < 0.015 and price < neck_low * 1.002:
        return -0.75, "double_top"

    # Double Bottom
    l1_min, l2_min = float(np.min(l[:half])), float(np.min(l[half:]))
    neck_high = float(np.max(c[half // 2: half + half // 2]))
    if abs(l1_min - l2_min) / max(abs(l1_min), 1e-9) < 0.015 and price > neck_high * 0.998:
        return 0.75, "double_bottom"

    # Head & Shoulders (bearish)
    lp = float(np.max(h[:third]))
    hp = float(np.max(h[third: 2 * third]))
    rp = float(np.max(h[2 * third:]))
    hn = float(np.min(c[third // 2: 2 * third + third // 2]))
    if hp > lp and hp > rp and abs(lp - rp) / max(lp, 1e-9) < 0.05 and price < hn:
        return -0.80, "head_and_shoulders"

    # Inverse Head & Shoulders (bullish)
    lt = float(np.min(l[:third]))
    ht = float(np.min(l[third: 2 * third]))
    rt = float(np.min(l[2 * third:]))
    ihn = float(np.max(c[third // 2: 2 * third + third // 2]))
    if ht < lt and ht < rt and abs(lt - rt) / max(abs(lt), 1e-9) < 0.05 and price > ihn:
        return 0.80, "inverse_head_and_shoulders"

    # Ascending triangle breakout (bullish)
    resist = float(np.max(h))
    lows_slope = np.polyfit(np.arange(len(l)), l, 1)[0]
    if lows_slope > 0 and price >= resist * 0.998:
        return 0.65, "ascending_triangle_breakout"

    # Descending triangle breakdown (bearish)
    support = float(np.min(l))
    highs_slope = np.polyfit(np.arange(len(h)), h, 1)[0]
    if highs_slope < 0 and price <= support * 1.002:
        return -0.65, "descending_triangle_breakdown"

    # Bull flag (strong up + tight consolidation → continuation BUY)
    first_ret = (c[half] - c[0]) / max(abs(c[0]), 1e-9)
    second_rng = (np.max(c[half:]) - np.min(c[half:])) / max(abs(c[half]), 1e-9)
    if first_ret > 0.015 and second_rng < 0.008 and price > c[half]:
        return 0.60, "bull_flag"

    # Bear flag (strong down + tight consolidation → continuation SELL)
    if first_ret < -0.015 and second_rng < 0.008 and price < c[half]:
        return -0.60, "bear_flag"

    # Rising wedge breakdown (bearish — converging highs/lows, both rising)
    sh = np.polyfit(np.arange(len(h)), h, 1)[0]
    sl_ = np.polyfit(np.arange(len(l)), l, 1)[0]
    if sh > 0 and sl_ > 0 and sl_ > sh and price <= float(np.min(l[-3:])):
        return -0.55, "rising_wedge_breakdown"

    # Falling wedge breakout (bullish — converging highs/lows, both falling)
    if sh < 0 and sl_ < 0 and sh < sl_ and price >= float(np.max(h[-3:])):
        return 0.55, "falling_wedge_breakout"

    # Cup & Handle (bullish continuation): rounded bottom + small consolidation + breakout
    if lookback >= 40:
        q = lookback // 4
        left_peak = float(np.max(c[:q]))
        cup_bot = float(np.min(c[q: 3 * q]))
        right_peak = float(np.max(c[2 * q: 3 * q]))
        handle_low = float(np.min(c[3 * q:]))
        cup_depth = (left_peak - cup_bot) / max(left_peak, 1e-9)
        recovery = right_peak / max(left_peak, 1e-9)
        handle_ret = (right_peak - handle_low) / max(right_peak - cup_bot, 1e-9)
        if 0.12 < cup_depth < 0.55 and recovery > 0.88 and handle_ret < 0.35 and price >= right_peak * 0.98:
            return 0.75, "cup_and_handle"

    # Inverse Cup & Handle (bearish)
    if lookback >= 40:
        q = lookback // 4
        inv_bot = float(np.min(c[:q]))
        inv_top = float(np.max(c[q: 3 * q]))
        inv_right = float(np.min(c[2 * q: 3 * q]))
        inv_handle = float(np.max(c[3 * q:]))
        inv_depth = (inv_top - inv_bot) / max(abs(inv_bot), 1e-9)
        inv_ret = (inv_handle - inv_right) / max(inv_top - inv_bot, 1e-9)
        if 0.12 < inv_depth < 0.55 and inv_ret < 0.35 and price <= inv_right * 1.02:
            return -0.75, "inverse_cup_and_handle"

    return 0.0, "none"


def _smart_money_vote(
    close: pd.Series, high: pd.Series, low: pd.Series, volume: pd.Series
) -> float:
    """Smart Money Concepts: Fair Value Gaps, Order Blocks, Liquidity Grabs."""
    if len(close) < 15:
        return 0.0

    score = 0.0

    # Fair Value Gap (FVG): 3-candle gap — middle candle skips over prior candle range
    for i in range(2, min(8, len(close) - 1)):
        prev2_h = float(high.iloc[-(i + 2)])
        prev2_l = float(low.iloc[-(i + 2)])
        curr_h = float(high.iloc[-i])
        curr_l = float(low.iloc[-i])
        if curr_l > prev2_h:    # Bullish FVG (gap up)
            score += 0.50
            break
        if curr_h < prev2_l:    # Bearish FVG (gap down)
            score -= 0.50
            break

    # Order Block: strong impulse candle after an opposing candle = institutional print
    vol_mean = float(volume.iloc[-15:].mean()) if float(volume.iloc[-15:].mean()) > 0 else 1.0
    for i in range(2, min(12, len(close) - 1)):
        ret_now = float((close.iloc[-i + 1] - close.iloc[-i]) / max(abs(float(close.iloc[-i])), 1e-9))
        ret_prev = float((close.iloc[-i] - close.iloc[-i - 1]) / max(abs(float(close.iloc[-i - 1])), 1e-9))
        vol_spike = float(volume.iloc[-i + 1]) > vol_mean * 1.3
        if abs(ret_now) > 0.003 and vol_spike:
            if ret_now > 0 and ret_prev < 0:
                score += 0.40   # Bullish OB: strong up after down + volume
                break
            if ret_now < 0 and ret_prev > 0:
                score -= 0.40   # Bearish OB: strong down after up + volume
                break

    # Liquidity Grab (Stop Hunt): wick below recent low that closes above → bullish
    recent_low = float(low.iloc[-10:-1].min()) if len(low) >= 10 else float(low.min())
    recent_high = float(high.iloc[-10:-1].max()) if len(high) >= 10 else float(high.max())
    last_low = float(low.iloc[-1])
    last_high = float(high.iloc[-1])
    last_close = float(close.iloc[-1])
    if last_low < recent_low and last_close > recent_low:
        score += 0.45   # swept lows and recovered = buy signal
    elif last_high > recent_high and last_close < recent_high:
        score -= 0.45   # swept highs and fell = sell signal

    return float(np.clip(score, -1.0, 1.0))


def _macd_divergence(close: pd.Series, macd_hist: pd.Series, lookback: int = 20) -> float:
    """MACD histogram divergence — momentum precedes price, catches early reversals."""
    c = close.dropna().to_numpy()
    m = macd_hist.dropna().to_numpy()
    n = min(len(c), len(m), lookback)
    if n < 10:
        return 0.0
    c, m = c[-n:], m[-n:]
    half = n // 2
    p1_max, p2_max = c[:half].max(), c[half:].max()
    m1_max, m2_max = m[:half].max(), m[half:].max()
    p1_min, p2_min = c[:half].min(), c[half:].min()
    m1_min, m2_min = m[:half].min(), m[half:].min()
    if p2_max > p1_max and m2_max < m1_max - 1e-5:
        return -0.60   # Bearish: price higher high, MACD lower high
    if p2_min < p1_min and m2_min > m1_min + 1e-5:
        return 0.60    # Bullish: price lower low, MACD higher low
    return 0.0


def _hma_vote(close: pd.Series, period: int = 14) -> float:
    """Hull Moving Average — eliminates lag, gives cleaner trend direction."""
    if ta_lib is None or len(close) < period * 2:
        return 0.0
    try:
        half_ema = ta_lib.trend.EMAIndicator(close, max(period // 2, 2)).ema_indicator()
        full_ema = ta_lib.trend.EMAIndicator(close, period).ema_indicator()
        diff = 2 * half_ema - full_ema
        diff_clean = diff.dropna()
        if len(diff_clean) < max(int(np.sqrt(period)), 2):
            return 0.0
        hma = ta_lib.trend.EMAIndicator(diff_clean, max(int(np.sqrt(period)), 2)).ema_indicator()
        h = _last(hma)
        if h is None:
            return 0.0
        h_prev = float(hma.dropna().iloc[-2]) if len(hma.dropna()) >= 2 else h
        price = float(close.iloc[-1])
        above = price > h
        rising = h > h_prev
        if above and rising:
            return 0.70
        if not above and not rising:
            return -0.70
        return 0.35 if above else -0.35
    except Exception:
        return 0.0


def _dema_vote(close: pd.Series, period: int = 21) -> float:
    """Double EMA (DEMA) — faster trend signal, less whipsaw than simple EMA."""
    if ta_lib is None or len(close) < period * 2:
        return 0.0
    try:
        ema1 = ta_lib.trend.EMAIndicator(close, period).ema_indicator()
        ema1_c = ema1.dropna()
        if len(ema1_c) < period:
            return 0.0
        ema2 = ta_lib.trend.EMAIndicator(ema1_c, period).ema_indicator()
        dema = 2 * ema1_c - ema2
        d = _last(dema)
        return (0.60 if float(close.iloc[-1]) > d else -0.60) if d else 0.0
    except Exception:
        return 0.0


def _heikin_ashi_vote(df: pd.DataFrame, lookback: int = 5) -> float:
    """Heikin Ashi candle direction — consecutive HA candles confirm trend strength."""
    if len(df) < lookback + 2:
        return 0.0
    try:
        ha_close = (df["open"] + df["high"] + df["low"] + df["close"]) / 4
        ha_open = ha_close.copy()
        for i in range(1, len(ha_open)):
            ha_open.iloc[i] = (ha_open.iloc[i - 1] + ha_close.iloc[i - 1]) / 2
        bull = (ha_close.iloc[-lookback:] > ha_open.iloc[-lookback:]).sum()
        bear = (ha_close.iloc[-lookback:] < ha_open.iloc[-lookback:]).sum()
        if bull >= lookback - 1:
            return 0.65
        if bear >= lookback - 1:
            return -0.65
        return 0.30 if bull > bear else (-0.30 if bear > bull else 0.0)
    except Exception:
        return 0.0


def _pivot_points_vote(df: pd.DataFrame) -> tuple[float, dict]:
    """Daily pivot points (PP, R1/R2/S1/S2) — institutional S/R levels."""
    if len(df) < 2:
        return 0.0, {}
    try:
        prev_h = float(df["high"].iloc[-2])
        prev_l = float(df["low"].iloc[-2])
        prev_c = float(df["close"].iloc[-2])
        price = float(df["close"].iloc[-1])
        pp = (prev_h + prev_l + prev_c) / 3
        r1 = 2 * pp - prev_l
        r2 = pp + (prev_h - prev_l)
        s1 = 2 * pp - prev_h
        s2 = pp - (prev_h - prev_l)
        levels = {"PP": round(pp, 5), "R1": round(r1, 5), "R2": round(r2, 5),
                  "S1": round(s1, 5), "S2": round(s2, 5)}
        if price > r2:
            v = 0.80
        elif price > r1:
            v = 0.55
        elif price > pp:
            v = 0.25
        elif price > s1:
            v = -0.25
        elif price > s2:
            v = -0.55
        else:
            v = -0.80
        return v, levels
    except Exception:
        return 0.0, {}


def _vwap_bands_vote(close: pd.Series, volume: pd.Series) -> float:
    """VWAP with 1σ/2σ deviation bands — mean reversion and breakout signals."""
    if len(close) < 20:
        return 0.0
    try:
        cum_vol = volume.cumsum().replace(0, np.nan)
        vwap = (close * volume).cumsum() / cum_vol
        dev = close - vwap
        sigma = dev.rolling(20).std()
        v = _last(vwap)
        s = _last(sigma)
        price = float(close.iloc[-1])
        if not v or not s or s == 0:
            return 0.0
        z = (price - v) / s
        if z > 2.0:
            return -0.70     # Far above VWAP → stretched, mean-reversion sell
        if z > 1.0:
            return -0.35
        if z < -2.0:
            return 0.70      # Far below VWAP → stretched, mean-reversion buy
        if z < -1.0:
            return 0.35
        return 0.15 if price > v else -0.15   # Inside bands: mild directional bias
    except Exception:
        return 0.0


def _vwap_bias(close: pd.Series, volume: pd.Series) -> float:
    """Simple VWAP bias (kept for compatibility — use _vwap_bands_vote for full signal)."""
    return _vwap_bands_vote(close, volume)


def _volume_profile_poc(close: pd.Series, volume: pd.Series, bins: int = 20) -> float:
    """Volume Profile POC — price at Point of Control = highest-volume price = key S/R."""
    if len(close) < 20:
        return 0.0
    try:
        c = close.iloc[-50:].to_numpy(dtype=float)
        v = volume.iloc[-50:].to_numpy(dtype=float)
        price = float(close.iloc[-1])
        p_min, p_max = c.min(), c.max()
        if p_max == p_min:
            return 0.0
        edges = np.linspace(p_min, p_max, bins + 1)
        vol_bins = np.zeros(bins)
        for i, p in enumerate(c):
            idx = min(int((p - p_min) / (p_max - p_min) * bins), bins - 1)
            vol_bins[idx] += v[i]
        poc_price = (edges[int(np.argmax(vol_bins))] + edges[int(np.argmax(vol_bins)) + 1]) / 2
        pct = (price - poc_price) / max(poc_price, 1e-9)
        if pct > 0.005:
            return 0.45    # Above POC — buyers dominate
        if pct < -0.005:
            return -0.45   # Below POC — sellers dominate
        return 0.0
    except Exception:
        return 0.0


def _atr_envelope_vote(close: pd.Series, high: pd.Series, low: pd.Series,
                       period: int = 14, mult: float = 2.0) -> float:
    """ATR envelope (EMA ± mult×ATR) — trend channel position."""
    if ta_lib is None or len(close) < period + 5:
        return 0.0
    try:
        ema = ta_lib.trend.EMAIndicator(close, period).ema_indicator()
        atr = ta_lib.volatility.AverageTrueRange(high, low, close, period).average_true_range()
        e, a = _last(ema), _last(atr)
        price = float(close.iloc[-1])
        if not e or not a:
            return 0.0
        upper = e + mult * a
        lower = e - mult * a
        pos = (price - lower) / max(upper - lower, 1e-9)  # 0..1
        return float(np.clip((pos - 0.5) * 2, -1.0, 1.0))
    except Exception:
        return 0.0


# Lazy module handle — imported once, reused. None if pandas_ta unavailable.
_PTA = None
_PTA_TRIED = False


def _pandas_ta_votes(df: pd.DataFrame) -> list[tuple[str, float]]:
    """Extra institutional indicators from pandas_ta (130+ lib) the `ta` pkg lacks.

    Squeeze Momentum (LazyBear), Fisher Transform, Coppock Curve, Choppiness.
    Returns [] silently if pandas_ta isn't installed — never raises.
    """
    global _PTA, _PTA_TRIED
    if not _PTA_TRIED:
        _PTA_TRIED = True
        try:
            import pandas_ta as pta  # noqa: F401
            _PTA = pta
        except Exception:
            _PTA = None
    if _PTA is None or len(df) < 60:
        return []

    votes: list[tuple[str, float]] = []
    try:  # Squeeze Momentum — direction of the momentum histogram
        sq = df.ta.squeeze(lazybear=True)
        if sq is not None and sq.shape[1]:
            mom = float(sq.iloc[-1, 0])
            if mom == mom:  # not NaN
                votes.append(("sqz_momentum", float(np.sign(mom))))
    except Exception:
        pass
    try:  # Fisher Transform — sharp turning-point detector
        fish = df.ta.fisher()
        if fish is not None and fish.shape[1] >= 2:
            f, sig = float(fish.iloc[-1, 0]), float(fish.iloc[-1, 1])
            if f == f and sig == sig:
                votes.append(("fisher", float(np.clip((f - sig), -1.0, 1.0))))
    except Exception:
        pass
    try:  # Coppock Curve — long-term momentum (sign = bull/bear)
        cop = df.ta.coppock()
        if cop is not None:
            c = float(cop.iloc[-1])
            if c == c:
                votes.append(("coppock", float(np.sign(c)) * 0.6))
    except Exception:
        pass
    try:  # Chande Momentum Oscillator — RSI-like, centred at 0 (-100..100)
        cmo = df.ta.cmo(length=14)
        if cmo is not None:
            v = float(cmo.iloc[-1])
            if v == v:
                votes.append(("cmo", float(np.clip(v / 50.0, -1.0, 1.0))))
    except Exception:
        pass
    try:  # TRIX — triple-smoothed momentum vs its signal line
        trix = df.ta.trix(length=18)
        if trix is not None and trix.shape[1] >= 2:
            t, s = float(trix.iloc[-1, 0]), float(trix.iloc[-1, 1])
            if t == t and s == s:
                votes.append(("trix", float(np.sign(t - s))))
    except Exception:
        pass
    try:  # Schaff Trend Cycle — fast trend detector (0..100)
        stc = df.ta.stc()
        if stc is not None and stc.shape[1]:
            v = float(stc.iloc[-1, 0])
            if v == v:
                votes.append(("stc", float(np.clip((v - 50.0) / 50.0, -1.0, 1.0))))
    except Exception:
        pass
    try:  # Elder Ray — bull power vs bear power
        eri = df.ta.eri(length=13)
        if eri is not None and eri.shape[1] >= 2:
            bull, bear = float(eri.iloc[-1, 0]), float(eri.iloc[-1, 1])
            if bull == bull and bear == bear:
                votes.append(("elder_ray", float(np.sign(bull + bear))))
    except Exception:
        pass
    try:  # Klinger Volume Oscillator — volume-force vs signal
        kvo = df.ta.kvo()
        if kvo is not None and kvo.shape[1] >= 2:
            k, s = float(kvo.iloc[-1, 0]), float(kvo.iloc[-1, 1])
            if k == k and s == s:
                votes.append(("klinger", float(np.sign(k - s))))
    except Exception:
        pass
    try:  # Correlation Trend Indicator — trend strength/direction (-1..1)
        cti = df.ta.cti(length=12)
        if cti is not None:
            v = float(cti.iloc[-1])
            if v == v:
                votes.append(("cti", float(np.clip(v, -1.0, 1.0))))
    except Exception:
        pass
    return votes


# Lazy TA-Lib handle + cached pattern-function list (all 61 candlesticks)
_TALIB = None
_TALIB_FUNCS: list[str] = []
_TALIB_TRIED = False


def _price_action_vote(df: pd.DataFrame, symbol: str | None = None) -> tuple[float, str]:
    """Context-aware price action — the way pros actually use candlesticks.

    Detects ALL 61 TA-Lib candlestick patterns, weights each one by its LEARNED
    forward edge for this symbol (the agent decides which patterns matter per
    market, from data — see agent.pattern_learner; equal weight until learned),
    then weights the aggregate by CONTEXT (S/R location + volume). Returns
    (vote in [-1,1], short description). Silent no-op if TA-Lib unavailable.
    """
    global _TALIB, _TALIB_FUNCS, _TALIB_TRIED
    if os.getenv("DISABLE_PRICE_ACTION"):  # A/B test toggle
        return 0.0, "off"
    if not _TALIB_TRIED:
        _TALIB_TRIED = True
        try:
            import talib
            _TALIB = talib
            _TALIB_FUNCS = talib.get_function_groups()["Pattern Recognition"]
        except Exception:
            _TALIB = None
    if _TALIB is None or len(df) < 30:
        return 0.0, "none"

    o = df["open"].to_numpy(dtype=float)
    h = df["high"].to_numpy(dtype=float)
    low = df["low"].to_numpy(dtype=float)
    c = df["close"].to_numpy(dtype=float)

    # Learned per-pattern edge weights (adaptive). Empty profile -> all weight 1.
    try:
        from goldbot.analysis.pattern_learner import load_pattern_edges, pattern_weight
        _edges = load_pattern_edges()
    except Exception:
        _edges = {}
        pattern_weight = None  # type: ignore

    # 1) Net signal across ALL 61 patterns, each scaled by its learned weight.
    net = 0.0
    strongest = ""
    for fn in _TALIB_FUNCS:
        try:
            v = getattr(_TALIB, fn)(o, h, low, c)[-1]
        except Exception:
            continue
        if v == 0:
            continue
        w = pattern_weight(symbol, fn, _edges) if pattern_weight else 1.0
        if w <= 0:
            continue  # agent learned this pattern has no edge here — ignore it
        pdir = 1.0 if v > 0 else -1.0
        net += pdir * w
        if abs(v) >= 100 and not strongest:
            strongest = fn[3:].lower()
    if net == 0:
        return 0.0, "none"

    direction = 1.0 if net > 0 else -1.0
    raw = float(np.clip(abs(net) / 3.0, 0.2, 1.0)) * direction  # weighted agreement

    # NOTE: Nison/Zerodha's "prior trend" rule (bullish only after a downtrend)
    # was implemented and A/B-backtested here — it slightly WORSENED the
    # out-of-sample result on this data (exp -0.059 vs +0.001), so it is left
    # OUT. The book is right that context matters (price_action ON beats OFF),
    # but this specific refinement did not generalise. trend_align stays neutral.
    trend_align = 1.0

    # 2) Location context — where is price within the recent range?
    lb = min(20, len(df) - 1)
    hi, lo = h[-lb:].max(), low[-lb:].min()
    rng = max(hi - lo, 1e-9)
    pos = (c[-1] - lo) / rng  # 0 = at support, 1 = at resistance

    # Location is the dominant factor (research: context > pattern). Patterns in
    # no-man's-land (mid-range) are largely noise, so they start dampened.
    mult = 0.6
    if direction > 0 and pos < 0.25:        # bullish at support — strong
        mult = 1.5
    elif direction < 0 and pos > 0.75:      # bearish at resistance — strong
        mult = 1.5
    elif direction > 0 and pos > 0.75:      # bullish into resistance — fighting
        mult = 0.35
    elif direction < 0 and pos < 0.25:      # bearish into support — fighting
        mult = 0.35

    # 3) Volume confirmation (Zerodha: pattern-bar volume >= recent average)
    if "volume" in df.columns:
        vol = df["volume"].to_numpy(dtype=float)
        vma = vol[-20:].mean() if len(vol) >= 20 else vol.mean()
        if vma > 0 and vol[-1] > 1.3 * vma:
            mult *= 1.2

    loc = "support" if pos < 0.3 else "resistance" if pos > 0.7 else "mid"
    tctx = "rev" if trend_align > 1 else "noctx"
    label = f"{strongest or ('bull' if direction > 0 else 'bear')}@{loc}/{tctx}"
    return float(np.clip(raw * mult * trend_align, -1.0, 1.0)), label


def _select_strategy(
    regime: str,
    adx: float | None,
    rsi: float | None,
    has_squeeze: bool,
    chart_pattern: str = "none",
    has_divergence: bool = False,
    fib_level: str | None = None,
    smc_score: float = 0.0,
    ichimoku_strong: bool = False,
) -> str:
    """Choose the optimal trading strategy — like a senior trader's situational awareness.

    Priority waterfall (first match wins):
      1. Reversal pattern (double top/bottom, H&S) → reversal
      2. Institutional SMC setup (OB + FVG) → smc
      3. Volatility squeeze → breakout
      4. Fibonacci pullback in a trend → fibonacci_retracement
      5. Flag/pennant continuation → momentum
      6. Triangle / wedge breakout → breakout
      7. Divergence reversal in ranging → reversal
      8. Ichimoku strong signal in trend → trend_follow / swing
      9. Strong trend → swing (ADX>38) or trend_follow
     10. Ranging → mean_reversion (RSI extreme) or scalp
    """
    # 1. High-conviction reversal chart patterns
    if chart_pattern in ("double_top", "double_bottom",
                         "head_and_shoulders", "inverse_head_and_shoulders"):
        return "reversal"

    # 2. Institutional Smart Money setup
    if abs(smc_score) >= 0.6:
        return "smc"

    # 3. Bollinger / Keltner squeeze → breakout imminent
    if has_squeeze:
        return "breakout"

    # 4. Price at Fibonacci retracement in a trending market
    if fib_level and regime == "trending":
        return "fibonacci_retracement"

    # 5. Flag / pennant momentum continuation
    if chart_pattern in ("bull_flag", "bear_flag"):
        return "momentum"

    # 6. Triangle / wedge breakout / breakdown
    if any(x in chart_pattern for x in ("triangle", "wedge")):
        return "breakout"

    # 7. Oscillator divergence reversal in a ranging market
    if has_divergence and regime == "ranging":
        return "reversal"

    # 8. Ichimoku strong signal in trending market
    if ichimoku_strong and regime == "trending":
        return "swing" if (adx and adx >= 38) else "trend_follow"

    # 9. Regime-based defaults
    if regime == "trending":
        # Very long-term strong trend (ADX > 45) → position trading (hold days)
        if adx and adx >= 45:
            return "position_trading"
        if adx and adx >= 38:
            return "swing"
        return "trend_follow"

    if regime == "ranging":
        if rsi is not None and (rsi < 32 or rsi > 68):
            return "mean_reversion"
        return "scalp"

    # Transitional / unknown
    return "scalp"


def score_symbol(
    symbol: str,
    candles_by_tf: dict[str, list[dict[str, Any]]],
    ml_prob_up: float | None = None,
) -> dict[str, Any]:
    """Score one symbol across all timeframes. Returns ranked opportunity record."""
    per_tf: dict[str, Any] = {}
    weighted = 0.0
    total_w = 0.0

    for tf, weight in TF_WEIGHTS.items():
        candles = candles_by_tf.get(tf)
        if not candles:
            continue
        tf_result = _score_timeframe(candles, symbol)
        per_tf[tf] = tf_result
        if not tf_result.get("error"):
            weighted += tf_result["score"] * weight
            total_w += weight

    base = (weighted / total_w) if total_w > 0 else 0.0  # [-1,1]

    # Blend ML probability as an extra confirming vote (15% weight)
    if ml_prob_up is not None:
        ml_vote = (ml_prob_up - 0.5) * 2.0  # 0..1 → -1..1
        base = base * 0.85 + ml_vote * 0.15

    score100 = round(base * 100, 1)
    direction = "BUY" if score100 > 0 else "SELL" if score100 < 0 else "NEUTRAL"

    # Multi-timeframe alignment bonus/penalty
    tf_scores = [v["score"] for v in per_tf.values() if not v.get("error")]
    aligned = len(tf_scores) >= 2 and all(np.sign(s) == np.sign(base) for s in tf_scores if s != 0)

    # ATR/ADX from H1 (primary) for execution
    h1 = per_tf.get("H1", {})
    atr = h1.get("atr") or next((v.get("atr") for v in per_tf.values() if v.get("atr")), None)
    adx = h1.get("adx")
    regime = h1.get("regime") or next((v.get("regime") for v in per_tf.values() if v.get("regime")), "unknown")
    strategy = h1.get("strategy") or "trend_follow"

    # PATTERN-PRIMARY setup (pattern triggers + geometry SL/TP, indicators confirm)
    pattern_setup = None
    try:
        from goldbot.analysis.pattern_setup import detect_pattern_setup
        h1_candles = candles_by_tf.get("H1") or next(iter(candles_by_tf.values()), None)
        if h1_candles:
            _su = detect_pattern_setup(_df(h1_candles))
            if _su is not None:
                pattern_setup = _su.as_dict()
    except Exception:
        pattern_setup = None

    return {
        "symbol": symbol,
        "score": score100,
        "abs_score": abs(score100),
        "direction": direction,
        "pattern_setup": pattern_setup,
        "aligned": aligned,
        "atr": atr,
        "adx": adx,
        "regime": regime,
        "strategy": strategy,
        "chart_pattern": h1.get("chart_pattern", "none"),
        "fib_level": h1.get("fib_level"),
        "smc_score": h1.get("smc_score", 0.0),
        "ichimoku_strong": h1.get("ichimoku_strong", False),
        "has_divergence": h1.get("has_divergence", False),
        "ml_prob_up": round(ml_prob_up, 3) if ml_prob_up is not None else None,
        "per_tf": {
            tf: {
                "score": v.get("score"), "adx": v.get("adx"), "rsi": v.get("rsi"),
                "regime": v.get("regime"), "n_signals": len(v.get("signals", [])),
                "strategy": v.get("strategy"), "chart_pattern": v.get("chart_pattern"),
            }
            for tf, v in per_tf.items()
        },
        "top_signals": h1.get("signals", [])[:10],
    }


def rank_opportunities(
    scored: list[dict[str, Any]],
    min_abs_score: float = 25.0,
    require_alignment: bool = True,
) -> list[dict[str, Any]]:
    """Filter and rank scored symbols by conviction. Best opportunities first."""
    candidates = [
        s for s in scored
        if s["abs_score"] >= min_abs_score
        and s["direction"] != "NEUTRAL"
        and (s["aligned"] or not require_alignment)
    ]
    return sorted(candidates, key=lambda x: x["abs_score"], reverse=True)
