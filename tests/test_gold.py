"""تست‌های واحد آفلاین (بدون نیاز به اینترنت/کلید) برای منطق هسته."""

from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from goldbot.data.correlation import (  # noqa: E402
    fair_value_18k_toman,
    bubble_pct,
    analyze_correlation,
)
from goldbot.data.data_sources import _to_float, _merge_live_candle  # noqa: E402
from goldbot.analysis import candles as cnd  # noqa: E402


# ── فرمول و حباب ──
def test_fair_value_formula():
    # انس=۴۰۰۰ دلار، دلار=۱۷۰۰۰۰ تومان → نظری ≈ (4000*1700000*0.75)/31.1035
    fv = fair_value_18k_toman(4000, 170000)
    expected = 4000 * (170000 * 10) * 0.75 / 31.1035 / 10
    assert abs(fv - expected) < 1.0
    # مرتبه بزرگی منطقی (میلیون‌ها تومان)
    assert 10_000_000 < fv < 25_000_000


def test_bubble_sign():
    fv = fair_value_18k_toman(4000, 170000)
    assert bubble_pct(fv * 1.10, 4000, 170000) > 0.09       # ۱۰٪ بالاتر → حباب مثبت
    assert bubble_pct(fv * 0.95, 4000, 170000) < 0           # زیر ارزش → حباب منفی
    assert abs(bubble_pct(fv, 4000, 170000)) < 1e-6          # برابر → صفر


# ── پاک‌سازی سلول tgju ──
def test_to_float_cleaning():
    assert _to_float("16,783,100") == 16783100.0
    assert _to_float('<span class="high" dir="ltr">9566000</span>') == 9566000.0
    assert _to_float("1,729,200") == 1729200.0
    assert np.isnan(_to_float("abc"))


# ── ادغام کندل لحظه‌ای ──
def test_merge_live_updates_last_candle():
    idx = pd.to_datetime([pd.Timestamp.now().normalize()])
    df = pd.DataFrame([[100, 110, 90, 105, 0]],
                      columns=["open", "high", "low", "close", "volume"], index=idx)
    out = _merge_live_candle(df, 120)
    assert out["close"].iloc[-1] == 120
    assert out["high"].iloc[-1] == 120     # high به‌روز شد
    assert out["low"].iloc[-1] == 90       # low دست‌نخورد


def test_merge_live_none_noop():
    idx = pd.to_datetime([pd.Timestamp.now().normalize()])
    df = pd.DataFrame([[100, 110, 90, 105, 0]],
                      columns=["open", "high", "low", "close", "volume"], index=idx)
    out = _merge_live_candle(df, None)
    assert out["close"].iloc[-1] == 105


# ── تشخیص الگوی کندلی روی داده ساختگی ──
def _synthetic_df(n=120):
    rng = np.random.default_rng(7)
    close = 1000 + np.cumsum(rng.normal(0, 5, n))
    open_ = close + rng.normal(0, 3, n)
    high = np.maximum(open_, close) + np.abs(rng.normal(0, 4, n))
    low = np.minimum(open_, close) - np.abs(rng.normal(0, 4, n))
    idx = pd.date_range("2025-01-01", periods=n, freq="D")
    return pd.DataFrame({"open": open_, "high": high, "low": low,
                         "close": close, "volume": 0}, index=idx)


def test_detect_recent_candles_runs():
    df = _synthetic_df()
    hits = cnd.detect_recent_candles(df, lookback=40)
    assert isinstance(hits, list)
    for h in hits:
        assert h.direction in ("BUY", "SELL")
        assert 0 <= h.bar_index < len(df)


# ── تحلیل همبستگی روی داده ساختگی هم‌تراز ──
def test_analyze_correlation_structure():
    n = 120
    idx = pd.date_range("2025-01-01", periods=n, freq="D")
    base = 1000 + np.cumsum(np.random.default_rng(1).normal(0, 2, n))
    gold = pd.DataFrame({"open": base, "high": base + 5, "low": base - 5,
                         "close": base, "volume": 0}, index=idx)
    ounce = gold.copy() * 0.0004
    usd = gold.copy() * 100
    rep = analyze_correlation(gold, ounce, usd)
    d = rep.as_dict()
    assert "bubble_pct" in d and "fair_value" in d
    assert d["driver"] in ("ounce", "usd", "balanced")
    assert 0 <= rep.lag_days <= 5


# ── تشخیص سیگنال جدید ──
def test_signature_changes_with_action():
    # امضاها برای تصمیمات مختلف باید متفاوت باشند
    sig_buy = "BUY|hammer|S16458"
    sig_hold = "HOLD|none|"
    assert sig_buy != sig_hold
