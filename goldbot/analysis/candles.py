"""تشخیص ستاپ‌های پرایس‌اکشن برای نمایش روی نمودار — مطابق روش کتاب‌ها.

مرجع: Nison «Japanese Candlestick Charting Techniques»، Kirkpatrick «Identifying
Chart Patterns»، و جزوه‌های پرایس‌اکشن. اصل مشترک هر سه:

  «الگوی کندلی به‌تنهایی کافی نیست؛ باید با پرایس‌اکشن ترکیب شود»:
    ۱) روند قبلی (reversal باید روندِ مخالف قبلی داشته باشد)
    ۲) موقعیت روی حمایت/مقاومت (الگوی صعودی روی حمایت، نزولی روی مقاومت)
    ۳) تأیید با «بسته‌شدن» کندل در جهت سیگنال (Nison: close > intraday)
    ۴) هم‌گرایی (confluence) با اندیکاتورها

این دقیقاً همان منطقی است که پروژه ۱۲۳ در pattern_setup.py پیاده کرده. به‌جای
استفاده از تشخیص خام TA-Lib، همان تشخیص‌گرهای معتبر (_DETECTORS) را روی پنجره‌ی
کندل‌های اخیر اجرا می‌کنیم تا فقط ستاپ‌های «دارای کانتکست درست» علامت بخورند.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd

from goldbot.analysis.pattern_setup import (
    _DETECTORS, _finalize, _sr_levels, _at_sr, _prior_trend, _real_body_close,
)

try:
    import ta as _ta
except Exception:  # pragma: no cover
    _ta = None
try:
    import talib as _talib
except Exception:  # pragma: no cover
    _talib = None

logger = logging.getLogger(__name__)

# برچسب خوانا برای نام پترن‌های pattern_setup
_PRETTY = {
    "hammer_at_support": "Hammer@Support",
    "shooting_star_at_resistance": "ShootStar@Res",
    "bullish_engulfing_at_support": "BullEngulf@Sup",
    "bearish_engulfing_at_resistance": "BearEngulf@Res",
    "morning_star": "MorningStar",
    "evening_star": "EveningStar",
    "piercing": "Piercing",
    "dark_cloud_cover": "DarkCloud",
    "three_white_soldiers": "3Soldiers",
    "three_black_crows": "3Crows",
    "bullish_harami": "BullHarami",
    "bearish_harami": "BearHarami",
    "double_bottom": "DoubleBottom",
    "double_top": "DoubleTop",
    "head_and_shoulders": "H&S",
    "inverse_head_and_shoulders": "InvH&S",
    "ascending_triangle": "AscTriangle",
    "descending_triangle": "DescTriangle",
    "bull_flag": "BullFlag",
    "bear_flag": "BearFlag",
    "falling_wedge": "FallWedge",
    "rising_wedge": "RiseWedge",
    "rectangle_breakout": "RectBreakUp",
    "rectangle_breakdown": "RectBreakDn",
}

# الگوهای کندلی (به‌جای چارتی) — برای دسته‌بندی نمایش
_CANDLE_PATTERNS = {
    "hammer_at_support", "shooting_star_at_resistance",
    "bullish_engulfing_at_support", "bearish_engulfing_at_resistance",
    "morning_star", "evening_star", "piercing", "dark_cloud_cover",
    "three_white_soldiers", "three_black_crows", "bullish_harami", "bearish_harami",
}


@dataclass
class PatternMark:
    bar_index: int            # ایندکس کندلِ تأیید (آخرین کندل ستاپ)
    name: str                 # نام داخلی pattern_setup
    label: str                # برچسب نمایش
    direction: str            # BUY | SELL
    kind: str                 # candle | chart
    confirmed: bool           # آیا اندیکاتورها هم تأیید کردند؟ (confluence)
    confidence: float
    entry: float | None = None
    stop_loss: float | None = None
    take_profit: float | None = None
    rr: float = 0.0

    # سازگاری با کد قبلی که از .strength استفاده می‌کرد
    @property
    def strength(self) -> int:
        return 200 if self.confirmed else 100

    def as_dict(self) -> dict:
        return {
            "bar_index": self.bar_index, "name": self.name, "label": self.label,
            "direction": self.direction, "kind": self.kind,
            "confirmed": self.confirmed, "confidence": round(self.confidence, 2),
            "entry": round(self.entry) if self.entry else None,
            "stop_loss": round(self.stop_loss) if self.stop_loss else None,
            "take_profit": round(self.take_profit) if self.take_profit else None,
            "rr": round(self.rr, 2),
        }


def _atr_of(df: pd.DataFrame, period: int = 14) -> float:
    try:
        if _ta is not None:
            a = float(_ta.volatility.AverageTrueRange(
                df["high"], df["low"], df["close"], period).average_true_range().iloc[-1])
            if a > 0:
                return a
    except Exception:
        pass
    h = df["high"].to_numpy(float)[-period:]
    low = df["low"].to_numpy(float)[-period:]
    return float(np.mean(h - low)) or float(df["close"].iloc[-1]) * 0.01


def detect_price_action_setups(df: pd.DataFrame, *, lookback: int = 45,
                               max_hits: int = 8, min_rr: float = 1.3) -> list[PatternMark]:
    """ستاپ‌های پرایس‌اکشن معتبر (روند+S/R+تأیید) را در پنجره‌ی اخیر می‌یابد.

    همان تشخیص‌گرهای pattern_setup روی هر کندلِ پنجره اجرا می‌شوند؛ هر تشخیص‌گر
    خودش روند قبلی، موقعیت S/R و کندل تأیید را چک می‌کند. سپس _finalize تأیید
    اندیکاتوری (confluence) را اضافه می‌کند → فیلد confirmed.
    """
    if df is None or len(df) < 60:
        return []
    n = len(df)
    start = max(55, n - lookback)
    found: dict[str, PatternMark] = {}  # کلید = name → جدیدترین رخداد (حذف تکرار)

    for i in range(start, n):
        sub = df.iloc[: i + 1]
        o = sub["open"].to_numpy(float)
        h = sub["high"].to_numpy(float)
        low = sub["low"].to_numpy(float)
        c = sub["close"].to_numpy(float)
        try:
            atr = _atr_of(sub)
        except Exception:
            continue
        if not atr or atr <= 0:
            continue
        sr_tol = 0.5 * atr
        for det in _DETECTORS:
            try:
                s = det(sub, o, h, low, c, atr, sr_tol)
            except Exception:
                s = None
            if s is None:
                continue
            # هندسه‌ی معتبر RR
            risk = abs(s.entry - s.stop_loss)
            if risk <= 0:
                continue
            rr = abs(s.take_profit - s.entry) / risk
            if rr < min_rr:
                continue
            # تأیید اندیکاتوری (confluence) — همان _finalize پروژه
            final = _finalize(s, sub, min_rr=min_rr)
            confirmed = bool(final and final.confirmed)
            conf = final.confidence if final else 0.0
            kind = "candle" if s.pattern in _CANDLE_PATTERNS else "chart"
            mark = PatternMark(
                bar_index=i, name=s.pattern,
                label=_PRETTY.get(s.pattern, s.pattern),
                direction=s.direction, kind=kind, confirmed=confirmed,
                confidence=conf, entry=s.entry, stop_loss=s.stop_loss,
                take_profit=s.take_profit, rr=rr,
            )
            # جدیدترین رخداد هر الگو را نگه دار؛ نسخه‌ی confirmed ارجح است
            prev = found.get(s.pattern)
            if prev is None or i > prev.bar_index or (confirmed and not prev.confirmed):
                found[s.pattern] = mark

    marks = list(found.values())

    # --- حذف ستاپ‌های باطل‌شده: اگر بعد از تشکیل الگو قیمت حدضرر را زده باشد،
    # الگو دیگر معتبر نیست و نباید روی چارت/امضا بماند (مثل BullHarami قدیمی
    # که ورودش ۱.۵ میلیون بالاتر از قیمت فعلی بود). ---
    lows_all = df["low"].to_numpy(float)
    highs_all = df["high"].to_numpy(float)
    valid: list[PatternMark] = []
    for mk in marks:
        if mk.stop_loss is None or mk.bar_index >= n - 1:
            valid.append(mk)
            continue
        after_lo = lows_all[mk.bar_index + 1:]
        after_hi = highs_all[mk.bar_index + 1:]
        hit_sl = (after_lo.min() <= mk.stop_loss) if mk.direction == "BUY" \
            else (after_hi.max() >= mk.stop_loss)
        if not hit_sl:
            valid.append(mk)

    # اولویت: تأییدشده‌ها، سپس جدیدترین
    valid.sort(key=lambda m: (m.confirmed, m.bar_index), reverse=True)
    return valid[:max_hits]


# سازگاری عقب‌رو: نام قبلی + خروجی هم‌شکل (CandleHit-مانند)
def detect_recent_candles(df: pd.DataFrame, *, lookback: int = 45,
                          max_hits: int = 8, **_) -> list[PatternMark]:
    return detect_price_action_setups(df, lookback=lookback, max_hits=max_hits)


if __name__ == "__main__":
    import sys
    sys.stdout.reconfigure(encoding="utf-8")
    from goldbot.data.data_sources import load_market
    m = load_market()
    marks = detect_price_action_setups(m["gold18"], lookback=60)
    print(f"ستاپ‌های پرایس‌اکشن معتبر ({len(marks)}):")
    for mk in marks:
        d = m["gold18"].index[mk.bar_index].date()
        star = "✓تأیید‌اندیکاتور" if mk.confirmed else "context-only"
        print(f"  {d} | {mk.label:16} | {mk.direction:4} | {mk.kind:6} | RR={mk.rr:.1f} | {star}")
