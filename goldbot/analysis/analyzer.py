"""هسته تحلیل طلای ۱۸ عیار: ترکیب کامل موتور سیگنال پروژه ۱۲۳ + الگوها + همبستگی.

دوباره‌استفاده مستقیم از کد پروژه ۱۲۳ (کپی verbatim، بدون تغییر منطق):
  - signal_engine._score_timeframe : رأی‌گیری ~۳۶ اندیکاتور (EMA, MACD, RSI, ADX,
        Stochastic, CCI, Williams, ROC, OBV, Aroon, PSAR, Supertrend, StochRSI,
        AwesomeOsc, TSI, UltimateOsc, Vortex, KST, Keltner, HMA, DEMA, HeikinAshi,
        Pivot, VolumeProfile, Ichimoku, Fibonacci, ...)
  - pattern_setup.detect_pattern_setup : ~۱۸ الگوی پرایس‌اکشن تأییدشده (سروشانه،
        دابل‌تاپ/باتم، مثلث، فلگ، وج، مستطیل + کندل‌های بازگشتی نایسون)
  - pattern_setup._sr_levels : حمایت/مقاومت خوشه‌ای چندلمسی
  - candles.detect_recent_candles : ۶۱ الگوی تک‌کندلی TA-Lib برای نمایش روی چارت
  - correlation : حباب و فشار جهانی (انس×دلار)
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from goldbot.analysis import signal_engine as se
from goldbot.analysis.pattern_setup import _sr_levels, detect_pattern_setup
from goldbot.analysis.candles import detect_price_action_setups
from goldbot.data.correlation import (
    CorrelationReport,
    analyze_correlation,
    correlation_pressure,
)

try:
    import ta as _ta
except Exception:  # pragma: no cover
    _ta = None

logger = logging.getLogger(__name__)

# نگاشت نام سیگنال‌های موتور → توضیح فارسی خوانا
_SIGNAL_FA = {
    "ema20_vs_50": "تقاطع EMA20/50", "price_vs_ema200": "قیمت نسبت به EMA200",
    "directional_index": "جهت ADX/DI", "macd_hist": "هیستوگرام MACD",
    "rsi": "RSI", "stochastic": "استوکاستیک", "cci": "CCI",
    "williams_r": "ویلیامز %R", "roc": "نرخ تغییر (ROC)", "obv_slope": "شیب OBV",
    "aroon": "آرون", "psar": "پارابولیک SAR", "supertrend": "سوپرترند",
    "stoch_rsi": "استوک RSI", "awesome_osc": "Awesome Oscillator",
    "tsi": "TSI", "ultimate_osc": "Ultimate Osc", "vortex": "ورتکس",
    "kst": "KST", "keltner": "کانال کلتنر", "hma": "میانگین هال (HMA)",
    "dema": "DEMA", "heikin_ashi": "هایکین آشی", "pivot_points": "نقاط پیوت",
    "vol_profile_poc": "پروفایل حجم (POC)", "mfi": "MFI",
    "bollinger": "باند بولینگر", "atr_envelope": "پوشش ATR",
    "donchian": "دانчیان", "ichimoku": "ایچیموکو", "fibonacci": "فیبوناچی",
    "rsi_divergence": "واگرایی RSI", "chaikin_mf": "جریان پول چایکین",
    "fisher": "فیشر", "coppock": "کاپوک", "squeeze": "اسکوییز",
}


@dataclass
class GoldSignal:
    action: str                       # BUY | SELL | HOLD
    price: float
    entry: float | None
    stop_loss: float | None
    take_profit: float | None
    confidence: float
    score: float                      # -100..100 (موتور کامل)
    regime: str = "unknown"
    strategy: str = "trend_follow"
    adx: float | None = None
    supports: list[float] = field(default_factory=list)
    resistances: list[float] = field(default_factory=list)
    nearest_support: float | None = None
    nearest_resistance: float | None = None
    pattern: str | None = None              # الگوی تأییدشده‌ی معامله
    pattern_confirmed: bool = False
    chart_pattern: str = "none"             # الگوی چارتی از موتور
    candle_patterns: list[dict] = field(default_factory=list)  # الگوهای کندلی اخیر (برای چارت)
    indicators: dict = field(default_factory=dict)
    indicator_signals: list = field(default_factory=list)      # رأی خام ۳۶ اندیکاتور
    reasons: list[str] = field(default_factory=list)
    correlation: dict = field(default_factory=dict)
    signature: str = ""

    def as_dict(self) -> dict:
        return {
            "action": self.action,
            "price": round(self.price),
            "entry": round(self.entry) if self.entry else None,
            "stop_loss": round(self.stop_loss) if self.stop_loss else None,
            "take_profit": round(self.take_profit) if self.take_profit else None,
            "confidence": round(self.confidence, 2),
            "score": round(self.score, 1),
            "regime": self.regime,
            "strategy": self.strategy,
            "adx": round(self.adx, 1) if self.adx else None,
            "supports": [round(s) for s in self.supports],
            "resistances": [round(r) for r in self.resistances],
            "nearest_support": round(self.nearest_support) if self.nearest_support else None,
            "nearest_resistance": round(self.nearest_resistance) if self.nearest_resistance else None,
            "pattern": self.pattern,
            "pattern_confirmed": self.pattern_confirmed,
            "chart_pattern": self.chart_pattern,
            "candle_patterns": self.candle_patterns,
            "indicators": self.indicators,
            "indicator_signals": self.indicator_signals,
            "reasons": self.reasons,
            "correlation": self.correlation,
            "signature": self.signature,
        }


def _df_to_candles(df: pd.DataFrame) -> list[dict]:
    # tgju حجم معامله ندارد؛ حجم یکنواخت ۱.۰ به‌جای ۰ می‌فرستیم تا
    # اندیکاتورهای حجمی (OBV/MFI/CMF/POC) به‌جای رأی مسموم با صفر،
    # به حالت خنثی/زمان‌محور تنزل کنند.
    return [{"open": float(r.open), "high": float(r.high), "low": float(r.low),
             "close": float(r.close), "volume": 1.0}
            for r in df.itertuples()]


def _signals_to_reasons(signals: list, top: int = 8) -> list[str]:
    """قوی‌ترین رأی‌های اندیکاتوری را به دلایل فارسی خوانا تبدیل می‌کند."""
    ranked = sorted(signals, key=lambda x: abs(x[1]), reverse=True)
    out = []
    for name, vote in ranked[:top]:
        if abs(vote) < 0.25:
            continue
        fa = _SIGNAL_FA.get(name, name)
        direction = "صعودی" if vote > 0 else "نزولی"
        out.append(f"{fa}: {direction} ({vote:+.2f})")
    return out


def _snapshot_indicators(df: pd.DataFrame) -> dict:
    """مقادیر عددی چند اندیکاتور کلیدی برای نمایش (snapshot)."""
    snap: dict = {}
    if _ta is None or len(df) < 50:
        return snap
    close, high, low = df["close"], df["high"], df["low"]
    try:
        snap["rsi"] = round(float(_ta.momentum.RSIIndicator(close, 14).rsi().iloc[-1]), 1)
    except Exception:
        pass
    try:
        snap["macd_hist"] = round(float(_ta.trend.MACD(close).macd_diff().iloc[-1]), 1)
    except Exception:
        pass
    try:
        snap["ema20"] = round(float(_ta.trend.EMAIndicator(close, 20).ema_indicator().iloc[-1]))
        snap["ema50"] = round(float(_ta.trend.EMAIndicator(close, 50).ema_indicator().iloc[-1]))
    except Exception:
        pass
    try:
        snap["adx"] = round(float(_ta.trend.ADXIndicator(high, low, close, 14).adx().iloc[-1]), 1)
    except Exception:
        pass
    try:
        snap["stoch_k"] = round(float(_ta.momentum.StochasticOscillator(high, low, close, 14, 3).stoch().iloc[-1]), 1)
    except Exception:
        pass
    return snap


def _atr(df: pd.DataFrame, period: int = 14) -> float:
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


# --------------------------------------------------------------------------- #
#  تحلیل اصلی                                                                  #
# --------------------------------------------------------------------------- #

def _analyze_core(g: pd.DataFrame, *, symbol_id: str, min_abs_score: float,
                  corr_pressure: float, corr_note: str, corr_dict: dict) -> GoldSignal:
    """هسته مشترک تحلیل: موتور ۳۶اندیکاتوری + الگوها + S/R + قواعد پرایس‌اکشن.

    مستقل از دارایی — با گرم ۱۸ع طلا و تتر/تومان هر دو کار می‌کند. فقط فشار
    همبستگی (corr_pressure) و یادداشت آن با توجه به دارایی از بیرون تزریق می‌شود.
    """
    if g is None or len(g) < 50:
        raise ValueError(f"داده {symbol_id} کافی نیست (حداقل ۵۰ کندل لازم است)")

    price = float(g["close"].iloc[-1])
    atr = _atr(g)
    h = g["high"].to_numpy(float)
    low = g["low"].to_numpy(float)

    # --- موتور سیگنال کامل پروژه ۱۲۳ (۳۶ اندیکاتور) روی تایم‌فریم روزانه ---
    candles = _df_to_candles(g)
    tf = se._score_timeframe(candles, symbol_id)
    eng_score = float(tf.get("score", 0.0))           # [-1, 1]
    eng_signals = tf.get("signals", [])
    regime = tf.get("regime", "unknown")
    strategy = tf.get("strategy", "trend_follow")
    adx = tf.get("adx")
    chart_pattern = tf.get("chart_pattern", "none")

    # --- حمایت/مقاومت (همان _sr_levels) ---
    levels = _sr_levels(h, low, atr, lookback=min(180, len(g)), min_touches=2)
    supports = sorted([lvl for lvl, _ in levels if lvl < price], reverse=True)
    resistances = sorted([lvl for lvl, _ in levels if lvl > price])
    nearest_support = supports[0] if supports else None
    nearest_resistance = resistances[0] if resistances else None

    # --- الگوی پرایس‌اکشن تأییدشده (همان detect_pattern_setup) ---
    setup = detect_pattern_setup(g, min_rr=1.5)

    # --- ستاپ‌های پرایس‌اکشن معتبر اخیر (روند+S/R+تأیید) برای نمایش روی چارت ---
    candle_hits = detect_price_action_setups(g, lookback=45, max_hits=8)

    # --- ترکیب امتیاز: موتور ۶۰٪، همبستگی/پرمیوم ۲۵٪، الگوی تأییدشده ۱۵٪ ---
    pattern_vote = 0.0
    if setup is not None:
        pattern_vote = (1.0 if setup.direction == "BUY" else -1.0) * setup.confidence
    combined = 0.60 * eng_score + 0.25 * corr_pressure + 0.15 * pattern_vote
    score = float(np.clip(combined, -1.0, 1.0)) * 100.0

    # --- پریمیوم برگشتی در کف/سقف: اندیکاتورهای روندی در نقاط بازگشتی کُند هستند ---
    # وقتی قیمت در محدوده یک حمایت قوی است و RSI بیش‌فروخته، موتور روندی هنوز نزولی
    # می‌گوید؛ این بوست آن تعصب را تصحیح می‌کند تا سیگنال خرید از دست نرود.
    _snap_early = _snapshot_indicators(g)
    _rsi_now = _snap_early.get("rsi", 50.0)
    _reversal_note: str | None = None

    # ── کف‌یابی: وقتی قیمت در حمایت اثبات‌شده و RSI بیش‌فروش است ────────────────
    # اندیکاتورهای روندی (EMA، Supertrend، KST) در کف بازار ساختاراً با تأخیر
    # عمل می‌کنند و همه نزولی می‌مانند. امتیاز مرکب منفی می‌شود؛ این بخش آن
    # تعصب را تصحیح می‌کند تا سیگنال خرید در کف از دست نرود.
    #
    # RSI < 30 (بیش‌فروش عمیق): کف قیمت تقریباً اجتناب‌ناپذیر است.
    #   → امتیاز را مستقیماً به min_abs_score+8 می‌رسانیم (floor، نه جمع ساده)
    #     چون جمع ساده با امتیاز پایه -50 تا -70 باز هم زیر آستانه می‌ماند.
    # RSI 30-35 (بیش‌فروش متوسط): بوست جزئی (+25) برای حالت‌های کم‌شدیدتر.
    if (nearest_support is not None
            and price <= nearest_support + 1.5 * atr):
        if _rsi_now < 30.0 and score < min_abs_score:
            score = min_abs_score + 8.0     # کف تضمین‌شده برای BUY (اطمینان پایین)
            _reversal_note = (f"RSI {_rsi_now:.0f} — بیش‌فروش عمیق در حمایت "
                              f"{nearest_support:,.0f} (کف‌یابی: خرید احتیاطی)")
        elif 30.0 <= _rsi_now < 35.0 and score < 0:
            score = min(score + 25.0, 100.0)
            if score >= min_abs_score:
                _reversal_note = (f"RSI {_rsi_now:.0f} — بیش‌فروش در حمایت "
                                  f"{nearest_support:,.0f} (پریمیوم برگشت از کف)")

    # ── سقف‌یابی: وقتی قیمت در مقاومت اثبات‌شده و RSI بیش‌خرید است ─────────────
    elif (nearest_resistance is not None
            and price >= nearest_resistance - 1.5 * atr):
        if _rsi_now > 70.0 and score > -min_abs_score:
            score = -(min_abs_score + 8.0)
            _reversal_note = (f"RSI {_rsi_now:.0f} — بیش‌خرید عمیق در مقاومت "
                              f"{nearest_resistance:,.0f} (سقف‌یابی: فروش احتیاطی)")
        elif 65.0 < _rsi_now <= 70.0 and score > 0:
            score = max(score - 25.0, -100.0)
            if score <= -min_abs_score:
                _reversal_note = (f"RSI {_rsi_now:.0f} — بیش‌خرید در مقاومت "
                                  f"{nearest_resistance:,.0f} (پریمیوم برگشت از سقف)")

    # --- دلایل: سیگنال‌های قوی موتور + همبستگی + الگوی کندلی اخیر ---
    reasons = _signals_to_reasons(eng_signals, top=8)
    if _reversal_note:
        reasons.insert(0, _reversal_note)
    if candle_hits:
        # فقط الگوی کندلی که در ۵ کندل اخیر تشکیل شده (نه قدیمی)
        n_bars = len(g)
        recent = next((h for h in sorted(candle_hits, key=lambda x: x.bar_index, reverse=True)
                       if n_bars - h.bar_index <= 5), None)
        if recent:
            d_dir = "صعودی" if recent.direction == "BUY" else "نزولی"
            conf_tag = " (تأیید اندیکاتور)" if recent.confirmed else ""
            reasons.append(f"الگوی کندلی اخیر: {recent.label} ({d_dir}){conf_tag}")
    if corr_note:
        reasons.append(corr_note)

    # --- تصمیم و سطوح ورود/خروج ---
    action = "HOLD"
    entry = stop_loss = take_profit = None
    confidence = abs(score) / 100.0
    pattern_confirmed = bool(setup and setup.confirmed)

    if pattern_confirmed:
        action = setup.direction
        entry, stop_loss, take_profit = setup.entry, setup.stop_loss, setup.take_profit
        confidence = max(confidence, setup.confidence)
        reasons.insert(0, f"الگوی «{setup.pattern}» تأیید شد (RR={setup.rr:.1f})")
    elif abs(score) >= min_abs_score:
        action = "BUY" if score > 0 else "SELL"
        # ── وتوی RSI حدی: بدترین معامله «فروش در کف» و «خرید دنبال‌کننده در سقف» است.
        # اندیکاتورهای روندی در کف همه نزولی‌اند و score را به -۶۰ می‌رسانند؛ اما
        # RSI < 30 یعنی حرکت تمام‌شده — ورود فروش اینجا وتو می‌شود (صبر).
        if action == "SELL" and _rsi_now < 30.0:
            action = "HOLD"
            reasons.insert(0, f"RSI {_rsi_now:.0f} بیش‌فروش عمیق — سیگنال فروش وتو شد "
                              f"(فروش در کف بدترین ورود است؛ صبر برای برگشت)")
        elif action == "BUY" and _rsi_now > 75.0:
            action = "HOLD"
            reasons.insert(0, f"RSI {_rsi_now:.0f} بیش‌خرید شدید — سیگنال خرید وتو شد "
                              f"(خرید دنبال‌کننده در سقف پرریسک است؛ صبر برای اصلاح)")
    if action in ("BUY", "SELL") and entry is None:
        entry = price
        if action == "BUY":
            stop_loss = (nearest_support - 0.3 * atr) if nearest_support else price - 1.5 * atr
            risk = max(entry - stop_loss, atr)
            take_profit = nearest_resistance if (nearest_resistance and nearest_resistance > entry + risk) \
                else entry + 2.0 * risk
        else:
            stop_loss = (nearest_resistance + 0.3 * atr) if nearest_resistance else price + 1.5 * atr
            risk = max(stop_loss - entry, atr)
            take_profit = nearest_support if (nearest_support and nearest_support < entry - risk) \
                else entry - 2.0 * risk

    # ── قانون پرایس‌اکشن: ورود درست جای درست ────────────────────────────────
    # خرید امتیازی دقیقاً زیر یک مقاومت اثبات‌شده = ورود بد (ریسک برگشت از سطح).
    # صبر تا شکست سطح؛ مگر امتیاز خیلی قوی باشد (مومنتوم شکست) یا الگوی تأییدشده.
    if (action == "BUY" and not pattern_confirmed and nearest_resistance
            and 0 < nearest_resistance - price < 0.5 * atr and abs(score) < 40):
        action = "HOLD"
        entry = stop_loss = take_profit = None
        reasons.insert(0, f"قیمت درست زیر مقاومت {nearest_resistance:,.0f} است — "
                          f"صبر تا شکست سطح (ورود خرید اینجا ریسک برگشت دارد)")
    elif (action == "SELL" and not pattern_confirmed and nearest_support
            and 0 < price - nearest_support < 0.5 * atr and abs(score) < 40):
        action = "HOLD"
        entry = stop_loss = take_profit = None
        reasons.insert(0, f"قیمت درست بالای حمایت {nearest_support:,.0f} است — "
                          f"صبر تا شکست سطح (ورود فروش اینجا ریسک برگشت دارد)")

    if action == "HOLD" and (not reasons or "صبر" not in reasons[0]):
        reasons.insert(0, "سیگنال قطعی نیست — صبر تا تأیید الگو یا شکست سطح کلیدی")

    lvl_tag = ""
    if action == "BUY" and nearest_support:
        lvl_tag = f"S{round(nearest_support/1000)}"
    elif action == "SELL" and nearest_resistance:
        lvl_tag = f"R{round(nearest_resistance/1000)}"
    # امضا فقط از الگوی «تازه» (۵ کندل اخیر) — الگوی قدیمی نباید امضا را قفل کند
    if setup:
        pat_sig = setup.pattern
    else:
        fresh = next((h for h in candle_hits if len(g) - h.bar_index <= 5), None)
        pat_sig = fresh.label if fresh else "none"
    signature = f"{action}|{pat_sig}|{lvl_tag}"

    return GoldSignal(
        action=action, price=price, entry=entry, stop_loss=stop_loss,
        take_profit=take_profit, confidence=round(confidence, 2), score=score,
        regime=regime, strategy=strategy, adx=adx,
        supports=supports[:4], resistances=resistances[:4],
        nearest_support=nearest_support, nearest_resistance=nearest_resistance,
        pattern=setup.pattern if setup else None,
        pattern_confirmed=pattern_confirmed,
        chart_pattern=chart_pattern,
        candle_patterns=[h.as_dict() for h in candle_hits],
        indicators=_snap_early,
        indicator_signals=[(n, round(float(v), 2)) for n, v in eng_signals],
        reasons=reasons,
        correlation=corr_dict,
        signature=signature,
    )


def analyze(market: dict, *, min_abs_score: float = 22.0) -> GoldSignal:
    """تحلیل کامل طلای ۱۸ عیار: موتور ۳۶اندیکاتوری + الگوها + همبستگی جهانی."""
    g = market["gold18"]
    corr_pressure = 0.0
    corr_note = ""
    corr_dict: dict = {}
    if g is not None and market.get("ounce") is not None and market.get("usd") is not None:
        try:
            corr_rep = analyze_correlation(g, market["ounce"], market["usd"])
            corr_pressure = correlation_pressure(corr_rep)
            corr_note = corr_rep.note
            corr_dict = corr_rep.as_dict()
        except Exception as exc:
            logger.warning("تحلیل همبستگی ناموفق: %s", exc)
    return _analyze_core(g, symbol_id="IR_GOLD_18K", min_abs_score=min_abs_score,
                         corr_pressure=corr_pressure, corr_note=corr_note, corr_dict=corr_dict)


def analyze_tether(market: dict, *, min_abs_score: float = 22.0) -> GoldSignal:
    """تحلیل کامل تتر/تومان: همان موتور کامل + پرمیوم نسبت به دلار آزاد رسمی.

    تتر روی صرافی‌های ایرانی نظری برابر ۱ دلار است؛ اما به‌خاطر تقاضای کریپتو/
    خروج سرمایه معمولاً با «پرمیوم» نسبت به نرخ آزاد دلار معامله می‌شود. این
    پرمیوم دقیقاً نقش «حباب» طلا را بازی می‌کند: پرمیوم بالا = تتر گران / ریسک
    اصلاح، پرمیوم منفی = تتر ارزان نسبت به دلار رسمی.
    """
    t = market.get("tether")
    corr_pressure = 0.0
    corr_note = ""
    corr_dict: dict = {}
    if t is not None and market.get("usd") is not None:
        try:
            usd = market["usd"]
            idx = t.index
            usd_aligned = usd["close"].reindex(idx).ffill()
            actual = float(t["close"].iloc[-1])
            fair = float(usd_aligned.iloc[-1])
            premium = (actual / fair - 1.0) if fair > 0 else 0.0

            t_ret = t["close"].pct_change().dropna()
            u_ret = usd_aligned.pct_change().dropna()
            n = min(len(t_ret), len(u_ret))
            corr_usd = 0.0
            if n >= 20:
                a = t_ret.tail(n).reset_index(drop=True)
                b = u_ret.tail(n).reset_index(drop=True)
                c = np.corrcoef(a.values, b.values)[0, 1]
                corr_usd = 0.0 if np.isnan(c) else float(c)

            # فشار پیش‌بینی‌کننده: پرمیوم بالا → فشار فروش، پرمیوم پایین/منفی → فشار خرید
            corr_pressure = 0.0
            if premium > 0.03:
                corr_pressure = -float(np.clip((premium - 0.03) * 6, 0, 0.6))
            elif premium < -0.01:
                corr_pressure = float(np.clip((-premium) * 6, 0, 0.6))

            corr_note = (
                f"پرمیوم تتر نسبت به دلار آزاد: {premium*100:+.1f}٪. "
                + ("تتر گران‌تر از دلار رسمی معامله می‌شود (ریسک اصلاح)." if premium > 0.03
                   else "تتر نزدیک یا زیر نرخ دلار رسمی است (فرصت نسبی)." if premium < -0.01
                   else "پرمیوم در محدوده عادی است.")
            )
            corr_dict = {
                "fair_value": round(fair), "actual": round(actual),
                "bubble_pct": round(premium * 100, 2), "lag_days": 0,
                "corr_ounce": 0.0, "corr_usd": round(corr_usd, 2), "driver": "usd",
                "ounce_chg_5d_pct": 0.0, "usd_chg_5d_pct": 0.0, "fair_chg_5d_pct": 0.0,
                "note": corr_note,
            }
        except Exception as exc:
            logger.warning("محاسبه پرمیوم تتر ناموفق: %s", exc)
    return _analyze_core(t, symbol_id="USDT_IRT", min_abs_score=min_abs_score,
                         corr_pressure=corr_pressure, corr_note=corr_note, corr_dict=corr_dict)


if __name__ == "__main__":
    import sys, json
    sys.stdout.reconfigure(encoding="utf-8")
    from goldbot.data.data_sources import load_market
    m = load_market()
    sig = analyze(m)
    d = sig.as_dict()
    print(f"action={d['action']} score={d['score']} regime={d['regime']} "
          f"adx={d['adx']} pattern={d['pattern']} chart_pattern={d['chart_pattern']}")
    print(f"\nالگوهای کندلی اخیر ({len(d['candle_patterns'])}):")
    for cp in d['candle_patterns']:
        print(f"   bar{cp['bar_index']} {cp['label']} {cp['direction']}")
    print(f"\nحمایت‌ها: {d['supports']}\nمقاومت‌ها: {d['resistances']}")
    print(f"\nدلایل ({len(d['reasons'])}):")
    for r in d['reasons']:
        print("   -", r)
    print(f"\n#اندیکاتورهای رأی‌داده: {len(d['indicator_signals'])}")
