"""رابطه طلای ۱۸ عیار ⇄ انس جهانی ⇄ دلار: فرمول، حباب و تأخیر (lead-lag).

فرمول پایه (تأییدشده با داده واقعی، خطای پایه ~۱٪):
    قیمت گرم ۱۸ع (ریال) = انس_USD × دلار_ریال × 0.75 / 31.1035

که:
  - 31.1035 = گرم در هر اونس تروی
  - 0.75    = عیار ۱۸ (۷۵۰ از ۱۰۰۰)

معادل بازاری: مظنه = (انس × دلار) / 9.5742 ، گرم۱۸ = مظنه / 4.33

«حباب» = (قیمت واقعی بازار ÷ قیمت نظری) − ۱.
حباب بالا → ریسک فروش/اشباع؛ حباب پایین/منفی → فرصت خرید نسبت به ارزش ذاتی.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

GRAMS_PER_OUNCE = 31.1035
PURITY_18K = 0.750
RIAL_PER_TOMAN = 10.0


def fair_value_18k_toman(ounce_usd: float, usd_toman: float) -> float:
    """قیمت نظری (ارزش ذاتی) هر گرم طلای ۱۸ عیار به تومان."""
    usd_rial = usd_toman * RIAL_PER_TOMAN
    fair_rial = ounce_usd * usd_rial * PURITY_18K / GRAMS_PER_OUNCE
    return fair_rial / RIAL_PER_TOMAN


def bubble_pct(actual_18k_toman: float, ounce_usd: float, usd_toman: float) -> float:
    """درصد حباب طلای ۱۸ عیار نسبت به ارزش نظری (۰.۰۵ = +۵٪)."""
    fair = fair_value_18k_toman(ounce_usd, usd_toman)
    if fair <= 0:
        return 0.0
    return actual_18k_toman / fair - 1.0


@dataclass
class CorrelationReport:
    fair_value: float
    actual: float
    bubble: float
    lag_days: int
    corr_ounce: float
    corr_usd: float
    driver: str
    ounce_chg_5d: float
    usd_chg_5d: float
    fair_chg_5d: float
    note: str = ""

    def as_dict(self) -> dict:
        return {
            "fair_value": round(self.fair_value),
            "actual": round(self.actual),
            "bubble_pct": round(self.bubble * 100, 2),
            "lag_days": self.lag_days,
            "corr_ounce": round(self.corr_ounce, 2),
            "corr_usd": round(self.corr_usd, 2),
            "driver": self.driver,
            "ounce_chg_5d_pct": round(self.ounce_chg_5d * 100, 2),
            "usd_chg_5d_pct": round(self.usd_chg_5d * 100, 2),
            "fair_chg_5d_pct": round(self.fair_chg_5d * 100, 2),
            "note": self.note,
        }


def _pct_change_n(s: pd.Series, n: int) -> float:
    if len(s) <= n or s.iloc[-1 - n] == 0:
        return 0.0
    return float(s.iloc[-1] / s.iloc[-1 - n] - 1.0)


def _best_lag(domestic_ret: pd.Series, driver_ret: pd.Series, max_lag: int = 5) -> tuple[int, float]:
    """بهترین تأخیر: محرک (انس/دلار) چند روز جلوتر، طلای داخلی را بهتر توضیح می‌دهد؟"""
    best_lag, best_corr = 0, -2.0
    n = min(len(domestic_ret), len(driver_ret))
    if n < 20:
        return 0, 0.0
    d = domestic_ret.tail(n).reset_index(drop=True)
    x = driver_ret.tail(n).reset_index(drop=True)
    for lag in range(0, max_lag + 1):
        if lag == 0:
            a, b = d, x
        else:
            a, b = d.iloc[lag:], x.iloc[:-lag]
        if len(a) < 15:
            continue
        c = np.corrcoef(a.values, b.values)[0, 1]
        if np.isnan(c):
            continue
        if c > best_corr:
            best_corr, best_lag = c, lag
    return best_lag, (0.0 if best_corr < -1.5 else best_corr)


def build_fair_value_series(gold18: pd.DataFrame, ounce: pd.DataFrame,
                            usd: pd.DataFrame) -> pd.Series:
    """سری زمانی قیمت نظری گرم ۱۸ع (تومان) با هم‌ترازی تاریخ‌ها."""
    idx = gold18.index
    o = ounce["close"].reindex(idx).ffill()
    d = usd["close"].reindex(idx).ffill()
    usd_rial = d * RIAL_PER_TOMAN
    fair_rial = o * usd_rial * PURITY_18K / GRAMS_PER_OUNCE
    return (fair_rial / RIAL_PER_TOMAN).rename("fair_value")


def analyze_correlation(gold18: pd.DataFrame, ounce: pd.DataFrame,
                        usd: pd.DataFrame) -> CorrelationReport:
    """گزارش کامل رابطه طلا/انس/دلار: حباب فعلی، تأخیر و محرک غالب."""
    actual = float(gold18["close"].iloc[-1])
    ounce_now = float(ounce["close"].iloc[-1])
    usd_now = float(usd["close"].iloc[-1])
    fair = fair_value_18k_toman(ounce_now, usd_now)
    bub = actual / fair - 1.0 if fair > 0 else 0.0

    idx = gold18.index
    g_ret = gold18["close"].pct_change().dropna()
    o_ret = ounce["close"].reindex(idx).ffill().pct_change().dropna()
    u_ret = usd["close"].reindex(idx).ffill().pct_change().dropna()

    lag_o, corr_o = _best_lag(g_ret, o_ret)
    lag_u, corr_u = _best_lag(g_ret, u_ret)
    if corr_o + corr_u > 0:
        lag = int(round((lag_o * max(corr_o, 0) + lag_u * max(corr_u, 0))
                        / max(corr_o + corr_u, 1e-9)))
    else:
        lag = max(lag_o, lag_u)

    ounce_chg = _pct_change_n(ounce["close"].reindex(idx).ffill(), 5)
    usd_chg = _pct_change_n(usd["close"].reindex(idx).ffill(), 5)
    fair_series = build_fair_value_series(gold18, ounce, usd)
    fair_chg = _pct_change_n(fair_series, 5)

    if abs(ounce_chg) > 1.5 * abs(usd_chg) + 1e-9:
        driver = "ounce"
    elif abs(usd_chg) > 1.5 * abs(ounce_chg) + 1e-9:
        driver = "usd"
    else:
        driver = "balanced"

    note = (
        f"حباب فعلی {bub*100:+.1f}٪. محرک غالب: "
        + {"ounce": "انس جهانی", "usd": "دلار", "balanced": "هردو متوازن"}[driver]
        + f". طلای داخلی با ~{lag} روز تأخیر محرک جهانی را دنبال می‌کند."
    )

    return CorrelationReport(
        fair_value=fair, actual=actual, bubble=bub, lag_days=lag,
        corr_ounce=corr_o, corr_usd=corr_u, driver=driver,
        ounce_chg_5d=ounce_chg, usd_chg_5d=usd_chg, fair_chg_5d=fair_chg,
        note=note,
    )


def correlation_pressure(report: CorrelationReport) -> float:
    """فشار پیش‌بینی‌کننده در بازه [-1, 1] برای ترکیب با سیگنال تکنیکال."""
    p = 0.0
    p += float(np.clip(report.fair_chg_5d * 8, -0.6, 0.6))
    if report.bubble > 0.06:
        p -= float(np.clip((report.bubble - 0.06) * 4, 0, 0.5))
    elif report.bubble < -0.02:
        p += float(np.clip((-report.bubble) * 4, 0, 0.5))
    return float(np.clip(p, -1.0, 1.0))


if __name__ == "__main__":
    import sys
    sys.stdout.reconfigure(encoding="utf-8")
    from goldbot.data.data_sources import load_market
    m = load_market()
    rep = analyze_correlation(m["gold18"], m["ounce"], m["usd"])
    print("گزارش همبستگی:")
    for k, v in rep.as_dict().items():
        print(f"  {k}: {v}")
    print(f"  فشار همبستگی: {correlation_pressure(rep):+.3f}")
