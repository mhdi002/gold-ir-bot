"""منابع داده طلای ۱۸ عیار / انس جهانی / دلار — همه رایگان.

سه منبع:
  1. tgju (بدون کلید): تاریخچه OHLC روزانه — geram18, price_dollar_rl, ons.
     ترتیب ستون‌های جدول tgju: [open, low, high, close, change, change_pct, date_g, date_j].
     واحد طلا/دلار در tgju «ریال» است.
  2. BrsApi (کلید کاربر): قیمت لحظه‌ای — IR_GOLD_18K, XAUUSD(انس), USD. واحد «تومان».
  3. yfinance (اختیاری): انس جهانی GC=F برای cross-check.

لایه نرمال‌سازی همه‌ی قیمت‌های داخلی (طلا و دلار) را به «تومان» تبدیل می‌کند
(ریال ÷ ۱۰). انس جهانی به دلار باقی می‌ماند.
"""

from __future__ import annotations

import logging
import os
from typing import Any

import numpy as np
import pandas as pd
import requests

logger = logging.getLogger(__name__)

_UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) gold-ir/1.0"}

TGJU_BASE = "https://api.tgju.org/v1/market/indicator/summary-table-data"
BRSAPI_URL = "https://api.brsapi.ir/Market/Gold_Currency.php"

# tgju symbol → معنای آن. ریال است؛ ÷۱۰ → تومان (به‌جز ons که دلار است).
TGJU_SYMBOLS = {
    "gold18": "geram18",         # طلای ۱۸ عیار (ریال)
    "usd": "price_dollar_rl",    # دلار آزاد (ریال)
    "ounce": "ons",              # انس جهانی طلا (دلار)
    "tether": "crypto-tether-irr",  # تتر/تومان بازار داخلی (ریال)
}

# کلیدهایی که واحدشان ریال است (÷۱۰ → تومان). ounce با دلار جهانی می‌ماند.
_RIAL_KEYS = ("gold18", "usd", "tether")

RIAL_TO_TOMAN = 10.0


# --------------------------------------------------------------------------- #
#  tgju — تاریخچه روزانه OHLC                                                  #
# --------------------------------------------------------------------------- #

def _to_float(cell: Any) -> float:
    """پاک‌سازی سلول tgju: حذف کاما، تگ HTML و کاراکترهای جهت‌دار."""
    if cell is None:
        return float("nan")
    s = str(cell)
    if "<" in s:
        import re
        m = re.search(r">([\-0-9.,]+)<", s)
        s = m.group(1) if m else re.sub(r"<[^>]+>", "", s)
    s = s.replace(",", "").replace("‏", "").replace("‎", "").strip()
    try:
        return float(s)
    except ValueError:
        return float("nan")


def fetch_tgju_history(symbol_key: str, *, to_toman: bool = True,
                       timeout: int = 20) -> pd.DataFrame:
    """تاریخچه روزانه OHLC را از tgju می‌گیرد.

    symbol_key: یکی از کلیدهای TGJU_SYMBOLS ('gold18' | 'usd' | 'ounce').
    خروجی: DataFrame با ستون‌های open/high/low/close و ایندکس تاریخ (صعودی).
    برای gold18/usd واحد تومان (در صورت to_toman). برای ounce واحد دلار.
    """
    if symbol_key not in TGJU_SYMBOLS:
        raise ValueError(f"symbol_key نامعتبر: {symbol_key}")
    tgju_sym = TGJU_SYMBOLS[symbol_key]
    url = f"{TGJU_BASE}/{tgju_sym}"
    resp = requests.get(url, headers=_UA, timeout=timeout)
    resp.raise_for_status()
    payload = resp.json()
    rows = payload.get("data", [])
    if not rows:
        raise RuntimeError(f"tgju برای {tgju_sym} داده خالی برگرداند")

    recs = []
    for r in rows:
        # ترتیب tgju: [open, low, high, close, change, change_pct, date_g, date_j]
        try:
            o = _to_float(r[0])
            lo = _to_float(r[1])
            hi = _to_float(r[2])
            c = _to_float(r[3])
            date_g = str(r[6]).strip()
        except (IndexError, TypeError):
            continue
        if any(np.isnan(x) for x in (o, lo, hi, c)):
            continue
        recs.append((date_g, o, hi, lo, c))

    df = pd.DataFrame(recs, columns=["date", "open", "high", "low", "close"])
    if df.empty:
        raise RuntimeError(f"tgju برای {tgju_sym} پس از پاک‌سازی داده‌ای نماند")
    df["date"] = pd.to_datetime(df["date"], format="%Y/%m/%d", errors="coerce")
    df = df.dropna(subset=["date"]).drop_duplicates(subset=["date"])
    df = df.sort_values("date").set_index("date")

    swap = df["high"] < df["low"]
    if swap.any():
        df.loc[swap, ["high", "low"]] = df.loc[swap, ["low", "high"]].values

    is_rial = symbol_key in _RIAL_KEYS
    if to_toman and is_rial:
        df[["open", "high", "low", "close"]] /= RIAL_TO_TOMAN

    df["volume"] = 0.0  # tgju حجم ندارد؛ ستون نمادین برای سازگاری mplfinance
    return df[["open", "high", "low", "close", "volume"]]


# --------------------------------------------------------------------------- #
#  tgju spot — قیمت لحظه‌ای از endpoint پروفایل (بدون نیاز به کلید API)         #
# --------------------------------------------------------------------------- #

_TGJU_PROFILE_UA = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                  "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
    "Accept": "application/json, text/plain, */*",
    "Referer": "https://www.tgju.org/",
}


def _parse_plain(summary: dict, field: str, div: float) -> float | None:
    """مقدار عددی یک فیلد summary را استخراج و به واحد درست تبدیل می‌کند."""
    v = summary.get(field, {}).get("plain", "")
    if not v:
        return None
    try:
        return float(str(v).replace(",", "")) / div
    except (ValueError, TypeError):
        return None


def fetch_tgju_spot(symbol_key: str, *, timeout: int = 12) -> dict[str, Any]:
    """قیمت لحظه‌ای + OHLC روز جاری را از tgju profile endpoint می‌گیرد (رایگان).

    خروجی: dict با کلیدهای price/open/high/low (تومان برای gold18/usd، دلار برای ounce).
    در صورت خطا dict خالی برمی‌گرداند.
    """
    if symbol_key not in TGJU_SYMBOLS:
        return {}
    tgju_sym = TGJU_SYMBOLS[symbol_key]
    url = f"https://api.tgju.org/v1/market/indicator/profile/{tgju_sym}"
    try:
        resp = requests.get(url, headers=_TGJU_PROFILE_UA, timeout=timeout)
        resp.raise_for_status()
        data = resp.json()
        summary = data.get("response", {}).get("summary", {})
        info = data.get("response", {}).get("info", {})
        if not summary:
            return {}
        is_rial = symbol_key in _RIAL_KEYS
        div = RIAL_TO_TOMAN if is_rial else 1.0
        price = _parse_plain(summary, "price", div)
        if price is None or price <= 0:
            return {}
        return {
            "price": price,
            "open":  _parse_plain(summary, "open",  div) or price,
            "high":  _parse_plain(summary, "high",  div) or price,
            "low":   _parse_plain(summary, "low",   div) or price,
            "time":  info.get("time", ""),
            "is_today": bool(info.get("is_today", False)),
        }
    except Exception as exc:
        logger.debug("tgju spot %s ناموفق: %s", symbol_key, exc)
        return {}


# --------------------------------------------------------------------------- #
#  BrsApi — قیمت لحظه‌ای (backup — ممکن است در دسترس نباشد)                    #
# --------------------------------------------------------------------------- #

def fetch_brsapi_live(api_key: str | None = None, *, timeout: int = 15) -> dict[str, Any]:
    """قیمت لحظه‌ای را از BrsApi می‌گیرد (واحد تومان). در صورت عدم دسترس، dict خالی."""
    api_key = api_key or os.getenv("BRSAPI_KEY", "")
    out: dict[str, Any] = {"gold18": None, "ounce": None, "usd": None,
                           "date": "", "time": "", "raw": None}
    if not api_key:
        return out
    try:
        resp = requests.get(BRSAPI_URL, params={"key": api_key},
                            headers=_UA, timeout=timeout)
        resp.raise_for_status()
        data = resp.json()
    except Exception as exc:
        logger.debug("BrsApi ناموفق (backup): %s", exc)
        return out

    out["raw"] = data
    items: list[dict] = []
    if isinstance(data, dict):
        items += data.get("gold", []) or []
        items += data.get("currency", []) or []
    elif isinstance(data, list):
        items = data

    for it in items:
        sym = str(it.get("symbol", "")).upper()
        price = it.get("price")
        try:
            price = float(price)
        except (TypeError, ValueError):
            continue
        if sym == "IR_GOLD_18K" and out["gold18"] is None:
            out["gold18"] = price
            out["date"] = it.get("date", out["date"])
            out["time"] = it.get("time", out["time"])
        elif sym in ("XAUUSD", "GOLD_OUNCE") and out["ounce"] is None:
            out["ounce"] = price
        elif sym == "USD" and out["usd"] is None:
            out["usd"] = price
    return out


# --------------------------------------------------------------------------- #
#  yfinance — انس جهانی (اختیاری، cross-check)                                 #
# --------------------------------------------------------------------------- #

def fetch_yfinance_ounce(period: str = "1y", interval: str = "1d") -> pd.DataFrame | None:
    """انس جهانی (GC=F) از yfinance. در صورت نبود کتابخانه/اینترنت None."""
    try:
        import yfinance as yf
    except Exception:
        logger.debug("yfinance نصب نیست")
        return None
    try:
        df = yf.download("GC=F", period=period, interval=interval,
                        progress=False, auto_adjust=False)
        if df is None or df.empty:
            return None
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        df = df.rename(columns=str.lower)[["open", "high", "low", "close"]]
        df["volume"] = 0.0
        df.index = pd.to_datetime(df.index).tz_localize(None)
        return df
    except Exception as exc:
        logger.debug("yfinance ناموفق: %s", exc)
        return None


# --------------------------------------------------------------------------- #
#  Orchestrator — سه سری نرمال‌شده + ادغام قیمت لحظه‌ای                         #
# --------------------------------------------------------------------------- #

def _merge_live_candle(df: pd.DataFrame,
                       live_data: "float | dict | None") -> pd.DataFrame:
    """آخرین قیمت لحظه‌ای را در کندل امروز ادغام می‌کند (یا کندل جدید می‌سازد).

    live_data: عدد (فقط close) یا dict با کلیدهای price/open/high/low.
    وقتی tgju spot داده می‌دهد، OHLC کامل روز جاری ادغام می‌شود.
    """
    if live_data is None or df.empty:
        return df
    if isinstance(live_data, (int, float)):
        live_price = float(live_data)
        op = hi = lo = live_price
    elif isinstance(live_data, dict):
        live_price = float(live_data.get("price") or 0)
        if live_price <= 0:
            return df
        op = float(live_data.get("open") or live_price)
        hi = float(live_data.get("high") or live_price)
        lo = float(live_data.get("low") or live_price)
    else:
        return df
    if live_price <= 0:
        return df
    df = df.copy()
    today = pd.Timestamp.now().normalize()
    last_date = df.index[-1].normalize()
    if today > last_date:
        new = pd.DataFrame(
            [[op, hi, lo, live_price, 0.0]],
            columns=["open", "high", "low", "close", "volume"],
            index=[today],
        )
        df = pd.concat([df, new])
    else:
        i = df.index[-1]
        df.at[i, "close"] = live_price
        df.at[i, "high"] = max(df.at[i, "high"], hi)
        df.at[i, "low"] = min(df.at[i, "low"], lo)
    return df


def load_market(api_key: str | None = None, *, lookback: int | None = 400,
                merge_live: bool = True) -> dict[str, Any]:
    """همه‌ی داده‌ها را بارگیری و نرمال می‌کند."""
    out: dict[str, Any] = {"gold18": None, "ounce": None, "usd": None, "tether": None,
                           "live": {}, "meta": {"ok": [], "failed": []}}

    for key in ("gold18", "usd", "ounce", "tether"):
        try:
            df = fetch_tgju_history(key)
            if lookback:
                df = df.tail(lookback)
            out[key] = df
            out["meta"]["ok"].append(f"tgju:{key}")
        except Exception as exc:
            out["meta"]["failed"].append(f"tgju:{key} ({exc})")
            logger.warning("tgju %s ناموفق: %s", key, exc)

    if out["ounce"] is None:
        yf_df = fetch_yfinance_ounce()
        if yf_df is not None:
            out["ounce"] = yf_df.tail(lookback) if lookback else yf_df
            out["meta"]["ok"].append("yfinance:ounce")

    # قیمت لحظه‌ای: tgju spot اول (رایگان، بدون کلید)، BrsApi به‌عنوان backup
    live: dict[str, Any] = {"gold18": None, "ounce": None, "usd": None, "tether": None,
                             "date": "", "time": "", "source": "none"}
    spot_raw: dict[str, dict] = {}  # key → {price, open, high, low, time}

    # --- منبع اول: tgju profile (رایگان) ---
    for k in ("gold18", "usd", "ounce", "tether"):
        sd = fetch_tgju_spot(k)
        if sd.get("price"):
            spot_raw[k] = sd
            live[k] = sd["price"]
            if not live["time"] and sd.get("time"):
                live["time"] = sd["time"]
    if spot_raw:
        live["source"] = "tgju_spot"
        out["meta"]["ok"].append("tgju:spot")
    else:
        out["meta"]["failed"].append("tgju:spot")

    # --- منبع دوم: BrsApi (backup) ---
    if not spot_raw:
        brs = fetch_brsapi_live(api_key)
        if any(brs.get(k) for k in ("gold18", "ounce", "usd")):
            for k in ("gold18", "ounce", "usd"):
                live[k] = brs.get(k)
            live["date"] = brs.get("date", "")
            live["time"] = brs.get("time", "")
            live["source"] = "brsapi"
            out["meta"]["ok"].append("brsapi:live")
        else:
            out["meta"]["failed"].append("brsapi:live")
    out["live"] = live

    if merge_live:
        for k in ("gold18", "usd", "ounce", "tether"):
            if out[k] is not None:
                # اگر tgju spot OHLC کامل داشت، همه ستون‌ها به‌روز می‌شوند
                live_val = spot_raw.get(k) or live.get(k)
                out[k] = _merge_live_candle(out[k], live_val)

    return out


def data_freshness(market: dict) -> dict[str, Any]:
    """بررسی تازگی و سلامت داده — برای راستی‌آزمایی صحت/به‌روز بودن."""
    import datetime as _dt
    rep: dict[str, Any] = {}
    today = pd.Timestamp.now().normalize()
    for k in ("gold18", "ounce", "usd", "tether"):
        df = market.get(k)
        if df is None or df.empty:
            rep[k] = {"ok": False, "reason": "بدون داده"}
            continue
        last = df.index[-1].normalize()
        age = (today - last).days
        rep[k] = {
            "ok": age <= 4,            # حداکثر ۴ روز (تعطیلی آخر هفته/بازار)
            "last_date": str(last.date()),
            "age_days": int(age),
            "rows": int(len(df)),
            "last_close": float(df["close"].iloc[-1]),
        }
    rep["live"] = {k: market["live"].get(k) for k in ("gold18", "ounce", "usd", "tether")}
    src = market["live"].get("source", "?")
    t = market["live"].get("time", "")
    d = market["live"].get("date", "")
    rep["live_time"] = f"{d} {t}".strip()
    rep["live_source"] = src
    return rep


if __name__ == "__main__":
    import sys
    sys.stdout.reconfigure(encoding="utf-8")
    logging.basicConfig(level=logging.INFO)
    m = load_market()
    for k in ("gold18", "ounce", "usd", "tether"):
        df = m[k]
        if df is None:
            print(f"{k}: ❌ داده‌ای نیست")
            continue
        print(f"\n=== {k} === ({len(df)} کندل، آخرین تاریخ {df.index[-1].date()})")
        print(df.tail(3).to_string())
    print("\nlive:", {k: m["live"].get(k) for k in ("gold18", "ounce", "usd", "tether")})
    print("meta:", m["meta"])
    import json
    print("\nfreshness:", json.dumps(data_freshness(m), ensure_ascii=False))
