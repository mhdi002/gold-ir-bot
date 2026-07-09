"""نمودار سه‌پنلی کندل‌استیک: طلای ۱۸ع + انس جهانی + دلار.

روی پنل طلای ۱۸ع رسم می‌شود:
  - خطوط حمایت (سبز) و مقاومت (قرمز)
  - خط ارزش ذاتی/نظری (نقطه‌چین آبی) برای دیدن حباب
  - مارکر نقطه خرید/فروش (▲/▼) و خطوط نقطه‌چین ورود/حدضرر/حدسود
  - برچسب نام الگوی شناسایی‌شده

برچسب‌های روی نمودار انگلیسی/عددی‌اند (رندر مطمئن در matplotlib)؛ متن کامل فارسی
در caption پیام بله می‌آید. خروجی: فایل PNG.
"""

from __future__ import annotations

import logging
import os

import matplotlib
matplotlib.use("Agg")  # بدون نمایشگر — thread-safe
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd

try:
    import mplfinance as mpf
except Exception as exc:  # pragma: no cover
    mpf = None
    logging.getLogger(__name__).error("mplfinance نصب نیست: %s", exc)

from goldbot.data.correlation import build_fair_value_series

try:
    import jdatetime as _jdt
except Exception:  # pragma: no cover
    _jdt = None

logger = logging.getLogger(__name__)

_MC = None


def _style():
    global _MC
    if mpf is None:
        return None, None
    if _MC is None:
        _MC = mpf.make_marketcolors(up="#26a69a", down="#ef5350",
                                    edge="inherit", wick="inherit", volume="in")
    style = mpf.make_mpf_style(marketcolors=_MC, gridstyle=":", gridcolor="#dddddd",
                               facecolor="white", figcolor="white",
                               rc={"axes.labelsize": 9, "ytick.labelsize": 8,
                                   "xtick.labelsize": 8})
    return _MC, style


def _jalali_xaxis(ax, df: pd.DataFrame):
    """برچسب محور X را از میلادی به شمسی (جلالی) تبدیل می‌کند."""
    if _jdt is None:
        return
    try:
        n = len(df)
        ticks = [t for t in ax.get_xticks() if -0.5 <= t < n]
        labels = []
        for t in ticks:
            idx = int(round(t))
            idx = max(0, min(idx, n - 1))
            gdate = pd.Timestamp(df.index[idx]).date()
            jd = _jdt.date.fromgregorian(date=gdate)
            labels.append(f"{jd.year}/{jd.month:02d}/{jd.day:02d}")
        if labels:
            ax.set_xticks(ticks)
            ax.set_xticklabels(labels, fontsize=7.5, rotation=30, ha="right")
    except Exception as exc:
        logger.debug("تبدیل تاریخ شمسی ناموفق: %s", exc)


def _plot_candles(ax, df: pd.DataFrame, title: str):
    """کندل‌استیک یک سری را روی محور داده‌شده رسم می‌کند."""
    _, style = _style()
    mpf.plot(df, type="candle", ax=ax, style=style, datetime_format="%m-%d",
             xrotation=0, show_nontrading=False)
    ax.set_title(title, fontsize=10, fontweight="bold", loc="left")
    ax.set_ylabel("")  # حذف برچسب «Price» برای جلوگیری از تداخل با اعداد سطوح
    ax.yaxis.set_label_position("right")
    ax.yaxis.tick_right()
    ax.margins(x=0.01)
    _jalali_xaxis(ax, df)


def _annotate_signal_panel(ax, full_df: pd.DataFrame, df: pd.DataFrame, signal: dict,
                           *, fair_series: pd.Series | None = None,
                           fair_label: str = "Fair value (intrinsic)") -> None:
    """S/R، خط ارزش ذاتی، ورود/حدضرر/حدسود، مارکر خرید/فروش و الگوهای کندلی
    را روی محور یک دارایی رسم می‌کند. مشترک بین طلا و تتر."""
    x = list(range(len(df)))
    for s in signal.get("supports", []):
        ax.axhline(s, color="#2e7d32", lw=1.1, ls="--", alpha=0.8)
        ax.annotate(f"S {s:,.0f}", xy=(len(df) - 1, s), xytext=(2, 0),
                    textcoords="offset points", color="#2e7d32", fontsize=7.5, va="center")
    for r in signal.get("resistances", []):
        ax.axhline(r, color="#c62828", lw=1.1, ls="--", alpha=0.8)
        ax.annotate(f"R {r:,.0f}", xy=(len(df) - 1, r), xytext=(2, 0),
                    textcoords="offset points", color="#c62828", fontsize=7.5, va="center")

    if fair_series is not None:
        try:
            ax.plot(x, fair_series.values, color="#1565c0", lw=1.3, ls=":",
                    alpha=0.9, label=fair_label)
        except Exception as exc:
            logger.debug("رسم ارزش ذاتی ناموفق: %s", exc)

    action = signal.get("action", "HOLD")
    if signal.get("entry"):
        ax.axhline(signal["entry"], color="#1565c0", lw=1.0, ls="-", alpha=0.6)
        if signal.get("stop_loss"):
            ax.axhline(signal["stop_loss"], color="#d32f2f", lw=1.0, ls="-.", alpha=0.7)
            ax.annotate("SL", xy=(0, signal["stop_loss"]), color="#d32f2f", fontsize=8)
        if signal.get("take_profit"):
            ax.axhline(signal["take_profit"], color="#2e7d32", lw=1.0, ls="-.", alpha=0.7)
            ax.annotate("TP", xy=(0, signal["take_profit"]), color="#2e7d32", fontsize=8)

    if action == "BUY":
        ax.annotate("BUY", xy=(len(df) - 1, df["low"].iloc[-1]),
                    xytext=(len(df) - 1, df["low"].iloc[-1] - (df["high"].max() - df["low"].min()) * 0.06),
                    ha="center", color="white", fontsize=9, fontweight="bold",
                    bbox=dict(boxstyle="round", fc="#2e7d32", ec="none"),
                    arrowprops=dict(arrowstyle="->", color="#2e7d32"))
    elif action == "SELL":
        ax.annotate("SELL", xy=(len(df) - 1, df["high"].iloc[-1]),
                    xytext=(len(df) - 1, df["high"].iloc[-1] + (df["high"].max() - df["low"].min()) * 0.06),
                    ha="center", color="white", fontsize=9, fontweight="bold",
                    bbox=dict(boxstyle="round", fc="#c62828", ec="none"),
                    arrowprops=dict(arrowstyle="->", color="#c62828"))

    offset = len(full_df) - len(df)
    span = (df["high"].max() - df["low"].min()) or 1.0
    for cp in signal.get("candle_patterns", []):
        pos = cp.get("bar_index", -1) - offset
        if pos < 0 or pos >= len(df):
            continue
        bullish = cp.get("direction") == "BUY"
        color = "#2e7d32" if bullish else "#c62828"
        if bullish:
            ypt = float(df["low"].iloc[pos]) - span * 0.02
            ax.plot(pos, ypt, marker="^", color=color, ms=8, zorder=5)
            ax.annotate(cp.get("label", ""), xy=(pos, ypt), xytext=(0, -10),
                        textcoords="offset points", ha="center", va="top",
                        fontsize=6.5, color=color, rotation=45)
        else:
            ypt = float(df["high"].iloc[pos]) + span * 0.02
            ax.plot(pos, ypt, marker="v", color=color, ms=8, zorder=5)
            ax.annotate(cp.get("label", ""), xy=(pos, ypt), xytext=(0, 10),
                        textcoords="offset points", ha="center", va="bottom",
                        fontsize=6.5, color=color, rotation=45)

    pat = signal.get("pattern")
    label_bits = []
    if pat:
        label_bits.append(f"Setup: {pat}" + (" ✓confirmed" if signal.get("pattern_confirmed") else ""))
    if signal.get("chart_pattern") and signal["chart_pattern"] != "none":
        label_bits.append(f"Chart: {signal['chart_pattern']}")
    cp_count = len(signal.get("candle_patterns", []))
    if cp_count:
        label_bits.append(f"{cp_count} candle patterns marked (▲bull ▼bear)")
    if label_bits:
        ax.text(0.01, 0.97, "\n".join(label_bits), transform=ax.transAxes,
                fontsize=7.5, va="top", color="#4527a0",
                bbox=dict(boxstyle="round", fc="#ede7f6", ec="#b39ddb"))
    ax.legend(loc="upper right", fontsize=7, framealpha=0.7)


def render_chart(market: dict, signal: dict, out_path: str,
                 *, bars: int = 90) -> str:
    """نمودار سه‌پنلی را می‌سازد و در out_path ذخیره می‌کند. مسیر فایل را برمی‌گرداند."""
    if mpf is None:
        raise RuntimeError("mplfinance نصب نیست؛ نمی‌توان چارت ساخت")

    g_full = market["gold18"]
    ounce_full = market["ounce"]
    usd_full = market["usd"]
    g = g_full.tail(bars)
    ounce = ounce_full.tail(bars)
    usd = usd_full.tail(bars)

    fig = plt.figure(figsize=(11, 12), dpi=110)
    gs = fig.add_gridspec(3, 1, height_ratios=[1.6, 1, 1], hspace=0.28)
    ax_gold = fig.add_subplot(gs[0])
    ax_ounce = fig.add_subplot(gs[1])
    ax_usd = fig.add_subplot(gs[2])

    # --- پنل طلای ۱۸ عیار ---
    _plot_candles(ax_gold, g, "Gold 18K — Iran (Toman/gram)")
    try:
        fair = build_fair_value_series(g_full, ounce_full, usd_full).tail(bars)
    except Exception:
        fair = None
    _annotate_signal_panel(ax_gold, g_full, g, signal, fair_series=fair)

    # --- پنل انس جهانی ---
    _plot_candles(ax_ounce, ounce, "Gold Ounce — XAU/USD (USD)")
    # --- پنل دلار ---
    _plot_candles(ax_usd, usd, "USD / IRR — Free market (Toman)")

    # عنوان کلی
    action = signal.get("action", "HOLD")
    last_price = float(g["close"].iloc[-1])
    corr = signal.get("correlation", {})
    bubble = corr.get("bubble_pct", "?")
    head = (f"Iran Gold Analysis  |  {action}  |  "
            f"Price {last_price:,.0f} T  |  Bubble {bubble}%  |  "
            f"{g.index[-1].date()}")
    fig.suptitle(head, fontsize=12, fontweight="bold", y=0.995)

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    logger.info("چارت ذخیره شد: %s", out_path)
    return out_path


def render_tether_chart(market: dict, signal: dict, out_path: str,
                        *, bars: int = 90) -> str:
    """نمودار دوپنلی تتر/تومان + دلار آزاد (برای مقایسه پرمیوم)."""
    if mpf is None:
        raise RuntimeError("mplfinance نصب نیست؛ نمی‌توان چارت ساخت")

    t_full = market["tether"]
    usd_full = market["usd"]
    t = t_full.tail(bars)
    usd = usd_full.tail(bars)

    fig = plt.figure(figsize=(11, 8.5), dpi=110)
    gs = fig.add_gridspec(2, 1, height_ratios=[1.5, 1], hspace=0.28)
    ax_t = fig.add_subplot(gs[0])
    ax_usd = fig.add_subplot(gs[1])

    _plot_candles(ax_t, t, "Tether (USDT) — Iran free market (Toman)")
    try:
        idx = t_full.index
        fair = usd_full["close"].reindex(idx).ffill().tail(bars)
    except Exception:
        fair = None
    _annotate_signal_panel(ax_t, t_full, t, signal, fair_series=fair,
                           fair_label="Official USD rate (peg)")

    _plot_candles(ax_usd, usd, "USD / IRR — Free market (Toman)")

    action = signal.get("action", "HOLD")
    last_price = float(t["close"].iloc[-1])
    corr = signal.get("correlation", {})
    premium = corr.get("bubble_pct", "?")
    head = (f"Tether (USDT/IRT) Analysis  |  {action}  |  "
            f"Price {last_price:,.0f} T  |  Premium {premium}%  |  "
            f"{t.index[-1].date()}")
    fig.suptitle(head, fontsize=12, fontweight="bold", y=0.995)

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    logger.info("چارت تتر ذخیره شد: %s", out_path)
    return out_path


if __name__ == "__main__":
    import sys
    sys.stdout.reconfigure(encoding="utf-8")
    logging.basicConfig(level=logging.INFO)
    from goldbot.data.data_sources import load_market
    from goldbot.analysis.analyzer import analyze
    m = load_market()
    sig = analyze(m).as_dict()
    path = render_chart(m, sig, "output/chart_test.png")
    print(f"چارت ساخته شد: {path}")
