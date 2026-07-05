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

    x = list(range(len(g)))
    # حمایت‌ها (سبز) و مقاومت‌ها (قرمز)
    for s in signal.get("supports", []):
        ax_gold.axhline(s, color="#2e7d32", lw=1.1, ls="--", alpha=0.8)
        ax_gold.annotate(f"S {s:,.0f}", xy=(len(g) - 1, s), xytext=(2, 0),
                         textcoords="offset points", color="#2e7d32",
                         fontsize=7.5, va="center")
    for r in signal.get("resistances", []):
        ax_gold.axhline(r, color="#c62828", lw=1.1, ls="--", alpha=0.8)
        ax_gold.annotate(f"R {r:,.0f}", xy=(len(g) - 1, r), xytext=(2, 0),
                         textcoords="offset points", color="#c62828",
                         fontsize=7.5, va="center")

    # خط ارزش ذاتی/نظری (حباب)
    try:
        fair = build_fair_value_series(g_full, ounce_full, usd_full).tail(bars)
        ax_gold.plot(x, fair.values, color="#1565c0", lw=1.3, ls=":",
                     alpha=0.9, label="Fair value (intrinsic)")
    except Exception as exc:
        logger.debug("رسم ارزش ذاتی ناموفق: %s", exc)

    # خطوط ورود/حدضرر/حدسود
    action = signal.get("action", "HOLD")
    if signal.get("entry"):
        ax_gold.axhline(signal["entry"], color="#1565c0", lw=1.0, ls="-", alpha=0.6)
        if signal.get("stop_loss"):
            ax_gold.axhline(signal["stop_loss"], color="#d32f2f", lw=1.0, ls="-.", alpha=0.7)
            ax_gold.annotate("SL", xy=(0, signal["stop_loss"]), color="#d32f2f", fontsize=8)
        if signal.get("take_profit"):
            ax_gold.axhline(signal["take_profit"], color="#2e7d32", lw=1.0, ls="-.", alpha=0.7)
            ax_gold.annotate("TP", xy=(0, signal["take_profit"]), color="#2e7d32", fontsize=8)

    # مارکر خرید/فروش روی آخرین کندل
    last_price = float(g["close"].iloc[-1])
    if action == "BUY":
        ax_gold.annotate("BUY", xy=(len(g) - 1, g["low"].iloc[-1]),
                         xytext=(len(g) - 1, g["low"].iloc[-1] - (g["high"].max() - g["low"].min()) * 0.06),
                         ha="center", color="white", fontsize=9, fontweight="bold",
                         bbox=dict(boxstyle="round", fc="#2e7d32", ec="none"),
                         arrowprops=dict(arrowstyle="->", color="#2e7d32"))
    elif action == "SELL":
        ax_gold.annotate("SELL", xy=(len(g) - 1, g["high"].iloc[-1]),
                         xytext=(len(g) - 1, g["high"].iloc[-1] + (g["high"].max() - g["low"].min()) * 0.06),
                         ha="center", color="white", fontsize=9, fontweight="bold",
                         bbox=dict(boxstyle="round", fc="#c62828", ec="none"),
                         arrowprops=dict(arrowstyle="->", color="#c62828"))

    # --- علامت‌گذاری الگوهای کندلی اخیر روی خود کندل‌ها ---
    # bar_index در داده‌ی کامل است؛ به موقعیت پنجره‌ی نمایش نگاشت می‌شود.
    offset = len(g_full) - len(g)
    span = (g["high"].max() - g["low"].min()) or 1.0
    for cp in signal.get("candle_patterns", []):
        pos = cp.get("bar_index", -1) - offset
        if pos < 0 or pos >= len(g):
            continue  # خارج از پنجره‌ی نمایش
        bullish = cp.get("direction") == "BUY"
        color = "#2e7d32" if bullish else "#c62828"
        if bullish:
            ypt = float(g["low"].iloc[pos]) - span * 0.02
            ax_gold.plot(pos, ypt, marker="^", color=color, ms=8, zorder=5)
            ax_gold.annotate(cp.get("label", ""), xy=(pos, ypt),
                             xytext=(0, -10), textcoords="offset points",
                             ha="center", va="top", fontsize=6.5, color=color, rotation=45)
        else:
            ypt = float(g["high"].iloc[pos]) + span * 0.02
            ax_gold.plot(pos, ypt, marker="v", color=color, ms=8, zorder=5)
            ax_gold.annotate(cp.get("label", ""), xy=(pos, ypt),
                             xytext=(0, 10), textcoords="offset points",
                             ha="center", va="bottom", fontsize=6.5, color=color, rotation=45)

    # برچسب الگوی پرایس‌اکشن تأییدشده (در صورت وجود)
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
        ax_gold.text(0.01, 0.97, "\n".join(label_bits), transform=ax_gold.transAxes,
                     fontsize=7.5, va="top", color="#4527a0",
                     bbox=dict(boxstyle="round", fc="#ede7f6", ec="#b39ddb"))
    ax_gold.legend(loc="upper right", fontsize=7, framealpha=0.7)

    # --- پنل انس جهانی ---
    _plot_candles(ax_ounce, ounce, "Gold Ounce — XAU/USD (USD)")
    # --- پنل دلار ---
    _plot_candles(ax_usd, usd, "USD / IRR — Free market (Toman)")

    # عنوان کلی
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
