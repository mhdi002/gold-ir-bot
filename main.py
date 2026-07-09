"""نقطه ورود CLI ربات تحلیل طلای ۱۸ عیار ایران.

دستورات:
  python main.py verify        # بررسی منابع داده، فرمول، اتصال بله و Ollama
  python main.py analyze-once  # یک تحلیل کامل و چاپ نتیجه (بدون ارسال)
  python main.py chart         # ساخت نمودار و ذخیره PNG
  python main.py explain       # تحلیل + متن فارسی (با LLM)
  python main.py send-once     # یک سیگنال را همین حالا به مشترکین بفرست (force)
  python main.py bot           # اجرای حلقه دائمی ربات (دریافت /start + ارسال خودکار)
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys

sys.stdout.reconfigure(encoding="utf-8")

try:
    from dotenv import load_dotenv
    load_dotenv()
except Exception:
    pass


def _setup_logging(level=logging.INFO):
    logging.basicConfig(level=level, format="%(asctime)s %(levelname)s %(message)s")


# --------------------------------------------------------------------------- #
def cmd_verify(args):
    from goldbot.data.data_sources import load_market, data_freshness
    from goldbot.data.correlation import analyze_correlation, fair_value_18k_toman
    print("══════════ بررسی سلامت سیستم ══════════\n")

    # ۱) داده
    print("۱) منابع داده:")
    api_key = os.getenv("BRSAPI_KEY", "")
    m = load_market(api_key)
    fr = data_freshness(m)
    for k in ("gold18", "ounce", "usd", "tether"):
        r = fr.get(k, {})
        mark = "✅" if r.get("ok") else "❌"
        print(f"   {mark} {k}: {r.get('rows','?')} کندل | آخرین {r.get('last_date','?')} "
              f"({r.get('age_days','?')} روز پیش) | قیمت {r.get('last_close','?'):,.0f}")
    src = fr.get("live_source", "?")
    print(f"   قیمت لحظه‌ای ({src}): {fr.get('live')} @ {fr.get('live_time')}")

    # ۲) فرمول
    print("\n۲) اعتبارسنجی فرمول (طلای نظری در برابر واقعی):")
    try:
        rep = analyze_correlation(m["gold18"], m["ounce"], m["usd"])
        print(f"   ارزش نظری: {rep.fair_value:,.0f} | واقعی: {rep.actual:,.0f} | "
              f"حباب: {rep.bubble*100:+.2f}% | محرک: {rep.driver} | تأخیر: {rep.lag_days} روز")
        ok = abs(rep.bubble) < 0.30
        print(f"   {'✅' if ok else '⚠️'} حباب در محدوده {'منطقی' if ok else 'غیرعادی'} است")
    except Exception as exc:
        print(f"   ❌ خطا: {exc}")

    print("\n۲ب) پرمیوم تتر نسبت به دلار آزاد:")
    try:
        from goldbot.analysis.analyzer import analyze_tether
        tsig = analyze_tether(m).as_dict()
        corr = tsig.get("correlation", {})
        print(f"   قیمت تتر: {corr.get('actual','?'):,.0f} | نرخ دلار: {corr.get('fair_value','?'):,.0f} | "
              f"پرمیوم: {corr.get('bubble_pct','?'):+}% | سیگنال: {tsig['action']}")
        ok2 = abs(corr.get('bubble_pct', 0) or 0) < 25
        print(f"   {'✅' if ok2 else '⚠️'} پرمیوم در محدوده {'منطقی' if ok2 else 'غیرعادی'} است")
    except Exception as exc:
        print(f"   ❌ خطا: {exc}")

    # ۳) Ollama
    print("\n۳) مدل محلی (Ollama):")
    try:
        import requests
        url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
        r = requests.get(f"{url}/api/tags", timeout=5)
        models = [x["name"] for x in r.json().get("models", [])]
        want = os.getenv("OLLAMA_MODEL", "qwen3.5-9b:latest")
        mark = "✅" if want in models else "⚠️"
        print(f"   {mark} مدل هدف: {want} | موجود: {models}")
    except Exception as exc:
        print(f"   ⚠️ Ollama در دسترس نیست ({exc}) — fallback قانون‌محور استفاده می‌شود")

    # ۴) بله
    print("\n۴) اتصال ربات بله:")
    try:
        from goldbot.bot.bale_bot import BaleBot
        bot = BaleBot()
        me = bot.get_me()
        if me.get("ok"):
            print(f"   ✅ متصل: @{me['result'].get('username')} (id {me['result'].get('id')})")
        else:
            print(f"   ❌ ناموفق: {me}")
    except Exception as exc:
        print(f"   ❌ خطا: {exc}")

    # ۵) اخبار
    print("\n۵) خبرگیری:")
    try:
        from goldbot.intel.news_ir import gather_iran_news
        nw = gather_iran_news()
        total = len(nw["fa"]) + len(nw["en"]) + len(nw["gdelt"])
        mark = "✅" if total else "⚠️"
        print(f"   {mark} {total} تیتر ({len(nw['sources_ok'])} منبع فعال)")
    except Exception as exc:
        print(f"   ⚠️ خطا: {exc}")

    print("\n══════════ پایان بررسی ══════════")


def _get_analyzer(asset: str):
    from goldbot.analysis.analyzer import analyze, analyze_tether
    return analyze_tether if asset == "tether" else analyze


def cmd_analyze_once(args):
    from goldbot.data.data_sources import load_market
    m = load_market(os.getenv("BRSAPI_KEY", ""))
    sig = _get_analyzer(args.asset)(m).as_dict()
    print(json.dumps(sig, ensure_ascii=False, indent=2))


def cmd_chart(args):
    from goldbot.data.data_sources import load_market
    from goldbot.bot.chart import render_chart, render_tether_chart
    m = load_market(os.getenv("BRSAPI_KEY", ""))
    sig = _get_analyzer(args.asset)(m).as_dict()
    if args.asset == "tether":
        out = args.out or "output/chart_tether.png"
        path = render_tether_chart(m, sig, out)
    else:
        out = args.out or "output/chart.png"
        path = render_chart(m, sig, out)
    print(f"✅ چارت ساخته شد: {path}")


def cmd_explain(args):
    from goldbot.data.data_sources import load_market
    from goldbot.intel.news_ir import gather_iran_news
    from goldbot.intel.llm_explain import explain
    m = load_market(os.getenv("BRSAPI_KEY", ""))
    sig = _get_analyzer(args.asset)(m).as_dict()
    news = gather_iran_news()
    text, raw = explain(sig, news, use_llm=not args.no_llm, asset=args.asset)
    print(f"[منبع تحلیل: {raw.get('_source')}]\n")
    print(text)


def cmd_send_once(args):
    from goldbot.bot.bale_bot import BaleBot
    from goldbot.bot.runner import run_analysis_cycle
    bot = BaleBot()
    res = run_analysis_cycle(bot, force=True, use_llm=not args.no_llm, send_hold=True,
                              asset=args.asset)
    print(json.dumps(res, ensure_ascii=False, indent=2))


def cmd_bot(args):
    from goldbot.bot.runner import run_bot
    run_bot(analysis_interval_min=args.interval, use_llm=not args.no_llm,
            send_hold=args.send_hold, heartbeat_hours=args.heartbeat,
            include_tether=not args.no_tether)


def main():
    p = argparse.ArgumentParser(description="ربات تحلیل طلای ۱۸ عیار ایران")
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("verify", help="بررسی سلامت همه اجزا")

    pa = sub.add_parser("analyze-once", help="یک تحلیل و چاپ JSON")
    pa.add_argument("--asset", choices=["gold", "tether"], default="gold")

    pc = sub.add_parser("chart", help="ساخت نمودار")
    pc.add_argument("--out", default=None)
    pc.add_argument("--asset", choices=["gold", "tether"], default="gold")

    pe = sub.add_parser("explain", help="تحلیل + متن فارسی")
    pe.add_argument("--no-llm", action="store_true", help="بدون Ollama (fallback قانون‌محور)")
    pe.add_argument("--asset", choices=["gold", "tether"], default="gold")

    ps = sub.add_parser("send-once", help="ارسال فوری سیگنال به مشترکین")
    ps.add_argument("--no-llm", action="store_true")
    ps.add_argument("--asset", choices=["gold", "tether"], default="gold")

    pb = sub.add_parser("bot", help="اجرای حلقه دائمی ربات")
    pb.add_argument("--interval", type=int, default=10, help="فاصله تحلیل (دقیقه)")
    pb.add_argument("--no-llm", action="store_true")
    pb.add_argument("--send-hold", action="store_true", help="سیگنال HOLD هم ارسال شود")
    pb.add_argument("--heartbeat", type=float, default=6.0,
                    help="هر چند ساعت بی‌پیامی، پیام «فعال است» بفرست (۰=خاموش)")
    pb.add_argument("--no-tether", action="store_true",
                    help="تحلیل تتر را در حلقه ربات غیرفعال کن (فقط طلا)")

    args = p.parse_args()
    _setup_logging()
    {
        "verify": cmd_verify,
        "analyze-once": cmd_analyze_once,
        "chart": cmd_chart,
        "explain": cmd_explain,
        "send-once": cmd_send_once,
        "bot": cmd_bot,
    }[args.cmd](args)


if __name__ == "__main__":
    main()
