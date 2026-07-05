"""حلقه اصلی ربات: دریافت /start + ارسال خودکار سیگنال جدید.

دو کار را با هم انجام می‌دهد:
  ۱. مرتب getUpdates می‌زند؛ هرکس /start بزند مشترک می‌شود و پیام خوش‌آمد می‌گیرد.
  ۲. هر `analysis_interval` دقیقه بازار را تحلیل می‌کند؛ اگر «امضای سیگنال» نسبت به
     آخرین ارسال تغییر کرده باشد (و سیگنال قابل‌ارائه باشد)، نمودار + متن را برای
     همه مشترکین می‌فرستد.

طبق انتخاب کاربر: ارسال فقط هنگام «سیگنال جدید» (کم‌نویز).
"""

from __future__ import annotations

import logging
import os
import time

from goldbot.analysis.analyzer import analyze
from goldbot.bot.bale_bot import BaleBot, WELCOME, GOODBYE, extract_commands
from goldbot.bot.chart import render_chart
from goldbot.data.data_sources import load_market
from goldbot.intel.llm_explain import explain
from goldbot.intel.news_ir import gather_iran_news
from goldbot.bot import state as st

logger = logging.getLogger(__name__)

# خروجی در ریشه پروژه (سه پوشه بالاتر از goldbot/bot/runner.py)
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUTPUT_DIR = os.path.join(_PROJECT_ROOT, "output")


def run_analysis_cycle(bot: BaleBot, *, force: bool = False,
                       use_llm: bool = True, send_hold: bool = False) -> dict:
    """یک چرخه تحلیل کامل. اگر سیگنال جدید بود به مشترکین می‌فرستد.

    force: حتی اگر سیگنال جدید نباشد بفرست (برای تست).
    send_hold: آیا سیگنال HOLD هم ارسال شود؟ (پیش‌فرض خیر — فقط BUY/SELL)
    خروجی: dict خلاصه نتیجه.
    """
    api_key = os.getenv("BRSAPI_KEY", "")
    market = load_market(api_key)
    if market["gold18"] is None:
        logger.error("داده طلا در دسترس نیست؛ چرخه لغو شد")
        return {"ok": False, "reason": "no_data"}

    sig_obj = analyze(market)
    sig = sig_obj.as_dict()
    signature = sig["signature"]
    action = sig["action"]

    is_new = st.is_new_signal(signature)
    presentable = action in ("BUY", "SELL") or send_hold

    summary = {"ok": True, "action": action, "signature": signature,
               "is_new": is_new, "sent": False, "subscribers": len(st.get_subscribers())}

    if not (force or (is_new and presentable)):
        logger.info("سیگنال جدید/قابل‌ارائه نیست (action=%s, new=%s) — ارسال نشد",
                    action, is_new)
        # امضا را به‌روز کن تا تغییرات HOLD ردیابی شوند ولی ارسال نشود
        st.update_signal(signature, action, time.time())
        return summary

    subs = st.get_subscribers()
    if not subs:
        logger.info("مشترکی وجود ندارد؛ سیگنال %s آماده بود ولی گیرنده‌ای نیست", action)
        st.update_signal(signature, action, time.time())
        summary["reason"] = "no_subscribers"
        return summary

    # اخبار + تحلیل متنی + چارت
    news = gather_iran_news()
    text, raw = explain(sig, news, use_llm=use_llm)
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    chart_path = os.path.join(OUTPUT_DIR, "signal_chart.png")
    try:
        render_chart(market, sig, chart_path)
        has_chart = True
    except Exception as exc:
        logger.error("ساخت چارت ناموفق: %s", exc)
        has_chart = False

    sent = 0
    for cid in subs:
        try:
            if has_chart:
                # کپشن کوتاه + متن کامل جداگانه (کپشن بله محدود است)
                bot.send_photo(cid, chart_path, caption=_short_caption(sig))
                bot.send_message(cid, text)
            else:
                bot.send_message(cid, text)
            sent += 1
        except Exception as exc:
            logger.warning("ارسال به %s ناموفق: %s", cid, exc)

    st.update_signal(signature, action, time.time())
    summary["sent"] = True
    summary["sent_count"] = sent
    summary["analysis_source"] = raw.get("_source")
    logger.info("سیگنال %s برای %d مشترک ارسال شد", action, sent)
    return summary


def _short_caption(sig: dict) -> str:
    emoji = {"BUY": "🟢 خرید", "SELL": "🔴 فروش", "HOLD": "🟡 صبر"}.get(sig["action"], sig["action"])
    cap = [f"📊 طلای ۱۸ عیار — {emoji}",
           f"💰 {sig['price']:,} تومان/گرم"]
    if sig.get("entry"):
        cap.append(f"🎯 ورود {sig['entry']:,} | حدضرر {sig['stop_loss']:,} | حدسود {sig['take_profit']:,}")
    corr = sig.get("correlation", {})
    if corr:
        cap.append(f"🌍 حباب {corr.get('bubble_pct')}%")
    cap.append("👇 تحلیل کامل در پیام بعدی")
    return "\n".join(cap)


def poll_updates(bot: BaleBot) -> int:
    """یک‌بار getUpdates می‌زند، /start را ثبت و /stop را حذف می‌کند.

    خروجی: تعداد مشترک جدید اضافه‌شده.
    """
    offset = st.get_offset()
    updates = bot.get_updates(offset=offset, timeout=20)
    if not updates:
        return 0
    starts, stops, next_offset = extract_commands(updates)
    if next_offset:
        st.set_offset(next_offset)

    # --- ثبت مشترکین جدید ---
    new = 0
    for cid in starts:
        if st.add_subscriber(cid):
            bot.send_message(cid, WELCOME)
            new += 1
        else:
            bot.send_message(cid, "شما از قبل مشترک هستید ✅ منتظر سیگنال‌های جدید بمانید.")

    # --- لغو اشتراک ---
    for cid in stops:
        st.remove_subscriber(cid)
        bot.send_message(cid, GOODBYE)
        logger.info("اشتراک %s لغو شد", cid)

    return new


def _get_live_price(api_key: str) -> float | None:
    """قیمت لحظه‌ای طلا را سریع (فقط tgju spot) می‌گیرد."""
    try:
        from goldbot.data.data_sources import fetch_tgju_spot
        sd = fetch_tgju_spot("gold18", timeout=8)
        return sd.get("price") or None
    except Exception:
        return None


def _notify_all(bot: BaleBot, text: str) -> int:
    """یک پیام کوتاه به همه مشترکین می‌فرستد. تعداد ارسال موفق را برمی‌گرداند."""
    sent = 0
    for cid in st.get_subscribers():
        try:
            bot.send_message(cid, text)
            sent += 1
        except Exception as exc:
            logger.warning("ارسال اعلان به %s ناموفق: %s", cid, exc)
    return sent


def run_bot(*, analysis_interval_min: int = 10, poll_interval_sec: int = 20,
            use_llm: bool = True, send_hold: bool = False,
            send_on_start: bool = True,
            price_change_pct: float = 1.0,
            heartbeat_hours: float = 6.0) -> None:
    """حلقه دائمی ربات. تا Ctrl+C ادامه دارد.

    analysis_interval_min: هر چند دقیقه یکبار تحلیل کامل (پیش‌فرض ۱۰).
    price_change_pct: اگر قیمت بیش از این درصد تغییر کرد، فوراً تحلیل جدید بده.
    heartbeat_hours: اگر این‌قدر ساعت هیچ پیامی ارسال نشد، پیام «زنده‌ام» بفرست
                     تا مشترک مطمئن باشد سیستم فعال است (۰ = خاموش).
    """
    bot = BaleBot()
    me = bot.get_me()
    if not me.get("ok"):
        raise RuntimeError(f"اتصال به بله ناموفق: {me}")
    logger.info("ربات «%s» متصل شد. شروع حلقه...",
                me["result"].get("username", "?"))

    api_key = os.getenv("BRSAPI_KEY", "")
    last_analysis = 0.0
    last_price: float | None = None
    last_push = 0.0          # آخرین باری که «واقعاً» پیامی به مشترکین رفت

    # ── پیام تضمین فعال‌بودن: همیشه هنگام استارت به همه مشترکین ──────────────
    p0 = _get_live_price(api_key)
    startup = "🟢 ربات تحلیل طلای ۱۸ عیار روشن شد و در حال پایش بازار است."
    if p0:
        startup += f"\n💰 قیمت فعلی: {p0:,.0f} تومان/گرم"
    startup += "\nهر سیگنال جدید خرید/فروش فوراً برای شما ارسال می‌شود."
    n0 = _notify_all(bot, startup)
    if n0:
        last_push = time.time()
        logger.info("پیام شروع‌به‌کار برای %d مشترک ارسال شد", n0)

    # تحلیل اولیه هنگام استارت (برای مشترکین فعلی، اگر باشند)
    if send_on_start and st.get_subscribers():
        try:
            res = run_analysis_cycle(bot, force=True, use_llm=use_llm, send_hold=True)
            if res.get("sent"):
                last_push = time.time()
        except Exception as exc:
            logger.error("چرخه اولیه ناموفق: %s", exc)
        last_analysis = time.time()
        last_price = _get_live_price(api_key)

    while True:
        try:
            new_subs = poll_updates(bot)
            # اگر مشترک تازه‌ای آمد، فوراً یک تحلیل برایش بفرست
            if new_subs:
                res = run_analysis_cycle(bot, force=True, use_llm=use_llm, send_hold=True)
                if res.get("sent"):
                    last_push = time.time()
                last_analysis = time.time()
                last_price = _get_live_price(api_key)

            now = time.time()
            elapsed = now - last_analysis

            # --- بررسی تغییر قیمت (هر poll_interval_sec ثانیه) ---
            current_price = _get_live_price(api_key)
            price_jump = False
            if current_price and last_price:
                change_pct = abs(current_price - last_price) / last_price * 100.0
                if change_pct >= price_change_pct:
                    logger.info("تغییر قیمت %.2f%% → تحلیل فوری", change_pct)
                    price_jump = True
            if current_price:
                last_price = current_price

            # --- اجرای چرخه تحلیل ---
            if price_jump or elapsed >= analysis_interval_min * 60:
                res = run_analysis_cycle(bot, force=False, use_llm=use_llm, send_hold=send_hold)
                if res.get("sent"):
                    last_push = time.time()
                last_analysis = time.time()

            # --- ضربان حیات: اگر مدت طولانی هیچ پیامی نرفته، وضعیت بفرست ---
            # تا مشترک بین «سکوت عمدی (سیگنالی نیست)» و «سیستم خاموش» فرق بگذارد.
            if heartbeat_hours > 0 and time.time() - last_push >= heartbeat_hours * 3600:
                hb = "🟢 ربات فعال است — سیگنال جدید خرید/فروش هنوز شکل نگرفته."
                if current_price:
                    hb += f"\n💰 قیمت فعلی طلای ۱۸ع: {current_price:,.0f} تومان/گرم"
                if _notify_all(bot, hb):
                    logger.info("پیام ضربان حیات ارسال شد")
                last_push = time.time()

            time.sleep(poll_interval_sec)
        except KeyboardInterrupt:
            logger.info("توقف ربات با درخواست کاربر")
            break
        except Exception as exc:
            logger.error("خطا در حلقه ربات: %s", exc)
            time.sleep(poll_interval_sec)


if __name__ == "__main__":
    import sys
    sys.stdout.reconfigure(encoding="utf-8")
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")
    run_bot()
