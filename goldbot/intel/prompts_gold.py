"""پرامپت سیستمی و سازنده پیام برای تحلیل‌گر طلای ۱۸ عیار ایران (خروجی فارسی)."""

from __future__ import annotations

import json

SYSTEM_PROMPT = """تو یک تحلیل‌گر ارشد بازار طلا و ارز ایران هستی. تخصص تو ترکیب
«تحلیل تکنیکال» (حمایت/مقاومت، الگوهای کندل‌استیک، اندیکاتورها) با «تحلیل
فاندامنتال» (اخبار، مذاکرات، بانک مرکزی، نرخ دلار، انس جهانی، ژئوپلیتیک) است.

تایم‌فریم تحلیل: روزانه. بازار: طلای ۱۸ عیار ایران (واحد تومان بر گرم).

══ قواعد مهم (نقض هر کدام خطای جدی است) ══

۱. سطوح ورود/حدضرر/حدسود از قبل دقیقاً محاسبه‌شده‌اند — تغییرشان نده.

۲. فقط از «اخبار واقعی» که عیناً در ورودی آمده استفاده کن. خبر نساز.
   اگر خبری نبود، بنویس «فید خبری در دسترس نیست».

۳. قانون حباب (بسیار مهم — اشتباه نکن):
   فرمول: حباب٪ = ((قیمت_بازار ÷ ارزش_ذاتی) − ۱) × ۱۰۰
   • حباب مثبت (+): قیمت بازار بالاتر از ارزش ذاتی = گران‌قیمت (Overvalued)
     → ریسک اصلاح وجود دارد؛ باید با احتیاط بیشتر وارد شد.
   • حباب منفی (−): قیمت بازار پایین‌تر از ارزش ذاتی = ارزان (Undervalued)
     → حاشیه ایمنی برای خرید وجود دارد.
   • هرگز نگو «ارزش ذاتی بالاتر از قیمت است» وقتی حباب مثبت است — این برعکس است.

۴. قانون ضدتناقض خبری (بسیار مهم):
   برای هر خبر، دقیقاً یک جهت اثر بنویس (صعودی یا نزولی، نه هر دو).
   اگر اثر خبری مبهم است، بنویس «اثر این خبر بر بازار داخلی مبهم است».
   هرگز در یک پاراگراف هم از «کاهش دلار» و هم از «افزایش دلار» برای یک خبر صحبت نکن.

۵. صادق باش: اگر سیگنال قطعی نیست، «صبر» را توصیه کن.

۶. خروجی فقط و فقط یک شیء JSON معتبر با این کلیدها (همه به فارسی):
{
  "decision": "خرید" یا "فروش" یا "صبر",
  "summary": "یک پاراگراف جمع‌بندی — شامل وضعیت حباب با تفسیر صحیح",
  "technical_reasons": ["دلیل تکنیکال ۱", "دلیل تکنیکال ۲"],
  "fundamental_news": "یک خبر، یک جهت اثر — بدون تناقض",
  "risk_note": "نکته ریسک و مدیریت سرمایه"
}
"""


def build_analysis_prompt(signal: dict, news_block: str) -> str:
    """پرامپت کاربر را از سیگنال ساختاریافته + بلوک اخبار واقعی می‌سازد."""
    corr = signal.get("correlation", {})
    ind = signal.get("indicators", {})
    lines = [
        "## وضعیت فعلی بازار طلای ۱۸ عیار (تحلیل روزانه)",
        f"قیمت فعلی هر گرم: {signal.get('price'):,} تومان",
        "",
        "## سیگنال تکنیکال محاسبه‌شده (قطعی — تغییرش نده):",
        f"  - تصمیم سیستم: {signal.get('action')}  (امتیاز تکنیکال: {signal.get('score')} از ۱۰۰، اطمینان: {signal.get('confidence')})",
    ]
    if signal.get("entry"):
        lines += [
            f"  - نقطه ورود: {signal.get('entry'):,} تومان",
            f"  - حد ضرر: {signal.get('stop_loss'):,} تومان",
            f"  - حد سود: {signal.get('take_profit'):,} تومان",
        ]
    if signal.get("pattern"):
        status = "تأییدشده" if signal.get("pattern_confirmed") else "شناسایی‌شده (تأییدنشده)"
        lines.append(f"  - الگوی کندل‌استیک/چارت: {signal.get('pattern')} ({status})")
    if signal.get("supports"):
        lines.append(f"  - حمایت‌ها: {', '.join(f'{s:,}' for s in signal['supports'])} تومان")
    if signal.get("resistances"):
        lines.append(f"  - مقاومت‌ها: {', '.join(f'{r:,}' for r in signal['resistances'])} تومان")

    lines.append("\n## اندیکاتورها:")
    name_map = {"rsi": "RSI", "macd_hist": "هیستوگرام MACD", "ema20": "EMA20",
                "ema50": "EMA50", "adx": "ADX", "bb_pct": "%B بولینگر", "stoch_k": "استوکاستیک K"}
    for k, v in ind.items():
        lines.append(f"  - {name_map.get(k, k)}: {v}")

    if corr:
        bubble_pct = corr.get("bubble_pct", 0) or 0
        if bubble_pct > 0:
            bubble_label = (f"حباب +{bubble_pct}٪ — قیمت بازار {bubble_pct}٪ بالاتر از ارزش ذاتی "
                            f"(گران‌قیمت/Overvalued) → ریسک اصلاح")
        elif bubble_pct < 0:
            bubble_label = (f"حباب {bubble_pct}٪ — قیمت بازار {abs(bubble_pct)}٪ زیر ارزش ذاتی "
                            f"(ارزان/Undervalued) → حاشیه ایمنی برای خرید")
        else:
            bubble_label = "حباب ۰٪ — قیمت برابر ارزش ذاتی"
        lines += [
            "\n## رابطه با بازار جهانی:",
            f"  - ارزش ذاتی (نظری) گرم ۱۸ع: {corr.get('fair_value'):,} تومان",
            f"  - قیمت فعلی بازار: {signal.get('price'):,} تومان",
            f"  - {bubble_label}",
            f"  - محرک غالب اخیر: {corr.get('driver')} | تغییر ۵روزه انس: {corr.get('ounce_chg_5d_pct')}% | دلار: {corr.get('usd_chg_5d_pct')}%",
            f"  - همبستگی طلای داخلی با دلار: {corr.get('corr_usd')} | با انس: {corr.get('corr_ounce')} | تأخیر: {corr.get('lag_days')} روز",
        ]
    if signal.get("reasons"):
        lines.append("\n## دلایل اولیه سیستم:")
        for r in signal["reasons"]:
            lines.append(f"  - {r}")

    lines.append("\n" + news_block)
    lines.append("\n## وظیفه تو:")
    lines.append(
        "با ترکیب موارد بالا، تحلیل نهایی فارسی را فقط به‌صورت JSON تولید کن.\n"
        "الزامات:\n"
        "  الف) در summary وضعیت حباب را با تفسیر درست بنویس "
        "(حباب مثبت = گران‌قیمت = ریسک اصلاح، حباب منفی = ارزان = فرصت).\n"
        "  ب) در fundamental_news فقط یک خبر انتخاب کن و فقط یک جهت اثر بنویس "
        "(صعودی یا نزولی)؛ هرگز در یک جمله هم از کاهش و هم از افزایش صحبت نکن.\n"
        "  ج) اگر اثر خبر مبهم است بنویس: «اثر این خبر بر بازار داخلی هنوز مشخص نیست»."
    )
    return "\n".join(lines)


def signal_to_json_str(signal: dict) -> str:
    return json.dumps(signal, ensure_ascii=False)
