"""تولید متن تحلیل فارسی با مدل محلی Ollama (qwen3.5) + fallback قانون‌محور.

اگر Ollama در دسترس نباشد یا خطا دهد، یک متن فارسی استدلالی از روی داده‌های
ساختاریافته (سیگنال + همبستگی + اخبار) ساخته می‌شود تا ربات همیشه خروجی بدهد.
"""

from __future__ import annotations

import json
import logging
import os
from typing import Any

import requests

from goldbot.intel.prompts_gold import SYSTEM_PROMPT, SYSTEM_PROMPT_TETHER, build_analysis_prompt

logger = logging.getLogger(__name__)

OLLAMA_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen3.5-9b:latest")

_ACTION_FA = {"BUY": "خرید", "SELL": "فروش", "HOLD": "صبر"}
_ACTION_EMOJI = {"BUY": "🟢 خرید", "SELL": "🔴 فروش", "HOLD": "🟡 صبر / بدون موقعیت"}


# --------------------------------------------------------------------------- #
#  فراخوانی Ollama                                                             #
# --------------------------------------------------------------------------- #

def call_ollama(signal: dict, news_block: str, *, timeout: int = 120,
                asset: str = "gold") -> dict | None:
    """مدل محلی را صدا می‌زند و JSON تحلیل را برمی‌گرداند (یا None در صورت خطا)."""
    prompt = build_analysis_prompt(signal, news_block, asset=asset)
    payload = {
        "model": OLLAMA_MODEL,
        "prompt": prompt,
        "system": SYSTEM_PROMPT if asset == "gold" else SYSTEM_PROMPT_TETHER,
        "stream": False,
        "format": "json",
        "options": {"temperature": 0.3, "num_ctx": 8192},
    }
    try:
        r = requests.post(f"{OLLAMA_URL}/api/generate", json=payload, timeout=timeout)
        r.raise_for_status()
        raw = r.json().get("response", "").strip()
        data = json.loads(raw)
        if isinstance(data, dict) and data.get("summary"):
            return data
        logger.warning("پاسخ Ollama ساختار مورد انتظار را نداشت")
        return None
    except Exception as exc:
        logger.warning("فراخوانی Ollama ناموفق: %s", exc)
        return None


# --------------------------------------------------------------------------- #
#  fallback قانون‌محور                                                         #
# --------------------------------------------------------------------------- #

def rule_based_analysis(signal: dict, news_titles: list[str], *, asset: str = "gold") -> dict:
    """متن تحلیل را بدون LLM از روی داده‌های ساختاریافته می‌سازد."""
    action = signal.get("action", "HOLD")
    decision = _ACTION_FA.get(action, "صبر")
    corr = signal.get("correlation", {})
    reasons = list(signal.get("reasons", []))
    is_tether = asset == "tether"

    bubble = corr.get("bubble_pct")
    tag = "پرمیوم" if is_tether else "حباب"
    ref = "دلار آزاد رسمی" if is_tether else "ارزش ذاتی"
    parts = []
    if action == "BUY":
        parts.append("سیگنال تکنیکال صعودی است و شرایط برای ورود خرید مساعد به نظر می‌رسد.")
    elif action == "SELL":
        parts.append("سیگنال تکنیکال نزولی است و احتمال اصلاح/کاهش قیمت وجود دارد.")
    else:
        parts.append("سیگنال قطعی نیست؛ بهتر است تا تأیید یک الگو یا شکست یک سطح کلیدی صبر شود.")
    if bubble is not None:
        if bubble > (3 if is_tether else 0):
            parts.append(
                f"قیمت فعلی {bubble}٪ بالاتر از {ref} است (گران‌قیمت/Overvalued). "
                f"این {tag} مثبت نشان‌دهنده ریسک اصلاح است و ورود باید با احتیاط بیشتری انجام شود."
            )
        elif bubble < -2:
            parts.append(
                f"قیمت فعلی {abs(bubble)}٪ زیر {ref} است (ارزان/Undervalued). "
                f"این {tag} منفی حاشیه ایمنی برای خریداران ایجاد می‌کند."
            )
        else:
            parts.append(f"قیمت تقریباً برابر {ref} است ({tag}: {bubble}٪).")
    if not is_tether and corr.get("driver"):
        dmap = {"usd": "نرخ دلار", "ounce": "انس جهانی", "balanced": "هردو (دلار و انس)"}
        parts.append(f"محرک غالب اخیر بازار: {dmap.get(corr['driver'], corr['driver'])}.")

    subject = "بازار ارز/کریپتو" if is_tether else "دلار و در نتیجه طلای داخلی"
    news = "فید خبری در دسترس نبود؛ تحلیل صرفاً بر پایه تکنیکال است." if not news_titles \
        else f"مهم‌ترین خبر مؤثر: «{news_titles[0]}». این خبر می‌تواند بر جهت {subject} اثر بگذارد."

    risk = "حداکثر ۱ تا ۲ درصد سرمایه در هر معامله؛ حتماً حد ضرر را رعایت کنید." if action != "HOLD" \
        else "تا شکل‌گیری سیگنال شفاف، از ورود پرریسک خودداری کنید."

    return {
        "decision": decision,
        "summary": " ".join(parts),
        "technical_reasons": reasons[:6],
        "fundamental_news": news,
        "risk_note": risk,
    }


# --------------------------------------------------------------------------- #
#  ساخت پیام نهایی فارسی                                                       #
# --------------------------------------------------------------------------- #

def format_message(signal: dict, analysis: dict, *, with_levels: bool = True,
                   asset: str = "gold") -> str:
    """متن نهایی فارسی برای ارسال به بله (caption چارت)."""
    is_tether = asset == "tether"
    label = "تتر (USDT/تومان)" if is_tether else "طلای ۱۸ عیار"
    unit = "تومان" if is_tether else "تومان/گرم"
    action = signal.get("action", "HOLD")
    L = []
    L.append(f"📊 تحلیل {label} — {_ACTION_EMOJI.get(action, action)}")
    L.append(f"💰 قیمت فعلی: {signal.get('price'):,} {unit}")
    L.append("")
    L.append(f"📝 {analysis.get('summary', '')}")

    if with_levels and signal.get("entry"):
        L.append("")
        L.append("🎯 سطوح معامله:")
        L.append(f"   • ورود: {signal.get('entry'):,} تومان")
        L.append(f"   • حد ضرر: {signal.get('stop_loss'):,} تومان")
        L.append(f"   • حد سود: {signal.get('take_profit'):,} تومان")

    if signal.get("supports") or signal.get("resistances"):
        L.append("")
        if signal.get("supports"):
            L.append(f"🟩 حمایت‌ها: {' ، '.join(f'{s:,}' for s in signal['supports'])}")
        if signal.get("resistances"):
            L.append(f"🟥 مقاومت‌ها: {' ، '.join(f'{r:,}' for r in signal['resistances'])}")

    corr = signal.get("correlation", {})
    if corr:
        ref_label = "نرخ دلار رسمی" if is_tether else "ارزش ذاتی"
        tag = "پرمیوم" if is_tether else "حباب"
        L.append("")
        L.append(f"🌍 {ref_label}: {corr.get('fair_value'):,} تومان | {tag}: {corr.get('bubble_pct')}%")

    fn = analysis.get("fundamental_news")
    if fn:
        L.append("")
        L.append(f"📰 {fn}")

    rn = analysis.get("risk_note")
    if rn:
        L.append("")
        L.append(f"⚠️ {rn}")

    return "\n".join(L)


def explain(signal: dict, news_intel: dict | None = None, *,
            use_llm: bool = True, asset: str = "gold") -> tuple[str, dict]:
    """تحلیل کامل را تولید می‌کند. خروجی: (متن نهایی فارسی، dict تحلیل خام)."""
    from goldbot.intel.news_ir import format_news_for_prompt, top_headlines
    news_block = format_news_for_prompt(news_intel) if news_intel else \
        "## اخبار\n(بدون فید خبری)"
    titles = top_headlines(news_intel) if news_intel else []

    analysis = None
    if use_llm:
        analysis = call_ollama(signal, news_block, asset=asset)
    if analysis is None:
        analysis = rule_based_analysis(signal, titles, asset=asset)
        analysis["_source"] = "rule_based"
    else:
        analysis["_source"] = "ollama"

    text = format_message(signal, analysis, asset=asset)
    return text, analysis


if __name__ == "__main__":
    import sys
    sys.stdout.reconfigure(encoding="utf-8")
    logging.basicConfig(level=logging.INFO)
    from goldbot.data.data_sources import load_market
    from goldbot.analysis.analyzer import analyze
    from goldbot.intel.news_ir import gather_iran_news

    m = load_market()
    sig = analyze(m).as_dict()
    news = gather_iran_news()
    text, raw = explain(sig, news, use_llm=True)
    print(f"\n[منبع تحلیل: {raw.get('_source')}]\n")
    print(text)
