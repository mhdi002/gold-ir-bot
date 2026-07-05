"""اخبار فاندامنتال و سنتیمنت متمرکز بازار طلا/ارز ایران (همه رایگان).

منابع: Google News RSS (فارسی + انگلیسی) و GDELT.
کوئری‌ها روی محرک‌های واقعی بازار داخلی متمرکزند:
  مذاکرات هسته‌ای/تحریم، بانک مرکزی، نرخ ارز، نقدینگی، تنش ژئوپلیتیک، انس جهانی.

نکته فنی: نسخه فارسی Google News (IR:fa) تقریباً خالی است، ولی نسخه پیش‌فرض
(en-US) هم کوئری فارسی و هم انگلیسی را به‌خوبی جواب می‌دهد. پس همه کوئری‌ها از
نسخه پیش‌فرض می‌آیند. feedparser.parse(url, agent=...) مستقیم پایدارتر از requests
موازی است (گوگل درخواست‌های موازی زیاد را throttle می‌کند) → کانکارنسی محدود.
"""

from __future__ import annotations

import logging
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any
from urllib.parse import quote_plus

import feedparser
import requests

logger = logging.getLogger(__name__)

_AGENT = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 " \
         "(KHTML, like Gecko) Chrome/120 Safari/537.36"
_UA = {"User-Agent": _AGENT}

# کوئری‌های فارسی (بازار داخلی) — روی نسخه پیش‌فرض گوگل‌نیوز نتیجه می‌دهند
FA_QUERIES = [
    "قیمت طلا ایران",
    "قیمت دلار بازار آزاد",
    "طلا سکه بازار تهران",
    "بانک مرکزی نرخ ارز",
]

# کوئری‌های انگلیسی (محرک‌های جهانی و ژئوپلیتیک) — نتایج غنی
EN_QUERIES = [
    "gold price forecast XAU",
    "Iran sanctions nuclear talks",
    "Iran rial dollar exchange rate",
]


def _google_news(query: str, *, hl: str = "en-US", gl: str = "US",
                 ceid: str = "US:en", max_results: int = 4) -> list[dict[str, Any]]:
    url = (f"https://news.google.com/rss/search?q={quote_plus(query)}"
           f"&hl={hl}&gl={gl}&ceid={ceid}")
    try:
        parsed = feedparser.parse(url, agent=_AGENT)
    except Exception as exc:
        logger.debug("Google News ناموفق (%s): %s", query, exc)
        return []
    out: list[dict[str, Any]] = []
    if not parsed or not parsed.entries:
        return out
    import calendar
    for e in parsed.entries[:max_results * 2]:  # کمی بیشتر می‌گیریم تا بعد از فیلتر تازگی کافی بماند
        src = ""
        if e.get("source") and isinstance(e["source"], dict):
            src = e["source"].get("title", "")
        title = (e.get("title") or "").strip()
        if not title:
            continue
        ts = 0.0
        pp = e.get("published_parsed")
        if pp:
            try:
                ts = float(calendar.timegm(pp))
            except Exception:
                ts = 0.0
        out.append({"title": title, "source": src,
                    "published": e.get("published", ""), "ts": ts, "query": query})
    return out


def _gdelt(query: str, max_results: int = 6) -> list[dict[str, Any]]:
    url = "https://api.gdeltproject.org/api/v2/doc/doc"
    params = {"query": query, "mode": "ArtList", "maxrecords": max_results,
              "format": "json", "sort": "DateDesc"}
    out: list[dict[str, Any]] = []
    try:
        r = requests.get(url, params=params, headers=_UA, timeout=8)
        r.raise_for_status()
        for a in r.json().get("articles", [])[:max_results]:
            t = (a.get("title") or "").strip()
            if t:
                out.append({"title": t, "source": a.get("domain", ""), "query": query})
    except Exception as exc:
        logger.debug("GDELT ناموفق: %s", exc)
    return out


def _is_fresh(article: dict, max_age_days: int) -> bool:
    """آیا خبر در بازه‌ی تازگی است؟ خبر بدون تاریخ معتبر = قدیمی فرض می‌شود."""
    ts = article.get("ts", 0.0)
    if not ts:
        return False
    age_days = (time.time() - ts) / 86400.0
    return 0 <= age_days <= max_age_days


def gather_iran_news(*, timeout_s: int = 25, per_query: int = 4,
                     max_workers: int = 4, max_age_days: int = 14) -> dict[str, Any]:
    """جمع‌آوری موازی اخبار تازه‌ی داخلی و جهانی مؤثر بر طلای ایران.

    فقط اخبار تازه (حداکثر max_age_days روز) نگه داشته و بر اساس جدیدترین مرتب می‌شوند.
    کوئری‌ها با عملگر when:Xd گوگل‌نیوز به اخبار اخیر محدود می‌شوند.
    """
    from functools import partial
    intel: dict[str, Any] = {"fa": [], "en": [], "gdelt": [],
                             "sources_ok": [], "sources_failed": [], "max_age_days": max_age_days}
    jobs: dict[str, Any] = {}
    when = f" when:{max_age_days}d"   # عملگر تازگی گوگل‌نیوز
    # همه از نسخه پیش‌فرض en-US (نسخه IR:fa تقریباً خالی است)
    for i, q in enumerate(FA_QUERIES):
        jobs[f"fa{i}"] = partial(_google_news, q + when, max_results=per_query)
    for i, q in enumerate(EN_QUERIES):
        jobs[f"en{i}"] = partial(_google_news, q + when, max_results=per_query)
    jobs["gdelt"] = partial(_gdelt, "Iran sanctions OR nuclear OR rial OR gold",
                            max_results=per_query + 3)

    pool = ThreadPoolExecutor(max_workers=max_workers)
    futures = {pool.submit(fn): name for name, fn in jobs.items()}
    try:
        for fut in as_completed(futures, timeout=timeout_s):
            name = futures[fut]
            try:
                res = fut.result(timeout=0)
            except Exception:
                intel["sources_failed"].append(name)
                continue
            if not res:
                intel["sources_failed"].append(name)
                continue
            bucket = "gdelt" if name == "gdelt" else ("fa" if name.startswith("fa") else "en")
            intel[bucket].extend(res)
            intel["sources_ok"].append(name)
    except Exception:
        pass
    finally:
        pool.shutdown(wait=False, cancel_futures=True)

    # حذف تکراری + فیلتر تازگی + مرتب‌سازی بر اساس جدیدترین
    for bucket in ("fa", "en"):
        seen, uniq = set(), []
        for a in intel[bucket]:
            t = a.get("title", "")
            if t and t not in seen and _is_fresh(a, max_age_days):
                seen.add(t)
                uniq.append(a)
        uniq.sort(key=lambda x: x.get("ts", 0.0), reverse=True)
        intel[bucket] = uniq
    # GDELT تاریخ ساختاریافته‌ی قابل‌اتکا ندارد؛ همان حذف تکراری (DateDesc از خود API)
    seen, uniq = set(), []
    for a in intel["gdelt"]:
        t = a.get("title", "")
        if t and t not in seen:
            seen.add(t)
            uniq.append(a)
    intel["gdelt"] = uniq
    return intel


def _fmt_date(a: dict) -> str:
    ts = a.get("ts", 0.0)
    if not ts:
        return ""
    import datetime as _dt
    try:
        return _dt.datetime.fromtimestamp(ts, _dt.timezone.utc).strftime("%Y-%m-%d")
    except Exception:
        return ""


def format_news_for_prompt(intel: dict[str, Any], *, max_each: int = 6) -> str:
    """تیترهای واقعی تازه را به بلوک متنی برای پرامپت LLM تبدیل می‌کند."""
    age = intel.get("max_age_days", 14)
    lines = [f"## اخبار واقعی و تازه (حداکثر {age} روز اخیر — جمع‌آوری زنده، نه از حافظه مدل)"]
    fa, en, gd = intel.get("fa", []), intel.get("en", []), intel.get("gdelt", [])
    if not (fa or en or gd):
        lines.append("⚠️ هیچ خبر تازه‌ای در این چرخه در دسترس نبود. مطلقاً خبر نساز؛ "
                     "بنویس «فید خبری در دسترس نیست؛ تصمیم صرفاً تکنیکال».")
        return "\n".join(lines)
    if fa:
        lines.append("\n### تیترهای داخلی ایران (جدیدترین اول):")
        for a in fa[:max_each]:
            lines.append(f"  • ({_fmt_date(a)}) [{a.get('source','')}] {a.get('title','')}")
    if en:
        lines.append("\n### تیترهای جهانی/ژئوپلیتیک (جدیدترین اول):")
        for a in en[:max_each]:
            lines.append(f"  • ({_fmt_date(a)}) [{a.get('source','')}] {a.get('title','')}")
    if gd:
        lines.append("\n### رویدادهای جهانی (GDELT — تحریم/مذاکرات/تنش):")
        for a in gd[:max_each]:
            lines.append(f"  • [{a.get('source','')}] {a.get('title','')}")
    lines.append(
        "\n⛔ قانون سخت: فقط و فقط از همین تیترهای بالا استفاده کن. "
        "هیچ رویداد، استعفا، آمار یا نقل‌قولی که عیناً در این فهرست نیست را ذکر نکن. "
        "اگر مطمئن نیستی، فقط به تیتری که واقعاً اینجا هست استناد کن."
    )
    return "\n".join(lines)


def top_headlines(intel: dict[str, Any], n: int = 3) -> list[str]:
    """چند تیتر برتر برای نمایش خلاصه (داخلی اولویت دارد)."""
    out = []
    for a in intel.get("fa", []) + intel.get("en", []) + intel.get("gdelt", []):
        t = a.get("title", "")
        if t:
            out.append(t)
        if len(out) >= n:
            break
    return out


if __name__ == "__main__":
    import sys
    sys.stdout.reconfigure(encoding="utf-8")
    logging.basicConfig(level=logging.INFO)
    t0 = time.time()
    data = gather_iran_news()
    print(format_news_for_prompt(data))
    print(f"\n[منابع موفق: {len(data['sources_ok'])} ({data['sources_ok']}), "
          f"ناموفق: {len(data['sources_failed'])}] در {time.time()-t0:.1f}s")
