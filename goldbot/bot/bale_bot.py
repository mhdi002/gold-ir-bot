"""کلاینت ربات پیام‌رسان بله (Bale).

API بله سازگار با تلگرام است: https://tapi.bale.ai/bot<token>/<method>
متدها: getUpdates (long-poll)، sendMessage، sendPhoto.
"""

from __future__ import annotations

import logging
import os
from typing import Any

import requests

logger = logging.getLogger(__name__)

BALE_BASE = "https://tapi.bale.ai"


class BaleBot:
    def __init__(self, token: str | None = None):
        self.token = token or os.getenv("BALE_BOT_TOKEN", "")
        if not self.token:
            raise ValueError("BALE_BOT_TOKEN تنظیم نشده است")
        self.base = f"{BALE_BASE}/bot{self.token}"

    # ------------------------------------------------------------------ #
    def _post(self, method: str, data: dict | None = None,
              files: dict | None = None, timeout: int = 40) -> dict[str, Any]:
        url = f"{self.base}/{method}"
        try:
            r = requests.post(url, data=data, files=files, timeout=timeout)
            r.raise_for_status()
            return r.json()
        except Exception as exc:
            logger.warning("بله %s ناموفق: %s", method, exc)
            return {"ok": False, "error": str(exc)}

    # ------------------------------------------------------------------ #
    def get_me(self) -> dict[str, Any]:
        return self._post("getMe", timeout=15)

    def get_updates(self, offset: int = 0, timeout: int = 30) -> list[dict[str, Any]]:
        """آپدیت‌ها را با long-polling می‌گیرد."""
        resp = self._post("getUpdates",
                          {"offset": offset, "limit": 100, "timeout": timeout},
                          timeout=timeout + 10)
        if not resp.get("ok"):
            return []
        return resp.get("result", []) or []

    def send_message(self, chat_id: int | str, text: str) -> dict[str, Any]:
        """پیام متنی (با تقسیم خودکار اگر بیش از ۴۰۹۶ کاراکتر باشد)."""
        text = text or ""
        if len(text) <= 4096:
            return self._post("sendMessage", {"chat_id": chat_id, "text": text})
        # تقسیم به تکه‌های امن
        last = {}
        for i in range(0, len(text), 4000):
            last = self._post("sendMessage", {"chat_id": chat_id, "text": text[i:i + 4000]})
        return last

    def send_photo(self, chat_id: int | str, photo_path: str,
                   caption: str = "") -> dict[str, Any]:
        """ارسال عکس از فایل محلی، با کپشن (کپشن حداکثر ۱۰۲۴ کاراکتر)."""
        cap = caption[:1024] if caption else ""
        if not os.path.exists(photo_path):
            return {"ok": False, "error": f"فایل عکس یافت نشد: {photo_path}"}
        with open(photo_path, "rb") as fh:
            files = {"photo": fh}
            data = {"chat_id": chat_id, "caption": cap}
            return self._post("sendPhoto", data=data, files=files, timeout=60)


def extract_commands(updates: list[dict[str, Any]]) -> tuple[list[int], list[int], int]:
    """از آپدیت‌ها دستورات /start و /stop را استخراج می‌کند.

    خروجی: (start_chat_ids, stop_chat_ids, next_offset)
    """
    starts: list[int] = []
    stops: list[int] = []
    max_id = 0
    for up in updates:
        uid = up.get("update_id", 0)
        max_id = max(max_id, uid)
        msg = up.get("message") or up.get("edited_message") or {}
        cid = msg.get("chat", {}).get("id")
        text = (msg.get("text") or "").strip().lower()
        if cid is None:
            continue
        if text.startswith("/start"):
            starts.append(cid)
        elif text.startswith("/stop"):
            stops.append(cid)
    next_offset = (max_id + 1) if max_id else 0
    return starts, stops, next_offset


# نگه‌داری سازگاری عقب‌رو با کد قدیمی‌تر
def extract_start_chats(updates: list[dict[str, Any]]) -> tuple[list[int], int]:
    starts, _, next_offset = extract_commands(updates)
    return starts, next_offset


WELCOME = (
    "✅ ربات تحلیل طلای ۱۸ عیار فعال شد!\n\n"
    "از این پس به‌صورت خودکار، هر زمان سیگنال معتبر جدیدی شکل بگیرد، "
    "یک نمودار کامل (طلای ۱۸ع + انس جهانی + دلار) به‌همراه تحلیل و نقاط "
    "خرید/فروش برایتان ارسال می‌شود.\n\n"
    "برای توقف دریافت سیگنال‌ها /stop را بفرستید. 📊"
)

GOODBYE = (
    "❌ اشتراک شما لغو شد.\n\n"
    "دیگر سیگنالی دریافت نخواهید کرد.\n"
    "هر وقت خواستید دوباره /start بفرستید تا مجدداً فعال شوید."
)


if __name__ == "__main__":
    import sys
    sys.stdout.reconfigure(encoding="utf-8")
    logging.basicConfig(level=logging.INFO)
    bot = BaleBot()
    print("getMe:", bot.get_me())
