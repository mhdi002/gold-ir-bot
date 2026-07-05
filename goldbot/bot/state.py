"""ذخیره وضعیت پایدار: مشترکین بله، آخرین امضای سیگنال، offset آپدیت‌ها.

همه در یک فایل JSON کنار پروژه. ساده و بدون وابستگی به دیتابیس.
"""

from __future__ import annotations

import json
import logging
import os
import threading
from typing import Any

logger = logging.getLogger(__name__)

_LOCK = threading.Lock()
# ریشه پروژه = سه پوشه بالاتر از goldbot/bot/state.py — state.json کنار main.py می‌ماند
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
STATE_PATH = os.getenv("GOLD_STATE_PATH", os.path.join(_PROJECT_ROOT, "state.json"))

_DEFAULT: dict[str, Any] = {
    "subscribers": [],        # لیست chat_idها
    "last_signature": "",     # امضای آخرین سیگنال ارسال‌شده
    "last_action": "",
    "update_offset": 0,       # offset برای getUpdates
    "last_sent_ts": 0,
}


def load_state() -> dict[str, Any]:
    with _LOCK:
        if not os.path.exists(STATE_PATH):
            return dict(_DEFAULT)
        try:
            with open(STATE_PATH, encoding="utf-8") as f:
                data = json.load(f)
            merged = dict(_DEFAULT)
            merged.update(data)
            return merged
        except Exception as exc:
            logger.warning("خواندن state ناموفق: %s — از پیش‌فرض استفاده می‌شود", exc)
            return dict(_DEFAULT)


def save_state(state: dict[str, Any]) -> None:
    with _LOCK:
        tmp = STATE_PATH + ".tmp"
        try:
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(state, f, ensure_ascii=False, indent=2)
            os.replace(tmp, STATE_PATH)
        except Exception as exc:
            logger.error("ذخیره state ناموفق: %s", exc)


def add_subscriber(chat_id: int | str) -> bool:
    """مشترک جدید اضافه می‌کند. True اگر تازه بود."""
    state = load_state()
    cid = str(chat_id)
    subs = [str(s) for s in state.get("subscribers", [])]
    if cid in subs:
        return False
    subs.append(cid)
    state["subscribers"] = subs
    save_state(state)
    logger.info("مشترک جدید: %s (مجموع: %d)", cid, len(subs))
    return True


def remove_subscriber(chat_id: int | str) -> None:
    state = load_state()
    cid = str(chat_id)
    state["subscribers"] = [s for s in state.get("subscribers", []) if str(s) != cid]
    save_state(state)


def get_subscribers() -> list[str]:
    return [str(s) for s in load_state().get("subscribers", [])]


def set_offset(offset: int) -> None:
    state = load_state()
    state["update_offset"] = offset
    save_state(state)


def get_offset() -> int:
    return int(load_state().get("update_offset", 0))


def update_signal(signature: str, action: str, ts: float) -> None:
    state = load_state()
    state["last_signature"] = signature
    state["last_action"] = action
    state["last_sent_ts"] = ts
    save_state(state)


def is_new_signal(signature: str) -> bool:
    return load_state().get("last_signature", "") != signature
