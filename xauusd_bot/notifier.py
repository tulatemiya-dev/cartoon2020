from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any

from .config import BotConfig


LEVELS = {"debug": 10, "info": 20, "warning": 30, "error": 40}


@dataclass(frozen=True)
class TelegramResult:
    enabled: bool
    sent: bool
    status: str
    detail: str


def telegram_settings(config: BotConfig) -> dict[str, Any]:
    raw = dict((getattr(config, "notifications", None) or {}).get("telegram", {}))
    token_env = str(raw.get("token_env", "TELEGRAM_BOT_TOKEN"))
    chat_id_env = str(raw.get("chat_id_env", "TELEGRAM_CHAT_ID"))
    env_enabled = os.getenv("TELEGRAM_ENABLED")
    enabled = bool(raw.get("enabled", False))
    if env_enabled is not None:
        enabled = env_enabled.strip().lower() in {"1", "true", "yes", "on"}
    return {
        "enabled": enabled,
        "token_env": token_env,
        "chat_id_env": chat_id_env,
        "token": os.getenv(token_env, ""),
        "chat_id": os.getenv(chat_id_env, ""),
        "min_level": str(raw.get("min_level", "info")).lower(),
        "timeout_seconds": int(raw.get("timeout_seconds", 10)),
    }


def telegram_status(config: BotConfig) -> TelegramResult:
    settings = telegram_settings(config)
    if not settings["enabled"]:
        return TelegramResult(False, False, "disabled", "Telegram alerts are disabled.")
    if not settings["token"] or not settings["chat_id"]:
        return TelegramResult(True, False, "missing_env", "Telegram token/chat id environment variables are missing.")
    return TelegramResult(True, False, "ready", "Telegram alerts are configured.")


def format_message(title: str, lines: list[str] | None = None) -> str:
    body = [title.strip()]
    for line in lines or []:
        line = str(line).strip()
        if line:
            body.append(line)
    return "\n".join(body)


def notify_telegram(
    storage: Any,
    config: BotConfig,
    *,
    event_key: str,
    title: str,
    lines: list[str] | None = None,
    level: str = "info",
    force: bool = False,
    rate_limit_minutes: int = 5,
) -> TelegramResult:
    settings = telegram_settings(config)
    min_level = LEVELS.get(str(settings["min_level"]).lower(), LEVELS["info"])
    current_level = LEVELS.get(level.lower(), LEVELS["info"])
    if current_level < min_level:
        return TelegramResult(False, False, "below_min_level", "Alert level is below configured minimum.")
    if not settings["enabled"]:
        return TelegramResult(False, False, "disabled", "Telegram alerts are disabled.")
    if not settings["token"] or not settings["chat_id"]:
        _safe_state(storage, "telegram_last_status", "missing_env")
        if not _is_rate_limited(storage, "missing_env", rate_limit_minutes):
            _safe_state(storage, "telegram_last_missing_env_at", datetime.utcnow().isoformat())
            _safe_event(storage, "warning", "Telegram alert skipped: missing token/chat id environment variables.")
        return TelegramResult(True, False, "missing_env", "Telegram token/chat id environment variables are missing.")
    if not force and _is_rate_limited(storage, event_key, rate_limit_minutes):
        return TelegramResult(True, False, "rate_limited", f"Rate limited for {rate_limit_minutes} minutes.")

    message = format_message(title, lines)
    result = send_telegram_message(
        token=str(settings["token"]),
        chat_id=str(settings["chat_id"]),
        text=message,
        timeout=int(settings["timeout_seconds"]),
    )
    timestamp = datetime.utcnow().isoformat()
    if result.sent:
        _safe_state(storage, f"telegram_last_{event_key}_at", timestamp)
        _safe_state(storage, "telegram_last_sent_at", timestamp)
        _safe_state(storage, "telegram_last_status", result.status)
        _safe_event(storage, "info", f"Telegram alert sent: {event_key}")
    else:
        _safe_state(storage, "telegram_last_status", result.status)
        _safe_event(storage, "warning", f"Telegram alert failed: {event_key} status={result.status} detail={result.detail}")
    return result


def send_telegram_message(token: str, chat_id: str, text: str, timeout: int = 10) -> TelegramResult:
    url = f"https://api.telegram.org/bot{token}/sendMessage"
    payload = json.dumps({"chat_id": chat_id, "text": text, "disable_web_page_preview": True}).encode("utf-8")
    request = urllib.request.Request(
        url,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            if 200 <= response.status < 300:
                return TelegramResult(True, True, "sent", f"Telegram API status={response.status}")
            return TelegramResult(True, False, "api_error", f"Telegram API status={response.status}")
    except urllib.error.HTTPError as exc:
        return TelegramResult(True, False, "http_error", f"Telegram API status={exc.code}")
    except urllib.error.URLError as exc:
        return TelegramResult(True, False, "network_error", str(exc.reason))
    except Exception as exc:  # pragma: no cover
        return TelegramResult(True, False, "error", str(exc))


def _is_rate_limited(storage: Any, event_key: str, minutes: int) -> bool:
    if minutes <= 0:
        return False
    try:
        raw = storage.get_state(f"telegram_last_{event_key}_at")
        if not raw:
            return False
        previous = datetime.fromisoformat(raw)
        return datetime.utcnow() - previous < timedelta(minutes=minutes)
    except Exception:
        return False


def _safe_state(storage: Any, key: str, value: str) -> None:
    try:
        storage.set_state(key, value)
    except Exception:
        pass


def _safe_event(storage: Any, level: str, message: str) -> None:
    try:
        storage.append_event("telegram", level, message)
    except Exception:
        pass
