"""Classify ChatGPT file-upload limits and parse their reset delay."""

import json
import math
import re


FILES_PATH = re.compile(r"/backend-api/files(?:/[^/\s]+/uploaded)?")
LOGGED_ERROR = re.compile(
    r"(/backend-api/files(?:/[^/\s]+/uploaded)?) failed: status=429, body=(.*)", re.DOTALL,
)


def upload_limit_cooldown_seconds(error: object) -> int | None:
    retry_after = None
    if isinstance(error, str):
        match = LOGGED_ERROR.fullmatch(error)
        if match is None:
            return None
        context, body = match.groups()
    else:
        if getattr(error, "status_code", None) != 429:
            return None
        context = getattr(error, "context", "")
        body = getattr(error, "body", None)
        retry_after = getattr(error, "retry_after", None)
    if FILES_PATH.fullmatch(str(context)) is None:
        return None
    if isinstance(body, str):
        try:
            body = json.loads(body)
        except ValueError:
            return None
    if not isinstance(body, dict):
        return None
    detail = body.get("detail", body)
    if not isinstance(detail, dict):
        return None
    message = str(detail.get("message") or "")
    if (detail.get("reason") != "upload_protection_limit_exceeded"
            and "reached our limit of file uploads" not in message.lower()):
        return None

    delays = []
    if isinstance(retry_after, (int, float)) and math.isfinite(retry_after) and retry_after > 0:
        delays.append(math.ceil(retry_after))
    english = re.search(
        r"try again in\s+(\d+(?:\.\d+)?)\s*(seconds?|minutes?|hours?|days?)\b",
        message, re.IGNORECASE,
    )
    if english:
        amount, unit = english.groups()
        delays.append(math.ceil(float(amount) * {"s": 1, "m": 60, "h": 3600, "d": 86400}[unit[0].lower()]))
    chinese = re.search(r"请\s*(\d+)\s*(秒|分钟|小时|天)\s*内?重试", message)
    if chinese:
        amount, unit = chinese.groups()
        delays.append(int(amount) * {"秒": 1, "分钟": 60, "小时": 3600, "天": 86400}[unit])
    return min(48 * 3600, max(60, max(delays, default=2 * 3600) + 60))
