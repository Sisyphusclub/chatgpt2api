from __future__ import annotations

import asyncio
import hashlib
import json
import itertools
import os
import tempfile
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any
from uuid import uuid4
from weakref import WeakKeyDictionary

import anyio
from fastapi import HTTPException
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse, StreamingResponse

from services.config import DATA_DIR
from services.protocol.error_response import anthropic_error_response, openai_error_response
from utils.helper import anthropic_sse_stream, sse_json_stream
from utils.log import logger

LOG_TYPE_CALL = "call"
LOG_TYPE_ACCOUNT = "account"
INTERNAL_RESPONSE_KEYS = {"_account_email", "_conversation_id"}
# Zero disables the global image handler cap; per-account reservations still apply.
_configured_image_handler_concurrency = int(os.getenv("IMAGE_HANDLER_CONCURRENCY", "64"))
_max_image_handler_concurrency = max(1, int(os.getenv("IMAGE_HANDLER_MAX_CONCURRENCY", "128")))
IMAGE_HANDLER_CONCURRENCY = min(
    _max_image_handler_concurrency,
    max(1, _configured_image_handler_concurrency),
)
IMAGE_HANDLER_QUEUE_LIMIT = max(0, int(os.getenv("IMAGE_HANDLER_QUEUE_LIMIT", "256")))
_image_handler_limiters: WeakKeyDictionary[asyncio.AbstractEventLoop, anyio.CapacityLimiter] = WeakKeyDictionary()
_image_handler_admission_lock = threading.Lock()
_image_handler_inflight = 0
_image_handler_active = 0
_image_handler_pending = 0


def _image_handler_limiter() -> anyio.CapacityLimiter:
    loop = asyncio.get_running_loop()
    limiter = _image_handler_limiters.get(loop)
    if limiter is None:
        limiter = anyio.CapacityLimiter(IMAGE_HANDLER_CONCURRENCY)
        _image_handler_limiters[loop] = limiter
    return limiter


def _admit_image_handler() -> bool:
    """Bound both running handlers and coroutines waiting for a worker."""
    global _image_handler_inflight, _image_handler_pending
    with _image_handler_admission_lock:
        capacity = IMAGE_HANDLER_CONCURRENCY + IMAGE_HANDLER_QUEUE_LIMIT
        if _image_handler_inflight >= capacity:
            return False
        _image_handler_inflight += 1
        _image_handler_pending += 1
        return True


def _release_image_handler(*, pending: bool = False) -> None:
    global _image_handler_inflight, _image_handler_pending
    with _image_handler_admission_lock:
        _image_handler_inflight = max(0, _image_handler_inflight - 1)
        if pending:
            _image_handler_pending = max(0, _image_handler_pending - 1)


def _mark_image_handler_active(active: bool) -> None:
    global _image_handler_active, _image_handler_pending
    with _image_handler_admission_lock:
        _image_handler_active = max(0, _image_handler_active + (1 if active else -1))
        if active:
            _image_handler_pending = max(0, _image_handler_pending - 1)


def image_handler_status() -> dict[str, int]:
    with _image_handler_admission_lock:
        return {
            "limit": IMAGE_HANDLER_CONCURRENCY,
            "queue_limit": IMAGE_HANDLER_QUEUE_LIMIT,
            "inflight": _image_handler_inflight,
            "active": _image_handler_active,
            "queued": _image_handler_pending,
            "finishing": max(0, _image_handler_inflight - _image_handler_active - _image_handler_pending),
        }


class LogService:
    def __init__(
        self,
        path: Path,
        *,
        retention_days: int = 7,
        max_bytes: int = 32 * 1024 * 1024,
        batch_seconds: float = 0.25,
        batch_size: int = 64,
        max_pending: int = 50000,
    ):
        self.path = path
        self.retention_days = max(1, retention_days)
        self.max_bytes = max(1, max_bytes)
        self._batch_seconds = max(0.01, float(batch_seconds))
        self._batch_size = max(1, int(batch_size))
        self._max_pending = max(100, int(max_pending))
        self._lock = threading.RLock()
        self._queue_lock = threading.Lock()
        self._queue_cond = threading.Condition(self._queue_lock)
        self._pending_lines: deque[str] = deque()
        self._dropped_count = 0
        self._writer_thread: threading.Thread | None = None
        self._writer_stopping = False
        self.path.parent.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _legacy_id(raw_line: str, line_number: int) -> str:
        payload = f"{line_number}:{raw_line}".encode("utf-8", errors="ignore")
        return hashlib.sha1(payload).hexdigest()[:24]

    def _parse_line(self, raw_line: str, line_number: int) -> dict[str, Any] | None:
        try:
            item = json.loads(raw_line)
        except Exception:
            return None
        if not isinstance(item, dict):
            return None
        parsed = dict(item)
        parsed["id"] = str(parsed.get("id") or self._legacy_id(raw_line, line_number))
        return parsed

    @staticmethod
    def _serialize_item(item: dict[str, Any]) -> str:
        return json.dumps(item, ensure_ascii=False, separators=(",", ":"))

    @staticmethod
    def _matches_filters(item: dict[str, Any], *, type: str = "", start_date: str = "", end_date: str = "") -> bool:
        t = str(item.get("time") or "")
        day = t[:10]
        if type and item.get("type") != type:
            return False
        if start_date and day < start_date:
            return False
        if end_date and day > end_date:
            return False
        return True

    def is_async_writer_running(self) -> bool:
        return self._writer_thread is not None and not self._writer_stopping

    def start_writer(self) -> threading.Thread:
        with self._queue_cond:
            if self._writer_thread is not None and self._writer_thread.is_alive():
                return self._writer_thread
            self._writer_stopping = False
            thread = threading.Thread(target=self._run_writer, daemon=True, name="log-writer")
            self._writer_thread = thread
            thread.start()
            return thread

    def _run_writer(self) -> None:
        while True:
            with self._queue_cond:
                while not self._pending_lines and not self._writer_stopping:
                    self._queue_cond.wait()
                if not self._pending_lines and self._writer_stopping:
                    return
                if not self._writer_stopping and len(self._pending_lines) < self._batch_size:
                    deadline = time.monotonic() + self._batch_seconds
                    while not self._writer_stopping and len(self._pending_lines) < self._batch_size:
                        remaining = deadline - time.monotonic()
                        if remaining <= 0:
                            break
                        self._queue_cond.wait(remaining)
            try:
                self._drain_batch_to_disk()
            except Exception as exc:
                logger.error({"event": "log_writer_flush_failed", "error": str(exc)})
                time.sleep(0.5)

    def _drain_batch_to_disk(self) -> int:
        # Lock ordering invariant: always acquire self._lock before self._queue_lock.
        with self._lock:
            with self._queue_lock:
                if not self._pending_lines:
                    return 0
                batch = list(self._pending_lines)
                self._pending_lines.clear()
            try:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                with self.path.open("a", encoding="utf-8") as file:
                    file.writelines(batch)
                return len(batch)
            except Exception:
                with self._queue_lock:
                    space = max(0, self._max_pending - len(self._pending_lines))
                    if space > 0:
                        for line in reversed(batch[-space:]):
                            self._pending_lines.appendleft(line)
                raise

    def flush(self) -> int:
        return self._drain_batch_to_disk()

    def stop_writer(self, timeout: float = 10.0) -> None:
        with self._queue_cond:
            thread = self._writer_thread
            if thread is None:
                self._writer_stopping = False
                return
            self._writer_stopping = True
            self._queue_cond.notify_all()
        thread.join(timeout=timeout)
        with self._queue_cond:
            self._writer_thread = None
            self._writer_stopping = False
        self.flush()

    def add(self, type: str, summary: str = "", detail: dict[str, Any] | None = None, **data: Any) -> None:
        item = {
            "id": uuid4().hex,
            "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "type": type,
            "summary": summary,
            "detail": detail or data,
        }
        line = self._serialize_item(item) + "\n"
        with self._queue_cond:
            if self._writer_thread is not None and not self._writer_stopping:
                if len(self._pending_lines) >= self._max_pending:
                    self._pending_lines.popleft()
                    self._dropped_count += 1
                self._pending_lines.append(line)
                if len(self._pending_lines) == 1 or len(self._pending_lines) >= self._batch_size:
                    self._queue_cond.notify_all()
                return
        with self._lock, self.path.open("a", encoding="utf-8") as file:
            file.write(line)

    @staticmethod
    def _iter_lines_reverse(path: Path, chunk_size: int = 65536):
        with path.open("rb") as handle:
            handle.seek(0, os.SEEK_END)
            position = handle.tell()
            remainder = b""
            while position > 0:
                read_size = min(chunk_size, position)
                position -= read_size
                handle.seek(position)
                chunk = handle.read(read_size) + remainder
                parts = chunk.split(b"\n")
                if position > 0:
                    remainder = parts[0]
                    emit = parts[1:]
                else:
                    remainder = b""
                    emit = parts
                for raw_bytes in reversed(emit):
                    raw_bytes = raw_bytes.rstrip(b"\r")
                    if raw_bytes:
                        yield raw_bytes.decode("utf-8", errors="replace")
            if remainder:
                raw_bytes = remainder.rstrip(b"\r")
                if raw_bytes:
                    yield raw_bytes.decode("utf-8", errors="replace")

    def list(self, type: str = "", start_date: str = "", end_date: str = "", limit: int = 200) -> list[dict[str, Any]]:
        with self._lock:
            self._drain_batch_to_disk()
            return self._list(type=type, start_date=start_date, end_date=end_date, limit=limit)

    def _list(self, type: str = "", start_date: str = "", end_date: str = "", limit: int = 200) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        items: list[dict[str, Any]] = []
        for idx, raw_line in enumerate(self._iter_lines_reverse(self.path)):
            item = self._parse_line(raw_line, idx)
            if item is None:
                continue
            if not self._matches_filters(item, type=type, start_date=start_date, end_date=end_date):
                continue
            items.append(item)
            if len(items) >= limit:
                break
        return items

    def delete(self, ids: list[str]) -> dict[str, int]:
        with self._lock:
            self._drain_batch_to_disk()
            return self._delete(ids)

    def _delete(self, ids: list[str]) -> dict[str, int]:
        target_ids = {str(item or "").strip() for item in ids if str(item or "").strip()}
        if not self.path.exists() or not target_ids:
            return {"removed": 0}
        lines = self.path.read_text(encoding="utf-8").splitlines()
        kept_lines: list[str] = []
        removed = 0
        for line_number, raw_line in enumerate(lines):
            item = self._parse_line(raw_line, line_number)
            if item is None:
                kept_lines.append(raw_line)
                continue
            if str(item.get("id") or "") in target_ids:
                removed += 1
                continue
            kept_lines.append(self._serialize_item(item))
        content = "\n".join(kept_lines)
        if content:
            content += "\n"
        self.path.write_text(content, encoding="utf-8")
        return {"removed": removed}

    def cleanup(self, *, now: datetime | None = None) -> dict[str, int]:
        cutoff = ((now or datetime.now()) - timedelta(days=self.retention_days)).strftime("%Y-%m-%d %H:%M:%S")
        with self._lock:
            self._drain_batch_to_disk()
            if not self.path.exists():
                return {"removed": 0, "before_bytes": 0, "after_bytes": 0}
            before = self.path.stat()
            kept: deque[bytes] = deque()
            kept_bytes = 0
            removed = 0
            # Bound memory while retaining whole records and stable legacy IDs.
            with self.path.open("rb") as source:
                for line_number, raw_line in enumerate(source):
                    try:
                        item = json.loads(raw_line)
                    except (ValueError, UnicodeDecodeError):
                        item = None
                    if not isinstance(item, dict) or str(item.get("time") or "") < cutoff:
                        removed += 1
                        continue
                    if not item.get("id"):
                        item["id"] = self._legacy_id(raw_line.decode("utf-8").rstrip("\r\n"), line_number)
                        raw_line = (self._serialize_item(item) + "\n").encode("utf-8")
                    elif not raw_line.endswith(b"\n"):
                        raw_line += b"\n"
                    kept.append(raw_line)
                    kept_bytes += len(raw_line)
                    while kept_bytes > self.max_bytes:
                        kept_bytes -= len(kept.popleft())
                        removed += 1
            if not removed and before.st_size == kept_bytes:
                return {"removed": 0, "before_bytes": before.st_size, "after_bytes": kept_bytes}
            temporary_path = None
            try:
                with tempfile.NamedTemporaryFile(mode="wb", dir=self.path.parent, prefix=".logs-cleanup-", delete=False) as output:
                    temporary_path = Path(output.name)
                    os.fchmod(output.fileno(), before.st_mode & 0o777)
                    output.writelines(kept)
                    output.flush()
                    os.fsync(output.fileno())
                os.replace(temporary_path, self.path)
            finally:
                if temporary_path is not None:
                    temporary_path.unlink(missing_ok=True)
            return {"removed": removed, "before_bytes": before.st_size, "after_bytes": kept_bytes}


log_service = LogService(DATA_DIR / "logs.jsonl")


def start_log_cleanup_scheduler(stop_event: threading.Event, *, interval_seconds: float = 3600) -> threading.Thread:
    def worker():
        while not stop_event.wait(interval_seconds):
            try:
                logger.info({"event": "log_cleanup", **log_service.cleanup()})
            except Exception as exc:
                logger.error({"event": "log_cleanup_failed", "error": str(exc)})

    thread = threading.Thread(target=worker, daemon=True, name="log-cleanup")
    thread.start()
    return thread


def _collect_urls(value: object) -> list[str]:
    urls: list[str] = []
    if isinstance(value, dict):
        for key, item in value.items():
            if key == "url" and isinstance(item, str):
                urls.append(item)
            elif key == "urls" and isinstance(item, list):
                urls.extend(str(url) for url in item if isinstance(url, str))
            else:
                urls.extend(_collect_urls(item))
    elif isinstance(value, list):
        for item in value:
            urls.extend(_collect_urls(item))
    return urls


def _collect_account_emails(value: object) -> list[str]:
    emails: list[str] = []
    if isinstance(value, dict):
        for key, item in value.items():
            if key in {"_account_email", "account_email"} and isinstance(item, str) and item.strip():
                emails.append(item.strip())
            else:
                emails.extend(_collect_account_emails(item))
    elif isinstance(value, list):
        for item in value:
            emails.extend(_collect_account_emails(item))
    return emails


def _collect_conversation_ids(value: object) -> list[str]:
    ids: list[str] = []
    if isinstance(value, dict):
        for key, item in value.items():
            if key == "_conversation_id" and isinstance(item, str) and item.strip():
                ids.append(item.strip())
            else:
                ids.extend(_collect_conversation_ids(item))
    elif isinstance(value, list):
        for item in value:
            ids.extend(_collect_conversation_ids(item))
    return ids


def _strip_internal_response_fields(value: object) -> object:
    if isinstance(value, dict):
        return {
            key: _strip_internal_response_fields(item)
            for key, item in value.items()
            if key not in INTERNAL_RESPONSE_KEYS
        }
    if isinstance(value, list):
        return [_strip_internal_response_fields(item) for item in value]
    return value


def _request_excerpt(text: object, limit: int = 1000) -> str:
    value = str(text or "").strip()
    if not value:
        return ""
    normalized = " ".join(value.split())
    if len(normalized) <= limit:
        return normalized
    return normalized[: limit - 1].rstrip() + "…"


def _image_error_response(exc: Exception) -> JSONResponse:
    from services.protocol.conversation import public_image_error_message

    message = public_image_error_message(str(exc))
    if "no available image quota" in message.lower():
        return openai_error_response(
            {
                "error": {
                    "message": "no available image quota",
                    "type": "insufficient_quota",
                    "param": None,
                    "code": "insufficient_quota",
                }
            },
            429,
        )
    if hasattr(exc, "to_openai_error") and hasattr(exc, "status_code"):
        return JSONResponse(status_code=int(exc.status_code), content=exc.to_openai_error())
    return openai_error_response(message, 502)


def _protocol_error_response(exc: Exception, status_code: int, sse: str) -> JSONResponse:
    message = str(exc)
    if sse == "anthropic":
        return anthropic_error_response(message, status_code)
    return openai_error_response(message, status_code)


def _next_item(items):
    try:
        return True, next(items)
    except StopIteration:
        return False, None


@dataclass
class LoggedCall:
    identity: dict[str, object]
    endpoint: str
    model: str
    summary: str
    started: float = field(default_factory=time.time)
    request_text: str = ""
    request_shape: dict[str, int] | None = None

    async def run(self, handler, *args, sse: str = "openai"):
        from services.protocol.conversation import ImageGenerationError

        try:
            if self.endpoint.startswith("/v1/images"):
                if not _admit_image_handler():
                    raise HTTPException(
                        status_code=503,
                        detail={"error": "image service is busy; retry shortly"},
                    )
                queued_at = time.monotonic()
                trace_id = uuid4().hex
                from services.r2_group_storage import EGRESS_SEQUENCE
                egress_sequence = EGRESS_SEQUENCE.get()
                worker_started = False

                def measured_handler():
                    nonlocal worker_started
                    worker_started = True
                    _mark_image_handler_active(True)
                    events = [{"step": "handler_started", "at_s": round(time.monotonic() - queued_at, 4)}]
                    measured_args = args
                    if args and isinstance(args[0], dict):
                        body = dict(args[0])
                        previous_callback = body.get("progress_callback")

                        def progress(step):
                            events.append({"step": str(step), "at_s": round(time.monotonic() - queued_at, 4)})
                            if callable(previous_callback):
                                previous_callback(step)

                        body["progress_callback"] = progress
                        measured_args = (body, *args[1:])
                    try:
                        return handler(*measured_args)
                    finally:
                        _mark_image_handler_active(False)
                        events.append({"step": "handler_finished", "at_s": round(time.monotonic() - queued_at, 4)})
                        log_service.add("performance", "image stages", {"trace_id": trace_id, "sequence": egress_sequence, "model": self.model, "events": events})

                try:
                    result = await anyio.to_thread.run_sync(measured_handler, limiter=_image_handler_limiter())
                finally:
                    _release_image_handler(pending=not worker_started)
            else:
                result = await run_in_threadpool(handler, *args)
        except ImageGenerationError as exc:
            await self._log_async("调用失败", status="failed", error=str(exc), account_email=getattr(exc, "account_email", ""),
                     conversation_id=getattr(exc, "conversation_id", ""))
            return _image_error_response(exc)
        except HTTPException as exc:
            await self._log_async("调用失败", status="failed", error=str(exc.detail))
            raise
        except Exception as exc:
            await self._log_async("调用失败", status="failed", error=str(exc), account_email=getattr(exc, "account_email", ""))
            if self.endpoint.startswith("/v1/images"):
                return _image_error_response(exc)
            return _protocol_error_response(exc, 502, sse)

        if isinstance(result, dict):
            await self._log_async("调用完成", result)
            response = dict(result)
            response.pop("_account_email", None)
            return response

        sender = anthropic_sse_stream if sse == "anthropic" else sse_json_stream
        try:
            has_first, first = await run_in_threadpool(_next_item, result)
        except ImageGenerationError as exc:
            await self._log_async("调用失败", status="failed", error=str(exc), account_email=getattr(exc, "account_email", ""),
                     conversation_id=getattr(exc, "conversation_id", ""))
            return _image_error_response(exc)
        except HTTPException as exc:
            await self._log_async("调用失败", status="failed", error=str(exc.detail))
            raise
        except Exception as exc:
            await self._log_async("调用失败", status="failed", error=str(exc), account_email=getattr(exc, "account_email", ""))
            if self.endpoint.startswith("/v1/images"):
                return _image_error_response(exc)
            return _protocol_error_response(exc, 502, sse)
        if not has_first:
            await self._log_async("流式调用结束")
            return StreamingResponse(sender(()), media_type="text/event-stream")
        return StreamingResponse(sender(self.stream(itertools.chain([first], result))), media_type="text/event-stream")

    async def _log_async(self, suffix: str, result: object = None, status: str = "success", error: str = "",
                         urls: list[str] | None = None, account_email: str = "", conversation_id: str = "") -> None:
        if log_service.is_async_writer_running():
            self.log(suffix, result=result, status=status, error=error, urls=urls,
                     account_email=account_email, conversation_id=conversation_id)
            return
        await run_in_threadpool(
            self.log, suffix, result, status, error, urls, account_email, conversation_id
        )

    def stream(self, items):
        urls: list[str] = []
        account_emails: list[str] = []
        conversation_ids: list[str] = []
        failed = False
        try:
            for item in items:
                urls.extend(_collect_urls(item))
                account_emails.extend(_collect_account_emails(item))
                conversation_ids.extend(_collect_conversation_ids(item))
                yield _strip_internal_response_fields(item)
        except Exception as exc:
            failed = True
            self.log(
                "流式调用失败",
                status="failed",
                error=str(exc),
                urls=urls,
                account_email=(account_emails[0] if account_emails else getattr(exc, "account_email", "")),
                conversation_id=(conversation_ids[0] if conversation_ids else getattr(exc, "conversation_id", "")),
            )
            if self.endpoint.startswith("/v1/images") and not hasattr(exc, "to_openai_error"):
                from services.protocol.conversation import ImageGenerationError, public_image_error_message

                raise ImageGenerationError(public_image_error_message(str(exc))) from exc
            raise
        finally:
            if not failed:
                self.log("流式调用结束", urls=urls, account_email=account_emails[0] if account_emails else "",
                         conversation_id=conversation_ids[0] if conversation_ids else "")

    def log(self, suffix: str, result: object = None, status: str = "success", error: str = "",
            urls: list[str] | None = None, account_email: str = "", conversation_id: str = "") -> None:
        detail = {
            "key_id": self.identity.get("id"),
            "key_name": self.identity.get("name"),
            "role": self.identity.get("role"),
            "endpoint": self.endpoint,
            "model": self.model,
            "started_at": datetime.fromtimestamp(self.started).strftime("%Y-%m-%d %H:%M:%S"),
            "ended_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "duration_ms": int((time.time() - self.started) * 1000),
            "status": status,
        }
        request_excerpt = _request_excerpt(self.request_text)
        if request_excerpt:
            detail["request_text"] = request_excerpt
        if self.request_shape:
            detail["request_shape"] = self.request_shape
        if error:
            detail["error"] = error
        email = str(account_email or "").strip()
        if not email:
            emails = _collect_account_emails(result)
            email = emails[0] if emails else ""
        if email:
            detail["account_email"] = email
        conv_id = str(conversation_id or "").strip()
        if not conv_id:
            conv_ids = _collect_conversation_ids(result)
            conv_id = conv_ids[0] if conv_ids else ""
        if conv_id:
            detail["conversation_id"] = conv_id
        collected_urls = [*(urls or []), *_collect_urls(result)]
        if collected_urls and not self.endpoint.startswith("/v1/search"):
            detail["urls"] = list(dict.fromkeys(collected_urls))
        log_service.add(LOG_TYPE_CALL, f"{self.summary}{suffix}", detail)
