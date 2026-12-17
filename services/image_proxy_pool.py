from __future__ import annotations

import secrets
import threading
import time
from functools import lru_cache
from urllib.parse import quote, unquote, urlsplit, urlunsplit

from services.config import config
from services.proxy_service import normalize_proxy_url


def kookeey_sticky_proxy_urls(proxy_url: str, count: int) -> tuple[str, ...]:
    parsed = urlsplit(normalize_proxy_url(proxy_url))
    host = parsed.hostname or ""
    if not host.endswith((".kookeey.info", ".kookeey.com")) or not parsed.username or not parsed.password:
        raise ValueError("Kookeey image proxy pool requires an authenticated Kookeey gateway URL")

    password = unquote(parsed.password)
    timed_parts = password.rsplit("-", 3)
    if (
        len(timed_parts) == 4
        and len(timed_parts[1]) == 2
        and timed_parts[1].isalpha()
        and len(timed_parts[2]) == 8
        and timed_parts[2].isalnum()
    ):
        base, country = timed_parts[:2]
    else:
        sticky_parts = password.rsplit("-", 2)
        if (
            len(sticky_parts) != 3
            or len(sticky_parts[1]) != 2
            or not sticky_parts[1].isalpha()
            or len(sticky_parts[2]) != 8
            or not sticky_parts[2].isalnum()
        ):
            raise ValueError("Kookeey image proxy password must use sticky or timed extraction format")
        base, country = sticky_parts[:2]

    username = quote(unquote(parsed.username), safe="")
    address = f"[{host}]" if ":" in host else host
    if parsed.port is not None:
        address += f":{parsed.port}"
    session_ids: set[str] = set()
    urls: list[str] = []
    while len(urls) < count:
        session_id = secrets.token_hex(4)
        if session_id in session_ids:
            continue
        session_ids.add(session_id)
        session_password = quote(f"{base}-{country}-{session_id}", safe="")
        netloc = f"{username}:{session_password}@{address}"
        urls.append(urlunsplit(parsed._replace(netloc=netloc)))
    return tuple(urls)


class ImageProxyUnavailableError(RuntimeError):
    pass


class ImageProxyLease:
    def __init__(self, pool: ImageProxyPool, index: int, url: str) -> None:
        self._pool = pool
        self._index = index
        self.url = url
        self.slot = index + 1
        self._released = False

    def release(self) -> None:
        if self._released:
            return
        self._released = True
        self._pool.release(self._index)

    def cooldown(self, seconds: float) -> None:
        self._pool.cooldown(self._index, seconds)

    def report_failure(self, cooldown_seconds: float = 30.0) -> None:
        self._pool.report_failure(self._index, cooldown_seconds)

    def report_success(self) -> None:
        self._pool.report_success(self._index)

    def __enter__(self) -> ImageProxyLease:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.release()


class ImageProxyPool:
    def __init__(self, urls: tuple[str, ...], per_proxy_concurrency: int) -> None:
        if not urls or per_proxy_concurrency < 1:
            raise ValueError("image proxy pool needs URLs and positive concurrency")
        if len(set(urls)) != len(urls):
            raise ValueError("image proxy pool contains duplicate URLs")
        self._urls = urls
        self._limit = per_proxy_concurrency
        self._active = [0] * len(urls)
        self._blocked_until = [0.0] * len(urls)
        self._next = 0
        # Adaptive health penalty: failed exits are deprioritized while healthy
        # exits continue serving traffic. Penalty decays on successful requests.
        self._penalty = [0.0] * len(urls)
        self._failed_at = [0.0] * len(urls)
        self._condition = threading.Condition()

    @property
    def size(self) -> int:
        return len(self._urls)

    def acquire(self, excluded_urls: set[str] | None = None, deadline: float | None = None) -> ImageProxyLease:
        with self._condition:
            while True:
                now = time.monotonic()
                if deadline is not None and now >= deadline:
                    raise ImageProxyUnavailableError("image proxy wait exceeded request budget")
                available = False
                candidates: list[tuple[float, int]] = []
                for offset in range(len(self._urls)):
                    index = (self._next + offset) % len(self._urls)
                    if self._blocked_until[index] > now or self._urls[index] in (excluded_urls or ()):
                        continue
                    available = True
                    if self._active[index] < self._limit:
                        age = max(0.0, now - self._failed_at[index])
                        penalty = self._penalty[index] * (0.5 ** (age / 300.0))
                        # Reintroduce recovered exits after a bounded observation period.
                        candidates.append((penalty if penalty >= 0.1 else 0.0, offset))
                if candidates:
                    _, offset = min(candidates)
                    index = (self._next + offset) % len(self._urls)
                    self._active[index] += 1
                    self._next = (index + 1) % len(self._urls)
                    return ImageProxyLease(self, index, self._urls[index])
                if not available:
                    # Do not queue requests waiting for blocked exits to recover.
                    raise ImageProxyUnavailableError("all image proxy exits are temporarily blocked")
                pending = [until - now for until in self._blocked_until if until > now]
                wait = min(pending) if pending else None
                if deadline is not None:
                    wait = min(wait, deadline - now) if wait is not None else deadline - now
                self._condition.wait(timeout=wait)

    def cooldown(self, index: int, seconds: float) -> None:
        with self._condition:
            self._blocked_until[index] = max(self._blocked_until[index], time.monotonic() + seconds)
            self._condition.notify_all()

    def report_failure(self, index: int, cooldown_seconds: float = 30.0) -> None:
        with self._condition:
            now = time.monotonic()
            aged = self._penalty[index] * (0.5 ** (max(0.0, now - self._failed_at[index]) / 300.0))
            self._penalty[index] = min(32.0, aged * 2.0 + 1.0)
            self._failed_at[index] = now
            cooldown_seconds = min(300.0, cooldown_seconds * max(1.0, self._penalty[index]))
            self._blocked_until[index] = max(self._blocked_until[index], time.monotonic() + cooldown_seconds)
            self._condition.notify_all()

    def report_success(self, index: int) -> None:
        with self._condition:
            self._penalty[index] = max(0.0, self._penalty[index] * 0.7 - 0.1)

    def release(self, index: int) -> None:
        with self._condition:
            self._active[index] -= 1
            self._condition.notify()


@lru_cache(maxsize=4)
def _configured_pool(
    explicit_urls: tuple[str, ...],
    proxy_url: str,
    session_count: int,
    per_proxy_concurrency: int,
) -> ImageProxyPool:
    if explicit_urls:
        urls = tuple(normalize_proxy_url(url) for url in explicit_urls)
    elif session_count > 1:
        urls = kookeey_sticky_proxy_urls(proxy_url, session_count)
    else:
        urls = (normalize_proxy_url(proxy_url),)
    return ImageProxyPool(urls, per_proxy_concurrency)


def get_image_proxy_pool() -> ImageProxyPool:
    return _configured_pool(
        config.image_proxy_urls,
        config.image_proxy_url,
        config.image_proxy_pool_size,
        config.image_proxy_per_session_concurrency,
    )
