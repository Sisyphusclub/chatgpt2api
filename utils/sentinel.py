"""Browser bridge for the official OpenAI Sentinel SDK.

The SDK owns requirements collection, proof-of-work, and session-observer
generation. Keeping those operations inside Chromium avoids duplicating the
SDK's browser fingerprint and challenge algorithms in Python.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import os
from typing import Any
from urllib.parse import unquote, urlparse

from playwright.sync_api import Browser, BrowserContext, Page, Playwright, sync_playwright


OFFICIAL_SENTINEL_SDK_URL = "https://sentinel.openai.com/backend-api/sentinel/sdk.js"
SENTINEL_RUNNER_URL = "https://auth.openai.com/__chatgpt2api_sentinel__"
SO_OBSERVER_WAIT_MS = 5_000
SDK_READY_TIMEOUT_MS = 30_000
SDK_CALL_TIMEOUT_MS = 90_000

DEFAULT_SENTINEL_USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/145.0.0.0 Safari/537.36"
)


@dataclass(frozen=True)
class SentinelTokens:
    sentinel_token: str
    so_token: str = ""


def _playwright_proxy(proxy_url: str) -> dict[str, str] | None:
    candidate = str(proxy_url or "").strip()
    if not candidate:
        return None
    parsed = urlparse(candidate)
    if not parsed.hostname or not parsed.port:
        raise ValueError("sentinel_proxy_invalid")
    scheme = "socks5" if parsed.scheme.lower() in {"socks", "socks5h"} else parsed.scheme.lower()
    if scheme not in {"http", "https", "socks5"}:
        raise ValueError("sentinel_proxy_scheme_unsupported")
    host = f"[{parsed.hostname}]" if ":" in parsed.hostname else parsed.hostname
    result = {"server": f"{scheme}://{host}:{parsed.port}"}
    if parsed.username:
        result["username"] = unquote(parsed.username)
    if parsed.password:
        result["password"] = unquote(parsed.password)
    return result


def _session_proxy_url(session: Any) -> str:
    direct = getattr(session, "proxy", "")
    if isinstance(direct, str) and direct.strip():
        return direct.strip()
    proxies = getattr(session, "proxies", None)
    if isinstance(proxies, dict):
        for key in ("https", "all", "http"):
            value = proxies.get(key)
            if value:
                return str(value).strip()
    return ""


def _validate_sentinel_token(value: object, flow: str) -> str:
    token = str(value or "").strip()
    if not token:
        raise RuntimeError("sentinel_sdk_token_missing")
    try:
        payload = json.loads(token)
    except json.JSONDecodeError as exc:
        raise RuntimeError("sentinel_sdk_token_invalid_json") from exc
    if not isinstance(payload, dict):
        raise RuntimeError("sentinel_sdk_token_invalid_payload")
    if payload.get("e"):
        raise RuntimeError(f"sentinel_sdk_token_error: {payload['e']}")
    if not str(payload.get("c") or "").strip():
        raise RuntimeError("sentinel_sdk_challenge_missing")
    if str(payload.get("flow") or "").strip() != flow:
        raise RuntimeError("sentinel_sdk_flow_mismatch")
    return token


def _validate_so_token(value: object, flow: str) -> str:
    token = str(value or "").strip()
    if not token:
        raise RuntimeError("sentinel_sdk_so_token_missing")
    try:
        payload = json.loads(token)
    except json.JSONDecodeError:
        return token
    if not isinstance(payload, dict):
        raise RuntimeError("sentinel_sdk_so_token_invalid_payload")
    if payload.get("e"):
        raise RuntimeError(f"sentinel_sdk_so_token_error: {payload['e']}")
    if not str(payload.get("so") or "").strip():
        raise RuntimeError("sentinel_sdk_so_proof_missing")
    if str(payload.get("flow") or "").strip() != flow:
        raise RuntimeError("sentinel_sdk_so_flow_mismatch")
    return token


class OfficialSentinelSDK:
    """Runs the official SDK in a reusable, isolated Chromium context."""

    def __init__(
        self,
        device_id: str,
        *,
        user_agent: str = "",
        proxy_url: str = "",
        observer_wait_ms: int = SO_OBSERVER_WAIT_MS,
        browser_executable_path: str = "",
    ) -> None:
        self.device_id = str(device_id or "").strip()
        if not self.device_id:
            raise ValueError("sentinel_device_id_missing")
        self.user_agent = str(user_agent or DEFAULT_SENTINEL_USER_AGENT).strip()
        self.proxy_url = str(proxy_url or "").strip()
        self.observer_wait_ms = max(SO_OBSERVER_WAIT_MS, int(observer_wait_ms))
        self.browser_executable_path = str(
            browser_executable_path or os.getenv("SENTINEL_CHROMIUM_PATH") or ""
        ).strip()
        self._playwright: Playwright | None = None
        self._browser: Browser | None = None
        self._context: BrowserContext | None = None
        self._page: Page | None = None

    def _ensure_page(self) -> Page:
        if self._page is not None:
            return self._page

        playwright = sync_playwright().start()
        launch_options: dict[str, Any] = {
            "headless": True,
            "args": ["--disable-dev-shm-usage", "--no-sandbox"],
        }
        proxy = _playwright_proxy(self.proxy_url)
        if proxy:
            launch_options["proxy"] = proxy
        if self.browser_executable_path:
            launch_options["executable_path"] = self.browser_executable_path

        try:
            browser = playwright.chromium.launch(**launch_options)
            context = browser.new_context(
                user_agent=self.user_agent,
                viewport={"width": 1920, "height": 1080},
                locale="en-US",
                timezone_id="UTC",
            )
            context.add_cookies(
                [
                    {
                        "name": "oai-did",
                        "value": self.device_id,
                        "domain": ".openai.com",
                        "path": "/",
                        "secure": True,
                        "sameSite": "Lax",
                    }
                ]
            )
            page = context.new_page()
            page.route(
                SENTINEL_RUNNER_URL,
                lambda route: route.fulfill(
                    status=200,
                    content_type="text/html; charset=utf-8",
                    body="<!doctype html><html><head></head><body></body></html>",
                ),
            )
            page.goto(SENTINEL_RUNNER_URL, wait_until="domcontentloaded")
            page.add_script_tag(url=OFFICIAL_SENTINEL_SDK_URL)
            page.wait_for_function(
                "typeof window.SentinelSDK?.sessionObserverToken === 'function'",
                timeout=SDK_READY_TIMEOUT_MS,
            )
        except Exception:
            try:
                playwright.stop()
            except Exception:
                pass
            raise

        self._playwright = playwright
        self._browser = browser
        self._context = context
        self._page = page
        return page

    @staticmethod
    def _sdk_call(page: Page, method: str, flow: str) -> object:
        return page.evaluate(
            """
            async ({ method, flow, timeoutMs }) => {
              const call = window.SentinelSDK[method](flow);
              const timeout = new Promise((_, reject) => {
                setTimeout(() => reject(new Error(`sentinel_sdk_${method}_timeout`)), timeoutMs);
              });
              return await Promise.race([call, timeout]);
            }
            """,
            {"method": method, "flow": flow, "timeoutMs": SDK_CALL_TIMEOUT_MS},
        )

    def generate(self, flow: str, *, require_so: bool = False) -> SentinelTokens:
        normalized_flow = str(flow or "").strip()
        if not normalized_flow:
            raise ValueError("sentinel_flow_missing")
        page = self._ensure_page()
        init_result = self._sdk_call(page, "init", normalized_flow)
        if isinstance(init_result, str) and init_result.strip():
            raise RuntimeError(f"sentinel_sdk_init_failed: {init_result[:200]}")
        sentinel_token = _validate_sentinel_token(
            self._sdk_call(page, "token", normalized_flow),
            normalized_flow,
        )
        so_token = ""
        if require_so:
            page.wait_for_timeout(self.observer_wait_ms)
            so_token = _validate_so_token(
                self._sdk_call(page, "sessionObserverToken", normalized_flow),
                normalized_flow,
            )
        return SentinelTokens(sentinel_token=sentinel_token, so_token=so_token)

    def close(self) -> None:
        resources = (self._page, self._context, self._browser)
        self._page = None
        self._context = None
        self._browser = None
        for resource in resources:
            if resource is None:
                continue
            try:
                resource.close()
            except Exception:
                pass
        if self._playwright is not None:
            try:
                self._playwright.stop()
            except Exception:
                pass
            self._playwright = None

    def __enter__(self) -> "OfficialSentinelSDK":
        return self

    def __exit__(self, _exc_type, _exc, _traceback) -> None:
        self.close()


def build_sentinel_tokens(
    device_id: str,
    flow: str,
    *,
    user_agent: str = "",
    proxy_url: str = "",
    require_so: bool = False,
) -> SentinelTokens:
    with OfficialSentinelSDK(
        device_id,
        user_agent=user_agent,
        proxy_url=proxy_url,
    ) as sdk:
        return sdk.generate(flow, require_so=require_so)


def build_sentinel_token(
    session: Any,
    device_id: str,
    flow: str,
    *,
    user_agent: str = "",
    sec_ch_ua: str = "",
) -> tuple[str, str]:
    """Compatibility wrapper for older callers.

    ``sec_ch_ua`` remains accepted because existing callers pass it, but the
    real browser now owns client-hint headers.
    """
    del sec_ch_ua
    result = build_sentinel_tokens(
        device_id,
        flow,
        user_agent=user_agent,
        proxy_url=_session_proxy_url(session),
    )
    return result.sentinel_token, result.so_token
