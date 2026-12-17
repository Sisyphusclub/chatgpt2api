from __future__ import annotations

import asyncio
import base64
import binascii
import json
import mimetypes
import os
import re
import time
from io import BytesIO
from pathlib import PurePosixPath
from typing import Any, TypeGuard
from urllib.parse import unquote, unquote_to_bytes, urlparse
from weakref import WeakKeyDictionary

import anyio
from curl_cffi import CurlError, CurlHttpVersion, CurlOpt, requests
from curl_cffi.const import CurlECode
from fastapi import HTTPException, Request
from PIL import Image, UnidentifiedImageError
from starlette.datastructures import UploadFile

from utils.log import logger

ImageInput = tuple[bytes, str, str]
ImageSource = str | UploadFile | ImageInput

MAX_IMAGE_REFERENCE_BYTES = 50 * 1024 * 1024
IMAGE_URL_FETCH_CONCURRENCY = max(1, int(os.getenv("IMAGE_URL_FETCH_CONCURRENCY", "2000")))
IMAGE_URL_FETCH_TIMEOUT_SECS = 45
IMAGE_URL_FETCH_BUDGET_SECS = 90
IMAGE_URL_FETCH_CONNECT_SECS = 5
IMAGE_URL_FETCH_STALL_SECS = 8
IMAGE_URL_FETCH_RETRY_CODES = {
    CurlECode.COULDNT_RESOLVE_HOST,
    CurlECode.COULDNT_CONNECT,
    CurlECode.PARTIAL_FILE,
    CurlECode.OPERATION_TIMEDOUT,
    CurlECode.GOT_NOTHING,
    CurlECode.SEND_ERROR,
    CurlECode.RECV_ERROR,
    CurlECode.HTTP2_STREAM,
}
IMAGE_URL_FETCH_RETRY_STATUSES = {408, 500, 502, 503, 504}
IMAGE_REFERENCE_FIELDS = {"image", "image[]", "images", "images[]", "image_url", "image_url[]"}
MASK_REFERENCE_FIELDS = {"mask", "mask[]"}
_image_url_fetch_limiters: WeakKeyDictionary[asyncio.AbstractEventLoop, anyio.CapacityLimiter] = WeakKeyDictionary()
_image_validation_limiters: WeakKeyDictionary[asyncio.AbstractEventLoop, anyio.CapacityLimiter] = WeakKeyDictionary()


def _image_validation_limiter() -> anyio.CapacityLimiter:
    loop = asyncio.get_running_loop()
    limiter = _image_validation_limiters.get(loop)
    if limiter is None:
        default_cap = min(64, max(16, (os.cpu_count() or 8) * 4))
        raw = os.getenv("IMAGE_VALIDATION_CONCURRENCY", str(default_cap))
        limiter = anyio.CapacityLimiter(max(1, min(2000, int(raw))))
        _image_validation_limiters[loop] = limiter
    return limiter


def _validate_image_input(image: ImageInput, param: str) -> ImageInput:
    data, _, _ = image
    if not data or len(data) > MAX_IMAGE_REFERENCE_BYTES:
        raise HTTPException(status_code=400, detail={"error": {
            "message": f"{param} must be a non-empty image no larger than 50 MiB",
            "type": "invalid_request_error", "param": param, "code": "invalid_image",
        }})
    try:
        # Opening only parses the header; load must also validate the pixel stream.
        with Image.open(BytesIO(data)) as decoded:
            decoded.load()
    except (UnidentifiedImageError, OSError, ValueError, SyntaxError, EOFError, Image.DecompressionBombError) as exc:
        logger.warning({"event": "image_reference_invalid", "param": param,
                        "error_type": type(exc).__name__})
        raise HTTPException(status_code=400, detail={"error": {
            "message": f"Invalid {param}: image data cannot be decoded; please re-export and upload a valid image",
            "type": "invalid_request_error", "param": param, "code": "invalid_image",
        }}) from exc
    return image


def _image_url_fetch_limiter() -> anyio.CapacityLimiter:
    loop = asyncio.get_running_loop()
    limiter = _image_url_fetch_limiters.get(loop)
    if limiter is None:
        limiter = anyio.CapacityLimiter(IMAGE_URL_FETCH_CONCURRENCY)
        _image_url_fetch_limiters[loop] = limiter
    return limiter


def _clean(value: object, default: str = "") -> str:
    """清理字符串：转换为字符串并去掉首尾空白。"""
    text = str(value if value is not None else default).strip()
    return text or default


def _is_upload(value: object) -> TypeGuard[UploadFile]:
    """识别上传文件：兼容 Starlette 表单返回的 UploadFile。"""
    return isinstance(value, UploadFile)


def _parse_bool(value: object) -> bool | None:
    """解析布尔字段：兼容 JSON 布尔值和表单字符串。"""
    if value is None or value == "":
        return None
    if isinstance(value, bool):
        return value
    text = _clean(value).lower()
    if text in {"true", "1", "yes", "y", "on"}:
        return True
    if text in {"false", "0", "no", "n", "off"}:
        return False
    raise HTTPException(status_code=400, detail={"error": "stream must be a boolean"})


def _parse_count(value: object) -> int:
    """解析生成数量：保持图片接口的 1 到 4 限制。"""
    try:
        count = int(value or 1)
    except (TypeError, ValueError) as exc:
        raise HTTPException(status_code=400, detail={"error": "n must be an integer"}) from exc
    if count < 1 or count > 4:
        raise HTTPException(status_code=400, detail={"error": "n must be between 1 and 4"})
    return count


def _parse_optional_frame_value(value: object, name: str, minimum: int, maximum: int) -> int | None:
    if value is None or value == "":
        return None
    if isinstance(value, bool):
        raise HTTPException(status_code=400, detail={"error": f"{name} must be an integer"})
    try:
        parsed = int(value)
    except (TypeError, ValueError) as exc:
        raise HTTPException(status_code=400, detail={"error": f"{name} must be an integer"}) from exc
    if str(value).strip() not in {str(parsed), f"+{parsed}"}:
        raise HTTPException(status_code=400, detail={"error": f"{name} must be an integer"})
    if parsed < minimum or parsed > maximum:
        raise HTTPException(status_code=400, detail={"error": f"{name} must be between {minimum} and {maximum}"})
    if name == "frame_duration_ms" and parsed % 10:
        raise HTTPException(status_code=400, detail={"error": "frame_duration_ms must be a multiple of 10"})
    return parsed


def _payload_from_fields(fields: dict[str, Any]) -> dict[str, Any]:
    """构造图片编辑载荷：从表单或 JSON 字段提取通用参数。"""
    prompt = _clean(fields.get("prompt"))
    if not prompt:
        raise HTTPException(status_code=400, detail={"error": "prompt is required"})
    payload = {
        "prompt": prompt,
        "model": _clean(fields.get("model"), "gpt-image-2"),
        "n": _parse_count(fields.get("n")),
        "size": _clean(fields.get("size")) or None,
        "quality": _clean(fields.get("quality"), "auto"),
        # Image responses are stored and served through /images/... by default;
        # callers that need the legacy inline payload can still request b64_json.
        "response_format": _clean(fields.get("response_format"), "url"),
        "background": _clean(fields.get("background"), "auto"),
        "output_format": _clean(fields.get("output_format"), "png"),
        "frame_count": _parse_optional_frame_value(fields.get("frame_count"), "frame_count", 1, 30),
        "frame_duration_ms": _parse_optional_frame_value(
            fields.get("frame_duration_ms"), "frame_duration_ms", 10, 60000
        ),
        "stream": _parse_bool(fields.get("stream")),
    }
    if (payload["frame_count"] is not None or payload["frame_duration_ms"] is not None) and payload["output_format"].lower() != "gif":
        raise HTTPException(status_code=400, detail={"error": "frame_count and frame_duration_ms require output_format='gif'"})
    if "client_task_id" in fields:
        payload["client_task_id"] = _clean(fields.get("client_task_id"))
    return payload


def _json_reference_value(value: object) -> object:
    """解析表单图片引用：支持把 images 字段写成 JSON 字符串。"""
    if not isinstance(value, str):
        return value
    text = value.strip()
    if not text or text[0] not in "[{":
        return value
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return value


def _decode_base64_image(value: object, filename: str, mime_type: str) -> ImageInput:
    try:
        data = base64.b64decode(str(value).strip(), validate=True)
    except (binascii.Error, ValueError) as exc:
        raise HTTPException(status_code=400, detail={"error": "invalid base64 image data"}) from exc
    if not data:
        raise HTTPException(status_code=400, detail={"error": "image file is empty"})
    if len(data) > MAX_IMAGE_REFERENCE_BYTES:
        raise HTTPException(status_code=400, detail={"error": "image URL exceeds 50MB limit"})
    return data, filename, mime_type


def _source_from_object(value: dict[str, Any]) -> list[ImageSource]:
    """提取图片引用对象：支持 image_url 或 url，明确拒绝 file_id。"""
    has_url = "image_url" in value or "url" in value
    if value.get("file_id"):
        raise HTTPException(
            status_code=400,
            detail={"error": "file_id image references are not supported; use image_url instead"},
        )
    inline = value.get("b64_json") or value.get("base64")
    if inline:
        filename = _clean(value.get("filename") or value.get("file_name"), "image.png")
        mime_type = _clean(value.get("mime_type") or value.get("mimeType"), "image/png")
        return [_decode_base64_image(inline, filename, mime_type)]
    if not has_url:
        raise HTTPException(status_code=400, detail={"error": "image reference must include image_url"})
    image_url = value.get("image_url", value.get("url"))
    if isinstance(image_url, dict):
        image_url = image_url.get("url")
    return _sources_from_value(image_url)


def _sources_from_value(value: object) -> list[ImageSource]:
    """展开图片引用：把字符串、数组和对象统一成图片来源列表。"""
    value = _json_reference_value(value)
    if _is_upload(value):
        return [value]
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return []
        if text.lower().startswith(("data:", "http://", "https://")):
            return [text]
        return [_decode_base64_image(text, "image.png", "image/png")]
    if isinstance(value, list):
        sources: list[ImageSource] = []
        for item in value:
            sources.extend(_sources_from_value(item))
        return sources
    if isinstance(value, dict):
        return _source_from_object(value)
    if value is None:
        return []
    raise HTTPException(status_code=400, detail={"error": "invalid image reference"})


def _json_image_sources(body: dict[str, Any]) -> list[ImageSource]:
    """读取 JSON 图片引用：优先支持官方 images 数组字段。"""
    sources: list[ImageSource] = []
    for key in ("images", "image", "image_url"):
        if key in body:
            sources.extend(_sources_from_value(body.get(key)))
    return sources


def _json_mask_sources(body: dict[str, Any]) -> list[ImageSource]:
    """读取 JSON mask 引用。"""
    mask = body.get("mask")
    if mask is not None:
        return _sources_from_value(mask)
    return []


async def parse_image_edit_request(request: Request) -> tuple[dict[str, Any], list[ImageSource], list[ImageSource]]:
    """解析图片编辑请求：同时支持 multipart 上传和官方 JSON 图片 URL。
    
    返回 (payload, image_sources, mask_sources)
    """
    content_type = request.headers.get("content-type", "").split(";", 1)[0].strip().lower()
    if content_type == "application/json":
        try:
            body = await request.json()
        except json.JSONDecodeError as exc:
            raise HTTPException(status_code=400, detail={"error": "invalid JSON body"}) from exc
        if not isinstance(body, dict):
            raise HTTPException(status_code=400, detail={"error": "JSON body must be an object"})
        return _payload_from_fields(body), _json_image_sources(body), _json_mask_sources(body)

    form = await request.form()
    fields: dict[str, Any] = {}
    for key in ("client_task_id", "prompt", "model", "n", "size", "quality", "response_format", "background", "output_format", "frame_count", "frame_duration_ms", "stream"):
        value = form.get(key)
        if isinstance(value, str):
            fields[key] = value
    sources: list[ImageSource] = []
    mask_sources: list[ImageSource] = []
    for key, value in form.multi_items():
        if key in IMAGE_REFERENCE_FIELDS:
            sources.extend(_sources_from_value(value))
        elif key in MASK_REFERENCE_FIELDS:
            mask_sources.extend(_sources_from_value(value))
    return _payload_from_fields(fields), sources, mask_sources


def _extension_from_mime(mime_type: str) -> str:
    """推导图片扩展名：把 MIME 类型转换为常见文件后缀。"""
    subtype = mime_type.split("/", 1)[1].split("+", 1)[0] if "/" in mime_type else "png"
    if subtype == "jpeg":
        return "jpg"
    return re.sub(r"[^a-z0-9]+", "", subtype.lower()) or "png"


def _safe_filename(name: str, mime_type: str, fallback: str) -> str:
    """生成安全文件名：清理 URL 文件名并补齐扩展名。"""
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("._")
    if not cleaned:
        cleaned = fallback
    if "." not in cleaned:
        cleaned = f"{cleaned}.{_extension_from_mime(mime_type)}"
    return cleaned


def _decode_data_url(url: str) -> ImageInput:
    """解码 data URL：把内联图片转成标准图片输入元组。"""
    header, separator, payload = url.partition(",")
    if not separator:
        raise HTTPException(status_code=400, detail={"error": "invalid data image URL"})
    mime_type = header.split(";", 1)[0].removeprefix("data:") or "image/png"
    if not mime_type.startswith("image/"):
        raise HTTPException(status_code=400, detail={"error": "image_url must point to an image"})
    try:
        data = base64.b64decode(payload, validate=True) if ";base64" in header else unquote_to_bytes(payload)
    except (binascii.Error, ValueError) as exc:
        raise HTTPException(status_code=400, detail={"error": "invalid data image URL"}) from exc
    if not data:
        raise HTTPException(status_code=400, detail={"error": "image URL is empty"})
    if len(data) > MAX_IMAGE_REFERENCE_BYTES:
        raise HTTPException(status_code=400, detail={"error": "image URL exceeds 50MB limit"})
    return data, f"image_url.{_extension_from_mime(mime_type)}", mime_type


def _response_mime_type(response: requests.Response, parsed_path: str) -> str:
    """识别下载图片类型：优先响应头，必要时按 URL 后缀推断。"""
    header_type = str(response.headers.get("content-type") or "").split(";", 1)[0].strip().lower()
    guessed_type = mimetypes.guess_type(parsed_path)[0] or ""
    if header_type.startswith("image/"):
        return header_type
    if header_type and header_type not in {"application/octet-stream", "binary/octet-stream"}:
        raise HTTPException(status_code=400, detail={"error": "image_url must point to an image"})
    if guessed_type.startswith("image/"):
        return guessed_type
    if not header_type or header_type in {"application/octet-stream", "binary/octet-stream"}:
        return "image/png"
    raise HTTPException(status_code=400, detail={"error": "image_url must point to an image"})


def _filename_from_url(parsed_path: str, mime_type: str) -> str:
    """生成 URL 图片文件名：从链接路径提取名称并做安全化。"""
    raw_name = PurePosixPath(unquote(parsed_path)).name
    return _safe_filename(raw_name, mime_type, "image_url")


def _download_image_url(url: str) -> ImageInput:
    """下载远程图片：把 http/https 图片链接转成标准图片输入元组。"""
    source = _clean(url)
    if source.startswith("data:"):
        return _decode_data_url(source)
    parsed = urlparse(source)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise HTTPException(status_code=400, detail={"error": "image_url must be an http or https URL"})
    started = time.monotonic()
    deadline = started + IMAGE_URL_FETCH_BUDGET_SECS
    # Retry the reference GET before submitting any image generation task.
    for attempt in range(2):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise HTTPException(status_code=502, detail={"error": "image_url fetch timed out"})
        try:
            options = {
                CurlOpt.PROXY: "",
                CurlOpt.CONNECTTIMEOUT_MS: IMAGE_URL_FETCH_CONNECT_SECS * 1000,
            }
            # Probe a stalled connection once, then give a slow source its full read budget.
            if not attempt:
                options.update({CurlOpt.LOW_SPEED_LIMIT: 1024, CurlOpt.LOW_SPEED_TIME: IMAGE_URL_FETCH_STALL_SECS})
            with requests.Session(trust_env=False, verify=True, curl_options=options) as session:
                response = session.get(
                    source,
                    headers={"Accept": "image/*,*/*;q=0.8", "User-Agent": "chatgpt2api image fetcher"},
                    timeout=min(IMAGE_URL_FETCH_TIMEOUT_SECS, remaining),
                    allow_redirects=True,
                    http_version=CurlHttpVersion.V1_1 if attempt else None,
                )
        except CurlError as exc:
            if attempt == 1 or exc.code not in IMAGE_URL_FETCH_RETRY_CODES:
                raise HTTPException(status_code=502, detail={
                    "error": f"image_url fetch failed: transport error (curl code {exc.code})",
                }) from exc
            logger.warning({"event": "image_url_fetch_retry", "attempt": attempt + 1,
                            "host": parsed.hostname, "curl_code": exc.code})
        else:
            if 200 <= response.status_code < 300:
                break
            retryable = response.status_code in IMAGE_URL_FETCH_RETRY_STATUSES
            if attempt == 1 or not retryable:
                raise HTTPException(status_code=502 if retryable else 400, detail={
                    "error": f"image_url fetch failed: HTTP {response.status_code}",
                })
            logger.warning({"event": "image_url_fetch_retry", "attempt": attempt + 1,
                            "host": parsed.hostname, "status_code": response.status_code})
        time.sleep(min(1, max(0, deadline - time.monotonic())))
    content_length = _clean(response.headers.get("content-length"))
    if content_length and content_length.isdigit() and int(content_length) > MAX_IMAGE_REFERENCE_BYTES:
        raise HTTPException(status_code=400, detail={"error": "image_url exceeds 50MB limit"})
    data = response.content
    if not data:
        raise HTTPException(status_code=400, detail={"error": "image_url returned empty content"})
    if len(data) > MAX_IMAGE_REFERENCE_BYTES:
        raise HTTPException(status_code=400, detail={"error": "image_url exceeds 50MB limit"})
    mime_type = _response_mime_type(response, parsed.path)
    logger.info({"event": "image_reference_transport", "transport": "direct", "host": parsed.hostname,
                 "bytes": len(data), "elapsed_secs": round(time.monotonic() - started, 2)})
    return data, _filename_from_url(parsed.path, mime_type), mime_type


async def read_image_sources(sources: list[ImageSource], *, param: str = "image") -> list[ImageInput]:
    """读取图片来源：上传文件直接读取，URL 下载后统一返回图片元组。"""
    if not sources:
        raise HTTPException(status_code=400, detail={"error": "image file or image_url is required"})
    slots = asyncio.Semaphore(2000)
    downloads: dict[str, asyncio.Task] = {}

    async def download(source: str) -> ImageInput:
        async with slots:
            # FileResponse uses the default limiter; URL reads must use their own.
            return await anyio.to_thread.run_sync(_download_image_url, source, limiter=_image_url_fetch_limiter())

    async def read_unvalidated(source: ImageSource) -> ImageInput:
        if isinstance(source, tuple):
            return source
        if _is_upload(source):
            try:
                image_data = await source.read()
            finally:
                await source.close()
            if not image_data:
                raise HTTPException(status_code=400, detail={"error": "image file is empty"})
            return image_data, source.filename or "image.png", source.content_type or "image/png"
        if source not in downloads:
            downloads[source] = asyncio.create_task(download(source))
        return await downloads[source]

    async def read(source: ImageSource) -> ImageInput:
        started = time.monotonic()
        image = await read_unvalidated(source)
        read_done = time.monotonic()
        timings = {}
        def validate():
            timings["validation_queue_secs"] = round(time.monotonic() - read_done, 3)
            validation_started = time.monotonic()
            try:
                return _validate_image_input(image, param)
            finally:
                timings["validation_secs"] = round(time.monotonic() - validation_started, 3)
        try:
            return await anyio.to_thread.run_sync(validate, limiter=_image_validation_limiter())
        finally:
            logger.info({"event": "image_input_latency", "read_secs": round(read_done-started, 3),
                         "bytes": len(image[0]), **timings})

    results = await asyncio.gather(*(read(source) for source in sources), return_exceptions=True)
    for result in results:
        if isinstance(result, BaseException):
            raise result
    return results
