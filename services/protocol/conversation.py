from __future__ import annotations

import base64
import json
import math
import os
import random
import re
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextvars import copy_context
from dataclasses import dataclass, field
from functools import lru_cache
from io import BytesIO
from typing import Any, Iterable, Iterator

import tiktoken
from PIL import Image, ImageOps

from services.account_service import account_service
from services.config import config
from services.image_proxy_pool import ImageProxyUnavailableError, get_image_proxy_pool
from services.r2_group_storage import EGRESS_LANE, EGRESS_SEQUENCE
from services.image_storage_service import image_storage_service
from services.openai_backend_api import (
    ImageContentPolicyError,
    ImageEmptyResponseError,
    ImageGenerationDelayedError,
    ImageNoImageFinalReplyError,
    ImagePollTimeoutError,
    ImageSourceRequiredError,
    ImageUpstreamToolError,
    OpenAIBackendAPI,
    _is_content_policy_error,
)
from utils.helper import (
    IMAGE_MODELS,
    UpstreamHTTPError,
    extract_image_from_message_content,
    is_codex_image_model,
    is_supported_image_model,
    split_image_model,
)
from utils.image_tokens import count_image_content_tokens, parse_image_size
from utils.image_upload_limits import upload_limit_cooldown_seconds
from utils.log import logger

MAX_GIF_DECODED_PIXELS = 40_000_000
MAX_GIF_OUTPUT_BYTES = 50 * 1024 * 1024


class ImageGenerationError(Exception):
    def __init__(
        self,
        message: str,
        status_code: int = 502,
        error_type: str = "server_error",
        code: str | None = "upstream_error",
        param: str | None = None,
        account_email: str = "",
        conversation_id: str = "",
        generation_not_submitted: bool = False,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.error_type = error_type
        self.code = code
        self.param = param
        self.account_email = account_email
        self.conversation_id = conversation_id
        self.generation_not_submitted = generation_not_submitted

    def to_openai_error(self) -> dict[str, Any]:
        error_dict = {
            "error": {
                "message": public_image_error_message(str(self)),
                "type": self.error_type,
                "param": self.param,
                "code": self.code,
            }
        }
        if self.account_email:
            error_dict["error"]["account_email"] = self.account_email
        return error_dict


def public_image_error_message(message: str) -> str:
    text = str(message or "").strip()
    lower = text.lower()
    if any(item in lower for item in ("backend-api/", "status=", "body=", "chatgpt.com", "upstreamhttperror")):
        return "The image generation request failed. Please try again later."
    return text or "The image generation request failed. Please try again later."


def is_token_invalid_error(message: str) -> bool:
    text = str(message or "").lower()
    return (
        "token_invalidated" in text
        or "token_revoked" in text
        or "token_expired" in text
        or "provided authentication token is expired" in text
        or "authentication token has been invalidated" in text
        or "invalidated oauth token" in text
    )


def is_tls_connection_error(message: str) -> bool:
    """检测可重试的上游传输错误。"""
    text = str(message or "").lower()
    return (
        "curl: (56)" in text
        or "curl: (92)" in text
        or "curl: (35)" in text
        or "tls connect error" in text
        or "openssl_internal" in text
        or "ssl: wrong_version_number" in text
        or "ssl: certificate_verify_failed" in text
        or "connection aborted" in text
        or "remote disconnected" in text
        or "connection reset by peer" in text
    )


def is_connection_timeout_error(message: str) -> bool:
    """检测连接超时错误（如 curl 28），这类错误可通过同账号短等待重试解决。"""
    text = str(message or "").lower()
    return (
        "curl: (28)" in text
        or "operation timed out" in text
        or "connection timed out" in text
        or "read timed out" in text
        or "connect timeout" in text
    )


_UPSTREAM_UNAVAILABLE_RE = re.compile(
    r"(?:"
    r"/backend-api/f/conversation(?:/prepare)?|"
    r"/backend-api/files(?:/[^/\s]+/uploaded)?|"
    r"chat_requirements_(?:prepare|finalize)|"
    r"bootstrap"
    r")\s+failed:\s*status=(?:502|503|504)\b",
    re.IGNORECASE,
)


def is_upstream_concurrency_limit_error(message: str) -> bool:
    text = str(message or "").lower()
    return "status=503" in text and (
        "reached concurrency limit" in text
        or "too many concurrent requests" in text
    )


def is_upstream_unavailable_error(message: str) -> bool:
    text = str(message or "")
    return bool(_UPSTREAM_UNAVAILABLE_RE.search(text)) or is_upstream_concurrency_limit_error(text)


def _upstream_unavailable_backoff_secs(
    retry_count: int,
    *,
    concurrency_limited: bool = False,
    retry_after: int | None = None,
) -> float:
    attempt = max(1, int(retry_count))
    base = min((1.0 if concurrency_limited else 0.75) * (2 ** (attempt - 1)), 5.0)
    if retry_after is not None and retry_after > 0:
        base = max(base, min(float(retry_after), 6.0))
    return round(base * random.uniform(0.65, 1.35), 3)


def is_pre_submission_proxy_forbidden(error: Exception) -> bool:
    """Recognize proxy block pages only in upload/bootstrap/prepare HTTP calls."""
    if not isinstance(error, UpstreamHTTPError) or error.status_code != 403:
        return False
    context = error.context
    if context not in {
        "bootstrap", "image_upload", "chat_requirements_prepare", "chat_requirements_finalize",
        "/backend-api/f/conversation/prepare",
    } and not re.fullmatch(r"/backend-api/files(?:/[^/]+/uploaded)?", context):
        return False
    if not isinstance(error.body, str):
        return False
    body = error.body.lower()
    return (
        "zscaler" in body
        or "err_access_denied" in body
        or ("cloudflare" in body and ("<html" in body or "<!doctype html" in body))
    )


def image_stream_error_message(message: str) -> str:
    text = str(message or "")
    if is_token_invalid_error(text):
        return "image generation failed"
    if is_tls_connection_error(text):
        return "upstream image connection failed, please retry later"
    if is_connection_timeout_error(text):
        return "upstream connection timed out, please retry later"
    return text or "image generation failed"


REFERENCED_IMAGE_IDS_RE = re.compile(r'"referenced_image_ids"\s*:\s*\[([^\]]+)\]')
# 检测模型返回的部分工具调用 JSON（如 {"size":"1920x1088","n":1}）
# 这些 JSON 包含图片生成工具的参数，但没有实际生成图片
TOOL_PARAMS_JSON_RE = re.compile(
    r'\{\s*"size"\s*:\s*"\d+x\d+"\s*,\s*"n"\s*:\s*\d+\s*\}'
)


def is_model_text_reply_instead_of_image(message: str) -> bool:
    """检测模型是否返回了文本回复（包含工具调用 JSON）而非实际生成图片。

    当上游 ChatGPT 未能触发图片生成工具时，会返回一段描述性文本，
    其中可能包含 JSON 参数（如 prompt、referenced_image_ids、size/n 等）。
    这种情况应被视为「上游未生成图片」而非「内容策略违规」。

    检测两种模式：
    1. 完整的工具调用 JSON（含 referenced_image_ids）
    2. 部分的工具参数 JSON（如 {"size":"1920x1088","n":1}）
    """
    if not message:
        return False
    if REFERENCED_IMAGE_IDS_RE.search(message):
        return True
    # 检测部分工具参数 JSON（模型返回了工具参数但未触发工具）
    if TOOL_PARAMS_JSON_RE.search(message):
        return True
    return False


def encode_images(images: Iterable[tuple[bytes, str, str]]) -> list[str]:
    return [base64.b64encode(data).decode("ascii") for data, _, _ in images if data]


def save_image_bytes(image_data: bytes, base_url: str | None = None) -> str:
    from services.r2_group_storage import save_image
    return save_image(image_data, base_url)


def message_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and str(item.get("type") or "") in {"text", "input_text", "output_text"}:
                parts.append(str(item.get("text") or ""))
        return "".join(parts)
    return ""


def normalize_messages(messages: object, system: Any = None) -> list[dict[str, Any]]:
    normalized = []
    if config.global_system_prompt:
        normalized.append({"role": "system", "content": config.global_system_prompt})
    system_text = message_text(system)
    if system_text:
        normalized.append({"role": "system", "content": system_text})
    if isinstance(messages, list):
        for message in messages:
            if not isinstance(message, dict):
                continue
            role = message.get("role", "user")
            content = message.get("content", "")
            text = message_text(content)
            images: list[tuple[bytes, str]] = []
            if role == "user":
                images.extend(extract_image_from_message_content(content))
                if isinstance(content, list):
                    for part in content:
                        if not isinstance(part, dict) or part.get("type") != "image":
                            continue
                        data = part.get("data")
                        if isinstance(data, (bytes, bytearray)) and all(existing[0] != bytes(data) for existing in images):
                            images.append((bytes(data), str(part.get("mime") or "image/png")))
            if images:
                parts: list[Any] = []
                if text:
                    parts.append({"type": "text", "text": text})
                for data, mime in images:
                    parts.append({"type": "image", "data": data, "mime": mime})
                normalized.append({"role": role, "content": parts})
            else:
                normalized.append({"role": role, "content": text})
    return normalized


def prompt_with_global_system(prompt: str) -> str:
    return f"{config.global_system_prompt}\n\n{prompt}" if config.global_system_prompt else prompt


def assistant_history_text(messages: list[dict[str, Any]]) -> str:
    return "".join(str(item.get("content") or "") for item in messages if item.get("role") == "assistant")


def assistant_history_messages(messages: list[dict[str, Any]]) -> list[str]:
    return [str(item.get("content") or "") for item in messages if item.get("role") == "assistant" and item.get("content")]


def build_image_prompt(
    prompt: str,
    size: str | None,
    quality: str = "auto",
    background: str = "auto",
) -> str:
    hints = []
    if size:
        hints.append(f"输出图片尺寸为 {size}。")
    if quality:
        hints.append(f"输出图片质量为 {quality}。")
    if background.lower() == "transparent":
        hints.append("背景必须透明并保留 alpha 通道，不要绘制白色或其他底色。")
    elif background.lower() == "opaque":
        hints.append("背景必须是不透明的。")
    return f"{prompt.strip()}\n\n{''.join(hints)}" if hints else prompt


def encoding_for_model(model: str):
    try:
        return tiktoken.encoding_for_model(model)
    except KeyError:
        try:
            return tiktoken.get_encoding("o200k_base")
        except KeyError:
            return tiktoken.get_encoding("cl100k_base")


def count_message_image_tokens(messages: list[dict[str, Any]], model: str) -> int:
    return sum(count_image_content_tokens(message.get("content"), model) for message in messages)


def count_message_text_tokens(messages: list[dict[str, Any]], model: str) -> int:
    encoding = encoding_for_model(model)
    total = 0
    for message in messages:
        total += 3
        for key, value in message.items():
            if key == "content" and isinstance(value, list):
                total += len(encoding.encode(message_text(value)))
            elif isinstance(value, str):
                total += len(encoding.encode(value))
            else:
                continue
            if key == "name":
                total += 1
    return total + 3


def count_message_tokens(messages: list[dict[str, Any]], model: str) -> int:
    return count_message_text_tokens(messages, model) + count_message_image_tokens(messages, model)


def count_text_tokens(text: str, model: str) -> int:
    return len(encoding_for_model(model).encode(text))


def format_image_result(
    items: list[dict[str, Any]],
    prompt: str,
    response_format: str,
    base_url: str | None = None,
    created: int | None = None,
    message: str = "",
    output_format: str = "png",
    frame_count: int | None = None,
    frame_duration_ms: int | None = None,
) -> dict[str, Any]:
    data: list[dict[str, Any]] = []
    for item in items:
        b64_json = str(item.get("b64_json") or "").strip()
        if not b64_json:
            continue
        image_bytes = base64.b64decode(b64_json)
        image_bytes = convert_image_output_format(
            image_bytes, output_format, frame_count=frame_count, frame_duration_ms=frame_duration_ms,
        )
        b64_json = base64.b64encode(image_bytes).decode("ascii")
        revised_prompt = str(item.get("revised_prompt") or prompt).strip() or prompt
        if response_format == "b64_json":
            data.append({
                "b64_json": b64_json,
                "url": save_image_bytes(image_bytes, base_url),
                "revised_prompt": revised_prompt,
            })
        else:
            data.append({
                "url": save_image_bytes(image_bytes, base_url),
                "revised_prompt": revised_prompt,
            })
    result: dict[str, Any] = {"created": created or int(time.time()), "data": data}
    if message and not data:
        result["message"] = message
    return result


def _gif_frame_parts(image_data: bytes) -> tuple[bytes, list[tuple[bytes, bytes]], bytes]:
    """Split a GIF into its shared header and frame blocks without decoding pixels."""
    if len(image_data) < 14 or image_data[:3] != b"GIF":
        raise ValueError("invalid GIF data")
    packed = image_data[10]
    cursor = 13
    if packed & 0x80:
        cursor += 3 * (1 << ((packed & 0x07) + 1))
    prefix = bytearray(image_data[:cursor])
    pending = bytearray()
    frames: list[tuple[bytes, bytes]] = []
    while cursor < len(image_data):
        marker = image_data[cursor]
        if marker == 0x21:  # Extension block.
            start = cursor
            if cursor + 2 >= len(image_data):
                raise ValueError("truncated GIF extension")
            label = image_data[cursor + 1]
            cursor += 2
            while cursor < len(image_data):
                block_size = image_data[cursor]
                cursor += 1
                if block_size == 0:
                    break
                cursor += block_size
            else:
                raise ValueError("truncated GIF extension")
            extension = image_data[start:cursor]
            if label == 0xF9 or frames:
                pending.extend(extension)
            else:
                prefix.extend(extension)
        elif marker == 0x2C:  # Image descriptor and LZW data sub-blocks.
            start = cursor
            if cursor + 10 > len(image_data):
                raise ValueError("truncated GIF image descriptor")
            descriptor_packed = image_data[cursor + 9]
            cursor += 10
            if descriptor_packed & 0x80:
                cursor += 3 * (1 << ((descriptor_packed & 0x07) + 1))
            cursor += 1  # LZW minimum code size.
            while cursor < len(image_data):
                block_size = image_data[cursor]
                cursor += 1
                if block_size == 0:
                    break
                cursor += block_size
            else:
                raise ValueError("truncated GIF image data")
            frames.append((bytes(pending), image_data[start:cursor]))
            pending.clear()
        elif marker == 0x3B:  # Trailer.
            return bytes(prefix), frames, image_data[cursor:]
        else:
            raise ValueError("invalid GIF block")
        if cursor > len(image_data):
            raise ValueError("truncated GIF block")
    raise ValueError("GIF trailer is missing")


def _set_gif_frame_duration(frame_extensions: bytes, duration_ms: int | None) -> bytes:
    if duration_ms is None:
        return frame_extensions
    delay = max(1, min(65535, round(duration_ms / 10)))
    output = bytearray(frame_extensions)
    cursor = 0
    while cursor < len(output) and output[cursor] == 0x21:
        if cursor + 2 >= len(output):
            break
        label = output[cursor + 1]
        cursor += 2
        if label == 0xF9:
            if cursor + 5 >= len(output) or output[cursor] != 4:
                raise ValueError("invalid GIF graphic control extension")
            output[cursor + 2] = delay & 0xFF
            output[cursor + 3] = (delay >> 8) & 0xFF
            return bytes(output)
        while cursor < len(output):
            block_size = output[cursor]
            cursor += 1
            if block_size == 0:
                break
            cursor += block_size
    gce = bytes((0x21, 0xF9, 0x04, 0x00, delay & 0xFF, (delay >> 8) & 0xFF, 0x00, 0x00))
    return gce + frame_extensions


def _apply_gif_frame_options(
    image_data: bytes,
    frame_count: int,
    frame_duration_ms: int | None,
) -> bytes:
    prefix, frames, trailer = _gif_frame_parts(image_data)
    if not frames:
        raise ValueError("GIF has no image frames")
    if len(frames) > frame_count:
        frames = frames[:frame_count]
    while len(frames) < frame_count:
        frames.append(frames[-1])
    encoded_frames = []
    for extensions, frame in frames:
        encoded_frames.append(_set_gif_frame_duration(extensions, frame_duration_ms) + frame)
    return prefix + b"".join(encoded_frames) + (trailer or b"\x3b")


def _convert_to_gif_with_frame_options(
    image_data: bytes,
    frame_count: int | None,
    frame_duration_ms: int | None,
) -> bytes:
    with Image.open(BytesIO(image_data)) as source:
        source_count = max(1, int(getattr(source, "n_frames", 1)))
        loop = source.info.get("loop", 0)
        if frame_count is None:
            frame_indices = list(range(source_count))
        elif frame_count >= source_count:
            frame_indices = [index % source_count for index in range(frame_count)]
        elif frame_count == 1:
            frame_indices = [0]
        else:
            frame_indices = [round(index * (source_count - 1) / (frame_count - 1)) for index in range(frame_count)]

        decoded_pixels = source.width * source.height * len(set(frame_indices))
        if decoded_pixels > MAX_GIF_DECODED_PIXELS:
            raise ImageGenerationError(
                "Requested GIF frame set exceeds the supported decoded image size.",
                status_code=400,
                code="gif_frame_limit_exceeded",
            )

        source_frames: dict[int, Image.Image] = {}
        source_durations: dict[int, int] = {}
        for index in set(frame_indices):
            source.seek(index)
            source_frames[index] = source.convert("RGBA")
            source_durations[index] = int(source.info.get("duration") or 100)
        frames = [source_frames[index] for index in frame_indices]

        if frame_duration_ms is not None:
            durations = [frame_duration_ms] * len(frames)
        elif frame_count is not None:
            durations = [100] * len(frames)
        else:
            durations = [source_durations[index] for index in frame_indices]

    output = BytesIO()
    if len(frames) > 1:
        frames[0].save(
            output,
            format="GIF",
            save_all=True,
            append_images=frames[1:],
            duration=durations,
            loop=loop,
            disposal=2,
        )
    else:
        frames[0].save(output, format="GIF", duration=durations[0], loop=loop)
    result = output.getvalue()
    expected_frames = frame_count if frame_count is not None else len(frames)
    # Pillow coalesces adjacent identical frames. Restore the requested frame
    # count by repeating the final encoded image block without altering pixels.
    result = _apply_gif_frame_options(
        result,
        expected_frames,
        frame_duration_ms or (100 if frame_count is not None else None),
    )
    if len(result) > MAX_GIF_OUTPUT_BYTES:
        raise ImageGenerationError(
            "Requested GIF exceeds the supported output size.",
            status_code=400,
            code="gif_output_too_large",
        )
    return result


def convert_image_output_format(
    image_data: bytes,
    output_format: str,
    *,
    frame_count: int | None = None,
    frame_duration_ms: int | None = None,
) -> bytes:
    """Encode an upstream image using the requested output format."""
    formats = {"png": "PNG", "jpeg": "JPEG", "webp": "WEBP", "gif": "GIF"}
    target_format = formats.get(str(output_format or "png").strip().lower())
    if (frame_count is not None or frame_duration_ms is not None) and target_format != "GIF":
        raise ValueError("frame_count and frame_duration_ms require output_format='gif'")
    if frame_count is not None and not 1 <= frame_count <= 30:
        raise ValueError("frame_count must be between 1 and 30")
    if frame_duration_ms is not None and (not 10 <= frame_duration_ms <= 60000 or frame_duration_ms % 10):
        raise ValueError("frame_duration_ms must be a multiple of 10 between 10 and 60000")
    if not target_format:
        return image_data
    if target_format == "GIF" and (frame_count is not None or frame_duration_ms is not None):
        return _convert_to_gif_with_frame_options(image_data, frame_count, frame_duration_ms)
    with Image.open(BytesIO(image_data)) as source:
        if target_format == "GIF" and getattr(source, "n_frames", 1) > 1:
            frames = []
            durations = []
            for frame_index in range(source.n_frames):
                source.seek(frame_index)
                frames.append(source.convert("RGBA"))
                durations.append(source.info.get("duration", 100))
            output = BytesIO()
            frames[0].save(
                output,
                format="GIF",
                save_all=True,
                append_images=frames[1:],
                duration=durations,
                loop=source.info.get("loop", 0),
                disposal=2,
            )
            return output.getvalue()
        image = source.copy()
    if target_format == "JPEG" and image.mode in {"RGBA", "LA"}:
        rgba = image.convert("RGBA")
        flattened = Image.new("RGB", rgba.size, (255, 255, 255))
        flattened.paste(rgba, mask=rgba.getchannel("A"))
        image = flattened
    elif target_format == "JPEG" and image.mode != "RGB":
        image = image.convert("RGB")
    output = BytesIO()
    image.save(output, format=target_format)
    return output.getvalue()


@dataclass
class ConversationRequest:
    model: str = "auto"
    prompt: str = ""
    messages: list[dict[str, Any]] | None = None
    thinking_effort: str = ""
    images: list[str] | None = None
    n: int = 1
    size: str | None = None
    quality: str = "auto"
    response_format: str = "b64_json"
    background: str = "auto"
    output_format: str = "png"
    frame_count: int | None = None
    frame_duration_ms: int | None = None
    base_url: str | None = None
    message_as_error: bool = False
    progress_callback: Any = None  # Callable[[str], None] | None


@lru_cache(maxsize=16)
def _transparent_image_canvas(width: int, height: int) -> str:
    output = BytesIO()
    Image.new("RGBA", (width, height), (0, 0, 0, 0)).save(output, format="PNG")
    return base64.b64encode(output.getvalue()).decode("ascii")


def _empty_image_canvas(request: ConversationRequest) -> str:
    width, height = parse_image_size(request.size, default=(0, 0))
    if not width or not height:
        dimensions = re.search(r"(?<!\d)(\d{2,5})\s*[xX×]\s*(\d{2,5})(?!\d)", request.prompt)
        width, height = (map(int, dimensions.groups()) if dimensions else (1024, 1024))
    scale = 1024 / max(width, height)
    # Only initialize the renderer; bound memory even for extreme requested sizes.
    return _transparent_image_canvas(max(64, round(width * scale)), max(64, round(height * scale)))


class _NativeImageNoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        # Never forward the upstream channel key to another host.
        return None


_NATIVE_IMAGE_API_OPENER = urllib.request.build_opener(
    _NativeImageNoRedirect(), urllib.request.ProxyHandler({}),
)
_NATIVE_IMAGE_DOWNLOAD_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
_NATIVE_IMAGE_RATIOS = ("1:1", "2:3", "3:2", "3:4", "4:3", "4:5", "5:4", "9:16", "16:9", "1:2", "2:1", "1:3", "3:1", "21:9", "9:21")
_NATIVE_IMAGE_ONE_K_SIZES = {
    "1024x1024", "1536x1024", "1024x1536", "1024x768", "768x1024",
    "1280x1024", "1024x1280", "1536x864", "864x1536", "2048x1024", "1024x2048",
}


def _native_image_model(model: str) -> str:
    """Return the async upstream alias for supported public image models."""
    _, base_model = split_image_model(model)
    # The special-1k group uses the account-backed synchronous path. Native
    # async generation is opt-in so it cannot silently add queue latency.
    native_models = {
        value.strip().lower()
        for value in str(os.getenv("CHATGPT2API_IMAGE_NATIVE_MODELS", "")).split(",")
        if value.strip()
    }
    if base_model.lower() not in native_models:
        return ""
    if base_model == "gpt-image-2":
        preferred = str(os.getenv(
            "CHATGPT2API_IMAGE_NATIVE_GPT_IMAGE_2_ALIAS",
            "gpt-image-2.5-flare-async",
        )).strip().lower()
        if preferred in {"gpt-image-2.5-flare-async", "gpt-image-2.5-sunburst-async"}:
            return preferred
        return "gpt-image-2.5-flare-async"
    if base_model in {"gpt-image-2.5-flare", "gpt-image-2.5-flare-async"}:
        return "gpt-image-2.5-flare-async"
    if base_model in {"gpt-image-2.5-sunburst", "gpt-image-2.5-sunburst-async"}:
        return "gpt-image-2.5-sunburst-async"
    return ""


def _native_reference_images(images: list[str]) -> list[str]:
    normalized: list[str] = []
    for image in images:
        value = str(image or "").strip()
        if not value:
            continue
        if value.startswith(("data:image/", "http://", "https://")):
            normalized.append(value)
        else:
            normalized.append("data:image/png;base64," + value)
    return normalized


def _native_image_parameters(request: ConversationRequest) -> tuple[str, str, str]:
    raw_size = str(request.size or "auto").strip().lower()
    inferred_resolution = ""
    if raw_size in {"1k", "2k", "4k"}:
        ratio = "1:1"
        inferred_resolution = raw_size
    elif raw_size in {"", "auto"}:
        ratio = "1:1"
    else:
        ratio_match = re.fullmatch(r"([0-9]+):([0-9]+)", raw_size)
        if ratio_match:
            ratio = f"{int(ratio_match.group(1))}:{int(ratio_match.group(2))}"
            if ratio not in _NATIVE_IMAGE_RATIOS:
                raise ImageGenerationError("Invalid image ratio", status_code=400, code="invalid_size")
            inferred_resolution = "2k"
        else:
            match = re.fullmatch(r"([0-9]+)x([0-9]+)", raw_size)
            if not match:
                raise ImageGenerationError("Invalid image size", status_code=400, code="invalid_size")
            width, height = map(int, match.groups())
            if not 1 <= width <= 8192 or not 1 <= height <= 8192:
                raise ImageGenerationError("Invalid image dimensions", status_code=400, code="invalid_size")
            inferred_resolution = "1k" if raw_size in _NATIVE_IMAGE_ONE_K_SIZES or max(width, height) <= 1536 else "2k"
            if max(width, height) > 3072:
                inferred_resolution = "4k"
            divisor = math.gcd(width, height)
            ratio = f"{width // divisor}:{height // divisor}"
            if ratio not in _NATIVE_IMAGE_RATIOS:
                requested_ratio = width / height
                closest = min(
                    _NATIVE_IMAGE_RATIOS,
                    key=lambda value: abs(int(value.split(":")[0]) / int(value.split(":")[1]) - requested_ratio),
                )
                closest_ratio = int(closest.split(":")[0]) / int(closest.split(":")[1])
                if abs(closest_ratio - requested_ratio) / closest_ratio <= 0.025:
                    ratio = closest
    resolution = inferred_resolution or "2k"
    quality = str(request.quality or "auto").strip().lower()
    if quality in {"auto", "standard"}:
        quality = "medium"
    elif quality == "hd":
        quality = "high"
    if quality not in {"low", "medium", "high", "xhigh", "max", "max5"}:
        raise ImageGenerationError("Unsupported image quality", status_code=400, code="invalid_quality")
    return ratio, resolution, quality


def _native_image_request(
        method: str,
        url: str,
        token: str,
        payload: dict[str, Any] | None = None,
        deadline: float | None = None,
) -> dict[str, Any]:
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8") if payload is not None else None
    request_obj = urllib.request.Request(
        url,
        data=body,
        method=method,
        headers={
            "Authorization": "Bearer " + token,
            "Content-Type": "application/json",
            "User-Agent": "Go-http-client/2.0",
        },
    )
    remaining = (deadline - time.monotonic()) if deadline is not None else 30.0
    if remaining <= 0:
        raise ImageGenerationError("Native image task timed out", status_code=504, code="image_task_timeout")
    try:
        with _NATIVE_IMAGE_API_OPENER.open(request_obj, timeout=min(30.0, remaining)) as response:
            raw = response.read(1024 * 1024 + 1)
            status = response.status
    except urllib.error.HTTPError as exc:
        raise ImageGenerationError(
            f"Native image upstream returned HTTP {exc.code}",
            status_code=502 if exc.code >= 500 else exc.code,
            code="native_image_upstream_error",
        ) from exc
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise ImageGenerationError(
            "Native image upstream connection failed",
            status_code=504 if method == "GET" else 502,
            code="native_image_upstream_unavailable",
        ) from exc
    try:
        result = json.loads(raw)
    except (TypeError, ValueError) as exc:
        raise ImageGenerationError("Native image upstream returned invalid JSON", code="native_image_upstream_error") from exc
    if status != 200 or not isinstance(result, dict):
        raise ImageGenerationError("Native image upstream returned an invalid response", code="native_image_upstream_error")
    if result.get("error") or result.get("code", 200) not in (0, 200):
        raise ImageGenerationError("Native image upstream rejected the request", code="native_image_upstream_error")
    return result


def _generate_via_native_image_api(
        request: ConversationRequest,
        index: int,
        total: int,
) -> list[ImageOutput] | None:
    """Call the native async image API directly, bypassing the local adapter hop."""
    upstream_url = str(os.getenv("CHATGPT2API_IMAGE_NATIVE_URL", "")).strip().rstrip("/")
    upstream_token = str(os.getenv("CHATGPT2API_IMAGE_NATIVE_TOKEN", "")).strip()
    upstream_model = _native_image_model(request.model)
    if not upstream_url or not upstream_token or not upstream_model:
        return None

    if request.progress_callback:
        request.progress_callback("native_image_api")
    ratio, resolution, quality = _native_image_parameters(request)
    payload: dict[str, Any] = {
        "model": upstream_model,
        "prompt": request.prompt,
        "n": 1,
        "size": ratio,
        "resolution": resolution,
        "quality": quality,
        "background": request.background,
        "output_format": request.output_format,
    }
    references = _native_reference_images(request.images or [])
    if references:
        payload["images"] = references

    task_timeout = max(30.0, float(os.getenv("CHATGPT2API_IMAGE_NATIVE_TIMEOUT_SECONDS", "270")))
    deadline = time.monotonic() + min(task_timeout, max(30.0, float(getattr(config, "image_result_timeout_secs", 600))))
    request_started_at = time.monotonic()
    result: dict[str, Any] | None = None
    for submit_attempt in range(3):
        try:
            result = _native_image_request(
                "POST",
                upstream_url + "/v1/images/generations/async",
                upstream_token,
                payload,
                deadline,
            )
            break
        except ImageGenerationError as exc:
            retryable = exc.status_code == 429 or exc.status_code >= 500
            if not retryable or submit_attempt >= 2:
                raise
            wait_seconds = min(2.0, 0.5 * (2 ** submit_attempt), max(0.0, deadline - time.monotonic()))
            logger.warning({
                "event": "image_generation_native_submit_retry",
                "attempt": submit_attempt + 1,
                "status_code": exc.status_code,
                "wait_secs": round(wait_seconds, 2),
            })
            time.sleep(wait_seconds)
    if result is None:
        raise ImageGenerationError("Native image upstream did not accept the task", code="native_image_upstream_error")
    submitted_at = time.monotonic()
    task = result.get("data")
    task_id = task.get("id") if isinstance(task, dict) else None
    if not isinstance(task_id, str) or not re.fullmatch(r"task_[A-Za-z0-9_-]{1,128}", task_id):
        raise ImageGenerationError("Native image upstream returned an invalid task", code="native_image_upstream_error")

    poll_interval = max(0.2, float(os.getenv("CHATGPT2API_IMAGE_NATIVE_POLL_INTERVAL_SECONDS", "1")))
    poll_count = 0
    poll_started_at = time.monotonic()
    images: list[dict[str, Any]] = []
    while time.monotonic() < deadline:
        # Check immediately after submission; only wait between pending states.
        if poll_count:
            time.sleep(min(poll_interval, max(0.0, deadline - time.monotonic())))
        poll_count += 1
        try:
            task_result = _native_image_request(
                "GET", upstream_url + "/v1/tasks/" + task_id, upstream_token, deadline=deadline,
            )
        except ImageGenerationError as exc:
            if exc.status_code == 429 or exc.status_code >= 500:
                continue
            raise
        task_data = task_result.get("data")
        if not isinstance(task_data, dict):
            raise ImageGenerationError("Native image upstream returned an invalid task state", code="native_image_upstream_error")
        status = str(task_data.get("status") or "").lower()
        if status in {"failed", "failure", "cancelled", "canceled", "error"}:
            raise ImageGenerationError("Native image task failed", status_code=502, code="native_image_task_failed")
        if status not in {"completed", "succeeded", "success"}:
            continue
        task_images = (task_data.get("result") or {}).get("images") if isinstance(task_data.get("result"), dict) else None
        if not isinstance(task_images, list):
            raise ImageGenerationError("Native image task returned no image", code="native_image_empty_result")
        for item in task_images:
            if not isinstance(item, dict):
                continue
            urls = item.get("url", [])
            urls = [urls] if isinstance(urls, str) else urls
            if not isinstance(urls, list):
                continue
            image_url = next((value for value in urls if isinstance(value, str) and value.startswith("https://")), "")
            if image_url:
                images.append({"url": image_url, "revised_prompt": request.prompt})
        break
    if not images:
        raise ImageGenerationError("Native image task timed out or returned no image", status_code=504, code="image_task_timeout")

    download_started_at = time.monotonic()
    if request.response_format != "b64_json":
        # The upstream URL is already the requested representation. Downloading it
        # only to write it back as another URL adds network, CPU, and disk latency.
        data = [{"url": images[0]["url"], "revised_prompt": images[0]["revised_prompt"]}]
    else:
        normalized_items: list[dict[str, Any]] = []
        for item in images[:1]:
            image_url = str(item["url"])
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise ImageGenerationError("Native image result download timed out", status_code=504, code="image_task_timeout")
            try:
                image_request = urllib.request.Request(image_url, headers={"User-Agent": "Go-http-client/2.0"})
                with _NATIVE_IMAGE_DOWNLOAD_OPENER.open(image_request, timeout=min(60.0, remaining)) as image_response:
                    b64_json = base64.b64encode(image_response.read()).decode("ascii")
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                raise ImageGenerationError("Native image result download failed", status_code=504, code="native_image_download_failed") from exc
            normalized_items.append({"b64_json": b64_json, "revised_prompt": item["revised_prompt"]})
        data = format_image_result(
            normalized_items[:1], request.prompt, request.response_format, request.base_url,
            int(time.time()), output_format=request.output_format,
            frame_count=request.frame_count, frame_duration_ms=request.frame_duration_ms,
        )["data"]
    if not data:
        raise ImageGenerationError("Native image result was empty", code="native_image_empty_result")
    logger.info({
        "event": "image_generation_native_api",
        "model": upstream_model,
        "task_id": task_id,
        "index": index,
        "response_format": request.response_format,
        "poll_count": poll_count,
        "poll_secs": round(download_started_at - poll_started_at, 3),
        "download_secs": round(time.monotonic() - download_started_at, 3),
        "submit_secs": round(submitted_at - request_started_at, 3),
        "total_secs": round(time.monotonic() - request_started_at, 3),
    })
    return [ImageOutput(kind="result", model=request.model, index=index, total=total, data=data)]


@dataclass
class ConversationState:
    text: str = ""
    raw_text: str = ""
    conversation_id: str = ""
    file_ids: list[str] = field(default_factory=list)
    sediment_ids: list[str] = field(default_factory=list)
    blocked: bool = False
    tool_invoked: bool | None = None
    turn_use_case: str = ""
    image_rate_limited: bool = False


@dataclass
class ImageOutput:
    kind: str
    model: str
    index: int
    total: int
    created: int = field(default_factory=lambda: int(time.time()))
    text: str = ""
    upstream_event_type: str = ""
    data: list[dict[str, Any]] = field(default_factory=list)
    account_email: str = ""
    conversation_id: str = ""
    generation_not_submitted: bool = False

    def to_chunk(self) -> dict[str, Any]:
        chunk: dict[str, Any] = {
            "object": "image.generation.chunk",
            "created": self.created,
            "model": self.model,
            "index": self.index,
            "total": self.total,
            "progress_text": self.text,
            "upstream_event_type": self.upstream_event_type,
            "data": [],
        }
        if self.account_email:
            chunk["_account_email"] = self.account_email
        if self.conversation_id:
            chunk["_conversation_id"] = self.conversation_id
        if self.kind == "message":
            chunk.update({
                "object": "image.generation.message",
                "message": self.text,
            })
            chunk.pop("progress_text", None)
            chunk.pop("upstream_event_type", None)
        elif self.kind == "result":
            chunk.update({
                "object": "image.generation.result",
                "data": self.data,
            })
            chunk.pop("progress_text", None)
            chunk.pop("upstream_event_type", None)
        return chunk


def assistant_message_text(message: dict[str, Any]) -> str:
    content = message.get("content") or {}
    parts = content.get("parts") or []
    if isinstance(parts, list) and parts:
        text = "".join(part for part in parts if isinstance(part, str))
        if text:
            return text
    # Fallback: content_type "code" stores text in the "text" field instead of "parts"
    text_field = str(content.get("text") or "")
    if text_field:
        return text_field
    return ""


def strip_history(text: str, history_text: str = "") -> str:
    text = str(text or "")
    history_text = str(history_text or "")
    while history_text and text.startswith(history_text):
        text = text[len(history_text):]
    return text


def sanitize_output_text(text: str) -> str:
    text = str(text or "")

    def is_internal_annotation_part(part: str) -> bool:
        value = part.strip()
        if not value:
            return True
        lower = value.lower()
        return bool(
            re.fullmatch(r"turn\d+[a-z]*\d*", lower)
            or re.fullmatch(r"turn\d+\w*", lower)
            or lower.startswith(("turn", "source", "sources"))
        )

    def readable_annotation_part(parts: list[str]) -> str:
        for part in parts:
            value = part.strip()
            if value and not is_internal_annotation_part(value):
                return value
        return ""

    def replace_annotation(match: re.Match[str]) -> str:
        payload = match.group(1)
        parts = [part.strip() for part in payload.split("\ue202")]
        kind = (parts[0] if parts else "").lower()
        data = parts[1:]
        if kind == "url":
            label = data[0] if data else ""
            url = data[1] if len(data) > 1 else ""
            if label and url.startswith(("http://", "https://")):
                return f"{label} ({url})"
            return label or url
        if kind == "cite":
            return readable_annotation_part(data)
        return readable_annotation_part(data)

    # ChatGPT web sometimes returns rich annotation markers using private-use
    # characters. API clients cannot render those. Preserve readable labels
    # from entity/link annotations, while removing internal citation pointers.
    text = re.sub(r"\ue200([^\ue201]*)\ue201", replace_annotation, text)
    text = re.sub(r"\ue200[^\ue201]*$", "", text)
    # Consume each whitespace run once. A trailing punctuation lookahead in
    # the regex retries every suffix of a long run and can hold the GIL for
    # minutes when upstream emits whitespace without punctuation.
    text = re.sub(
        r"\s+", lambda match: "" if match.end() < len(text)
        and text[match.end()] in ".,;:!?" else match.group(0), text,
    )
    return text


def assistant_raw_text(event: dict[str, Any], current_text: str = "", history_text: str = "") -> str:
    for candidate in (event, event.get("v")):
        if not isinstance(candidate, dict):
            continue
        message = candidate.get("message")
        if not isinstance(message, dict):
            continue
        role = str((message.get("author") or {}).get("role") or "").strip().lower()
        if role != "assistant":
            continue
        text = assistant_message_text(message)
        if text:
            return strip_history(text, history_text)
    return apply_text_patch(event, current_text, history_text)


def assistant_text(event: dict[str, Any], current_text: str = "", history_text: str = "") -> str:
    return sanitize_output_text(assistant_raw_text(event, current_text, history_text))


def event_assistant_text(event: dict[str, Any], history_text: str = "") -> str:
    for candidate in (event, event.get("v")):
        if not isinstance(candidate, dict):
            continue
        message = candidate.get("message")
        if isinstance(message, dict) and (message.get("author") or {}).get("role") == "assistant":
            return strip_history(assistant_message_text(message), history_text)
    return ""


def apply_text_patch(event: dict[str, Any], current_text: str = "", history_text: str = "") -> str:
    if event.get("p") == "/message/content/parts/0":
        return apply_patch_op(event, current_text, history_text)

    operations = event.get("v")
    if isinstance(operations, str) and current_text and not event.get("p") and not event.get("o"):
        return current_text + operations

    if event.get("o") == "patch" and isinstance(operations, list):
        text = current_text
        for item in operations:
            if isinstance(item, dict):
                text = apply_text_patch(item, text, history_text)
        return text

    if not isinstance(operations, list):
        return current_text

    text = current_text
    for item in operations:
        if isinstance(item, dict):
            text = apply_text_patch(item, text, history_text)
    return text


def apply_patch_op(operation: dict[str, Any], current_text: str, history_text: str = "") -> str:
    op = operation.get("o")
    value = str(operation.get("v") or "")
    if op == "append":
        return current_text + value
    if op == "replace":
        return strip_history(value, history_text)
    return current_text


def add_unique(values: list[str], candidates: list[str]) -> None:
    for candidate in candidates:
        if candidate and candidate not in values:
            values.append(candidate)


FILE_SERVICE_ID_RE = re.compile(r"file-service://([A-Za-z0-9_-]+)")
FILE_ID_RE = re.compile(r"\b(file[-_](?!service\b)[A-Za-z0-9_-]+)\b")
# 真正的图片文件 ID 格式：file_00000000 + 24位十六进制字符（共32字符）
# 用于过滤非图片文件 ID（如 file_upload_business_upsell）
REAL_IMAGE_FILE_ID_RE = re.compile(r"\bfile_00000000[a-f0-9]{24}\b")
SEDIMENT_ID_RE = re.compile(r"sediment://([A-Za-z0-9_-]+)")


def extract_conversation_ids(payload: str) -> tuple[str, list[str], list[str]]:
    conversation_match = re.search(r'"conversation_id"\s*:\s*"([^"]+)"', payload)
    conversation_id = conversation_match.group(1) if conversation_match else ""
    file_ids: list[str] = []
    # Negative lookahead excludes "file-service" (URI prefix, not a real id).
    add_unique(file_ids, FILE_SERVICE_ID_RE.findall(payload))
    # 只提取真正的图片文件 ID（file_00000000... 格式），过滤非图片文件 ID（如 file_upload_business_upsell）
    add_unique(file_ids, REAL_IMAGE_FILE_ID_RE.findall(payload))
    sediment_ids = SEDIMENT_ID_RE.findall(payload)
    return conversation_id, file_ids, sediment_ids


def is_image_tool_event(event: dict[str, Any]) -> bool:
    value = event.get("v")
    message = event.get("message") or (value.get("message") if isinstance(value, dict) else None)
    if not isinstance(message, dict):
        return False
    metadata = message.get("metadata") or {}
    author = message.get("author") or {}
    content = message.get("content") or {}
    if author.get("role") != "tool":
        return False
    if metadata.get("async_task_type") == "image_gen":
        return True
    if content.get("content_type") != "multimodal_text":
        return False
    return any(
        isinstance(part, dict) and (
                part.get("content_type") == "image_asset_pointer"
                or str(part.get("asset_pointer") or "").startswith(("file-service://", "sediment://"))
        )
        for part in content.get("parts") or []
    )


def _is_user_message_event(event: dict[str, Any]) -> bool:
    """检查事件是否来自 user 角色消息。"""
    value = event.get("v")
    message = event.get("message") or (value.get("message") if isinstance(value, dict) else None)
    if isinstance(message, dict):
        author = message.get("author") or {}
        if str(author.get("role") or "").strip().lower() == "user":
            return True
    return False


def update_conversation_state(state: ConversationState, payload: str, event: dict[str, Any] | None = None) -> None:
    conversation_id, file_ids, sediment_ids = extract_conversation_ids(payload)
    if conversation_id and not state.conversation_id:
        state.conversation_id = conversation_id
    # Accept file_id / sediment_id when any of:
    #   1) event is a complete image_gen tool message
    #   2) prior server_ste_metadata already flipped tool_invoked True (in an image_gen turn),
    #      BUT only for non-user messages — user messages contain the uploaded input image
    #      which must NOT be treated as a generated output.
    #   3) patch event whose payload references asset_pointer / file-service://,
    #      BUT only when the event is not a user message.
    is_patch_event = isinstance(event, dict) and event.get("o") == "patch"
    is_user_msg = isinstance(event, dict) and _is_user_message_event(event)
    image_context = (
        (isinstance(event, dict) and is_image_tool_event(event))
        or (state.tool_invoked is True and not is_user_msg)
        or (is_patch_event and not is_user_msg and ("asset_pointer" in payload or "file-service://" in payload))
    )
    if image_context:
        add_unique(state.file_ids, file_ids)
        add_unique(state.sediment_ids, sediment_ids)
    if not isinstance(event, dict):
        return
    value = event.get("v")
    message = event.get("message") or (value.get("message") if isinstance(value, dict) else None)
    if isinstance(message, dict) and (message.get("author") or {}).get("role") == "tool":
        if OpenAIBackendAPI.image_tool_rate_limited(message.get("content"), message.get("metadata")):
            state.image_rate_limited = True
    state.conversation_id = str(event.get("conversation_id") or state.conversation_id)
    value = event.get("v")
    if isinstance(value, dict):
        state.conversation_id = str(value.get("conversation_id") or state.conversation_id)
    if event.get("type") == "moderation":
        moderation = event.get("moderation_response")
        if isinstance(moderation, dict) and moderation.get("blocked") is True:
            state.blocked = True
    if event.get("type") == "server_ste_metadata":
        metadata = event.get("metadata")
        if isinstance(metadata, dict):
            if isinstance(metadata.get("tool_invoked"), bool):
                state.tool_invoked = metadata["tool_invoked"]
            state.turn_use_case = str(metadata.get("turn_use_case") or state.turn_use_case)


def conversation_base_event(event_type: str, state: ConversationState, **extra: Any) -> dict[str, Any]:
    return {
        "type": event_type,
        "text": state.text,
        "conversation_id": state.conversation_id,
        "file_ids": list(state.file_ids),
        "sediment_ids": list(state.sediment_ids),
        "blocked": state.blocked,
        "tool_invoked": state.tool_invoked,
        "turn_use_case": state.turn_use_case,
        "image_rate_limited": state.image_rate_limited,
        **extra,
    }


def iter_conversation_payloads(payloads: Iterator[str], history_text: str = "",
                               history_messages: list[str] | None = None) -> Iterator[dict[str, Any]]:
    state = ConversationState()
    history_messages = history_messages or []
    history_index = 0
    for payload in payloads:
        # print(f"[upstream_sse] {payload}", flush=True)
        if not payload:
            continue
        if payload == "[DONE]":
            yield conversation_base_event("conversation.done", state, done=True)
            break
        try:
            event = json.loads(payload)
        except json.JSONDecodeError:
            update_conversation_state(state, payload)
            yield conversation_base_event("conversation.raw", state, payload=payload)
            continue
        if not isinstance(event, dict):
            yield conversation_base_event("conversation.event", state, raw=event)
            continue
        update_conversation_state(state, payload, event)
        if history_index < len(history_messages) and event_assistant_text(event, history_text) == history_messages[history_index]:
            history_index += 1
            state.raw_text = ""
            state.text = ""
            continue
        next_raw_text = assistant_raw_text(event, state.raw_text, history_text)
        next_text = sanitize_output_text(next_raw_text)
        state.raw_text = next_raw_text
        if next_text != state.text:
            delta = next_text[len(state.text):] if next_text.startswith(state.text) else next_text
            state.text = next_text
            yield conversation_base_event("conversation.delta", state, raw=event, delta=delta)
            continue
        yield conversation_base_event("conversation.event", state, raw=event)


def conversation_events(
    backend: OpenAIBackendAPI,
    messages: list[dict[str, Any]] | None = None,
    model: str = "auto",
    prompt: str = "",
    images: list[str] | None = None,
    size: str | None = None,
    quality: str = "auto",
    thinking_effort: str = "",
    background: str = "auto",
    output_format: str = "png",
) -> Iterator[dict[str, Any]]:
    normalized = normalize_messages(messages or ([{"role": "user", "content": prompt}] if prompt else []))
    image_model = is_supported_image_model(model)
    history_text = "" if image_model else assistant_history_text(normalized)
    history_messages = [] if image_model else assistant_history_messages(normalized)
    final_prompt = prompt_with_global_system(
        build_image_prompt(prompt, size, quality, background)
    ) if image_model else prompt
    if image_model:
        final_prompt = (
            "Use the image-generation tool to create exactly one image for the user's request. "
            "Return the generated image itself, not a text description. Follow the complete brief below.\n\n"
            + final_prompt
        )
    canvas = getattr(backend, "image_empty_result_canvas", None)
    if image_model and not images and isinstance(canvas, str) and canvas:
        images = [canvas]
        final_prompt = (
            "The attached image is a fully transparent empty canvas, used only to initialize image rendering. "
            "Create entirely new artwork from the complete brief below. Preserve none of the blank canvas contents. "
            "Follow the brief's target aspect ratio and requested background properties.\n\n" + final_prompt
        )
    elif image_model and getattr(backend, "image_retry_prompt_hint", False) is True:
        final_prompt = (
            "Generate the requested artwork as an image now using the image-generation tool. "
            "Return the image itself. Follow the complete artwork brief below.\n\n" + final_prompt
        )
    payloads = backend.stream_conversation(
        messages=normalized,
        model=model,
        prompt=final_prompt,
        images=images if image_model else None,
        system_hints=["picture_v2"] if image_model else None,
        thinking_effort=thinking_effort if not image_model else "",
    )
    yield from iter_conversation_payloads(payloads, history_text, history_messages)


def text_backend() -> OpenAIBackendAPI:
    return OpenAIBackendAPI(access_token=account_service.get_text_access_token())


def stream_text_deltas(backend: OpenAIBackendAPI, request: ConversationRequest) -> Iterator[str]:
    attempted_tokens: set[str] = set()
    token = getattr(backend, "access_token", "")
    emitted = False
    while True:
        if token and token in attempted_tokens:
            raise RuntimeError("no available text account")
        if token:
            attempted_tokens.add(token)
        active_backend = None
        try:
            active_backend = OpenAIBackendAPI(access_token=token)
            for event in conversation_events(
                active_backend,
                messages=request.messages,
                model=request.model,
                prompt=request.prompt,
                thinking_effort=request.thinking_effort,
            ):
                if event.get("type") != "conversation.delta":
                    continue
                delta = str(event.get("delta") or "")
                if delta:
                    emitted = True
                    yield delta
            account_service.mark_text_used(token)
            return
        except Exception as exc:
            error_message = str(exc)
            if token and not emitted and is_token_invalid_error(error_message):
                refreshed_token = account_service.refresh_access_token(token, force=True, event="text_stream")
                if refreshed_token and refreshed_token != token and refreshed_token not in attempted_tokens:
                    token = refreshed_token
                else:
                    account_service.remove_invalid_token(token, "text_stream")
                    token = account_service.get_text_access_token(attempted_tokens)
                if token:
                    continue
            raise
        finally:
            if active_backend is not None:
                active_backend.close()


def collect_text(backend: OpenAIBackendAPI, request: ConversationRequest) -> str:
    return "".join(stream_text_deltas(backend, request))


def _get_detailed_error_from_tasks(
    backend: OpenAIBackendAPI,
    conversation_id: str,
    timeout_secs: float = 10.0,
    wait_secs: float = 2.0,
) -> str:
    """从 /backend-api/tasks/ 接口获取结构化错误信息。

    当 SSE 流检测到 moderation 拦截时，轮询 tasks 接口获取详细错误文本。
    使用结构化字段（metadata.is_error, author.role, content.content_type）判断，
    而非依赖易变的文本匹配。

    参数：
    - `backend`：OpenAIBackendAPI 实例。
    - `conversation_id`：会话 ID。
    - `timeout_secs`：请求超时秒数。
    - `wait_secs`：等待任务创建的秒数。设为 0 可跳过等待。

    返回：
    - 详细错误信息文本，如果未找到则返回空字符串。
    """
    import time as _time
    try:
        if wait_secs > 0:
            _time.sleep(wait_secs)
        tasks = backend._query_backend_tasks(conversation_id=conversation_id, timeout_secs=timeout_secs)
        if not tasks:
            return ""

        for task in tasks:
            is_error, error_msg, metadata = backend.check_task_error(task)
            if is_error and error_msg:
                logger.info({
                    "event": "image_task_structured_error",
                    "conversation_id": conversation_id,
                    "error_msg": error_msg,
                    "metadata": metadata,
                })
                return error_msg
        return ""
    except Exception as exc:
        logger.warning({
            "event": "image_task_error_query_failed",
            "conversation_id": conversation_id,
            "error": str(exc),
        })
        return ""


def _remove_image_conversation_later(backend: OpenAIBackendAPI, conversation_id: str) -> None:
    if not config.image_remove_conversation_after_result or not conversation_id:
        return

    def _run() -> None:
        try:
            backend.delete_conversation(conversation_id)
            logger.info({"event": "image_conversation_removed", "conversation_id": conversation_id})
        except Exception as exc:
            logger.warning({
                "event": "image_conversation_remove_failed",
                "conversation_id": conversation_id,
                "error": str(exc),
            })

    threading.Thread(target=_run, name=f"remove-image-conversation-{conversation_id}", daemon=True).start()


class ImageResultBudget:
    def __init__(self, seconds: float):
        self.deadline = time.monotonic() + seconds

    def remaining(self, maximum: float | None = None) -> float:
        seconds = self.deadline - time.monotonic()
        if seconds <= 0:
            raise ImagePollTimeoutError("Image result retrieval exceeded its shared time budget.")
        return seconds if maximum is None else min(seconds, maximum)

    def sleep(self, seconds: float) -> None:
        time.sleep(self.remaining(seconds))
        self.remaining()


def stream_image_outputs(
        backend: OpenAIBackendAPI,
        request: ConversationRequest,
        index: int = 1,
        total: int = 1,
) -> Iterator[ImageOutput]:
    # Streaming and subsequent result polls share one budget for this task.
    budget = getattr(backend, "image_request_budget", None)
    if not isinstance(budget, ImageResultBudget):
        budget = ImageResultBudget(config.image_result_timeout_secs)
    last: dict[str, Any] = {}
    stream_interrupted = False
    image_generation_observed = False
    try:
        for event in conversation_events(
                backend,
                prompt=request.prompt,
                model=request.model,
                images=request.images or [],
                size=request.size,
                quality=request.quality,
                background=request.background,
                output_format=request.output_format,
        ):
            budget.remaining()
            last = event
            raw = event.get("raw")
            image_generation_observed = image_generation_observed or bool(
                event.get("file_ids") or event.get("sediment_ids")
                or event.get("turn_use_case") == "image gen"
                or (isinstance(raw, dict) and is_image_tool_event(raw))
            )
            if (event.get("image_rate_limited") and not event.get("file_ids")
                    and not event.get("sediment_ids")):
                raise ImageGenerationDelayedError("当前账号已达到图片生成请求上限")
            if event.get("type") == "conversation.delta":
                yield ImageOutput(
                    kind="progress",
                    model=request.model,
                    index=index,
                    total=total,
                    text=str(event.get("delta") or ""),
                    upstream_event_type="conversation.delta",
                )
                continue
            if event.get("type") == "conversation.event":
                raw = event.get("raw")
                raw_type = str(raw.get("type") or "") if isinstance(raw, dict) else ""
                yield ImageOutput(
                    kind="progress",
                    model=request.model,
                    index=index,
                    total=total,
                    upstream_event_type=raw_type,
                )
    except Exception as exc:
        transport_error = is_tls_connection_error(str(exc)) or is_connection_timeout_error(str(exc))
        submitted = last.get("tool_invoked") or last.get("file_ids") or last.get("sediment_ids")
        if not transport_error or not last.get("conversation_id") or not submitted:
            raise
        # The tool has started: retrieve its result without submitting another generation.
        stream_interrupted = True
        logger.warning({"event": "image_stream_recover_same_task", "conversation_id": last["conversation_id"],
                        "error_type": type(exc).__name__})

    conversation_id = str(last.get("conversation_id") or "")
    file_ids = [str(item) for item in last.get("file_ids") or []]
    sediment_ids = [str(item) for item in last.get("sediment_ids") or []]
    message = str(last.get("text") or "").strip()
    logger.info({
        "event": "image_stream_resolve_start",
        "conversation_id": conversation_id,
        "file_ids": file_ids,
        "sediment_ids": sediment_ids,
        "tool_invoked": last.get("tool_invoked"),
        "turn_use_case": last.get("turn_use_case"),
    })
    if request.progress_callback:
        request.progress_callback("image_stream_resolve_start")
    if not file_ids and not sediment_ids and last.get("image_rate_limited"):
        raise ImageGenerationDelayedError("当前账号已达到图片生成请求上限")
    if message and not file_ids and not sediment_ids and last.get("blocked"):
        # 尝试从 /backend-api/tasks/ 获取详细错误信息
        detailed_error = _get_detailed_error_from_tasks(backend, conversation_id)
        error_text = detailed_error or message or "Image generation was rejected by upstream policy."
        yield ImageOutput(kind="message", model=request.model, index=index, total=total, text=error_text, conversation_id=conversation_id)
        return
    if (
        last.get("tool_invoked") is True
        and last.get("turn_use_case") == "data analysis"
        and last.get("done") is True
        and not stream_interrupted
        and not image_generation_observed
        and not request.images
        and isinstance(getattr(backend, "image_empty_result_canvas", None), str)
        and bool(backend.image_empty_result_canvas)
        and message
        and not _is_content_policy_error(message)
        and not file_ids
        and not sediment_ids
    ):
        # Only a completed analysis-only turn on our synthetic canvas is safe
        # to retry. Unknown tool metadata or any earlier image task is not.
        logger.info({
            "event": "image_resolve_skip_non_image_tool",
            "egress_sequence": EGRESS_SEQUENCE.get(),
            "conversation_id": conversation_id,
            "turn_use_case": last.get("turn_use_case"),
            "has_input_images": bool(request.images),
            "has_text": bool(message),
        })
        raise ImageGenerationError(
            "Upstream returned a text response instead of generating an image.",
            status_code=502,
            code="no_image_generated",
            conversation_id=conversation_id,
            generation_not_submitted=True,
        )
    if (
        last.get("tool_invoked") is False
        and last.get("turn_use_case") != "image gen"
        and not file_ids
        and not sediment_ids
    ):
        logger.info({
            "event": "image_resolve_skip_explicit_no_tool",
            "conversation_id": conversation_id,
            "turn_use_case": last.get("turn_use_case"),
            "has_input_images": bool(request.images),
            "has_text": bool(message),
        })
        if message:
            yield ImageOutput(kind="message", model=request.model, index=index, total=total,
                              text=message, conversation_id=conversation_id)
            return
        raise ImageGenerationError(
            "Upstream did not invoke image generation for this request.",
            status_code=502,
            code="no_image_generated",
            conversation_id=conversation_id,
            generation_not_submitted=True,
        )
    should_poll_for_image = bool(request.images) or last.get("turn_use_case") == "image gen"
    if message and not file_ids and not sediment_ids and not should_poll_for_image:
        yield ImageOutput(kind="message", model=request.model, index=index, total=total, text=message, conversation_id=conversation_id)
        return

    # 检测模型是否返回了文本描述（含 referenced_image_ids）而非实际生成图片
    # 这说明模型已发起图片生成工具调用，但 SSE 在工具完成前断开，
    # 图片可能正在异步生成中。需要使用更积极的轮询策略来获取结果。
    is_text_reply = bool(message and is_model_text_reply_instead_of_image(message))
    if is_text_reply:
        logger.info({
            "event": "image_detected_text_reply_with_ids",
            "conversation_id": conversation_id,
            "message_preview": message[:200],
        })

    # 当检测到文本回复但 conversation_id 丢失时，尝试从最近对话列表中恢复
    # SSE 流太短时（模型返回文本而非触发图片工具），conversation_id 可能未被捕获，
    # 但图片已在上游异步生成。通过列出最近对话来恢复 conversation_id。
    if is_text_reply and not conversation_id:
        try:
            import time as _time
            recovered_id = backend.find_conversation_by_prompt(
                request.prompt, _time.time(), timeout_secs=5.0,
            )
            if recovered_id:
                conversation_id = recovered_id
                logger.info({
                    "event": "image_conversation_id_recovered",
                    "conversation_id": conversation_id,
                    "message_preview": message[:200],
                })
        except Exception as exc:
            logger.warning({
                "event": "image_conversation_id_recovery_failed",
                "error": repr(exc)[:300],
            })

    # 在轮询图片之前，先检查 /backend-api/tasks/ 是否有 moderation 拦截
    # 这样可以避免不必要的长时间轮询超时
    # 注意：当 should_poll_for_image 为 True 或检测到文本回复时，
    # 即使 tasks 报告了"错误"，也不能直接返回——因为上游可能将工具调用的 JSON 参数
    # （如 {"size":"1792x1024","n":1}）标记为 is_error，而实际上图片正在异步生成中。
    # 此时应继续轮询图片。
    detailed_error = ""
    if not file_ids and not sediment_ids and conversation_id and not stream_interrupted:
        detailed_error = _get_detailed_error_from_tasks(backend, conversation_id, timeout_secs=5.0, wait_secs=1.0)
        if detailed_error and not should_poll_for_image and not is_text_reply:
            logger.info({
                "event": "image_task_error_before_poll",
                "conversation_id": conversation_id,
                "error": detailed_error,
            })
            yield ImageOutput(kind="message", model=request.model, index=index, total=total, text=detailed_error, conversation_id=conversation_id)
            return
        if detailed_error and (should_poll_for_image or is_text_reply):
            logger.info({
                "event": "image_task_error_skipped_for_poll",
                "conversation_id": conversation_id,
                "error": detailed_error,
            })

    # 当检测到文本回复（含 referenced_image_ids）时，使用更长的超时来轮询图片结果。
    # 因为上游可能将图片生成作为异步任务执行，SSE 流在工具完成前就断开了，
    # 导致对话文档中尚未写入图片工具的响应记录。
    poll_timeout = config.image_poll_timeout_secs
    if is_text_reply and conversation_id:
        # 文本回复场景下图片可能仍在异步生成，使用更长超时（默认 120s → 额外 180s = 300s）
        poll_timeout = max(poll_timeout, 300)
        logger.info({
            "event": "image_text_reply_extended_poll",
            "conversation_id": conversation_id,
            "poll_timeout_secs": poll_timeout,
        })

    poll_timeout = budget.remaining(poll_timeout)

    try:
        image_urls = backend.resolve_conversation_image_urls(
            conversation_id, file_ids, sediment_ids, poll_timeout_secs=poll_timeout,
            detect_missing_edit_image=not request.images,
        )
    except (
        ImageGenerationDelayedError,
        ImageEmptyResponseError,
        ImageSourceRequiredError,
        ImageUpstreamToolError,
        ImageNoImageFinalReplyError,
    ):
        raise
    except (ImageContentPolicyError, ImagePollTimeoutError) as exc:
        # 当检测到文本回复时，task error 不应直接判定为内容策略违规，
        # 因为图片可能仍在后台异步生成中
        if is_text_reply and isinstance(exc, ImageContentPolicyError):
            logger.warning({
                "event": "image_text_reply_task_error_ignored",
                "conversation_id": conversation_id,
                "error": str(exc),
            })
            image_urls = []
        else:
            raise
    except Exception as exc:
        # 当检测到文本回复时，首次轮询的临时网络错误不应直接中断，
        # 因为图片可能仍在后台异步生成中，后续 retry poll 会继续尝试。
        if is_text_reply and conversation_id:
            logger.warning({
                "event": "image_text_reply_first_poll_error_ignored",
                "conversation_id": conversation_id,
                "error": repr(exc)[:300],
            })
            image_urls = []
        else:
            raise

    if image_urls:
        if request.progress_callback:
            request.progress_callback("receiving_image")
        image_items = [
            {"b64_json": base64.b64encode(image_data).decode("ascii")}
            for image_data in backend.download_image_bytes(image_urls)
        ]
        if request.progress_callback:
            request.progress_callback("saving_image")
        backend._record_image_phase("saving_image")
        data = format_image_result(
            image_items[:1],
            request.prompt,
            request.response_format,
            request.base_url,
            int(time.time()),
            output_format=request.output_format,
            frame_count=request.frame_count,
            frame_duration_ms=request.frame_duration_ms,
        )["data"]
        if data:
            _remove_image_conversation_later(backend, conversation_id)
            yield ImageOutput(kind="result", model=request.model, index=index, total=total, data=data, conversation_id=conversation_id)
        return

    if message:
        # 检测模型是否返回了文本描述（含 referenced_image_ids）而非实际生成图片
        # 这说明模型已发起图片生成工具调用，但 SSE 在工具完成前断开。
        # 此时应再尝试轮询图片结果，而不是直接把文本当作最终输出。
        # 当 is_text_reply 但 conversation_id 丢失时，尝试从最近对话列表恢复
        if is_text_reply and not conversation_id:
            try:
                import time as _time
                recovered_id = backend.find_conversation_by_prompt(
                    request.prompt, _time.time(), timeout_secs=5.0,
                )
                if recovered_id:
                    conversation_id = recovered_id
                    logger.info({
                        "event": "image_text_reply_conversation_id_recovered",
                        "conversation_id": conversation_id,
                        "message_preview": message[:200],
                    })
            except Exception as exc:
                logger.warning({
                    "event": "image_text_reply_conversation_id_recovery_failed",
                    "error": repr(exc)[:300],
                })
        if is_text_reply and conversation_id:
            logger.info({
                "event": "image_model_text_reply_retry_poll",
                "conversation_id": conversation_id,
                "message_preview": message[:200],
            })
            # 文本回复场景下，图片可能需要 4-5 分钟才能异步生成完成。
            # 使用 300s 超时并允许多次重试，避免因临时网络问题提前退出。
            retry_poll_timeout = max(config.image_poll_timeout_secs, 300)
            MAX_POLL_RETRIES = 3
            for poll_attempt in range(1, MAX_POLL_RETRIES + 1):
                try:
                    polled_file_ids, polled_sediment_ids = backend._poll_image_results(
                        conversation_id,
                        budget.remaining(retry_poll_timeout),
                        file_ids,
                        sediment_ids,
                        detect_missing_edit_image=not request.images,
                    )
                    file_ids.extend(item for item in polled_file_ids if item and item not in file_ids)
                    sediment_ids.extend(item for item in polled_sediment_ids if item and item not in sediment_ids)
                    break  # 轮询成功，退出重试循环
                except (
                    ImageEmptyResponseError,
                    ImageSourceRequiredError,
                    ImageUpstreamToolError,
                    ImageNoImageFinalReplyError,
                ):
                    raise
                except Exception as exc:
                    error_str = str(exc)
                    is_transient = (
                        isinstance(exc, ImagePollTimeoutError)
                        or is_tls_connection_error(error_str)
                        or "upstream" in error_str.lower()
                        or "connection" in error_str.lower()
                        or "timeout" in error_str.lower()
                    )
                    logger.warning({
                        "event": "image_model_text_reply_poll_failed",
                        "conversation_id": conversation_id,
                        "poll_attempt": poll_attempt,
                        "error": repr(exc)[:300],
                        "is_transient": is_transient,
                    })
                    # 如果还有重试次数且不是超时/内容违规错误，继续重试
                    if poll_attempt < MAX_POLL_RETRIES and not isinstance(exc, (ImagePollTimeoutError, ImageContentPolicyError)):
                        # 递增退避：30s, 60s, 90s
                        backoff = 30.0 * poll_attempt
                        logger.info({
                            "event": "image_model_text_reply_poll_retry",
                            "conversation_id": conversation_id,
                            "poll_attempt": poll_attempt,
                            "backoff_secs": backoff,
                        })
                        budget.sleep(backoff)
                        continue
                    # 超时错误或重试次数用尽，停止重试
                    break

            if file_ids or sediment_ids:
                image_urls = backend.resolve_conversation_image_urls(
                    conversation_id, file_ids, sediment_ids, poll=False,
                )
                if image_urls:
                    if request.progress_callback:
                        request.progress_callback("receiving_image")
                    image_items = [
                        {"b64_json": base64.b64encode(image_data).decode("ascii")}
                        for image_data in backend.download_image_bytes(image_urls)
                    ]
                    data = format_image_result(
                        image_items[:1],
                        request.prompt,
                        request.response_format,
                        request.base_url,
                        int(time.time()),
                        output_format=request.output_format,
                        frame_count=request.frame_count,
                        frame_duration_ms=request.frame_duration_ms,
                    )["data"]
                    if data:
                        _remove_image_conversation_later(backend, conversation_id)
                        yield ImageOutput(kind="result", model=request.model, index=index, total=total, data=data, conversation_id=conversation_id)
                        return
        elif is_text_reply:
            logger.warning({
                "event": "image_model_text_reply_no_image",
                "conversation_id": conversation_id,
                "message_preview": message[:200],
            })
        yield ImageOutput(kind="message", model=request.model, index=index, total=total, text=message, conversation_id=conversation_id)
        return

    # 兜底：当 message 为空且图片 URL 解析失败时，先尝试一次短延迟重试轮询
    # 然后抛出明确错误而非让调用方得到 "upstream completed without generating images" 这种模糊报错
    logger.warning({
        "event": "image_stream_no_result_fallback",
        "conversation_id": conversation_id,
        "file_ids": file_ids,
        "sediment_ids": sediment_ids,
        "should_poll_for_image": should_poll_for_image,
    })
    # 当 should_poll_for_image 为 True 但 conversation_id 丢失时，尝试恢复
    if should_poll_for_image and not conversation_id:
        try:
            import time as _time
            recovered_id = backend.find_conversation_by_prompt(
                request.prompt, _time.time(), timeout_secs=5.0,
            )
            if recovered_id:
                conversation_id = recovered_id
                logger.info({
                    "event": "image_fallback_conversation_id_recovered",
                    "conversation_id": conversation_id,
                })
        except Exception as exc:
            logger.warning({
                "event": "image_fallback_conversation_id_recovery_failed",
                "error": repr(exc)[:300],
            })
    if should_poll_for_image and conversation_id:
        # 图片可能仍在异步处理中（上游 SSE 流在图片生成完成前就结束了）。
        # 使用 300s 超时并允许多次重试，避免因临时网络问题或图片尚未提交而提前退出。
        retry_poll_timeout = max(config.image_poll_timeout_secs, 300)
        MAX_FALLBACK_POLL_RETRIES = 3
        for poll_attempt in range(1, MAX_FALLBACK_POLL_RETRIES + 1):
            retry_wait_secs = min(30.0 * poll_attempt, config.image_poll_initial_wait_secs * poll_attempt)
            logger.info({
                "event": "image_stream_retry_poll_after_wait",
                "conversation_id": conversation_id,
                "retry_wait_secs": retry_wait_secs,
                "poll_attempt": poll_attempt,
            })
            budget.sleep(retry_wait_secs)
            try:
                polled_file_ids, polled_sediment_ids = backend._poll_image_results(
                    conversation_id,
                    budget.remaining(retry_poll_timeout),
                    file_ids,
                    sediment_ids,
                    detect_missing_edit_image=not request.images,
                )
                file_ids.extend(item for item in polled_file_ids if item and item not in file_ids)
                sediment_ids.extend(item for item in polled_sediment_ids if item and item not in sediment_ids)
                break  # 轮询成功，退出重试循环
            except (
                ImageEmptyResponseError,
                ImageSourceRequiredError,
                ImageUpstreamToolError,
                ImageNoImageFinalReplyError,
            ):
                raise
            except Exception as exc:
                error_str = str(exc)
                is_transient = (
                    isinstance(exc, ImagePollTimeoutError)
                    or is_tls_connection_error(error_str)
                    or "upstream" in error_str.lower()
                    or "connection" in error_str.lower()
                    or "timeout" in error_str.lower()
                )
                logger.warning({
                    "event": "image_stream_retry_poll_failed",
                    "conversation_id": conversation_id,
                    "poll_attempt": poll_attempt,
                    "error": repr(exc)[:300],
                    "is_transient": is_transient,
                })
                # 如果还有重试次数且不是超时/内容违规错误，继续重试
                if poll_attempt < MAX_FALLBACK_POLL_RETRIES and not isinstance(exc, (ImagePollTimeoutError, ImageContentPolicyError)):
                    # 递增退避：30s, 60s
                    backoff = 30.0 * poll_attempt
                    logger.info({
                        "event": "image_stream_retry_poll_retry",
                        "conversation_id": conversation_id,
                        "poll_attempt": poll_attempt,
                        "backoff_secs": backoff,
                    })
                    budget.sleep(backoff)
                    continue
                # 超时错误或重试次数用尽，停止重试
                break
        
        if file_ids or sediment_ids:
            image_urls = backend.resolve_conversation_image_urls(
                conversation_id, file_ids, sediment_ids, poll=False,
            )
            if image_urls:
                if request.progress_callback:
                    request.progress_callback("receiving_image")
                image_items = [
                    {"b64_json": base64.b64encode(image_data).decode("ascii")}
                    for image_data in backend.download_image_bytes(image_urls)
                ]
                data = format_image_result(
                    image_items[:1],
                    request.prompt,
                    request.response_format,
                    request.base_url,
                    int(time.time()),
                    output_format=request.output_format,
                    frame_count=request.frame_count,
                    frame_duration_ms=request.frame_duration_ms,
                )["data"]
                if data:
                    _remove_image_conversation_later(backend, conversation_id)
                    yield ImageOutput(kind="result", model=request.model, index=index, total=total, data=data, conversation_id=conversation_id)
                    return
        
        # 重试后仍然失败，yield 错误消息
        yield ImageOutput(kind="message", model=request.model, index=index, total=total,
                          text="Image generation completed upstream but the result could not be retrieved. "
                               "The image may still be processing. Please try again in a moment.",
                          conversation_id=conversation_id)
    elif message:
        yield ImageOutput(kind="message", model=request.model, index=index, total=total, text=message, conversation_id=conversation_id)
    else:
        # conversation_id 也为空时（SSE 流极短、未捕获到会话 ID），
        # 仍然 yield 一条消息，避免 stream_image_outputs_with_pool 产生
        # "upstream completed without generating images" 模糊报错
        yield ImageOutput(kind="message", model=request.model, index=index, total=total,
                          text="Image generation started upstream but the response was incomplete. "
                               "Please try again.",
                          conversation_id=conversation_id)


def _codex_response_images(value: Any) -> list[str]:
    if isinstance(value, dict):
        if value.get("type") == "image_generation_call" and isinstance(value.get("result"), str):
            result = value["result"].strip()
            if result:
                return [result.split(",", 1)[1] if result.startswith("data:image/") else result]
        images: list[str] = []
        for item in value.values():
            images.extend(_codex_response_images(item))
        return images
    if isinstance(value, list):
        images: list[str] = []
        for item in value:
            images.extend(_codex_response_images(item))
        return images
    return []


def _normalize_codex_image_size(b64_json: str, requested_size: str | None) -> str:
    """Upscale Codex results when the upstream silently returns a smaller image.

    Codex currently accepts the requested size field but may return a canonical
    lower-resolution PNG. Keep ordinary 1K results untouched, while making
    explicit 2K/4K requests honor their requested output dimensions locally.
    ImageOps.fit preserves the requested aspect ratio without stretching.
    """
    # Configured target group returns the upstream pixels without local enlargement.
    from services.r2_group_storage import GROUP, TARGET_GROUP
    if TARGET_GROUP and GROUP.get() == TARGET_GROUP:
        return b64_json
    if not str(requested_size or "").strip():
        return b64_json
    target_width, target_height = parse_image_size(requested_size, default=(0, 0))
    if target_width <= 0 or target_height <= 0:
        return b64_json
    try:
        raw = base64.b64decode(b64_json, validate=True)
        with Image.open(BytesIO(raw)) as source:
            source_width, source_height = source.size
            if target_width <= source_width and target_height <= source_height:
                return b64_json
            mode = "RGBA" if "A" in source.getbands() else "RGB"
            fitted = ImageOps.fit(
                source.convert(mode),
                (target_width, target_height),
                method=Image.Resampling.LANCZOS,
                centering=(0.5, 0.5),
            )
        output = BytesIO()
        fitted.save(output, format="PNG", optimize=True)
        normalized = base64.b64encode(output.getvalue()).decode("ascii")
    except Exception as exc:
        logger.warning({
            "event": "codex_image_size_normalization_failed",
            "requested_size": requested_size,
            "error": repr(exc),
        })
        return b64_json

    logger.warning({
        "event": "codex_image_size_normalized",
        "requested_size": requested_size,
        "upstream_size": f"{source_width}x{source_height}",
        "returned_size": f"{target_width}x{target_height}",
        "method": "center_crop_lanczos",
    })
    return normalized


def stream_codex_image_outputs(
        backend: OpenAIBackendAPI,
        request: ConversationRequest,
        index: int = 1,
        total: int = 1,
) -> Iterator[ImageOutput]:
    images = _codex_response_images(list(backend.iter_codex_image_response_events(
        prompt=request.prompt,
        images=request.images or [],
        size=request.size,
        quality=request.quality,
        background=request.background,
        output_format=request.output_format,
    )))
    if not images:
        raise ImageGenerationError("No image result found in response")
    images = [_normalize_codex_image_size(images[0], request.size)]
    data = format_image_result(
        [{"b64_json": item, "revised_prompt": request.prompt} for item in images],
        request.prompt,
        request.response_format,
        request.base_url,
        int(time.time()),
        output_format=request.output_format,
        frame_count=request.frame_count,
        frame_duration_ms=request.frame_duration_ms,
    )["data"]
    if data:
        yield ImageOutput(kind="result", model=request.model, index=index, total=total, data=data)
        return
    raise ImageGenerationError("No image result found in response")


class _DirectImageProxyLease:
    """No-op lease used only by the group-scoped direct-egress canary."""
    url = ''
    slot = 0

    def release(self):
        pass

    def cooldown(self, _seconds):
        pass

    def report_failure(self, _cooldown_seconds=30.0):
        pass

    def report_success(self):
        pass


def _generate_single_image(
        request: ConversationRequest,
        index: int,
        total: int,
) -> list[ImageOutput]:
    """为单张图片执行生成逻辑（含重试），返回结果列表。

    该函数在独立线程中运行，每个线程使用不同的账号，
    实现并行生图，避免串行超时阻塞。
    """
    # 模型返回文本而非图片的最大重试次数
    MAX_TEXT_REPLY_RETRIES = 3
    # Transport failures are retried once on a fresh proxy, but repeated
    # retries turn a transient upstream fault into a very long user request.
    MAX_TLS_RETRIES = 2
    # A second connection timeout rarely improves the same upstream stream.
    MAX_CONN_TIMEOUT_RETRIES = 1
    MAX_DELAYED_ACCOUNT_RETRIES = 4
    MAX_UNSUBMITTED_RETRIES = 3
    MAX_PREPARE_RETRIES = 2
    MAX_UPSTREAM_UNAVAILABLE_RETRIES = 2
    MAX_PROXY_FORBIDDEN_RETRIES = 2
    MAX_EMPTY_IMAGE_RETRIES = 1
    MAX_UPLOAD_LIMIT_RETRIES = 4
    PROXY_FORBIDDEN_COOLDOWN_SECS = 60
    # Connection resets/timeouts usually identify a bad exit even when the
    # upstream did not return an explicit 403. Keep that exit out briefly.
    PROXY_TRANSPORT_COOLDOWN_SECS = 30

    native_api_result = _generate_via_native_image_api(request, index, total)
    if native_api_result is not None:
        return native_api_result

    text_reply_retry_count = 0
    no_tool_retry_count = 0
    tls_retry_count = 0
    conn_timeout_retry_count = 0
    upstream_unavailable_retry_count = 0
    token_refresh_retry_count = 0
    proxy_forbidden_retry_count = 0
    empty_image_retry_count = 0
    empty_image_tokens: set[str] = set()
    empty_image_proxy_urls: set[str] = set()
    invalid_tokens: set[str] = set()
    delayed_tokens: set[str] = set()
    unsent_generation_tokens: set[str] = set()
    last_delayed_error: ImageGenerationError | None = None
    last_no_generation_error: ImageGenerationError | None = None
    upload_limited_tokens: set[str] = set()
    last_upload_error: ImageGenerationError | None = None
    account_email = ""
    direct_egress = EGRESS_LANE.get() == 'direct'
    proxy_pool = None if direct_egress else get_image_proxy_pool()
    request_budget = ImageResultBudget(config.image_result_timeout_secs)

    while True:
        try:
            request_budget.remaining()
        except ImagePollTimeoutError as exc:
            raise ImageGenerationError("Image request exceeded its shared time budget.",
                                       status_code=504, code="image_result_timeout",
                                       account_email=account_email) from exc
        setup_started = time.monotonic()
        try:
            if direct_egress:
                proxy_lease = _DirectImageProxyLease()
            else:
                proxy_lease = (proxy_pool.acquire(excluded_urls=empty_image_proxy_urls, deadline=request_budget.deadline)
                               if empty_image_proxy_urls else proxy_pool.acquire(deadline=request_budget.deadline))
        except ImageProxyUnavailableError as exc:
            raise ImageGenerationError(
                "Upstream image proxy is temporarily unavailable. Please try again later.",
                code="upstream_proxy_unavailable", account_email=account_email,
            ) from exc
        proxy_acquired_at = time.monotonic()
        try:
            if request.progress_callback:
                request.progress_callback("getting_account")
            plan_type, image_model = split_image_model(request.model)
            codex_model = is_codex_image_model(request.model)
            canvas_required = not request.images and no_tool_retry_count == 0 and (
                empty_image_retry_count > 0 or image_model in {
                    "gpt-image-2.5-flare", "gpt-image-2.5-sunburst",
                    "gpt-image-2.6-flare", "gpt-image-2.6-sunburst",
                }
            )
            requires_upload = not codex_model and (bool(request.images) or canvas_required)
            token = account_service.get_available_access_token(
                plan_type=plan_type,
                source_type="codex" if codex_model else None,
                plan_types=("plus", "team", "pro") if codex_model and not plan_type else None,
                excluded_tokens=delayed_tokens | unsent_generation_tokens | invalid_tokens | empty_image_tokens | upload_limited_tokens,
                requires_image_upload=requires_upload,
                deadline=request_budget.deadline,
            )
        except RuntimeError as exc:
            proxy_lease.release()
            if last_delayed_error is not None:
                raise last_delayed_error from exc
            if last_upload_error is not None:
                raise last_upload_error from exc
            if last_no_generation_error is not None:
                raise last_no_generation_error from exc
            if str(exc) == "no available image upload quota":
                raise ImageGenerationError(
                    "Image upload accounts are temporarily rate limited. Please try again later.",
                    status_code=429, error_type="rate_limit_error", code="image_upload_rate_limited",
                ) from exc
            if str(exc) == "image accounts are busy":
                raise ImageGenerationError(
                    "Image accounts are temporarily busy. Please try again later.",
                    status_code=429, error_type="rate_limit_error", code="image_accounts_busy",
                ) from exc
            raise ImageGenerationError(str(exc) or "image generation failed", account_email=account_email) from exc
        except BaseException:
            proxy_lease.release()
            raise

        if token in delayed_tokens:
            account_service.release_image_slot(token)
            proxy_lease.release()
            raise last_delayed_error or ImageGenerationError("image generation delayed", status_code=429)

        emitted_for_token = False
        returned_message = False
        returned_result = False
        backend = None
        attempt_outcome = "failure"
        try:
            account = account_service.get_account(token) or {}
            account_email = str(account.get("email") or "").strip()
            logger.debug({
                "event": "image_account_lookup",
                "token_prefix": token[:12] + "..." if len(token) > 12 else token,
                "account_email": account_email,
                "account_found": bool(account),
                "index": index,
            })
            if request.progress_callback:
                request.progress_callback('direct_egress' if direct_egress else f"proxy_slot_{proxy_lease.slot}")
            backend = OpenAIBackendAPI(
                access_token=token,
                image_proxy_url=proxy_lease.url,
                account=account,
                direct_egress=direct_egress,
            )
            backend.set_image_request_budget(request_budget)
            backend._image_phase_seconds.update({
                "proxy_slot_wait": proxy_acquired_at - setup_started,
                "account_selection": time.monotonic() - proxy_acquired_at,
            })
            backend.image_retry_prompt_hint = empty_image_retry_count > 0 or no_tool_retry_count > 0
            if canvas_required:
                backend.image_empty_result_canvas = _empty_image_canvas(request)
                logger.info({
                    "event": "image_generation_canvas_initialized", "model": request.model,
                    "attempt": "recovery" if empty_image_retry_count else "initial", "index": index,
                })
            if request.progress_callback:
                backend.progress_callback = request.progress_callback
                request.progress_callback("backend_ready")
            stream_fn = stream_codex_image_outputs if is_codex_image_model(request.model) else stream_image_outputs
            outputs: list[ImageOutput] = []
            for output in stream_fn(backend, request, index, total):
                if account_email and not output.account_email:
                    output.account_email = account_email
                if output.kind == "message" and request.message_as_error:
                    message = output.text or "Upstream returned no image result."
                    policy_error = _is_content_policy_error(message)
                    raise ImageGenerationError(
                        message,
                        status_code=400 if policy_error else 502,
                        error_type="invalid_request_error" if policy_error else "server_error",
                        code="content_policy_violation" if policy_error else "upstream_image_task_error",
                        account_email=account_email,
                        conversation_id=output.conversation_id,
                        generation_not_submitted=output.generation_not_submitted,
                    )
                if output.kind == "result" and len(output.data) > 1:
                    logger.info({
                        "event": "image_extra_results_omitted",
                        "count": len(output.data) - 1,
                        "index": index,
                    })
                    output.data = output.data[:1]
                emitted_for_token = True
                returned_message = output.kind == "message"
                returned_result = returned_result or output.kind == "result"
                outputs.append(output)
            if returned_message:
                attempt_outcome = "message"
                account_service.mark_image_result(token, False)
                return outputs
            if not returned_result:
                attempt_outcome = "empty"
                account_service.mark_image_result(token, False)
                if emitted_for_token:
                    conv_id = outputs[-1].conversation_id if outputs else ""
                    raise ImageGenerationError(
                        "upstream completed without generating images",
                        status_code=400,
                        error_type="invalid_request_error",
                        code="no_image_generated",
                        account_email=account_email,
                        conversation_id=conv_id,
                    )
                return outputs
            if request.progress_callback:
                request.progress_callback("accounting")
            account_service.mark_image_result(token, True)
            proxy_lease.report_success()
            attempt_outcome = "success"
            return outputs
        except ImageGenerationDelayedError as exc:
            account_service.mark_image_result(token, False)
            account_service.mark_image_rate_limited(token, cooldown_seconds=3600)
            last_delayed_error = ImageGenerationError(
                f"当前账号的生图任务被上游延后：{exc}。可等待额度重置，或显式使用 plus-gpt-image-2。",
                status_code=429,
                error_type="rate_limit_error",
                code="image_generation_delayed",
                account_email=account_email,
            )
            delayed_tokens.add(token)
            if len(delayed_tokens) >= MAX_DELAYED_ACCOUNT_RETRIES:
                raise last_delayed_error from exc
            logger.warning({
                "event": "image_delayed_account_retry",
                "account_email": account_email,
                "retry_count": len(delayed_tokens),
                "index": index,
            })
            continue
        except ImageEmptyResponseError as exc:
            account_service.mark_image_result(token, False)
            empty_image_tokens.add(token)
            empty_image_proxy_urls.add(proxy_lease.url)
            empty_image_retry_count += 1
            logger.warning({
                "event": "image_empty_result_retry", "conversation_id": exc.conversation_id,
                "proxy_slot": proxy_lease.slot, "egress_mode": "direct" if direct_egress else "proxy_pool", "retry_count": empty_image_retry_count,
                "will_retry": not returned_result and empty_image_retry_count <= MAX_EMPTY_IMAGE_RETRIES,
                "recovery": "same_references" if request.images else "transparent_canvas",
                "index": index,
            })
            if not returned_result and empty_image_retry_count <= MAX_EMPTY_IMAGE_RETRIES:
                continue
            raise ImageGenerationError(
                "Upstream returned no image after recovery attempts. Please try again later.",
                code="upstream_empty_image", account_email=account_email,
                conversation_id=exc.conversation_id,
            ) from exc
        except ImageSourceRequiredError as exc:
            account_service.release_image_slot(token)
            attempt_outcome = "invalid_request"
            raise ImageGenerationError(
                str(exc),
                status_code=400,
                error_type="invalid_request_error",
                code="image_required",
                param="image",
                conversation_id=exc.conversation_id,
            ) from exc
        except ImageUpstreamToolError as exc:
            account_service.mark_image_result(token, False)
            logger.warning({
                "event": "image_stream_upstream_tool_error",
                "account_email": account_email,
                "conversation_id": exc.conversation_id,
                "index": index,
                "error": str(exc)[:200],
            })
            raise ImageGenerationError(
                "The image generation request failed. Please try again later.",
                status_code=502,
                error_type="server_error",
                code="upstream_image_generation_error",
                account_email=account_email,
                conversation_id=exc.conversation_id,
            ) from exc
        except ImageNoImageFinalReplyError as exc:
            account_service.release_image_slot(token)
            attempt_outcome = "invalid_request"
            logger.warning({
                "event": "image_stream_no_image_final_reply",
                "account_email": account_email,
                "conversation_id": exc.conversation_id,
                "index": index,
                "reply_preview": str(exc)[:200],
            })
            raise ImageGenerationError(
                str(exc) or "Upstream completed the request without generating an image.",
                status_code=400,
                error_type="invalid_request_error",
                code="no_image_generated",
                account_email=account_email,
                conversation_id=exc.conversation_id,
            ) from exc
        except ImagePollTimeoutError as exc:
            account_service.mark_image_result(token, False)
            account_service.cooldown_image_account(token)
            if account_email:
                setattr(exc, "account_email", account_email)
            logger.warning({
                "event": "image_poll_timeout_account_cooldown",
                "account_email": account_email,
                "index": index,
                "error": str(exc)[:200],
            })
            raise ImageGenerationError(
                "Upstream image result retrieval timed out.",
                status_code=504,
                error_type="server_error",
                code="image_result_timeout",
                account_email=account_email,
                conversation_id=getattr(exc, "conversation_id", ""),
            ) from exc
        except ImageContentPolicyError as exc:
            account_service.mark_image_result(token, False)
            logger.warning({
                "event": "image_stream_content_policy_error",
                "account_email": account_email,
                "error": str(exc),
                "index": index,
            })
            raise ImageGenerationError(
                str(exc) or "Image generation was rejected by upstream policy.",
                status_code=400,
                error_type="invalid_request_error",
                code="content_policy_violation",
                account_email=account_email,
                conversation_id=getattr(exc, "conversation_id", ""),
            ) from exc
        except ImageGenerationError as exc:
            account_service.mark_image_result(token, False)
            if account_email and not getattr(exc, "account_email", ""):
                exc.account_email = account_email
            error_text = str(exc)
            if (
                exc.generation_not_submitted
                and exc.status_code >= 500
                and exc.code == "no_image_generated"
                and not returned_result
            ):
                unsent_generation_tokens.add(token)
                last_no_generation_error = exc
                no_tool_retry_count += 1
                can_retry = len(unsent_generation_tokens) <= MAX_UNSUBMITTED_RETRIES
                logger.warning({
                    "event": "image_no_tool_account_retry",
                    "egress_sequence": EGRESS_SEQUENCE.get(),
                    "account_email": account_email,
                    "retry_count": len(unsent_generation_tokens),
                    "will_retry": can_retry,
                    "index": index,
                })
                if can_retry:
                    continue
            # 如果是模型返回文本而非图片，尝试换账号重试
            if is_model_text_reply_instead_of_image(error_text) and not returned_result:
                text_reply_retry_count += 1
                if text_reply_retry_count <= MAX_TEXT_REPLY_RETRIES:
                    logger.warning({
                        "event": "image_model_text_reply_retry",
                        "account_email": account_email,
                        "retry_count": text_reply_retry_count,
                        "index": index,
                        "error": error_text[:200],
                    })
                    continue
                logger.warning({
                    "event": "image_model_text_reply_exhausted_retries",
                    "account_email": account_email,
                    "retry_count": text_reply_retry_count,
                    "index": index,
                })
                raise ImageGenerationError(
                    "Image generation failed: the upstream model returned a text description "
                    "instead of generating an image. Please try again later.",
                    status_code=502,
                    error_type="server_error",
                    code="upstream_text_reply",
                    account_email=account_email,
                    conversation_id=getattr(exc, "conversation_id", ""),
                ) from exc
            logger.warning({
                "event": "image_stream_generation_error",
                "account_email": account_email,
                "error": error_text,
                "index": index,
            })
            raise
        except Exception as exc:
            upload_cooldown = upload_limit_cooldown_seconds(exc)
            if upload_cooldown is not None:
                account_service.mark_image_upload_limited(token, upload_cooldown)
            last_error = str(exc)
            no_conduit_prepare = (
                not emitted_for_token
                and not returned_result
                and getattr(backend, "image_generation_submission_started", True) is False
                and "returned no conduit token" in last_error.lower()
            )
            upstream_unavailable = not emitted_for_token and is_upstream_unavailable_error(last_error)
            if upstream_unavailable or no_conduit_prepare:
                account_service.release_image_slot(token)
            else:
                account_service.mark_image_result(token, False)
            logger.warning({
                "event": "image_stream_fail",
                "egress_mode": "direct" if direct_egress else "proxy_pool",
                "egress_sequence": EGRESS_SEQUENCE.get(),
                "account_email": account_email,
                "error": last_error,
                "index": index,
            })
            if no_conduit_prepare:
                unsent_generation_tokens.add(token)
                last_no_generation_error = ImageGenerationError(
                    "Upstream did not prepare this image request. Please try again later.",
                    status_code=502,
                    code="upstream_prepare_failed",
                    account_email=account_email,
                )
                can_retry = len(unsent_generation_tokens) <= MAX_PREPARE_RETRIES
                logger.warning({
                    "event": "image_prepare_no_conduit_account_retry",
                    "egress_sequence": EGRESS_SEQUENCE.get(),
                    "account_email": account_email,
                    "retry_count": len(unsent_generation_tokens),
                    "will_retry": can_retry,
                    "index": index,
                })
                if can_retry:
                    continue
                raise last_no_generation_error from exc
            if upload_cooldown is not None:
                upload_limited_tokens.add(token)
                can_retry = (
                    not emitted_for_token
                    and getattr(backend, "image_generation_submission_started", True) is False
                    and len(upload_limited_tokens) <= MAX_UPLOAD_LIMIT_RETRIES
                )
                logger.warning({
                    "event": "image_upload_limit_account_retry", "retry_count": len(upload_limited_tokens),
                    "cooldown_seconds": upload_cooldown, "will_retry": can_retry, "index": index,
                })
                last_upload_error = ImageGenerationError(
                    "Image upload accounts are temporarily rate limited. Please try again later.",
                    status_code=429, error_type="rate_limit_error", code="image_upload_rate_limited",
                    account_email=account_email,
                )
                if can_retry:
                    continue
                raise last_upload_error from exc
            if (
                not returned_result
                and getattr(backend, "image_generation_submission_started", True) is False
                and is_pre_submission_proxy_forbidden(exc)
            ):
                proxy_lease.cooldown(PROXY_FORBIDDEN_COOLDOWN_SECS)
                proxy_forbidden_retry_count += 1
                logger.warning({
                    "event": "image_proxy_forbidden_retry",
                    "proxy_slot": proxy_lease.slot, "egress_mode": "direct" if direct_egress else "proxy_pool",
                    "retry_count": proxy_forbidden_retry_count,
                    "will_retry": proxy_forbidden_retry_count <= MAX_PROXY_FORBIDDEN_RETRIES,
                    "cooldown_secs": PROXY_FORBIDDEN_COOLDOWN_SECS,
                    "stage": exc.context,
                    "index": index,
                })
                if proxy_forbidden_retry_count <= MAX_PROXY_FORBIDDEN_RETRIES:
                    continue
                raise ImageGenerationError(
                    "Upstream image proxy is temporarily unavailable. Please try again later.",
                    code="upstream_proxy_unavailable", account_email=account_email,
                ) from exc
            before_submission = last_error.startswith("/backend-api/files failed: status=401")
            if not returned_result and (not emitted_for_token or before_submission) and is_token_invalid_error(last_error):
                token_refresh_retry_count += 1
                if token_refresh_retry_count > 2:
                    raise ImageGenerationError(
                        "Upstream image account authentication failed. Please try again later.",
                        code="upstream_authentication_failed", account_email=account_email,
                    ) from exc
                logger.info({"event": "image_token_refresh_retry", "account_email": account_email,
                             "retry_count": token_refresh_retry_count, "before_submission": before_submission})
                refreshed_token = account_service.refresh_access_token(token, force=True, event="image_stream")
                if refreshed_token and refreshed_token != token:
                    token = refreshed_token
                    continue
                if "token_expired" in last_error.lower() or "provided authentication token is expired" in last_error.lower():
                    invalid_tokens.add(token)
                    account_service.cooldown_image_account(token)
                    continue
                account_service.remove_invalid_token(token, "image_stream")
                continue
            if upstream_unavailable:
                upstream_unavailable_retry_count += 1
                concurrency_limited = is_upstream_concurrency_limit_error(last_error)
                effective_max_retries = (
                    1
                    if getattr(exc, "pre_submission_retries_exhausted", False)
                    else MAX_UPSTREAM_UNAVAILABLE_RETRIES
                )
                can_retry = upstream_unavailable_retry_count <= effective_max_retries
                retry_after = getattr(exc, "retry_after", None)
                wait_secs = 0.0
                if can_retry:
                    try:
                        remaining = request_budget.remaining()
                    except ImagePollTimeoutError:
                        remaining = 0.0
                    if remaining <= 0.5:
                        can_retry = False
                    else:
                        wait_secs = min(
                            remaining,
                            _upstream_unavailable_backoff_secs(
                                upstream_unavailable_retry_count,
                                concurrency_limited=concurrency_limited,
                                retry_after=retry_after,
                            ),
                        )
                logger.warning({
                    "event": "image_stream_upstream_unavailable_retry",
                    "egress_mode": "direct" if direct_egress else "proxy_pool",
                    "egress_sequence": EGRESS_SEQUENCE.get(),
                    "account_email": account_email,
                    "retry_count": upstream_unavailable_retry_count,
                    "will_retry": can_retry,
                    "concurrency_limited": concurrency_limited,
                    "wait_secs": round(wait_secs, 3),
                    "index": index,
                    "error": last_error[:200],
                })
                if can_retry:
                    time.sleep(wait_secs)
                    continue
            # 可恢复的上游传输错误：自动重试
            if not returned_result and is_tls_connection_error(last_error):
                proxy_lease.report_failure(PROXY_TRANSPORT_COOLDOWN_SECS)
                tls_retry_count += 1
                if tls_retry_count <= MAX_TLS_RETRIES:
                    logger.warning({
                        "event": "image_stream_tls_retry",
                        "proxy_slot": proxy_lease.slot, "egress_mode": "direct" if direct_egress else "proxy_pool",
                        "egress_sequence": EGRESS_SEQUENCE.get(),
                        "account_email": account_email,
                        "retry_count": tls_retry_count,
                        "index": index,
                        "error": last_error[:200],
                    })
                    time.sleep(min(request_budget.remaining(), 0.5 * tls_retry_count, 2.0))
                    continue
            # 连接超时错误（curl 28）：同账号短等待重试，不切换账号
            if not emitted_for_token and is_connection_timeout_error(last_error):
                proxy_lease.report_failure(PROXY_TRANSPORT_COOLDOWN_SECS)
                conn_timeout_retry_count += 1
                if conn_timeout_retry_count <= MAX_CONN_TIMEOUT_RETRIES:
                    wait_secs = min(0.5 * conn_timeout_retry_count, 1.5)
                    logger.warning({
                        "event": "image_stream_conn_timeout_retry",
                        "proxy_slot": proxy_lease.slot, "egress_mode": "direct" if direct_egress else "proxy_pool",
                        "egress_sequence": EGRESS_SEQUENCE.get(),
                        "account_email": account_email,
                        "retry_count": conn_timeout_retry_count,
                        "index": index,
                        "wait_secs": wait_secs,
                        "error": last_error[:200],
                    })
                    time.sleep(min(request_budget.remaining(), wait_secs))
                    continue
            raise ImageGenerationError(image_stream_error_message(last_error), account_email=account_email, conversation_id="") from exc
        finally:
            if EGRESS_LANE.get():
                logger.info({
                    "event": "image_egress_attempt_result",
                    "route": EGRESS_LANE.get(),
                    "sequence": EGRESS_SEQUENCE.get(),
                    "outcome": attempt_outcome,
                    "index": index,
                    "total": total,
                })
            if backend is not None:
                backend.close()
            proxy_lease.release()


def stream_image_outputs_with_pool(request: ConversationRequest) -> Iterator[ImageOutput]:
    """并行生成多张图片，每张图片使用独立线程和账号，互不阻塞。"""
    if not is_supported_image_model(request.model):
        raise ImageGenerationError("unsupported image model,supported models: " + ", ".join(sorted(IMAGE_MODELS)))

    image_storage_service.ensure_capacity(request.n)

    if request.n <= 1:
        # 单张图片，直接执行（无需线程池开销）
        outputs = _generate_single_image(request, 1, 1)
        for output in outputs:
            yield output
        return

    # 多张图片：根据配置选择并行或串行执行
    if not config.image_parallel_generation:
        logger.info({
            "event": "image_serial_generation_start",
            "n": request.n,
            "model": request.model,
        })
        for index in range(1, request.n + 1):
            outputs = _generate_single_image(request, index, request.n)
            for output in outputs:
                yield output
        return

    logger.info({
        "event": "image_parallel_generation_start",
        "n": request.n,
        "model": request.model,
    })
    # 每张图片一个线程，同时启动
    futures = {}
    results: dict[int, list[ImageOutput]] = {}
    errors: dict[int, Exception] = {}
    with ThreadPoolExecutor(max_workers=request.n) as executor:
        for index in range(1, request.n + 1):
            future = executor.submit(copy_context().run, _generate_single_image, request, index, request.n)
            futures[future] = index

        # 按完成顺序收集结果
        for future in as_completed(futures):
            index = futures[future]
            try:
                results[index] = future.result()
            except Exception as exc:
                errors[index] = exc
                logger.warning({
                    "event": "image_parallel_generation_error",
                    "index": index,
                    "error": str(exc)[:300],
                })

    # yield 结果：跳过索引顺序限制，不再让低索引失败阻塞高索引成功结果
    emitted = False
    last_error = ""
    # 先 yield 所有成功的结果
    for index in range(1, request.n + 1):
        if index in results:
            for output in results[index]:
                emitted = True
                yield output
        elif index in errors:
            last_error = str(errors[index])
            if not emitted:
                logger.warning({
                    "event": "image_parallel_failure_before_success",
                    "failed_index": index,
                    "error": last_error[:200],
                })

    # 如果有失败但也有成功，记录警告
    if emitted:
        for index in range(1, request.n + 1):
            if index in errors:
                logger.warning({
                    "event": "image_parallel_partial_failure",
                    "failed_index": index,
                    "error": str(errors[index])[:200],
                })

    if not emitted:
        delayed_errors = [
            error for error in errors.values()
            if isinstance(error, ImageGenerationError) and error.code == "image_generation_delayed"
        ]
        if delayed_errors and len(delayed_errors) == len(errors):
            raise delayed_errors[0]
        if not last_error:
            last_error = "no account in the pool could generate images — check account quota and rate-limit status"
        raise ImageGenerationError(image_stream_error_message(last_error), conversation_id="")


def stream_image_chunks(outputs: Iterable[ImageOutput]) -> Iterator[dict[str, Any]]:
    for output in outputs:
        yield output.to_chunk()


def collect_image_outputs(outputs: Iterable[ImageOutput]) -> dict[str, Any]:
    created = None
    data: list[dict[str, Any]] = []
    message = ""
    progress_parts: list[str] = []
    account_email = ""
    for output in outputs:
        created = created or output.created
        if output.account_email and not account_email:
            account_email = output.account_email
        if output.kind == "progress" and output.text:
            progress_parts.append(output.text)
        elif output.kind == "message":
            message = output.text
        elif output.kind == "result":
            data.extend(output.data)

    result: dict[str, Any] = {"created": created or int(time.time()), "data": data}
    if not data:
        text = message or "".join(progress_parts).strip()
        if text:
            result["message"] = text
    if account_email:
        result["_account_email"] = account_email
    return result
