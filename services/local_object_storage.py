"""Local S3 image storage. Bucket lifecycle owns expiry; no per-image index."""
from __future__ import annotations

import io
import os
import threading
import time
import uuid
from urllib.parse import quote

from PIL import Image

from services.r2_client import R2ImageClient
from utils.log import logger

_SHARED_CLIENT_LOCK = threading.Lock()
_SHARED_CLIENT_CONFIG: tuple[str, str, str, str] | None = None
_SHARED_CLIENT: R2ImageClient | None = None

_FORMAT_MAP = {
    "PNG": ("png", "image/png"),
    "JPEG": ("jpg", "image/jpeg"),
    "WEBP": ("webp", "image/webp"),
    "GIF": ("gif", "image/gif"),
}


def _client_config() -> tuple[str, str, str, str]:
    return (
        os.environ["LOCAL_IMAGE_S3_ENDPOINT"],
        os.environ["LOCAL_IMAGE_S3_ACCESS_KEY"],
        os.environ["LOCAL_IMAGE_S3_SECRET_KEY"],
        os.environ["LOCAL_IMAGE_S3_BUCKET"],
    )


def _build_client(cfg: tuple[str, str, str, str]) -> R2ImageClient:
    endpoint, access_key, secret_key, bucket = cfg
    pool_maxsize = max(8, int(os.getenv("LOCAL_IMAGE_S3_POOL_MAXSIZE", "64")))
    return R2ImageClient(
        {
            "s3_endpoint": endpoint,
            "s3_region": "us-east-1",
            "r2_access_key_id": access_key,
            "r2_secret_access_key": secret_key,
            "r2_bucket": bucket,
            "r2_prefix": "images",
        },
        transport="urllib3",
        pool_maxsize=pool_maxsize,
    )


def client() -> R2ImageClient:
    return _build_client(_client_config())


def _shared_client() -> R2ImageClient:
    global _SHARED_CLIENT, _SHARED_CLIENT_CONFIG
    cfg = _client_config()
    cached = _SHARED_CLIENT
    if cached is not None and _SHARED_CLIENT_CONFIG == cfg:
        return cached
    old_client = None
    with _SHARED_CLIENT_LOCK:
        if _SHARED_CLIENT is not None and _SHARED_CLIENT_CONFIG == cfg:
            return _SHARED_CLIENT
        old_client = _SHARED_CLIENT
        _SHARED_CLIENT = _build_client(cfg)
        _SHARED_CLIENT_CONFIG = cfg
        new_client = _SHARED_CLIENT
    if old_client is not None:
        try:
            old_client.close()
        except Exception:
            pass
    return new_client


def close_shared_client() -> None:
    global _SHARED_CLIENT, _SHARED_CLIENT_CONFIG
    with _SHARED_CLIENT_LOCK:
        old_client = _SHARED_CLIENT
        _SHARED_CLIENT = None
        _SHARED_CLIENT_CONFIG = None
    if old_client is not None:
        try:
            old_client.close()
        except Exception:
            pass


def _detect_image_format(payload: bytes) -> tuple[str, str]:
    if payload.startswith(b"\x89PNG\r\n\x1a\n"):
        return _FORMAT_MAP["PNG"]
    if payload.startswith(b"\xff\xd8\xff"):
        return _FORMAT_MAP["JPEG"]
    if len(payload) >= 12 and payload[:4] == b"RIFF" and payload[8:12] == b"WEBP":
        return _FORMAT_MAP["WEBP"]
    if payload.startswith((b"GIF87a", b"GIF89a")):
        return _FORMAT_MAP["GIF"]
    with Image.open(io.BytesIO(payload)) as image:
        image_format = str(image.format or "").upper()
    return _FORMAT_MAP[image_format]


def save_image(payload: bytes) -> str:
    started = time.monotonic()
    extension, content_type = _detect_image_format(payload)
    rel = time.strftime("%Y/%m/%d/", time.gmtime()) + uuid.uuid4().hex + "." + extension
    storage = _shared_client()
    key = storage.put(rel, payload, content_type=content_type)
    logger.info({"event": "local_object_saved", "bytes": len(payload),
                 "elapsed_ms": round((time.monotonic() - started) * 1000, 2)})
    return os.environ["LOCAL_IMAGE_PUBLIC_BASE_URL"].rstrip("/") + "/" + quote(key, safe="/~_-.")
