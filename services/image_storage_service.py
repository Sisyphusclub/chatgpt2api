from __future__ import annotations

import hashlib
import io
import json
import os
import shutil
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from threading import Event, Lock, Thread
from urllib.parse import quote, urlparse

from curl_cffi import requests
from fastapi import HTTPException
from PIL import Image

from services.config import DATA_DIR, IMAGE_CLEANUP_INTERVAL_SECONDS, config
from utils.log import logger

IMAGE_INDEX_FILE = DATA_DIR / "image_index.json"
IMAGE_INDEX_LOCK = Lock()
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".gif"}


class ImageStorageError(RuntimeError):
    pass


@dataclass(frozen=True)
class StoredImage:
    rel: str
    url: str
    storage: str
    size: int


def _clean(value: object) -> str:
    return str(value or "").strip()


def _now_iso() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _safe_relative_path(path: str) -> str:
    value = str(path or "").strip().replace("\\", "/").lstrip("/")
    if not value:
        raise HTTPException(status_code=404, detail="image not found")
    parts = Path(value).parts
    if any(part in {"", ".", ".."} for part in parts):
        raise HTTPException(status_code=404, detail="image not found")
    return Path(*parts).as_posix()


def _image_dimensions(payload: bytes) -> tuple[int, int] | None:
    try:
        with Image.open(io.BytesIO(payload)) as image:
            return image.size
    except Exception:
        return None


def _is_image_rel(path: str) -> bool:
    try:
        safe_rel = _safe_relative_path(path)
    except HTTPException:
        return False
    return Path(safe_rel).suffix.lower() in IMAGE_EXTENSIONS


def _local_image_path(relative_path: str) -> Path:
    rel = _safe_relative_path(relative_path)
    root = config.images_dir.resolve()
    path = (root / rel).resolve()
    try:
        path.relative_to(root)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail="image not found") from exc
    return path


def _read_json_object(path: Path) -> dict[str, object]:
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    return data if isinstance(data, dict) else {}


def _write_json_object(path: Path, data: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8")
    tmp_path.replace(path)


class WebDAVClient:
    def __init__(self, settings: dict[str, object]):
        self.url = _clean(settings.get("webdav_url")).rstrip("/")
        self.username = _clean(settings.get("webdav_username"))
        self.password = _clean(settings.get("webdav_password"))
        self.root_path = _clean(settings.get("webdav_root_path")).strip("/")
        self.session = requests.Session()

    def _auth_kwargs(self) -> dict[str, object]:
        return {"auth": (self.username, self.password)} if self.username or self.password else {}

    def _request(self, method: str, url: str, **kwargs):
        response = self.session.request(method, url, timeout=30, **self._auth_kwargs(), **kwargs)
        if response.status_code >= 400 and not (method == "MKCOL" and response.status_code in {405}):
            raise ImageStorageError(f"WebDAV {method} failed: HTTP {response.status_code}")
        return response

    def remote_url(self, rel: str = "") -> str:
        parts = [part for part in [self.root_path, _safe_relative_path(rel) if rel else ""] if part]
        encoded = "/".join(quote(part, safe="") for item in parts for part in item.split("/") if part)
        return f"{self.url}/{encoded}" if encoded else self.url

    def ensure_dirs(self, rel: str) -> None:
        parts = [part for part in [self.root_path, Path(_safe_relative_path(rel)).parent.as_posix()] if part and part != "."]
        current = self.url
        for item in "/".join(parts).split("/"):
            if not item:
                continue
            current = f"{current}/{quote(item, safe='')}"
            response = self.session.request("MKCOL", current, timeout=30, **self._auth_kwargs())
            if response.status_code in {201, 405}:
                continue
            if response.status_code >= 400:
                raise ImageStorageError(f"WebDAV MKCOL failed: HTTP {response.status_code}")

    def put(self, rel: str, payload: bytes, content_type: str = "image/png") -> str:
        self.ensure_dirs(rel)
        url = self.remote_url(rel)
        self._request("PUT", url, data=payload, headers={"Content-Type": content_type})
        return url

    def get(self, rel: str) -> bytes:
        response = self._request("GET", self.remote_url(rel))
        return bytes(response.content)

    def delete(self, rel: str) -> bool:
        response = self.session.request("DELETE", self.remote_url(rel), timeout=30, **self._auth_kwargs())
        if response.status_code in {200, 202, 204, 404}:
            return response.status_code != 404
        raise ImageStorageError(f"WebDAV DELETE failed: HTTP {response.status_code}")

    def test(self) -> dict[str, object]:
        if not self.url:
            return {"ok": False, "status": 0, "error": "WebDAV URL is required"}
        if urlparse(self.url).scheme not in {"http", "https"}:
            return {"ok": False, "status": 0, "error": "invalid WebDAV URL"}
        test_rel = ".chatgpt2api_webdav_test.txt"
        try:
            self.put(test_rel, b"chatgpt2api webdav test\n", content_type="text/plain")
            self.delete(test_rel)
            return {"ok": True, "status": 200, "error": None}
        except ImageStorageError as exc:
            return {"ok": False, "status": 0, "error": str(exc)}
        except Exception as exc:
            return {"ok": False, "status": 0, "error": str(exc) or exc.__class__.__name__}
        finally:
            self.session.close()


class ImageStorageService:
    def __init__(self, index_file: Path = IMAGE_INDEX_FILE):
        self.index_file = index_file
        self._index_lock = IMAGE_INDEX_LOCK
        self._index_cache: dict[str, dict[str, object]] = {}
        self._index_signature: tuple[int, int, int] | None = None
        self._wake = Event()

    def settings(self) -> dict[str, object]:
        return config.get_image_storage_settings()

    def mode(self) -> str:
        return _clean(self.settings().get("mode")) or "local"

    def _load_index(self) -> dict[str, dict[str, object]]:
        raw = _read_json_object(self.index_file)
        items = raw.get("items")
        if not isinstance(items, dict):
            return {}
        return {str(key): value for key, value in items.items() if isinstance(value, dict)}

    def _load_clean_index(self) -> dict[str, dict[str, object]]:
        try:
            stat = self.index_file.stat()
            signature = (stat.st_mtime_ns, stat.st_size, stat.st_ino)
        except FileNotFoundError:
            signature = None
        if signature is None or signature != self._index_signature:
            items = self._load_index()
            self._index_cache = {rel: item for rel, item in items.items() if _is_image_rel(rel)}
            self._index_signature = signature
        return dict(self._index_cache)

    def _save_index(self, items: dict[str, dict[str, object]]) -> None:
        _write_json_object(self.index_file, {"items": items})
        stat = self.index_file.stat()
        self._index_cache = dict(items)
        self._index_signature = (stat.st_mtime_ns, stat.st_size, stat.st_ino)

    def _public_url(self, rel: str, base_url: str | None = None) -> str:
        settings = self.settings()
        public_base_url = _clean(settings.get("public_base_url"))
        if public_base_url and self.mode() != "async_webdav":
            return f"{public_base_url.rstrip('/')}/{_safe_relative_path(rel)}"
        return f"{(base_url or config.base_url).rstrip('/')}/images/{_safe_relative_path(rel)}"

    def make_relative_path(self, image_data: bytes) -> str:
        file_hash = hashlib.md5(image_data).hexdigest()
        try:
            with Image.open(io.BytesIO(image_data)) as image:
                extension = {"PNG": ".png", "JPEG": ".jpg", "WEBP": ".webp", "GIF": ".gif"}.get(image.format, ".png")
        except Exception:
            extension = ".png"
        filename = f"{int(time.time())}_{file_hash}{extension}"
        relative_dir = Path(time.strftime("%Y"), time.strftime("%m"), time.strftime("%d"))
        return f"{relative_dir.as_posix()}/{filename}"

    def ensure_capacity(self, estimated_images: int = 1, required_bytes: int | None = None) -> None:
        if self.mode() not in {"local", "both", "async_webdav"}:
            return
        reserve = config.image_min_free_mb * 1024 * 1024
        estimate = required_bytes if required_bytes is not None else max(1, estimated_images) * 2 * 1024 * 1024
        images_dir = config.images_dir
        images_dir.mkdir(parents=True, exist_ok=True)
        if shutil.disk_usage(images_dir).free - estimate < reserve:
            raise HTTPException(status_code=507, detail="image storage is full")

    def save(self, image_data: bytes, base_url: str | None = None) -> StoredImage:
        # The application cleanup scheduler handles retention off the request path.
        rel = self.make_relative_path(image_data)
        mode = self.mode()
        if mode not in {"local", "webdav", "both", "async_webdav"}:
            mode = "local"
        stored_local = False
        stored_webdav = False
        remote_url = ""
        path: Path | None = None
        preexisting = False

        if mode in {"local", "both", "async_webdav"}:
            self.ensure_capacity(required_bytes=len(image_data))
            path = _local_image_path(rel)
            path.parent.mkdir(parents=True, exist_ok=True)
            if mode == "async_webdav":
                preexisting = path.exists()
                tmp_path = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
                try:
                    with tmp_path.open("wb") as stream:
                        stream.write(image_data)
                        stream.flush()
                        os.fsync(stream.fileno())
                    tmp_path.replace(path)
                finally:
                    tmp_path.unlink(missing_ok=True)
            else:
                path.write_bytes(image_data)
            stored_local = True

        if mode in {"webdav", "both"}:
            content_type = {
                ".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg",
                ".webp": "image/webp", ".gif": "image/gif",
            }.get(Path(rel).suffix.lower(), "image/png")
            remote_url = WebDAVClient(self.settings()).put(rel, image_data, content_type=content_type)
            stored_webdav = True

        dimensions = _image_dimensions(image_data)
        item = {
            "rel": rel,
            "path": rel,
            "name": Path(rel).name,
            "date": "-".join(rel.split("/")[:3]),
            "size": len(image_data),
            "created_at": _now_iso(),
            "storage": "both" if stored_local and stored_webdav else ("webdav" if stored_webdav else "local"),
            "local": stored_local,
            "webdav": stored_webdav,
            "remote_url": remote_url,
        }
        if mode == "async_webdav":
            item["webdav_pending"] = True
            item["upload_attempts"] = 0
            item["retry_at"] = 0
        if dimensions:
            item["width"], item["height"] = dimensions
        try:
            with self._index_lock:
                items = self._load_clean_index()
                items[rel] = item
                self._save_index(items)
        except Exception:
            if mode == "async_webdav" and path is not None and not preexisting:
                path.unlink(missing_ok=True)
            raise
        if mode == "async_webdav":
            self._wake.set()
        return StoredImage(rel=rel, url=self._public_url(rel, base_url), storage=str(item["storage"]), size=len(image_data))

    def _upload_one(self, rel: str) -> str:
        payload = _local_image_path(rel).read_bytes()
        client = WebDAVClient(self.settings())
        try:
            content_type = {
                ".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg",
                ".webp": "image/webp", ".gif": "image/gif",
            }.get(Path(rel).suffix.lower(), "image/png")
            return client.put(rel, payload, content_type=content_type)
        finally:
            session = getattr(client, "session", None)
            if session is not None:
                session.close()

    def enqueue_existing(self) -> dict[str, int]:
        if self.mode() != "async_webdav":
            raise ImageStorageError("Async WebDAV image storage is not enabled")
        queued = skipped = 0
        with self._index_lock:
            items = self._load_clean_index()
            for path in config.images_dir.rglob("*"):
                if not path.is_file() or not _is_image_rel(path.name):
                    continue
                rel = path.relative_to(config.images_dir).as_posix()
                item = items.get(rel, {})
                if item.get("webdav") or item.get("webdav_pending"):
                    skipped += 1
                    continue
                stat = path.stat()
                items[rel] = {
                    **item,
                    "rel": rel,
                    "path": rel,
                    "name": path.name,
                    "date": "-".join(rel.split("/")[:3]) if len(rel.split("/")) >= 4 else datetime.fromtimestamp(stat.st_mtime).strftime("%Y-%m-%d"),
                    "size": stat.st_size,
                    "created_at": str(item.get("created_at") or datetime.fromtimestamp(stat.st_mtime).strftime("%Y-%m-%d %H:%M:%S")),
                    "storage": "local",
                    "local": True,
                    "webdav": False,
                    "webdav_pending": True,
                    "upload_attempts": 0,
                    "retry_at": 0,
                }
                queued += 1
            if queued:
                self._save_index(items)
        if queued:
            self._wake.set()
        return {"queued": queued, "skipped": skipped, "failed": 0}

    def sync_pending(self, limit: int = 32) -> dict[str, int]:
        if self.mode() != "async_webdav":
            return {"uploaded": 0, "failed": 0}
        now = time.time()
        with self._index_lock:
            pending = [rel for rel, item in self._load_clean_index().items()
                       if item.get("webdav_pending") and float(item.get("retry_at") or 0) <= now][:limit]
        if not pending:
            return {"uploaded": 0, "failed": 0}
        results: dict[str, tuple[str, str]] = {}
        workers = min(len(pending), int(self.settings().get("upload_workers") or 4))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(self._upload_one, rel): rel for rel in pending}
            for future in as_completed(futures):
                rel = futures[future]
                try:
                    results[rel] = ("ok", future.result())
                except Exception as exc:
                    results[rel] = ("error", exc.__class__.__name__)
        uploaded = failed = 0
        with self._index_lock:
            items = self._load_clean_index()
            for rel, (status, value) in results.items():
                item = items.get(rel)
                if not item or not item.get("webdav_pending"):
                    continue
                if status == "ok":
                    item.update(webdav=True, webdav_pending=False, remote_url=value,
                                storage="both", retry_at=0)
                    uploaded += 1
                else:
                    attempts = int(item.get("upload_attempts") or 0) + 1
                    item.update(upload_attempts=attempts,
                                retry_at=time.time() + min(300, 5 * 2 ** min(attempts, 6)),
                                upload_error=value)
                    failed += 1
            if uploaded or failed:
                self._save_index(items)
        return {"uploaded": uploaded, "failed": failed}

    def cleanup_async(self) -> dict[str, int]:
        if self.mode() != "async_webdav":
            return {"local_removed": 0, "remote_removed": 0}
        settings = self.settings()
        cache_age = int(settings.get("local_cache_hours") or 2) * 3600
        cache_limit = int(settings.get("local_cache_max_mb") or 20480) * 1024 * 1024
        remote_cutoff = time.time() - config.image_retention_days * 86400
        now = time.time()
        local_removed = remote_removed = 0
        with self._index_lock:
            items = self._load_clean_index()
            candidates: list[tuple[float, str, int]] = []
            local_bytes = 0
            remote_expired: list[str] = []
            for rel, item in items.items():
                path = _local_image_path(rel)
                if path.is_file():
                    stat = path.stat()
                    local_bytes += stat.st_size
                    if item.get("webdav"):
                        candidates.append((stat.st_mtime, rel, stat.st_size))
                if item.get("webdav"):
                    try:
                        created = datetime.fromisoformat(str(item.get("created_at"))).timestamp()
                    except (TypeError, ValueError):
                        continue
                    if created < remote_cutoff:
                        remote_expired.append(rel)
            for mtime, rel, size in sorted(candidates):
                if now - mtime < cache_age and local_bytes <= cache_limit:
                    continue
                path = _local_image_path(rel)
                if not path.is_file() or not items[rel].get("webdav"):
                    continue
                path.unlink()
                items[rel].update(local=False, storage="webdav")
                local_bytes -= size
                local_removed += 1
            if local_removed:
                self._save_index(items)
        for rel in remote_expired:
            client = WebDAVClient(settings)
            try:
                client.delete(rel)
            except Exception:
                continue
            finally:
                session = getattr(client, "session", None)
                if session is not None:
                    session.close()
            with self._index_lock:
                items = self._load_clean_index()
                if rel in items and items[rel].get("webdav"):
                    _local_image_path(rel).unlink(missing_ok=True)
                    items.pop(rel)
                    self._save_index(items)
                    remote_removed += 1
        return {"local_removed": local_removed, "remote_removed": remote_removed}

    def start_async_worker(self, stop_event: Event) -> Thread:
        def run() -> None:
            next_cleanup = 0.0
            active = False
            while not stop_event.is_set():
                try:
                    enabled = self.mode() == "async_webdav"
                    if enabled and not active:
                        self.enqueue_existing()
                    active = enabled
                    result = self.sync_pending()
                    if result["failed"]:
                        logger.info({"event": "image_webdav_retry", "failed": result["failed"]})
                    if time.monotonic() >= next_cleanup:
                        self.cleanup_async()
                        next_cleanup = time.monotonic() + IMAGE_CLEANUP_INTERVAL_SECONDS
                except Exception as exc:
                    logger.info({"event": "image_webdav_worker_error", "error": exc.__class__.__name__})
                self._wake.wait(5)
                self._wake.clear()

        thread = Thread(target=run, name="image-webdav-sync", daemon=True)
        thread.start()
        return thread

    def get_bytes(self, rel: str) -> bytes:
        safe_rel = _safe_relative_path(rel)
        if not _is_image_rel(safe_rel):
            raise HTTPException(status_code=404, detail="image not found")
        path = _local_image_path(safe_rel)
        if path.is_file():
            return path.read_bytes()
        with self._index_lock:
            item = self._load_clean_index().get(safe_rel, {})
        if item.get("webdav"):
            return WebDAVClient(self.settings()).get(safe_rel)
        raise HTTPException(status_code=404, detail="image not found")

    def exists(self, rel: str) -> bool:
        safe_rel = _safe_relative_path(rel)
        if not _is_image_rel(safe_rel):
            return False
        if _local_image_path(safe_rel).is_file():
            return True
        with self._index_lock:
            item = self._load_clean_index().get(safe_rel, {})
        return bool(item.get("webdav"))

    def has_local(self, rel: str) -> bool:
        safe_rel = _safe_relative_path(rel)
        return _is_image_rel(safe_rel) and _local_image_path(safe_rel).is_file()

    def uploaded_paths(self) -> set[str]:
        with self._index_lock:
            return {rel for rel, item in self._load_clean_index().items() if item.get("webdav")}

    def sync_status(self) -> dict[str, int]:
        with self._index_lock:
            items = self._load_clean_index()
            return {
                "pending": sum(bool(item.get("webdav_pending")) for item in items.values()),
                "retrying": sum(bool(item.get("webdav_pending") and item.get("upload_attempts")) for item in items.values()),
                "uploaded": sum(bool(item.get("webdav")) for item in items.values()),
            }

    def list_items(self, base_url: str, start_date: str = "", end_date: str = "") -> list[dict[str, object]]:
        with self._index_lock:
            indexed = self._load_clean_index()
            root = config.images_dir
            changed = False
            for path in root.rglob("*"):
                if not path.is_file() or not _is_image_rel(path.name):
                    continue
                rel = path.relative_to(root).as_posix()
                if rel in indexed:
                    continue
                dimensions = None
                try:
                    dimensions = _image_dimensions(path.read_bytes())
                except Exception:
                    dimensions = None
                indexed[rel] = {
                    "rel": rel,
                    "path": rel,
                    "name": path.name,
                    "date": "-".join(rel.split("/")[:3]) if len(rel.split("/")) >= 4 else datetime.fromtimestamp(path.stat().st_mtime).strftime("%Y-%m-%d"),
                    "size": path.stat().st_size,
                    "created_at": datetime.fromtimestamp(path.stat().st_mtime).strftime("%Y-%m-%d %H:%M:%S"),
                    "storage": "local",
                    "local": True,
                    "webdav": False,
                    **({"width": dimensions[0], "height": dimensions[1]} if dimensions else {}),
                }
                changed = True

            items: list[dict[str, object]] = []
            for rel, item in list(indexed.items()):
                if not _is_image_rel(rel):
                    indexed.pop(rel, None)
                    changed = True
                    continue
                local = _local_image_path(rel).is_file()
                webdav = bool(item.get("webdav"))
                if not local and not webdav:
                    indexed.pop(rel, None)
                    changed = True
                    continue
                storage = "both" if local and webdav else ("webdav" if webdav else "local")
                if item.get("local") != local or item.get("storage") != storage:
                    item = {
                        **item,
                        "local": local,
                        "storage": storage,
                    }
                    indexed[rel] = item
                    changed = True
                day = str(item.get("date") or "")
                if start_date and day < start_date:
                    continue
                if end_date and day > end_date:
                    continue
                items.append({
                    **item,
                    "rel": rel,
                    "path": rel,
                    "url": self._public_url(rel, base_url),
                })
            if changed:
                self._save_index(indexed)
        items.sort(key=lambda item: str(item.get("created_at") or ""), reverse=True)
        return items

    def delete(self, rel: str) -> bool:
        safe_rel = _safe_relative_path(rel)
        removed = False
        path = _local_image_path(safe_rel)
        if path.is_file():
            path.unlink()
            removed = True
        with self._index_lock:
            items = self._load_clean_index()
            item = items.get(safe_rel, {})
            if item.get("webdav"):
                try:
                    removed = WebDAVClient(self.settings()).delete(safe_rel) or removed
                except ImageStorageError:
                    if not removed:
                        raise
            if safe_rel in items:
                items.pop(safe_rel, None)
                self._save_index(items)
        return removed

    def sync_all(self) -> dict[str, int]:
        settings = self.settings()
        if self.mode() == "async_webdav":
            return self.enqueue_existing()
        if self.mode() not in {"webdav", "both"}:
            raise ImageStorageError("WebDAV 图片存储未启用")
        uploaded = 0
        skipped = 0
        failed = 0
        with self._index_lock:
            items = self._load_clean_index()
            client = WebDAVClient(settings)
            for path in sorted(config.images_dir.rglob("*")):
                if not path.is_file() or not _is_image_rel(path.name):
                    continue
                rel = path.relative_to(config.images_dir).as_posix()
                item = items.get(rel, {})
                if item.get("webdav"):
                    skipped += 1
                    continue
                try:
                    payload = path.read_bytes()
                    remote_url = client.put(rel, payload)
                    dimensions = _image_dimensions(payload)
                    items[rel] = {
                        **item,
                        "rel": rel,
                        "path": rel,
                        "name": path.name,
                        "date": "-".join(rel.split("/")[:3]) if len(rel.split("/")) >= 4 else datetime.fromtimestamp(path.stat().st_mtime).strftime("%Y-%m-%d"),
                        "size": len(payload),
                        "created_at": str(item.get("created_at") or datetime.fromtimestamp(path.stat().st_mtime).strftime("%Y-%m-%d %H:%M:%S")),
                        "storage": "both",
                        "local": True,
                        "webdav": True,
                        "remote_url": remote_url,
                        **({"width": dimensions[0], "height": dimensions[1]} if dimensions else {}),
                    }
                    uploaded += 1
                except Exception:
                    failed += 1
            self._save_index(items)
        return {"uploaded": uploaded, "skipped": skipped, "failed": failed}

    def test_webdav(self) -> dict[str, object]:
        return WebDAVClient(self.settings()).test()


image_storage_service = ImageStorageService()
