from __future__ import annotations
import hashlib
import hmac
from datetime import UTC, datetime
from urllib.parse import quote, urlencode, urlsplit
from curl_cffi import requests
import urllib3
from services.image_storage_service import ImageStorageError, _clean, _safe_relative_path


class _PoolHTTPResponse:
    __slots__ = ("status_code", "content")

    def __init__(self, status_code: int, content: bytes):
        self.status_code = status_code
        self.content = content

    @property
    def text(self) -> str:
        return self.content.decode("utf-8", errors="replace")


def _sha256_hex(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _hmac_sha256(key: bytes, value: str) -> bytes:
    return hmac.new(key, value.encode("utf-8"), hashlib.sha256).digest()


class R2ImageClient:
    """Small S3-compatible client for image objects in Cloudflare R2 or local S3."""

    def __init__(
        self,
        settings: dict[str, object],
        *,
        transport: str | None = None,
        pool_maxsize: int = 64,
    ):
        self.account_id = _clean(settings.get("r2_account_id"))
        self.access_key_id = _clean(settings.get("r2_access_key_id"))
        self.secret_access_key = _clean(settings.get("r2_secret_access_key"))
        self.bucket = _clean(settings.get("r2_bucket"))
        self.prefix = _clean(settings.get("r2_prefix")) or "images"
        self.s3_endpoint = _clean(settings.get("s3_endpoint")).rstrip("/")
        self.region = _clean(settings.get("s3_region")) or "auto"
        selected_transport = (transport or _clean(settings.get("transport")) or "curl_cffi").lower()
        self.transport = selected_transport
        if selected_transport == "urllib3":
            self._pool: urllib3.PoolManager | None = urllib3.PoolManager(
                num_pools=4,
                maxsize=max(4, int(pool_maxsize)),
                block=False,
                retries=False,
            )
            self.session = None
        else:
            self._pool = None
            self.session = requests.Session(impersonate="chrome", verify=True, trust_env=False)

    def validate(self) -> None:
        missing = []
        if not self.account_id and not self.s3_endpoint:
            missing.append("R2 Account ID")
        if not self.access_key_id:
            missing.append("R2 Access Key ID")
        if not self.secret_access_key:
            missing.append("R2 Secret Access Key")
        if not self.bucket:
            missing.append("R2 Bucket")
        if missing:
            raise ImageStorageError(f"R2 配置不完整：缺少 {'、'.join(missing)}")

    @property
    def endpoint(self) -> str:
        return self.s3_endpoint or f"https://{self.account_id}.r2.cloudflarestorage.com"

    def object_key(self, rel: str) -> str:
        safe_rel = _safe_relative_path(rel)
        return f"{self.prefix.rstrip('/')}/{safe_rel}"

    def _request(
        self,
        method: str,
        key: str = "",
        *,
        query: dict[str, str] | None = None,
        body: bytes = b"",
        extra_headers: dict[str, str] | None = None,
        timeout: float = 10.0,
    ):
        object_path = f"/{quote(self.bucket, safe='-_.~')}"
        if key:
            object_path += f"/{quote(key.lstrip('/'), safe='/~-_.')}"
        encoded_query = urlencode(sorted((query or {}).items()), quote_via=quote)
        now = datetime.now(UTC)
        amz_date = now.strftime("%Y%m%dT%H%M%SZ")
        date_stamp = now.strftime("%Y%m%d")
        payload_hash = _sha256_hex(body)
        host = urlsplit(self.endpoint).netloc
        headers = {
            "host": host,
            "x-amz-content-sha256": payload_hash,
            "x-amz-date": amz_date,
        }
        if extra_headers:
            headers.update({key.lower(): str(value).strip() for key, value in extra_headers.items()})
        sorted_headers = sorted((key.lower(), " ".join(value.split())) for key, value in headers.items())
        canonical_headers = "".join(f"{key}:{value}\n" for key, value in sorted_headers)
        signed_headers = ";".join(key for key, _ in sorted_headers)
        canonical_request = "\n".join([
            method.upper(),
            object_path,
            encoded_query,
            canonical_headers,
            signed_headers,
            payload_hash,
        ])
        scope = f"{date_stamp}/{self.region}/s3/aws4_request"
        string_to_sign = "\n".join([
            "AWS4-HMAC-SHA256",
            amz_date,
            scope,
            _sha256_hex(canonical_request.encode("utf-8")),
        ])
        k_date = _hmac_sha256(("AWS4" + self.secret_access_key).encode("utf-8"), date_stamp)
        k_region = hmac.new(k_date, self.region.encode("utf-8"), hashlib.sha256).digest()
        k_service = hmac.new(k_region, b"s3", hashlib.sha256).digest()
        k_signing = hmac.new(k_service, b"aws4_request", hashlib.sha256).digest()
        signature = hmac.new(k_signing, string_to_sign.encode("utf-8"), hashlib.sha256).hexdigest()
        headers["authorization"] = (
            "AWS4-HMAC-SHA256 "
            f"Credential={self.access_key_id}/{scope}, "
            f"SignedHeaders={signed_headers}, Signature={signature}"
        )
        url = f"{self.endpoint}{object_path}"
        if encoded_query:
            url = f"{url}?{encoded_query}"
        if self._pool is not None:
            resp = self._pool.request(
                method.upper(),
                url,
                body=body,
                headers=headers,
                timeout=urllib3.Timeout(connect=min(5.0, float(timeout)), read=float(timeout)),
            )
            return _PoolHTTPResponse(int(resp.status), bytes(resp.data or b""))
        return self.session.request(method.upper(), url, headers=headers, data=body, timeout=timeout)

    def test(self) -> dict[str, object]:
        self.validate()
        response = self._request("GET", query={"list-type": "2", "max-keys": "1"}, timeout=30.0)
        if response.status_code >= 400:
            detail = str(getattr(response, "text", "") or "").strip().replace("\n", " ")[:200]
            raise ImageStorageError(f"连接 R2 失败：HTTP {response.status_code}{f'：{detail}' if detail else ''}")
        return {"ok": True, "status": int(response.status_code)}

    def put(self, rel: str, payload: bytes, content_type: str = "image/png") -> str:
        self.validate()
        response = self._request(
            "PUT",
            self.object_key(rel),
            body=payload,
            extra_headers={"content-type": content_type, "cache-control": "no-store, max-age=0"},
        )
        if response.status_code < 200 or response.status_code >= 300:
            raise ImageStorageError(f"R2 图片上传失败：HTTP {response.status_code}")
        return self.object_key(rel)

    def get(self, rel: str) -> bytes:
        self.validate()
        response = self._request("GET", self.object_key(rel), timeout=60.0)
        if response.status_code >= 400:
            raise ImageStorageError(f"R2 图片读取失败：HTTP {response.status_code}")
        return bytes(response.content or b"")

    def delete(self, rel: str) -> bool:
        self.validate()
        response = self._request("DELETE", self.object_key(rel), timeout=30.0)
        if response.status_code not in {200, 202, 204, 404}:
            raise ImageStorageError(f"R2 图片删除失败：HTTP {response.status_code}")
        return response.status_code != 404

    def close(self) -> None:
        if self._pool is not None:
            self._pool.clear()
        if self.session is not None:
            self.session.close()
