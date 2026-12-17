"""Optional group-scoped R2 storage layered onto the deployed stable image.

Account selection, remote validation, concurrency and proxy code stay in the base image.
Upload failures return the existing local storage result.
"""
from __future__ import annotations

import json
import os
import io
import re
import sqlite3
import time
import uuid
from contextvars import ContextVar
from pathlib import Path
from threading import Lock, Thread
from urllib.parse import quote

from fastapi import HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import Response
from PIL import Image

from services.config import DATA_DIR, config
from services.image_storage_service import image_storage_service
from services.r2_client import R2ImageClient
from utils.log import logger

TARGET_GROUP = os.getenv('CHATGPT2API_R2_TARGET_GROUP', '').strip()
GROUP = ContextVar('r2_image_storage_group', default='')
EGRESS_LANE = ContextVar('group_egress_lane', default='')
EGRESS_SEQUENCE = ContextVar('group_egress_sequence', default=0)
_EGRESS_ASSIGN_LOCK = Lock()
_EGRESS_ASSIGN_SEQUENCE = 0
_CANARY_PATHS = {
    '/v1/images/generations', '/v1/images/edits',
    '/v1/chat/completions', '/v1/responses', '/v1/messages',
}
_ERROR_BODY_LIMIT = 16 * 1024


def _egress_error_code(status, body, complete, overflow):
    # Inspect only bounded error responses. Never retain or log prompts,
    # messages, image payloads, or arbitrary upstream error-code strings.
    if status < 400:
        return ''
    if not complete or overflow:
        return 'unclassified'
    try:
        value = json.loads(body)
    except (ValueError, UnicodeDecodeError):
        return 'unclassified'
    error = value.get('error') if isinstance(value, dict) else None
    code = error.get('code') if isinstance(error, dict) else None
    if code == 'content_policy_violation':
        return code
    return 'other_error' if isinstance(code, str) and code else 'unclassified'


def _direct_percentage():
    raw = (
        os.getenv('CHATGPT2API_GROUP_DIRECT_PERCENT')
        or os.getenv('CHATGPT2API_DIRECT_EGRESS_PERCENT')
        or '0'
    )
    try:
        return max(0, min(100, int(raw)))
    except (TypeError, ValueError):
        return 0


def _assign_egress_lane(group, path):
    global _EGRESS_ASSIGN_SEQUENCE
    if not TARGET_GROUP or group != TARGET_GROUP or path not in _CANARY_PATHS:
        return '', 0
    percentage = _direct_percentage()
    with _EGRESS_ASSIGN_LOCK:
        _EGRESS_ASSIGN_SEQUENCE += 1
        sequence = _EGRESS_ASSIGN_SEQUENCE
    if percentage <= 0:
        return 'proxy_pool', sequence
    if percentage >= 100:
        return 'direct', sequence
    # Bresenham-style weighted round robin: exactly the configured share over
    # each 100 qualifying requests, with the request's decision kept in context.
    direct = (sequence * percentage // 100) != ((sequence - 1) * percentage // 100)
    return ('direct' if direct else 'proxy_pool'), sequence
DB = DATA_DIR / 'r2_stable_images.db'
DEFAULT_RETENTION_HOURS = 3


class R2GroupMiddleware:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope['type'] != 'http':
            return await self.app(scope, receive, send)
        raw = dict(scope.get('headers', [])).get(b'x-image-storage-group', b'')
        try:
            group = raw.decode('utf-8').strip()
        except UnicodeDecodeError:
            group = ''
        path = str(scope.get('path') or '')
        lane, sequence = _assign_egress_lane(group, path)
        token = GROUP.set(group)
        lane_token = EGRESS_LANE.set(lane)
        sequence_token = EGRESS_SEQUENCE.set(sequence)
        started = time.monotonic()
        scope["image_request_started"] = started
        response_status = None
        raised = None
        error_body = bytearray()
        error_body_complete = False
        error_body_overflow = False

        async def tracked_send(message):
            nonlocal response_status, error_body_complete, error_body_overflow
            if message.get('type') == 'http.response.start':
                response_status = int(message.get('status') or 0)
            elif message.get('type') == 'http.response.body' and (response_status or 0) >= 400:
                body = message.get('body', b'')
                if not error_body_overflow:
                    if len(error_body) + len(body) > _ERROR_BODY_LIMIT:
                        error_body_overflow = True
                        error_body.clear()
                    else:
                        error_body.extend(body)
                error_body_complete = not message.get('more_body', False)
            await send(message)

        try:
            if lane:
                logger.info({
                    'event': 'image_egress_canary_assignment',
                    'group': TARGET_GROUP,
                    'route': lane,
                    'sequence': sequence,
                    'direct_percent': _direct_percentage(),
                    'path': path,
                })
            await self.app(scope, receive, tracked_send if lane else send)
        except BaseException as exc:
            raised = type(exc).__name__
            raise
        finally:
            if lane:
                error_code = _egress_error_code(response_status or 0, error_body,
                                                error_body_complete, error_body_overflow)
                logger.info({
                    'event': 'image_egress_canary_result',
                    'group': TARGET_GROUP,
                    'route': lane,
                    'path': path,
                    'sequence': sequence,
                    'status': response_status or 0,
                    'outcome': 'exception' if raised else 'response',
                    'exception_type': raised or '',
                    'metric_schema': 2,
                    'error_code': error_code,
                    'policy_rejection': not raised and response_status == 400
                                        and error_code == 'content_policy_violation',
                    'elapsed_ms': round((time.monotonic() - started) * 1000, 1),
                })
            EGRESS_LANE.reset(lane_token)
            EGRESS_SEQUENCE.reset(sequence_token)
            GROUP.reset(token)


def settings():
    # Read raw storage fields: the stable version intentionally does not know R2.
    value = config.data.get('image_storage', {})
    return dict(value) if isinstance(value, dict) else {}


def enabled():
    value = settings()
    return bool(TARGET_GROUP) and value.get('r2_stable_enabled') is True and TARGET_GROUP in value.get('r2_groups', [])


def retention_seconds():
    """Return the configured R2 retention window for newly tracked objects.

    Keep this setting scoped to the R2 extension.  The legacy local image
    storage policy is unchanged.  Invalid or missing values use the safe
    three-hour default.
    """
    try:
        hours = int(settings().get('r2_retention_hours', DEFAULT_RETENTION_HOURS))
    except (TypeError, ValueError):
        hours = DEFAULT_RETENTION_HOURS
    return max(1, hours) * 3600


def connect():
    conn = sqlite3.connect(DB, timeout=5)
    conn.row_factory = sqlite3.Row
    conn.execute('PRAGMA busy_timeout=5000')
    return conn


def initialize():
    with connect() as conn:
        conn.execute('''CREATE TABLE IF NOT EXISTS images (
            id TEXT PRIMARY KEY, rel TEXT NOT NULL, created REAL NOT NULL,
            expires REAL NOT NULL, size INTEGER NOT NULL)''')
        conn.execute('CREATE INDEX IF NOT EXISTS images_expiry ON images(expires)')


def save_image(payload: bytes, base_url: str | None = None):
    if os.environ.get('CHATGPT2API_LOCAL_OBJECT_STORAGE') == '1':
        from services.local_object_storage import save_image as save_local_object
        return save_local_object(payload)
    if not TARGET_GROUP or GROUP.get() != TARGET_GROUP or not enabled():
        return image_storage_service.save(payload, base_url).url
    client = None
    uploaded = False
    ident = uuid.uuid4().hex
    try:
        with Image.open(io.BytesIO(payload)) as image:
            image_format = str(image.format or '').upper()
    except Exception:
        image_format = 'PNG'
    extension, content_type = {
        'PNG': ('.png', 'image/png'),
        'JPEG': ('.jpg', 'image/jpeg'),
        'WEBP': ('.webp', 'image/webp'),
        'GIF': ('.gif', 'image/gif'),
    }.get(image_format, ('.png', 'image/png'))
    rel = time.strftime('stable/%Y/%m/%d/', time.gmtime()) + ident + extension
    try:
        client = R2ImageClient(settings())
        client.put(rel, payload, content_type=content_type)
        uploaded = True
        now = time.time()
        with connect() as conn:
            conn.execute('INSERT INTO images VALUES (?,?,?,?,?)',
                         (ident, rel, now, now + retention_seconds(), len(payload)))
        logger.info({'event': 'r2_image_saved', 'id': ident, 'bytes': len(payload), 'group': TARGET_GROUP})
        # Use the R2 bucket's custom domain directly; never proxy public image traffic
        # through the generation server. The bucket must have this domain attached.
        base = str(
            settings().get('r2_public_base_url')
            or os.getenv('CHATGPT2API_R2_PUBLIC_BASE_URL')
            or ''
        ).rstrip('/')
        if not base:
            raise RuntimeError('r2_public_base_url is not configured')
        return base + '/' + quote(client.object_key(rel), safe='/~-_.')
    except Exception as exc:
        logger.warning({'event': 'r2_upload_fallback_local', 'error_type': type(exc).__name__})
        # If metadata persistence failed after upload, remove the untracked object.
        if client is not None and uploaded:
            try:
                client.delete(rel)
            except Exception:
                logger.warning({'event': 'r2_orphan_cleanup_failed', 'id': ident})
        return image_storage_service.save(payload, base_url).url
    finally:
        if client is not None:
            client.close()


def load_image(ident: str, head: bool = False):
    if not re.fullmatch(r'[0-9a-f]{32}', ident):
        raise HTTPException(status_code=404, detail='image not found')
    with connect() as conn:
        row = conn.execute('SELECT * FROM images WHERE id=?', (ident,)).fetchone()
    if row is None or row['expires'] <= time.time():
        raise HTTPException(status_code=404, detail='image expired or not found')
    ttl = max(0, min(300, int(row['expires'] - time.time())))
    headers = {'Cache-Control': f'public, max-age={ttl}', 'Content-Length': str(row['size'])}
    if head:
        return Response(content=b'', media_type='image/png', headers=headers)
    client = R2ImageClient(settings())
    try:
        payload = client.get(row['rel'])
    finally:
        client.close()
    return Response(payload, media_type='image/png', headers=headers)


def install_r2_routes(app):
    @app.api_route('/images/r2-stable/{ident}.png', methods=['GET', 'HEAD'], include_in_schema=False)
    async def get_r2_image(ident: str, request: Request):
        return await run_in_threadpool(load_image, ident, request.method == 'HEAD')


def cleanup_expired():
    with connect() as conn:
        rows = conn.execute('SELECT id,rel FROM images WHERE expires<=? LIMIT 1000', (time.time(),)).fetchall()
    if not rows:
        return 0
    client = R2ImageClient(settings())
    removed = 0
    try:
        for row in rows:
            try:
                client.delete(row['rel'])
                with connect() as conn:
                    conn.execute('DELETE FROM images WHERE id=?', (row['id'],))
                removed += 1
            except Exception as exc:
                logger.warning({'event': 'r2_expiry_delete_failed', 'error_type': type(exc).__name__})
                break  # Retry next cycle without hammering an unavailable service.
    finally:
        client.close()
    return removed


def start_cleanup(stop_event):
    initialize()

    def run():
        while not stop_event.is_set():
            try:
                removed = cleanup_expired()
                if removed:
                    logger.info({'event': 'r2_expired_deleted', 'count': removed})
            except Exception as exc:
                logger.warning({'event': 'r2_cleanup_failed', 'error_type': type(exc).__name__})
            stop_event.wait(60)

    Thread(target=run, name='r2-expiry-cleanup', daemon=True).start()
