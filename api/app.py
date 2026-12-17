from __future__ import annotations

from contextlib import asynccontextmanager
from threading import Event
import sys
import anyio.to_thread

from fastapi import FastAPI, HTTPException
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

from api import accounts, ai, image_tasks, register, system
from api.errors import install_exception_handlers
from api.support import resolve_web_asset, start_limited_account_watcher
from services.account_service import account_service
from services.backup_service import backup_service
from services.config import config
from services.image_service import start_image_cleanup_scheduler
from services.image_storage_service import image_storage_service
from services import local_object_storage
from services.r2_group_storage import install_r2_routes, R2GroupMiddleware, start_cleanup
from services.log_service import log_service, start_log_cleanup_scheduler
from utils.log import logger


def create_app() -> FastAPI:
    app_version = config.app_version

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        # Keep CPU-heavy image workers from delaying short socket IO callbacks.
        sys.setswitchinterval(0.001)
        tokens = max(1, min(4000, int(config.data.get("api_threadpool_tokens", 2000))))
        anyio.to_thread.current_default_thread_limiter().total_tokens = tokens
        logger.info({"event": "api_threadpool_configured", "total_tokens": tokens, "thread_switch_interval_secs": sys.getswitchinterval()})
        stop_event = Event()
        start_cleanup(stop_event)
        logger.info({"event": "log_cleanup", **await run_in_threadpool(log_service.cleanup)})
        log_service.start_writer()
        log_cleanup_thread = start_log_cleanup_scheduler(stop_event)
        thread = start_limited_account_watcher(stop_event)
        cleanup_thread = start_image_cleanup_scheduler(stop_event)
        sync_thread = image_storage_service.start_async_worker(stop_event)
        backup_service.start()
        if image_storage_service.mode() != "async_webdav":
            config.cleanup_old_images()
        account_service.start_persistence_worker()
        try:
            yield
        finally:
            stop_event.set()
            try:
                log_cleanup_thread.join(timeout=1)
                thread.join(timeout=1)
                cleanup_thread.join(timeout=1)
                sync_thread.join(timeout=1)
                backup_service.stop()
            finally:
                try:
                    await run_in_threadpool(account_service.stop_persistence_worker)
                finally:
                    await run_in_threadpool(log_service.stop_writer)
                    local_object_storage.close_shared_client()

    app = FastAPI(title="chatgpt2api", version=app_version, lifespan=lifespan)
    install_exception_handlers(app)
    app.add_middleware(R2GroupMiddleware)
    install_r2_routes(app)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.include_router(ai.create_router())
    app.include_router(accounts.create_router())
    app.include_router(image_tasks.create_router())
    app.include_router(register.create_router())
    app.include_router(system.create_router(app_version))

    @app.api_route("/{full_path:path}", methods=["GET", "HEAD"], include_in_schema=False)
    async def serve_web(full_path: str):
        asset = resolve_web_asset(full_path)
        if asset is not None:
            return FileResponse(asset)
        if full_path.strip("/").startswith("_next/"):
            raise HTTPException(status_code=404, detail="Not Found")
        fallback = resolve_web_asset("")
        if fallback is None:
            raise HTTPException(status_code=404, detail="Not Found")
        return FileResponse(fallback)

    return app
