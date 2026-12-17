import io
import json
import os
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from services import local_object_storage
from services.account_service import AccountService
from services.log_service import LogService
from services.r2_client import R2ImageClient
from services.storage.json_storage import JSONStorageBackend


def make_png_bytes() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (4, 4), color=(10, 20, 30)).save(buf, format="PNG")
    return buf.getvalue()


class P0PerfOptTests(unittest.TestCase):
    def test_json_storage_compact_save_and_lightweight_health_check(self):
        with tempfile.TemporaryDirectory() as tmp:
            accounts_path = Path(tmp) / "accounts.json"
            backend = JSONStorageBackend(accounts_path)
            payload = [{"access_token": f"tok-{i}", "email": f"u{i}@example.com", "quota": 10} for i in range(50)]
            backend.save_accounts(payload)

            raw = accounts_path.read_text(encoding="utf-8")
            self.assertNotIn("\n  ", raw)  # compact single-line JSON
            self.assertEqual(backend.load_accounts(), payload)

            # health_check must NOT call read_text on the whole file
            with patch.object(Path, "read_text", side_effect=AssertionError("read_text must not be called")):
                health = backend.health_check()
            self.assertEqual(health["status"], "healthy")
            self.assertTrue(health["file_exists"])

    def test_account_persistence_default_batch_and_immediate_flush(self):
        with tempfile.TemporaryDirectory() as tmp:
            backend = JSONStorageBackend(Path(tmp) / "accounts.json")
            save_calls = []
            orig_save = backend.save_accounts

            def counting_save(items):
                save_calls.append(len(items))
                orig_save(items)

            backend.save_accounts = counting_save
            with patch.object(AccountService, "_restore_upload_limits_from_logs"):
                svc = AccountService(backend)
            self.assertGreaterEqual(svc._PERSISTENCE_BATCH_SECONDS, 1.0)
            svc.start_persistence_worker(batch_seconds=2.0)
            try:
                for i in range(5):
                    svc.add_account_items([{"access_token": f"tok-{i}", "email": f"u{i}@example.com", "quota": 5}])
                # Should coalesce during the 2s batch window (0 writes so far)
                time.sleep(0.1)
                self.assertEqual(len(save_calls), 0)
                # Explicit flush_accounts must bypass batch wait immediately
                t0 = time.monotonic()
                svc.flush_accounts(timeout=5.0)
                self.assertLess(time.monotonic() - t0, 0.5)
                self.assertEqual(len(save_calls), 1)
                self.assertEqual(save_calls[0], 5)
            finally:
                svc.stop_persistence_worker(timeout=5.0)

    def test_local_object_storage_reuses_urllib3_keepalive_pool(self):
        connections = set()
        received = []

        class S3Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def do_PUT(self):
                connections.add(self.client_address)
                length = int(self.headers.get("Content-Length", "0"))
                body = self.rfile.read(length)
                received.append((self.path, self.headers.get("Content-Type"), len(body)))
                self.send_response(200)
                self.send_header("Content-Length", "0")
                self.end_headers()

            def log_message(self, *args):
                pass

        server = ThreadingHTTPServer(("127.0.0.1", 0), S3Handler)
        port = server.server_address[1]
        t = threading.Thread(target=server.serve_forever, daemon=True)
        t.start()
        png = make_png_bytes()
        env = {
            "LOCAL_IMAGE_S3_ENDPOINT": f"http://127.0.0.1:{port}",
            "LOCAL_IMAGE_S3_ACCESS_KEY": "ak",
            "LOCAL_IMAGE_S3_SECRET_KEY": "sk",
            "LOCAL_IMAGE_S3_BUCKET": "chatgpt2api-objects",
            "LOCAL_IMAGE_PUBLIC_BASE_URL": "https://cdn.example.com/chatgpt2api-objects",
        }
        try:
            local_object_storage.close_shared_client()
            with patch.dict(os.environ, env, clear=False):
                url1 = local_object_storage.save_image(png)
                url2 = local_object_storage.save_image(png)
                url3 = local_object_storage.save_image(png)
                shared = local_object_storage._shared_client()
                self.assertEqual(shared.transport, "urllib3")
            self.assertTrue(url1.startswith("https://cdn.example.com/chatgpt2api-objects/images/"))
            self.assertTrue(url2.endswith(".png"))
            self.assertTrue(url3.endswith(".png"))
            self.assertEqual(len(received), 3)
            # All 3 sequential PUTs should reuse the exact same Keep-Alive TCP socket!
            self.assertEqual(len(connections), 1)
        finally:
            local_object_storage.close_shared_client()
            server.shutdown()
            server.server_close()

    def test_r2_client_default_remains_curl_cffi(self):
        c = R2ImageClient({
            "r2_account_id": "acc",
            "r2_access_key_id": "ak",
            "r2_secret_access_key": "sk",
            "r2_bucket": "bkt",
        })
        try:
            self.assertEqual(c.transport, "curl_cffi")
            self.assertIsNotNone(c.session)
            self.assertIsNone(c._pool)
        finally:
            c.close()

    def test_log_service_async_batching_reverse_list_and_nonblocking_cleanup(self):
        with tempfile.TemporaryDirectory() as tmp:
            log_path = Path(tmp) / "logs.jsonl"
            svc = LogService(log_path, max_bytes=2048, batch_seconds=0.1, batch_size=32)
            svc.start_writer()
            try:
                for i in range(100):
                    svc.add("call", f"msg-{i}", {"seq": i})
                # list() flushes pending writes and reads in reverse newest-first order
                latest = svc.list(limit=5)
                self.assertEqual([item["detail"]["seq"] for item in latest], [99, 98, 97, 96, 95])

                # Simulate add() arriving concurrently while cleanup holds self._lock
                entered = threading.Event()
                release = threading.Event()
                orig_replace = os.replace

                def slow_replace(src, dst):
                    entered.set()
                    release.wait(timeout=2.0)
                    return orig_replace(src, dst)

                with patch("services.log_service.os.replace", side_effect=slow_replace):
                    cleaner = threading.Thread(target=svc.cleanup)
                    cleaner.start()
                    self.assertTrue(entered.wait(timeout=2.0))
                    # add() MUST NOT block while cleanup holds self._lock!
                    t0 = time.monotonic()
                    svc.add("call", "during-cleanup", {"seq": 9999})
                    self.assertLess(time.monotonic() - t0, 0.05)
                    release.set()
                    cleaner.join(timeout=3.0)
                    self.assertFalse(cleaner.is_alive())

                # Verify record added during cleanup was NOT lost across os.replace!
                after = svc.list(limit=3)
                self.assertEqual(after[0]["detail"]["seq"], 9999)
            finally:
                svc.stop_writer(timeout=5.0)


if __name__ == "__main__":
    unittest.main()
