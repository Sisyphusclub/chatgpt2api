import io
import json
import unittest
from unittest.mock import Mock, PropertyMock, patch

from PIL import Image

from services import openai_backend_api as api
from services.account_service import AccountService


class FakeStorage:
    def __init__(self, accounts):
        self.accounts = list(accounts)

    def load_accounts(self):
        return [dict(a) for a in self.accounts]

    def save_accounts(self, accounts):
        self.accounts = [dict(a) for a in accounts]


def make_png_bytes(size=(64, 64)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color=(12, 34, 56)).save(buf, format="PNG")
    return buf.getvalue()


class P1PerfOptTests(unittest.TestCase):
    def test_list_accounts_json_bytes_caches_and_invalidates(self):
        accts = [
            {"access_token": f"tok-{i}", "email": f"u{i}@example.com", "quota": 10, "status": "正常"}
            for i in range(5)
        ]
        with patch.object(AccountService, "_restore_upload_limits_from_logs"):
            svc = AccountService(FakeStorage(accts))

        b1 = svc.list_accounts_json_bytes()
        b2 = svc.list_accounts_json_bytes()
        self.assertIs(b1, b2)  # exact cached bytes object reused
        parsed = json.loads(b1.decode("utf-8"))
        self.assertEqual(len(parsed["items"]), 5)
        self.assertEqual(parsed["items"][0]["image_inflight"], 0)

        # Inflight change invalidates cache immediately
        tok = svc._acquire_next_candidate_token()
        b3 = svc.list_accounts_json_bytes()
        self.assertIsNot(b3, b1)
        parsed3 = json.loads(b3.decode("utf-8"))
        by_tok = {item["access_token"]: item["image_inflight"] for item in parsed3["items"]}
        self.assertEqual(by_tok[tok], 1)

        # Release returns to inflight=0
        svc.release_image_slot(tok)
        b4 = svc.list_accounts_json_bytes()
        parsed4 = json.loads(b4.decode("utf-8"))
        self.assertTrue(all(item["image_inflight"] == 0 for item in parsed4["items"]))

    def test_normalize_image_upload_skips_pixel_load_when_in_bounds(self):
        small_png = make_png_bytes((64, 64))
        with patch.object(Image.Image, "load", side_effect=AssertionError("should not decode pixels for small image")):
            out_bytes, mime, w, h = api.OpenAIBackendAPI._normalize_image_upload(small_png, "ref.png")
        self.assertEqual(out_bytes, small_png)
        self.assertEqual(mime, "image/png")
        self.assertEqual((w, h), (64, 64))

        # Oversized image DOES resize and load properly
        big_png = make_png_bytes((api.IMAGE_UPLOAD_MAX_EDGE + 100, 100))
        out_big, mime_big, w_big, h_big = api.OpenAIBackendAPI._normalize_image_upload(big_png, "big.png")
        self.assertLessEqual(w_big, api.IMAGE_UPLOAD_MAX_EDGE)
        self.assertEqual(mime_big, "image/jpeg")

    def test_put_image_upload_reuses_direct_session_across_multiple_images(self):
        backend = api.OpenAIBackendAPI.__new__(api.OpenAIBackendAPI)
        backend.base_url = "https://chatgpt.com"
        backend.user_agent = "ua"
        backend.fp = {"impersonate": "chrome"}
        backend.direct_egress = True
        backend.image_proxy_url = ""
        backend._direct_upload_session = None
        backend.session = Mock()

        fake_direct = Mock()
        fake_resp = Mock(status_code=200, text="ok")
        fake_direct.put.return_value = fake_resp

        with (
            patch.object(api.requests, "Session", return_value=fake_direct) as session_cls,
            patch.object(type(api.config), "image_upload_direct_first", new_callable=PropertyMock, return_value=True),
        ):
            for i in range(4):
                backend._put_image_upload(f"https://files.oaiusercontent.com/blob-{i}", b"abc", "image/png")
            # Created ONCE, reused across all 4 uploads!
            session_cls.assert_called_once()
            self.assertEqual(fake_direct.put.call_count, 4)
            fake_direct.close.assert_not_called()

        backend.close()
        fake_direct.close.assert_called_once()

    def test_download_image_bytes_reuses_main_session_when_direct_egress(self):
        backend = api.OpenAIBackendAPI.__new__(api.OpenAIBackendAPI)
        backend.direct_egress = True
        backend.fp = {"impersonate": "chrome"}
        backend._image_phase_seconds = {}
        backend._image_phase_step = ""
        backend._image_phase_started = 0.0
        backend.session = Mock()
        backend.session.headers = {"Authorization": "Bearer tok"}
        backend.session.get.return_value = Mock(status_code=200, content=b"img-bytes", text="")

        with (
            patch.object(api.requests, "Session", side_effect=AssertionError("must not create extra Session when direct_egress=True")),
            patch.object(type(api.config), "image_download_direct_first", new_callable=PropertyMock, return_value=True),
        ):
            imgs = backend.download_image_bytes(["https://chatgpt.com/backend-api/estuary/content?id=file_1"])

        self.assertEqual(imgs, [b"img-bytes"])
        backend.session.get.assert_called_once()


if __name__ == "__main__":
    unittest.main()
