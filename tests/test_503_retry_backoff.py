"""Unit tests for upstream 502/503/504 retry, jittered backoff, and account protection."""

from __future__ import annotations

import base64
import io
import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from PIL import Image

from services import openai_backend_api as backend_mod
from services.protocol import conversation as conv_mod
from utils.helper import UpstreamHTTPError


def _tiny_png_b64() -> str:
    buf = io.BytesIO()
    Image.new("RGB", (8, 8), color=(100, 150, 200)).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


class _FakeResp:
    def __init__(self, status_code: int, payload=None, text: str = "", headers=None):
        self.status_code = status_code
        self._payload = payload
        self.text = text
        self.headers = headers or {}

    def json(self):
        if self._payload is None:
            raise ValueError("not json")
        return self._payload


class _FakeBudget:
    def __init__(self, remaining_val: float = 120.0):
        self.remaining_val = remaining_val
        self.deadline = 9999999999.0

    def remaining(self, maximum: float | None = None) -> float:
        if self.remaining_val <= 0:
            raise backend_mod.ImagePollTimeoutError("budget exhausted")
        if maximum is not None:
            return min(self.remaining_val, maximum)
        return self.remaining_val


class TestUpstream503Classification(unittest.TestCase):
    def test_matches_all_pre_submission_and_conversation_502_503_504(self):
        positives = [
            "/backend-api/files failed: status=503, body=reached concurrency limit",
            "/backend-api/files/file_000000008f0c820e89922eb4c4922a29/uploaded failed: status=503, body=reached concurrency limit",
            "chat_requirements_prepare failed: status=503, body=reached concurrency limit",
            "chat_requirements_finalize failed: status=503, body=reached concurrency limit",
            '/backend-api/files failed: status=503, body={"error": "Too many concurrent requests"}',
            "/backend-api/f/conversation/prepare failed: status=503, body=upstream connect error",
            "/backend-api/f/conversation failed: status=502, body=bad gateway",
            "/backend-api/f/conversation failed: status=504, body=timeout",
            "bootstrap failed: status=503, body=service unavailable",
        ]
        for msg in positives:
            with self.subTest(msg=msg):
                self.assertTrue(conv_mod.is_upstream_unavailable_error(msg))

    def test_does_not_match_non_retryable_errors(self):
        negatives = [
            "/backend-api/files failed: status=429, body=upload_protection_limit_exceeded",
            "/backend-api/files failed: status=401, body=token_expired",
            "/backend-api/files failed: status=403, body=cloudflare",
            "/backend-api/files failed: status=500, body=internal server error",
            "/backend-api/f/conversation/prepare returned no conduit token for model gpt-6",
            "Upstream completed the image request without producing an image.",
        ]
        for msg in negatives:
            with self.subTest(msg=msg):
                self.assertFalse(conv_mod.is_upstream_unavailable_error(msg))

    def test_concurrency_limit_detector_and_backoff_bounds(self):
        self.assertTrue(
            conv_mod.is_upstream_concurrency_limit_error(
                "/backend-api/files failed: status=503, body=reached concurrency limit"
            )
        )
        self.assertTrue(
            conv_mod.is_upstream_concurrency_limit_error(
                'chat_requirements_prepare failed: status=503, body={"error": "Too many concurrent requests"}'
            )
        )
        self.assertFalse(
            conv_mod.is_upstream_concurrency_limit_error(
                "/backend-api/files failed: status=502, body=bad gateway"
            )
        )
        b1 = conv_mod._upstream_unavailable_backoff_secs(1, concurrency_limited=True)
        b2 = conv_mod._upstream_unavailable_backoff_secs(2, concurrency_limited=True)
        self.assertGreaterEqual(b1, 0.65)
        self.assertLessEqual(b1, 1.35)
        self.assertGreaterEqual(b2, 1.3)
        self.assertLessEqual(b2, 2.7)


class TestBackendPreSubmissionRetry(unittest.TestCase):
    def _make_backend(self):
        api = backend_mod.OpenAIBackendAPI.__new__(backend_mod.OpenAIBackendAPI)
        api.base_url = "https://chatgpt.com"
        api.access_token = "tok_test"
        api.direct_egress = True
        api.image_proxy_url = ""
        api.image_request_budget = _FakeBudget(120.0)
        api.session = MagicMock()
        api._headers = lambda path, extra=None: {"Authorization": "Bearer tok_test"}
        api._image_headers = lambda path, req, conduit_token="", accept="*/*": {"Authorization": "Bearer tok_test"}
        api._image_model_slug = lambda model: "gpt-6"
        api.user_agent = "Mozilla/5.0"
        api.pow_script_sources = []
        api.pow_data_build = ""
        return api

    def test_uploaded_503_retries_without_reuploading_blob(self):
        api = self._make_backend()
        put_calls = []
        api._put_image_upload = lambda url, data, mime: put_calls.append(url)

        post_responses = [
            _FakeResp(503, text="reached concurrency limit"),
            _FakeResp(200, payload={"file_id": "file_abc", "upload_url": "https://blob.example/put"}),
            _FakeResp(503, text="reached concurrency limit"),
            _FakeResp(503, text="reached concurrency limit"),
            _FakeResp(200, payload={"status": "success"}),
        ]
        api.session.post.side_effect = post_responses

        sleeps = []
        with patch.object(backend_mod.time, "sleep", side_effect=sleeps.append):
            meta = api._upload_image(_tiny_png_b64(), "ref.png")

        self.assertEqual(meta["file_id"], "file_abc")
        self.assertEqual(len(put_calls), 1, "Blob upload must NOT be repeated when /uploaded returns 503")
        self.assertEqual(len(sleeps), 3)
        self.assertEqual(api.session.post.call_count, 5)
        # First retry for concurrency-limited 503 uses base 0.75 * [0.65, 1.35] => >= 0.48
        self.assertGreaterEqual(sleeps[0], 0.48)
        self.assertGreaterEqual(sleeps[2], 0.97)

    def test_chat_requirements_503_retries_full_prepare_and_finalize(self):
        api = self._make_backend()
        api.session.post.side_effect = [
            _FakeResp(200, payload={"prepare_token": "prep1"}),
            _FakeResp(503, text="reached concurrency limit"),
            _FakeResp(200, payload={"prepare_token": "prep2"}),
            _FakeResp(200, payload={"token": "final_tok", "so_token": "so1"}),
        ]

        sleeps = []
        with patch.object(backend_mod.time, "sleep", side_effect=sleeps.append), \
             patch.object(backend_mod, "build_legacy_requirements_token", return_value="p_tok"):
            req = api._get_chat_requirements()

        self.assertEqual(req.token, "final_tok")
        self.assertEqual(len(sleeps), 1)
        self.assertEqual(api.session.post.call_count, 4)

    def test_403_does_not_retry_and_exhausted_503_marks_flag(self):
        api = self._make_backend()
        api.session.post.side_effect = [_FakeResp(403, text="cloudflare")]
        with patch.object(backend_mod.time, "sleep") as sleep_mock:
            with self.assertRaises(UpstreamHTTPError) as ctx:
                api._run_with_transient_upstream_retry(
                    "/backend-api/files",
                    lambda: backend_mod.ensure_ok(api.session.post(), "/backend-api/files"),
                )
        self.assertEqual(ctx.exception.status_code, 403)
        sleep_mock.assert_not_called()

        api.session.post.side_effect = [
            _FakeResp(503, text="reached concurrency limit"),
            _FakeResp(503, text="reached concurrency limit"),
            _FakeResp(503, text="reached concurrency limit"),
        ]
        with patch.object(backend_mod.time, "sleep") as sleep_mock:
            with self.assertRaises(UpstreamHTTPError) as ctx:
                api._run_with_transient_upstream_retry(
                    "/backend-api/files",
                    lambda: backend_mod.ensure_ok(api.session.post(), "/backend-api/files"),
                    max_retries=2,
                )
        self.assertEqual(ctx.exception.status_code, 503)
        self.assertTrue(getattr(ctx.exception, "pre_submission_retries_exhausted", False))
        self.assertEqual(sleep_mock.call_count, 2)

    def test_budget_exhausted_raises_original_503_not_poll_timeout(self):
        api = self._make_backend()
        api.image_request_budget = _FakeBudget(0.0)
        with self.assertRaises(UpstreamHTTPError) as ctx:
            api._run_with_transient_upstream_retry(
                "/backend-api/files",
                lambda: (_ for _ in ()).throw(UpstreamHTTPError("/backend-api/files", 503, "reached concurrency limit")),
            )
        self.assertEqual(ctx.exception.status_code, 503)
        self.assertTrue(getattr(ctx.exception, "pre_submission_retries_exhausted", False))


class TestConversation503AccountProtectionAndRetry(unittest.TestCase):
    def _run_generate(self, stream_side_effects):
        req = conv_mod.ConversationRequest(
            model="gpt-image-2",
            prompt="a cat",
            n=1,
            images=[],
            response_format="url",
            size="1:1",
        )
        fake_account_service = MagicMock()
        fake_account_service.get_available_access_token.return_value = "tok_good"
        fake_account_service.get_account.return_value = {"email": "acct@example.com"}

        fake_backend_instance = MagicMock()
        fake_backend_instance.image_generation_submission_started = False
        fake_backend_instance._image_phase_seconds = {}

        calls = {"n": 0}

        def fake_stream(backend, request, index, total):
            idx = calls["n"]
            calls["n"] += 1
            effect = stream_side_effects[idx]
            if isinstance(effect, BaseException):
                raise effect
            yield from effect

        sleeps = []
        token_lane = conv_mod.EGRESS_LANE.set("direct")
        token_seq = conv_mod.EGRESS_SEQUENCE.set(999999)
        try:
            with patch.object(conv_mod, "account_service", fake_account_service), \
                 patch.object(conv_mod, "OpenAIBackendAPI", return_value=fake_backend_instance), \
                 patch.object(conv_mod, "stream_image_outputs", side_effect=fake_stream), \
                 patch.object(conv_mod, "_generate_via_native_image_api", return_value=None), \
                 patch.object(conv_mod.time, "sleep", side_effect=sleeps.append):
                try:
                    result = conv_mod._generate_single_image(req, 1, 1)
                    err = None
                except Exception as exc:
                    result = None
                    err = exc
        finally:
            conv_mod.EGRESS_LANE.reset(token_lane)
            conv_mod.EGRESS_SEQUENCE.reset(token_seq)
        return result, err, fake_account_service, sleeps, calls["n"]

    def test_503_retries_with_backoff_and_does_not_mark_account_failed(self):
        ok_output = [conv_mod.ImageOutput(kind="result", model="gpt-image-2", index=1, total=1, data=[{"url": "https://img/1.png"}])]
        err_503 = UpstreamHTTPError("/backend-api/files", 503, "reached concurrency limit")
        result, err, acct_svc, sleeps, attempts = self._run_generate([err_503, ok_output])

        self.assertIsNone(err)
        self.assertEqual(len(result), 1)
        self.assertEqual(attempts, 2)
        self.assertEqual(len(sleeps), 1)
        self.assertGreater(sleeps[0], 0.5)
        acct_svc.release_image_slot.assert_called_once_with("tok_good")
        # mark_image_result should ONLY have been called with True on final success, NEVER False
        acct_svc.mark_image_result.assert_called_once_with("tok_good", True)

    def test_exhausted_inner_503_limits_outer_retry_to_1_and_protects_account(self):
        err1 = UpstreamHTTPError("/backend-api/files", 503, "reached concurrency limit")
        setattr(err1, "pre_submission_retries_exhausted", True)
        err2 = UpstreamHTTPError("/backend-api/files", 503, "reached concurrency limit")
        setattr(err2, "pre_submission_retries_exhausted", True)

        result, err, acct_svc, sleeps, attempts = self._run_generate([err1, err2])

        self.assertIsNone(result)
        self.assertIsInstance(err, conv_mod.ImageGenerationError)
        self.assertEqual(err.status_code, 502)
        self.assertEqual(attempts, 2, "Outer loop must retry at most once when inner retries already exhausted")
        self.assertEqual(len(sleeps), 1)
        self.assertEqual(acct_svc.release_image_slot.call_count, 2)
        acct_svc.mark_image_result.assert_not_called()

    def test_non_503_error_still_marks_account_failed(self):
        err_500 = UpstreamHTTPError("/backend-api/files", 500, "internal error")
        result, err, acct_svc, sleeps, attempts = self._run_generate([err_500])

        self.assertIsNone(result)
        self.assertIsInstance(err, conv_mod.ImageGenerationError)
        self.assertEqual(attempts, 1)
        self.assertEqual(len(sleeps), 0)
        acct_svc.mark_image_result.assert_called_once_with("tok_good", False)


if __name__ == "__main__":
    unittest.main(verbosity=2)
