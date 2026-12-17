import types
import unittest
from unittest.mock import patch

from services.openai_backend_api import ChatRequirements, OpenAIBackendAPI


class FakeResponse:
    def __init__(self, status_code: int, body: dict):
        self.status_code = status_code
        self._body = body
        self.text = str(body)
        self.headers = {}

    def json(self):
        return self._body


class PrepareConduitRetryTests(unittest.TestCase):
    def _make_api(self, responses):
        api = OpenAIBackendAPI.__new__(OpenAIBackendAPI)
        api.base_url = "https://chatgpt.com"
        api.calls = []
        resp_iter = iter(responses)

        class FakeSession:
            def post(self_inner, url, headers=None, json=None, timeout=None):
                api.calls.append(json["model"])
                return next(resp_iter)

        api.session = FakeSession()
        api._image_headers = lambda path, req: {}
        return api

    def test_gpt_image_2_retries_empty_conduit_on_same_account(self):
        api = self._make_api([
            FakeResponse(200, {"status": "ok", "conduit_token": None}),
            FakeResponse(200, {"status": "ok", "conduit_token": None}),
            FakeResponse(200, {"status": "ok", "conduit_token": "tok-ok"}),
        ])
        req = ChatRequirements(token="req-tok")
        with patch("services.openai_backend_api.time.sleep", return_value=None) as sleep_mock:
            tok = api._prepare_image_conversation("a cat", req, "gpt-image-2")
        self.assertEqual(tok, "tok-ok")
        self.assertEqual(api.calls, ["gpt-6", "gpt-6", "gpt-6"])
        self.assertEqual(sleep_mock.call_count, 2)

    def test_versioned_model_falls_back_to_gpt6_and_retries(self):
        api = self._make_api([
            FakeResponse(200, {"status": "ok", "conduit_token": None}),
            FakeResponse(200, {"status": "ok", "conduit_token": None}),
            FakeResponse(200, {"status": "ok", "conduit_token": "tok-26"}),
        ])
        req = ChatRequirements(token="req-tok")
        with patch("services.openai_backend_api.time.sleep", return_value=None) as sleep_mock:
            tok = api._prepare_image_conversation("a cat", req, "gpt-image-2.6-flare")
        self.assertEqual(tok, "tok-26")
        self.assertEqual(api.calls, ["gpt-image-2.6-flare", "gpt-6", "gpt-6"])
        # First fallback from versioned slug to gpt-6 is immediate; subsequent retries sleep.
        self.assertEqual(sleep_mock.call_count, 1)

    def test_exhausted_empty_conduit_raises_runtime_error(self):
        api = self._make_api([FakeResponse(200, {"status": "ok", "conduit_token": None}) for _ in range(10)])
        req = ChatRequirements(token="req-tok")
        with patch("services.openai_backend_api.time.sleep", return_value=None):
            with self.assertRaisesRegex(RuntimeError, "returned no conduit token"):
                api._prepare_image_conversation("a cat", req, "gpt-image-2")
        # 1 initial + 4 retries = 5 attempts
        self.assertEqual(len(api.calls), 5)


if __name__ == "__main__":
    unittest.main()
