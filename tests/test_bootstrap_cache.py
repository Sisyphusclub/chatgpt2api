import importlib
import threading
import unittest
from unittest.mock import patch


class BootstrapCacheTests(unittest.TestCase):
    def test_bootstrap_cache_reuses_page(self):
        module = importlib.import_module("services.openai_backend_api")

        class Response:
            text = '<script src="/backend-api/sentinel/sdk.js"></script>'
            status_code = 200

        class Session:
            def __init__(self):
                self.calls = 0
                self.headers = {"Sec-Ch-Ua": "", "Sec-Ch-Ua-Mobile": "?0", "Sec-Ch-Ua-Platform": '"Windows"'}

            def get(self, *args, **kwargs):
                self.calls += 1
                return Response()

        with patch.object(module, "_bootstrap_cache", None), patch.object(module, "BOOTSTRAP_CACHE_TTL_SECS", 120.0):
            sessions = [Session(), Session()]
            clients = []
            for session in sessions:
                client = module.OpenAIBackendAPI.__new__(module.OpenAIBackendAPI)
                client.base_url = "https://chatgpt.com"
                client.session = session
                client.fp = {"impersonate": "chrome110", "sec-ch-ua": "", "sec-ch-ua-mobile": "?0", "sec-ch-ua-platform": '"Windows"'}
                client.user_agent = "test"
                clients.append(client)

            clients[0]._bootstrap()
            clients[1]._bootstrap()

            self.assertEqual(sessions[0].calls, 1)
            self.assertEqual(sessions[1].calls, 0)
            self.assertEqual(clients[0].pow_script_sources, clients[1].pow_script_sources)
            self.assertEqual(clients[0].pow_data_build, clients[1].pow_data_build)

    def test_bootstrap_cache_single_refresh_under_concurrency(self):
        module = importlib.import_module("services.openai_backend_api")

        class Response:
            text = '<script src="/backend-api/sentinel/sdk.js"></script>'
            status_code = 200

        class Session:
            def __init__(self):
                self.calls = 0
                self.headers = {"Sec-Ch-Ua": "", "Sec-Ch-Ua-Mobile": "?0", "Sec-Ch-Ua-Platform": '"Windows"'}

            def get(self, *args, **kwargs):
                self.calls += 1
                return Response()

        with patch.object(module, "_bootstrap_cache", None), patch.object(module, "BOOTSTRAP_CACHE_TTL_SECS", 120.0):
            sessions = [Session() for _ in range(8)]
            clients = []
            for session in sessions:
                client = module.OpenAIBackendAPI.__new__(module.OpenAIBackendAPI)
                client.base_url = "https://chatgpt.com"
                client.session = session
                client.fp = {"impersonate": "chrome110", "sec-ch-ua": "", "sec-ch-ua-mobile": "?0", "sec-ch-ua-platform": '"Windows"'}
                client.user_agent = "test"
                clients.append(client)

            threads = [threading.Thread(target=client._bootstrap) for client in clients]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join()

            self.assertEqual(sum(session.calls for session in sessions), 1)


if __name__ == "__main__":
    unittest.main()
