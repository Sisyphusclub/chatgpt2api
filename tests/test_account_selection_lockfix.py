import threading
import time
import unittest
from datetime import datetime, timedelta, timezone
from unittest.mock import Mock, patch

from services.account_service import AccountService
from services.protocol import conversation


class FakeStorage:
    def __init__(self, accounts):
        self.accounts = list(accounts)

    def load_accounts(self):
        return [dict(a) for a in self.accounts]

    def save_accounts(self, accounts):
        self.accounts = [dict(a) for a in accounts]


def make_account(idx, *, quota=1, upload_cooldown_secs=0, status="正常", plan_type="free"):
    now = datetime.now(timezone.utc)
    acc = {
        "access_token": f"tok-{idx}",
        "refresh_token": f"rt-{idx}",
        "email": f"user{idx}@example.com",
        "user_id": f"uid-{idx}",
        "type": plan_type,
        "source_type": "oauth_login",
        "status": status,
        "quota": quota,
        "created_at": "2026-10-16 00:00:00",
    }
    if upload_cooldown_secs > 0:
        acc["image_upload_limit_seen_at"] = now.isoformat()
        acc["image_upload_cooldown_until"] = (now + timedelta(seconds=upload_cooldown_secs)).isoformat()
    return acc


def build_service(accounts):
    with patch.object(AccountService, "_restore_upload_limits_from_logs"):
        return AccountService(FakeStorage(accounts))


class AccountSelectionLockFixTests(unittest.TestCase):
    def test_saturated_upload_pool_respects_deadline_and_never_hangs(self):
        svc = build_service([make_account(1, quota=1), make_account(2, quota=5, upload_cooldown_secs=3600)])
        tok = svc._acquire_next_candidate_token(requires_image_upload=True)
        self.assertEqual(tok, "tok-1")

        t0 = time.monotonic()
        with self.assertRaises(RuntimeError) as ctx:
            svc._acquire_next_candidate_token(
                requires_image_upload=True,
                deadline=time.monotonic() + 0.15,
            )
        elapsed = time.monotonic() - t0
        self.assertEqual(str(ctx.exception), "no available image upload quota")
        self.assertLess(elapsed, 0.8)
        self.assertEqual(svc._image_slot_waiters, 0)
        self.assertEqual(svc._image_slot_waiters_by_key, {})

    def test_waiter_cap_fast_fails_and_keeps_health_lock_responsive(self):
        svc = build_service([make_account(1, quota=1)] + [make_account(i, quota=5, upload_cooldown_secs=3600) for i in range(2, 200)])
        svc._IMAGE_SLOT_MAX_WAITERS = 3
        svc._IMAGE_SLOT_WAIT_TIMEOUT_SECONDS = 2.0

        # Occupy the sole upload-capable slot
        self.assertEqual(svc._acquire_next_candidate_token(requires_image_upload=True), "tok-1")

        started = threading.Barrier(4)
        errors = []

        def waiter():
            started.wait()
            try:
                svc._acquire_next_candidate_token(requires_image_upload=True, deadline=time.monotonic() + 0.5)
            except RuntimeError as exc:
                errors.append(str(exc))

        threads = [threading.Thread(target=waiter) for _ in range(3)]
        for t in threads:
            t.start()
        started.wait()

        # Wait briefly until the 3 waiters enter wait()
        deadline = time.monotonic() + 1.0
        while svc._image_slot_waiters < 3 and time.monotonic() < deadline:
            time.sleep(0.01)
        self.assertEqual(svc._image_slot_waiters, 3)

        # 4th upload caller must fast-fail immediately without waiting
        t0 = time.monotonic()
        with self.assertRaises(RuntimeError) as ctx:
            svc._acquire_next_candidate_token(requires_image_upload=True, deadline=time.monotonic() + 5.0)
        self.assertEqual(str(ctx.exception), "no available image upload quota")
        self.assertLess(time.monotonic() - t0, 0.05)

        # Non-upload caller MUST still succeed immediately (isolation across filter keys!)
        t1 = time.monotonic()
        tok_no_upload = svc._acquire_next_candidate_token(requires_image_upload=False, deadline=time.monotonic() + 1.0)
        self.assertTrue(tok_no_upload.startswith("tok-"))
        self.assertNotEqual(tok_no_upload, "tok-1")
        self.assertLess(time.monotonic() - t1, 0.05)

        # get_stats() (used by /health) must remain fast
        t2 = time.monotonic()
        stats = svc.get_stats()
        self.assertEqual(stats["total"], 199)
        self.assertLess(time.monotonic() - t2, 0.05)

        for t in threads:
            t.join(timeout=2.0)
            self.assertFalse(t.is_alive())
        self.assertEqual(len(errors), 3)
        self.assertEqual(svc._image_slot_waiters, 0)

    def test_release_image_slot_wakes_waiter_promptly(self):
        svc = build_service([make_account(1, quota=1)])
        tok = svc._acquire_next_candidate_token(requires_image_upload=True)
        self.assertEqual(tok, "tok-1")

        got = []

        def waiter():
            got.append(svc._acquire_next_candidate_token(requires_image_upload=True, deadline=time.monotonic() + 3.0))

        t = threading.Thread(target=waiter)
        t.start()
        deadline = time.monotonic() + 1.0
        while svc._image_slot_waiters < 1 and time.monotonic() < deadline:
            time.sleep(0.005)
        self.assertEqual(svc._image_slot_waiters, 1)

        t0 = time.monotonic()
        svc.release_image_slot(tok)
        t.join(timeout=1.0)
        self.assertFalse(t.is_alive())
        self.assertEqual(got, ["tok-1"])
        self.assertLess(time.monotonic() - t0, 0.2)
        self.assertEqual(svc._image_slot_waiters, 0)

    def test_negative_cache_fast_fails_and_invalidates_on_update(self):
        svc = build_service([make_account(1, quota=5, upload_cooldown_secs=3600)])
        with self.assertRaises(RuntimeError) as ctx:
            svc._acquire_next_candidate_token(requires_image_upload=True)
        self.assertEqual(str(ctx.exception), "no available image upload quota")
        self.assertEqual(len(svc._empty_candidate_cache), 1)

        # Second call hits negative cache even without scanning
        with self.assertRaises(RuntimeError) as ctx2:
            svc._acquire_next_candidate_token(requires_image_upload=True)
        self.assertEqual(str(ctx2.exception), "no available image upload quota")

        # Clearing cooldown via update_account invalidates cache immediately
        svc.update_account("tok-1", {"image_upload_cooldown_until": None, "image_upload_limit_seen_at": None})
        self.assertEqual(len(svc._empty_candidate_cache), 0)
        tok = svc._acquire_next_candidate_token(requires_image_upload=True)
        self.assertEqual(tok, "tok-1")

    def test_refresh_access_token_fast_path_skips_refresh_lock(self):
        svc = build_service([make_account(1, quota=5)])
        with patch.object(svc, "_token_needs_refresh", return_value=False):
            svc._token_refresh_lock.acquire()
            try:
                result = []

                def caller():
                    result.append(svc.refresh_access_token("tok-1", force=False))

                t = threading.Thread(target=caller)
                t.start()
                t.join(timeout=0.5)
                self.assertFalse(t.is_alive(), "refresh_access_token blocked on _token_refresh_lock despite fresh token")
                self.assertEqual(result, ["tok-1"])
            finally:
                svc._token_refresh_lock.release()

    def test_conversation_maps_busy_and_passes_deadline(self):
        accounts = Mock()
        accounts.get_available_access_token.side_effect = RuntimeError("image accounts are busy")
        pool = Mock()
        with (
            patch.object(conversation, "_generate_via_native_image_api", return_value=None),
            patch.object(conversation, "account_service", accounts),
            patch.object(conversation, "get_image_proxy_pool", return_value=pool),
        ):
            with self.assertRaises(conversation.ImageGenerationError) as raised:
                req = conversation.ConversationRequest(model="gpt-image-2", prompt="hello")
                conversation._generate_single_image(req, 1, 1)
        self.assertEqual(raised.exception.status_code, 429)
        self.assertEqual(raised.exception.code, "image_accounts_busy")
        kwargs = accounts.get_available_access_token.call_args.kwargs
        self.assertIn("deadline", kwargs)
        self.assertIsNotNone(kwargs["deadline"])
        pool.acquire.return_value.release.assert_called_once()


if __name__ == "__main__":
    unittest.main()
