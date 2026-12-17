import unittest
from unittest.mock import Mock, patch

from services import openai_backend_api as api
from services.protocol import conversation


UPSTREAM_TOOL_ERR = (
    "We experienced an error when generating images. Before doing anything else, "
    "please explicitly explain to the user that you were unable to generate images because of this. "
    "DO NOT UNDER ANY CIRCUMSTANCES retry generating images until a new request is given."
)


def make_tool_error_doc(*, include_tool_node=True, include_ref_file_id=True):
    code_text = (
        '{"size":"auto","n":1,"referenced_image_ids":["file_00000000111122223333444455556666"]}'
        if include_ref_file_id
        else '{"size":"auto","n":1,"prompt":"test"}'
    )
    mapping = {
        "root": {"parent": None, "children": ["u1"], "message": None},
        "u1": {
            "parent": "root",
            "children": ["c1"],
            "message": {"author": {"role": "user"}, "create_time": 100.0, "status": "finished_successfully"},
        },
        "c1": {
            "parent": "u1",
            "children": ["t1" if include_tool_node else "f1"],
            "message": {
                "author": {"role": "assistant"},
                "channel": "commentary",
                "recipient": "t2uay3k.sj1i4kz",
                "status": "finished_successfully",
                "end_turn": False,
                "create_time": 101.0,
                "content": {"content_type": "code", "text": code_text},
                "metadata": {
                    "is_complete": True,
                    "finish_details": {"type": "stop"},
                    "image_gen_estimated_duration_ms": 25000,
                },
            },
        },
    }
    if include_tool_node:
        mapping["t1"] = {
            "parent": "c1",
            "children": ["f1"],
            "message": {
                "author": {"role": "tool", "name": "t2uay3k.sj1i4kz"},
                "channel": "commentary",
                "recipient": "assistant",
                "status": "finished_successfully",
                "create_time": 110.0,
                "content": {"content_type": "text", "parts": [UPSTREAM_TOOL_ERR]},
                "metadata": {"is_error": True},
            },
        }
    mapping["f1"] = {
        "parent": "t1" if include_tool_node else "c1",
        "children": [],
        "message": {
            "author": {"role": "assistant"},
            "channel": "final",
            "recipient": "all",
            "status": "finished_successfully",
            "end_turn": True,
            "create_time": 112.0,
            "content": {"content_type": "text", "parts": ["抱歉，本次图片生成遇到了技术错误，未能成功生成图片。"]},
            "metadata": {"is_complete": True, "finish_details": {"type": "stop"}},
        },
    }
    return {
        "async_status": None,
        "current_node": "f1",
        "update_time": 112.0,
        "mapping": mapping,
    }


def make_personal_context_doc(*, ancestor_in_progress=True):
    return {
        "async_status": None,
        "current_node": "f1",
        "update_time": 115.0,
        "mapping": {
            "root": {"parent": None, "children": ["u1"], "message": None},
            "u1": {
                "parent": "root",
                "children": ["q1"],
                "message": {"author": {"role": "user"}, "create_time": 100.0, "status": "finished_successfully"},
            },
            "q1": {
                "parent": "u1",
                "children": ["th1"],
                "message": {
                    "author": {"role": "assistant"},
                    "channel": None,
                    "recipient": "q7dr546",
                    "status": "in_progress" if ancestor_in_progress else "finished_successfully",
                    "end_turn": None,
                    "create_time": 102.0,
                    "content": {"content_type": "code", "text": '{"query":"Find missing table"}'},
                    "metadata": {},
                },
            },
            "th1": {
                "parent": "q1",
                "children": ["f1"],
                "message": {
                    "author": {"role": "assistant"},
                    "channel": None,
                    "recipient": "all",
                    "status": "in_progress" if ancestor_in_progress else "finished_successfully",
                    "end_turn": False,
                    "create_time": 103.0,
                    "content": {"content_type": "thoughts", "parts": []},
                    "metadata": {},
                },
            },
            "f1": {
                "parent": "th1",
                "children": [],
                "message": {
                    "author": {"role": "assistant"},
                    "channel": "final",
                    "recipient": "all",
                    "status": "finished_successfully",
                    "end_turn": True,
                    "create_time": 115.0,
                    "content": {
                        "content_type": "text",
                        "parts": ["请补充基础提示词中的「全组图片卖点规划表」及被截断的部分，目前暂时不生成图片。"],
                    },
                    "metadata": {"is_complete": True, "finish_details": {"type": "stop"}},
                },
            },
        },
    }


class TerminalTurnFastFailTests(unittest.TestCase):
    def setUp(self):
        self.api_log = patch.object(api, "logger")
        self.conv_log = patch.object(conversation, "logger")
        self.api_log.start()
        self.conv_log.start()
        self.addCleanup(self.api_log.stop)
        self.addCleanup(self.conv_log.stop)

    def test_explicit_upstream_tool_error_exits_on_first_poll(self):
        backend = api.OpenAIBackendAPI.__new__(api.OpenAIBackendAPI)
        backend._get_conversation = Mock(return_value=make_tool_error_doc(include_tool_node=True))
        backend._query_backend_tasks = Mock(return_value=[])
        with patch.object(api.time, "sleep"):
            with self.assertRaises(api.ImageUpstreamToolError) as raised:
                backend._poll_image_results("conv-tool-err", timeout_secs=300.0)
        self.assertEqual(raised.exception.conversation_id, "conv-tool-err")
        backend._get_conversation.assert_called_once()

    def test_omitted_tool_node_after_image_tool_confirms_and_raises_upstream_tool_error(self):
        backend = api.OpenAIBackendAPI.__new__(api.OpenAIBackendAPI)
        doc = make_tool_error_doc(include_tool_node=False, include_ref_file_id=True)
        backend._get_conversation = Mock(return_value=doc)
        backend._query_backend_tasks = Mock(return_value=[])
        clock = [0.0]

        def fake_sleep(secs):
            clock[0] += secs

        with (
            patch.object(api.time, "monotonic", side_effect=lambda: clock[0]),
            patch.object(api.time, "sleep", side_effect=fake_sleep),
        ):
            with self.assertRaises(api.ImageUpstreamToolError) as raised:
                backend._poll_image_results("conv-omitted-tool", timeout_secs=300.0)
        self.assertEqual(raised.exception.conversation_id, "conv-omitted-tool")
        self.assertGreaterEqual(backend._get_conversation.call_count, 2)
        self.assertLess(clock[0], 25.0)

    def test_personal_context_non_image_final_reply_confirms_and_raises_no_image_reply(self):
        backend = api.OpenAIBackendAPI.__new__(api.OpenAIBackendAPI)
        doc = make_personal_context_doc(ancestor_in_progress=True)
        backend._get_conversation = Mock(return_value=doc)
        backend._query_backend_tasks = Mock(return_value=[])
        clock = [0.0]

        def fake_sleep(secs):
            clock[0] += secs

        with (
            patch.object(api.time, "monotonic", side_effect=lambda: clock[0]),
            patch.object(api.time, "sleep", side_effect=fake_sleep),
        ):
            with self.assertRaises(api.ImageNoImageFinalReplyError) as raised:
                backend._poll_image_results("conv-pc", timeout_secs=300.0)
        self.assertEqual(raised.exception.conversation_id, "conv-pc")
        self.assertIn("全组图片卖点规划表", str(raised.exception))
        self.assertGreaterEqual(backend._get_conversation.call_count, 2)
        self.assertLess(clock[0], 25.0)

    def test_active_tasks_or_async_status_or_leaked_json_preserves_polling(self):
        ready = make_personal_context_doc()
        ready["mapping"]["img1"] = {
            "parent": "f1",
            "children": [],
            "message": {
                "author": {"role": "tool", "name": "t2uay3k.sj1i4kz"},
                "content": {
                    "content_type": "multimodal_text",
                    "parts": [{"content_type": "image_asset_pointer", "asset_pointer": "file-service://file_00000000aabbccddeeff001122334455"}],
                },
                "metadata": {"async_task_type": "image_gen"},
            },
        }
        ready["mapping"]["f1"]["children"] = ["img1"]

        cases = [
            ("active_tasks", make_personal_context_doc(), [{"status": "running"}]),
            ("tasks_query_failed", make_personal_context_doc(), None),
            ("async_status_running", {**make_personal_context_doc(), "async_status": "in_progress"}, []),
            ("commentary_channel", make_personal_context_doc(), []),
            ("leaked_referenced_ids", make_personal_context_doc(), []),
            ("async_task_metadata", make_personal_context_doc(), []),
        ]
        cases[3][1]["mapping"]["f1"]["message"]["channel"] = "commentary"
        cases[4][1]["mapping"]["f1"]["message"]["content"]["parts"] = ['{"referenced_image_ids":["/mnt/data/a.png"]}']
        cases[5][1]["mapping"]["q1"]["message"]["metadata"]["async_task_type"] = "image_gen"

        for name, first_doc, tasks in cases:
            with self.subTest(name=name):
                backend = api.OpenAIBackendAPI.__new__(api.OpenAIBackendAPI)
                backend._get_conversation = Mock(side_effect=[first_doc, first_doc, first_doc, ready])
                if tasks is None:
                    backend._query_backend_tasks = Mock(side_effect=[RuntimeError("err"), RuntimeError("err"), RuntimeError("err"), []])
                else:
                    backend._query_backend_tasks = Mock(side_effect=[tasks, tasks, tasks, []])
                clock = [0.0]

                def fake_sleep(secs):
                    clock[0] += secs

                with (
                    patch.object(api.time, "monotonic", side_effect=lambda: clock[0]),
                    patch.object(api.time, "sleep", side_effect=fake_sleep),
                ):
                    files, _ = backend._poll_image_results("conv-keep-polling", timeout_secs=300.0)
                self.assertEqual(files, ["file_00000000aabbccddeeff001122334455"])
                self.assertEqual(backend._get_conversation.call_count, 4)

    def test_previous_turn_tool_error_does_not_fail_current_turn(self):
        doc = make_tool_error_doc(include_tool_node=True)
        doc["mapping"]["u2"] = {
            "parent": "f1",
            "children": ["a2"],
            "message": {"author": {"role": "user"}, "create_time": 200.0, "status": "finished_successfully"},
        }
        doc["mapping"]["f1"]["children"] = ["u2"]
        doc["mapping"]["a2"] = {
            "parent": "u2",
            "children": [],
            "message": {"author": {"role": "assistant"}, "status": "in_progress", "create_time": 201.0, "content": {"content_type": "text", "parts": [""]}, "metadata": {}},
        }
        doc["current_node"] = "a2"
        self.assertEqual(api.OpenAIBackendAPI._find_upstream_image_tool_error(doc), "")
        self.assertIsNone(api.OpenAIBackendAPI._completed_final_text_turn(doc))

    def test_generate_single_image_maps_upstream_tool_error_to_502_without_cooldown(self):
        accounts = Mock()
        accounts.get_available_access_token.return_value = "fixture-token"
        accounts.get_account.return_value = {"email": "a@example.com"}
        pool = Mock()
        backend = Mock()
        backend.resolve_conversation_image_urls.side_effect = api.ImageUpstreamToolError("conv-502", "技术错误")
        event = {"conversation_id": "conv-502", "tool_invoked": True, "turn_use_case": "image gen", "file_ids": [], "sediment_ids": []}
        with (
            patch.object(conversation, "_generate_via_native_image_api", return_value=None),
            patch.object(conversation, "account_service", accounts),
            patch.object(conversation, "get_image_proxy_pool", return_value=pool),
            patch.object(conversation, "OpenAIBackendAPI", return_value=backend),
            patch.object(conversation, "conversation_events", return_value=iter([event])),
            patch.object(conversation, "_get_detailed_error_from_tasks", return_value=""),
        ):
            with self.assertRaises(conversation.ImageGenerationError) as raised:
                req = conversation.ConversationRequest(model="gpt-image-2.6-sunburst", prompt="fixture", images=["img"])
                conversation._generate_single_image(req, 1, 1)
        self.assertEqual(raised.exception.status_code, 502)
        self.assertEqual(raised.exception.code, "upstream_image_generation_error")
        accounts.mark_image_result.assert_called_once_with("fixture-token", False)
        accounts.cooldown_image_account.assert_not_called()

    def test_generate_single_image_maps_non_image_final_reply_to_400_and_releases_slot(self):
        accounts = Mock()
        accounts.get_available_access_token.return_value = "fixture-token"
        accounts.get_account.return_value = {"email": "b@example.com"}
        pool = Mock()
        backend = Mock()
        backend.resolve_conversation_image_urls.side_effect = api.ImageNoImageFinalReplyError(
            "conv-400", "请补充基础提示词中的「全组图片卖点规划表」。"
        )
        event = {"conversation_id": "conv-400", "tool_invoked": True, "turn_use_case": "personal context", "file_ids": [], "sediment_ids": []}
        with (
            patch.object(conversation, "_generate_via_native_image_api", return_value=None),
            patch.object(conversation, "account_service", accounts),
            patch.object(conversation, "get_image_proxy_pool", return_value=pool),
            patch.object(conversation, "OpenAIBackendAPI", return_value=backend),
            patch.object(conversation, "conversation_events", return_value=iter([event])),
            patch.object(conversation, "_get_detailed_error_from_tasks", return_value=""),
        ):
            with self.assertRaises(conversation.ImageGenerationError) as raised:
                req = conversation.ConversationRequest(model="gpt-image-2.6-sunburst", prompt="fixture", images=["img"])
                conversation._generate_single_image(req, 1, 1)
        self.assertEqual(raised.exception.status_code, 400)
        self.assertEqual(raised.exception.code, "no_image_generated")
        self.assertIn("全组图片卖点规划表", str(raised.exception))
        accounts.release_image_slot.assert_called_once_with("fixture-token")
        accounts.mark_image_result.assert_not_called()
        accounts.cooldown_image_account.assert_not_called()


if __name__ == "__main__":
    unittest.main(verbosity=2)
