import unittest
from unittest.mock import Mock, patch

from services import openai_backend_api as api
from services.protocol import conversation


TOOL_MESSAGE = (
    "The user asked to edit or restore a specific existing image, "
    "but there is no usable image target in the conversation. Do not retry image generation. "
    "Tell the user to upload or identify the image before calling image_gen again."
)


def conversation_document(role="tool"):
    return {
        "current_node": "final",
        "mapping": {
            "user": {"message": {"author": {"role": "user"}}},
            "tool": {
                "parent": "user",
                "message": {
                    "author": {"role": role},
                    "channel": "commentary",
                    "recipient": "assistant",
                    "status": "finished_successfully",
                    "content": {"content_type": "text", "parts": [TOOL_MESSAGE]},
                },
            },
            "final": {
                "parent": "tool",
                "message": {"author": {"role": "assistant"}, "status": "in_progress"},
            },
        },
    }


class ImageSourceTests(unittest.TestCase):
    def test_terminal_tool_result_ends_polling(self):
        backend = api.OpenAIBackendAPI.__new__(api.OpenAIBackendAPI)
        backend._get_conversation = Mock(return_value=conversation_document())
        backend._query_backend_tasks = Mock(return_value=[])
        with patch.object(api.time, "sleep"):
            with self.assertRaises(api.ImageSourceRequiredError) as raised:
                backend._poll_image_results("fixture", detect_missing_edit_image=True)
        self.assertEqual(raised.exception.conversation_id, "fixture")
        backend._get_conversation.assert_called_once()

    def test_active_task_or_uploaded_image_preserves_polling(self):
        for enabled, tasks in ((False, []), (True, [{}]), (True, None)):
            with self.subTest(enabled=enabled, tasks=tasks):
                backend = api.OpenAIBackendAPI.__new__(api.OpenAIBackendAPI)
                ready = conversation_document()
                ready["mapping"]["final"]["message"]["content"] = {
                    "content_type": "multimodal_text",
                    "parts": [{"asset_pointer": "file-service://file-example1234"}],
                }
                backend._get_conversation = Mock(side_effect=[conversation_document(), ready, ready])
                backend._query_backend_tasks = Mock(return_value=tasks or [])
                if tasks is None:
                    backend._query_backend_tasks.side_effect = RuntimeError("Incomplete task response")
                with patch.object(api.time, "sleep"):
                    files, _ = backend._poll_image_results(
                        "fixture", detect_missing_edit_image=enabled,
                    )
                self.assertEqual(files, ["file-example1234"])
                self.assertGreaterEqual(backend._get_conversation.call_count, 2)

    def test_tool_text_from_previous_turn_or_assistant_does_not_match(self):
        self.assertFalse(api.OpenAIBackendAPI._conversation_requires_image_source(conversation_document("assistant")))
        doc = conversation_document()
        doc["mapping"]["user-new"] = {"parent": "tool", "message": {"author": {"role": "user"}}}
        doc["mapping"]["final"]["parent"] = "user-new"
        self.assertFalse(api.OpenAIBackendAPI._conversation_requires_image_source(doc))

    def test_completed_upload_request_matches_without_tool_message(self):
        doc = conversation_document()
        final_node = doc["mapping"]["final"]
        final_node["parent"] = "user"
        final_node["message"] = {
            "author": {"role": "assistant"},
            "channel": "final",
            "recipient": "all",
            "status": "finished_successfully",
            "end_turn": True,
            "metadata": {"is_complete": True, "finish_details": {"type": "stop"}},
            "content": {
                "content_type": "text",
                "parts": ["请重新上传需要修复的原始照片。目前无法读取到你所指的那张原图。"],
            },
        }
        self.assertTrue(api.OpenAIBackendAPI._conversation_requires_image_source(doc))
        final_node["message"]["end_turn"] = False
        self.assertFalse(api.OpenAIBackendAPI._conversation_requires_image_source(doc))
        final_node["message"]["end_turn"] = True
        final_node["message"]["content"]["parts"] = ["请重新上传原图。已生成新图片。"]
        self.assertFalse(api.OpenAIBackendAPI._conversation_requires_image_source(doc))

    def test_api_returns_400_and_releases_account_without_retry(self):
        accounts = Mock()
        accounts.get_available_access_token.return_value = "fixture-token"
        accounts.get_account.return_value = {}
        pool = Mock()
        backend = Mock()
        backend.resolve_conversation_image_urls.side_effect = api.ImageSourceRequiredError("fixture")
        event = {"conversation_id": "fixture", "tool_invoked": True, "turn_use_case": "image gen"}
        with (
            patch.object(conversation, "_generate_via_native_image_api", return_value=None),
            patch.object(conversation, "account_service", accounts),
            patch.object(conversation, "get_image_proxy_pool", return_value=pool),
            patch.object(conversation, "OpenAIBackendAPI", return_value=backend),
            patch.object(conversation, "conversation_events", return_value=iter([event])),
            patch.object(conversation, "_get_detailed_error_from_tasks", return_value=""),
        ):
            with self.assertRaises(conversation.ImageGenerationError) as raised:
                request = conversation.ConversationRequest(model="gpt-image-2", prompt="fixture")
                conversation._generate_single_image(request, 1, 1)
        self.assertEqual(raised.exception.status_code, 400)
        self.assertEqual(raised.exception.code, "image_required")
        self.assertEqual(raised.exception.param, "image")
        accounts.get_available_access_token.assert_called_once()
        accounts.release_image_slot.assert_called_once_with("fixture-token")
        accounts.mark_image_result.assert_not_called()
        accounts.cooldown_image_account.assert_not_called()
        backend.close.assert_called_once()
        pool.acquire.return_value.release.assert_called_once()
