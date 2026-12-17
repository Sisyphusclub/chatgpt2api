import unittest
from unittest.mock import patch
from unittest.mock import Mock
from types import SimpleNamespace

from services.protocol.conversation import ImageResultBudget, ConversationRequest, stream_image_outputs, ImageGenerationError, ImageOutput, _generate_single_image
from services.openai_backend_api import ImageContentPolicyError, ImagePollTimeoutError, OpenAIBackendAPI


class ResultBudgetTest(unittest.TestCase):
    def test_streaming_time_reduces_poll_allowance(self):
        with patch('services.protocol.conversation.time.monotonic', side_effect=[100, 242]):
            budget = ImageResultBudget(300)
            self.assertEqual(budget.remaining(300), 158)

    def test_retry_does_not_reset_deadline(self):
        with patch('services.protocol.conversation.time.monotonic', side_effect=[100, 240, 350]):
            budget = ImageResultBudget(300)
            self.assertEqual(budget.remaining(300), 160)
            self.assertEqual(budget.remaining(300), 50)

    def test_backoff_stops_at_deadline(self):
        with patch('services.protocol.conversation.time.monotonic', side_effect=[100, 390, 400]), patch('services.protocol.conversation.time.sleep') as sleep:
            budget = ImageResultBudget(300)
            with self.assertRaises(ImagePollTimeoutError):
                budget.sleep(30)
            sleep.assert_called_once_with(10)

    def test_real_stream_handler_passes_remaining_budget_to_backend(self):
        backend = Mock()
        backend.resolve_conversation_image_urls.side_effect = ImagePollTimeoutError('no image')
        event = {'conversation_id': 'test-task', 'turn_use_case': 'image gen'}
        settings = SimpleNamespace(image_result_timeout_secs=300, image_poll_timeout_secs=300)
        with patch('services.protocol.conversation.config', settings), patch('services.protocol.conversation.time.monotonic', side_effect=[100, 242, 242]), patch('services.protocol.conversation.conversation_events', return_value=iter([event])), patch('services.protocol.conversation._get_detailed_error_from_tasks', return_value=''):
            with self.assertRaises(ImagePollTimeoutError):
                list(stream_image_outputs(backend, ConversationRequest(prompt='test', model='gpt-image-2')))
        self.assertEqual(backend.resolve_conversation_image_urls.call_args.kwargs['poll_timeout_secs'], 158)

    def test_task_check_consuming_poll_budget_skips_conversation_request(self):
        backend = OpenAIBackendAPI.__new__(OpenAIBackendAPI)
        clock = [100.0]

        def tasks(**kwargs):
            self.assertEqual(kwargs['timeout_secs'], 2.0)
            clock[0] += 2.0
            return []

        backend._query_backend_tasks = Mock(side_effect=tasks)
        backend._get_conversation = Mock()
        settings = SimpleNamespace(image_poll_interval_secs=1, image_poll_initial_wait_secs=0, image_settle_enabled=False)
        with patch('services.openai_backend_api.config', settings), patch('services.openai_backend_api.time.monotonic', side_effect=lambda: clock[0]):
            with self.assertRaises(ImagePollTimeoutError):
                backend._poll_image_results('test-task', timeout_secs=2)
        backend._get_conversation.assert_not_called()

    def test_skipped_mainline_timeout_is_not_content_policy(self):
        backend = OpenAIBackendAPI.__new__(OpenAIBackendAPI)
        error = ImagePollTimeoutError('timeout')
        error.task_error = '{"skipped_mainline":true}'
        backend._poll_image_results = Mock(side_effect=error)
        with self.assertRaises(ImagePollTimeoutError):
            backend.resolve_conversation_image_urls('test-task', [], [])

    def test_explicit_policy_error_still_preserved(self):
        backend = OpenAIBackendAPI.__new__(OpenAIBackendAPI)
        error = ImagePollTimeoutError('timeout')
        error.task_error = 'Image generation blocked by content policy'
        backend._poll_image_results = Mock(side_effect=error)
        with self.assertRaises(ImageContentPolicyError):
            backend.resolve_conversation_image_urls('test-task', [], [])

    def _run_message_output(self, message):
        accounts = Mock()
        accounts.get_available_access_token.return_value = 'fake-test-token'
        accounts.get_account.return_value = {}
        lease = Mock()
        pool = Mock()
        pool.acquire.return_value = lease
        output = ImageOutput(kind='message', model='gpt-image-2', index=1, total=1,
                             text=message, conversation_id='test-task')
        with patch('services.protocol.conversation.account_service', accounts), \
                patch('services.protocol.conversation.get_image_proxy_pool', return_value=pool), \
                patch('services.protocol.conversation.OpenAIBackendAPI') as backend_class, \
                patch('services.protocol.conversation.stream_image_outputs', return_value=iter([output])) as stream:
            with self.assertRaises(ImageGenerationError) as error:
                _generate_single_image(ConversationRequest(prompt='blue cup', model='gpt-image-2',
                                                           message_as_error=True), 1, 1)
            stream.assert_called_once()
            backend_class.return_value.close.assert_called_once()
        lease.release.assert_called_once()
        accounts.mark_image_result.assert_called_once_with('fake-test-token', False)
        return error.exception

    def test_inline_skipped_mainline_is_upstream_error_without_resubmission(self):
        error = self._run_message_output('{"skipped_mainline":true}')
        self.assertEqual((error.status_code, error.error_type, error.code),
                         (502, 'server_error', 'upstream_image_task_error'))

    def test_inline_explicit_policy_error_is_preserved(self):
        error = self._run_message_output('Image generation blocked by content policy')
        self.assertEqual((error.status_code, error.error_type, error.code),
                         (400, 'invalid_request_error', 'content_policy_violation'))

    def test_generic_upstream_message_is_not_a_policy_violation(self):
        error = self._run_message_output('Temporary internal task failure')
        self.assertEqual((error.status_code, error.code), (502, 'upstream_image_task_error'))

    def test_ready_sse_image_skips_redundant_result_poll(self):
        backend = OpenAIBackendAPI.__new__(OpenAIBackendAPI)
        backend._resolve_image_urls = Mock(return_value=['https://example.invalid/result'])
        backend._poll_image_results = Mock()
        settings = SimpleNamespace(image_check_before_hit_enabled=False, image_settle_enabled=False,
                                   image_poll_timeout_secs=300)
        with patch('services.openai_backend_api.config', settings):
            result = backend.resolve_conversation_image_urls('test-task', ['file-result'], [])
        self.assertEqual(result, ['https://example.invalid/result'])
        backend._poll_image_results.assert_not_called()

    def test_not_yet_ready_sse_image_falls_back_to_existing_task_poll(self):
        backend = OpenAIBackendAPI.__new__(OpenAIBackendAPI)
        backend._resolve_image_urls = Mock(side_effect=[[], ['https://example.invalid/result']])
        backend._poll_image_results = Mock(return_value=(['file-result'], []))
        settings = SimpleNamespace(image_check_before_hit_enabled=False, image_settle_enabled=False,
                                   image_poll_timeout_secs=300)
        with patch('services.openai_backend_api.config', settings):
            result = backend.resolve_conversation_image_urls('test-task', ['file-result'], [])
        self.assertEqual(result, ['https://example.invalid/result'])
        backend._poll_image_results.assert_called_once()

    def test_missing_sse_image_ids_still_poll_for_actual_result(self):
        backend = OpenAIBackendAPI.__new__(OpenAIBackendAPI)
        backend._resolve_image_urls = Mock(return_value=['https://example.invalid/result'])
        backend._poll_image_results = Mock(return_value=(['file-result'], []))
        settings = SimpleNamespace(image_check_before_hit_enabled=False, image_settle_enabled=False,
                                   image_poll_timeout_secs=300)
        with patch('services.openai_backend_api.config', settings):
            result = backend.resolve_conversation_image_urls('test-task', [], [])
        self.assertEqual(result, ['https://example.invalid/result'])
        backend._poll_image_results.assert_called_once()


if __name__ == '__main__':
    unittest.main()
