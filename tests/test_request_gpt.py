"""Offline request tests. No credentials, network access, or model weights needed."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import openai
import requests

from utils import request_gpt as api


def completion(text):
    message = SimpleNamespace(content=text)
    return SimpleNamespace(choices=[SimpleNamespace(message=message)])


class RequestTests(unittest.TestCase):
    def setUp(self):
        api.reset_usage()
        self.addCleanup(api.reset_usage)
        self.mock(patch.dict("os.environ", OPENAI_API_KEY="unused"))
        self.sleep = self.mock(patch.object(api.time, "sleep"))
        self.mock(patch.object(api, "count_tokens", side_effect=lambda text, model: len(text)))
        self.client = self.mock(patch("openai.OpenAI")).return_value.__enter__.return_value
        self.chat = self.client.chat.completions.create

    def mock(self, patcher):
        self.addCleanup(patcher.stop)
        return patcher.start()

    def test_chat_and_json_logs(self):
        self.chat.side_effect = [completion("ok"), completion('```json\n{"x":1}\n```')]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "nested" / "log.jsonl"
            self.assertEqual(api.request_gpt_chat_openai("a", log_file=path), "ok")
            self.assertEqual(api.request_gpt_json_openai("b", log_file=path), {"x": 1})
            rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(rows[0]["answer"], "ok")
        self.assertEqual(rows[1]["parsed"], {"x": 1})
        self.assertEqual(api.get_usage(), dict(input_tokens=2, output_tokens=9, llm_calls=2, embedding_calls=0))

    def test_retry_invalid_json_object(self):
        self.chat.side_effect = [completion("broken"), completion("[]"), completion("{}")]
        self.assertEqual(api.request_gpt_json_openai("x", retries=3, log_file=None), {})
        self.assertEqual(self.sleep.call_count, 2)
        self.assertEqual(api.get_usage()["llm_calls"], 1)

    def test_unauthorized_fails_immediately(self):
        response = Mock(status_code=401, history=[], next_request=None, headers={}, request=Mock(headers={}))
        self.chat.side_effect = openai.AuthenticationError("invalid key", response=response, body=None)
        with self.assertRaises(api.RequestError) as error:
            api.request_gpt_chat_openai("x", log_file=None)
        self.assertIsInstance(error.exception.__cause__, openai.AuthenticationError)
        self.sleep.assert_not_called()

    def test_log_error_does_not_repeat_request(self):
        self.chat.return_value = completion("ok")
        with self.assertLogs(api.__name__), patch.object(Path, "open", side_effect=OSError):
            self.assertEqual(api.request_gpt_chat_openai("x", log_file="a.jsonl"), "ok")
        self.chat.assert_called_once()

    def test_embedding_order_and_single_vector(self):
        first = SimpleNamespace(index=0, embedding=[1.0])
        second = SimpleNamespace(index=1, embedding=[2.0])
        embed = self.client.embeddings.create
        embed.side_effect = [SimpleNamespace(data=[second, first]), SimpleNamespace(data=[first])]
        self.assertEqual(api.request_gpt_embedding_batch(["a", "b"]), [[1.0], [2.0]])
        self.assertEqual(api.request_gpt_embedding("a", dimensions=1), [1.0])
        self.assertEqual(embed.call_args.kwargs["dimensions"], 1)
        self.assertEqual(api.get_usage()["embedding_calls"], 2)

    def test_incomplete_embedding_batch(self):
        self.client.embeddings.create.return_value.data = []
        with self.assertRaises(api.RequestError):
            api.request_gpt_embedding_batch(["a"], retries=2)
        self.sleep.assert_called_once()
        self.assertEqual(api.get_usage()["embedding_calls"], 0)

    @patch("requests.post")
    def test_local_timeout_then_success(self, post):
        response = Mock()
        response.json.return_value = {"response": "ok"}
        post.side_effect = [requests.Timeout(), response]
        self.assertEqual(api.request_local_llm("x", retries=2), "ok")
        self.assertGreater(post.call_args.kwargs["timeout"], 0)
        self.sleep.assert_called_once()

    @patch("requests.post")
    def test_local_retries_rate_limit_but_not_bad_request(self, post):
        for status, expected_calls in [(429, 2), (503, 2), (400, 1)]:
            with self.subTest(status=status):
                post.reset_mock()
                response = requests.Response()
                response.status_code = status
                post.return_value = response
                with self.assertRaises(api.RequestError):
                    api.request_local_llm("x", retries=2)
                self.assertEqual(post.call_count, expected_calls)

    @patch("requests.post")
    def test_unknown_local_model(self, post):
        with self.assertRaises(api.RequestError):
            api.request_local_llm("x", model="unknown")
        post.assert_not_called()

    @patch("requests.post")
    def test_local_schema(self, post):
        post.return_value.json.return_value = {"response": '{"value":2}'}
        schema = {"type": "object"}
        result = api.get_llm_json_response("qwen-plus", "x", schema, max_tokens=20)
        self.assertEqual(json.loads(result), {"value": 2})
        self.assertEqual(post.call_args.kwargs["json"]["schema"], schema)
        self.assertEqual(post.call_args.kwargs["json"]["max_new_tokens"], 20)
