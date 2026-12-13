"""Unit tests for LLM provider request construction."""

import unittest
from unittest.mock import Mock, patch

import requests

from llm import LLMClient, LLMError


class TestGeminiRequest(unittest.TestCase):
    """Verify Gemini authentication and model errors."""

    def setUp(self) -> None:
        self.api_key = "test-api-key"
        self.client = LLMClient(
            provider="gemini",
            model="gemini-test-model",
            api_key=self.api_key,
        )

    @patch("llm.requests.post")
    def test_api_key_is_sent_in_header_not_url(self, post: Mock) -> None:
        response = Mock()
        response.status_code = 200
        response.json.return_value = {
            "candidates": [{"content": {"parts": [{"text": "Test answer"}]}}]
        }
        post.return_value = response

        result = self.client.chat([{"role": "user", "content": "Hello"}])

        self.assertEqual(result["content"], "Test answer")
        args, kwargs = post.call_args
        self.assertNotIn(self.api_key, args[0])
        self.assertNotIn("key=", args[0])
        self.assertEqual(kwargs["headers"]["x-goog-api-key"], self.api_key)

    @patch("llm.requests.post")
    def test_gemini_3_omits_deprecated_temperature(self, post: Mock) -> None:
        response = Mock()
        response.status_code = 200
        response.json.return_value = {
            "candidates": [{"content": {"parts": [{"text": "Test answer"}]}}]
        }
        post.return_value = response
        client = LLMClient(
            provider="gemini",
            model="gemini-3.5-flash-lite",
            api_key=self.api_key,
        )

        client.chat(
            [{"role": "user", "content": "Hello"}],
            tools=[{
                "name": "sample_tool",
                "description": "A test tool.",
                "parameters": {"type": "object", "properties": {}},
            }],
        )

        payload = post.call_args.kwargs["json"]
        self.assertNotIn("generationConfig", payload)
        self.assertIn("tools", payload)

    def test_function_call_thought_signature_round_trips(self) -> None:
        signature = "opaque-provider-signature"
        response = {
            "candidates": [{
                "content": {
                    "parts": [{
                        "functionCall": {
                            "name": "attendance_calculator",
                            "args": {"attended": 28, "total": 40},
                        },
                        "thoughtSignature": signature,
                    }]
                }
            }]
        }

        action = self.client._parse_gemini_response(response)
        _, contents = self.client._to_gemini_payload([
            {"role": "user", "content": "Calculate my attendance"},
            {"role": "assistant", "tool_call": action},
        ])

        self.assertEqual(action["thought_signature"], signature)
        self.assertEqual(
            contents[-1]["parts"][0]["thoughtSignature"],
            signature,
        )
        self.assertIn("functionCall", contents[-1]["parts"][0])

    @patch("llm.requests.post")
    def test_404_suggests_checking_model_availability(self, post: Mock) -> None:
        response = Mock()
        response.status_code = 404
        post.return_value = response

        with self.assertRaisesRegex(LLMError, "Check LLM_MODEL"):
            self.client._call_gemini(
                [{"role": "user", "content": "Hello"}],
                tools=None,
            )

        args, kwargs = post.call_args
        self.assertNotIn(self.api_key, args[0])
        self.assertEqual(kwargs["headers"]["x-goog-api-key"], self.api_key)

    @patch("llm.requests.post")
    def test_400_includes_google_error_message(self, post: Mock) -> None:
        response = Mock()
        response.status_code = 400
        response.json.return_value = {
            "error": {"message": "temperature is not supported"}
        }
        post.return_value = response

        with self.assertRaisesRegex(LLMError, "temperature is not supported"):
            self.client._call_gemini(
                [{"role": "user", "content": "Hello"}],
                tools=None,
            )


if __name__ == "__main__":
    unittest.main()
