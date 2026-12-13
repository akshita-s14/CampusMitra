"""LLM client abstraction. Only this module communicates with LLM providers."""

import json
import logging
import time
from typing import Any

import requests

import config

logger = logging.getLogger(__name__)


class LLMError(Exception):
    """Raised when an LLM request fails after retries."""


class BaseLLMClient:
    """Abstract base interface for LLM clients."""

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Send messages and optional tool schemas, returning a normalized response."""
        raise NotImplementedError


class FakeLLMClient(BaseLLMClient):
    """Scripted LLM client for unit tests and offline fallback."""

    def __init__(self, responses: list[dict[str, Any]] | None = None) -> None:
        """Initialize with an optional queue of scripted response dicts."""
        self._responses = list(responses) if responses else []
        self.calls: list[dict[str, Any]] = []

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Return the next scripted response, or a default message if exhausted."""
        self.calls.append({"messages": messages, "tools": tools})
        if self._responses:
            return self._responses.pop(0)
        return {"type": "text", "content": "Hello from FakeLLMClient."}


class LLMClient(BaseLLMClient):
    """Provider-agnostic LLM client configured via environment variables."""

    def __init__(
        self,
        provider: str | None = None,
        model: str | None = None,
        api_key: str | None = None,
    ) -> None:
        """Initialize client settings from arguments or config."""
        self.provider = (provider or config.LLM_PROVIDER).lower()
        self.model = model or config.LLM_MODEL
        self.api_key = api_key if api_key is not None else config.LLM_API_KEY
        self.temperature = config.LLM_TEMPERATURE
        self.timeout = config.LLM_TIMEOUT
        self.max_retries = config.LLM_MAX_RETRIES

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Call the configured LLM provider with retries and backoff."""
        if not self.api_key:
            raise LLMError("LLM_API_KEY is not set. Add it to your .env file.")

        last_err: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                if self.provider == "gemini":
                    return self._call_gemini(messages, tools)
                if self.provider in ("openai", "groq", "openrouter"):
                    return self._call_openai_compat(messages, tools)
                raise LLMError(f"Unsupported LLM_PROVIDER: {self.provider}")
            except (requests.RequestException, LLMError) as exc:
                last_err = exc
                if attempt < self.max_retries:
                    delay = 2 ** attempt
                    logger.warning("LLM call failed (%s). Retrying in %ss...", exc, delay)
                    time.sleep(delay)
        raise LLMError(f"LLM request failed after {self.max_retries + 1} attempts: {last_err}")

    def _call_openai_compat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
    ) -> dict[str, Any]:
        """Call OpenAI-compatible chat completions endpoint."""
        base_urls = {
            "openai": "https://api.openai.com/v1/chat/completions",
            "groq": "https://api.groq.com/openai/v1/chat/completions",
            "openrouter": "https://openrouter.ai/api/v1/chat/completions",
        }
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": self._to_openai_messages(messages),
            "temperature": self.temperature,
        }
        if tools:
            payload["tools"] = [
                {"type": "function", "function": t} for t in tools
            ]
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        resp = requests.post(
            base_urls[self.provider],
            headers=headers,
            json=payload,
            timeout=self.timeout,
        )
        if resp.status_code == 429 or resp.status_code >= 500:
            raise LLMError(f"HTTP {resp.status_code} from {self.provider}")
        resp.raise_for_status()
        return self._parse_openai_response(resp.json())

    def _to_openai_messages(self, messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Normalize internal message dicts to OpenAI chat format."""
        formatted: list[dict[str, Any]] = []
        for msg in messages:
            role = msg["role"]
            if role == "tool":
                formatted.append({
                    "role": "tool",
                    "tool_call_id": msg.get("tool_call_id", "call_1"),
                    "content": msg["content"],
                })
            elif role == "assistant" and msg.get("tool_call"):
                tc = msg["tool_call"]
                formatted.append({
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [{
                        "id": tc.get("id", "call_1"),
                        "type": "function",
                        "function": {
                            "name": tc["name"],
                            "arguments": json.dumps(tc["args"]),
                        },
                    }],
                })
            else:
                formatted.append({"role": role, "content": msg.get("content", "")})
        return formatted

    def _parse_openai_response(self, data: dict[str, Any]) -> dict[str, Any]:
        """Extract tool call or text content from OpenAI-compatible JSON."""
        choice = data["choices"][0]["message"]
        tool_calls = choice.get("tool_calls") or []
        if tool_calls:
            tc = tool_calls[0]
            args = json.loads(tc["function"].get("arguments") or "{}")
            return {
                "type": "tool_call",
                "id": tc.get("id", "call_1"),
                "name": tc["function"]["name"],
                "args": args,
            }
        return {"type": "text", "content": (choice.get("content") or "").strip()}

    def _call_gemini(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
    ) -> dict[str, Any]:
        """Call Google Gemini generateContent REST endpoint."""
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self.model}:generateContent"
        )
        system_parts, contents = self._to_gemini_payload(messages)
        payload: dict[str, Any] = {"contents": contents}
        if not self.model.startswith(("gemini-3", "gemini-4")):
            payload["generationConfig"] = {"temperature": self.temperature}
        if system_parts:
            payload["systemInstruction"] = {"parts": [{"text": system_parts}]}
        if tools:
            payload["tools"] = [{"functionDeclarations": tools}]
        resp = requests.post(
            url,
            headers={"x-goog-api-key": self.api_key},
            json=payload,
            timeout=self.timeout,
        )
        if resp.status_code == 404:
            raise LLMError(
                f"HTTP 404 from Gemini: model '{self.model}' was not found or is "
                "unavailable. Check LLM_MODEL against the models available to "
                "your Gemini API key."
            )
        if resp.status_code == 400:
            try:
                error_data = resp.json()
                message = error_data.get("error", {}).get("message")
            except (ValueError, AttributeError):
                message = None
            detail = f": {message}" if message else ""
            raise LLMError(f"Gemini rejected the request (HTTP 400){detail}")
        if resp.status_code == 429 or resp.status_code >= 500:
            raise LLMError(f"HTTP {resp.status_code} from gemini")
        resp.raise_for_status()
        return self._parse_gemini_response(resp.json())

    def _to_gemini_payload(
        self, messages: list[dict[str, Any]]
    ) -> tuple[str, list[dict[str, Any]]]:
        """Convert internal messages to Gemini systemInstruction and contents."""
        system_texts: list[str] = []
        contents: list[dict[str, Any]] = []
        for msg in messages:
            role = msg["role"]
            if role == "system":
                system_texts.append(msg["content"])
            elif role == "user":
                contents.append({"role": "user", "parts": [{"text": msg["content"]}]})
            elif role == "assistant" and msg.get("tool_call"):
                tc = msg["tool_call"]
                function_call_part = {
                    "functionCall": {"name": tc["name"], "args": tc["args"]}
                }
                if "thought_signature" in tc:
                    function_call_part["thoughtSignature"] = tc["thought_signature"]
                contents.append({
                    "role": "model",
                    "parts": [function_call_part],
                })
            elif role == "tool":
                contents.append({
                    "role": "user",
                    "parts": [{
                        "functionResponse": {
                            "name": msg["name"],
                            "response": {"result": msg["content"]},
                        }
                    }],
                })
            else:
                contents.append({"role": "model", "parts": [{"text": msg.get("content", "")}]})
        return "\n".join(system_texts), contents

    def _parse_gemini_response(self, data: dict[str, Any]) -> dict[str, Any]:
        """Extract functionCall or text from Gemini generateContent JSON."""
        parts = data["candidates"][0]["content"].get("parts", [])
        for part in parts:
            if "functionCall" in part:
                fc = part["functionCall"]
                return {
                    "type": "tool_call",
                    "id": "call_1",
                    "name": fc["name"],
                    "args": fc.get("args", {}),
                    **(
                        {"thought_signature": part["thoughtSignature"]}
                        if "thoughtSignature" in part
                        else {}
                    ),
                }
        text = "".join(p.get("text", "") for p in parts).strip()
        return {"type": "text", "content": text}
