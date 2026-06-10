"""LLM clients.
One is a stub to test, the other one is generic for the openAI api
"""

from __future__ import annotations

from typing import Protocol
from openai import OpenAI


class LLMClient(Protocol):
    def chat(self, messages: list[dict[str, str]]) -> str: ...


class OpenAIClient:
    """usable for any OpenAI-compatible endpoint; we point it at a local vLLM server"""

    def __init__(
        self,
        model: str,
        base_url: str,
        api_key: str,
        temperature: float = 1.0,
        max_tokens: int = 1024,
        repetition_penalty: float | None = None,
        frequency_penalty: float = 0.0,
        presence_penalty: float = 0.0,
        chat_template_kwargs: dict | None = None,
    ) -> None:
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        # repetition_penalty is a vLLM extension (passed via extra_body); the
        # frequency/presence penalties are standard OpenAI params. All curb the
        # verbatim-looping degeneration seen in penalty-free runs.
        self.repetition_penalty = repetition_penalty
        self.frequency_penalty = frequency_penalty
        self.presence_penalty = presence_penalty
        # vLLM passthrough for chat-template controls, e.g. Qwen3's
        # {"enable_thinking": False} to suppress the <think> reasoning block.
        self.chat_template_kwargs = chat_template_kwargs

        self._client = OpenAI(base_url=base_url, api_key=api_key)

    def chat(self, messages: list[dict[str, str]]) -> str:
        extra_body: dict = {}
        if self.repetition_penalty is not None:
            extra_body["repetition_penalty"] = self.repetition_penalty
        if self.chat_template_kwargs is not None:
            extra_body["chat_template_kwargs"] = self.chat_template_kwargs
        extra_body = extra_body or None
        resp = self._client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            frequency_penalty=self.frequency_penalty,
            presence_penalty=self.presence_penalty,
            extra_body=extra_body,
        )
        content = resp.choices[0].message.content
        if content is None:
            raise RuntimeError(f"LLM returned empty content: {resp}")
        return content


class EchoClient:
    """Test client to quickly run stuff, always replies to root"""

    def __init__(self, fixed_reply: str = "interesting take, agreed.") -> None:
        self.fixed_reply = fixed_reply

    def chat(self, messages: list[dict[str, str]]) -> str:
        return f"<target>[root]</target><reply>{self.fixed_reply}</reply>"
