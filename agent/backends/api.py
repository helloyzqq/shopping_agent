"""API-based LLM backend using the OpenAI client library."""

import logging
from typing import Any, Dict, Generator, List, Optional

from openai import OpenAI

from agent.backends.base import LLMBackend

logger = logging.getLogger(__name__)


class APIBackend(LLMBackend):
    """LLM backend that calls a remote API via the OpenAI client.

    Works with any OpenAI-compatible endpoint, including Qwen, DeepSeek,
    Together AI, local vLLM / Ollama servers, and more.  The ``base_url``
    and ``api_key`` are fully configurable.

    Args:
        model: Model identifier to send in each request (e.g.
            ``"deepseek-chat"``, ``"qwen-plus"``).
        api_key: API key for authentication.  Defaults to ``"dummy"``
            for local / free endpoints.
        base_url: Base URL of the API endpoint.
        organization: Optional organization string passed to the client.
    """

    def __init__(
        self,
        model: str = "deepseek-chat",
        api_key: str = "dummy",
        base_url: str = "https://api.deepseek.com",
        organization: Optional[str] = None,
    ) -> None:
        self.model = model
        self.base_url = base_url
        self.api_key = api_key

        client_kwargs: Dict[str, Any] = {
            "api_key": api_key,
            "base_url": base_url,
        }
        if organization is not None:
            client_kwargs["organization"] = organization

        self.client = OpenAI(**client_kwargs)
        logger.info(
            "APIBackend initialized: model=%s, base_url=%s", model, base_url
        )

    # ------------------------------------------------------------------
    # LLMBackend interface
    # ------------------------------------------------------------------
    def generate(
        self,
        messages: List[Dict[str, str]],
        tools: Optional[List[Dict]] = None,
        temperature: float = 0.7,
        max_tokens: int = 1024,
        **kwargs: Any,
    ) -> str:
        request_kwargs: Dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if tools:
            request_kwargs["tools"] = tools
        request_kwargs.update(kwargs)

        response = self.client.chat.completions.create(**request_kwargs)
        return response.choices[0].message.content or ""

    def generate_stream(
        self,
        messages: List[Dict[str, str]],
        **kwargs: Any,
    ) -> Generator[str, None, None]:
        stream = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            stream=True,
            **kwargs,
        )
        for chunk in stream:
            delta = chunk.choices[0].delta
            if delta.content:
                yield delta.content
