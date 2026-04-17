"""Abstract base class for LLM backends."""

from abc import ABC, abstractmethod
from typing import Any, Dict, Generator, List, Optional


class LLMBackend(ABC):
    """Interface that every LLM backend must implement.

    Subclasses provide concrete implementations for generating text from
    chat-formatted message lists, either as a single response or as a
    streamed sequence of partial strings.
    """

    @abstractmethod
    def generate(
        self,
        messages: List[Dict[str, str]],
        tools: Optional[List[Dict]] = None,
        temperature: float = 0.7,
        max_tokens: int = 1024,
        **kwargs: Any,
    ) -> str:
        """Generate a complete response from the model.

        Args:
            messages: Chat messages as ``[{"role": ..., "content": ...}]``.
            tools: Optional tool/function definitions the model may call.
            temperature: Sampling temperature.
            max_tokens: Maximum number of tokens to generate.
            **kwargs: Backend-specific keyword arguments.

        Returns:
            The generated text as a single string.
        """

    @abstractmethod
    def generate_stream(
        self,
        messages: List[Dict[str, str]],
        **kwargs: Any,
    ) -> Generator[str, None, None]:
        """Generate a streamed response from the model.

        Args:
            messages: Chat messages as ``[{"role": ..., "content": ...}]``.
            **kwargs: Backend-specific keyword arguments.

        Yields:
            Partial text chunks as they become available.
        """
