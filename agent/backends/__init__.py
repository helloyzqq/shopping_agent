"""LLM backend abstractions for SmartShop-Agent."""

from agent.backends.base import LLMBackend
from agent.backends.local import LocalModelBackend
from agent.backends.api import APIBackend

__all__ = ["LLMBackend", "LocalModelBackend", "APIBackend"]
