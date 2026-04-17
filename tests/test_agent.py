import pytest
from unittest.mock import patch, MagicMock


@patch("agent.backends.api.OpenAI", MagicMock())
def test_agent_init():
    from agent.core.agent import ShoppingAgent
    from agent.backends.api import APIBackend
    backend = APIBackend(base_url="https://api.example.com/v1", api_key="sk-test", model="test")
    agent = ShoppingAgent(backend)
    assert agent.backend is not None
    assert len(agent.tools) == 7


@patch("agent.backends.api.OpenAI", MagicMock())
def test_parse_tool_calls():
    from agent.core.agent import ShoppingAgent
    from agent.backends.api import APIBackend
    backend = APIBackend(base_url="https://api.example.com/v1", api_key="sk-test", model="test")
    agent = ShoppingAgent(backend)
    text = '<tool_call name="search_products">\n{"keywords": "跑步鞋"}\n</tool_call >'
    calls = agent.parse_tool_calls(text)
    assert len(calls) == 1
    assert calls[0]["name"] == "search_products"
