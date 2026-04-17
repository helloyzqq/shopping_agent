"""Tests for the LLM backend abstraction."""

from unittest.mock import MagicMock, patch

import pytest

from agent.backends.api import APIBackend
from agent.backends.base import LLMBackend
from agent.backends.local import LocalModelBackend


# -----------------------------------------------------------------------
# LLMBackend ABC
# -----------------------------------------------------------------------
class TestLLMBackendABC:
    """Verify that LLMBackend cannot be instantiated directly."""

    def test_base_is_abstract(self):
        """Attempting to instantiate LLMBackend should raise TypeError."""
        with pytest.raises(TypeError, match="abstract method"):
            LLMBackend()


# -----------------------------------------------------------------------
# APIBackend
# -----------------------------------------------------------------------
class TestAPIBackend:
    """Tests for the APIBackend."""

    @patch("agent.backends.api.OpenAI")
    def test_api_backend_init(self, mock_openai_cls):
        """Verify that attributes are set correctly on initialization."""
        backend = APIBackend(
            model="test-model",
            api_key="sk-test",
            base_url="https://api.example.com",
        )
        assert backend.model == "test-model"
        assert backend.api_key == "sk-test"
        assert backend.base_url == "https://api.example.com"
        assert backend.client is not None
        mock_openai_cls.assert_called_once_with(
            api_key="sk-test",
            base_url="https://api.example.com",
        )

    @patch("agent.backends.api.OpenAI")
    def test_api_backend_default_values(self, mock_openai_cls):
        """Verify sensible defaults are applied."""
        backend = APIBackend()
        assert backend.model == "deepseek-chat"
        assert backend.api_key == "dummy"
        assert backend.base_url == "https://api.deepseek.com"

    @patch("agent.backends.api.OpenAI")
    def test_api_backend_generate(self, mock_openai_cls):
        """generate() should return the content from the API response."""
        backend = APIBackend(model="test-model")

        mock_message = MagicMock()
        mock_message.content = "Hello from the API!"

        mock_choice = MagicMock()
        mock_choice.message = mock_message

        mock_response = MagicMock()
        mock_response.choices = [mock_choice]

        backend.client.chat.completions.create.return_value = mock_response

        result = backend.generate(
            messages=[{"role": "user", "content": "Hi"}],
            temperature=0.5,
            max_tokens=512,
        )
        assert result == "Hello from the API!"
        backend.client.chat.completions.create.assert_called_once()

    @patch("agent.backends.api.OpenAI")
    def test_api_backend_generate_with_tools(self, mock_openai_cls):
        """generate() should pass tools to the API when provided."""
        backend = APIBackend(model="test-model")

        mock_message = MagicMock()
        mock_message.content = "Tool result"

        mock_choice = MagicMock()
        mock_choice.message = mock_message

        mock_response = MagicMock()
        mock_response.choices = [mock_choice]

        backend.client.chat.completions.create.return_value = mock_response

        tools = [{"type": "function", "function": {"name": "search"}}]
        backend.generate(
            messages=[{"role": "user", "content": "Search"}],
            tools=tools,
        )

        call_kwargs = backend.client.chat.completions.create.call_args
        assert call_kwargs.kwargs.get("tools") == tools or call_kwargs[1].get("tools") == tools

    @patch("agent.backends.api.OpenAI")
    def test_api_backend_generate_stream(self, mock_openai_cls):
        """generate_stream() should yield delta content chunks."""
        backend = APIBackend(model="test-model")

        chunks = []
        for text in ["Hello", " world", "!"]:
            mock_delta = MagicMock()
            mock_delta.content = text

            mock_choice = MagicMock()
            mock_choice.delta = mock_delta

            mock_chunk = MagicMock()
            mock_chunk.choices = [mock_choice]
            chunks.append(mock_chunk)

        backend.client.chat.completions.create.return_value = iter(chunks)

        result = list(backend.generate_stream(
            messages=[{"role": "user", "content": "Hi"}],
        ))
        assert result == ["Hello", " world", "!"]

    @patch("agent.backends.api.OpenAI")
    def test_api_backend_generate_stream_skips_empty(self, mock_openai_cls):
        """generate_stream() should skip chunks with no content."""
        backend = APIBackend(model="test-model")

        # First chunk has content, second does not, third has content.
        delta_with = MagicMock()
        delta_with.content = "yes"

        delta_without = MagicMock()
        delta_without.content = None

        chunks = []
        for delta in [delta_with, delta_without, delta_with]:
            mock_choice = MagicMock()
            mock_choice.delta = delta
            mock_chunk = MagicMock()
            mock_chunk.choices = [mock_choice]
            chunks.append(mock_chunk)

        backend.client.chat.completions.create.return_value = iter(chunks)

        result = list(backend.generate_stream(
            messages=[{"role": "user", "content": "Hi"}],
        ))
        assert result == ["yes", "yes"]


# -----------------------------------------------------------------------
# LocalModelBackend
# -----------------------------------------------------------------------
class TestLocalModelBackend:
    """Tests for the LocalModelBackend (mocked model loading)."""

    @patch("agent.backends.local.LocalModelBackend._load_tokenizer")
    @patch("agent.backends.local.LocalModelBackend._load_model")
    def test_local_backend_init(self, mock_load_model, mock_load_tokenizer):
        """Verify that the backend is created and attributes are set."""
        backend = LocalModelBackend(
            model_path="/fake/path/model.pth",
            device="cpu",
            torch_dtype="float32",
        )
        assert backend.model_path == "/fake/path/model.pth"
        assert backend.tokenizer_path == "/fake/path/model.pth"
        assert str(backend.device) == "cpu"
        mock_load_model.assert_called_once()
        mock_load_tokenizer.assert_called_once()

    @patch("agent.backends.local.LocalModelBackend._load_tokenizer")
    @patch("agent.backends.local.LocalModelBackend._load_model")
    def test_local_backend_custom_tokenizer_path(self, mock_load_model, mock_load_tokenizer):
        """Verify a separate tokenizer path is stored correctly."""
        backend = LocalModelBackend(
            model_path="/fake/model.pth",
            tokenizer_path="/fake/tokenizer",
        )
        assert backend.tokenizer_path == "/fake/tokenizer"

    @patch("agent.backends.local.LocalModelBackend._load_tokenizer")
    @patch("agent.backends.local.LocalModelBackend._load_model")
    def test_local_backend_generate(self, mock_load_model, mock_load_tokenizer):
        """generate() should tokenize, call model.generate, and decode."""
        import torch

        backend = LocalModelBackend(
            model_path="/fake/model.pth",
            device="cpu",
            torch_dtype="float32",
        )

        # Mock tokenizer
        mock_tokenizer = MagicMock()
        mock_tokenizer.apply_chat_template.return_value = "user prompt"
        mock_tokenizer.encode.return_value = torch.tensor([[1, 2, 3]])
        mock_tokenizer.eos_token_id = 2
        mock_tokenizer.decode.return_value = "generated text"
        backend.tokenizer = mock_tokenizer

        # Mock model
        mock_model = MagicMock()
        # model.generate returns tensor with prompt + generated tokens
        mock_model.generate.return_value = torch.tensor([[1, 2, 3, 4, 5]])
        backend.model = mock_model

        result = backend.generate(
            messages=[{"role": "user", "content": "Hello"}],
            temperature=0.5,
            max_tokens=50,
        )
        assert result == "generated text"
        mock_model.generate.assert_called_once()

    @patch("agent.backends.local.LocalModelBackend._load_tokenizer")
    @patch("agent.backends.local.LocalModelBackend._load_model")
    def test_local_backend_generate_stream(self, mock_load_model, mock_load_tokenizer):
        """generate_stream() should yield the generate() result."""
        import torch

        backend = LocalModelBackend(
            model_path="/fake/model.pth",
            device="cpu",
            torch_dtype="float32",
        )

        mock_tokenizer = MagicMock()
        mock_tokenizer.apply_chat_template.return_value = "prompt"
        mock_tokenizer.encode.return_value = torch.tensor([[1, 2]])
        mock_tokenizer.eos_token_id = 2
        mock_tokenizer.decode.return_value = "streamed text"
        backend.tokenizer = mock_tokenizer

        mock_model = MagicMock()
        mock_model.generate.return_value = torch.tensor([[1, 2, 3]])
        backend.model = mock_model

        chunks = list(backend.generate_stream(
            messages=[{"role": "user", "content": "Hi"}],
        ))
        assert chunks == ["streamed text"]
