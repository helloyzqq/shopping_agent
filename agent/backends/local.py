"""Local model backend using a SmartShop checkpoint or HuggingFace model."""

import logging
from typing import Any, Dict, Generator, List, Optional

import torch

from agent.backends.base import LLMBackend

logger = logging.getLogger(__name__)


class LocalModelBackend(LLMBackend):
    """LLM backend that runs a model locally.

    The model can be loaded from:
    * A ``.pth`` / ``.bin`` checkpoint containing a
      :class:`model.model.SmartShopForCausalLM` state dict.
    * A HuggingFace-compatible path (local directory or repo id).

    Tokenization relies on ``tokenizer.apply_chat_template`` when available,
    falling back to a simple concatenation of message contents otherwise.
    """

    def __init__(
        self,
        model_path: str,
        tokenizer_path: Optional[str] = None,
        device: str = "auto",
        torch_dtype: str = "auto",
    ) -> None:
        self.model_path = model_path
        self.tokenizer_path = tokenizer_path or model_path
        self.device = self._resolve_device(device)
        self.torch_dtype = self._resolve_dtype(torch_dtype)

        self.model = None
        self.tokenizer = None

        self._load_model()
        self._load_tokenizer()

    # ------------------------------------------------------------------
    # Device / dtype helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _resolve_device(device: str) -> torch.device:
        if device == "auto":
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")
        return torch.device(device)

    @staticmethod
    def _resolve_dtype(dtype: str) -> torch.dtype:
        if dtype == "auto":
            return torch.float16 if torch.cuda.is_available() else torch.float32
        dtype_map = {
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
            "float32": torch.float32,
        }
        return dtype_map.get(dtype, torch.float32)

    # ------------------------------------------------------------------
    # Loading
    # ------------------------------------------------------------------
    def _load_model(self) -> None:
        """Load the model from a checkpoint or HuggingFace path."""
        from model.model import SmartShopForCausalLM

        path = self.model_path
        if path.endswith(".pth") or path.endswith(".bin") or path.endswith(".pt"):
            # Assume a raw state-dict checkpoint; we need a config alongside it.
            from model.config import SmartShopConfig

            config_path = path.rsplit(".", 1)[0] + "_config.json"
            try:
                config = SmartShopConfig.from_pretrained(
                    path.rsplit(".", 1)[0]
                )
            except Exception:
                config = SmartShopConfig()

            self.model = SmartShopForCausalLM(config)
            state_dict = torch.load(path, map_location=self.device, weights_only=True)
            self.model.load_state_dict(state_dict, strict=False)
            self.model = self.model.to(self.device)
        else:
            # HuggingFace-style path (local directory or repo id)
            self.model = SmartShopForCausalLM.from_pretrained(
                path,
                torch_dtype=self.torch_dtype,
                device_map=self.device,
            )

        self.model.eval()
        logger.info("Loaded local model from %s on %s", path, self.device)

    def _load_tokenizer(self) -> None:
        """Load the tokenizer from ``tokenizer_path``."""
        from transformers import AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(
            self.tokenizer_path, trust_remote_code=True
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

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
        input_ids = self._prepare_input(messages)
        input_ids = input_ids.to(self.device)

        output_ids = self.model.generate(
            inputs=input_ids,
            max_new_tokens=max_tokens,
            temperature=temperature,
            do_sample=temperature > 0,
            eos_token_id=self.tokenizer.eos_token_id,
            use_cache=True,
            **kwargs,
        )

        # Decode only the newly generated tokens (exclude the prompt).
        generated_ids = output_ids[0, input_ids.shape[1]:]
        return self.tokenizer.decode(generated_ids, skip_special_tokens=True)

    def generate_stream(
        self,
        messages: List[Dict[str, str]],
        **kwargs: Any,
    ) -> Generator[str, None, None]:
        """Simple streaming: yields the full ``generate()`` result at once.

        True token-by-token streaming is not yet supported for local models;
        this method yields the complete response in a single chunk.
        """
        text = self.generate(messages, **kwargs)
        yield text

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------
    def _prepare_input(self, messages: List[Dict[str, str]]) -> torch.Tensor:
        """Tokenize chat messages into an input tensor."""
        if hasattr(self.tokenizer, "apply_chat_template"):
            text = self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        else:
            text = "\n".join(m["content"] for m in messages)

        return self.tokenizer.encode(text, return_tensors="pt")
