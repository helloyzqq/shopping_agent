"""Dual-track model loading: SmartShop custom model or any HuggingFace model."""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from model.config import SmartShopConfig
from model.model import SmartShopForCausalLM


class ModelProvider:
    """Load models from either the SmartShop architecture or HuggingFace hub.

    SmartShop track:
        Builds ``SmartShopForCausalLM`` from a ``SmartShopConfig`` and
        optionally loads a local checkpoint.

    HuggingFace track:
        Loads any causal LM from the HuggingFace hub (e.g. Qwen3, Qwen3.5)
        together with its tokenizer.
    """

    @staticmethod
    def load(config, from_weight="none", device="cuda", save_dir="out"):
        """Load model based on config.model_type.

        Args:
            config: A ``SmartShopConfig`` (or compatible) configuration object.
                If ``config.model_type == "smartshop"``, the custom model is used;
                otherwise a HuggingFace pretrained model is loaded.
            from_weight: Checkpoint stem name (without extension). ``"none"``
                means random initialization.
            device: Target device string (e.g. ``"cuda"``, ``"cpu"``).
            save_dir: Directory where checkpoint files are stored.

        Returns:
            (model, info) tuple. *info* is a dict:
              - ``{"type": "smartshop"}`` for the custom track.
              - ``{"type": "hf", "tokenizer": tokenizer}`` for the HF track.
        """
        if getattr(config, "model_type", "smartshop") == "smartshop":
            model = SmartShopForCausalLM(config)
            if from_weight != "none":
                moe_suffix = "_moe" if config.use_moe else ""
                path = f"{save_dir}/{from_weight}_{config.hidden_size}{moe_suffix}.pth"
                weights = torch.load(path, map_location=device, weights_only=True)
                model.load_state_dict(weights, strict=False)
            return model.to(device), {"type": "smartshop"}
        else:
            model_name = getattr(config, "model_name", "Qwen/Qwen3-1.7B")
            model = AutoModelForCausalLM.from_pretrained(
                model_name, torch_dtype=torch.bfloat16, trust_remote_code=True
            )
            tokenizer = AutoTokenizer.from_pretrained(
                model_name, trust_remote_code=True
            )
            return model.to(device), {"type": "hf", "tokenizer": tokenizer}

    @staticmethod
    def get_tokenizer(tokenizer_path, model_type="smartshop"):
        """Load a tokenizer from *tokenizer_path*.

        Args:
            tokenizer_path: Path or HuggingFace model name to load the tokenizer from.
            model_type: Reserved for future specialisation; currently unused.

        Returns:
            A ``PreTrainedTokenizer`` instance.
        """
        return AutoTokenizer.from_pretrained(tokenizer_path)
