"""Tests for ModelProvider dual-track model loading."""
import unittest
from unittest.mock import patch, MagicMock

import torch

from model.config import SmartShopConfig
from model.model import SmartShopForCausalLM
from model.provider import ModelProvider


class TestModelProviderSmartShop(unittest.TestCase):
    """Tests for the SmartShop (custom) track of ModelProvider."""

    def test_load_from_scratch(self):
        """Loading with from_weight='none' returns SmartShopForCausalLM on CPU."""
        config = SmartShopConfig()
        model, info = ModelProvider.load(config, from_weight="none", device="cpu")
        self.assertIsInstance(model, SmartShopForCausalLM)
        self.assertEqual(info["type"], "smartshop")

    def test_load_moe_config(self):
        """MoE config still produces a valid model."""
        config = SmartShopConfig(use_moe=True)
        config.__post_init__()
        model, info = ModelProvider.load(config, from_weight="none", device="cpu")
        self.assertIsInstance(model, SmartShopForCausalLM)
        self.assertEqual(info["type"], "smartshop")

    @patch("model.provider.torch.load")
    def test_load_from_checkpoint(self, mock_torch_load):
        """Checkpoint path follows the naming convention."""
        config = SmartShopConfig()
        # Create a matching state dict so load_state_dict won't fail
        dummy_model = SmartShopForCausalLM(config)
        mock_torch_load.return_value = dummy_model.state_dict()

        model, info = ModelProvider.load(
            config, from_weight="step_1000", device="cpu", save_dir="out"
        )
        mock_torch_load.assert_called_once()
        call_path = mock_torch_load.call_args[0][0]
        self.assertEqual(call_path, "out/step_1000_1024.pth")

    @patch("model.provider.torch.load")
    def test_load_from_checkpoint_moe_suffix(self, mock_torch_load):
        """MoE checkpoints include the '_moe' suffix in filename."""
        config = SmartShopConfig(use_moe=True)
        config.__post_init__()
        dummy_model = SmartShopForCausalLM(config)
        mock_torch_load.return_value = dummy_model.state_dict()

        model, info = ModelProvider.load(
            config, from_weight="best", device="cpu", save_dir="checkpoints"
        )
        call_path = mock_torch_load.call_args[0][0]
        self.assertEqual(call_path, "checkpoints/best_1024_moe.pth")


class TestModelProviderHF(unittest.TestCase):
    """Tests for the HuggingFace track of ModelProvider."""

    @patch("model.provider.AutoTokenizer.from_pretrained")
    @patch("model.provider.AutoModelForCausalLM.from_pretrained")
    def test_load_hf_model(self, mock_model_load, mock_tokenizer_load):
        """model_type != 'smartshop' triggers the HF loading path."""
        config = SmartShopConfig()
        config.model_type = "qwen3"
        config.model_name = "Qwen/Qwen3-1.7B"

        mock_model = MagicMock()
        mock_model.to.return_value = MagicMock()
        mock_tokenizer = MagicMock()

        mock_model_load.return_value = mock_model
        mock_tokenizer_load.return_value = mock_tokenizer

        model, info = ModelProvider.load(config, device="cpu")
        mock_model_load.assert_called_once_with(
            "Qwen/Qwen3-1.7B",
            torch_dtype=torch.bfloat16,
            trust_remote_code=True,
        )
        mock_tokenizer_load.assert_called_once_with(
            "Qwen/Qwen3-1.7B", trust_remote_code=True
        )
        self.assertEqual(info["type"], "hf")
        self.assertIs(info["tokenizer"], mock_tokenizer)


class TestModelProviderTokenizer(unittest.TestCase):
    """Tests for get_tokenizer."""

    @patch("model.provider.AutoTokenizer.from_pretrained")
    def test_get_tokenizer(self, mock_from_pretrained):
        """get_tokenizer delegates to AutoTokenizer.from_pretrained."""
        mock_tok = MagicMock()
        mock_from_pretrained.return_value = mock_tok
        result = ModelProvider.get_tokenizer("some/path")
        mock_from_pretrained.assert_called_once_with("some/path")
        self.assertIs(result, mock_tok)


if __name__ == "__main__":
    unittest.main()
