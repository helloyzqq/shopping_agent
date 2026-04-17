"""Tests for SmartShopConfig model configuration."""
import json
import unittest

from model.config import SmartShopConfig


class TestSmartShopConfig(unittest.TestCase):
    """Tests for SmartShopConfig default values, serialization, and MoE mode."""

    def test_default_config(self):
        """Verify all default parameter values for a ~300M model."""
        config = SmartShopConfig()

        # Model type
        self.assertEqual(config.model_type, "smartshop")

        # Core architecture
        self.assertEqual(config.hidden_size, 1024)
        self.assertEqual(config.num_hidden_layers, 16)
        self.assertEqual(config.vocab_size, 32000)

        # Attention
        self.assertEqual(config.num_attention_heads, 16)
        self.assertEqual(config.num_key_value_heads, 8)
        self.assertEqual(config.head_dim, 64)
        self.assertEqual(config.intermediate_size, 3584)

        # Position / RoPE
        self.assertEqual(config.max_position_embeddings, 8192)
        self.assertEqual(config.rope_theta, 1e5)

        # Normalization and activation
        self.assertEqual(config.rms_norm_eps, 1e-6)
        self.assertEqual(config.hidden_act, "silu")

        # Regularization and attention implementation
        self.assertEqual(config.dropout, 0.0)
        self.assertTrue(config.flash_attn)

        # Token IDs
        self.assertEqual(config.bos_token_id, 1)
        self.assertEqual(config.eos_token_id, 2)
        self.assertEqual(config.pad_token_id, 0)

        # MoE defaults (off by default)
        self.assertFalse(config.use_moe)
        self.assertEqual(config.num_experts, 4)
        self.assertEqual(config.num_experts_per_tok, 1)
        self.assertIsNone(config.moe_intermediate_size)
        self.assertTrue(config.norm_topk_prob)
        self.assertEqual(config.router_aux_loss_coef, 5e-4)

    def test_config_serialization(self):
        """Verify config can be serialized to and from JSON string."""
        config = SmartShopConfig()

        json_str = config.to_json_string()
        parsed = json.loads(json_str)

        # Verify key fields survive serialization round-trip
        self.assertEqual(parsed["hidden_size"], 1024)
        self.assertEqual(parsed["num_hidden_layers"], 16)
        self.assertEqual(parsed["vocab_size"], 32000)
        self.assertEqual(parsed["num_attention_heads"], 16)
        self.assertEqual(parsed["num_key_value_heads"], 8)
        self.assertEqual(parsed["head_dim"], 64)
        self.assertEqual(parsed["intermediate_size"], 3584)
        self.assertEqual(parsed["max_position_embeddings"], 8192)
        self.assertEqual(parsed["rope_theta"], 1e5)
        self.assertEqual(parsed["rms_norm_eps"], 1e-6)
        self.assertEqual(parsed["hidden_act"], "silu")
        self.assertEqual(parsed["dropout"], 0.0)
        self.assertTrue(parsed["flash_attn"])
        self.assertEqual(parsed["bos_token_id"], 1)
        self.assertEqual(parsed["eos_token_id"], 2)
        self.assertEqual(parsed["pad_token_id"], 0)
        self.assertFalse(parsed["use_moe"])
        self.assertEqual(parsed["num_experts"], 4)
        self.assertEqual(parsed["num_experts_per_tok"], 1)
        self.assertTrue(parsed["norm_topk_prob"])
        self.assertEqual(parsed["router_aux_loss_coef"], 5e-4)

        # model_type must appear in the serialized output
        self.assertEqual(parsed["model_type"], "smartshop")

    def test_moe_config(self):
        """Verify MoE-specific defaults when use_moe=True."""
        config = SmartShopConfig(use_moe=True)

        self.assertTrue(config.use_moe)
        self.assertEqual(config.num_experts, 4)
        self.assertEqual(config.num_experts_per_tok, 1)
        # moe_intermediate_size defaults to intermediate_size when not explicitly set
        self.assertEqual(config.moe_intermediate_size, config.intermediate_size)
        self.assertTrue(config.norm_topk_prob)
        self.assertEqual(config.router_aux_loss_coef, 5e-4)

    def test_custom_config(self):
        """Verify that overriding hidden_size and num_hidden_layers works."""
        config = SmartShopConfig(hidden_size=2048, num_hidden_layers=32)

        self.assertEqual(config.hidden_size, 2048)
        self.assertEqual(config.num_hidden_layers, 32)
        # All other values should retain their defaults
        self.assertEqual(config.vocab_size, 32000)
        self.assertEqual(config.num_attention_heads, 16)
        self.assertEqual(config.intermediate_size, 3584)
        self.assertEqual(config.model_type, "smartshop")


if __name__ == "__main__":
    unittest.main()
