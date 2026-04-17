"""Tests for SmartShop model components."""
import math
import unittest

import torch
import torch.nn as nn

from model.config import SmartShopConfig
from model.model import (
    RMSNorm,
    precompute_freqs_cis,
    apply_rotary_pos_emb,
    repeat_kv,
    Attention,
    FeedForward,
    MOEFeedForward,
    SmartShopBlock,
    SmartShopModel,
    SmartShopForCausalLM,
)


class TestRMSNorm(unittest.TestCase):
    """Tests for RMSNorm layer."""

    def test_output_shape(self):
        """Input (2, 10, 64) -> same shape."""
        norm = RMSNorm(64)
        x = torch.randn(2, 10, 64)
        out = norm(x)
        self.assertEqual(out.shape, x.shape)

    def test_norm_value(self):
        """RMS of output should be close to 1.0 per feature."""
        norm = RMSNorm(64)
        x = torch.randn(2, 10, 64)
        out = norm(x)
        # RMS along last dim should be approximately equal to weight (initialized to 1)
        rms = out.float().pow(2).mean(-1).sqrt()
        self.assertTrue(torch.allclose(rms, torch.ones_like(rms), atol=1e-2))


class TestRoPE(unittest.TestCase):
    """Tests for Rotary Position Embeddings."""

    def test_precompute_shape(self):
        """cos/sin shape (128, 64)."""
        cos, sin = precompute_freqs_cis(dim=64, end=128)
        self.assertEqual(cos.shape, (128, 64))
        self.assertEqual(sin.shape, (128, 64))

    def test_apply_rope(self):
        """Shapes preserved after applying RoPE."""
        batch, seq_len, heads, dim = 2, 10, 4, 64
        q = torch.randn(batch, seq_len, heads, dim)
        k = torch.randn(batch, seq_len, heads, dim)
        cos, sin = precompute_freqs_cis(dim=dim, end=seq_len)
        q_out, k_out = apply_rotary_pos_emb(q, k, cos, sin)
        self.assertEqual(q_out.shape, q.shape)
        self.assertEqual(k_out.shape, k.shape)


class TestRepeatKV(unittest.TestCase):
    """Tests for repeat_kv (GQA broadcast)."""

    def test_repeat(self):
        """(1, 10, 8, 64) with n_rep=2 -> (1, 10, 16, 64)."""
        x = torch.randn(1, 10, 8, 64)
        out = repeat_kv(x, n_rep=2)
        self.assertEqual(out.shape, (1, 10, 16, 64))

    def test_no_repeat(self):
        """n_rep=1 returns same tensor."""
        x = torch.randn(1, 10, 8, 64)
        out = repeat_kv(x, n_rep=1)
        self.assertTrue(torch.equal(out, x))


class TestAttention(unittest.TestCase):
    """Tests for Attention with GQA."""

    def test_forward(self):
        """Output shape matches input hidden_size."""
        config = SmartShopConfig()
        attn = Attention(config)
        x = torch.randn(2, 10, config.hidden_size)
        cos, sin = precompute_freqs_cis(dim=config.head_dim, end=10)
        out, _ = attn(x, (cos, sin))
        self.assertEqual(out.shape, (2, 10, config.hidden_size))

    def test_kv_cache(self):
        """Cache concatenation works."""
        config = SmartShopConfig()
        attn = Attention(config)
        x = torch.randn(1, 5, config.hidden_size)
        cos, sin = precompute_freqs_cis(dim=config.head_dim, end=10)
        # First pass
        out1, kv1 = attn(x, (cos[:5], sin[:5]), use_cache=True)
        self.assertIsNotNone(kv1)
        k, v = kv1
        self.assertEqual(k.shape[1], 5)
        # Second pass with cache
        x2 = torch.randn(1, 3, config.hidden_size)
        out2, kv2 = attn(x2, (cos[5:8], sin[5:8]), past_key_value=kv1, use_cache=True)
        self.assertEqual(kv2[0].shape[1], 8)  # 5 + 3


class TestFeedForward(unittest.TestCase):
    """Tests for SwiGLU FeedForward."""

    def test_forward(self):
        """Shape preserved."""
        config = SmartShopConfig()
        ff = FeedForward(config)
        x = torch.randn(2, 10, config.hidden_size)
        out = ff(x)
        self.assertEqual(out.shape, (2, 10, config.hidden_size))


class TestMOE(unittest.TestCase):
    """Tests for Mixture-of-Experts FeedForward."""

    def test_forward(self):
        """Shape preserved and aux_loss exists."""
        config = SmartShopConfig(use_moe=True)
        config.__post_init__()
        moe = MOEFeedForward(config)
        moe.train()
        x = torch.randn(2, 10, config.hidden_size)
        out = moe(x)
        self.assertEqual(out.shape, (2, 10, config.hidden_size))
        self.assertTrue(hasattr(moe, 'aux_loss'))
        self.assertIsNotNone(moe.aux_loss)


class TestBlock(unittest.TestCase):
    """Tests for SmartShopBlock."""

    def test_forward(self):
        """Shape preserved."""
        config = SmartShopConfig()
        block = SmartShopBlock(0, config)
        x = torch.randn(2, 10, config.hidden_size)
        cos, sin = precompute_freqs_cis(dim=config.head_dim, end=10)
        out, _ = block(x, (cos, sin))
        self.assertEqual(out.shape, (2, 10, config.hidden_size))


class TestFullModel(unittest.TestCase):
    """Tests for full SmartShopForCausalLM."""

    def test_causal_lm_forward(self):
        """Loss is not None and logits shape correct."""
        config = SmartShopConfig()
        model = SmartShopForCausalLM(config)
        input_ids = torch.randint(0, config.vocab_size, (2, 10))
        labels = input_ids.clone()
        outputs = model(input_ids=input_ids, labels=labels)
        self.assertIsNotNone(outputs.loss)
        self.assertEqual(outputs.logits.shape[:2], (2, 10))
        self.assertEqual(outputs.logits.shape[2], config.vocab_size)

    def test_generate(self):
        """Generates correct number of tokens."""
        config = SmartShopConfig()
        model = SmartShopForCausalLM(config)
        model.eval()
        input_ids = torch.randint(0, config.vocab_size, (1, 5))
        attention_mask = torch.ones_like(input_ids)
        generated = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=3,
            eos_token_id=config.eos_token_id,
        )
        # Should have original 5 + 3 new tokens = 8
        self.assertEqual(generated.shape[1], 8)

    def test_param_count(self):
        """Model should have approximately 300M parameters (250M < total < 350M)."""
        config = SmartShopConfig()
        model = SmartShopForCausalLM(config)
        total = sum(p.numel() for p in model.parameters())
        self.assertGreater(total, 250_000_000, f"Too few params: {total:,}")
        self.assertLess(total, 350_000_000, f"Too many params: {total:,}")


if __name__ == "__main__":
    unittest.main()
