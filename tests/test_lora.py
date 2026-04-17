"""Tests for LoRA implementation."""
import os
import tempfile
import unittest

import torch
import torch.nn as nn

from model.config import SmartShopConfig
from model.model import SmartShopForCausalLM
from model.lora import LoRALayer, apply_lora, save_lora, load_lora


class TestLoRALayer(unittest.TestCase):
    """Tests for the LoRALayer wrapper."""

    def _make_linear(self) -> nn.Linear:
        return nn.Linear(64, 64, bias=False)

    def test_init_shapes(self):
        """A is (rank, in_features), B is (out_features, rank)."""
        linear = self._make_linear()
        lora = LoRALayer(linear, rank=8, alpha=16.0)
        self.assertEqual(lora.lora_A.shape, (8, 64))
        self.assertEqual(lora.lora_B.shape, (64, 8))

    def test_b_is_zero(self):
        """B should be initialized to zeros (LoRA starts as identity)."""
        linear = self._make_linear()
        lora = LoRALayer(linear)
        self.assertTrue(torch.all(lora.lora_B == 0))

    def test_a_is_gaussian(self):
        """A should be initialized from Gaussian(0, 0.02)."""
        linear = self._make_linear()
        lora = LoRALayer(linear)
        # Mean should be close to 0, std close to 0.02
        self.assertAlmostEqual(lora.lora_A.mean().item(), 0.0, delta=0.05)
        self.assertAlmostEqual(lora.lora_A.std().item(), 0.02, delta=0.02)

    def test_original_weight_frozen(self):
        """Original linear weight should be frozen after wrapping."""
        linear = self._make_linear()
        lora = LoRALayer(linear)
        self.assertFalse(lora.original_linear.weight.requires_grad)

    def test_lora_params_trainable(self):
        """LoRA A and B should require gradients."""
        linear = self._make_linear()
        lora = LoRALayer(linear)
        self.assertTrue(lora.lora_A.requires_grad)
        self.assertTrue(lora.lora_B.requires_grad)

    def test_forward_shape(self):
        """Output shape matches input shape."""
        linear = self._make_linear()
        lora = LoRALayer(linear)
        x = torch.randn(2, 10, 64)
        out = lora(x)
        self.assertEqual(out.shape, (2, 10, 64))

    def test_forward_matches_original_when_b_zero(self):
        """When B is zero, output equals original linear output."""
        linear = self._make_linear()
        original_weight = linear.weight.clone()
        lora = LoRALayer(linear)
        x = torch.randn(2, 10, 64)
        expected = torch.nn.functional.linear(x, original_weight)
        actual = lora(x)
        self.assertTrue(torch.allclose(actual, expected, atol=1e-6))

    def test_scaling_value(self):
        """scaling = alpha / rank."""
        linear = self._make_linear()
        lora = LoRALayer(linear, rank=16, alpha=32.0)
        self.assertEqual(lora.scaling, 32.0 / 16.0)

    def test_merge_modifies_weight(self):
        """merge() should fold the LoRA delta into the original weight."""
        linear = self._make_linear()
        lora = LoRALayer(linear, rank=4, alpha=8.0)
        # Set A and B to known values
        with torch.no_grad():
            nn.init.ones_(lora.lora_A)
            nn.init.ones_(lora.lora_B)
        weight_before = lora.original_linear.weight.clone()
        lora.merge()
        weight_after = lora.original_linear.weight
        # Weight should have changed
        self.assertFalse(torch.allclose(weight_before, weight_after))


class TestApplyLora(unittest.TestCase):
    """Tests for apply_lora function."""

    def test_apply_lora_wraps_square_linears(self):
        """All square Linear layers should be wrapped with LoRALayer."""
        config = SmartShopConfig()
        model = SmartShopForCausalLM(config)
        apply_lora(model, rank=8, alpha=16.0)

        lora_count = 0
        for name, module in model.named_modules():
            if isinstance(module, LoRALayer):
                lora_count += 1
                self.assertEqual(module.rank, 8)
                self.assertEqual(module.alpha, 16.0)
        # Should have at least one LoRA layer (attention projections)
        self.assertGreater(lora_count, 0)

    def test_non_square_linears_not_wrapped(self):
        """Linear layers where in != out should NOT be wrapped."""
        model = nn.Sequential(
            nn.Linear(64, 64, bias=False),   # square -> wrap
            nn.Linear(64, 128, bias=False),   # non-square -> skip
        )
        apply_lora(model, rank=4)
        self.assertIsInstance(model[0], LoRALayer)
        self.assertIsInstance(model[1], nn.Linear)  # not wrapped

    def test_target_modules_filter(self):
        """target_modules filters which layers get wrapped."""
        model = nn.Sequential(
            nn.Linear(64, 64, bias=False),
            nn.Linear(64, 64, bias=False),
        )
        # Named modules for Sequential: "0" and "1"
        apply_lora(model, rank=4, target_modules=["0"])
        self.assertIsInstance(model[0], LoRALayer)
        self.assertIsInstance(model[1], nn.Linear)  # not matched, not wrapped

    def test_apply_lora_returns_model(self):
        """apply_lora returns the same model object for chaining."""
        config = SmartShopConfig()
        model = SmartShopForCausalLM(config)
        result = apply_lora(model, rank=8)
        self.assertIs(result, model)


class TestSaveLoadLora(unittest.TestCase):
    """Tests for save_lora and load_lora round-trip."""

    def test_save_load_roundtrip(self):
        """Saved LoRA params should be identical after loading back."""
        config = SmartShopConfig()
        model = SmartShopForCausalLM(config)
        apply_lora(model, rank=8, alpha=16.0)

        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "lora.pth")
            save_lora(model, path)
            self.assertTrue(os.path.exists(path))

            # Load and verify params match
            saved = torch.load(path, map_location="cpu", weights_only=True)
            self.assertGreater(len(saved), 0)
            for name in saved:
                self.assertTrue("lora_A" in name or "lora_B" in name)

            # Mutate params, then restore
            for name, param in saved.items():
                saved[name] = param + 1.0

            # Re-create model and apply LoRA fresh
            model2 = SmartShopForCausalLM(config)
            apply_lora(model2, rank=8, alpha=16.0)
            load_lora(model2, path)

            # Verify restored params match original
            for name, param in model.named_parameters():
                if "lora_A" in name or "lora_B" in name:
                    param2 = dict(model2.named_parameters())[name]
                    self.assertTrue(
                        torch.allclose(param, param2),
                        f"Mismatch for {name}",
                    )

    def test_save_only_lora_params(self):
        """save_lora should NOT save non-LoRA parameters."""
        model = nn.Sequential(LoRALayer(nn.Linear(64, 64, bias=False), rank=4))
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "lora.pth")
            save_lora(model, path)
            saved = torch.load(path, map_location="cpu", weights_only=True)
            for name in saved:
                self.assertTrue("lora_A" in name or "lora_B" in name)

    def test_load_lora_raises_on_missing_param(self):
        """load_lora should raise if a saved param is not in the model."""
        model = nn.Sequential(LoRALayer(nn.Linear(64, 64, bias=False), rank=4))
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "lora.pth")
            save_lora(model, path)
            # Add an extra key to the saved file
            saved = torch.load(path, map_location="cpu", weights_only=True)
            saved["nonexistent.lora_A"] = torch.randn(4, 64)
            torch.save(saved, path)
            # Loading into the same model should raise
            with self.assertRaises(KeyError):
                load_lora(model, path)


if __name__ == "__main__":
    unittest.main()
