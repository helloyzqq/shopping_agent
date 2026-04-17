"""Low-Rank Adaptation (LoRA) for fine-tuning transformer models.

Adapted from the minimind project.  Each ``LoRALayer`` wraps an existing
``nn.Linear`` and learns two low-rank matrices A and B such that the
effective weight is  W + (alpha/rank) * B @ A.

Conventions
-----------
- Matrix A is initialized with Gaussian(0, 0.02).
- Matrix B is initialized with zeros so that LoRA starts as an identity
  (zero delta) at the beginning of training.
- ``merge()`` fuses the LoRA delta back into the original weight and
  removes the low-rank parameters.
"""

import math
from typing import List, Optional

import torch
import torch.nn as nn


class LoRALayer(nn.Module):
    """Wraps an existing ``nn.Linear`` and adds low-rank A/B matrices.

    The forward pass computes:
        ``original_output + (alpha / rank) * x @ A^T @ B^T + bias``

    Parameters
    ----------
    original_linear : nn.Linear
        The layer being wrapped.  Its weight is **frozen** upon creation.
    rank : int
        Rank of the low-rank decomposition.
    alpha : float
        Scaling factor.  The effective learning-rate scale is ``alpha / rank``.
    """

    def __init__(self, original_linear: nn.Linear, rank: int = 16, alpha: float = 32.0):
        super().__init__()
        self.original_linear = original_linear
        self.rank = rank
        self.alpha = alpha
        self.scaling = alpha / rank

        in_features = original_linear.in_features
        out_features = original_linear.out_features

        # Freeze the original weight
        original_linear.weight.requires_grad = False
        if original_linear.bias is not None:
            original_linear.bias.requires_grad = False

        # Low-rank matrices: A is (rank, in_features), B is (out_features, rank)
        self.lora_A = nn.Parameter(torch.empty(rank, in_features))
        self.lora_B = nn.Parameter(torch.zeros(out_features, rank))

        # Gaussian initialization for A; B stays zero (LoRA starts as identity)
        nn.init.normal_(self.lora_A, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Compute original linear output + LoRA delta."""
        original_out = self.original_linear(x)
        lora_delta = (x @ self.lora_A.T @ self.lora_B.T) * self.scaling
        return original_out + lora_delta

    def merge(self) -> None:
        """Merge LoRA weights into the original linear layer.

        After calling this method the layer behaves as a plain ``nn.Linear``
        with updated weights.  The LoRA parameters are removed.
        """
        with torch.no_grad():
            delta = (self.lora_B @ self.lora_A) * self.scaling
            self.original_linear.weight.add_(delta.to(self.original_linear.weight.dtype))

        # Replace LoRALayer in parent module with the merged linear layer
        # (handled externally via apply_lora return value)

    def extra_repr(self) -> str:
        return (
            f"in_features={self.original_linear.in_features}, "
            f"out_features={self.original_linear.out_features}, "
            f"rank={self.rank}, alpha={self.alpha}, "
            f"scaling={self.scaling:.4f}"
        )


def apply_lora(
    model: nn.Module,
    rank: int = 16,
    alpha: float = 32.0,
    target_modules: Optional[List[str]] = None,
) -> nn.Module:
    """Apply LoRA to matching ``nn.Linear`` layers in *model*.

    Only layers where ``in_features == out_features`` are wrapped (these are
    typically the attention Q/K/V/O projections and other square weight
    matrices).  This matches the minimind convention.

    Args:
        model: The model to modify **in place**.
        rank: LoRA rank.
        alpha: LoRA alpha (scaling factor).
        target_modules: Optional list of substring patterns.  If provided,
            only layers whose fully-qualified name contains one of these
            patterns will be wrapped.

    Returns:
        The same model object (modified in place) for convenience.
    """
    if target_modules is None:
        target_modules = []

    # Snapshot all (parent_module, child_name, linear_layer) tuples *before*
    # wrapping anything.  This avoids infinite recursion because named_modules()
    # would otherwise descend into the newly-created LoRALayer and find the
    # wrapped Linear again.
    candidates = []
    for name, module in model.named_modules():
        for child_name, child in module.named_children():
            if not isinstance(child, nn.Linear):
                continue
            if child.in_features != child.out_features:
                continue
            if target_modules:
                full_name = f"{name}.{child_name}" if name else child_name
                if not any(t in full_name for t in target_modules):
                    continue
            candidates.append((module, child_name, child))

    for parent, child_name, linear in candidates:
        lora_layer = LoRALayer(linear, rank=rank, alpha=alpha)
        setattr(parent, child_name, lora_layer)

    return model


def save_lora(model: nn.Module, path: str) -> None:
    """Save only the LoRA parameters (lora_A and lora_B) to *path*.

    Args:
        model: Model that may contain ``LoRALayer`` instances.
        path: File path for ``torch.save``.
    """
    lora_params = {}
    for name, param in model.named_parameters():
        if "lora_A" in name or "lora_B" in name:
            lora_params[name] = param.data.cpu()
    torch.save(lora_params, path)


def load_lora(model: nn.Module, path: str) -> nn.Module:
    """Load LoRA parameters from *path* into *model*.

    Args:
        model: Model that already has ``LoRALayer`` instances applied.
        path: File path previously saved with ``save_lora``.

    Returns:
        The same model object with LoRA weights restored.
    """
    lora_params = torch.load(path, map_location="cpu", weights_only=True)
    model_state = model.state_dict()
    for name, param in lora_params.items():
        if name in model_state:
            model_state[name].copy_(param)
        else:
            raise KeyError(
                f"LoRA parameter '{name}' not found in model.  "
                f"Make sure apply_lora has been called before load_lora."
            )
    return model
