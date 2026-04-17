"""SmartShop model configuration."""

from transformers import PretrainedConfig


class SmartShopConfig(PretrainedConfig):
    """Configuration for the SmartShop decoder-only transformer model.

    This config describes a ~300M parameter GPT-style model designed for
    e-commerce applications, with optional Mixture-of-Experts (MoE) support.

    Args:
        hidden_size: Dimension of hidden representations.
        num_hidden_layers: Number of transformer decoder layers.
        vocab_size: Vocabulary size of the tokenizer.
        num_attention_heads: Number of query attention heads.
        num_key_value_heads: Number of key/value heads for GQA (2:1 ratio by default).
        head_dim: Dimension of each attention head.
        intermediate_size: Dimension of the MLP intermediate layer.
        hidden_act: Activation function in the MLP.
        max_position_embeddings: Maximum sequence length.
        rope_theta: Base frequency for Rotary Position Embeddings.
        rms_norm_eps: Epsilon for RMS normalization.
        dropout: Dropout probability.
        flash_attn: Whether to use Flash Attention.
        use_moe: Whether to use Mixture-of-Experts in place of the MLP.
        num_experts: Total number of experts (when MoE is enabled).
        num_experts_per_tok: Number of experts selected per token.
        moe_intermediate_size: Intermediate size for each expert (defaults to intermediate_size).
        norm_topk_prob: Whether to normalize the top-k expert probabilities.
        router_aux_loss_coef: Coefficient for the router auxiliary loss.
        bos_token_id: Beginning-of-sequence token id.
        eos_token_id: End-of-sequence token id.
        pad_token_id: Padding token id.
    """

    model_type = "smartshop"

    def __init__(
        self,
        hidden_size=1024,
        num_hidden_layers=16,
        vocab_size=32000,
        num_attention_heads=16,
        num_key_value_heads=8,
        head_dim=64,
        intermediate_size=3584,
        hidden_act="silu",
        max_position_embeddings=8192,
        rope_theta=1e5,
        rms_norm_eps=1e-6,
        dropout=0.0,
        flash_attn=True,
        use_moe=False,
        num_experts=4,
        num_experts_per_tok=1,
        moe_intermediate_size=None,
        norm_topk_prob=True,
        router_aux_loss_coef=5e-4,
        bos_token_id=1,
        eos_token_id=2,
        pad_token_id=0,
        **kwargs,
    ):
        # Set custom attributes before calling super().__init__() because
        # PretrainedConfig's dataclass machinery invokes __post_init__() from
        # within super().__init__(), which needs these attributes to exist.
        self.hidden_size = hidden_size
        self.num_hidden_layers = num_hidden_layers
        self.vocab_size = vocab_size
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.head_dim = head_dim
        self.intermediate_size = intermediate_size
        self.hidden_act = hidden_act
        self.max_position_embeddings = max_position_embeddings
        self.rope_theta = rope_theta
        self.rms_norm_eps = rms_norm_eps
        self.dropout = dropout
        self.flash_attn = flash_attn
        self.use_moe = use_moe
        self.num_experts = num_experts
        self.num_experts_per_tok = num_experts_per_tok
        self.moe_intermediate_size = moe_intermediate_size
        self.norm_topk_prob = norm_topk_prob
        self.router_aux_loss_coef = router_aux_loss_coef

        super().__init__(
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            pad_token_id=pad_token_id,
            **kwargs,
        )

    def __post_init__(self, **kwargs):
        """Resolve derived defaults after initialization."""
        # When MoE is enabled and moe_intermediate_size is not set,
        # default it to intermediate_size.
        if self.use_moe and self.moe_intermediate_size is None:
            self.moe_intermediate_size = self.intermediate_size
        super().__post_init__(**kwargs)
