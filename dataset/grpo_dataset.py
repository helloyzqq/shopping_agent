"""RLAIFDataset for GRPO / RL fine-tuning.

Returns raw prompt strings rather than tokenized inputs, since tokenization
happens at rollout time during RL training.
"""

import os
import random
from torch.utils.data import Dataset
from datasets import load_dataset

os.environ["TOKENIZERS_PARALLELISM"] = "false"


class RLAIFDataset(Dataset):
    """Dataset for reinforcement learning from AI feedback (GRPO).

    Each sample returns a raw prompt string (not tokenized).  Tokenization is
    deferred to rollout time when the policy model generates completions.

    The ``thinking_ratio`` parameter controls how often the chat template is
    instructed to enable thinking / chain-of-thought mode.

    Args:
        jsonl_path: Path to a JSONL file with ``conversations`` entries.
        tokenizer: A HuggingFace tokenizer with chat template support.
        max_length: Maximum sequence length (used as metadata; actual truncation
            happens at rollout time).
        thinking_ratio: Probability of enabling thinking mode (0.0 to 1.0).
    """

    def __init__(
        self,
        jsonl_path: str,
        tokenizer,
        max_length: int = 1024,
        thinking_ratio: float = 0.5,
    ):
        super().__init__()
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.thinking_ratio = thinking_ratio
        self.samples = load_dataset("json", data_files=jsonl_path, split="train")
        self.bos_id = tokenizer(
            f"{tokenizer.bos_token}assistant", add_special_tokens=False
        ).input_ids
        self.eos_id = tokenizer(
            f"{tokenizer.eos_token}", add_special_tokens=False
        ).input_ids

    def __len__(self) -> int:
        return len(self.samples)

    def create_chat_prompt(self, conversations):
        """Format all turns except the last as a prompt for generation.

        Optionally enables thinking mode based on ``thinking_ratio``.
        """
        from dataset.sft_dataset import pre_processing_chat

        conversations = pre_processing_chat(conversations)
        use_thinking = random.random() < self.thinking_ratio
        return self.tokenizer.apply_chat_template(
            conversations[:-1],
            tokenize=False,
            open_thinking=use_thinking,
            add_generation_prompt=True,
        )

    def __getitem__(self, index: int):
        sample = self.samples[index]
        prompt = self.create_chat_prompt(sample["conversations"])
        return {
            "prompt": prompt,
            "answer": "",
        }
