"""PretrainDataset for next-token prediction on raw text data."""

import os
import torch
from torch.utils.data import Dataset
from datasets import load_dataset

os.environ["TOKENIZERS_PARALLELISM"] = "false"


class PretrainDataset(Dataset):
    """Dataset for pretraining with next-token prediction.

    Loads JSONL files with ``{"text": "..."}`` format via HuggingFace datasets.
    Each sample is tokenized, wrapped with BOS/EOS tokens, padded to
    ``max_length``, and padding positions are masked with -100 in labels.

    Args:
        data_path: Path to a JSONL file containing ``{"text": ...}`` entries.
        tokenizer: A HuggingFace tokenizer with ``bos_token_id``, ``eos_token_id``,
            and ``pad_token_id`` attributes.
        max_length: Maximum sequence length (padded / truncated).
    """

    def __init__(self, data_path: str, tokenizer, max_length: int = 512):
        super().__init__()
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.samples = load_dataset("json", data_files=data_path, split="train")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        sample = self.samples[index]
        # Reserve 2 positions for BOS and EOS tokens
        tokens = self.tokenizer(
            str(sample["text"]),
            add_special_tokens=False,
            max_length=self.max_length - 2,
            truncation=True,
        ).input_ids
        tokens = [self.tokenizer.bos_token_id] + tokens + [self.tokenizer.eos_token_id]
        # Pad to max_length
        padding_length = self.max_length - len(tokens)
        input_ids = tokens + [self.tokenizer.pad_token_id] * padding_length
        input_ids = torch.tensor(input_ids, dtype=torch.long)
        # Labels: same as input_ids but padding positions are -100
        labels = input_ids.clone()
        labels[input_ids == self.tokenizer.pad_token_id] = -100
        return input_ids, labels
