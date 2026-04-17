"""AgentRLDataset for tool-use / agent reinforcement learning."""

import json
import os
from torch.utils.data import Dataset

os.environ["TOKENIZERS_PARALLELISM"] = "false"


class AgentRLDataset(Dataset):
    """Dataset for agent reinforcement learning with tool use.

    Each sample returns raw ``messages``, ``tools``, and ground-truth ``gt``
    information.  A custom ``collate_fn`` is required when used with a
    DataLoader because samples have variable-length fields.

    Args:
        jsonl_path: Path to a JSONL file.  Each line should be a JSON object
            with ``conversations`` (list of message dicts) and ``gt`` fields.
        tokenizer: A HuggingFace tokenizer (used for metadata only).
        max_length: Maximum sequence length (used as metadata).
    """

    def __init__(self, jsonl_path: str, tokenizer, max_length: int = 1024):
        super().__init__()
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.samples = []
        with open(jsonl_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    self.samples.append(json.loads(line))

    def __len__(self) -> int:
        return len(self.samples)

    def parse_conversations(self, conversations):
        """Extract messages and tool definitions from conversation list.

        Returns:
            A tuple of (messages_without_last_turn, tools_or_None).
        """
        messages = []
        tools = None
        for message in conversations:
            message = dict(message)
            if message.get("role") == "system" and message.get("tools"):
                tools = (
                    json.loads(message["tools"])
                    if isinstance(message["tools"], str)
                    else message["tools"]
                )
            messages.append(message)
        # Return all turns except the last (assistant) for use as prompt
        return messages[:-1], tools

    def __getitem__(self, index: int):
        sample = self.samples[index]
        messages, tools = self.parse_conversations(sample["conversations"])
        return {
            "messages": messages,
            "tools": tools,
            "gt": sample["gt"],
        }


def agent_collate_fn(batch):
    """Custom collate function for AgentRLDataset.

    Since each sample contains variable-length lists (messages, tools, gt),
    we return them as-is in lists rather than trying to stack into tensors.

    Args:
        batch: List of dicts returned by ``AgentRLDataset.__getitem__``.

    Returns:
        A dict with keys ``messages``, ``tools``, ``gt``, each containing a
        list of the corresponding values from the batch.
    """
    return {
        "messages": [item["messages"] for item in batch],
        "tools": [item["tools"] for item in batch],
        "gt": [item["gt"] for item in batch],
    }
