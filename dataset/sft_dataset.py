"""SFTDataset for supervised fine-tuning on chat data."""

import json
import os
import random
import torch
from torch.utils.data import Dataset
from datasets import load_dataset, Features, Value

os.environ["TOKENIZERS_PARALLELISM"] = "false"


# E-commerce themed system prompts for SmartShop
ECOMMERCE_SYSTEM_PROMPTS = [
    "你是SmartShop智能购物助手，致力于为用户提供专业的电商购物建议和商品推荐。",
    "你是SmartShop，一个专注于电商领域的智能助手，帮助用户找到最合适的商品。",
    "你是一个专业的购物顾问AI，擅长比较商品、分析性价比并提供购买建议。",
    "你是SmartShop购物助手，精通各类商品的特性，能为用户推荐最优质的产品。",
    "你是一个友好的电商助手，帮助用户在海量商品中找到最适合自己需求的商品。",
    "You are SmartShop, an intelligent shopping assistant that helps users find the best products.",
    "You are a knowledgeable e-commerce AI assistant specializing in product recommendations and comparisons.",
    "你是SmartShop，请根据用户的需求提供个性化的购物建议和商品对比分析。",
    "你是一个可靠的购物AI，能够准确回答关于商品规格、价格和用户评价的问题。",
    "You are SmartShop, a helpful e-commerce assistant that provides accurate product information and buying advice.",
]


def pre_processing_chat(conversations, add_system_ratio=0.2):
    """Add a random e-commerce system prompt to conversations with a given probability.

    If the conversation already contains a system message or includes tool definitions,
    it is returned unchanged.
    """
    # Preserve conversations with tool definitions as-is
    if any(conv.get("tools") for conv in conversations):
        return conversations

    # Do not add system if one already exists
    if conversations[0].get("role") == "system":
        return conversations

    if random.random() < add_system_ratio:
        system_prompt = {"role": "system", "content": random.choice(ECOMMERCE_SYSTEM_PROMPTS)}
        return [system_prompt] + conversations

    return conversations


def post_processing_chat(prompt_content, empty_think_ratio=0.2):
    """Probabilistically remove empty thinking tags from the formatted prompt."""
    if "\n\n" in prompt_content and random.random() > empty_think_ratio:
        # Remove empty think blocks
        import re
        prompt_content = re.sub(r"<think\s*>[\s]*</think\s*>", "", prompt_content)
    return prompt_content


class SFTDataset(Dataset):
    """Dataset for supervised fine-tuning on multi-turn chat data.

    Loads JSONL files with the format::

        {"conversations": [
            {"role": "user", "content": "..."},
            {"role": "assistant", "content": "..."},
            ...
        ]}

    Uses ``tokenizer.apply_chat_template`` to format conversations, then generates
    labels where only assistant tokens have non-ignored labels (non-(-100)).
    The assistant spans are detected using BOS/EOS token patterns.

    Args:
        jsonl_path: Path to a JSONL file with ``conversations`` entries.
        tokenizer: A HuggingFace tokenizer with chat template support.
        max_length: Maximum sequence length.
    """

    def __init__(self, jsonl_path: str, tokenizer, max_length: int = 1024):
        super().__init__()
        self.tokenizer = tokenizer
        self.max_length = max_length
        features = Features({
            "conversations": [{
                "role": Value("string"),
                "content": Value("string"),
                "reasoning_content": Value("string"),
                "tools": Value("string"),
                "tool_calls": Value("string"),
            }]
        })
        self.samples = load_dataset("json", data_files=jsonl_path, split="train", features=features)
        # Detect BOS/EOS patterns that bracket assistant content
        self.bos_id = tokenizer(
            f"{tokenizer.bos_token}assistant\n", add_special_tokens=False
        ).input_ids
        self.eos_id = tokenizer(
            f"{tokenizer.eos_token}\n", add_special_tokens=False
        ).input_ids

    def __len__(self) -> int:
        return len(self.samples)

    def create_chat_prompt(self, conversations):
        """Format conversations using the tokenizer's chat template."""
        messages = []
        tools = None
        for message in conversations:
            message = dict(message)
            if message.get("role") == "system" and message.get("tools"):
                tools = json.loads(message["tools"]) if isinstance(message["tools"], str) else message["tools"]
            if message.get("tool_calls") and isinstance(message["tool_calls"], str):
                message["tool_calls"] = json.loads(message["tool_calls"])
            messages.append(message)
        return self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=False,
            tools=tools,
        )

    def generate_labels(self, input_ids):
        """Generate label sequence where only assistant tokens are unmasked.

        Scans for BOS marker patterns to find assistant spans, and sets
        labels equal to input_ids within those spans, -100 elsewhere.
        """
        labels = [-100] * len(input_ids)
        i = 0
        while i < len(input_ids):
            if input_ids[i:i + len(self.bos_id)] == self.bos_id:
                start = i + len(self.bos_id)
                end = start
                while end < len(input_ids):
                    if input_ids[end:end + len(self.eos_id)] == self.eos_id:
                        break
                    end += 1
                for j in range(start, min(end + len(self.eos_id), self.max_length)):
                    labels[j] = input_ids[j]
                i = end + len(self.eos_id) if end < len(input_ids) else len(input_ids)
            else:
                i += 1
        return labels

    def __getitem__(self, index: int):
        sample = self.samples[index]
        conversations = pre_processing_chat(sample["conversations"])
        prompt = self.create_chat_prompt(conversations)
        prompt = post_processing_chat(prompt)
        input_ids = self.tokenizer(prompt).input_ids[:self.max_length]
        # Pad to max_length
        input_ids += [self.tokenizer.pad_token_id] * (self.max_length - len(input_ids))
        labels = self.generate_labels(input_ids)
        return torch.tensor(input_ids, dtype=torch.long), torch.tensor(labels, dtype=torch.long)
