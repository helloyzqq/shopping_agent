"""Tests for dataset classes and synthetic data generation."""

import json
import os
import sys
import tempfile
import unittest

# Ensure the project root is on the path so imports work
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts.generate_data import (
    generate_pretrain_data,
    generate_sft_data,
    generate_grpo_data,
    generate_agent_data,
)


class TestPretrainDataFormat(unittest.TestCase):
    """Validate pretrain data format: each entry must have a 'text' field."""

    def test_pretrain_data_has_text_field(self):
        data = generate_pretrain_data(num_samples=20)
        self.assertGreater(len(data), 0)
        for item in data:
            self.assertIn("text", item)
            self.assertIsInstance(item["text"], str)
            self.assertGreater(len(item["text"]), 0)

    def test_pretrain_data_contains_product_info(self):
        data = generate_pretrain_data(num_samples=50)
        all_text = " ".join(item["text"] for item in data)
        # Should contain at least one product name
        product_names = ["Nike Air Max 270", "Adidas Ultraboost 22", "iPhone 15 Pro",
                         "小米14", "MacBook Air M3"]
        found = any(name in all_text for name in product_names)
        self.assertTrue(found, "Pretrain data should contain at least one product name")

    def test_pretrain_data_request_count(self):
        data = generate_pretrain_data(num_samples=100)
        self.assertEqual(len(data), 100)


class TestSFTDataFormat(unittest.TestCase):
    """Validate SFT data format: each entry must have 'conversations' with roles."""

    def test_sft_data_has_conversations(self):
        data = generate_sft_data()
        self.assertGreater(len(data), 0)
        for item in data:
            self.assertIn("conversations", item)
            convs = item["conversations"]
            self.assertIsInstance(convs, list)
            self.assertGreater(len(convs), 0)
            for msg in convs:
                self.assertIn("role", msg)
                self.assertIn("content", msg)
                self.assertIn(msg["role"], ("user", "assistant", "system"))

    def test_sft_data_has_user_assistant_pairs(self):
        data = generate_sft_data()
        for item in data:
            convs = item["conversations"]
            roles = [msg["role"] for msg in convs]
            self.assertIn("user", roles, "SFT conversations must have at least one user message")
            self.assertIn("assistant", roles, "SFT conversations must have at least one assistant message")

    def test_sft_data_has_multi_turn(self):
        data = generate_sft_data()
        # At least some conversations should be multi-turn
        multi_turn = [item for item in data if len(item["conversations"]) > 2]
        self.assertGreater(len(multi_turn), 0, "Some SFT conversations should be multi-turn")


class TestGRPODataFormat(unittest.TestCase):
    """Validate GRPO data format: same structure as SFT."""

    def test_grpo_data_has_conversations(self):
        data = generate_grpo_data()
        self.assertGreater(len(data), 0)
        for item in data:
            self.assertIn("conversations", item)
            self.assertIsInstance(item["conversations"], list)

    def test_grpo_data_roles(self):
        data = generate_grpo_data()
        for item in data:
            for msg in item["conversations"]:
                self.assertIn("role", msg)
                self.assertIn("content", msg)


class TestAgentDataFormat(unittest.TestCase):
    """Validate agent RL data format: conversations + ground truth."""

    def test_agent_data_has_required_fields(self):
        data = generate_agent_data()
        self.assertGreater(len(data), 0)
        for item in data:
            self.assertIn("conversations", item)
            self.assertIn("gt", item)

    def test_agent_data_has_tool_definitions(self):
        data = generate_agent_data()
        for item in data:
            convs = item["conversations"]
            # First message should be system with tools
            self.assertEqual(convs[0]["role"], "system")
            self.assertIn("tools", convs[0])
            tools = json.loads(convs[0]["tools"]) if isinstance(convs[0]["tools"], str) else convs[0]["tools"]
            self.assertIsInstance(tools, list)
            self.assertGreater(len(tools), 0)

    def test_agent_data_has_tool_calls(self):
        data = generate_agent_data()
        for item in data:
            convs = item["conversations"]
            # At least one assistant message should have tool_calls
            has_tool_calls = any(
                msg.get("tool_calls") is not None
                for msg in convs
                if msg["role"] == "assistant"
            )
            self.assertTrue(has_tool_calls, "Agent conversations must include tool calls")

    def test_agent_data_gt_structure(self):
        data = generate_agent_data()
        for item in data:
            gt = item["gt"]
            self.assertIn("expected_tools", gt)
            self.assertIn("intent", gt)
            self.assertIsInstance(gt["expected_tools"], list)


class TestDataWriting(unittest.TestCase):
    """Test that data can be written to JSONL files and re-read."""

    def test_write_and_read_jsonl(self):
        from scripts.generate_data import write_jsonl

        data = [{"text": "hello world"}, {"text": "test 123"}]
        with tempfile.TemporaryDirectory() as tmpdir:
            filepath = os.path.join(tmpdir, "test", "data.jsonl")
            write_jsonl(data, filepath)

            # Read back
            self.assertTrue(os.path.exists(filepath))
            with open(filepath, "r", encoding="utf-8") as f:
                lines = f.readlines()
            self.assertEqual(len(lines), 2)
            for line, expected in zip(lines, data):
                self.assertEqual(json.loads(line), expected)

    def test_full_pipeline_generates_all_files(self):
        """Run generate_data with a temp output dir and verify all files exist."""
        from scripts.generate_data import main

        with tempfile.TemporaryDirectory() as tmpdir:
            # Patch sys.argv for the main function
            old_argv = sys.argv
            sys.argv = ["generate_data.py", "--output-dir", tmpdir, "--num-pretrain", "10"]
            try:
                main()
            finally:
                sys.argv = old_argv

            expected_files = [
                os.path.join(tmpdir, "pretrain", "pretrain_data.jsonl"),
                os.path.join(tmpdir, "sft", "sft_data.jsonl"),
                os.path.join(tmpdir, "grpo", "grpo_data.jsonl"),
                os.path.join(tmpdir, "agent", "agent_data.jsonl"),
            ]
            for filepath in expected_files:
                self.assertTrue(os.path.exists(filepath), f"Expected file {filepath} to exist")
                with open(filepath, "r", encoding="utf-8") as f:
                    lines = [l for l in f.readlines() if l.strip()]
                self.assertGreater(len(lines), 0, f"File {filepath} should not be empty")


class TestDatasetImports(unittest.TestCase):
    """Verify that dataset classes can be imported (structural check)."""

    def test_import_pretrain_dataset(self):
        from dataset.pretrain_dataset import PretrainDataset
        self.assertTrue(callable(PretrainDataset))

    def test_import_sft_dataset(self):
        from dataset.sft_dataset import SFTDataset
        self.assertTrue(callable(SFTDataset))

    def test_import_grpo_dataset(self):
        from dataset.grpo_dataset import RLAIFDataset
        self.assertTrue(callable(RLAIFDataset))

    def test_import_agent_dataset(self):
        from dataset.agent_dataset import AgentRLDataset, agent_collate_fn
        self.assertTrue(callable(AgentRLDataset))
        self.assertTrue(callable(agent_collate_fn))

    def test_import_pre_processing_chat(self):
        from dataset.sft_dataset import pre_processing_chat
        self.assertTrue(callable(pre_processing_chat))


class TestAgentCollateFn(unittest.TestCase):
    """Test the custom collate function for AgentRLDataset."""

    def test_collate_returns_lists(self):
        from dataset.agent_dataset import agent_collate_fn

        batch = [
            {"messages": [{"role": "user", "content": "hi"}], "tools": None, "gt": {"intent": "greet"}},
            {"messages": [{"role": "user", "content": "bye"}], "tools": [{"type": "function"}], "gt": {"intent": "farewell"}},
        ]
        result = agent_collate_fn(batch)
        self.assertIn("messages", result)
        self.assertIn("tools", result)
        self.assertIn("gt", result)
        self.assertEqual(len(result["messages"]), 2)
        self.assertEqual(len(result["tools"]), 2)
        self.assertEqual(len(result["gt"]), 2)
        self.assertIsNone(result["tools"][0])
        self.assertEqual(result["tools"][1], [{"type": "function"}])


class TestPreProcessingChat(unittest.TestCase):
    """Test the pre_processing_chat helper from sft_dataset."""

    def test_adds_system_prompt_sometimes(self):
        from dataset.sft_dataset import pre_processing_chat

        convs = [{"role": "user", "content": "hello"}]
        # Run many times to check probability
        results = [pre_processing_chat(convs, add_system_ratio=1.0) for _ in range(10)]
        for result in results:
            self.assertEqual(result[0]["role"], "system")

    def test_no_system_when_ratio_zero(self):
        from dataset.sft_dataset import pre_processing_chat

        convs = [{"role": "user", "content": "hello"}]
        for _ in range(20):
            result = pre_processing_chat(convs, add_system_ratio=0.0)
            self.assertEqual(result[0]["role"], "user")

    def test_preserves_existing_system(self):
        from dataset.sft_dataset import pre_processing_chat

        convs = [
            {"role": "system", "content": "custom system"},
            {"role": "user", "content": "hello"},
        ]
        result = pre_processing_chat(convs, add_system_ratio=1.0)
        self.assertEqual(result[0]["content"], "custom system")

    def test_preserves_tools_conversations(self):
        from dataset.sft_dataset import pre_processing_chat

        convs = [
            {"role": "system", "content": "sys", "tools": "[{}]"},
            {"role": "user", "content": "hello"},
        ]
        result = pre_processing_chat(convs, add_system_ratio=1.0)
        self.assertEqual(len(result), 2)  # Unchanged


if __name__ == "__main__":
    unittest.main()
