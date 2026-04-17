import pytest

def test_short_term_memory():
    from agent.core.memory import ShortTermMemory
    stm = ShortTermMemory(max_turns=5)
    stm.add_message("user", "我想买跑步鞋")
    stm.add_message("assistant", "好的，请问预算多少？")
    assert len(stm.messages) == 2
    # Verify messages are stored correctly
    assert stm.messages[0]["content"] == "我想买跑步鞋"
    assert stm.messages[1]["content"] == "好的，请问预算多少？"

def test_long_term_memory(tmp_path):
    from agent.core.memory import LongTermMemory
    ltm = LongTermMemory(db_path=str(tmp_path / "memory.db"))
    ltm.save_preference("user_1", {"category": "运动鞋", "brand": "Nike", "price_range": "[500, 1500]"})
    prefs = ltm.get_preferences("user_1")
    assert prefs["category"] == "运动鞋"

def test_working_memory():
    from agent.core.memory import WorkingMemory
    wm = WorkingMemory()
    wm.add_result("search", {"products": ["Nike Air Max"]})
    assert "search" in wm.results
    wm.clear()
    assert len(wm.results) == 0
