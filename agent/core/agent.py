"""ShoppingAgent -- main ReAct loop for SmartShop-Agent.

Implements a Thought -> Action -> Observation cycle:
1.  Add user message to short-term memory.
2.  Recognise intent and plan available tools.
3.  For up to *max_turns* iterations:
    a.  Build the prompt with memory context and tool schemas.
    b.  Generate a response via the LLM backend.
    c.  Parse ``<tool_call name="...">...</tool_call`` blocks.
    d.  If no tool calls -> return the final answer.
    e.  Execute tools, add results to working memory, and loop.
4.  If max turns are exhausted, ask the model for a final answer.
"""

from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional

from ..backends.base import LLMBackend
from ..tools import get_all_tools, get_tool_schemas
from ..tools.base import Tool
from .intent import recognize_intent
from .memory import MemoryManager


class ShoppingAgent:
    """ReAct-style shopping assistant powered by an LLM backend and tools."""

    SYSTEM_PROMPT = (
        "你是SmartShop，一个专业的电商购物助手。你可以帮助用户搜索商品、对比价格、"
        "查看评价、推荐产品、查询库存和下单。请根据用户的需求选择合适的工具来完成任务。\n"
        "当需要调用工具时，请使用以下格式：\n"
        '<tool_call name="tool_name">\n'
        '{"param1": "value1"}\n'
        "</tool_call\n"
        "收到工具结果后，请根据结果继续处理或给出最终回答。"
    )

    # Regex to extract <tool_call name="...">payload</tool_call > blocks.
    _TOOL_CALL_RE = re.compile(
        r'<tool_call\s+name=["\']([^"\']+)["\']>\s*(.*?)\s*</tool_call\s*>',
        re.DOTALL,
    )

    def __init__(
        self,
        backend: LLMBackend,
        user_id: str = "default",
        memory_path: str = "memory.db",
        max_turns: int = 3,
    ) -> None:
        self.backend = backend
        self.tools: Dict[str, Tool] = {t.name: t for t in get_all_tools()}
        self.memory = MemoryManager(user_id, memory_path)
        self.max_turns = max_turns

    # -- tool call parsing ---------------------------------------------------

    def parse_tool_calls(self, text: str) -> List[Dict[str, Any]]:
        """Parse ``<tool_call name="...">...</tool_call`` blocks from *text*.

        Returns a list of dicts with keys ``"name"`` and ``"args"``.
        """
        calls: List[Dict[str, Any]] = []
        for m in self._TOOL_CALL_RE.finditer(text):
            name = m.group(1).strip()
            raw_args = m.group(2).strip()
            try:
                args = json.loads(raw_args) if raw_args else {}
            except json.JSONDecodeError:
                args = {}
            calls.append({"name": name, "args": args})
        return calls

    # -- tool execution ------------------------------------------------------

    def execute_tool(self, name: str, args: Dict[str, Any]) -> Dict[str, Any]:
        """Look up a tool by *name* and execute it with *args*."""
        tool = self.tools.get(name)
        if tool is None:
            return {"error": f"Unknown tool: {name}"}
        try:
            return tool.execute(**args)
        except Exception as exc:
            return {"error": str(exc)}

    # -- main chat loop ------------------------------------------------------

    def chat(self, user_input: str) -> str:
        """Process a single user turn and return the assistant's response."""
        # 1. Add user message to short-term memory.
        self.memory.short_term.add_message("user", user_input)

        # 2. Recognise intent.
        intent = recognize_intent(user_input)
        self.memory.short_term.set_intent(intent)

        # 3. ReAct loop.
        for _ in range(self.max_turns):
            # a. Build messages.
            messages = self._build_messages()

            # b. Generate response.
            response = self.backend.generate(
                messages=messages,
                tools=get_tool_schemas(),
            )

            # c. Parse tool calls.
            tool_calls = self.parse_tool_calls(response)

            # d. No tool calls -> final answer.
            if not tool_calls:
                self.memory.short_term.add_message("assistant", response)
                self.memory.extract_and_save(response)
                return response

            # e. Execute tools, add observations.
            observations: List[str] = []
            for call in tool_calls:
                result = self.execute_tool(call["name"], call["args"])
                self.memory.short_term.add_tool_call(call["name"], call["args"], result)
                self.memory.working.add_result(call["name"], result)
                observations.append(
                    f"[tool {call['name']} result]: {json.dumps(result, ensure_ascii=False)}"
                )

            # Add observations as a system message for the next iteration.
            obs_text = "\n".join(observations)
            self.memory.short_term.add_message("system", obs_text)

        # 4. Max turns reached -- ask for a final summary.
        messages = self._build_messages()
        messages.append({
            "role": "system",
            "content": "请根据以上工具结果，给出最终回答。",
        })
        response = self.backend.generate(messages=messages)
        self.memory.short_term.add_message("assistant", response)
        self.memory.extract_and_save(response)
        return response

    # -- helpers -------------------------------------------------------------

    def _build_messages(self) -> List[Dict[str, str]]:
        """Assemble the message list including system prompt and context."""
        msgs: List[Dict[str, str]] = [
            {"role": "system", "content": self.SYSTEM_PROMPT},
        ]
        context = self.memory.get_relevant_context()
        if context:
            msgs.append({"role": "system", "content": f"Context: {context}"})
        msgs.extend(self.memory.short_term.messages)
        return msgs
