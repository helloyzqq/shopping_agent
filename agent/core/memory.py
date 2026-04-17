"""Three-tier memory management for SmartShop-Agent.

ShortTermMemory  - in-memory conversation buffer with auto-trimming.
LongTermMemory   - SQLite-backed user preferences and action history.
WorkingMemory    - intermediate tool results and pending action queue.
MemoryManager    - unified facade over the three tiers.
"""

from __future__ import annotations

import json
import re
import sqlite3
import time
from pathlib import Path
from typing import Any, Dict, List, Optional


# ---------------------------------------------------------------------------
# Short-term memory
# ---------------------------------------------------------------------------

class ShortTermMemory:
    """Conversation-level memory with a bounded message list."""

    def __init__(self, max_turns: int = 20) -> None:
        self.max_turns = max_turns
        self.messages: List[Dict[str, str]] = []
        self.intent_state: Optional[str] = None
        self.tool_history: List[Dict[str, Any]] = []

    # -- messages --

    def add_message(self, role: str, content: str) -> None:
        """Append a message and auto-trim when the limit is exceeded."""
        self.messages.append({"role": role, "content": content})
        # Keep only the most recent *max_turns* messages.
        if len(self.messages) > self.max_turns:
            self.messages = self.messages[-self.max_turns:]

    # -- intent --

    def set_intent(self, intent: str) -> None:
        self.intent_state = intent

    # -- tool history --

    def add_tool_call(self, tool_name: str, args: Dict[str, Any], result: Any) -> None:
        self.tool_history.append({
            "tool": tool_name,
            "args": args,
            "result": result,
        })

    # -- context helpers --

    def get_context(self) -> str:
        """Return a human-readable summary for prompt injection."""
        parts: List[str] = []
        if self.intent_state:
            parts.append(f"[intent: {self.intent_state}]")
        if self.tool_history:
            parts.append("[recent tools: " + ", ".join(t["tool"] for t in self.tool_history[-5:]) + "]")
        return " ".join(parts)

    def clear(self) -> None:
        self.messages.clear()
        self.intent_state = None
        self.tool_history.clear()


# ---------------------------------------------------------------------------
# Long-term memory (SQLite)
# ---------------------------------------------------------------------------

class LongTermMemory:
    """Persistent storage for user preferences and action history."""

    def __init__(self, db_path: str = "memory.db") -> None:
        self.db_path = db_path
        self._ensure_tables()

    # -- internal --

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _ensure_tables(self) -> None:
        conn = self._connect()
        try:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS preferences (
                    user_id TEXT NOT NULL,
                    key     TEXT NOT NULL,
                    value   TEXT NOT NULL,
                    PRIMARY KEY (user_id, key)
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS history (
                    id        INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id   TEXT NOT NULL,
                    action    TEXT NOT NULL,
                    details   TEXT,
                    timestamp REAL NOT NULL
                )
                """
            )
            conn.commit()
        finally:
            conn.close()

    # -- preferences --

    def save_preference(self, user_id: str, prefs_dict: Dict[str, str]) -> None:
        conn = self._connect()
        try:
            for key, value in prefs_dict.items():
                conn.execute(
                    "INSERT OR REPLACE INTO preferences (user_id, key, value) VALUES (?, ?, ?)",
                    (user_id, key, value),
                )
            conn.commit()
        finally:
            conn.close()

    def get_preferences(self, user_id: str) -> Dict[str, str]:
        conn = self._connect()
        try:
            rows = conn.execute(
                "SELECT key, value FROM preferences WHERE user_id = ?",
                (user_id,),
            ).fetchall()
            return {row["key"]: row["value"] for row in rows}
        finally:
            conn.close()

    # -- history --

    def add_history(self, user_id: str, action: str, details: str = "") -> None:
        conn = self._connect()
        try:
            conn.execute(
                "INSERT INTO history (user_id, action, details, timestamp) VALUES (?, ?, ?, ?)",
                (user_id, action, details, time.time()),
            )
            conn.commit()
        finally:
            conn.close()

    def get_recent_history(self, user_id: str, limit: int = 10) -> List[Dict[str, Any]]:
        conn = self._connect()
        try:
            rows = conn.execute(
                "SELECT action, details, timestamp FROM history WHERE user_id = ? ORDER BY timestamp DESC LIMIT ?",
                (user_id, limit),
            ).fetchall()
            return [dict(row) for row in rows]
        finally:
            conn.close()


# ---------------------------------------------------------------------------
# Working memory
# ---------------------------------------------------------------------------

class WorkingMemory:
    """Scratch-pad for intermediate tool results and pending actions."""

    def __init__(self) -> None:
        self.results: Dict[str, Any] = {}
        self.pending_actions: List[Dict[str, Any]] = []

    def add_result(self, step: str, data: Any) -> None:
        self.results[step] = data

    def get_result(self, step: str) -> Optional[Any]:
        return self.results.get(step)

    def add_pending(self, action: Dict[str, Any]) -> None:
        self.pending_actions.append(action)

    def next_pending(self) -> Optional[Dict[str, Any]]:
        if self.pending_actions:
            return self.pending_actions.pop(0)
        return None

    def clear(self) -> None:
        self.results.clear()
        self.pending_actions.clear()


# ---------------------------------------------------------------------------
# Unified memory manager
# ---------------------------------------------------------------------------

class MemoryManager:
    """Facade combining short-term, long-term, and working memory."""

    # Patterns used to extract structured info from assistant responses.
    _PREF_PATTERNS: List[re.Pattern] = [
        re.compile(r"喜好的?品牌[是为：:\s]*(.+?)[。\n]", re.IGNORECASE),
        re.compile(r"偏好[是为：:\s]*(.+?)[。\n]", re.IGNORECASE),
        re.compile(r"预算[是为：:\s]*(.+?)[。\n]", re.IGNORECASE),
    ]
    _ACTION_PATTERNS: List[re.Pattern] = [
        re.compile(r"(搜索|查找|对比|比较|推荐|下单|购买)", re.IGNORECASE),
    ]

    def __init__(self, user_id: str = "default", db_path: str = "memory.db") -> None:
        self.user_id = user_id
        self.short_term = ShortTermMemory()
        self.long_term = LongTermMemory(db_path)
        self.working = WorkingMemory()

    # -- high-level helpers --------------------------------------------------

    def extract_and_save(self, text: str) -> None:
        """Parse an assistant response for key information and persist it."""
        # Extract preferences
        prefs: Dict[str, str] = {}
        for pat in self._PREF_PATTERNS:
            m = pat.search(text)
            if m:
                label = pat.pattern.split(r"[")[0].split("(")[-1]
                prefs[label] = m.group(1).strip()
        if prefs:
            self.long_term.save_preference(self.user_id, prefs)

        # Extract actions
        for pat in self._ACTION_PATTERNS:
            m = pat.search(text)
            if m:
                self.long_term.add_history(self.user_id, m.group(1), text[:200])

    def get_relevant_context(self) -> str:
        """Build a context string from all tiers for prompt injection."""
        parts: List[str] = []

        # Short-term context
        st_ctx = self.short_term.get_context()
        if st_ctx:
            parts.append(st_ctx)

        # Long-term preferences
        prefs = self.long_term.get_preferences(self.user_id)
        if prefs:
            pref_str = ", ".join(f"{k}: {v}" for k, v in prefs.items())
            parts.append(f"[user preferences: {pref_str}]")

        # Recent history
        history = self.long_term.get_recent_history(self.user_id, limit=3)
        if history:
            actions = ", ".join(h["action"] for h in history)
            parts.append(f"[recent actions: {actions}]")

        # Working memory results summary
        if self.working.results:
            steps = ", ".join(self.working.results.keys())
            parts.append(f"[completed steps: {steps}]")

        return " ".join(parts)

    def new_session(self) -> None:
        """Reset conversational state (short-term + working) for a new session."""
        self.short_term.clear()
        self.working.clear()
