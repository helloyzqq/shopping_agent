"""Product knowledge base backed by a JSONL file.

Each line in the JSONL file is expected to be a JSON object with at least
a ``"name"`` field and optional metadata fields.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional


class ProductKnowledgeBase:
    """In-memory collection of product records loaded from a JSONL file."""

    def __init__(self) -> None:
        self._records: List[Dict[str, Any]] = []

    # -- loading -------------------------------------------------------------

    def load_from_jsonl(self, path: str | Path) -> None:
        """Load product records from a JSONL file (one JSON object per line)."""
        path = Path(path)
        with path.open("r", encoding="utf-8") as fh:
            self._records = [json.loads(line) for line in fh if line.strip()]

    # -- accessors -----------------------------------------------------------

    def get_texts(self) -> List[str]:
        """Return a text representation for each record (for embedding)."""
        texts: List[str] = []
        for rec in self._records:
            # Build a readable string from known fields.
            parts = [rec.get("name", "")]
            if rec.get("category"):
                parts.append(rec["category"])
            if rec.get("brand"):
                parts.append(rec["brand"])
            if rec.get("features"):
                parts.extend(rec["features"])
            texts.append(" ".join(parts))
        return texts

    def get_metadata(self) -> List[Dict[str, Any]]:
        """Return the raw metadata dicts for each record."""
        return list(self._records)

    @property
    def size(self) -> int:
        return len(self._records)
