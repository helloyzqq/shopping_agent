"""Vector retriever for SmartShop-Agent.

Wraps a :class:`FAISSIndexer` and a :class:`ProductKnowledgeBase` to
provide ``retrieve(query, top_k)`` that returns the most relevant
products together with their relevance scores.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np

from .indexer import FAISSIndexer
from .knowledge_base import ProductKnowledgeBase


class Retriever:
    """Retrieve relevant products via vector similarity search."""

    def __init__(
        self,
        kb: ProductKnowledgeBase,
        indexer: Optional[FAISSIndexer] = None,
    ) -> None:
        self.kb = kb
        self.indexer = indexer or FAISSIndexer()

        # Ensure the index is built.
        if self.indexer.index is None and kb.size > 0:
            self.indexer.build(kb)

    def retrieve(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        """Return up to *top_k* products most similar to *query*.

        Each result dict contains:
        - ``"product"``: the original metadata dict from the knowledge base.
        - ``"score"``: the cosine similarity score (higher is better).
        """
        if self.indexer.index is None or self.kb.size == 0:
            return []

        model = self.indexer._get_model()
        query_vec = model.encode([query], show_progress_bar=False, normalize_embeddings=True)
        query_vec = np.asarray(query_vec, dtype="float32")

        # Search
        scores, indices = self.indexer.index.search(query_vec, min(top_k, self.kb.size))

        results: List[Dict[str, Any]] = []
        metadata = self.kb.get_metadata()
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0:
                continue
            results.append({
                "product": metadata[idx],
                "score": float(score),
            })
        return results
