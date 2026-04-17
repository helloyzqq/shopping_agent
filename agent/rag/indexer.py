"""FAISS-based vector indexer for the product knowledge base.

Uses ``sentence-transformers`` with the
``paraphrase-multilingual-MiniLM-L12-v2`` model to encode product texts
and builds a FAISS index for fast similarity search.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import faiss
import numpy as np

from .knowledge_base import ProductKnowledgeBase

_MODEL_NAME = "paraphrase-multilingual-MiniLM-L12-v2"


class FAISSIndexer:
    """Build, save, and load a FAISS index from a :class:`ProductKnowledgeBase`."""

    def __init__(self, model_name: str = _MODEL_NAME) -> None:
        self.model_name = model_name
        self.index: Optional[faiss.IndexFlatIP] = None
        self._model = None  # lazy-loaded

    # -- lazy model load -----------------------------------------------------

    def _get_model(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name)
        return self._model

    # -- build ---------------------------------------------------------------

    def build(self, kb: ProductKnowledgeBase) -> None:
        """Encode all texts from *kb* and build an inner-product FAISS index."""
        texts = kb.get_texts()
        if not texts:
            self.index = None
            return

        model = self._get_model()
        embeddings = model.encode(texts, show_progress_bar=False, normalize_embeddings=True)
        embeddings = np.asarray(embeddings, dtype="float32")

        dim = embeddings.shape[1]
        self.index = faiss.IndexFlatIP(dim)
        self.index.add(embeddings)

    # -- persistence ---------------------------------------------------------

    def save(self, path: str | Path) -> None:
        """Serialize the FAISS index to *path*."""
        if self.index is None:
            raise RuntimeError("No index to save. Call build() first.")
        faiss.write_index(self.index, str(path))

    def load(self, path: str | Path) -> None:
        """Load a previously saved FAISS index from *path*."""
        self.index = faiss.read_index(str(path))
