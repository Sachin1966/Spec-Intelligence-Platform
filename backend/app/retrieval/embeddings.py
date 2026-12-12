from __future__ import annotations

import hashlib
import re
from abc import ABC, abstractmethod
from typing import List, Optional

import numpy as np

from app.utils.logging import get_logger

logger = get_logger("retrieval.embeddings")


class BaseEmbedder(ABC):
    """Abstract dense embedding model interface."""

    dimension: int

    @abstractmethod
    def encode(self, texts: List[str]) -> np.ndarray:
        """Return L2-normalized float32 embeddings of shape (N, dimension)."""


class HashingEmbedder(BaseEmbedder):
    """
    Deterministic, zero-download feature-hashing embedder for fast offline testing.
    Preserves exact engineering identifier n-grams.
    """

    def __init__(self, dimension: int = 384) -> None:
        self.dimension = dimension

    def encode(self, texts: List[str]) -> np.ndarray:
        mat = np.zeros((len(texts), self.dimension), dtype=np.float32)
        for row_idx, text in enumerate(texts):
            tokens = re.findall(r"[A-Za-z0-9_.\-]+", text.lower())
            for tok in tokens:
                digest = hashlib.blake2b(tok.encode("utf-8"), digest_size=8).digest()
                idx = int.from_bytes(digest[:4], "little") % self.dimension
                sign = 1.0 if (digest[4] & 1) == 0 else -1.0
                mat[row_idx, idx] += sign
            norm = np.linalg.norm(mat[row_idx])
            if norm > 0:
                mat[row_idx] /= norm
        return mat


class SentenceTransformerEmbedder(BaseEmbedder):
    """Sentence-Transformers dense embedder with lazy loading."""

    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5") -> None:
        self.model_name = model_name
        self._model = None
        self.dimension = 384

    def _load(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            logger.info("Loading SentenceTransformer model: %s", self.model_name)
            self._model = SentenceTransformer(self.model_name)
            self.dimension = int(self._model.get_sentence_embedding_dimension() or 384)

    def encode(self, texts: List[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dimension), dtype=np.float32)
        self._load()
        vecs = self._model.encode(texts, normalize_embeddings=True, convert_to_numpy=True)
        return np.asarray(vecs, dtype=np.float32)


def get_embedder(model_name: str, use_hashing_fallback: bool = False) -> BaseEmbedder:
    if use_hashing_fallback or model_name == "hashing":
        return HashingEmbedder()
    return SentenceTransformerEmbedder(model_name=model_name)
