from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import List

import cv2
import numpy as np

from app.utils.logging import get_logger

logger = get_logger("multimodal.colpali")


def maxsim_score(query_vecs: np.ndarray, doc_vecs: np.ndarray) -> float:
    """
    Late-interaction MaxSim operator (ColPali / ColQwen2.5):
    sum_i max_j (q_i . d_j)
    """
    if query_vecs.size == 0 or doc_vecs.size == 0:
        return 0.0
    sim = query_vecs @ doc_vecs.T
    return float(np.sum(np.max(sim, axis=1)))


class BaseVisualEmbedder(ABC):
    name: str = "base_visual"

    @abstractmethod
    def embed_page_image(self, image_path: Path) -> np.ndarray:
        """Return multi-vector patch embeddings of shape (num_patches, dim)."""

    @abstractmethod
    def embed_query(self, query: str) -> np.ndarray:
        """Return multi-vector query token embeddings of shape (num_tokens, dim)."""


class LightweightPatchEmbedder(BaseVisualEmbedder):
    """
    CPU-friendly deterministic patch/hash multi-vector embedder so MaxSim visual retrieval
    can be tested end-to-end without a GPU or downloading multi-GB ColQwen weights.
    """

    name = "lightweight_patch"

    def __init__(self, dim: int = 64) -> None:
        self.dim = dim

    def embed_page_image(self, image_path: Path) -> np.ndarray:
        img = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
        if img is None:
            return np.zeros((1, self.dim), dtype=np.float32)
        resized = cv2.resize(img, (32, 32), interpolation=cv2.INTER_AREA)
        # 4x4 grid of 8x8 patches -> 16 patch vectors of length 64
        patches: List[np.ndarray] = []
        for r in range(0, 32, 8):
            for c in range(0, 32, 8):
                vec = resized[r : r + 8, c : c + 8].flatten().astype(np.float32)
                norm = np.linalg.norm(vec)
                if norm > 0:
                    vec /= norm
                patches.append(vec)
        return np.stack(patches, axis=0)

    def embed_query(self, query: str) -> np.ndarray:
        tokens = [t for t in query.lower().split() if t]
        if not tokens:
            return np.zeros((1, self.dim), dtype=np.float32)
        vecs = np.zeros((len(tokens), self.dim), dtype=np.float32)
        for i, tok in enumerate(tokens):
            for ch_idx, ch in enumerate(tok.encode("utf-8")):
                vecs[i, (ch + ch_idx * 7) % self.dim] += 1.0
            norm = np.linalg.norm(vecs[i])
            if norm > 0:
                vecs[i] /= norm
        return vecs


class ColQwenAdapter(BaseVisualEmbedder):
    """ColQwen2.5 / ColPali late-interaction adapter (requires GPU + colpali-engine)."""

    name = "colqwen2.5"

    def __init__(self, model_id: str = "vidore/colqwen2.5-v0.2") -> None:
        self.model_id = model_id

    def embed_page_image(self, image_path: Path) -> np.ndarray:
        raise RuntimeError(
            f"{self.model_id} requires colpali-engine and a CUDA GPU (>8 GB VRAM). "
            "Set ENABLE_VISION_RETRIEVAL=false or use LightweightPatchEmbedder for CPU testing."
        )

    def embed_query(self, query: str) -> np.ndarray:
        raise RuntimeError(f"{self.model_id} requires colpali-engine and a CUDA GPU.")
