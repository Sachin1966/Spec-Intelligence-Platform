from __future__ import annotations

import pickle
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from app.config import Settings, get_settings
from app.ingestion.pipeline import read_elements_jsonl
from app.multimodal.colpali import BaseVisualEmbedder, LightweightPatchEmbedder, maxsim_score
from app.multimodal.vlm import BaseVLMAdapter, get_vlm_adapter
from app.schemas.retrieval import VisualPageResult


class VisualPageIndex:
    """In-memory + disk-persisted multi-vector page index using MaxSim late interaction."""

    def __init__(self, embedder: Optional[BaseVisualEmbedder] = None) -> None:
        self.embedder = embedder or LightweightPatchEmbedder()
        self.entries: List[Dict[str, object]] = []

    def index_document_pages(
        self,
        doc_id: str,
        revision: str,
        page_images_dir: Path,
    ) -> int:
        doc_dir = page_images_dir / doc_id
        if not doc_dir.exists():
            return 0
        added = 0
        for img_path in sorted(doc_dir.glob("page_*.png")):
            try:
                page_num = int(img_path.stem.split("_")[1])
            except (IndexError, ValueError):
                continue
            vecs = self.embedder.embed_page_image(img_path)
            self.entries.append(
                {
                    "doc_id": doc_id,
                    "revision": revision,
                    "page": page_num,
                    "image_path": str(img_path),
                    "vecs": vecs,
                }
            )
            added += 1
        return added

    def search(
        self,
        query: str,
        k: int = 5,
        settings: Optional[Settings] = None,
        vlm: Optional[BaseVLMAdapter] = None,
        run_vlm: bool = False,
    ) -> List[VisualPageResult]:
        if not self.entries:
            return []
        settings = settings or get_settings()
        q_vecs = self.embedder.embed_query(query)

        scored = []
        for entry in self.entries:
            d_vecs: np.ndarray = entry["vecs"]  # type: ignore
            score = maxsim_score(q_vecs, d_vecs)
            scored.append((score, entry))
        scored.sort(key=lambda x: x[0], reverse=True)

        results: List[VisualPageResult] = []
        for score, entry in scored[:k]:
            doc_id = str(entry["doc_id"])
            page_num = int(entry["page"])  # type: ignore
            img_path = Path(str(entry["image_path"]))

            # Map vision hit back to text elements on that page
            elem_path = settings.processed_dir / doc_id / "elements.jsonl"
            mapped_ids = [
                e.element_id for e in read_elements_jsonl(elem_path) if e.page == page_num
            ]

            summary: Optional[str] = None
            if run_vlm and img_path.exists():
                vlm_adapter = vlm or get_vlm_adapter(settings)
                vlm_out = vlm_adapter.analyze_image(img_path, f"Extract evidence relevant to: {query}")
                summary = str(vlm_out.get("description", ""))

            results.append(
                VisualPageResult(
                    doc_id=doc_id,
                    document_revision=str(entry["revision"]),
                    page=page_num,
                    image_path=str(img_path),
                    score=round(score, 6),
                    retrieval_method=f"{self.embedder.name}_maxsim",
                    visual_summary=summary,
                    mapped_element_ids=mapped_ids,
                )
            )
        return results

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        with (directory / "visual_pages.pkl").open("wb") as f:
            pickle.dump(self.entries, f)

    def load(self, directory: Path) -> bool:
        path = directory / "visual_pages.pkl"
        if not path.exists():
            return False
        with path.open("rb") as f:
            self.entries = pickle.load(f)
        return True
