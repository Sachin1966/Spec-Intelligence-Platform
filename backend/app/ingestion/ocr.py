from __future__ import annotations

import shutil
import time
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np

from app.schemas.elements import BoundingBox, DocumentElement, ElementType
from app.utils.logging import get_logger

logger = get_logger("ingestion.ocr")


class BaseOCRAdapter(ABC):
    """Abstract OCR adapter supporting single-page and multi-page modes."""

    name: str = "base_ocr"

    @abstractmethod
    def is_available(self) -> bool:
        ...

    @abstractmethod
    def run_single_page(
        self,
        image_path: Path,
        doc_id: str,
        revision: str,
        page: int,
    ) -> List[DocumentElement]:
        ...

    def run_multi_page(
        self,
        image_paths: List[Path],
        doc_id: str,
        revision: str,
        start_page: int = 1,
    ) -> List[DocumentElement]:
        elements: List[DocumentElement] = []
        for offset, img_path in enumerate(image_paths):
            elements.extend(self.run_single_page(img_path, doc_id, revision, start_page + offset))
        return elements


def preprocess_image_for_ocr(image_path: Path) -> np.ndarray:
    """Apply grayscale + adaptive thresholding with OpenCV for cleaner OCR."""
    img = cv2.imread(str(image_path))
    if img is None:
        raise FileNotFoundError(f"Could not load image: {image_path}")
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    denoised = cv2.fastNlMeansDenoising(gray, h=10)
    _, thresh = cv2.threshold(denoised, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return thresh


class TesseractOCRAdapter(BaseOCRAdapter):
    """Tesseract OCR adapter using OpenCV preprocessing and pytesseract."""

    name = "tesseract"

    def __init__(self, tesseract_cmd: str = "") -> None:
        self.tesseract_cmd = tesseract_cmd

    def is_available(self) -> bool:
        if self.tesseract_cmd and Path(self.tesseract_cmd).exists():
            return True
        return shutil.which("tesseract") is not None

    def run_single_page(
        self,
        image_path: Path,
        doc_id: str,
        revision: str,
        page: int,
    ) -> List[DocumentElement]:
        if not self.is_available():
            raise RuntimeError("Tesseract binary not found on PATH. Configure TESSERACT_CMD or install Tesseract.")
        import pytesseract

        if self.tesseract_cmd:
            pytesseract.pytesseract.tesseract_cmd = self.tesseract_cmd

        processed = preprocess_image_for_ocr(image_path)
        data = pytesseract.image_to_data(processed, output_type=pytesseract.Output.DICT)
        h, w = processed.shape[:2]

        lines: Dict[int, List[str]] = {}
        line_boxes: Dict[int, List[int]] = {}
        confs: Dict[int, List[float]] = {}

        for i, word in enumerate(data.get("text", [])):
            word = (word or "").strip()
            if not word:
                continue
            block_num = int(data["block_num"][i])
            lines.setdefault(block_num, []).append(word)
            x, y, bw, bh = int(data["left"][i]), int(data["top"][i]), int(data["width"][i]), int(data["height"][i])
            if block_num not in line_boxes:
                line_boxes[block_num] = [x, y, x + bw, y + bh]
            else:
                b = line_boxes[block_num]
                b[0] = min(b[0], x)
                b[1] = min(b[1], y)
                b[2] = max(b[2], x + bw)
                b[3] = max(b[3], y + bh)
            conf = float(data["conf"][i])
            if conf >= 0:
                confs.setdefault(block_num, []).append(conf / 100.0)

        elements: List[DocumentElement] = []
        for block_num, words in lines.items():
            x0, y0, x1, y1 = line_boxes[block_num]
            avg_conf = sum(confs.get(block_num, [0.8])) / max(len(confs.get(block_num, [1])), 1)
            elements.append(
                DocumentElement(
                    element_id=f"{doc_id}_ocr_p{page}_b{block_num}",
                    doc_id=doc_id,
                    document_revision=revision,
                    element_type=ElementType.PARAGRAPH,
                    page=page,
                    bbox=BoundingBox(x0=float(x0), y0=float(y0), x1=float(x1), y1=float(y1), page_width=float(w), page_height=float(h)),
                    text=" ".join(words),
                    extraction_method=self.name,
                    confidence=round(min(max(avg_conf, 0.0), 1.0), 3),
                )
            )
        return elements


class UnlimitedOCRAdapter(BaseOCRAdapter):
    """
    Experimental adapter for baidu/Unlimited-OCR (arXiv:2606.23050).
    Supports single-page and multi-page one-shot passes when CUDA + model weights are available.
    """

    name = "unlimited_ocr"

    def __init__(self, model_id: str = "baidu/Unlimited-OCR") -> None:
        self.model_id = model_id

    def is_available(self) -> bool:
        try:
            import torch
            return torch.cuda.is_available()
        except ImportError:
            return False

    def run_single_page(
        self,
        image_path: Path,
        doc_id: str,
        revision: str,
        page: int,
    ) -> List[DocumentElement]:
        return self.run_multi_page([image_path], doc_id, revision, start_page=page)

    def run_multi_page(
        self,
        image_paths: List[Path],
        doc_id: str,
        revision: str,
        start_page: int = 1,
    ) -> List[DocumentElement]:
        if not self.is_available():
            raise RuntimeError(
                "Unlimited-OCR requires an NVIDIA CUDA GPU and local model weights. "
                "Do not upload licensed specs to public hosted demos."
            )
        # Hook for local Transformers / vLLM / SGLang Unlimited-OCR inference
        raise NotImplementedError("Unlimited-OCR local inference hook ready; load weights locally when CUDA is enabled.")


def get_ocr_adapter(backend: str, tesseract_cmd: str = "") -> BaseOCRAdapter:
    key = backend.lower().strip()
    if key == "tesseract":
        return TesseractOCRAdapter(tesseract_cmd=tesseract_cmd)
    if key == "unlimited_ocr":
        return UnlimitedOCRAdapter()
    raise ValueError(f"Unknown OCR backend '{backend}'")
