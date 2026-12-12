from __future__ import annotations

import base64
import json
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Dict, Optional

import httpx

from app.config import Settings, get_settings
from app.utils.logging import get_logger

logger = get_logger("multimodal.vlm")


class BaseVLMAdapter(ABC):
    """Abstract Vision-Language Model adapter for figure structuring and visual QA."""

    name: str = "base_vlm"

    @abstractmethod
    def analyze_image(self, image_path: Path, prompt: str) -> Dict[str, Any]:
        """Return {'description': str, 'structured_json': dict, 'confidence': float}."""


class MockVLMAdapter(BaseVLMAdapter):
    """Deterministic fallback VLM adapter for offline/CPU-only testing without fabricating spec facts."""

    name = "mock_vlm"

    def analyze_image(self, image_path: Path, prompt: str) -> Dict[str, Any]:
        return {
            "description": f"Unparsed figure image at {image_path.name} (VLM disabled or in mock mode).",
            "structured_json": {},
            "confidence": 0.0,
        }


class OllamaVLMAdapter(BaseVLMAdapter):
    """Local-first VLM adapter via Ollama REST API."""

    name = "ollama_vlm"

    def __init__(self, base_url: str, model: str) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model

    def analyze_image(self, image_path: Path, prompt: str) -> Dict[str, Any]:
        img_b64 = base64.b64encode(image_path.read_bytes()).decode("utf-8")
        payload = {
            "model": self.model,
            "prompt": prompt,
            "images": [img_b64],
            "stream": False,
            "format": "json",
        }
        with httpx.Client(timeout=120.0) as client:
            resp = client.post(f"{self.base_url}/api/generate", json=payload)
            resp.raise_for_status()
            raw_text = resp.json().get("response", "{}")
        try:
            parsed = json.loads(raw_text)
        except json.JSONDecodeError:
            parsed = {"description": raw_text, "structured_json": {}}
        return {
            "description": str(parsed.get("description", raw_text)),
            "structured_json": parsed.get("structured_json", parsed),
            "confidence": float(parsed.get("confidence", 0.75)),
        }


def get_vlm_adapter(settings: Optional[Settings] = None) -> BaseVLMAdapter:
    settings = settings or get_settings()
    if settings.llm_provider == "ollama":
        return OllamaVLMAdapter(settings.ollama_base_url, settings.ollama_vlm_model)
    return MockVLMAdapter()
