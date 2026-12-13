from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Dict, List, Optional, Tuple

import httpx

from app.config import Settings, get_settings
from app.retrieval.bm25 import tokenize_engineering_text


class BaseLLMClient(ABC):
    @abstractmethod
    def generate(self, system_prompt: str, user_prompt: str) -> Tuple[str, int]:
        """Return (generated_text, tokens_used)."""


class GroundedSynthesizerLLM(BaseLLMClient):
    """
    Deterministic, evidence-only synthesizer used when LLM_PROVIDER=mock.
    Never invents facts from general knowledge; synthesizes directly from retrieved evidence.
    """

    def generate(self, system_prompt: str, user_prompt: str) -> Tuple[str, int]:
        # Extract evidence lines from user_prompt
        lines = [ln.strip() for ln in user_prompt.splitlines() if ln.strip().startswith("- [")]
        if not lines:
            return "INSUFFICIENT_EVIDENCE", 0
        # Return top grounded evidence sentences formatted cleanly
        selected = lines[:4]
        answer = " ".join(ln[2:] for ln in selected)
        return answer, len(answer.split())


class OllamaLLMClient(BaseLLMClient):
    def __init__(self, base_url: str, model: str) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self._fallback = GroundedSynthesizerLLM()

    def generate(self, system_prompt: str, user_prompt: str) -> Tuple[str, int]:
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "stream": False,
            "options": {"temperature": 0.0, "num_ctx": 2048},
        }
        try:
            with httpx.Client(timeout=90.0) as client:
                resp = client.post(f"{self.base_url}/api/chat", json=payload)
                resp.raise_for_status()
                data = resp.json()
            text = data.get("message", {}).get("content", "")
            tokens = int(data.get("eval_count", 0)) + int(data.get("prompt_eval_count", 0))
            return text, tokens
        except Exception:
            return self._fallback.generate(system_prompt, user_prompt)


class OpenAICompatibleLLMClient(BaseLLMClient):
    def __init__(self, api_key: str, model: str, base_url: str = "") -> None:
        from openai import OpenAI

        kwargs = {"api_key": api_key}
        if base_url:
            kwargs["base_url"] = base_url
        self.client = OpenAI(**kwargs)
        self.model = model

    def generate(self, system_prompt: str, user_prompt: str) -> Tuple[str, int]:
        resp = self.client.chat.completions.create(
            model=self.model,
            temperature=0.0,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        )
        text = resp.choices[0].message.content or ""
        tokens = int(resp.usage.total_tokens) if resp.usage else 0
        return text, tokens


def get_llm_client(settings: Optional[Settings] = None) -> BaseLLMClient:
    settings = settings or get_settings()
    if settings.llm_provider == "ollama":
        return OllamaLLMClient(settings.ollama_base_url, settings.ollama_model)
    if settings.llm_provider == "openai" and settings.openai_api_key:
        return OpenAICompatibleLLMClient(
            api_key=settings.openai_api_key,
            model=settings.openai_model,
            base_url=settings.openai_base_url,
        )
    return GroundedSynthesizerLLM()


def relevance_overlap(question: str, evidence_texts: List[str]) -> float:
    q_toks = set(tokenize_engineering_text(question))
    # Remove common stop words so out-of-corpus detection is strict
    stop = {"what", "does", "which", "where", "when", "how", "the", "and", "for", "with", "from", "that", "this", "are", "is", "in", "to", "of", "a", "an"}
    q_content = q_toks - stop
    if not q_content or not evidence_texts:
        return 0.0
    combined = set()
    for txt in evidence_texts:
        combined.update(tokenize_engineering_text(txt))
    return len(q_content & combined) / len(q_content)
