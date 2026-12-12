from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import List

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    """Central application configuration loaded from environment or .env."""

    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "Spec Intelligence"
    app_version: str = "0.1.0"
    app_env: str = "development"
    log_level: str = "INFO"
    log_format: str = "json"

    backend_host: str = "0.0.0.0"
    backend_port: int = 8000
    cors_origins: str = "http://localhost:5173,http://127.0.0.1:5173,https://spec-intelligence-platform.netlify.app"

    data_dir: Path = Field(default=PROJECT_ROOT / "data")
    database_url: str = f"sqlite:///{(PROJECT_ROOT / 'data' / 'spec_intelligence.db').as_posix()}"
    max_upload_size_mb: int = 250

    # Ingestion & OCR
    default_parser: str = "pymupdf"
    ocr_backend: str = "tesseract"
    tesseract_cmd: str = ""
    enable_unlimited_ocr: bool = False
    render_dpi: int = 150

    # Embeddings & Retrieval
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    reranker_model: str = "BAAI/bge-reranker-base"
    vector_backend: str = "faiss"
    enable_vision_retrieval: bool = False
    colpali_model: str = "vidore/colqwen2.5-v0.2"

    # LLM / VLM
    llm_provider: str = "mock"
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "qwen2.5:7b-instruct"
    ollama_vlm_model: str = "qwen2.5vl:7b"
    openai_api_key: str = ""
    openai_base_url: str = ""
    openai_model: str = "gpt-4o-mini"

    # Knowledge Graph
    graph_backend: str = "networkx"
    neo4j_uri: str = "bolt://localhost:7687"
    neo4j_user: str = "neo4j"
    neo4j_password: str = ""

    # Agent Guardrails
    agent_max_steps: int = 8
    agent_max_tool_calls: int = 12
    agent_token_budget: int = 16000
    agent_timeout_seconds: int = 90

    @property
    def cors_origin_list(self) -> List[str]:
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]

    @property
    def raw_dir(self) -> Path:
        return self.data_dir / "raw"

    @property
    def processed_dir(self) -> Path:
        return self.data_dir / "processed"

    @property
    def page_images_dir(self) -> Path:
        return self.data_dir / "page_images"

    @property
    def chunks_dir(self) -> Path:
        return self.data_dir / "chunks"

    @property
    def indexes_dir(self) -> Path:
        return self.data_dir / "indexes"

    @property
    def graph_dir(self) -> Path:
        return self.data_dir / "graph"

    @property
    def evaluation_dir(self) -> Path:
        return self.data_dir / "evaluation"

    def ensure_directories(self) -> None:
        for path in (
            self.data_dir,
            self.raw_dir,
            self.processed_dir,
            self.page_images_dir,
            self.chunks_dir,
            self.indexes_dir,
            self.graph_dir,
            self.evaluation_dir,
        ):
            path.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    settings = Settings()
    settings.ensure_directories()
    return settings
