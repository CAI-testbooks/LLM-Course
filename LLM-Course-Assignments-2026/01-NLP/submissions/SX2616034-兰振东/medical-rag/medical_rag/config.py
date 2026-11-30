from __future__ import annotations

import json
import os
from typing import Literal

from pydantic import BaseModel, Field, model_validator

from .io import resolve_path


class EmbeddingConfig(BaseModel):
    kind: Literal["lsa", "onnx", "sentence_transformer"] = "lsa"
    model_path: str = "models/bge-small-zh"
    model_revision: str | None = None
    dimension: int = Field(default=128, ge=2, le=4096)
    batch_size: int = Field(default=32, ge=1, le=256)
    token_limit: int = Field(default=512, ge=32)
    fit_sample_size: int = Field(default=12000, ge=100)
    query_instruction: str = "为这个句子生成表示以用于检索相关文章："


class RetrievalConfig(BaseModel):
    mode: Literal["dense", "bm25", "hybrid"] = "hybrid"
    candidate_k: int = Field(default=40, ge=1, le=1000)
    top_k: int = Field(default=5, ge=1, le=100)
    rrf_k: int = Field(default=60, ge=1)
    dense_weight: float = Field(default=1.0, ge=0)
    bm25_weight: float = Field(default=1.0, ge=0)
    rerank_lexical: bool = True
    diversity_lambda: float = Field(default=0.8, ge=0, le=1)
    rewrite_history: bool = True
    min_dense_score: float = Field(default=0.35, ge=-1, le=1)
    min_lexical_coverage: float = Field(default=0.06, ge=0, le=1)
    abstention_enabled: bool = True

    @model_validator(mode="after")
    def valid_top_k(self):
        if self.top_k > self.candidate_k:
            raise ValueError("top_k must not exceed candidate_k")
        if self.dense_weight + self.bm25_weight == 0:
            raise ValueError("At least one retrieval weight must be positive")
        return self


class GenerationConfig(BaseModel):
    backend: Literal["extractive", "llama_cpp", "openai_compatible", "transformers"] = "extractive"
    model: str = "Qwen2.5-0.5B-Instruct"
    base_url: str = "http://127.0.0.1:8080"
    tokenizer_path: str | None = None
    max_context_tokens: int = Field(default=65536, ge=2048)
    max_output_tokens: int = Field(default=384, ge=16, le=8192)
    request_timeout: int = Field(default=180, ge=5)
    temperature: float = Field(default=0.0, ge=0, le=2)
    strict_citations: bool = True
    prompt_version: Literal[
        "baseline", "grounded_v2", "source_selection", "source_selection_v2", "source_selection_v3"
    ] = "grounded_v2"


class AppConfig(BaseModel):
    name: str = "optimized"
    index_path: str = "indexes/lsa"
    embedding: EmbeddingConfig = Field(default_factory=EmbeddingConfig)
    retrieval: RetrievalConfig = Field(default_factory=RetrievalConfig)
    generation: GenerationConfig = Field(default_factory=GenerationConfig)


def load_config(path: str = "configs/optimized.json") -> AppConfig:
    raw = json.loads(resolve_path(path).read_text(encoding="utf-8"))
    # Explicit environment overrides make Docker/local serving reproducible.
    if os.getenv("RAG_LLM_URL"):
        raw.setdefault("generation", {})["base_url"] = os.environ["RAG_LLM_URL"]
    if os.getenv("RAG_BACKEND"):
        raw.setdefault("generation", {})["backend"] = os.environ["RAG_BACKEND"]
    return AppConfig.model_validate(raw)
