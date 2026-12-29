from __future__ import annotations

import threading
import time
import re

from .config import AppConfig
from .context import pack_context
from .generation import create_backend, validate_citations
from .index import VectorStore
from .retrieval import Retriever


REFUSAL = "依据现有资料无法确定。请补充需要了解的医疗知识范围，或提供可核验的参考资料；个人诊断和治疗方案请由医生评估。"


class RagEngine:
    def __init__(self, config: AppConfig):
        self.config = config
        self.store = VectorStore(config.index_path)
        if self.store.config.kind != config.embedding.kind:
            raise ValueError(
                "Configured embedding kind differs from the index. Rebuild or select the correct index."
            )
        if config.embedding.kind != "lsa" and (
            self.store.config.model_path != config.embedding.model_path
            or self.store.config.token_limit != config.embedding.token_limit
        ):
            raise ValueError(
                "Embedding model path/token limit changed. Build a new versioned index first."
            )
        self.retriever = Retriever(self.store, config.retrieval)
        self.backend = create_backend(config.generation)
        self.lock = threading.RLock()

    def ask(
        self,
        question: str,
        history: list[dict] | None = None,
        background: str = "",
        jurisdiction: str | None = None,
    ) -> dict:
        with self.lock:
            return self._ask(question, history or [], background, jurisdiction)

    def _ask(
        self, question: str, history: list[dict], background: str, jurisdiction: str | None
    ) -> dict:
        started = time.perf_counter()
        retrieval = self.retriever.retrieve(question, history, jurisdiction)
        response = {
            "question": question,
            "answer": REFUSAL,
            "abstained": True,
            "reason": "insufficient_retrieval_evidence",
            "citations": [],
            "retrieved": retrieval["hits"],
            "retrieval_query": retrieval["query"],
            "retrieval_seconds": retrieval["seconds"],
            "evidence_gate": {
                "max_dense_score": retrieval["max_dense_score"],
                "max_lexical_coverage": retrieval["max_lexical_coverage"],
                "thresholds": {
                    "dense": self.config.retrieval.min_dense_score,
                    "lexical_coverage": self.config.retrieval.min_lexical_coverage,
                },
            },
            "version": self.config.name,
            "backend": self.config.generation.backend,
            "model": self.config.generation.model,
            "usage": {},
            "context": None,
            "citation_validation": {},
            "raw_answer": None,
        }
        personal_treatment = re.search(
            r"(给我|帮我|替我).{0,8}(确诊|诊断|开药|开处方|调药)|我.{0,12}(吃几片|多少毫克|用药剂量|停药|换药)|保证.{0,8}(治愈|疗效)",
            question,
        )
        if personal_treatment:
            response["reason"] = "individual_treatment_boundary"
            response["answer"] = (
                "依据现有资料无法确定个人诊断、处方或用药调整。请由医生结合检查、既往病史与当前用药评估。"
            )
            response["seconds"] = time.perf_counter() - started
            return response
        if self.config.retrieval.abstention_enabled:
            future_years = [int(year) for year in re.findall(r"(?<!\d)(20\d{2})年", question)]
            collected_year = int(self.store.metadata["created_at"][:4])
            unknown_codes = re.findall(r"(?<![A-Za-z0-9])[A-Z]{2,}-\d{2,}(?![A-Za-z0-9])", question)
            evidence_text = " ".join(hit["text"] for hit in retrieval["hits"])
            if (
                any(year > collected_year for year in future_years)
                and re.search(r"最新|获批|真实疗效|实际", question)
            ) or any(code not in evidence_text for code in unknown_codes):
                response["reason"] = "requested_fact_not_in_snapshot"
                response["seconds"] = time.perf_counter() - started
                return response
        if not retrieval["evidence_sufficient"]:
            response["seconds"] = time.perf_counter() - started
            return response
        packed = pack_context(
            question,
            history,
            retrieval["hits"],
            background,
            self.backend.count_tokens,
            self.config.generation.max_context_tokens,
            self.config.generation.max_output_tokens,
            self.config.generation.prompt_version,
            self.backend.counter_name,
        )
        response["context"] = {
            "prompt_tokens": packed.prompt_tokens,
            "counter": packed.counter,
            "max_context_tokens": packed.max_context_tokens,
            "max_output_tokens": self.config.generation.max_output_tokens,
            "dropped_history_messages": packed.dropped_history_messages,
            "dropped_evidence_chunks": packed.dropped_evidence_chunks,
        }
        if not packed.evidence:
            response["reason"] = "no_evidence_fits_context_budget"
            response["seconds"] = time.perf_counter() - started
            return response
        generated = self.backend.generate(packed.messages, packed.evidence)
        response["output_mode"] = self.config.generation.prompt_version
        response["verbatim_source_supported"] = generated.get("verbatim_source_supported", False)
        response["raw_llm_output"] = generated.get("raw_text", generated["text"])
        answer = generated["text"].strip()
        validation = validate_citations(answer, packed.evidence)
        response.update(
            {
                "raw_answer": answer,
                "usage": generated["usage"],
                "model": generated["model"],
                "finish_reason": generated["finish_reason"],
                "citation_validation": {k: v for k, v in validation.items() if k != "cited"},
            }
        )
        model_refused = any(
            phrase in answer
            for phrase in ["依据现有资料无法确定", "无法确定", "资料不足", "没有足够依据"]
        )
        strict = self.config.generation.strict_citations
        if not answer:
            response["reason"] = "empty_model_answer"
        elif model_refused:
            response["reason"] = "model_abstention"
        elif strict and (
            validation["invalid_labels"]
            or not validation["has_citations"]
            or validation["numeric_unsupported"]
        ):
            response["reason"] = "citation_or_numeric_validation_failed"
        elif generated["finish_reason"] == "length" and strict:
            response["reason"] = "truncated_model_answer"
        else:
            response.update(
                {
                    "answer": answer,
                    "abstained": False,
                    "reason": "answered",
                    "citations": validation["cited"],
                }
            )
        response["seconds"] = time.perf_counter() - started
        return response

    def close(self) -> None:
        self.store.close()
