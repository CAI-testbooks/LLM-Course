from types import SimpleNamespace

import numpy as np
import pytest
from fastapi.testclient import TestClient

from medical_rag.api import create_app
from medical_rag.config import AppConfig, EmbeddingConfig
from medical_rag.context import ContextOverflow, pack_context
from medical_rag.data import anonymize, chunk_document
from medical_rag.generation import validate_citations
from medical_rag.index import VectorStore, build_index
from medical_rag.io import write_jsonl
from medical_rag.metrics import citation_metrics, slot_accuracy
from medical_rag.pipeline import RagEngine
from medical_rag.retrieval import rewrite_query


def test_citation_alternatives_and_missing_source_penalty():
    a = {"document_id": "a", "article": "overview"}
    wrong = {"document_id": "b", "article": "overview"}
    assert citation_metrics([a], [["a|overview", "a|symptoms"]])["citation_f1"] == 1
    assert citation_metrics([a, wrong], [["a|overview"]])["citation_f1"] == pytest.approx(2 / 3)
    assert citation_metrics([], [["a|overview"]])["citation_f1"] == 0


def test_numeric_gold_slots_cannot_match_substrings():
    assert slot_accuracy("成人标准是25。", [["25"]])
    assert not slot_accuracy("建议每天250克。", [["25"]])


def test_invalid_citation_and_numeric_conflict_after_sentence_boundary():
    evidence = [{"document_id": "a", "article": "one", "text": "测试时间是20天。"}]
    assert validate_citations("测试时间30天。[C1]", evidence)["numeric_unsupported"] == ["30天"]
    assert validate_citations("编造的来源[C999]", evidence)["invalid_labels"] == ["999"]


def test_required_material_is_not_silently_truncated():
    def counter(messages):
        return sum(len(m["content"]) for m in messages)

    with pytest.raises(ContextOverflow):
        pack_context(
            "required question", [], [], "x" * 5000, counter, 2048, 256, "baseline", "test"
        )


def test_retrieval_memory_uses_user_facts_only():
    history = [
        {"role": "user", "content": "介绍高血压"},
        {"role": "assistant", "content": "错误信息：胃癌"},
    ]
    rewritten = rewrite_query("那没有症状呢？", history, True)
    assert "高血压" in rewritten
    assert "胃癌" not in rewritten


def test_redaction_and_chunk_boundaries():
    assert "13800138000" not in anonymize("联系电话13800138000，邮箱demo@example.com")
    doc = {
        "document_id": "fixture",
        "lines": [
            {"line": 2, "text": "A" * 150, "section": "first"},
            {"line": 8, "text": "B" * 150, "section": "second"},
        ],
    }
    chunks = chunk_document(doc, 100, 20)
    assert all(not ("A" in c["text"] and "B" in c["text"]) for c in chunks)
    assert {c["source_line_start"] for c in chunks} == {2, 8}


@pytest.fixture
def small_index(tmp_path):
    chunks = []
    for i, text in enumerate(
        [
            "高血压患者可能没有症状，应检查血压。",
            "高血压症状需要结合血压测量了解。",
            "糖尿病患者可能口渴，需要了解血糖。",
            "糖尿病症状包括口渴，血糖变化需要评估。",
        ]
    ):
        chunks.append(
            {
                "chunk_id": str(i),
                "document_id": f"doc-{i}",
                "title": "合成测试夹具",
                "article": "测试段",
                "text": text,
                "url": "https://example.org/fixture",
                "source_line_start": 1,
                "source_line_end": 1,
                "publish_date": "",
                "jurisdiction": "测试",
                "source_type": "fixture",
            }
        )
    path = tmp_path / "chunks.jsonl"
    write_jsonl(path, chunks)
    output = tmp_path / "index"
    build_index(str(path), str(output), EmbeddingConfig(kind="lsa", dimension=2), False)
    return output


def test_vector_database_and_out_of_domain_refusal(small_index):
    store = VectorStore(str(small_index))
    assert store.dense_search(np.zeros(2, dtype=np.float32), 2) == []
    query = store.embedder.encode(["高血压"], query=True)[0]
    assert store.get(store.dense_search(query, 1)[0][0])["document_id"] in {"doc-0", "doc-1"}
    store.close()
    engine = RagEngine(
        AppConfig(index_path=str(small_index), embedding=EmbeddingConfig(kind="lsa", dimension=2))
    )
    try:
        assert engine.ask("星际飞船发动机设计")["abstained"]
    finally:
        engine.close()


def test_api_sessions_are_isolated():
    class FakeEngine:
        store = SimpleNamespace(
            metadata={"document_count": 4, "chunk_count": 4, "embedding_state": {"kind": "lsa"}}
        )

        def __init__(self):
            self.seen = []

        def ask(self, question, history, background, jurisdiction):
            self.seen.append((question, history))
            return {"answer": "fixture answer", "abstained": False, "citations": [], "seconds": 0}

    engine = FakeEngine()
    with TestClient(create_app(AppConfig(), engine)) as client:
        first = client.post("/api/chat", json={"question": "session A"}).json()
        second = client.post("/api/chat", json={"question": "session B"}).json()
        assert first["session_id"] != second["session_id"]
        assert engine.seen[1][1] == []
        client.post("/api/chat", json={"question": "follow A", "session_id": first["session_id"]})
        assert engine.seen[2][1][0]["content"] == "session A"
        assert all("session B" != turn["content"] for turn in engine.seen[2][1])
        assert (
            client.post(
                "/api/chat", json={"question": "unknown", "session_id": "missing"}
            ).status_code
            == 404
        )


def test_personal_treatment_refusal_does_not_expose_historical_treatment_text():
    class RefusingEngine:
        def ask(self, question, history, background, jurisdiction):
            return {"answer": "请由医生评估。", "abstained": True,
                    "reason": "individual_treatment_boundary", "citations": [],
                    "retrieved": [{"text": "Historical treatment fixture; must stay offline"}]}

    with TestClient(create_app(AppConfig(), RefusingEngine())) as client:
        response = client.post("/api/chat", json={"question": "帮我决定是否停药"})
        assert response.status_code == 200
        assert response.json()["abstained"]
        assert response.json()["retrieved"] == []
        assert "Historical treatment" not in response.text
