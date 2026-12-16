from types import SimpleNamespace
import numpy as np

from src.rag_pipeline import answer_query
from src.vector_store import VectorStore


class _SimpleEmbedder:
    def encode(self, texts, convert_to_numpy=True, normalize_embeddings=True):
        vecs = np.ones((len(texts), 8), dtype=np.float32)
        for i, t in enumerate(texts):
            vecs[i, 0] = len(t) % 7 + 1.0
            if normalize_embeddings:
                vecs[i] /= np.linalg.norm(vecs[i])
        return vecs


def _build_test_vs():
    vs = VectorStore("fake")
    vs.embedder = _SimpleEmbedder()
    vs.build([
        {
            "text": "Junior Data Scientist - AI role focuses on RAG, semantic search, and prompt engineering.",
            "metadata": {"source": "jd.pdf", "page": 1, "chunk_id": 0},
        },
        {
            "text": "Required skills include Python, Pandas, NumPy, and Scikit-learn.",
            "metadata": {"source": "jd.pdf", "page": 2, "chunk_id": 0},
        },
    ])
    return vs


def test_answer_query_extractive_includes_citations_and_telemetry():
    vs = _build_test_vs()
    res = answer_query(
        query="What skills are required?",
        provider="extractive",
        top_k=2,
        search_mode="hybrid",
        vector_store=vs,
    )
    assert "jd.pdf" in res["answer"]
    assert "jd.pdf" in res["grounded_citations"]
    assert res["metrics"]["provider"] == "extractive"
    assert res["metrics"]["num_retrieved"] == 2
    assert res["metrics"]["total_ms"] >= 0.0


def test_answer_query_respects_high_score_threshold():
    vs = _build_test_vs()
    res = answer_query(
        query="completely unrelated quantum astrophysics",
        provider="extractive",
        score_threshold=0.9999,
        vector_store=vs,
    )
    assert res["retrieved"] == []
    assert "No indexed chunks matched" in res["answer"]


def test_answer_query_openai_provider_mocked(monkeypatch):
    vs = _build_test_vs()
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-fake")

    class _FakeClient:
        def __init__(self, **kwargs):
            self.chat = SimpleNamespace(
                completions=SimpleNamespace(
                    create=lambda **kw: SimpleNamespace(
                        choices=[SimpleNamespace(message=SimpleNamespace(content="Python and Pandas are required [jd.pdf, p.2]."))]
                    )
                )
            )

    monkeypatch.setattr("src.rag_pipeline.OpenAI", _FakeClient)
    res = answer_query(
        query="What skills are required?",
        provider="openai",
        model="gpt-4o-mini",
        vector_store=vs,
    )
    assert "Python and Pandas" in res["answer"]
    assert res["metrics"]["provider"] == "openai"


def test_answer_query_gemini_provider_mocked(monkeypatch):
    vs = _build_test_vs()
    monkeypatch.setenv("GEMINI_API_KEY", "AIza-fake-test")
    captured = {}

    class _FakeGeminiClient:
        def __init__(self, **kwargs):
            captured.update(kwargs)
            self.chat = SimpleNamespace(
                completions=SimpleNamespace(
                    create=lambda **kw: SimpleNamespace(
                        choices=[SimpleNamespace(message=SimpleNamespace(content="RAG and semantic search [jd.pdf, p.1]."))]
                    )
                )
            )

    monkeypatch.setattr("src.rag_pipeline.OpenAI", _FakeGeminiClient)
    res = answer_query(
        query="What does the role focus on?",
        provider="gemini",
        model="gemini-3.5-flash-lite",
        vector_store=vs,
    )
    assert "generativelanguage.googleapis.com" in captured.get("base_url", "")
    assert "RAG and semantic search" in res["answer"]
    assert res["metrics"]["provider"] == "gemini"
