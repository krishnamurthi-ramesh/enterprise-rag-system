from pathlib import Path
import numpy as np

from src.vector_store import BM25Index, VectorStore


class _FakeEmbedder:
    """Deterministic bag-of-characters 16-dim normalized embedder for fast unit tests."""

    def encode(self, texts, convert_to_numpy=True, normalize_embeddings=True):
        vecs = np.zeros((len(texts), 16), dtype=np.float32)
        for i, text in enumerate(texts):
            for ch in text.lower().encode("utf-8"):
                vecs[i, ch % 16] += 1.0
            norm = np.linalg.norm(vecs[i])
            if normalize_embeddings and norm > 0:
                vecs[i] /= norm
        return vecs


def _make_chunks():
    return [
        {"text": "FAISS enables fast dense vector similarity search for RAG pipelines.", "metadata": {"source": "a.txt", "page": 1, "chunk_id": 0}},
        {"text": "BM25 lexical search matches exact keywords such as NDCG and Recall@K.", "metadata": {"source": "b.txt", "page": 1, "chunk_id": 0}},
        {"text": "Streamlit provides interactive web dashboards for ML demos.", "metadata": {"source": "c.txt", "page": 1, "chunk_id": 0}},
    ]


def test_bm25_ranks_exact_keyword_match_first():
    bm25 = BM25Index([c["text"] for c in _make_chunks()])
    scores = bm25.score_all("NDCG Recall@K")
    assert scores[1] > scores[0]
    assert scores[1] > scores[2]


def test_vector_store_hybrid_dense_lexical_and_persistence(tmp_path: Path):
    vs = VectorStore("fake-model")
    vs.embedder = _FakeEmbedder()
    chunks = _make_chunks()
    vs.build(chunks)

    hybrid_hits = vs.search_detailed("FAISS vector search", k=2, mode="hybrid")
    assert len(hybrid_hits) == 2
    assert hybrid_hits[0]["entry"]["metadata"]["source"] == "a.txt"

    lexical_hits = vs.search_detailed("NDCG Recall@K", k=2, mode="lexical")
    assert lexical_hits[0]["entry"]["metadata"]["source"] == "b.txt"

    dense_hits = vs.search("Streamlit dashboards", k=2, mode="dense")
    assert len(dense_hits) == 2

    idx_path = tmp_path / "index.faiss"
    meta_path = tmp_path / "metadata.json"
    vs.save(str(idx_path), str(meta_path))

    vs_loaded = VectorStore("fake-model")
    vs_loaded.embedder = _FakeEmbedder()
    vs_loaded.load(str(idx_path), str(meta_path))
    assert len(vs_loaded.entries) == 3
    assert vs_loaded.search("Streamlit", k=1, mode="lexical")[0][0] == 2


def test_vector_store_handles_empty_chunks():
    vs = VectorStore("fake-model")
    vs.embedder = _FakeEmbedder()
    vs.build([])
    assert vs.entries == []
    assert vs.index is None
    assert vs.search("anything", k=5) == []
