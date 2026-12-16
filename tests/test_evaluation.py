import numpy as np

from src.evaluation import (
    evaluate_answer_relevance,
    evaluate_retrieval,
    hit_rate_at_k,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)
from src.vector_store import VectorStore


class _KeywordEmbedder:
    def encode(self, texts, convert_to_numpy=True, normalize_embeddings=True):
        vocab = ["rag", "faiss", "python", "pandas", "salary", "mentor"]
        vecs = np.zeros((len(texts), len(vocab) + 1), dtype=np.float32)
        for i, t in enumerate(texts):
            low = t.lower()
            for j, kw in enumerate(vocab):
                if kw in low:
                    vecs[i, j] = 1.0
            vecs[i, -1] = 0.1
            if normalize_embeddings:
                vecs[i] /= np.linalg.norm(vecs[i])
        return vecs


def test_recall_at_k_bounded_with_duplicate_sources():
    # Regression test: 5 chunks from the same single relevant source must give Recall@5 == 1.0, not 5.0
    retrieved = ["doc1.pdf", "doc1.pdf", "doc1.pdf", "doc1.pdf", "doc1.pdf"]
    relevant = {"doc1.pdf"}
    assert recall_at_k(retrieved, relevant, 1) == 1.0
    assert recall_at_k(retrieved, relevant, 3) == 1.0
    assert recall_at_k(retrieved, relevant, 5) == 1.0


def test_ranking_metrics_values():
    rels = [0, 1, 0, 1, 0]
    assert reciprocal_rank(rels) == 0.5
    assert hit_rate_at_k(rels, 1) == 0.0
    assert hit_rate_at_k(rels, 2) == 1.0
    assert precision_at_k(rels, 5) == 0.4
    assert 0.0 < ndcg_at_k(rels, 5) < 1.0


def test_evaluate_retrieval_and_answer_quality_offline():
    vs = VectorStore("fake")
    vs.embedder = _KeywordEmbedder()
    vs.build([
        {"text": "RAG pipelines with FAISS vector search and Python.", "metadata": {"source": "jd.pdf", "page": 1, "chunk_id": 0}},
        {"text": "Requires Python, Pandas, and mentorship from senior scientists.", "metadata": {"source": "jd.pdf", "page": 2, "chunk_id": 0}},
    ])
    dataset = [
        {
            "question": "What tools are used for RAG and Python?",
            "relevant_sources": ["jd.pdf"],
            "ground_truth": "RAG pipelines use FAISS vector search and Python.",
        }
    ]
    df_ret = evaluate_retrieval(vector_store=vs, dataset_items=dataset, top_k=5, search_mode="hybrid")
    assert len(df_ret) == 1
    assert df_ret.loc[0, "Recall@5"] == 1.0
    assert df_ret.loc[0, "MRR"] == 1.0

    df_ans = evaluate_answer_relevance(
        vector_store=vs,
        dataset_items=dataset,
        provider="extractive",
        top_k=2,
    )
    assert len(df_ans) == 1
    assert df_ans.loc[0, "Citation_Accuracy"] == 1.0
    assert df_ans.loc[0, "Faithfulness"] > 0.5
