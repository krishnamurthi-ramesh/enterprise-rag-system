import json
import math
import os
import re
import time
from typing import Dict, List, Optional, Sequence

try:
    import pandas as pd
except ImportError:
    pd = None  # type: ignore

from .rag_pipeline import answer_query
from .utils import load_config
from .vector_store import VectorStore, _dot, load_vector_store


def dcg(relevances: Sequence[float]) -> float:
    return float(sum((rel / math.log2(i + 2)) for i, rel in enumerate(relevances)))


def ndcg_at_k(relevances: Sequence[float], k: int) -> float:
    rel_k = list(relevances[:k])
    if not rel_k:
        return 0.0
    ideal = sorted(relevances, reverse=True)[:k]
    ideal_dcg = dcg(ideal)
    return float(dcg(rel_k) / ideal_dcg) if ideal_dcg > 0 else 0.0


def precision_at_k(relevances: Sequence[int], k: int) -> float:
    rel_k = list(relevances[:k])
    if not rel_k:
        return 0.0
    return float(sum(rel_k) / max(min(k, len(rel_k)), 1))


def recall_at_k(retrieved_sources: Sequence[str], relevant_sources: set, k: int) -> float:
    """Source-level Recall@K bounded strictly in [0.0, 1.0] via ordered source deduplication."""
    if not relevant_sources or k <= 0:
        return 0.0
    seen_top_k = set(dict.fromkeys(s for s in retrieved_sources[:k] if s))
    hits = len(seen_top_k & relevant_sources)
    return float(min(hits / len(relevant_sources), 1.0))


def hit_rate_at_k(relevances: Sequence[int], k: int) -> float:
    return 1.0 if any(relevances[:k]) else 0.0


def reciprocal_rank(relevances: Sequence[int]) -> float:
    for idx, rel in enumerate(relevances, start=1):
        if rel > 0:
            return float(1.0 / idx)
    return 0.0


def _token_f1(prediction: str, reference: str) -> float:
    pred_toks = re.findall(r"[a-z0-9]+", (prediction or "").lower())
    ref_toks = re.findall(r"[a-z0-9]+", (reference or "").lower())
    if not pred_toks or not ref_toks:
        return 0.0
    ref_counts: Dict[str, int] = {}
    for t in ref_toks:
        ref_counts[t] = ref_counts.get(t, 0) + 1
    common = 0
    for t in pred_toks:
        if ref_counts.get(t, 0) > 0:
            common += 1
            ref_counts[t] -= 1
    if common == 0:
        return 0.0
    prec = common / len(pred_toks)
    rec = common / len(ref_toks)
    return float(2 * prec * rec / (prec + rec))


def load_eval_dataset(path: str) -> List[Dict]:
    if not path or not os.path.exists(path):
        return []
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
            return data if isinstance(data, list) else []
    except Exception:
        return []


def evaluate_retrieval_records(
    config_path: str = "config.yaml",
    dataset_path: Optional[str] = None,
    top_k: Optional[int] = None,
    search_mode: Optional[str] = None,
    vector_store: Optional[VectorStore] = None,
    dataset_items: Optional[List[Dict]] = None,
) -> List[Dict]:
    """Compute per-question retrieval evaluation rows without requiring pandas."""
    cfg = load_config(config_path)
    ret_cfg = cfg.get("retrieval", {})
    vs = vector_store if vector_store is not None else load_vector_store(config_path)

    if dataset_items is not None:
        data = dataset_items
    else:
        if dataset_path is None:
            dataset_path = os.path.join(cfg["paths"]["evaluation_dir"], "dataset.json")
        data = load_eval_dataset(dataset_path)

    if not data:
        return []

    effective_top_k = max(int(top_k if top_k is not None else ret_cfg.get("top_k", 5)), 5)
    effective_mode = (search_mode or ret_cfg.get("search_mode", "hybrid")).lower()

    rows = []
    for item in data:
        q = item["question"]
        relevant_sources = set(item.get("relevant_sources", []))

        start = time.perf_counter()
        detailed = vs.search_detailed(
            query=q,
            k=effective_top_k,
            mode=effective_mode,
            dense_weight=float(ret_cfg.get("dense_weight", 0.65)),
            lexical_weight=float(ret_cfg.get("lexical_weight", 0.35)),
            rrf_k=int(ret_cfg.get("rrf_k", 60)),
            candidate_multiplier=int(ret_cfg.get("candidate_multiplier", 3)),
            rerank_mmr=bool(ret_cfg.get("rerank_mmr", True)),
            mmr_lambda=float(ret_cfg.get("mmr_lambda", 0.75)),
        )
        latency = time.perf_counter() - start

        retrieved_sources = [d["entry"]["metadata"].get("source", "") for d in detailed]
        relevances_binary = [1 if s in relevant_sources else 0 for s in retrieved_sources]

        rows.append({
            "question": q,
            "Recall@1": round(recall_at_k(retrieved_sources, relevant_sources, 1), 4),
            "Recall@3": round(recall_at_k(retrieved_sources, relevant_sources, 3), 4),
            "Recall@5": round(recall_at_k(retrieved_sources, relevant_sources, 5), 4),
            "HitRate@5": round(hit_rate_at_k(relevances_binary, 5), 4),
            "MRR": round(reciprocal_rank(relevances_binary), 4),
            "NDCG@3": round(ndcg_at_k(relevances_binary, 3), 4),
            "NDCG@5": round(ndcg_at_k(relevances_binary, 5), 4),
            "Precision@3": round(precision_at_k(relevances_binary, 3), 4),
            "Precision@5": round(precision_at_k(relevances_binary, 5), 4),
            "Latency_s": round(latency, 4),
        })
    return rows


def evaluate_retrieval(
    config_path: str = "config.yaml",
    dataset_path: Optional[str] = None,
    top_k: Optional[int] = None,
    search_mode: Optional[str] = None,
    vector_store: Optional[VectorStore] = None,
    dataset_items: Optional[List[Dict]] = None,
):
    """Evaluate retrieval quality as a pandas DataFrame (or list of dicts if pandas unavailable)."""
    rows = evaluate_retrieval_records(
        config_path=config_path,
        dataset_path=dataset_path,
        top_k=top_k,
        search_mode=search_mode,
        vector_store=vector_store,
        dataset_items=dataset_items,
    )
    if pd is None:
        return rows
    return pd.DataFrame(rows)


def _clamp01(val: float) -> float:
    return max(0.0, min(1.0, float(val)))


def _compute_embedding_quality_metrics(
    vs: VectorStore,
    question: str,
    answer: str,
    retrieved_contexts: List[Dict],
    ground_truth: str = "",
) -> Dict[str, float]:
    """Compute deterministic semantic relevance, faithfulness, correctness, and citation metrics."""
    clean_answer = re.sub(r"\[[^\]]+\]", "", answer or "").strip()
    if not clean_answer or not retrieved_contexts:
        return {
            "Context_Relevance": 0.0,
            "Answer_Relevance": 0.0,
            "Faithfulness": 0.0,
            "Answer_Correctness": 0.0,
            "Citation_Accuracy": 0.0,
        }

    ctx_texts = [c["text"] for c in retrieved_contexts]
    ans_sentences = [
        s.strip(" -•*\t") for s in re.split(r"(?<=[.!?])\s+|\n+", clean_answer)
        if len(s.strip()) >= 15 and not s.strip().startswith("**Grounded Summary")
    ]
    if not ans_sentences:
        ans_sentences = [clean_answer]

    try:
        # Encode in one batched call for low latency on both local and Gemini backends
        batch = [question, clean_answer] + ([ground_truth] if ground_truth and ground_truth.strip() else [])
        idx_ctx_start = len(batch)
        batch.extend(ctx_texts)
        idx_sent_start = len(batch)
        batch.extend(ans_sentences)

        vecs = vs.encode_texts(batch)
        q_emb = vecs[0]
        a_emb = vecs[1]
        gt_emb = vecs[2] if ground_truth and ground_truth.strip() else None
        ctx_embs = vecs[idx_ctx_start:idx_sent_start]
        sent_embs = vecs[idx_sent_start:]

        context_rel = _clamp01(sum(_dot(ce, q_emb) for ce in ctx_embs) / max(len(ctx_embs), 1))
        answer_rel = _clamp01(_dot(a_emb, q_emb))
        faithfulness = _clamp01(
            sum(max(_dot(se, ce) for ce in ctx_embs) for se in sent_embs) / max(len(sent_embs), 1)
        )
        if gt_emb is not None:
            sem_sim = _clamp01(_dot(a_emb, gt_emb))
            f1 = _token_f1(clean_answer, ground_truth)
            correctness = 0.7 * sem_sim + 0.3 * f1
        else:
            correctness = answer_rel
    except Exception:
        # Lexical fallback if no embedding backend key is configured
        context_rel = _clamp01(sum(_token_f1(question, ct) for ct in ctx_texts) / max(len(ctx_texts), 1))
        answer_rel = _clamp01(_token_f1(question, clean_answer))
        faithfulness = _clamp01(
            sum(max(_token_f1(s, ct) for ct in ctx_texts) for s in ans_sentences) / max(len(ans_sentences), 1)
        )
        correctness = _clamp01(_token_f1(clean_answer, ground_truth)) if ground_truth.strip() else answer_rel

    retrieved_srcs = {
        c.get("metadata", {}).get("source", "")
        for c in retrieved_contexts
        if c.get("metadata", {}).get("source")
    }
    citation_hit = 1.0 if any(src in (answer or "") for src in retrieved_srcs) else 0.0

    return {
        "Context_Relevance": round(context_rel, 4),
        "Answer_Relevance": round(answer_rel, 4),
        "Faithfulness": round(faithfulness, 4),
        "Answer_Correctness": round(correctness, 4),
        "Citation_Accuracy": round(citation_hit, 4),
    }


def evaluate_answer_records(
    config_path: str = "config.yaml",
    dataset_path: Optional[str] = None,
    top_k: Optional[int] = None,
    search_mode: Optional[str] = None,
    provider: Optional[str] = None,
    model: Optional[str] = None,
    vector_store: Optional[VectorStore] = None,
    dataset_items: Optional[List[Dict]] = None,
) -> List[Dict]:
    """Compute per-question end-to-end RAG quality rows without requiring pandas."""
    cfg = load_config(config_path)
    vs = vector_store if vector_store is not None else load_vector_store(config_path)

    if dataset_items is not None:
        data = dataset_items
    else:
        if dataset_path is None:
            dataset_path = os.path.join(cfg["paths"]["evaluation_dir"], "dataset.json")
        data = load_eval_dataset(dataset_path)

    if not data:
        return []

    rows = []
    for item in data:
        q = item["question"]
        gt = item.get("ground_truth", "")
        res = answer_query(
            q,
            config_path=config_path,
            top_k=top_k,
            search_mode=search_mode,
            provider=provider,
            model=model,
            vector_store=vs,
        )
        quality = _compute_embedding_quality_metrics(
            vs=vs,
            question=q,
            answer=res["answer"],
            retrieved_contexts=res["retrieved"],
            ground_truth=gt,
        )
        rows.append({
            "question": q,
            "answer_preview": res["answer"][:180].replace("\n", " "),
            "ground_truth": gt,
            **quality,
            "Total_ms": res["metrics"]["total_ms"],
        })
    return rows


def evaluate_answer_relevance(
    config_path: str = "config.yaml",
    dataset_path: Optional[str] = None,
    top_k: Optional[int] = None,
    search_mode: Optional[str] = None,
    provider: Optional[str] = None,
    model: Optional[str] = None,
    vector_store: Optional[VectorStore] = None,
    dataset_items: Optional[List[Dict]] = None,
):
    """Evaluate end-to-end RAG answer quality as a pandas DataFrame (or list of dicts)."""
    rows = evaluate_answer_records(
        config_path=config_path,
        dataset_path=dataset_path,
        top_k=top_k,
        search_mode=search_mode,
        provider=provider,
        model=model,
        vector_store=vector_store,
        dataset_items=dataset_items,
    )
    if pd is None:
        return rows
    return pd.DataFrame(rows)
