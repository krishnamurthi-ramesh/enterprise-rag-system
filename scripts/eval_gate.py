"""Deterministic CI evaluation regression gate for Enterprise RAG."""

import argparse
import json
import os
import sys

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.evaluation import evaluate_answer_records, evaluate_retrieval_records
from src.utils import load_config
from src.vector_store import VectorStore, load_vector_store


def _load_ci_vector_store(config_path: str = "config.yaml") -> VectorStore:
    """Load persisted store, falling back safely to in-memory hashed+BM25 when binaries are absent."""
    cfg = load_config(config_path)
    meta_path = cfg["paths"]["faiss_metadata_path"]
    idx_path = cfg["paths"]["faiss_index_path"]
    emb_path = cfg["paths"].get("embeddings_json_path") or os.path.join(
        os.path.dirname(meta_path), "embeddings_gemini.json"
    )

    if os.path.exists(idx_path) or os.path.exists(emb_path):
        return load_vector_store(config_path)

    with open(meta_path, "r", encoding="utf-8") as f:
        entries = json.load(f)

    vs = VectorStore(backend="gemini")
    vs.load(idx_path, meta_path, emb_path)
    if not vs.entries and entries:
        vs.build(entries)
    return vs


def run_gate(
    config_path: str = "config.yaml",
    min_recall5: float = 0.60,
    min_mrr: float = 0.45,
    min_faithfulness: float = 0.35,
    provider: str = "extractive",
) -> int:
    vs = _load_ci_vector_store(config_path)
    ret_rows = evaluate_retrieval_records(config_path=config_path, vector_store=vs)
    if not ret_rows:
        print("FAIL: Evaluation dataset is empty.", file=sys.stderr)
        return 1

    ret_keys = [k for k in ret_rows[0].keys() if k != "question"]
    ret_summary = {
        col: round(sum(float(r[col]) for r in ret_rows) / len(ret_rows), 4)
        for col in ret_keys
    }

    ans_rows = evaluate_answer_records(
        config_path=config_path,
        provider=provider,
        vector_store=vs,
    )
    skip = {"question", "answer_preview", "ground_truth"}
    ans_keys = [k for k in ans_rows[0].keys() if k not in skip] if ans_rows else []
    ans_summary = {
        col: round(sum(float(r[col]) for r in ans_rows) / len(ans_rows), 4)
        for col in ans_keys
    }

    recall5 = ret_summary.get("Recall@5", 0.0)
    mrr = ret_summary.get("MRR", 0.0)
    faithfulness = ans_summary.get("Faithfulness", 0.0)

    passed = recall5 >= min_recall5 and mrr >= min_mrr and faithfulness >= min_faithfulness
    report = {
        "gate_passed": passed,
        "thresholds": {
            "Recall@5": min_recall5,
            "MRR": min_mrr,
            "Faithfulness": min_faithfulness,
        },
        "retrieval_summary": ret_summary,
        "answer_quality_summary": ans_summary,
    }
    print(json.dumps(report, indent=2))
    return 0 if passed else 1


def main() -> int:
    parser = argparse.ArgumentParser(description="Run RAG CI evaluation gate.")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--min-recall5", type=float, default=0.60)
    parser.add_argument("--min-mrr", type=float, default=0.45)
    parser.add_argument("--min-faithfulness", type=float, default=0.35)
    parser.add_argument("--provider", default="extractive")
    args = parser.parse_args()
    return run_gate(
        config_path=args.config,
        min_recall5=args.min_recall5,
        min_mrr=args.min_mrr,
        min_faithfulness=args.min_faithfulness,
        provider=args.provider,
    )


if __name__ == "__main__":
    raise SystemExit(main())
