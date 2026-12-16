import importlib.util
import json
import math
import os
import re
import threading
from collections import Counter
from typing import Dict, List, Optional, Sequence, Tuple

import httpx

try:
    import numpy as np
except ImportError:
    np = None  # type: ignore

try:
    import faiss
except ImportError:
    faiss = None  # type: ignore

from .utils import ensure_dir, load_config

_EMBEDDER_CACHE: Dict[Tuple[str, bool], object] = {}
_EMBEDDER_LOCK = threading.Lock()
_TOKEN_RE = re.compile(r"[a-z0-9]+")
_GEMINI_EMBED_URL = "https://generativelanguage.googleapis.com/v1beta/models/gemini-embedding-001"


def _tokenize(text: str) -> List[str]:
    return _TOKEN_RE.findall((text or "").lower())


def _l2_normalize_list(vec: Sequence[float]) -> List[float]:
    norm = math.sqrt(sum(v * v for v in vec))
    if norm <= 0.0:
        return [float(v) for v in vec]
    return [float(v / norm) for v in vec]


def _dot(a: Sequence[float], b: Sequence[float]) -> float:
    return float(sum(x * y for x, y in zip(a, b)))


def _is_vercel() -> bool:
    return os.getenv("VERCEL", "").lower() in {"1", "true", "yes"}


def _resolve_backend(requested: Optional[str] = None) -> str:
    env_backend = (requested or os.getenv("EMBEDDING_BACKEND", "")).lower()
    if env_backend in {"gemini", "hashed"}:
        return env_backend
    if _is_vercel() or faiss is None:
        return "gemini"
    if env_backend == "local":
        return "local"
    if importlib.util.find_spec("sentence_transformers") is not None:
        return "local"
    return "gemini"


def get_embedder(model_name: str, local_files_only: bool = True):
    """Return a cached SentenceTransformer embedder, preferring local cache first."""
    cache_key = (model_name, local_files_only)
    with _EMBEDDER_LOCK:
        if cache_key in _EMBEDDER_CACHE:
            return _EMBEDDER_CACHE[cache_key]

        from sentence_transformers import SentenceTransformer

        try:
            embedder = SentenceTransformer(model_name, local_files_only=local_files_only)
        except Exception:
            if not local_files_only:
                raise
            embedder = SentenceTransformer(model_name, local_files_only=False)

        _EMBEDDER_CACHE[cache_key] = embedder
        return embedder


def _hashed_ngram_embed(texts: List[str], dim: int = 256) -> List[List[float]]:
    """Deterministic zero-dependency fallback embedding using word + char trigram hashing."""
    import zlib

    out: List[List[float]] = []
    for text in texts:
        vec = [0.0] * dim
        tokens = _tokenize(text)
        for tok in tokens:
            h = zlib.crc32(tok.encode("utf-8")) % dim
            vec[h] += 1.0
            if len(tok) >= 3:
                for j in range(len(tok) - 2):
                    tri = tok[j : j + 3]
                    th = zlib.crc32(tri.encode("utf-8")) % dim
                    vec[th] += 0.5
        out.append(_l2_normalize_list(vec))
    return out


def _gemini_embed_texts(texts: List[str], api_key: str) -> List[List[float]]:
    """Embed texts via Google Gemini `gemini-embedding-001` REST API."""
    if not texts:
        return []
    requests_payload = [
        {
            "model": "models/gemini-embedding-001",
            "content": {"parts": [{"text": t}]},
            "outputDimensionality": 768,
        }
        for t in texts
    ]
    all_vecs: List[List[float]] = []
    for i in range(0, len(requests_payload), 25):
        batch = requests_payload[i : i + 25]
        resp = httpx.post(
            f"{_GEMINI_EMBED_URL}:batchEmbedContents",
            params={"key": api_key},
            json={"requests": batch},
            timeout=25.0,
        )
        resp.raise_for_status()
        embeddings = resp.json().get("embeddings", [])
        for emb in embeddings:
            all_vecs.append(_l2_normalize_list(emb["values"]))
    return all_vecs


class BM25Index:
    """Lightweight pure-Python BM25Okapi lexical retriever."""

    def __init__(self, texts: List[str], k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.docs_tokens: List[List[str]] = [_tokenize(t) for t in texts]
        self.doc_freqs: List[Counter] = [Counter(toks) for toks in self.docs_tokens]
        self.doc_lens: List[int] = [len(toks) for toks in self.docs_tokens]
        self.num_docs = len(self.docs_tokens)
        self.avg_dl = (sum(self.doc_lens) / self.num_docs) if self.num_docs else 0.0

        df: Counter = Counter()
        for freq in self.doc_freqs:
            for term in freq.keys():
                df[term] += 1

        self.idf: Dict[str, float] = {
            term: math.log((self.num_docs - count + 0.5) / (count + 0.5) + 1.0)
            for term, count in df.items()
        }

    def score_all(self, query: str) -> List[float]:
        """Compute BM25 relevance scores across all indexed documents."""
        if not self.num_docs:
            return []
        q_tokens = _tokenize(query)
        if not q_tokens:
            return [0.0] * self.num_docs

        scores = [0.0] * self.num_docs
        avg_dl = self.avg_dl or 1.0
        for idx, freq in enumerate(self.doc_freqs):
            dl = self.doc_lens[idx]
            norm_len = 1.0 - self.b + self.b * (dl / avg_dl)
            s = 0.0
            for term in q_tokens:
                tf = freq.get(term, 0)
                if tf == 0:
                    continue
                idf = self.idf.get(term, 0.0)
                s += idf * (tf * (self.k1 + 1.0)) / (tf + self.k1 * norm_len)
            scores[idx] = s
        return scores


class VectorStore:
    """Hybrid Dense (FAISS or Gemini Embeddings) + Lexical (BM25) vector store with RRF and MMR."""

    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        local_files_only: bool = True,
        backend: Optional[str] = None,
    ):
        self.model_name = model_name
        self.local_files_only = local_files_only
        self.backend = _resolve_backend(backend)
        self.embedder = None
        self.index = None
        self.vectors: List[List[float]] = []
        self.entries: List[Dict] = []
        self.bm25: BM25Index = BM25Index([])

    def _ensure_embedder(self):
        if self.embedder is None:
            self.embedder = get_embedder(self.model_name, local_files_only=self.local_files_only)
        return self.embedder

    def encode_texts(self, texts: List[str]) -> List[List[float]]:
        """Encode texts into L2-normalized embedding vectors across local or Gemini backend."""
        if not texts:
            return []

        if self.embedder is not None:
            embs = self.embedder.encode(texts, convert_to_numpy=True, normalize_embeddings=True)
            return [[float(x) for x in row] for row in embs]

        if self.backend == "local" and faiss is not None:
            embedder = self._ensure_embedder()
            embs = embedder.encode(texts, convert_to_numpy=True, normalize_embeddings=True)
            return [[float(x) for x in row] for row in embs]

        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise EnvironmentError("GEMINI_API_KEY is not set for Gemini embedding backend.")
        return _gemini_embed_texts(texts, api_key)

    def build(self, chunks: List[Dict]) -> None:
        """Build dense (FAISS or pure-Python cosine) and BM25 lexical indices from chunk dicts."""
        self.entries = list(chunks or [])
        texts = [c["text"] for c in self.entries]
        self.bm25 = BM25Index(texts)
        self.index = None
        self.vectors = []

        if not texts:
            return

        if self.backend == "local" and faiss is not None and np is not None:
            vecs = self.encode_texts(texts)
            arr = np.asarray(vecs, dtype=np.float32)
            self.index = faiss.IndexFlatIP(arr.shape[1])
            self.index.add(arr)
            self.vectors = vecs
            return

        # Serverless / pure-Python mode
        if self.embedder is not None:
            self.vectors = self.encode_texts(texts)
        elif os.getenv("GEMINI_API_KEY"):
            try:
                self.vectors = self.encode_texts(texts)
            except Exception:
                # Gracefully degrade on 429 rate-limit / transient API errors
                self.vectors = _hashed_ngram_embed(texts)
        else:
            self.vectors = _hashed_ngram_embed(texts)

    def save(self, index_path: str, metadata_path: str, embeddings_path: Optional[str] = None) -> None:
        """Persist vector index, embeddings JSON, and chunk metadata to disk."""
        ensure_dir(os.path.dirname(index_path))
        ensure_dir(os.path.dirname(metadata_path))
        if self.index is not None and faiss is not None:
            faiss.write_index(self.index, index_path)
        elif os.path.exists(index_path):
            os.remove(index_path)

        with open(metadata_path, "w", encoding="utf-8") as f:
            json.dump(self.entries, f, ensure_ascii=False, indent=2)

        emb_path = embeddings_path or os.path.join(os.path.dirname(metadata_path), "embeddings_gemini.json")
        if self.backend in {"gemini", "hashed"}:
            if self.vectors:
                ensure_dir(os.path.dirname(emb_path))
                with open(emb_path, "w", encoding="utf-8") as f:
                    json.dump(self.vectors, f)
            elif os.path.exists(emb_path):
                os.remove(emb_path)

    def load(self, index_path: str, metadata_path: str, embeddings_path: Optional[str] = None) -> None:
        """Load persisted metadata, BM25 index, and FAISS or JSON embeddings."""
        with open(metadata_path, "r", encoding="utf-8") as f:
            self.entries = json.load(f)
        self.bm25 = BM25Index([e["text"] for e in self.entries])
        self.index = None
        self.vectors = []

        emb_path = embeddings_path or os.path.join(os.path.dirname(metadata_path), "embeddings_gemini.json")
        if self.backend == "local" and faiss is not None and self.entries and os.path.exists(index_path):
            self.index = faiss.read_index(index_path)
        elif self.entries and os.path.exists(emb_path):
            with open(emb_path, "r", encoding="utf-8") as f:
                self.vectors = json.load(f)
        elif self.backend == "gemini" and self.entries:
            texts = [e["text"] for e in self.entries]
            if os.getenv("GEMINI_API_KEY"):
                try:
                    self.vectors = self.encode_texts(texts)
                except Exception:
                    self.vectors = _hashed_ngram_embed(texts)
            else:
                self.vectors = _hashed_ngram_embed(texts)
            try:
                ensure_dir(os.path.dirname(emb_path))
                with open(emb_path, "w", encoding="utf-8") as f:
                    json.dump(self.vectors, f)
            except Exception:
                pass

    def _get_doc_vector(self, idx: int) -> Optional[List[float]]:
        if self.vectors and idx < len(self.vectors):
            return self.vectors[idx]
        if self.index is not None:
            return [float(x) for x in self.index.reconstruct(idx)]
        return None

    def _mmr_select(
        self,
        candidates: List[Dict],
        query_vec: Optional[List[float]],
        k: int,
        mmr_lambda: float,
    ) -> List[Dict]:
        """Select diverse top-k candidates via Maximal Marginal Relevance."""
        if len(candidates) <= 1 or query_vec is None:
            return candidates[:k]

        cand_vecs: List[Optional[List[float]]] = [self._get_doc_vector(c["index"]) for c in candidates]
        if any(v is None for v in cand_vecs):
            return candidates[:k]

        selected: List[int] = []
        remaining = list(range(len(candidates)))

        while remaining and len(selected) < k:
            best_pos = remaining[0]
            best_mmr = float("-inf")
            for pos in remaining:
                rel = candidates[pos]["score"]
                v_pos = cand_vecs[pos]
                assert v_pos is not None
                if not selected:
                    diversity_penalty = 0.0
                else:
                    diversity_penalty = max(_dot(cand_vecs[s], v_pos) for s in selected)  # type: ignore[arg-type]
                mmr_score = mmr_lambda * (0.7 * rel + 0.3 * _dot(query_vec, v_pos)) - (
                    1.0 - mmr_lambda
                ) * diversity_penalty
                if mmr_score > best_mmr:
                    best_mmr = mmr_score
                    best_pos = pos
            selected.append(best_pos)
            remaining.remove(best_pos)

        return [candidates[i] for i in selected]

    def search_detailed(
        self,
        query: str,
        k: int = 5,
        mode: str = "hybrid",
        dense_weight: float = 0.65,
        lexical_weight: float = 0.35,
        rrf_k: int = 60,
        candidate_multiplier: int = 3,
        score_threshold: Optional[float] = None,
        rerank_mmr: bool = False,
        mmr_lambda: float = 0.75,
    ) -> List[Dict]:
        """Retrieve ranked chunks with dense, lexical, and fused score breakdown."""
        if not self.entries or k <= 0:
            return []

        n_entries = len(self.entries)
        pool_k = min(n_entries, max(k * max(candidate_multiplier, 1), k))
        mode = (mode or "hybrid").lower()

        dense_scores: Dict[int, float] = {}
        dense_ranks: Dict[int, int] = {}
        query_vec: Optional[List[float]] = None

        has_dense_store = (self.index is not None) or (len(self.vectors) == n_entries)
        if mode in {"hybrid", "dense"} and has_dense_store:
            vec_dim = len(self.vectors[0]) if self.vectors else 0
            if self.index is None and vec_dim == 256 and self.embedder is None:
                query_vec = _hashed_ngram_embed([query], dim=256)[0]
            else:
                try:
                    q_vecs = self.encode_texts([query])
                    query_vec = q_vecs[0] if q_vecs else None
                except Exception:
                    query_vec = _hashed_ngram_embed([query], dim=vec_dim)[0] if vec_dim == 256 else None

            if query_vec is not None:
                if self.index is not None and np is not None:
                    q_arr = np.asarray([query_vec], dtype=np.float32)
                    d_scores, d_idxs = self.index.search(q_arr, pool_k)
                    for rank, (idx, sc) in enumerate(zip(d_idxs[0], d_scores[0]), start=1):
                        if idx == -1:
                            continue
                        dense_scores[int(idx)] = float(sc)
                        dense_ranks[int(idx)] = rank
                elif self.vectors and len(self.vectors[0]) == len(query_vec):
                    scored_dense = sorted(
                        ((i, _dot(query_vec, vec)) for i, vec in enumerate(self.vectors)),
                        key=lambda x: x[1],
                        reverse=True,
                    )[:pool_k]
                    for rank, (idx, sc) in enumerate(scored_dense, start=1):
                        dense_scores[idx] = float(sc)
                        dense_ranks[idx] = rank

        lexical_scores: Dict[int, float] = {}
        lexical_ranks: Dict[int, int] = {}
        if mode in {"hybrid", "lexical"}:
            raw_bm25 = self.bm25.score_all(query)
            max_bm25 = max(raw_bm25) if raw_bm25 else 0.0
            ranked_lex = sorted(
                ((i, s) for i, s in enumerate(raw_bm25) if s > 0.0),
                key=lambda x: x[1],
                reverse=True,
            )[:pool_k]
            for rank, (idx, sc) in enumerate(ranked_lex, start=1):
                lexical_scores[idx] = float(sc / max_bm25) if max_bm25 > 0 else 0.0
                lexical_ranks[idx] = rank

        if mode == "dense":
            candidate_ids = list(dense_ranks.keys())
        elif mode == "lexical":
            candidate_ids = list(lexical_ranks.keys())
        else:
            candidate_ids = list(set(dense_ranks.keys()) | set(lexical_ranks.keys()))

        if not candidate_ids:
            return []

        max_rrf = (dense_weight + lexical_weight) / (rrf_k + 1)
        candidates: List[Dict] = []

        for idx in candidate_ids:
            d_sc = dense_scores.get(idx, 0.0)
            l_sc = lexical_scores.get(idx, 0.0)
            if mode == "dense":
                final_score = d_sc
            elif mode == "lexical":
                final_score = l_sc
            else:
                rrf = 0.0
                if idx in dense_ranks:
                    rrf += dense_weight / (rrf_k + dense_ranks[idx])
                if idx in lexical_ranks:
                    rrf += lexical_weight / (rrf_k + lexical_ranks[idx])
                rrf_norm = rrf / max_rrf if max_rrf > 0 else 0.0
                affine = dense_weight * max(0.0, d_sc) + lexical_weight * l_sc
                final_score = 0.55 * rrf_norm + 0.45 * affine

            if score_threshold is not None and final_score < float(score_threshold):
                continue

            candidates.append({
                "index": idx,
                "score": float(final_score),
                "dense_score": float(d_sc),
                "lexical_score": float(l_sc),
                "entry": self.entries[idx],
            })

        candidates.sort(key=lambda c: c["score"], reverse=True)
        if rerank_mmr and query_vec is not None and len(candidates) > k:
            return self._mmr_select(candidates[:pool_k], query_vec, k, mmr_lambda)
        return candidates[:k]

    def search(self, query: str, k: int = 5, **kwargs) -> List[Tuple[int, float]]:
        """Backward-compatible search returning `(entry_index, score)` tuples."""
        detailed = self.search_detailed(query, k=k, **kwargs)
        return [(item["index"], item["score"]) for item in detailed]


def ensure_vector_store(config_path: str = "config.yaml") -> Tuple[VectorStore, Dict]:
    """Instantiate an empty VectorStore configured from `config.yaml`."""
    cfg = load_config(config_path)
    emb_cfg = cfg.get("embeddings", {})
    model_name = emb_cfg.get("model_name", "sentence-transformers/all-MiniLM-L6-v2")
    local_only = bool(emb_cfg.get("local_files_only", True))
    backend = emb_cfg.get("backend")
    vs = VectorStore(model_name=model_name, local_files_only=local_only, backend=backend)
    return vs, cfg


def build_and_persist_vector_store(chunks: List[Dict], config_path: str = "config.yaml") -> VectorStore:
    """Build a VectorStore from chunks and persist index, embeddings, and metadata."""
    vs, cfg = ensure_vector_store(config_path)
    vs.build(chunks)
    paths = cfg["paths"]
    vs.save(paths["faiss_index_path"], paths["faiss_metadata_path"], paths.get("embeddings_json_path"))
    return vs


def load_vector_store(config_path: str = "config.yaml") -> VectorStore:
    """Load persisted VectorStore from disk."""
    vs, cfg = ensure_vector_store(config_path)
    paths = cfg["paths"]
    index_path = paths["faiss_index_path"]
    metadata_path = paths["faiss_metadata_path"]
    embeddings_path = paths.get("embeddings_json_path")
    if os.path.exists(metadata_path):
        vs.load(index_path, metadata_path, embeddings_path)
    else:
        raise FileNotFoundError("Vector store index or metadata not found. Build it first.")
    return vs


def get_index_stats(config_path: str = "config.yaml") -> Dict:
    """Return summary stats about the current persisted vector index."""
    cfg = load_config(config_path)
    paths = cfg["paths"]
    metadata_path = paths["faiss_metadata_path"]
    index_path = paths["faiss_index_path"]
    emb_path = paths.get("embeddings_json_path") or os.path.join(os.path.dirname(metadata_path), "embeddings_gemini.json")
    backend = _resolve_backend()

    if not os.path.exists(metadata_path):
        return {
            "index_exists": False,
            "num_chunks": 0,
            "unique_sources": [],
            "num_sources": 0,
            "embedding_backend": backend,
            "embedding_model": "gemini-embedding-001" if backend == "gemini" else cfg.get("embeddings", {}).get("model_name"),
        }

    with open(metadata_path, "r", encoding="utf-8") as f:
        entries = json.load(f)

    sources = sorted({e.get("metadata", {}).get("source", "") for e in entries if e.get("metadata", {}).get("source")})
    has_dense = os.path.exists(index_path) or os.path.exists(emb_path)
    return {
        "index_exists": len(entries) > 0 and (has_dense or backend == "gemini"),
        "num_chunks": len(entries),
        "unique_sources": sources,
        "num_sources": len(sources),
        "embedding_backend": backend,
        "embedding_model": "gemini-embedding-001" if backend == "gemini" else cfg.get("embeddings", {}).get("model_name"),
    }
