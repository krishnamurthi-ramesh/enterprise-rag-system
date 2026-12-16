import os
import re
import time
from typing import Dict, List, Optional

from openai import OpenAI

from .router import check_query_guardrails, classify_query_route, sanitize_output
from .utils import load_config
from .vector_store import VectorStore, load_vector_store

SYSTEM_PROMPT = (
    "You are an enterprise RAG assistant. Answer strictly using the provided context. "
    "Cite every factual claim inline using [Source, p.X] (or [Source] if no page number). "
    "If the context does not contain enough information, state clearly what is missing."
)

_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has", "have",
    "how", "in", "is", "it", "of", "on", "or", "that", "the", "this", "to", "was",
    "what", "when", "where", "which", "who", "will", "with", "about", "into", "their",
}


def _format_citation(metadata: Dict) -> str:
    src = metadata.get("source") or "unknown"
    page = metadata.get("page")
    return f"[{src}, p.{page}]" if page else f"[{src}]"


def build_prompt(query: str, contexts: List[Dict]) -> str:
    """Format retrieved chunks and query into a grounded RAG user prompt."""
    context_texts = []
    for i, c in enumerate(contexts, start=1):
        md = c.get("metadata", {})
        src = md.get("source") or "unknown"
        page = md.get("page")
        prefix = f"[{i}] Source: {src}"
        if page:
            prefix += f", Page: {page}"
        context_texts.append(f"{prefix}\n{c['text']}")
    joined_context = "\n\n".join(context_texts)
    return (
        f"Context:\n{joined_context}\n\n"
        f"Question: {query}\n"
        f"Provide a clear, concise answer grounded only in the context above and cite sources inline."
    )


def _extractive_synthesize(
    query: str,
    contexts: List[Dict],
    max_bullets: int = 5,
    vector_store: Optional[VectorStore] = None,
) -> str:
    """Zero-key deterministic grounded synthesizer from retrieved chunks."""
    if not contexts:
        return "I could not find relevant information in the indexed documents to answer this question."

    q_terms = {
        tok for tok in re.findall(r"[a-z0-9]+", query.lower())
        if len(tok) > 1 and tok not in _STOPWORDS
    }

    candidates: List[tuple] = []
    seen_norm = set()

    for rank, ctx in enumerate(contexts):
        citation = _format_citation(ctx.get("metadata", {}))
        chunk_score = float(ctx.get("score", 0.0))
        raw_parts = re.split(r"(?<=[.!?])\s+|\n+", ctx.get("text", ""))
        for part in raw_parts:
            sent = re.sub(r"\s+", " ", part).strip(" •-\t")
            if len(sent) < 20 or sent.endswith(":"):
                continue
            norm = sent.lower()
            if norm in seen_norm:
                continue
            seen_norm.add(norm)

            s_terms = set(re.findall(r"[a-z0-9]+", norm))
            overlap = len(q_terms & s_terms) / max(len(q_terms), 1) if q_terms else 0.0
            candidates.append((sent, citation, overlap, chunk_score, rank))

    if not candidates:
        top = contexts[0]
        citation = _format_citation(top.get("metadata", {}))
        snippet = re.sub(r"\s+", " ", top["text"]).strip()[:320]
        return f"Based on the retrieved context {citation}:\n\n{snippet}"

    # Use cached sentence embeddings when available for accurate sentence-level grounding
    sem_sims = [0.0] * len(candidates)
    if vector_store is not None and getattr(vector_store, "embedder", None) is not None:
        try:
            q_vec = vector_store.encode_texts([query])[0]
            s_vecs = vector_store.encode_texts([c[0] for c in candidates])
            sem_sims = [float(max(0.0, sum(a * b for a, b in zip(sv, q_vec)))) for sv in s_vecs]
        except Exception:
            pass

    scored_sentences: List[tuple] = []
    for (sent, citation, overlap, chunk_score, rank), sem in zip(candidates, sem_sims):
        if any(sem_sims):
            combined = 0.55 * sem + 0.30 * overlap + 0.15 * max(0.0, chunk_score)
        else:
            combined = 0.55 * overlap + 0.30 * max(0.0, chunk_score) + 0.15 / (rank + 1)
        scored_sentences.append((combined, sent, citation))

    scored_sentences.sort(key=lambda x: x[0], reverse=True)
    selected = scored_sentences[:max_bullets]
    lines = ["**Grounded Summary (Extractive Mode):**"]
    for _, sent, citation in selected:
        lines.append(f"- {sent} {citation}")
    return "\n".join(lines)


GEMINI_OPENAI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
GEMINI_FALLBACK_MODELS = ("gemini-3.5-flash-lite", "gemini-3.5-flash", "gemini-3.8-flash")


def _generate_with_provider(
    provider: str,
    model: str,
    messages: List[Dict],
    query: str,
    contexts: List[Dict],
    temperature: float,
    max_tokens: int,
    base_url: Optional[str] = None,
    api_key_env: str = "OPENAI_API_KEY",
    vector_store: Optional[VectorStore] = None,
) -> str:
    provider = (provider or "extractive").lower()

    if provider == "extractive":
        return _extractive_synthesize(query, contexts, vector_store=vector_store)

    if provider == "gemini":
        api_key = os.getenv("GEMINI_API_KEY") or os.getenv(api_key_env) or os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise EnvironmentError(
                "GEMINI_API_KEY is not set. Add it to .env or switch provider to 'extractive'."
            )
        client = OpenAI(api_key=api_key, base_url=base_url or GEMINI_OPENAI_BASE_URL, max_retries=1)
        candidates = [model] + [m for m in GEMINI_FALLBACK_MODELS if m != model]
        last_err: Optional[Exception] = None
        for cand in candidates:
            if not cand:
                continue
            try:
                completion = client.chat.completions.create(
                    model=cand,
                    messages=messages,
                    temperature=temperature,
                    max_tokens=max(int(max_tokens or 512), 256),
                )
                content = completion.choices[0].message.content
                if content:
                    return content
            except Exception as e:
                last_err = e
                msg = str(e).lower()
                if any(tok in msg for tok in ("404", "503", "unavailable", "not found", "high demand")):
                    continue
                raise ConnectionError(f"Gemini request failed: {e}") from e
        raise ConnectionError(f"Gemini request failed across candidate models ({last_err}).")

    if provider in {"openai", "openai_compatible"}:
        api_key = os.getenv(api_key_env) or os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise EnvironmentError(
                f"{api_key_env} is not set. Set it in your environment/.env or switch provider to 'extractive' or 'ollama'."
            )
        client_kwargs = {"api_key": api_key}
        if base_url and provider == "openai_compatible":
            client_kwargs["base_url"] = base_url
        client = OpenAI(**client_kwargs)
        completion = client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        return completion.choices[0].message.content or ""

    if provider == "ollama":
        try:
            import ollama
        except Exception as e:
            raise ImportError("Ollama python client not installed. Add 'ollama' to requirements.") from e

        options = {"temperature": temperature}
        if max_tokens:
            options["num_predict"] = int(max_tokens)
        try:
            resp = ollama.chat(model=model, messages=messages, options=options)
            return resp["message"]["content"]
        except Exception as e:
            raise ConnectionError(
                f"Ollama request failed for model '{model}'. Ensure `ollama serve` is running and model is pulled ({e})."
            ) from e

    raise NotImplementedError(f"Unsupported LLM provider: {provider}")


def answer_query(
    query: str,
    config_path: str = "config.yaml",
    top_k: Optional[int] = None,
    search_mode: Optional[str] = None,
    score_threshold: Optional[float] = None,
    provider: Optional[str] = None,
    model: Optional[str] = None,
    temperature: Optional[float] = None,
    max_tokens: Optional[int] = None,
    chat_history: Optional[List[Dict[str, str]]] = None,
    vector_store: Optional[VectorStore] = None,
    use_router: bool = True,
) -> Dict:
    """Route query through guardrails, retrieve relevant chunks, and synthesize a cited answer."""
    if not (query or "").strip():
        raise ValueError("Query must not be empty.")

    t_start = time.perf_counter()
    cfg = load_config(config_path)
    ret_cfg = cfg.get("retrieval", {})
    llm_cfg = cfg.get("llm", {})

    base_top_k = int(top_k if top_k is not None else ret_cfg.get("top_k", 5))
    base_mode = (search_mode or ret_cfg.get("search_mode", "hybrid")).lower()
    effective_threshold = score_threshold if score_threshold is not None else ret_cfg.get("score_threshold")

    eff_provider = (provider or llm_cfg.get("provider", "extractive")).lower()
    eff_model = model or llm_cfg.get("model", "extractive-grounded-v1")
    eff_temp = float(temperature if temperature is not None else llm_cfg.get("temperature", 0.2))
    eff_max_tokens = int(max_tokens if max_tokens is not None else llm_cfg.get("max_tokens", 512))

    if use_router:
        routing = classify_query_route(
            query=query,
            chat_history=chat_history,
            default_mode=base_mode,
            default_top_k=base_top_k,
            mode_explicit=search_mode is not None,
            top_k_explicit=top_k is not None,
        )
    else:
        guard = check_query_guardrails(query)
        routing = {
            "route": "blocked" if not guard["allowed"] else "manual",
            "reason": guard["blocked_reason"] or "Adaptive router bypassed; manual retrieval parameters applied.",
            "guardrail_triggered": not guard["allowed"],
            "flags": guard["flags"] if not guard["allowed"] else ["manual_override"],
            "should_retrieve": guard["allowed"],
            "search_mode": base_mode,
            "top_k": base_top_k if guard["allowed"] else 0,
            "confidence": 1.0,
        }

    if routing["route"] == "blocked":
        total_ms = (time.perf_counter() - t_start) * 1000.0
        return {
            "answer": (
                f"Request blocked by retrieval guardrails: {routing['reason']} "
                f"(flags: {', '.join(routing['flags'])})."
            ),
            "sources": [],
            "retrieved": [],
            "grounded_citations": [],
            "routing": routing,
            "guardrails": {
                "allowed": False,
                "flags": routing["flags"],
                "secrets_redacted": False,
                "ungrounded_warning": False,
            },
            "metrics": {
                "retrieval_ms": 0.0,
                "generation_ms": 0.0,
                "total_ms": round(total_ms, 2),
                "provider": eff_provider,
                "model": eff_model,
                "search_mode": base_mode,
                "num_retrieved": 0,
                "route": "blocked",
                "guardrail_triggered": True,
            },
        }

    if not routing["should_retrieve"]:
        total_ms = (time.perf_counter() - t_start) * 1000.0
        return {
            "answer": (
                "Hello! I am the Enterprise RAG assistant. Vector retrieval was skipped for this "
                "conversational prompt (`route: direct`). Ask a specific question about your indexed "
                "documents to trigger hybrid FAISS/Gemini + BM25 search with inline citations."
            ),
            "sources": [],
            "retrieved": [],
            "grounded_citations": [],
            "routing": routing,
            "guardrails": {
                "allowed": True,
                "flags": routing["flags"],
                "secrets_redacted": False,
                "ungrounded_warning": False,
            },
            "metrics": {
                "retrieval_ms": 0.0,
                "generation_ms": 0.0,
                "total_ms": round(total_ms, 2),
                "provider": eff_provider,
                "model": eff_model,
                "search_mode": routing["search_mode"],
                "num_retrieved": 0,
                "route": routing["route"],
                "guardrail_triggered": False,
            },
        }

    effective_top_k = int(routing["top_k"])
    effective_mode = routing["search_mode"]

    t_ret_start = time.perf_counter()
    vs = vector_store if vector_store is not None else load_vector_store(config_path)
    detailed = vs.search_detailed(
        query=query,
        k=effective_top_k,
        mode=effective_mode,
        dense_weight=float(ret_cfg.get("dense_weight", 0.65)),
        lexical_weight=float(ret_cfg.get("lexical_weight", 0.35)),
        rrf_k=int(ret_cfg.get("rrf_k", 60)),
        candidate_multiplier=int(ret_cfg.get("candidate_multiplier", 3)),
        score_threshold=effective_threshold,
        rerank_mmr=bool(ret_cfg.get("rerank_mmr", True)),
        mmr_lambda=float(ret_cfg.get("mmr_lambda", 0.75)),
    )
    retrieval_ms = (time.perf_counter() - t_ret_start) * 1000.0

    contexts: List[Dict] = []
    for item in detailed:
        entry = item["entry"]
        contexts.append({
            "text": entry["text"],
            "metadata": entry["metadata"],
            "score": item["score"],
            "dense_score": item["dense_score"],
            "lexical_score": item["lexical_score"],
        })

    messages: List[Dict[str, str]] = [{"role": "system", "content": SYSTEM_PROMPT}]
    if chat_history:
        for turn in chat_history[-6:]:
            role = turn.get("role")
            content = turn.get("content")
            if role in {"user", "assistant"} and content:
                messages.append({"role": role, "content": content})
    messages.append({"role": "user", "content": build_prompt(query, contexts)})

    t_gen_start = time.perf_counter()
    if not contexts:
        answer = (
            "No indexed chunks matched your query above the configured threshold. "
            "Try lowering the score threshold, uploading documents, or rebuilding the index."
        )
    else:
        answer = _generate_with_provider(
            provider=eff_provider,
            model=eff_model,
            messages=messages,
            query=query,
            contexts=contexts,
            temperature=eff_temp,
            max_tokens=eff_max_tokens,
            base_url=llm_cfg.get("base_url"),
            api_key_env=llm_cfg.get("api_key_env", "OPENAI_API_KEY"),
            vector_store=vs,
        )
    generation_ms = (time.perf_counter() - t_gen_start) * 1000.0

    sources = [c["metadata"] for c in contexts]
    unique_sources = sorted({s.get("source") for s in sources if s.get("source")})
    out_guard = sanitize_output(answer, unique_sources, len(contexts))
    answer = out_guard["answer"]
    grounded_citations = [src for src in unique_sources if src in answer]
    total_ms = (time.perf_counter() - t_start) * 1000.0

    return {
        "answer": answer,
        "sources": sources,
        "retrieved": contexts,
        "grounded_citations": grounded_citations,
        "routing": routing,
        "guardrails": {
            "allowed": True,
            "flags": routing["flags"],
            "secrets_redacted": out_guard["secrets_redacted"],
            "ungrounded_warning": out_guard["ungrounded_warning"],
        },
        "metrics": {
            "retrieval_ms": round(retrieval_ms, 2),
            "generation_ms": round(generation_ms, 2),
            "total_ms": round(total_ms, 2),
            "provider": eff_provider,
            "model": eff_model,
            "search_mode": effective_mode,
            "num_retrieved": len(contexts),
            "route": routing["route"],
            "guardrail_triggered": False,
        },
    }
