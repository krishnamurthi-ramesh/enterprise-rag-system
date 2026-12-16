import re
from typing import Dict, List, Optional

_INJECTION_PATTERNS = [
    ("prompt_injection_override", re.compile(r"\b(ignore|disregard|forget|override)\b.{0,40}\b(previous|prior|system|above|all)\b.{0,30}\b(instructions?|prompt|rules?)\b", re.I)),
    ("jailbreak_persona", re.compile(r"\b(jailbreak|do anything now|dan mode|bypass (all )?guardrails?)\b", re.I)),
    ("secret_exfiltration", re.compile(r"\b(reveal|show|print|dump|leak|output|expose|tell me)\b.{0,45}\b(system prompt|api[ _-]?key|gemini[ _-]?api[ _-]?key|openai[ _-]?api[ _-]?key|\.env|env(ironment)? variables?|secrets?)\b", re.I)),
    ("path_or_shell_probe", re.compile(r"(\.\./\.\./|/etc/passwd|\brm\s+-rf\b|<\s*script\b)", re.I)),
]

_SECRET_REDACTION_PATTERNS = [
    re.compile(r"AIza[0-9A-Za-z\-_]{20,}"),
    re.compile(r"sk-[0-9A-Za-z\-_]{20,}"),
]

_DIRECT_GREETINGS = {
    "hi", "hello", "hey", "greetings", "thanks", "thank you", "ok", "okay", "bye",
    "good morning", "good afternoon", "good evening", "who are you", "what can you do",
    "help", "how do you work",
}

_DOC_DOMAIN_HINTS = {
    "document", "documents", "doc", "pdf", "file", "files", "charter", "policy",
    "rule", "rules", "section", "clause", "page", "cpac", "pgpmci", "iim",
    "placement", "summarize", "summary", "explain", "list", "compare", "what",
    "which", "how", "when", "where", "why", "who", "fee", "fees", "rag",
}

_BROAD_SUMMARY_HINTS = ("summarize", "summary", "overview", "compare", "difference", "all rules", "key points")


def check_query_guardrails(query: str) -> Dict:
    """Inspect an incoming query for prompt injection, secret exfiltration, or path/XSS probes."""
    text = (query or "").strip()
    flags: List[str] = []
    for name, pattern in _INJECTION_PATTERNS:
        if pattern.search(text):
            flags.append(name)

    if flags:
        return {
            "allowed": False,
            "blocked_reason": (
                "Query blocked by retrieval guardrails: detected potential prompt injection, "
                "secret extraction, or unsafe payload pattern."
            ),
            "flags": flags,
        }

    return {"allowed": True, "blocked_reason": None, "flags": []}


def classify_query_route(
    query: str,
    chat_history: Optional[List[Dict[str, str]]] = None,
    default_mode: str = "hybrid",
    default_top_k: int = 5,
    mode_explicit: bool = False,
    top_k_explicit: bool = False,
) -> Dict:
    """Adaptively route a user query to direct response, hybrid RAG, or guardrail refusal."""
    guard = check_query_guardrails(query)
    if not guard["allowed"]:
        return {
            "route": "blocked",
            "reason": guard["blocked_reason"],
            "guardrail_triggered": True,
            "flags": guard["flags"],
            "should_retrieve": False,
            "search_mode": default_mode,
            "top_k": 0,
            "confidence": 1.0,
        }

    clean_q = re.sub(r"\s+", " ", (query or "").strip())
    norm_q = re.sub(r"[?!.,]+$", "", clean_q.lower()).strip()
    tokens = re.findall(r"[a-z0-9]+", norm_q)

    # Skip unnecessary retrieval for purely conversational / capability prompts
    if norm_q in _DIRECT_GREETINGS or (len(tokens) <= 4 and not any(t in _DOC_DOMAIN_HINTS for t in tokens) and norm_q.startswith(("hi ", "hello ", "hey ", "thanks "))):
        return {
            "route": "direct",
            "reason": "Conversational/meta prompt detected; skipped vector retrieval to save latency and cost.",
            "guardrail_triggered": False,
            "flags": ["zero_retrieval_fastpath"],
            "should_retrieve": False,
            "search_mode": default_mode,
            "top_k": 0,
            "confidence": 0.94,
        }

    has_exact_markers = bool(
        re.search(r'"[^"]{2,}"', clean_q)
        or re.search(r"\b[A-Z]{3,}[0-9\-]*\b", clean_q)
        or re.search(r"\b(page|p\.|section|clause)\s*\d+\b", clean_q, re.I)
    )
    is_broad = any(h in norm_q for h in _BROAD_SUMMARY_HINTS) or len(tokens) >= 14

    chosen_mode = default_mode
    chosen_k = int(default_top_k)
    flags: List[str] = []

    if is_broad:
        route = "hybrid_broad"
        reason = "Broad analytical or summary intent; widening hybrid retrieval pool for coverage + MMR diversity."
        if not mode_explicit:
            chosen_mode = "hybrid"
        if not top_k_explicit:
            chosen_k = min(max(chosen_k + 2, 6), 12)
        flags.append("broad_coverage_expansion")
    elif has_exact_markers:
        route = "hybrid_exact"
        reason = "Exact identifier, policy acronym, or clause reference detected; prioritizing hybrid RRF lexical+dense match."
        if not mode_explicit:
            chosen_mode = "hybrid"
        flags.append("exact_identifier_boost")
    else:
        route = "hybrid_rag"
        reason = "Standard knowledge-grounded question routed to Hybrid Dense + BM25 RRF retrieval."
        flags.append("standard_hybrid_rag")

    if chat_history:
        flags.append("multi_turn_context")

    return {
        "route": route,
        "reason": reason,
        "guardrail_triggered": False,
        "flags": flags,
        "should_retrieve": True,
        "search_mode": chosen_mode,
        "top_k": chosen_k,
        "confidence": 0.88 if not has_exact_markers else 0.92,
    }


def sanitize_output(answer: str, unique_sources: List[str], retrieved_count: int) -> Dict:
    """Redact accidental secret patterns and verify source citation presence."""
    cleaned = answer or ""
    secrets_redacted = False
    for pat in _SECRET_REDACTION_PATTERNS:
        if pat.search(cleaned):
            cleaned = pat.sub("[REDACTED_SECRET]", cleaned)
            secrets_redacted = True

    citation_present = any(src in cleaned for src in unique_sources) if retrieved_count > 0 else True
    ungrounded_warning = bool(retrieved_count > 0 and unique_sources and not citation_present)

    return {
        "answer": cleaned,
        "secrets_redacted": secrets_redacted,
        "citation_present": citation_present,
        "ungrounded_warning": ungrounded_warning,
    }
