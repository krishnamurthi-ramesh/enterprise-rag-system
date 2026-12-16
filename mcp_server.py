"""Model Context Protocol (MCP) server exposing Enterprise RAG tools over stdio or HTTP."""

import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

PROJECT_ROOT = os.path.abspath(os.path.dirname(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.data_processing import process_raw_documents
from src.evaluation import (
    evaluate_answer_records,
    evaluate_retrieval_records,
    load_eval_dataset,
)
from src.rag_pipeline import answer_query
from src.router import classify_query_route
from src.utils import ensure_dir, file_extension, load_config, sanitize_filename
from src.vector_store import build_and_persist_vector_store, get_index_stats, load_vector_store

MCP_PROTOCOL_VERSION = "2025-03-26"
MCP_SERVER_INFO = {"name": "enterprise-rag-mcp", "version": "2.1.0"}
ALLOWED_MCP_INGEST_EXTENSIONS = {".txt", ".md", ".csv", ".json"}

MCP_TOOLS: List[Dict[str, Any]] = [
    {
        "name": "search_knowledge_base",
        "description": (
            "Search the enterprise RAG knowledge base using Adaptive Query Routing, "
            "prompt-injection guardrails, and Hybrid Dense + BM25 RRF retrieval."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Natural-language search query or question."},
                "top_k": {"type": "integer", "minimum": 1, "maximum": 20, "default": 5},
                "search_mode": {"type": "string", "enum": ["hybrid", "dense", "lexical"], "default": "hybrid"},
                "score_threshold": {"type": "number", "minimum": 0.0, "maximum": 1.0},
                "synthesize": {"type": "boolean", "default": True, "description": "Generate grounded answer with citations."},
                "provider": {
                    "type": "string",
                    "enum": ["gemini", "extractive", "ollama", "openai", "openai_compatible"],
                    "default": "extractive",
                },
                "use_router": {"type": "boolean", "default": True},
            },
            "required": ["query"],
        },
    },
    {
        "name": "ingest_document",
        "description": (
            "Safely ingest a text, markdown, CSV, or JSON document into the RAG knowledge base "
            "with filename sanitization and optional hybrid index rebuild."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "filename": {"type": "string", "description": "Target filename (.txt, .md, .csv, or .json)."},
                "content": {"type": "string", "description": "UTF-8 document text content."},
                "rebuild_index": {"type": "boolean", "default": True},
                "chunk_size": {"type": "integer", "minimum": 100, "maximum": 4000},
                "chunk_overlap": {"type": "integer", "minimum": 0, "maximum": 2000},
            },
            "required": ["filename", "content"],
        },
    },
    {
        "name": "run_rag_eval",
        "description": (
            "Run retrieval and optional answer-quality evaluation across dataset.json "
            "and check minimum CI regression gate thresholds."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "top_k": {"type": "integer", "minimum": 1, "maximum": 25},
                "search_mode": {"type": "string", "enum": ["hybrid", "dense", "lexical"], "default": "hybrid"},
                "include_answer_quality": {"type": "boolean", "default": False},
                "provider": {
                    "type": "string",
                    "enum": ["gemini", "extractive", "ollama", "openai", "openai_compatible"],
                    "default": "extractive",
                },
                "min_recall_at_5": {"type": "number", "minimum": 0.0, "maximum": 1.0, "default": 0.0},
                "min_mrr": {"type": "number", "minimum": 0.0, "maximum": 1.0, "default": 0.0},
            },
        },
    },
]

MCP_RESOURCES: List[Dict[str, str]] = [
    {
        "uri": "rag://health",
        "name": "Enterprise RAG Health & Index Telemetry",
        "mimeType": "application/json",
    },
    {
        "uri": "rag://dataset",
        "name": "Enterprise RAG Evaluation Benchmark Dataset",
        "mimeType": "application/json",
    },
]


def tool_search_knowledge_base(arguments: Dict[str, Any], config_path: str = "config.yaml") -> Dict[str, Any]:
    """Execute the `search_knowledge_base` MCP tool."""
    query = str(arguments.get("query") or "").strip()
    if not query:
        raise ValueError("'query' is required and cannot be empty.")

    synthesize = bool(arguments.get("synthesize", True))
    top_k = arguments.get("top_k")
    search_mode = arguments.get("search_mode")
    score_threshold = arguments.get("score_threshold")
    use_router = bool(arguments.get("use_router", True))
    provider = arguments.get("provider")

    if synthesize:
        return answer_query(
            query=query,
            config_path=config_path,
            top_k=int(top_k) if top_k is not None else None,
            search_mode=search_mode,
            score_threshold=float(score_threshold) if score_threshold is not None else None,
            provider=provider or "extractive",
            use_router=use_router,
        )

    cfg = load_config(config_path)
    ret_cfg = cfg.get("retrieval", {})
    base_k = int(top_k if top_k is not None else ret_cfg.get("top_k", 5))
    base_mode = (search_mode or ret_cfg.get("search_mode", "hybrid")).lower()

    routing = classify_query_route(
        query=query,
        default_mode=base_mode,
        default_top_k=base_k,
        mode_explicit=search_mode is not None,
        top_k_explicit=top_k is not None,
    ) if use_router else {
        "route": "manual",
        "guardrail_triggered": False,
        "should_retrieve": True,
        "search_mode": base_mode,
        "top_k": base_k,
        "flags": ["manual_override"],
    }

    if not routing["should_retrieve"]:
        return {"routing": routing, "retrieved": [], "count": 0}

    vs = load_vector_store(config_path)
    hits = vs.search_detailed(
        query=query,
        k=int(routing["top_k"]),
        mode=routing["search_mode"],
        score_threshold=float(score_threshold) if score_threshold is not None else ret_cfg.get("score_threshold"),
    )
    retrieved = [
        {
            "text": h["entry"]["text"],
            "metadata": h["entry"]["metadata"],
            "score": h["score"],
            "dense_score": h["dense_score"],
            "lexical_score": h["lexical_score"],
        }
        for h in hits
    ]
    return {"routing": routing, "retrieved": retrieved, "count": len(retrieved)}


def tool_ingest_document(arguments: Dict[str, Any], config_path: str = "config.yaml") -> Dict[str, Any]:
    """Execute the `ingest_document` MCP tool with path and extension safety boundaries."""
    raw_name = str(arguments.get("filename") or "")
    safe_name = sanitize_filename(raw_name)
    ext = file_extension(safe_name)
    if ext not in ALLOWED_MCP_INGEST_EXTENSIONS:
        raise ValueError(
            f"Unsupported MCP text ingestion extension '{ext}'. Allowed: {sorted(ALLOWED_MCP_INGEST_EXTENSIONS)}"
        )

    content = arguments.get("content")
    if not isinstance(content, str) or not content.strip():
        raise ValueError("'content' must be a non-empty string.")

    cfg = load_config(config_path)
    max_bytes = int(cfg.get("ui", {}).get("max_upload_mb", 25)) * 1024 * 1024
    raw_bytes = content.encode("utf-8")
    if len(raw_bytes) > max_bytes:
        raise ValueError(f"Document exceeds {max_bytes // (1024 * 1024)}MB size limit.")

    raw_dir = cfg["paths"]["raw_documents_dir"]
    ensure_dir(raw_dir)
    dest = Path(raw_dir).resolve() / safe_name
    dest.write_bytes(raw_bytes)

    rebuild = bool(arguments.get("rebuild_index", True))
    if not rebuild:
        return {"status": "saved", "filename": safe_name, "size_bytes": len(raw_bytes), "rebuilt": False}

    t0 = time.perf_counter()
    chunk_size = arguments.get("chunk_size")
    chunk_overlap = arguments.get("chunk_overlap")
    chunks = process_raw_documents(
        config_path=config_path,
        chunk_size_override=int(chunk_size) if chunk_size is not None else None,
        chunk_overlap_override=int(chunk_overlap) if chunk_overlap is not None else None,
    )
    build_and_persist_vector_store(chunks, config_path=config_path)
    return {
        "status": "indexed",
        "filename": safe_name,
        "size_bytes": len(raw_bytes),
        "rebuilt": True,
        "num_chunks": len(chunks),
        "duration_s": round(time.perf_counter() - t0, 3),
        "index_stats": get_index_stats(config_path),
    }


def tool_run_rag_eval(arguments: Dict[str, Any], config_path: str = "config.yaml") -> Dict[str, Any]:
    """Execute the `run_rag_eval` MCP tool and compute pass/fail gate thresholds."""
    top_k = arguments.get("top_k")
    search_mode = arguments.get("search_mode")
    include_ans = bool(arguments.get("include_answer_quality", False))
    provider = str(arguments.get("provider") or "extractive")
    min_r5 = float(arguments.get("min_recall_at_5", 0.0))
    min_mrr = float(arguments.get("min_mrr", 0.0))

    ret_rows = evaluate_retrieval_records(
        config_path=config_path,
        top_k=int(top_k) if top_k is not None else None,
        search_mode=search_mode,
    )
    if not ret_rows:
        raise ValueError("Evaluation dataset is empty.")

    ret_keys = [k for k in ret_rows[0].keys() if k != "question"]
    ret_summary = {
        col: round(sum(float(r[col]) for r in ret_rows) / len(ret_rows), 4)
        for col in ret_keys
    }

    result: Dict[str, Any] = {
        "num_cases": len(ret_rows),
        "retrieval_summary": ret_summary,
        "gate_passed": (
            ret_summary.get("Recall@5", 0.0) >= min_r5
            and ret_summary.get("MRR", 0.0) >= min_mrr
        ),
    }

    if include_ans:
        ans_rows = evaluate_answer_records(
            config_path=config_path,
            top_k=int(top_k) if top_k is not None else None,
            search_mode=search_mode,
            provider=provider,
        )
        skip = {"question", "answer_preview", "ground_truth"}
        ans_keys = [k for k in ans_rows[0].keys() if k not in skip] if ans_rows else []
        result["answer_quality_summary"] = {
            col: round(sum(float(r[col]) for r in ans_rows) / len(ans_rows), 4)
            for col in ans_keys
        }

    return result


def handle_mcp_message(payload: Dict[str, Any], config_path: str = "config.yaml") -> Optional[Dict[str, Any]]:
    """Handle one MCP JSON-RPC 2.0 request and return a JSON-RPC response dict (or None for notifications)."""
    req_id = payload.get("id")
    method = payload.get("method")
    params = payload.get("params") or {}

    if not isinstance(method, str):
        return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32600, "message": "Invalid JSON-RPC request."}}

    if method.startswith("notifications/") and req_id is None:
        return None

    try:
        if method == "initialize":
            result = {
                "protocolVersion": MCP_PROTOCOL_VERSION,
                "capabilities": {"tools": {"listChanged": False}, "resources": {"listChanged": False}},
                "serverInfo": MCP_SERVER_INFO,
            }
        elif method == "ping":
            result = {}
        elif method == "tools/list":
            result = {"tools": MCP_TOOLS}
        elif method == "tools/call":
            name = params.get("name")
            arguments = params.get("arguments") or {}
            if name == "search_knowledge_base":
                out = tool_search_knowledge_base(arguments, config_path=config_path)
            elif name == "ingest_document":
                out = tool_ingest_document(arguments, config_path=config_path)
            elif name == "run_rag_eval":
                out = tool_run_rag_eval(arguments, config_path=config_path)
            else:
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32601, "message": f"Unknown MCP tool: {name}"},
                }
            result = {
                "content": [{"type": "text", "text": json.dumps(out, ensure_ascii=False, indent=2)}],
                "structuredContent": out,
                "isError": False,
            }
        elif method == "resources/list":
            result = {"resources": MCP_RESOURCES}
        elif method == "resources/read":
            uri = params.get("uri")
            cfg = load_config(config_path)
            if uri == "rag://health":
                body = {
                    "status": "ok",
                    "gemini_configured": bool(os.getenv("GEMINI_API_KEY")),
                    "index_stats": get_index_stats(config_path),
                }
            elif uri == "rag://dataset":
                ds_path = os.path.join(cfg["paths"]["evaluation_dir"], "dataset.json")
                body = {"items": load_eval_dataset(ds_path)}
            else:
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32602, "message": f"Unknown resource URI: {uri}"},
                }
            result = {
                "contents": [{"uri": uri, "mimeType": "application/json", "text": json.dumps(body, indent=2)}]
            }
        else:
            return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32601, "message": f"Method not found: {method}"}}

        return {"jsonrpc": "2.0", "id": req_id, "result": result}
    except Exception as exc:
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "content": [{"type": "text", "text": f"Tool error: {exc}"}],
                "isError": True,
            },
        }


def run_stdio_server(config_path: str = "config.yaml") -> None:
    """Run blocking line-delimited JSON-RPC 2.0 MCP loop over stdin/stdout."""
    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            payload = json.loads(line)
        except json.JSONDecodeError as exc:
            resp = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": f"Parse error: {exc}"}}
            sys.stdout.write(json.dumps(resp) + "\n")
            sys.stdout.flush()
            continue

        resp = handle_mcp_message(payload, config_path=config_path)
        if resp is not None:
            sys.stdout.write(json.dumps(resp) + "\n")
            sys.stdout.flush()


if __name__ == "__main__":
    run_stdio_server()
