import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from mcp_server import (
    MCP_PROTOCOL_VERSION,
    MCP_RESOURCES,
    MCP_SERVER_INFO,
    MCP_TOOLS,
    handle_mcp_message,
)
from src.data_processing import (
    SUPPORTED_EXTENSIONS,
    delete_raw_document,
    list_raw_documents,
    process_raw_documents,
)
from src.evaluation import (
    evaluate_answer_records,
    evaluate_retrieval_records,
    load_eval_dataset,
)
from src.rag_pipeline import answer_query
from src.utils import ensure_dir, file_extension, load_config, sanitize_filename, save_json
from src.vector_store import build_and_persist_vector_store, get_index_stats

WEB_DIR = Path(PROJECT_ROOT) / "web"

app = FastAPI(
    title="Enterprise RAG System API",
    version="2.0.0",
    description="Hybrid Dense + BM25 Retrieval-Augmented Generation, Glassmorphism Web UI, and Evaluation REST API.",
)

cors_origins = [o.strip() for o in os.getenv("CORS_ORIGINS", "*").split(",") if o.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

if WEB_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")


class IngestRequest(BaseModel):
    chunk_size: Optional[int] = Field(default=None, ge=100, le=4000)
    chunk_overlap: Optional[int] = Field(default=None, ge=0, le=2000)


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1)
    top_k: Optional[int] = Field(default=None, ge=1, le=25)
    search_mode: Optional[str] = Field(default=None, pattern="^(hybrid|dense|lexical)$")
    score_threshold: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    provider: Optional[str] = Field(default=None, pattern="^(gemini|extractive|ollama|openai|openai_compatible)$")
    model: Optional[str] = None
    temperature: Optional[float] = Field(default=None, ge=0.0, le=2.0)
    max_tokens: Optional[int] = Field(default=None, ge=32, le=4096)
    chat_history: Optional[List[Dict[str, str]]] = None
    use_router: bool = True


class EvaluateRequest(BaseModel):
    dataset_items: Optional[List[Dict]] = None
    top_k: Optional[int] = Field(default=None, ge=1, le=25)
    search_mode: Optional[str] = Field(default=None, pattern="^(hybrid|dense|lexical)$")
    provider: Optional[str] = Field(default=None, pattern="^(gemini|extractive|ollama|openai|openai_compatible)$")
    model: Optional[str] = None
    include_answer_quality: bool = True


class DatasetItemRequest(BaseModel):
    question: str = Field(..., min_length=1)
    relevant_sources: List[str] = Field(..., min_length=1)
    ground_truth: str = ""


@app.get("/", include_in_schema=False)
def serve_web_ui():
    """Serve the Glassmorphism web application."""
    index_file = WEB_DIR / "index.html"
    if not index_file.exists():
        raise HTTPException(status_code=404, detail="Web frontend not found.")
    return FileResponse(str(index_file))


@app.get("/health")
def health() -> Dict:
    """Return service health, active config, Gemini readiness, and vector index stats."""
    cfg = load_config()
    stats = get_index_stats()
    return {
        "status": "ok",
        "web_ui": "/",
        "gemini_configured": bool(os.getenv("GEMINI_API_KEY")),
        "index_stats": stats,
        "retrieval": {
            "search_mode": cfg.get("retrieval", {}).get("search_mode", "hybrid"),
            "top_k": cfg.get("retrieval", {}).get("top_k", 5),
        },
        "llm": {
            "provider": cfg.get("llm", {}).get("provider", "gemini"),
            "model": cfg.get("llm", {}).get("model", "gemini-3.5-flash-lite"),
        },
        "agentic": {
            "router_enabled": True,
            "guardrails_enabled": True,
        },
        "mcp": {
            "protocol_version": MCP_PROTOCOL_VERSION,
            "http_endpoint": "/mcp",
            "stdio_entrypoint": "python mcp_server.py",
            "tools": [t["name"] for t in MCP_TOOLS],
        },
    }


@app.get("/documents")
def get_documents() -> Dict:
    """List raw documents and current vector index status."""
    cfg = load_config()
    raw_dir = cfg["paths"]["raw_documents_dir"]
    return {
        "documents": list_raw_documents(raw_dir),
        "index_stats": get_index_stats(),
    }


@app.post("/documents/upload")
async def upload_documents(files: List[UploadFile] = File(...)) -> Dict:
    """Upload one or more supported documents with filename and size validation."""
    cfg = load_config()
    raw_dir = cfg["paths"]["raw_documents_dir"]
    ensure_dir(raw_dir)
    max_bytes = int(cfg.get("ui", {}).get("max_upload_mb", 25)) * 1024 * 1024

    saved = []
    for up in files:
        try:
            safe_name = sanitize_filename(up.filename or "")
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e))

        ext = file_extension(safe_name)
        if ext not in SUPPORTED_EXTENSIONS:
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported extension '{ext}'. Allowed: {sorted(SUPPORTED_EXTENSIONS)}",
            )

        content = await up.read()
        if len(content) > max_bytes:
            raise HTTPException(status_code=413, detail=f"File '{safe_name}' exceeds {max_bytes // (1024 * 1024)}MB limit.")

        dest = Path(raw_dir).resolve() / safe_name
        with open(dest, "wb") as f:
            f.write(content)
        saved.append({"name": safe_name, "size_bytes": len(content)})

    return {"saved": saved, "count": len(saved)}


@app.delete("/documents/{filename}")
def remove_document(filename: str) -> Dict:
    """Delete a raw document by filename."""
    cfg = load_config()
    raw_dir = cfg["paths"]["raw_documents_dir"]
    try:
        deleted = delete_raw_document(raw_dir, filename)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    if not deleted:
        raise HTTPException(status_code=404, detail=f"Document '{filename}' not found.")
    return {"deleted": filename}


@app.post("/ingest")
def ingest_documents(req: Optional[IngestRequest] = None) -> Dict:
    """Process all raw documents and rebuild the hybrid FAISS + BM25 index."""
    req = req or IngestRequest()
    t0 = time.perf_counter()
    try:
        raw_docs = list_raw_documents(load_config()["paths"]["raw_documents_dir"])
        if not raw_docs:
            raise HTTPException(
                status_code=400,
                detail="No raw documents found to ingest. Upload at least one document first.",
            )
        chunks = process_raw_documents(
            chunk_size_override=req.chunk_size,
            chunk_overlap_override=req.chunk_overlap,
        )
        build_and_persist_vector_store(chunks)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))

    dur = round(time.perf_counter() - t0, 3)
    return {
        "status": "indexed",
        "num_chunks": len(chunks),
        "duration_s": dur,
        "index_stats": get_index_stats(),
    }


@app.post("/query")
def query_rag(req: QueryRequest) -> Dict:
    """Answer a natural-language question with retrieved context and citations."""
    try:
        return answer_query(
            query=req.question,
            top_k=req.top_k,
            search_mode=req.search_mode,
            score_threshold=req.score_threshold,
            provider=req.provider,
            model=req.model,
            temperature=req.temperature,
            max_tokens=req.max_tokens,
            chat_history=req.chat_history,
            use_router=req.use_router,
        )
    except FileNotFoundError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    except (EnvironmentError, ConnectionError) as e:
        raise HTTPException(status_code=503, detail=str(e))
    except NotImplementedError as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.get("/evaluate/dataset")
def get_eval_dataset() -> Dict:
    """Return the evaluation benchmark dataset items."""
    cfg = load_config()
    dataset_path = os.path.join(cfg["paths"]["evaluation_dir"], "dataset.json")
    items = load_eval_dataset(dataset_path)
    return {"items": items, "count": len(items)}


@app.post("/evaluate/dataset")
def append_eval_dataset(item: DatasetItemRequest) -> Dict:
    """Append a benchmark case to `data/evaluation/dataset.json`."""
    cfg = load_config()
    dataset_path = os.path.join(cfg["paths"]["evaluation_dir"], "dataset.json")
    items = load_eval_dataset(dataset_path)
    new_entry = {
        "question": item.question.strip(),
        "relevant_sources": [s.strip() for s in item.relevant_sources if s.strip()],
        "ground_truth": item.ground_truth.strip(),
    }
    items.append(new_entry)
    save_json(items, dataset_path)
    return {"added": new_entry, "count": len(items)}


@app.post("/evaluate")
def run_evaluation(req: Optional[EvaluateRequest] = None) -> Dict:
    """Run retrieval and optional end-to-end RAG answer quality evaluation."""
    req = req or EvaluateRequest()
    try:
        ret_rows = evaluate_retrieval_records(
            top_k=req.top_k,
            search_mode=req.search_mode,
            dataset_items=req.dataset_items,
        )
    except FileNotFoundError as e:
        raise HTTPException(status_code=400, detail=str(e))

    if not ret_rows:
        raise HTTPException(status_code=404, detail="No evaluation dataset items available.")

    ret_keys = [k for k in ret_rows[0].keys() if k != "question"]
    ret_summary = {
        col: round(sum(float(r[col]) for r in ret_rows) / len(ret_rows), 4)
        for col in ret_keys
    }

    response: Dict = {
        "retrieval_summary": ret_summary,
        "retrieval_results": ret_rows,
    }

    if req.include_answer_quality:
        try:
            ans_rows = evaluate_answer_records(
                top_k=req.top_k,
                search_mode=req.search_mode,
                provider=req.provider,
                model=req.model,
                dataset_items=req.dataset_items,
            )
            if ans_rows:
                skip = {"question", "answer_preview", "ground_truth"}
                ans_keys = [k for k in ans_rows[0].keys() if k not in skip]
                ans_summary = {
                    col: round(sum(float(r[col]) for r in ans_rows) / len(ans_rows), 4)
                    for col in ans_keys
                }
                response["answer_quality_summary"] = ans_summary
                response["answer_quality_results"] = ans_rows
        except (EnvironmentError, ConnectionError) as e:
            response["answer_quality_error"] = str(e)

    return response


@app.get("/mcp")
def mcp_manifest() -> Dict:
    """Return MCP server capabilities, tools, resources, and connection snippets."""
    return {
        "server": MCP_SERVER_INFO,
        "protocolVersion": MCP_PROTOCOL_VERSION,
        "tools": MCP_TOOLS,
        "resources": MCP_RESOURCES,
        "claude_cursor_config": {
            "mcpServers": {
                "enterprise-rag": {
                    "command": "python",
                    "args": ["mcp_server.py"],
                }
            }
        },
    }


@app.post("/mcp")
def mcp_rpc(payload: Dict) -> Dict:
    """Handle JSON-RPC 2.0 Model Context Protocol calls over HTTP."""
    resp = handle_mcp_message(payload)
    if resp is None:
        return {"status": "accepted"}
    return resp
