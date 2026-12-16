# Enterprise RAG System — Agentic Hybrid Retrieval, MCP Server & Evaluation Lab

[![Enterprise RAG CI & Eval Gate](https://github.com/krishnamurthi-ramesh/enterprise-rag-system/actions/workflows/ci.yml/badge.svg)](https://github.com/krishnamurthi-ramesh/enterprise-rag-system/actions/workflows/ci.yml)

**Live Production Deployment (Vercel):** https://enterprise-rag-system-two.vercel.app/

A production-oriented **Agentic Retrieval-Augmented Generation (RAG)** system featuring:
- **Adaptive Query Router & Guardrails (`src/router.py`)**: Fast-paths conversational prompts (`route: direct`), boosts exact acronym/clause lookups (`route: hybrid_exact`), expands broad analytical queries (`route: hybrid_broad`), blocks prompt-injection / secret-exfiltration attempts before hitting LLMs, and redacts accidental key leakage in outputs.
- **Model Context Protocol (MCP) Server (`mcp_server.py` + `POST /mcp`)**: Exposes `search_knowledge_base`, `ingest_document`, and `run_rag_eval` tools + `rag://health` and `rag://dataset` resources over both stdio JSON-RPC 2.0 (for Claude, Cursor, Antigravity) and HTTP (`/mcp`).
- **Hybrid Dense + BM25 RRF Retrieval (`src/vector_store.py`)**: Combines FAISS / `gemini-embedding-001` (768-d) semantic vectors and BM25 lexical scoring with Reciprocal Rank Fusion (RRF) and Maximal Marginal Relevance (MMR) diversity reranking.
- **Glassmorphism Web UI (`web/`) + Alternate Streamlit Studio (`app/streamlit_app.py`)**: Real-time citations, routing/guardrail telemetry, document upload & index rebuilds, benchmark runner, and live MCP inspection.
- **Automated CI Evaluation Gate (`scripts/eval_gate.py` + `.github/workflows/ci.yml`)**: Enforces `pytest`, bytecode compilation, and quantitative `Recall@5`, `MRR`, and `Faithfulness` thresholds on every push and PR.

## Architecture

```text
enterprise-rag-system/
├── api/
│   ├── main.py                 # FastAPI REST API, Glassmorphism UI host, & POST /mcp endpoint
│   └── index.py                # Vercel Serverless Function entrypoint
├── mcp_server.py               # MCP stdio JSON-RPC 2.0 server & tool dispatcher
├── web/
│   ├── index.html              # Glassmorphism RAG Studio SPA
│   ├── styles.css              # Frosted glass styling & responsive layout
│   └── app.js                  # Live RAG chat, router/guardrail telemetry, KB & Eval client
├── src/
│   ├── router.py               # Adaptive query router, prompt-injection & output guardrails
│   ├── rag_pipeline.py         # Multi-provider pipeline (Gemini, Extractive, Ollama, OpenAI)
│   ├── vector_store.py         # Hybrid FAISS/Gemini + BM25 RRF + MMR vector store
│   ├── data_processing.py      # Multi-format loader (PDF/DOCX/TXT/MD/CSV/JSON) & safety checks
│   ├── evaluation.py           # Recall@K, HitRate@K, MRR, NDCG@K, Faithfulness, Citation Accuracy
│   └── utils.py                # Config normalization, Vercel /tmp mirror, boundary-aware chunking
├── scripts/
│   ├── eval_gate.py            # CI regression gate enforcing Recall@5, MRR, and Faithfulness
│   ├── setup.ps1               # Local virtual environment setup
│   └── start_live.ps1          # Launch FastAPI + Streamlit locally
├── tests/                      # Pytest suite (unit, router, MCP, API, & Vercel tests)
├── .github/workflows/ci.yml    # GitHub Actions CI + Eval Regression Gate
├── config.yaml                 # Runtime defaults (Gemini + Hybrid RRF + MMR)
├── vercel.json                 # Vercel FastAPI deployment configuration
├── requirements.txt            # Lean serverless runtime dependencies (Vercel <250MB limit)
├── requirements-local.txt      # Full local stack (FAISS, SentenceTransformers, Streamlit, Pytest)
└── Dockerfile                  # Containerized deployment
```

## Quick Start (Local Run)

1. **Install local dependencies**:
   ```bash
   pip install -r requirements-local.txt
   ```

2. **Configure environment** (copy `.env.example` to `.env` and add `GEMINI_API_KEY`):
   ```bash
   cp .env.example .env
   ```

3. **Start Glassmorphism Web UI + REST API + MCP Endpoint**:
   ```bash
   uvicorn api.main:app --host 127.0.0.1 --port 8000
   ```
   - Web App: `http://127.0.0.1:8000/`
   - OpenAPI Swagger: `http://127.0.0.1:8000/docs`
   - MCP Manifest: `http://127.0.0.1:8000/mcp`
   - Optional Streamlit UI: `streamlit run app/streamlit_app.py --server.port 8501`

## Connect via Model Context Protocol (MCP)

Add this server to **Claude Desktop**, **Cursor**, or **Antigravity**:

```json
{
  "mcpServers": {
    "enterprise-rag": {
      "command": "python",
      "args": ["mcp_server.py"],
      "cwd": "/path/to/enterprise-rag-system"
    }
  }
}
```

Or send JSON-RPC 2.0 requests directly to `POST /mcp` (`tools/list`, `tools/call`, `resources/list`, `resources/read`).

## LLM Providers

- **`gemini`** *(default)*: `gemini-3.5-flash-lite` + `gemini-embedding-001` (768-d) via `GEMINI_API_KEY` in `.env` or Vercel Environment Variables.
- **`extractive`**: Zero-key deterministic grounded synthesis with inline `[source, p.X]` citations (runs cleanly in offline CI).
- **`ollama`**, **`openai`**, **`openai_compatible`**: Configurable via `config.yaml` or UI controls.

## Verification & CI Eval Gate

```bash
python -m pytest -v
python scripts/eval_gate.py --min-recall5 0.60 --min-mrr 0.45 --min-faithfulness 0.35
```
