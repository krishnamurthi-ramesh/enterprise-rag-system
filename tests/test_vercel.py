from pathlib import Path
from types import SimpleNamespace

from api.index import app as vercel_app
from src.utils import load_config
from src.vector_store import VectorStore


def test_vercel_entrypoint_exports_fastapi_app():
    assert vercel_app.title == "Enterprise RAG System API"


def test_vercel_tmp_mirror_under_env(monkeypatch, tmp_path: Path):
    tmp_target = tmp_path / "rag_tmp"
    monkeypatch.setenv("VERCEL", "1")
    monkeypatch.setenv("RAG_TMP_DIR", str(tmp_target))

    cfg = load_config()
    assert str(tmp_target) in cfg["paths"]["raw_documents_dir"]
    assert Path(cfg["paths"]["evaluation_dir"], "dataset.json").exists()


def test_gemini_embedding_backend_pure_python_roundtrip(monkeypatch, tmp_path: Path):
    monkeypatch.setenv("GEMINI_API_KEY", "AIza-fake-key")

    def _fake_post(url, params=None, json=None, timeout=None):
        reqs = json["requests"]
        embs = []
        for req in reqs:
            txt = req["content"]["parts"][0]["text"].lower()
            v = [1.0 if "faiss" in txt else 0.1, 1.0 if "gemini" in txt else 0.1, 0.2]
            embs.append({"values": v})
        return SimpleNamespace(raise_for_status=lambda: None, json=lambda: {"embeddings": embs})

    monkeypatch.setattr("src.vector_store.httpx.post", _fake_post)

    vs = VectorStore(backend="gemini")
    chunks = [
        {"text": "FAISS vector search engine", "metadata": {"source": "a.txt", "chunk_id": 0}},
        {"text": "Gemini embedding cloud API", "metadata": {"source": "b.txt", "chunk_id": 0}},
    ]
    vs.build(chunks)
    assert len(vs.vectors) == 2

    idx_path = tmp_path / "index.faiss"
    meta_path = tmp_path / "metadata.json"
    emb_path = tmp_path / "embeddings_gemini.json"
    vs.save(str(idx_path), str(meta_path), str(emb_path))
    assert emb_path.exists()
    assert not idx_path.exists()

    vs2 = VectorStore(backend="gemini")
    vs2.load(str(idx_path), str(meta_path), str(emb_path))
    hits = vs2.search_detailed("Gemini embedding", k=1, mode="hybrid")
    assert len(hits) == 1
    assert hits[0]["entry"]["metadata"]["source"] == "b.txt"

