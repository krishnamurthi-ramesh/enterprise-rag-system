from fastapi.testclient import TestClient

from api.main import app


client = TestClient(app)


def test_health_and_documents_endpoints():
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert "index_stats" in body
    assert "gemini_configured" in body

    docs_resp = client.get("/documents")
    assert docs_resp.status_code == 200
    assert isinstance(docs_resp.json()["documents"], list)


def test_glassmorphism_web_ui_and_dataset_endpoints():
    home = client.get("/")
    assert home.status_code == 200
    assert "Enterprise RAG Studio" in home.text

    css = client.get("/static/styles.css")
    assert css.status_code == 200
    assert "backdrop-filter" in css.text

    js = client.get("/static/app.js")
    assert js.status_code == 200

    ds = client.get("/evaluate/dataset")
    assert ds.status_code == 200
    assert ds.json()["count"] >= 1


def test_upload_rejects_bad_extension_and_handles_roundtrip():
    bad = client.post(
        "/documents/upload",
        files=[("files", ("malware.exe", b"binary", "application/octet-stream"))],
    )
    assert bad.status_code == 400

    up = client.post(
        "/documents/upload",
        files=[("files", ("pytest_temp_note.txt", b"Enterprise RAG test note about FAISS and BM25.", "text/plain"))],
    )
    assert up.status_code == 200
    assert up.json()["count"] == 1

    # Clean up test file right away
    del_resp = client.delete("/documents/pytest_temp_note.txt")
    assert del_resp.status_code == 200


def test_delete_blocks_traversal():
    resp = client.delete("/documents/..%2Fconfig.yaml")
    assert resp.status_code in {400, 404}
