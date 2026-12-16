import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

from .utils import (
    ensure_dir,
    file_extension,
    load_config,
    read_docx,
    read_pdf,
    read_txt,
)

SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt", ".md", ".csv", ".json"}


def load_documents_from_dir(directory: str) -> List[Dict]:
    """Load and normalize supported documents recursively from a directory."""
    docs: List[Dict] = []
    if not os.path.exists(directory):
        return docs

    for root, dirs, files in os.walk(directory):
        dirs.sort()
        for fn in sorted(files):
            path = os.path.join(root, fn)
            ext = file_extension(path)
            if ext not in SUPPORTED_EXTENSIONS:
                continue

            rel_source = os.path.relpath(path, directory).replace("\\", "/")
            if ext == ".pdf":
                pages = read_pdf(path)
                for p in pages:
                    if p["text"]:
                        docs.append({
                            "source": rel_source,
                            "page": p["page"],
                            "text": p["text"],
                            "type": "pdf",
                        })
            elif ext == ".docx":
                text = read_docx(path)
                if text:
                    docs.append({
                        "source": rel_source,
                        "page": None,
                        "text": text,
                        "type": "docx",
                    })
            else:
                text = read_txt(path)
                if text:
                    docs.append({
                        "source": rel_source,
                        "page": None,
                        "text": text,
                        "type": ext.lstrip("."),
                    })
    return docs


def list_raw_documents(directory: str) -> List[Dict]:
    """List raw source documents with size and timestamp metadata."""
    items: List[Dict] = []
    if not os.path.exists(directory):
        return items

    for root, dirs, files in os.walk(directory):
        dirs.sort()
        for fn in sorted(files):
            path = os.path.join(root, fn)
            ext = file_extension(path)
            if ext not in SUPPORTED_EXTENSIONS:
                continue
            stat = os.stat(path)
            items.append({
                "name": fn,
                "source": os.path.relpath(path, directory).replace("\\", "/"),
                "extension": ext,
                "size_bytes": stat.st_size,
                "modified_at": datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc).isoformat(),
            })
    return items


def delete_raw_document(directory: str, source_name: str) -> bool:
    """Safely delete a raw document inside `directory`, preventing path traversal."""
    base_dir = Path(directory).resolve()
    target = (base_dir / source_name).resolve()
    if base_dir == target or base_dir not in target.parents:
        raise ValueError("Invalid document path outside raw documents directory.")
    if not target.exists() or not target.is_file():
        return False
    target.unlink()
    return True


def chunk_documents(docs: List[Dict], chunk_size: int, chunk_overlap: int) -> List[Dict]:
    """Split loaded document entries into metadata-rich text chunks."""
    from .utils import chunk_text

    chunks: List[Dict] = []
    for doc in docs:
        text = doc.get("text", "")
        if not text:
            continue
        parts = chunk_text(text, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        for i, part in enumerate(parts):
            md = {
                "source": doc.get("source"),
                "page": doc.get("page"),
                "chunk_id": i,
                "type": doc.get("type"),
                "char_count": len(part),
                "word_count": len(part.split()),
            }
            chunks.append({"text": part, "metadata": md})
    return chunks


def process_raw_documents(
    config_path: str = "config.yaml",
    chunk_size_override: Optional[int] = None,
    chunk_overlap_override: Optional[int] = None,
) -> List[Dict]:
    """Load and chunk all supported documents configured in `config.yaml`."""
    cfg = load_config(config_path)
    raw_dir = cfg["paths"]["raw_documents_dir"]
    ensure_dir(raw_dir)
    docs = load_documents_from_dir(raw_dir)
    chunk_cfg = cfg.get("chunking", {})
    chunk_size = int(chunk_size_override if chunk_size_override is not None else chunk_cfg.get("chunk_size", 600))
    chunk_overlap = int(
        chunk_overlap_override if chunk_overlap_override is not None else chunk_cfg.get("chunk_overlap", 120)
    )
    return chunk_documents(docs, chunk_size, chunk_overlap)
