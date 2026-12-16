import json
import os
import re
import shutil
from pathlib import Path
from typing import Dict, List, Optional

import yaml
from docx import Document
from PyPDF2 import PdfReader

# Disable TensorFlow import inside transformers/sentence-transformers for fast startup
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")


def ensure_dir(path: str) -> None:
    """Create directory (and parents) if it does not already exist."""
    if path:
        os.makedirs(path, exist_ok=True)


def _resolve_config_path(config_path: Optional[str]) -> Path:
    project_root = Path(__file__).resolve().parents[1]
    if config_path:
        cfg_path = Path(config_path)
        if cfg_path.is_absolute():
            return cfg_path
        for base in (Path.cwd(), project_root):
            candidate = base / cfg_path
            if candidate.exists():
                return candidate.resolve()
        p = Path.cwd()
        for _ in range(6):
            maybe = p / cfg_path
            if maybe.exists():
                return maybe.resolve()
            if p.parent == p:
                break
            p = p.parent
        return (Path.cwd() / cfg_path).resolve()

    for candidate in (Path.cwd() / "config.yaml", project_root / "config.yaml"):
        if candidate.exists():
            return candidate.resolve()

    p = Path.cwd()
    for _ in range(6):
        maybe = p / "config.yaml"
        if maybe.exists():
            return maybe.resolve()
        if p.parent == p:
            break
        p = p.parent

    raise FileNotFoundError(
        f"Could not find 'config.yaml'. Looked in cwd ({Path.cwd()}) and project root ({project_root})"
    )


def _load_dotenv(env_path: Path) -> None:
    """Load key=value pairs from `.env` into `os.environ` without overwriting existing env vars."""
    if not env_path.exists() or not env_path.is_file():
        return
    with open(env_path, "r", encoding="utf-8") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, val = line.split("=", 1)
            key = key.strip()
            val = val.strip().strip('"').strip("'")
            if key:
                os.environ.setdefault(key, val)


def load_config(config_path: Optional[str] = None) -> Dict:
    """Load configuration file and normalize all configured paths relative to config directory."""
    cfg_path = _resolve_config_path(config_path)
    _load_dotenv(cfg_path.parent / ".env")
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}

    cfg_dir = cfg_path.parent
    paths = cfg.setdefault("paths", {})

    def _abs(val: str) -> str:
        p = Path(val)
        return str((cfg_dir / p).resolve()) if not p.is_absolute() else str(p)

    defaults = {
        "raw_documents_dir": "data/raw_documents",
        "evaluation_dir": "data/evaluation",
        "vector_store_dir": "data/vector_store",
        "faiss_index_path": "data/vector_store/index.faiss",
        "faiss_metadata_path": "data/vector_store/metadata.json",
        "embeddings_json_path": "data/vector_store/embeddings_gemini.json",
    }
    for key, default_val in defaults.items():
        paths[key] = _abs(paths.get(key, default_val))

    # On read-only serverless runtimes (e.g. Vercel), mirror seeded data into /tmp once
    if os.getenv("VERCEL", "").lower() in {"1", "true", "yes"}:
        tmp_base = Path(os.getenv("RAG_TMP_DIR", "/tmp/rag_data"))
        for key in ("raw_documents_dir", "evaluation_dir", "vector_store_dir"):
            seeded_dir = Path(paths[key])
            rel = seeded_dir.relative_to(cfg_dir) if seeded_dir.is_relative_to(cfg_dir) else Path(seeded_dir.name)
            target_dir = tmp_base / rel
            if not target_dir.exists():
                target_dir.mkdir(parents=True, exist_ok=True)
                if seeded_dir.exists():
                    for item in seeded_dir.iterdir():
                        if item.is_file():
                            shutil.copy2(item, target_dir / item.name)
            paths[key] = str(target_dir)

        for file_key, dir_key in (
            ("faiss_index_path", "vector_store_dir"),
            ("faiss_metadata_path", "vector_store_dir"),
            ("embeddings_json_path", "vector_store_dir"),
        ):
            paths[file_key] = str(Path(paths[dir_key]) / Path(paths[file_key]).name)
    else:
        for dir_key in ("raw_documents_dir", "evaluation_dir", "vector_store_dir"):
            ensure_dir(paths[dir_key])

    return cfg


def save_json(data: object, path: str) -> None:
    """Persist JSON data to disk, creating parent directories if needed."""
    ensure_dir(os.path.dirname(path))
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def sanitize_filename(filename: str) -> str:
    """Sanitize an uploaded filename to prevent path traversal or invalid path characters."""
    name = os.path.basename((filename or "").replace("\\", "/")).strip()
    name = name.replace("\x00", "")
    name = re.sub(r'[<>:"/\\|?*]', "_", name)
    name = name.strip(". ")
    if not name or name in {".", ".."}:
        raise ValueError("Invalid filename.")
    return name


def clean_text(text: str) -> str:
    """Normalize PDF/document whitespace artifacts while preserving paragraph structure."""
    if not text:
        return ""
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\xa0", " ")

    # Many PDFs extracted by PyPDF2 emit '\n \n' between individual words and '\n \n \n' at breaks.
    if len(re.findall(r"\n[ \t]+\n", text)) >= 4:
        text = re.sub(r"(?:\n[ \t]+){2,}\n", "\n\n", text)
        text = re.sub(r"\n[ \t]+\n", " ", text)

    # Place bullet markers on clean lines
    text = re.sub(r"[ \t]*([●○•▪])[ \t]*", r"\n• ", text)
    # Collapse excess spaces/tabs on each line
    lines = [re.sub(r"[ \t]{2,}", " ", ln).strip() for ln in text.split("\n")]
    cleaned = "\n".join(lines)
    # Join punctuation that got stranded on the next line after PDF extraction
    cleaned = re.sub(r"\s*\n([,.;:])", r"\1", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def _split_long_unit(unit: str, chunk_size: int) -> List[str]:
    """Split an oversized unit along word boundaries; fall back to hard slice only for single huge tokens."""
    if len(unit) <= chunk_size:
        return [unit]

    words = unit.split()
    if not words:
        return [unit[i : i + chunk_size] for i in range(0, len(unit), chunk_size)]

    pieces: List[str] = []
    current: List[str] = []
    current_len = 0
    for word in words:
        if len(word) > chunk_size:
            if current:
                pieces.append(" ".join(current))
                current = []
                current_len = 0
            for i in range(0, len(word), chunk_size):
                pieces.append(word[i : i + chunk_size])
            continue

        added_len = len(word) + (1 if current else 0)
        if current_len + added_len > chunk_size and current:
            pieces.append(" ".join(current))
            current = [word]
            current_len = len(word)
        else:
            current.append(word)
            current_len += added_len

    if current:
        pieces.append(" ".join(current))
    return pieces


def chunk_text(text: str, chunk_size: int = 500, chunk_overlap: int = 100) -> List[str]:
    """Split text into boundary-aware chunks without cutting through words."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be > 0")
    if chunk_overlap < 0:
        raise ValueError("chunk_overlap must be >= 0")
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be < chunk_size")

    cleaned = clean_text(text)
    if not cleaned:
        return []
    if len(cleaned) <= chunk_size:
        return [cleaned]

    # Split first into paragraphs, then sentences, preserving semantic boundaries
    raw_units: List[str] = []
    for para in re.split(r"\n\n+", cleaned):
        para = para.strip()
        if not para:
            continue
        if len(para) <= chunk_size:
            raw_units.append(para)
        else:
            for sent in re.split(r"(?<=[.!?])\s+|\n+", para):
                sent = sent.strip()
                if sent:
                    raw_units.extend(_split_long_unit(sent, chunk_size))

    chunks: List[str] = []
    buffer: List[str] = []
    buffer_len = 0

    for unit in raw_units:
        sep_len = 1 if buffer else 0
        if buffer and buffer_len + sep_len + len(unit) > chunk_size:
            chunk_str = " ".join(buffer).strip()
            if chunk_str:
                chunks.append(chunk_str)

            # Build overlap tail from whole words of the flushed chunk
            if chunk_overlap > 0 and chunk_str:
                tail_words: List[str] = []
                tail_len = 0
                for w in reversed(chunk_str.split()):
                    w_add = len(w) + (1 if tail_words else 0)
                    if tail_len + w_add > chunk_overlap:
                        break
                    tail_words.append(w)
                    tail_len += w_add
                tail_words.reverse()
                # Only keep overlap if adding the next unit still fits or makes progress
                overlap_text = " ".join(tail_words)
                if overlap_text and len(overlap_text) + 1 + len(unit) <= chunk_size:
                    buffer = [overlap_text]
                    buffer_len = len(overlap_text)
                else:
                    buffer = []
                    buffer_len = 0
            else:
                buffer = []
                buffer_len = 0

        if buffer:
            buffer.append(unit)
            buffer_len += 1 + len(unit)
        else:
            buffer = [unit]
            buffer_len = len(unit)

    if buffer:
        last = " ".join(buffer).strip()
        if last:
            chunks.append(last)

    return chunks


def read_pdf(path: str) -> List[Dict]:
    """Extract cleaned text page-by-page from a PDF file."""
    reader = PdfReader(path)
    pages = []
    for i, page in enumerate(reader.pages):
        try:
            text = clean_text(page.extract_text() or "")
        except Exception:
            text = ""
        pages.append({"page": i + 1, "text": text})
    return pages


def read_docx(path: str) -> str:
    """Extract cleaned paragraph text from a DOCX file."""
    doc = Document(path)
    return clean_text("\n\n".join([p.text for p in doc.paragraphs if p.text.strip()]))


def read_txt(path: str) -> str:
    """Read and normalize a UTF-8/plain text or Markdown file."""
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        return clean_text(f.read())


def file_extension(path: str) -> str:
    """Return lowercase file extension including leading dot."""
    return os.path.splitext(path)[1].lower()
