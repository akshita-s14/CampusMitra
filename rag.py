"""Document loading, chunking, embedding, and NumPy cosine-similarity search."""

import json
import logging
import zlib
from pathlib import Path
from typing import Any

import numpy as np

import config

logger = logging.getLogger(__name__)

_EMBEDDER_CACHE: Any = None
_HASH_DIM = 384


def load_documents(folder: Path | str = config.DOCS_DIR) -> list[dict[str, Any]]:
    """Load all .txt and .pdf files from folder as {source, page, text} dicts."""
    folder_path = Path(folder)
    if not folder_path.exists():
        logger.warning("Documents folder does not exist: %s", folder_path)
        return []

    docs: list[dict[str, Any]] = []
    for path in sorted(folder_path.iterdir()):
        suffix = path.suffix.lower()
        if suffix == ".txt":
            text = path.read_text(encoding="utf-8", errors="replace").strip()
            if text:
                docs.append({"source": path.name, "page": 1, "text": text})
        elif suffix == ".pdf":
            docs.extend(_load_pdf(path))
    return docs


def _load_pdf(path: Path) -> list[dict[str, Any]]:
    """Extract text per page from a PDF, skipping empty pages."""
    try:
        from pypdf import PdfReader
    except ImportError:
        logger.warning("pypdf is not installed; skipping PDF %s", path.name)
        return []

    reader = PdfReader(str(path))
    pages: list[dict[str, Any]] = []
    for idx, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if text:
            pages.append({"source": path.name, "page": idx, "text": text})
    if not pages:
        logger.warning("PDF yielded no text (possibly scanned): %s", path.name)
    return pages


def chunk_text(
    text: str,
    size: int = config.CHUNK_SIZE,
    overlap: int = config.CHUNK_OVERLAP,
) -> list[str]:
    """Split text into word chunks of `size` with `overlap` words."""
    words = text.split()
    if not words or size <= 0:
        return []
    step = max(1, size - max(0, overlap))
    chunks: list[str] = []
    for start in range(0, len(words), step):
        chunk = " ".join(words[start : start + size])
        chunks.append(chunk)
        if start + size >= len(words):
            break
    return chunks


def _get_sentence_transformer() -> Any:
    """Lazily load SentenceTransformer if available and cached/reachable."""
    global _EMBEDDER_CACHE
    if _EMBEDDER_CACHE is not None:
        return _EMBEDDER_CACHE
    try:
        from sentence_transformers import SentenceTransformer

        _EMBEDDER_CACHE = SentenceTransformer(config.EMBEDDING_MODEL)
        return _EMBEDDER_CACHE
    except Exception as exc:
        logger.warning("SentenceTransformer unavailable (%s); using hashing fallback.", exc)
        _EMBEDDER_CACHE = False
        return False


def _hashing_embed(texts: list[str]) -> np.ndarray:
    """Deterministic L2-normalized bag-of-words/trigram hashing fallback."""
    mat = np.zeros((len(texts), _HASH_DIM), dtype=np.float32)
    for row, text in enumerate(texts):
        tokens = text.lower().split()
        for tok in tokens:
            clean = "".join(ch for ch in tok if ch.isalnum())
            if not clean:
                continue
            mat[row, zlib.crc32(clean.encode("utf-8")) % _HASH_DIM] += 1.0
            for i in range(max(0, len(clean) - 2)):
                tri = clean[i : i + 3]
                mat[row, zlib.crc32(tri.encode("utf-8")) % _HASH_DIM] += 0.5
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    return mat / norms


def embed_texts(texts: list[str], backend: str | None = None) -> tuple[np.ndarray, str]:
    """Embed texts into L2-normalized float32 vectors and return (matrix, backend_name)."""
    if not texts:
        return np.zeros((0, _HASH_DIM), dtype=np.float32), "hashing"
    if backend != "hashing":
        model = _get_sentence_transformer()
        if model:
            vecs = model.encode(texts, normalize_embeddings=True, convert_to_numpy=True)
            return np.asarray(vecs, dtype=np.float32), "sentence-transformers"
    return _hashing_embed(texts), "hashing"


def build_index(
    docs_dir: Path | str = config.DOCS_DIR,
    index_path: Path | str = config.INDEX_PATH,
) -> tuple[list[dict[str, Any]], np.ndarray, str]:
    """Load documents, chunk them, embed, and save index to disk."""
    docs = load_documents(docs_dir)
    chunks: list[dict[str, Any]] = []
    for doc in docs:
        for idx, text in enumerate(chunk_text(doc["text"])):
            chunks.append({
                "source": doc["source"],
                "page": doc["page"],
                "chunk_id": f"{doc['source']}_p{doc['page']}_c{idx}",
                "text": text,
            })

    texts = [c["text"] for c in chunks]
    embeddings, backend = embed_texts(texts)

    out_path = Path(index_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out_path,
        embeddings=embeddings,
        chunks_json=np.array(json.dumps(chunks)),
        backend=np.array(backend),
    )
    logger.info("Built index with %d chunks (%s) at %s", len(chunks), backend, out_path)
    return chunks, embeddings, backend


def load_index(
    index_path: Path | str = config.INDEX_PATH,
) -> tuple[list[dict[str, Any]], np.ndarray, str]:
    """Load existing index from disk, or build it if missing."""
    path = Path(index_path)
    if not path.exists():
        return build_index(index_path=path)
    data = np.load(path)
    chunks = json.loads(str(data["chunks_json"].item()))
    embeddings = np.asarray(data["embeddings"], dtype=np.float32)
    backend = str(data["backend"].item()) if "backend" in data else "hashing"
    return chunks, embeddings, backend


def search(
    query: str,
    k: int = config.TOP_K,
    threshold: float = config.SIMILARITY_THRESHOLD,
    index_data: tuple[list[dict[str, Any]], np.ndarray, str] | None = None,
) -> list[dict[str, Any]]:
    """Return top-k matching chunks above similarity threshold."""
    if not query.strip():
        return []
    chunks, embeddings, backend = index_data if index_data is not None else load_index()
    if not chunks or embeddings.shape[0] == 0:
        return []

    q_vec, _ = embed_texts([query], backend=backend)
    scores = embeddings @ q_vec[0]
    if float(np.max(scores)) < threshold:
        return []

    top_indices = np.argsort(scores)[::-1][:k]
    results: list[dict[str, Any]] = []
    for idx in top_indices:
        score = float(scores[idx])
        if score < threshold:
            continue
        chunk = chunks[int(idx)]
        results.append({
            "text": chunk["text"],
            "source": chunk["source"],
            "page": chunk["page"],
            "score": round(score, 4),
        })
    return results
