"""FAISS-backed semantic similarity for ATS scoring."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from app.config import get_settings


class FAISSStore:
    """Lightweight FAISS vector store for resume ↔ job matching."""

    def __init__(self, index_dir: str | None = None):
        settings = get_settings()
        self.index_dir = Path(index_dir or settings.faiss_index_dir)
        self.index_dir.mkdir(parents=True, exist_ok=True)
        self._index = None
        self._texts: list[str] = []
        self._embeddings = None

    def _get_embeddings(self):
        if self._embeddings is None:
            from app.llm import get_embeddings

            self._embeddings = get_embeddings()
        return self._embeddings

    def _embed(self, texts: list[str]) -> np.ndarray:
        emb = self._get_embeddings()
        vectors = emb.embed_documents(texts)
        arr = np.array(vectors, dtype=np.float32)
        # L2 normalize for cosine similarity via inner product
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        norms = np.clip(norms, 1e-9, None)
        return arr / norms

    def build(self, texts: list[str]) -> None:
        import faiss

        if not texts:
            raise ValueError("Cannot build FAISS index with empty texts.")
        vectors = self._embed(texts)
        dim = vectors.shape[1]
        index = faiss.IndexFlatIP(dim)
        index.add(vectors)
        self._index = index
        self._texts = list(texts)

    def similarity(self, query: str, top_k: int = 1) -> list[tuple[str, float]]:
        """Return (text, score) pairs. Score is cosine similarity in [-1, 1]."""
        import faiss

        if self._index is None or not self._texts:
            raise RuntimeError("FAISS index is empty. Call build() first.")
        q = self._embed([query])
        k = min(top_k, len(self._texts))
        scores, idxs = self._index.search(q, k)
        results = []
        for score, idx in zip(scores[0], idxs[0]):
            if idx < 0:
                continue
            results.append((self._texts[idx], float(score)))
        return results

    def save(self, name: str = "default") -> None:
        import faiss

        if self._index is None:
            return
        faiss.write_index(self._index, str(self.index_dir / f"{name}.faiss"))
        meta = {"texts": self._texts}
        (self.index_dir / f"{name}.json").write_text(json.dumps(meta), encoding="utf-8")

    def load(self, name: str = "default") -> bool:
        import faiss

        index_path = self.index_dir / f"{name}.faiss"
        meta_path = self.index_dir / f"{name}.json"
        if not index_path.exists() or not meta_path.exists():
            return False
        self._index = faiss.read_index(str(index_path))
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        self._texts = meta.get("texts", [])
        return True


def semantic_similarity(resume_text: str, job_text: str) -> float:
    """
    Compute cosine similarity between resume and job description.
    Returns a float in [0, 1]. Falls back to keyword Jaccard if embeddings fail.
    """
    try:
        store = FAISSStore()
        # Chunk job description for better matching signal
        chunks = _chunk_text(job_text, chunk_size=500, overlap=50)
        if not chunks:
            chunks = [job_text]
        store.build(chunks)
        results = store.similarity(resume_text, top_k=min(3, len(chunks)))
        if not results:
            return 0.0
        avg = sum(s for _, s in results) / len(results)
        # Map roughly from [-1,1] / typical [0,1] to [0,1]
        return round(max(0.0, min(1.0, (avg + 1) / 2 if avg < 0 else avg)), 4)
    except Exception:
        from app.utils.keywords import keyword_overlap

        overlap = keyword_overlap(resume_text, job_text)
        return round(overlap["keyword_coverage"] / 100.0, 4)


def _chunk_text(text: str, chunk_size: int = 500, overlap: int = 50) -> list[str]:
    words = text.split()
    if not words:
        return []
    chunks = []
    step = max(1, chunk_size - overlap)
    for i in range(0, len(words), step):
        chunk = " ".join(words[i : i + chunk_size])
        if chunk.strip():
            chunks.append(chunk)
        if i + chunk_size >= len(words):
            break
    return chunks
