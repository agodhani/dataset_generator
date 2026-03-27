import json
from collections.abc import Callable
from pathlib import Path

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer


class SemanticIndex:
    """
    Embedding-based deduplication using sentence-transformers + FAISS.
    Catches near-duplicate inputs that share the same meaning but differ in phrasing.
    Runs alongside HashIndex — hash check filters exact duplicates, semantic check
    filters paraphrases above a cosine similarity threshold.
    """

    def __init__(
        self,
        model_name: str = "all-MiniLM-L6-v2",
        threshold: float = 0.85,
        key_fn: Callable[[dict], str] | None = None,
    ):
        self.threshold = threshold
        self._key_fn = key_fn
        self._model_name = model_name
        self._model: SentenceTransformer | None = None
        self._index: faiss.Index | None = None
        self._dim: int | None = None

    # ------------------------------------------------------------------ #
    # Internal helpers                                                     #
    # ------------------------------------------------------------------ #

    def _model_(self) -> SentenceTransformer:
        if self._model is None:
            self._model = SentenceTransformer(self._model_name)
        return self._model

    def _extract_text(self, sample: dict) -> str:
        if self._key_fn is not None:
            return self._key_fn(sample)
        return sample.get("input", "")

    def _encode(self, texts: list[str]) -> np.ndarray:
        embeddings = self._model_().encode(
            texts,
            convert_to_numpy=True,
            normalize_embeddings=True,  # unit vectors → inner product = cosine similarity
        )
        return embeddings.astype(np.float32)

    def _get_index(self, dim: int) -> faiss.Index:
        if self._index is None:
            self._dim = dim
            self._index = faiss.IndexFlatIP(dim)  # inner product on normalized = cosine
        return self._index

    # ------------------------------------------------------------------ #
    # Public API                                                           #
    # ------------------------------------------------------------------ #

    def is_duplicate(self, sample: dict) -> bool:
        text = self._extract_text(sample)
        embedding = self._encode([text])
        index = self._get_index(embedding.shape[1])
        if index.ntotal == 0:
            return False
        distances, _ = index.search(embedding, 1)
        return float(distances[0][0]) >= self.threshold

    def add(self, sample: dict) -> None:
        text = self._extract_text(sample)
        embedding = self._encode([text])
        self._get_index(embedding.shape[1]).add(embedding)

    def load_from_file(self, file_path: str) -> int:
        """Pre-populate the index from an existing JSONL file. Returns count loaded."""
        p = Path(file_path)
        if not p.exists():
            return 0

        texts: list[str] = []
        with open(p) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    sample = json.loads(line)
                    texts.append(self._extract_text(sample))
                except (json.JSONDecodeError, KeyError):
                    pass

        if not texts:
            return 0

        embeddings = self._encode(texts)
        self._get_index(embeddings.shape[1]).add(embeddings)
        return len(texts)
