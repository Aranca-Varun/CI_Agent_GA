from typing import Iterable

import numpy as np


class SentenceTransformerEmbedder:
    """Lazy local sentence-transformer embedding provider."""

    def __init__(self, model_name: str, dimensions: int, normalize: bool = True):
        self.model_name = model_name
        self.dimensions = dimensions
        self.normalize = normalize
        self._model = None

    def _get_model(self):
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as exc:
                raise RuntimeError(
                    "sentence-transformers is not installed. Install project dependencies first."
                ) from exc
            self._model = SentenceTransformer(self.model_name)
        return self._model

    def encode(self, texts: str | Iterable[str]) -> np.ndarray:
        values = [texts] if isinstance(texts, str) else list(texts)
        vectors = np.asarray(
            self._get_model().encode(values, normalize_embeddings=self.normalize),
            dtype=np.float32,
        )
        if vectors.ndim == 1:
            vectors = vectors.reshape(1, -1)
        if vectors.shape[1] != self.dimensions:
            raise ValueError(
                f"Embedding dimension mismatch: got {vectors.shape[1]}, expected {self.dimensions}"
            )
        return vectors

    def encode_one(self, text: str) -> np.ndarray:
        return self.encode(text)[0]

