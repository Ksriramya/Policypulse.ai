from __future__ import annotations

from typing import Iterable
from policypulse.config import ModelRegistry


class EmbeddingService:
    def __init__(self, registry: ModelRegistry):
        self.registry = registry

    def encode(self, texts: list[str]) -> list[list[float]]:
        vectors = self.registry.embedding_model.encode(texts, normalize_embeddings=True)
        return [v.tolist() for v in vectors]
