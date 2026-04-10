from __future__ import annotations

from policypulse.config import ModelRegistry


class RerankerService:
    def __init__(self, registry: ModelRegistry):
        self.registry = registry

    def rerank(self, query: str, chunks: list[dict], top_n: int = 3) -> list[dict]:
        if not chunks:
            return []
        pairs = [[query, c["text"]] for c in chunks]
        scores = self.registry.reranker.predict(pairs)
        merged = []
        for chunk, score in zip(chunks, scores):
            chunk = dict(chunk)
            chunk["rerank_score"] = float(score)
            merged.append(chunk)
        merged.sort(key=lambda x: x["rerank_score"], reverse=True)
        return merged[:top_n]
