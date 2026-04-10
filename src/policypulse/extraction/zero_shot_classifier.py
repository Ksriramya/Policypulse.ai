from __future__ import annotations

from policypulse.config import ModelRegistry


class ClauseClassifier:
    def __init__(self, registry: ModelRegistry):
        self.registry = registry
        self.labels = [
            "coverage",
            "exclusion",
            "premium",
            "deductible",
            "claim procedure",
            "renewal",
            "risk alert",
        ]

    def classify(self, text: str, top_k: int = 2) -> list[str]:
        try:
            result = self.registry.zero_shot(text, self.labels, multi_label=True)
            ranked = sorted(zip(result["labels"], result["scores"]), key=lambda x: x[1], reverse=True)
            return [label for label, score in ranked[:top_k] if score >= 0.2]
        except Exception:
            low = text.lower()
            labels = []
            if "exclude" in low or "not covered" in low:
                labels.append("exclusion")
            if "premium" in low:
                labels.append("premium")
            if "deductible" in low:
                labels.append("deductible")
            if "claim" in low:
                labels.append("claim procedure")
            if "renew" in low or "renewal" in low:
                labels.append("renewal")
            if "cover" in low:
                labels.append("coverage")
            return labels[:top_k]
