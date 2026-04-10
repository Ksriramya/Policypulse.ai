from __future__ import annotations

import re
from policypulse.config import ModelRegistry


class QAExtractor:
    def __init__(self, registry: ModelRegistry):
        self.registry = registry

    def extract_answer(self, question: str, context: str) -> str | None:
        try:
            result = self.registry.qa_extractor(question=question, context=context)
            answer = (result.get("answer") or "").strip()
            if not answer:
                return None
            if answer.lower() in {"[cls]", "[sep]"}:
                return None
            return answer
        except Exception:
            return None

    def regex_extract(self, pattern: str, text: str) -> str | None:
        m = re.search(pattern, text, flags=re.IGNORECASE)
        if not m:
            return None
        return m.group(1).strip()
