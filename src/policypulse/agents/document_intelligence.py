from __future__ import annotations

import re
from collections import defaultdict

from policypulse.config import ModelRegistry
from policypulse.extraction.qa_extractor import QAExtractor
from policypulse.extraction.zero_shot_classifier import ClauseClassifier
from policypulse.models import StructuredPolicy


class DocumentIntelligenceAgent:
    def __init__(self, registry: ModelRegistry):
        self.registry = registry
        self.extractor = QAExtractor(registry)
        self.classifier = ClauseClassifier(registry)

    def _find_list_items(self, text: str, keyword: str) -> list[str]:
        items = []
        for line in text.splitlines():
            low = line.lower()
            if keyword in low or line.strip().startswith("-"):
                cleaned = line.strip(" -•\t")
                if cleaned:
                    items.append(cleaned)
        # preserve order, remove duplicates
        seen = set()
        out = []
        for item in items:
            if item not in seen:
                seen.add(item)
                out.append(item)
        return out[:8]

    def analyze(self, filename: str, policy_type: str, text: str) -> StructuredPolicy:
        premium = self.extractor.extract_answer("What is the premium amount?", text) or                   self.extractor.regex_extract(r"premium\s*[:\-]?\s*([^\n]+)", text)
        deductible = self.extractor.extract_answer("What is the deductible?", text) or                      self.extractor.regex_extract(r"deductible\s*[:\-]?\s*([^\n]+)", text)
        renewal = self.extractor.extract_answer("What is the renewal date?", text) or                   self.extractor.regex_extract(r"(renewal date\s*[:\-]?\s*[^\n]+)", text)

        coverage = self._find_list_items(text, "cover")
        exclusions = self._find_list_items(text, "exclude")
        claims = self._find_list_items(text, "claim")

        labels = []
        for paragraph in text.split("\n\n")[:10]:
            labels.extend(self.classifier.classify(paragraph, top_k=2))
        labels = list(dict.fromkeys(labels))

        summary = (
            f"This is a {policy_type} insurance policy. "
            f"Premium: {premium or 'not clearly found'}. "
            f"Deductible: {deductible or 'not clearly found'}. "
            f"Renewal: {renewal or 'not clearly found'}."
        )

        return StructuredPolicy(
            filename=filename,
            policy_type=policy_type,
            premium_amount=premium,
            deductible=deductible,
            renewal_date=renewal,
            coverage_items=coverage,
            exclusions=exclusions,
            claim_terms=claims,
            labels=labels,
            summary=summary,
        )
