from __future__ import annotations

from policypulse.config import ModelRegistry
from policypulse.models import StructuredPolicy


class RiskGuidanceAgent:
    def __init__(self, registry: ModelRegistry):
        self.registry = registry

    def guide(self, policy: StructuredPolicy) -> str:
        prompt = f"""
You are a risk-aware insurance guidance assistant.
Based on the extracted policy information below, provide:
- a short risk summary
- key uncovered or weakly covered scenarios
- 3 caution points
- 2 proactive next steps

Policy type: {policy.policy_type}
Coverage items: {policy.coverage_items}
Exclusions: {policy.exclusions}
Claim terms: {policy.claim_terms}
Deductible: {policy.deductible}
Renewal date: {policy.renewal_date}
"""
        response = self.registry.llm.invoke(prompt)
        return response.content if hasattr(response, "content") else str(response)
