from __future__ import annotations

from policypulse.config import ModelRegistry
from policypulse.models import StructuredPolicy


class RecommendationAgent:
    def __init__(self, registry: ModelRegistry):
        self.registry = registry

    def recommend(self, policy: StructuredPolicy) -> str:
        prompt = f"""
You are generating insurance recommendations.
Given this extracted policy summary, provide:
- 3 practical recommendations
- 2 questions the user should ask their insurer
- 1 possible coverage gap to review

Policy type: {policy.policy_type}
Premium: {policy.premium_amount}
Deductible: {policy.deductible}
Renewal date: {policy.renewal_date}
Coverage items: {policy.coverage_items}
Exclusions: {policy.exclusions}
Labels: {policy.labels}
"""
        response = self.registry.llm.invoke(prompt)
        return response.content if hasattr(response, "content") else str(response)
