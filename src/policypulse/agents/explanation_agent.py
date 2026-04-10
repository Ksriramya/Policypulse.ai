from __future__ import annotations

from policypulse.config import ModelRegistry


class ExplanationAgent:
    def __init__(self, registry: ModelRegistry):
        self.registry = registry

    def explain(self, clause_text: str) -> str:
        prompt = f"""
You are an insurance explainer.
Rewrite the following policy clause in very simple language.
Then add:
1. What this means for the user
2. When it matters
3. One caution to remember

Clause:
{clause_text}
"""
        response = self.registry.llm.invoke(prompt)
        return response.content if hasattr(response, "content") else str(response)
