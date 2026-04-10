from __future__ import annotations

from policypulse.config import ModelRegistry, Settings
from policypulse.retrieval.reranker import RerankerService
from policypulse.retrieval.vector_store import VectorStoreService


SYSTEM_PROMPT = '''
You are PolicyPulse.AI, a grounded insurance assistant.
Answer only from the retrieved policy context.
Do not invent coverage or exclusions.
If the answer is not supported by context, clearly say that.
Always mention the source file name.
'''


class RAGQAAgent:
    def __init__(self, settings: Settings | None = None, registry: ModelRegistry | None = None, vector_store: VectorStoreService | None = None):
        self.settings = settings or Settings()
        self.registry = registry or ModelRegistry(self.settings)
        self.vector_store = vector_store or VectorStoreService(self.settings, self.registry)
        self.reranker = RerankerService(self.registry)

    def answer(self, question: str) -> dict:
        retrieved = self.vector_store.retrieve(question, self.settings.retrieval_k)
        reranked = self.reranker.rerank(question, retrieved, top_n=3)

        if not reranked:
            return {
                "answer": "I could not find relevant policy context to answer that reliably.",
                "sources": [],
                "chunks": [],
            }

        context = "\n\n".join(
            f"[SOURCE: {c['metadata'].get('source', 'unknown')}]\n{c['text']}"
            for c in reranked
        )

        prompt = f"""{SYSTEM_PROMPT}

Question:
{question}

Retrieved context:
{context}

Respond in plain English with a short answer, followed by a bullet list of direct evidence.
"""

        response = self.registry.llm.invoke(prompt)
        return {
            "answer": response.content if hasattr(response, "content") else str(response),
            "sources": [c["metadata"].get("source", "unknown") for c in reranked],
            "chunks": reranked,
        }
