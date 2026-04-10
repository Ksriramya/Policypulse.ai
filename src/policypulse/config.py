from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer, CrossEncoder
from transformers import pipeline
from langchain_groq import ChatGroq

load_dotenv()


@dataclass
class Settings:
    llm_provider: str = os.getenv("LLM_PROVIDER", "groq")
    groq_api_key: str = os.getenv("GROQ_API_KEY", "")
    groq_model: str = os.getenv("GROQ_MODEL", "llama-3.1-8b-instant")
    embedding_model: str = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    reranker_model: str = os.getenv("RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L6-v2")
    qa_extractor_model: str = os.getenv("QA_EXTRACTOR_MODEL", "deepset/roberta-base-squad2")
    zero_shot_model: str = os.getenv("ZERO_SHOT_MODEL", "facebook/bart-large-mnli")
    vector_db_dir: Path = Path(os.getenv("VECTOR_DB_DIR", "data/vector_store"))
    collection_name: str = os.getenv("COLLECTION_NAME", "policypulse_policies")
    retrieval_k: int = int(os.getenv("RETRIEVAL_K", "4"))
    max_chunk_chars: int = int(os.getenv("MAX_CHUNK_CHARS", "900"))
    chunk_overlap: int = int(os.getenv("CHUNK_OVERLAP", "120"))


class ModelRegistry:
    def __init__(self, settings: Settings | None = None):
        self.settings = settings or Settings()
        self._embedding_model = None
        self._reranker = None
        self._qa_extractor = None
        self._zero_shot = None
        self._llm = None

    @property
    def embedding_model(self) -> SentenceTransformer:
        if self._embedding_model is None:
            self._embedding_model = SentenceTransformer(self.settings.embedding_model)
        return self._embedding_model

    @property
    def reranker(self) -> CrossEncoder:
        if self._reranker is None:
            self._reranker = CrossEncoder(self.settings.reranker_model)
        return self._reranker

    @property
    def qa_extractor(self):
        if self._qa_extractor is None:
            self._qa_extractor = pipeline(
                "question-answering",
                model=self.settings.qa_extractor_model,
                tokenizer=self.settings.qa_extractor_model,
            )
        return self._qa_extractor

    @property
    def zero_shot(self):
        if self._zero_shot is None:
            self._zero_shot = pipeline(
                "zero-shot-classification",
                model=self.settings.zero_shot_model,
                tokenizer=self.settings.zero_shot_model,
            )
        return self._zero_shot

    @property
    def llm(self):
        if self._llm is None:
            if self.settings.llm_provider != "groq":
                raise ValueError("This upgraded starter currently supports Groq as the generative provider.")
            self._llm = ChatGroq(
                api_key=self.settings.groq_api_key,
                model=self.settings.groq_model,
                temperature=0.2,
            )
        return self._llm
