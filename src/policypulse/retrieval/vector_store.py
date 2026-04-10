from __future__ import annotations

from pathlib import Path
import chromadb
from langchain_chroma import Chroma
from langchain_core.documents import Document

from policypulse.config import ModelRegistry, Settings
from policypulse.ingestion import PolicyIngestor
from policypulse.models import PolicyDocument


class VectorStoreService:
    def __init__(self, settings: Settings | None = None, registry: ModelRegistry | None = None):
        self.settings = settings or Settings()
        self.registry = registry or ModelRegistry(self.settings)
        self.ingestor = PolicyIngestor(self.settings.max_chunk_chars, self.settings.chunk_overlap)
        self.settings.vector_db_dir.mkdir(parents=True, exist_ok=True)
        self.client = chromadb.PersistentClient(path=str(self.settings.vector_db_dir))
        self.store = Chroma(
            client=self.client,
            collection_name=self.settings.collection_name,
            embedding_function=self.registry.embedding_model,
            persist_directory=str(self.settings.vector_db_dir),
        )

    def has_document(self, file_hash: str) -> bool:
        collection = self.client.get_or_create_collection(self.settings.collection_name)
        data = collection.get(where={"file_hash": file_hash}, include=["metadatas"])
        return bool(data and data.get("ids"))

    def ingest_path(self, path: str | Path) -> dict:
        doc = self.ingestor.load_document(path)
        if self.has_document(doc.file_hash):
            return {"filename": doc.filename, "duplicate": True, "chunks_added": 0, "message": "Duplicate skipped"}
        chunks = self.ingestor.chunk_document(doc)
        docs = [Document(page_content=c.text, metadata=c.metadata) for c in chunks]
        if docs:
            self.store.add_documents(docs)
        return {
            "filename": doc.filename,
            "duplicate": False,
            "chunks_added": len(docs),
            "policy_type": doc.policy_type,
            "message": f"Added {len(docs)} chunks",
        }

    def ingest_directory(self, directory: str | Path) -> list[dict]:
        out = []
        for p in sorted(Path(directory).glob("*")):
            if p.suffix.lower() not in {".md", ".txt", ".pdf"}:
                continue
            out.append(self.ingest_path(p))
        return out

    def list_documents(self) -> list[str]:
        collection = self.client.get_or_create_collection(self.settings.collection_name)
        data = collection.get(include=["metadatas"])
        return sorted({m.get("source", "unknown") for m in data.get("metadatas", []) if m})

    def get_document_chunks(self, filename: str) -> list[dict]:
        collection = self.client.get_or_create_collection(self.settings.collection_name)
        data = collection.get(where={"source": filename}, include=["documents", "metadatas"])
        return [{"text": t, "metadata": m or {}} for t, m in zip(data.get("documents", []), data.get("metadatas", []))]

    def retrieve(self, question: str, k: int | None = None) -> list[dict]:
        k = k or self.settings.retrieval_k
        results = self.store.similarity_search_with_score(question, k=k)
        out = []
        for doc, score in results:
            out.append({"text": doc.page_content, "metadata": doc.metadata, "vector_score": float(score)})
        return out
