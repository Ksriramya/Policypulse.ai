from __future__ import annotations

from pathlib import Path
from typing import Iterable

from policypulse.models import PolicyChunk, PolicyDocument
from policypulse.utils import detect_policy_type, file_hash_from_text, normalize_whitespace, read_text_file


class PolicyIngestor:
    def __init__(self, max_chunk_chars: int = 900, overlap: int = 120):
        self.max_chunk_chars = max_chunk_chars
        self.overlap = overlap

    def load_document(self, path: str | Path) -> PolicyDocument:
        raw = read_text_file(path)
        text = normalize_whitespace(raw)
        return PolicyDocument(
            filename=Path(path).name,
            text=text,
            policy_type=detect_policy_type(text),
            file_hash=file_hash_from_text(text),
        )

    def chunk_document(self, doc: PolicyDocument) -> list[PolicyChunk]:
        sections = [s.strip() for s in doc.text.split("\n\n") if s.strip()]
        chunks: list[PolicyChunk] = []
        current = ""

        for section in sections:
            if len(current) + len(section) + 2 <= self.max_chunk_chars:
                current = f"{current}\n\n{section}".strip()
            else:
                if current:
                    chunks.append(
                        PolicyChunk(
                            text=current,
                            metadata={
                                "source": doc.filename,
                                "policy_type": doc.policy_type,
                                "file_hash": doc.file_hash,
                            },
                        )
                    )
                tail = current[-self.overlap:] if current else ""
                current = f"{tail}\n\n{section}".strip()

        if current:
            chunks.append(
                PolicyChunk(
                    text=current,
                    metadata={
                        "source": doc.filename,
                        "policy_type": doc.policy_type,
                        "file_hash": doc.file_hash,
                    },
                )
            )
        return chunks
