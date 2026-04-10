from __future__ import annotations

import hashlib
import re
from pathlib import Path
from pypdf import PdfReader


def read_text_file(path: str | Path) -> str:
    path = Path(path)
    if path.suffix.lower() == ".pdf":
        reader = PdfReader(str(path))
        return "\n\n".join((page.extract_text() or "") for page in reader.pages)
    return path.read_text(encoding="utf-8", errors="ignore")


def file_hash_from_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def normalize_whitespace(text: str) -> str:
    text = text.replace("\r", "\n")
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"[ \t]{2,}", " ", text)
    return text.strip()


def detect_policy_type(text: str) -> str:
    low = text.lower()
    if any(k in low for k in ["vehicle", "collision", "liability", "roadside", "auto", "car"]):
        return "vehicle"
    if any(k in low for k in ["hospital", "health", "copay", "prescription", "medical"]):
        return "health"
    return "unknown"
