from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class PolicyChunk:
    text: str
    metadata: dict[str, Any]


@dataclass
class PolicyDocument:
    filename: str
    text: str
    policy_type: str = "unknown"
    file_hash: str = ""


@dataclass
class StructuredPolicy:
    filename: str
    policy_type: str
    premium_amount: str | None = None
    deductible: str | None = None
    renewal_date: str | None = None
    coverage_items: list[str] = field(default_factory=list)
    exclusions: list[str] = field(default_factory=list)
    claim_terms: list[str] = field(default_factory=list)
    labels: list[str] = field(default_factory=list)
    summary: str | None = None
