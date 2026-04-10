from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from policypulse.ingestion import PolicyIngestor
from policypulse.utils import detect_policy_type


def test_detect_policy_type():
    assert detect_policy_type("This health policy covers hospital care") == "health"
    assert detect_policy_type("This vehicle policy covers collision damage") == "vehicle"


def test_chunk_document():
    ingestor = PolicyIngestor(max_chunk_chars=200, overlap=20)
    doc = ingestor.load_document(ROOT / "data" / "sample_policies" / "sample_health_policy.md")
    chunks = ingestor.chunk_document(doc)
    assert len(chunks) >= 2
