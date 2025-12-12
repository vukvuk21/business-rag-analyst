import json
from pathlib import Path

CHUNK_PATH = Path("data/processed/chunk_docs.json")

def load_chunks():
    """Load all text chunks from disk."""
    with CHUNK_PATH.open("r", encoding="utf-8") as f:
        return json.load(f)
