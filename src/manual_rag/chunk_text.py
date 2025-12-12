import json
from pathlib import Path
import re
import tiktoken


BASE_DIR = Path(__file__).resolve().parents[2]
PROCESSED_DIR = BASE_DIR / "data" / "processed"
PAGE_DOCS_PATH = PROCESSED_DIR / "page_docs.json"
CHUNKS_PATH = PROCESSED_DIR / "chunks.json"

TARGET_CHUNK_SIZE = 350         
TARGET_OVERLAP = 50             
EMBEDDING_MODEL = "text-embedding-3-large"
enc = tiktoken.encoding_for_model("gpt-4o-mini")  



def count_tokens(text: str) -> int:
    return len(enc.encode(text))



def split_into_sentences(text: str):
    text = text.replace("\n", " ")

    sentences = re.split(r'(?<=[.!?])\s+', text)
    sentences = [s.strip() for s in sentences if s.strip()]

    return sentences



def chunk_sentences(sentences):
    chunks = []
    current_chunk = []
    current_tokens = 0

    for sentence in sentences:
        sentence_tokens = count_tokens(sentence)

        
        if current_tokens + sentence_tokens > TARGET_CHUNK_SIZE:
            if current_chunk:
                chunks.append(" ".join(current_chunk))

            
            current_chunk = current_chunk[-TARGET_OVERLAP:] if TARGET_OVERLAP > 0 else []
            current_tokens = count_tokens(" ".join(current_chunk))

        
        current_chunk.append(sentence)
        current_tokens += sentence_tokens

    
    if current_chunk:
        chunks.append(" ".join(current_chunk))

    return chunks



def build_chunks():
    print("\n[*] Loading page documents...")
    page_docs = json.loads(PAGE_DOCS_PATH.read_text(encoding="utf-8"))

    all_chunks = []
    chunk_id = 0

    print("[*] Creating token-based chunks...")

    for doc in page_docs:
        sentences = split_into_sentences(doc["text"])
        chunks = chunk_sentences(sentences)

        for c in chunks:
            all_chunks.append({
                "id": f"chunk_{chunk_id}",
                "source": doc["source"],
                "page": doc["page"],
                "text": c,
                "metadata": doc["metadata"]
            })
            chunk_id += 1

    print(f"[*] Total chunks created: {len(all_chunks)}")

    
    CHUNKS_PATH.write_text(
        json.dumps(all_chunks, indent=2, ensure_ascii=False),
        encoding="utf-8"
    )

    print(f"[*] Saved to {CHUNKS_PATH}")


if __name__ == "__main__":
    build_chunks()
