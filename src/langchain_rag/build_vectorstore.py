import json
from pathlib import Path
from dotenv import load_dotenv

from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document

load_dotenv()

CHUNKS_PATH = Path("data/processed/chunk_docs.json")
OUT_DIR = Path("data/langchain")
OUT_DIR.mkdir(parents=True, exist_ok=True)

EMBED_MODEL = "text-embedding-3-large"


def main():
    print("[*] Loading chunks...")
    chunks = json.loads(CHUNKS_PATH.read_text(encoding="utf-8"))
    print(f"[✓] Loaded {len(chunks)} chunks")

    print("[*] Converting to LangChain Documents...")
    docs = []
    for c in chunks:
        docs.append(
            Document(
                page_content=c["text"],
                metadata={
                    "id": c["id"],
                    "source": c["source"],
                    "page": c["page"],
                    **(c.get("metadata") or {}),
                },
            )
        )

    print("[*] Creating embeddings + FAISS vectorstore (LangChain)...")
    embeddings = OpenAIEmbeddings(model=EMBED_MODEL)

    # This will embed all docs and build a FAISS index internally
    vs = FAISS.from_documents(docs, embeddings)

    print("[*] Saving LangChain FAISS store...")
    vs.save_local(str(OUT_DIR))
    print(f"[✓] Saved to {OUT_DIR}")


if __name__ == "__main__":
    main()
