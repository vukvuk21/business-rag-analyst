import json
from pathlib import Path
from openai import OpenAI
from dotenv import load_dotenv
load_dotenv()

CHUNKS_PATH = Path("data/processed/chunk_docs.json")
EMB_PATH = Path("data/processed/chunk_embeddings.json")

MODEL = "text-embedding-3-large"
BATCH_SIZE = 128

def load_chunks():
    with CHUNKS_PATH.open("r", encoding="utf-8") as f:
        return json.load(f)

def compute_embeddings(chunks):
    client = OpenAI()

    all_embeddings = []
    texts = [c["text"] for c in chunks]

    for i in range(0, len(texts), BATCH_SIZE):
        batch = texts[i:i+BATCH_SIZE]

        print(f"[Batch] {i} → {i+len(batch)}")

        response = client.embeddings.create(
            model=MODEL,
            input=batch
        )

        vectors = [item.embedding for item in response.data]
        all_embeddings.extend(vectors)

    return all_embeddings

def main():
    chunks = load_chunks()
    print(f"[+] Loaded {len(chunks)} chunks")

    embeddings = compute_embeddings(chunks)
    print(f"[✓] Created {len(embeddings)} embeddings")

    # Save embeddings
    data = []
    for chunk, vec in zip(chunks, embeddings):
        data.append({
            "id": chunk["id"],
            "source": chunk["source"],
            "page": chunk["page"],
            "metadata": chunk["metadata"],
            "embedding": vec
        })

    EMB_PATH.write_text(json.dumps(data, indent=2))

    print(f"[+] Saved embedding vectors to {EMB_PATH}")

if __name__ == "__main__":
    main()
