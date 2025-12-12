import json
import numpy as np
from pathlib import Path
import faiss


EMB_PATH = Path("data/processed/chunk_embeddings.json")
FAISS_INDEX_PATH = Path("data/processed/faiss.index")
FAISS_MAPPING_PATH = Path("data/processed/faiss_mapping.json")


def load_embeddings():
    """
    Load all chunk embeddings and keep their metadata.
    """
    print("[*] Loading embeddings...")

    with EMB_PATH.open("r", encoding="utf-8") as f:
        data = json.load(f)

    
    embeddings = np.array([d["embedding"] for d in data]).astype("float32")

   
    metadata = [
        {
            "id": d["id"],
            "source": d["source"],
            "page": d["page"],
            "metadata": d["metadata"]
        }
        for d in data
    ]

    print(f"[✓] Loaded {len(embeddings)} embeddings")
    return embeddings, metadata


def build_faiss(embeddings):
    """
    Build a simple L2 FAISS index.
    Good enough for local RAG workloads.
    """
    dim = embeddings.shape[1]
    print(f"[+] Embedding dimension: {dim}")

  
    index = faiss.IndexFlatL2(dim)

   
    index.add(embeddings)

    print(f"[✓] Added {embeddings.shape[0]} vectors to FAISS index")
    return index


def save_index(index, metadata):
    """
    Save FAISS binary index + metadata mapping.
    """
    faiss.write_index(index, str(FAISS_INDEX_PATH))
    print(f"[+] Saved FAISS index → {FAISS_INDEX_PATH}")

    with FAISS_MAPPING_PATH.open("w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)

    print(f"[+] Saved mapping → {FAISS_MAPPING_PATH}")


def test_search(index, metadata, query_vector, k=3):
   
    distances, indices = index.search(
        np.array([query_vector]).astype("float32"), 
        k
    )

    print("\n===== TEST SEARCH =====")
    for pos, idx in enumerate(indices[0]):
        m = metadata[idx]
        print(f"\nResult #{pos + 1}")
        print(f"ID:      {m['id']}")
        print(f"Source:  {m['source']}")
        print(f"Page:    {m['page']}")
        print(f"Distance: {distances[0][pos]:.4f}")


def main():
    embeddings, metadata = load_embeddings()

    index = build_faiss(embeddings)

    save_index(index, metadata)

    # Use the first embedding as a test query
    test_search(index, metadata, embeddings[0])

    


if __name__ == "__main__":
    main()
