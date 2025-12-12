import json
from pathlib import Path

import faiss
import numpy as np
from openai import OpenAI
from dotenv import load_dotenv
from src.common_methods.rerank import rerank_chunks
from src.manual_rag.utils import load_chunks

from src.common_methods.query_transform import transform_query

load_dotenv()

FAISS_INDEX_PATH = Path("data/processed/faiss.index")
FAISS_MAPPING_PATH = Path("data/processed/faiss_mapping.json")

EMBED_MODEL = "text-embedding-3-large"



def load_index_and_mapping():
    index = faiss.read_index(str(FAISS_INDEX_PATH))

    with FAISS_MAPPING_PATH.open("r", encoding="utf-8") as f:
        mapping = json.load(f)

    return index, mapping



def embed_query(text: str) -> np.ndarray:
    client = OpenAI()

    resp = client.embeddings.create(
        model=EMBED_MODEL,
        input=text,
    )

    vec = np.array(resp.data[0].embedding, dtype="float32")
    return vec



def retrieve_chunks(query: str, k: int = 5):
    """
    Legacy retrieval (without query transformation).
    """
    index, mapping = load_index_and_mapping()
    q_vec = embed_query(query)

    distances, indices = index.search(np.array([q_vec]), k)

    results = []
    for rank, idx in enumerate(indices[0]):
        meta = mapping[idx].copy()
        meta["distance"] = float(distances[0][rank])
        meta["rank"] = rank + 1
        results.append(meta)

    return results



def retrieve_chunks_transformed(
    user_query: str,
    k_per_query: int = 5,
    pool_size: int = 20,   
    final_k: int = 4       
):
    """
    Step 1 → Query transformation
    Step 2 → Retrieve multiple chunks per transformed query (FAISS)
    Step 3 → Merge & deduplicate chunks
    Step 4 → Attach real chunk text
    Step 5 → Rerank using LLM
    Step 6 → Return top reranked chunks
    """

    index, mapping = load_index_and_mapping()

    #Transform user query into multiple search queries
    transformed_queries = transform_query(user_query)
    print(f"[*] Query transform produced {len(transformed_queries)} queries:")
    for tq in transformed_queries:
        print("   →", tq)

    candidate_chunks = {}

    #FAISS retrieval for each transformed query
    for tq in transformed_queries:
        q_vec = embed_query(tq)

        distances, indices = index.search(
            np.array([q_vec]).astype("float32"),
            k_per_query
        )

        for pos, idx in enumerate(indices[0]):
            meta = mapping[idx].copy()
            cid = meta["id"]
            dist = float(distances[0][pos])

            if cid not in candidate_chunks or dist < candidate_chunks[cid]["distance"]:
                meta["distance"] = dist
                candidate_chunks[cid] = meta


    initial = list(candidate_chunks.values())
    initial.sort(key=lambda x: x["distance"])
    initial = initial[:pool_size]

 
    all_chunks = load_chunks() 

    for c in initial:
        cid = c["id"]
        text = next((t["text"] for t in all_chunks if t["id"] == cid), "")
        c["text"] = text


    print(f"[*] Reranking {len(initial)} candidate chunks using OpenAI...")
    reranked = rerank_chunks(user_query, initial)

 
    top = reranked[:final_k]

    # unwrap the chunk metadata
    final = []
    for r in top:
        chunk = r["chunk"]
        chunk["rerank_score"] = r["score"]
        chunk["rerank_reason"] = r["reason"]
        final.append(chunk)

    return final




# Manual test

if __name__ == "__main__":
    query = "Compare NVIDIA’s and Tesla’s growth drivers."
    hits = retrieve_chunks_transformed(query, k_per_query=3, max_results=5)


    print(f"Query: {query}")

    for r in hits:
        print("\n---")
        print(f"Source:   {r['source']}")
        print(f"Page:     {r['page']}")
        print(f"Distance: {r['distance']:.4f}")
