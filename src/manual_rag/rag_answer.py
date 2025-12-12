import json
from pathlib import Path
from openai import OpenAI
from dotenv import load_dotenv
from src.common_methods.validate_answer import validate_answer  


load_dotenv()

from src.manual_rag.retrieve import retrieve_chunks_transformed

CHUNK_PATH = Path("data/processed/chunk_docs.json")



def load_chunks():
    with CHUNK_PATH.open("r", encoding="utf-8") as f:
        return json.load(f)



def build_context(top_hits, all_chunks):
    context_blocks = []

    for h in top_hits:
        cid = h["id"]

        
        chunk = next((c for c in all_chunks if c["id"] == cid), None)
        if not chunk:
            continue

        block = (
            f"[SOURCE: {chunk['source']} | PAGE: {chunk['page']}]\n"
            f"{chunk['text']}"
        )
        context_blocks.append(block)

    
    return "\n\n---\n\n".join(context_blocks)



def ask_rag(user_query: str, k: int = 4):
    """
    Full RAG:
    1. Query transformation + retrieval + reranking
    2. Build context
    3. Generate answer from LLM
    4. Validate answer against context (two-stage)
    """

    print(f"[*] Step 1: Retrieving chunks using transformed queries + reranking...")
    hits = retrieve_chunks_transformed(
        user_query,
        k_per_query=8,   
        pool_size=25,    
        final_k=k,       
    )

    print("[*] Step 2: Loading all chunks...")
    all_chunks = load_chunks()

    print("[*] Step 3: Building LLM context...")
    context = build_context(hits, all_chunks)

    prompt = f"""
You are a business analyst AI assistant.

Use ONLY the context below to answer the question.
If the answer is not found in the context, reply:
"I could not find the answer in the provided sources."

User question:
{user_query}

Context:
{context}

Provide a concise answer. Cite sources by page number.
"""

    print("[*] Step 4: Querying the LLM for a draft answer...")

    client = OpenAI()

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": "You are a helpful business analyst."},
            {"role": "user", "content": prompt},
        ],
        temperature=0.2,
        max_tokens=400,
    )

    draft_answer = response.choices[0].message.content

    print("[*] Step 5: Validating the answer against the retrieved context...")
    final_answer, report = validate_answer(user_query, draft_answer, context)

    print("\n===== VALIDATION REPORT =====")
    print(f"Fully grounded: {report['fully_grounded']}")
    for s in report["sentences"]:
        status = "OK" if s["supported"] else "NOT SUPPORTED"
        print(f"- [{status}] {s['sentence']}")
       

    return final_answer, hits



if __name__ == "__main__":
    question = "What industries does NVIDIA believe will benefit most from AI?"
    answer, hits = ask_rag(question)

    print("\n===== FINAL RAG ANSWER =====\n")
    print(answer)

    print("\n===== SOURCES USED =====")
    for h in hits:
        print(f"- {h['source']} (page {h['page']})")
