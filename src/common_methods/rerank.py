import json
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

client = OpenAI()

RERANK_PROMPT = """
You are a reranking module for a Retrieval-Augmented Generation (RAG) system.

Your job:
Given a user question and a text chunk, score how relevant the chunk is
to answering the question.

Rules:
- Score from 0 to 10 (integer).
- 0 = completely irrelevant
- 10 = directly answers the question
- Consider semantic meaning, not keyword overlap.
- DO NOT answer the question.
- Return ONLY a JSON dict: {"score": X, "reason": "..."}.
- The "reason" should be one sentence explaining the score.
"""


def rerank_chunk(question: str, chunk_text: str) -> dict:
    """
    Rerank a single chunk using OpenAI.
    Returns a dict:
    {
        "score": int 0-10,
        "reason": str
    }
    """

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        temperature=0.0,
        max_tokens=150,
        messages=[
            {"role": "system", "content": RERANK_PROMPT},
            {
                "role": "user",
                "content": json.dumps({
                    "question": question,
                    "chunk": chunk_text[:2000]  # safety limit
                })
            },
        ],
    )

    content = response.choices[0].message.content

    try:
        return json.loads(content)
    except:
       
        return {"score": 0, "reason": "Invalid output from model."}


def rerank_chunks(question: str, chunks: list) -> list:
    """
    Rerank a list of metadata-enriched chunks.
    Each item in `chunks` must contain:
        - "text"
        - "distance"
        - other metadata
    Returns a sorted list by LLM score.
    """

    ranked = []

    for ch in chunks:
        result = rerank_chunk(question, ch["text"])
        ranked.append({
            "chunk": ch,
            "score": result["score"],
            "reason": result["reason"],
        })

    
    ranked.sort(key=lambda x: x["score"], reverse=True)
    return ranked
