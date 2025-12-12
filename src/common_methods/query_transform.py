import json
from openai import OpenAI
from dotenv import load_dotenv
load_dotenv()

SYSTEM_PROMPT = """
You are a query transformation module for a RAG system over business reports
(annual reports, 10-Ks, consulting PDFs).

Given a single user question, you will produce 1–3 focused search queries
that will be sent to a vector database.

Rules:
- Always answer in English.
- Return ONLY a JSON list of strings, nothing else.
- Queries should be short and keyword-dense (no fluff).
- If the question asks about multiple entities (e.g. NVIDIA and Tesla),
  create a separate query for each entity.
- If the question is already narrow and clear, you may return just one query.
"""


def transform_query(user_query: str) -> list[str]:
    """
    Use the LLM to turn a messy user question into 1–3 focused search queries.
    If anything goes wrong, fall back to the original question.
    """
    client = OpenAI()

    resp = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_query},
        ],
        temperature=0.1,
        max_tokens=200,
    )

    content = resp.choices[0].message.content

    try:
        queries = json.loads(content)
        if not isinstance(queries, list) or not queries:
            return [user_query]
        
        queries = [str(q) for q in queries]
        return queries
    except Exception:
        
        return [user_query]


if __name__ == "__main__":
    q = "Compare NVIDIA’s and Tesla’s growth drivers."
    qs = transform_query(q)
    print("Original:", q)
    print("Transformed queries:")
    for i, qq in enumerate(qs, 1):
        print(f"{i}. {qq}")
