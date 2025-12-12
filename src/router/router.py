import re
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()
client = OpenAI()

STRUCTURED_PATTERNS = [
    r"\bhow many\b",
    r"\bcount\b",
    r"\blist\b",
    r"\bshow\b",
    r"\bcompare\b",
    r"\bdifference\b",
    r"\baverage\b",
    r"\bavg\b",
    r"\bsum\b",
    r"\btotal\b",
    r"\bgrowth\b",
    r"\bchange\b",
    r"\bincrease\b",
    r"\bdecrease\b",
    r"\bbetween\b",
]

YEAR_OR_NUMBER = re.compile(r"\b(19\d{2}|20\d{2}|\d+%?)\b")


def has_structured_intent(question: str) -> bool:
    q = question.lower()
    keyword_hit = any(re.search(p, q) for p in STRUCTURED_PATTERNS)
    numeric_hit = bool(YEAR_OR_NUMBER.search(q))
    return keyword_hit or numeric_hit


ROUTER_PROMPT = """
You are a routing classifier in a production analytics system.

Your task:
Decide which source should answer the user's question.

Sources:
- sql: structured database queries (SELECT, filtering, aggregation, comparison)
- rag: answers grounded in unstructured documents (PDFs, reports, text)

Choose sql if the answer can be produced by a SELECT query over structured tables,
even if the question sounds analytical (e.g., "compare", "analyze").
Choose rag if the answer requires narrative explanation or knowledge from documents.

Rules:
- Output ONLY one word: sql or rag
- Do NOT explain
- Do NOT answer the question

User question:
{question}
"""


def llm_route(question: str) -> str:
    resp = client.chat.completions.create(
        model="gpt-4o-mini",
        temperature=0,
        max_tokens=5,
        messages=[
            {"role": "system", "content": "You are a routing classifier."},
            {"role": "user", "content": ROUTER_PROMPT.format(question=question)}
        ],
    )

    decision = resp.choices[0].message.content.strip().lower()
    return decision if decision in {"sql", "rag"} else "rag"


def route_question(question: str) -> str:
    if has_structured_intent(question):
        return "sql"
    return llm_route(question)
