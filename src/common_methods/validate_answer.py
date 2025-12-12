import json
import re
from typing import List, Dict, Tuple

from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()
client = OpenAI()

SENTENCE_VALIDATOR_SYSTEM_PROMPT = """
You are an answer validation module for a Retrieval-Augmented Generation (RAG) system.

Your task:
Given:
- the user's question,
- ONE sentence from the assistant's answer,
- and the textual context retrieved from documents,

decide whether that sentence is fully supported by the context.

Rules:
- "Supported" means the key factual claims in the sentence can be directly inferred from the context.
- If the context is unclear or only vaguely related, treat the sentence as NOT supported.
- Do NOT use any outside knowledge. Only the provided context.
- Do NOT rewrite the sentence.
- Do NOT answer the question yourself.

Output format:
Return ONLY a JSON object like:
{
  "supported": true or false,
  "reason": "short explanation"
}
"""


def _split_into_sentences(answer: str) -> List[str]:
    """
    Very simple sentence splitter.
    Not perfect, but good enough for business-style answers.
    """
    # Split on ., ?, ! followed by whitespace
    parts = re.split(r'(?<=[.!?])\s+', answer.strip())
    sentences = [p.strip() for p in parts if p.strip()]
    return sentences


def _validate_single_sentence(
    question: str,
    sentence: str,
    context: str,
) -> Dict:
    """
    Ask the LLM whether a single sentence is grounded in the context.
    Returns a dict: {"supported": bool, "reason": str}
    """
    user_payload = {
        "question": question,
        "sentence": sentence,
        "context": context[:6000],  # safety limit
    }

    resp = client.chat.completions.create(
        model="gpt-4o-mini",
        temperature=0.0,
        max_tokens=200,
        messages=[
            {"role": "system", "content": SENTENCE_VALIDATOR_SYSTEM_PROMPT},
            {"role": "user", "content": json.dumps(user_payload)},
        ],
    )

    content = resp.choices[0].message.content

    try:
        data = json.loads(content)
        supported = bool(data.get("supported", False))
        reason = str(data.get("reason", "")).strip()
        return {"supported": supported, "reason": reason}
    except Exception:
        
        return {
            "supported": False,
            "reason": "Validation model returned invalid JSON.",
        }


def validate_answer(
    question: str,
    answer: str,
    context: str,
) -> Tuple[str, Dict]:
    """
    Two-stage validation (Option C):

    1) Split the answer into sentences and validate each one against the context.
    2) If some sentences are unsupported, build a safer, partially grounded answer.

    Returns:
    - final_answer: str (possibly adjusted)
    - report: dict with details
      {
        "fully_grounded": bool,
        "sentences": [
           {
             "sentence": str,
             "supported": bool,
             "reason": str
           },
           ...
        ]
      }
    """
    sentences = _split_into_sentences(answer)
    if not sentences:
        
        return (
            "I could not find the answer in the provided sources.",
            {
                "fully_grounded": False,
                "sentences": [],
            },
        )

    results = []
    any_unsupported = False

    for s in sentences:
        v = _validate_single_sentence(question, s, context)
        supported = v["supported"]
        if not supported:
            any_unsupported = True

        results.append(
            {
                "sentence": s,
                "supported": supported,
                "reason": v["reason"],
            }
        )

    
    if not any_unsupported:
        return (
            answer,
            {
                "fully_grounded": True,
                "sentences": results,
            },
        )

    
    supported_sentences = [r["sentence"] for r in results if r["supported"]]

    if supported_sentences:
        
        adjusted = " ".join(supported_sentences)
        adjusted += (
            "\n\nNote: Some parts of the original answer were removed "
            "because they were not supported by the provided sources."
        )
    else:
        adjusted = "I could not find the answer in the provided sources."

    return (
        adjusted,
        {
            "fully_grounded": False,
            "sentences": results,
        },
    )


if __name__ == "__main__":
    
    q = "What are NVIDIA's main growth drivers?"
    dummy_context = "NVIDIA's growth is driven by data center GPUs and generative AI workloads."
    dummy_answer = "NVIDIA's growth is driven by data center GPUs and generative AI. Tesla is growing due to electric vehicle demand."

    final, report = validate_answer(q, dummy_answer, dummy_context)
    print("ORIGINAL:", dummy_answer)
    print("FINAL   :", final)
    print("REPORT  :", json.dumps(report, indent=2))
