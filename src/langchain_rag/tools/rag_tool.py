from typing import Dict, Any, List
from langchain.tools import tool   # 🔹 NEW

from src.langchain_rag.rag_chain import get_rag_chain
from src.common_methods.validate_answer import validate_answer


# Initialize chain once (important for performance)
_rag_chain = get_rag_chain()


def _extract_sources(context: str) -> List[Dict[str, Any]]:
    """
    Parse sources from formatted context.
    This assumes context blocks look like:
    [SOURCE: file.pdf | PAGE: 12]
    """
    sources = []
    for block in context.split("---"):
        block = block.strip()
        if block.startswith("[SOURCE:"):
            try:
                header = block.split("\n")[0]
                parts = header.replace("[", "").replace("]", "")
                src_part, page_part = parts.split("|")
                source = src_part.replace("SOURCE:", "").strip()
                page = page_part.replace("PAGE:", "").strip()
                sources.append({"source": source, "page": page})
            except Exception:
                continue
    return sources


@tool("rag_tool")   # 🔹 NEW (THIS IS THE IMPORTANT PART)
def rag_tool(question: str) -> Dict[str, Any]:
    """
    Use this tool for questions that require information
    from business documents (PDFs, reports, strategy texts).

    Input:
        question (str)

    Output:
        {
          "answer": str,
          "sources": [{source, page}],
          "grounded": bool
        }
    """
    out = _rag_chain.invoke(question)

    draft_answer = out["answer"].content
    context = out["context"]

    final_answer, report = validate_answer(
        question=question,
        answer=draft_answer,
        context=context,
    )

    sources = _extract_sources(context)
    grounded = report.get("fully_grounded", False)

    return {
        "answer": final_answer,
        "sources": sources,
        "grounded": grounded,
    }
