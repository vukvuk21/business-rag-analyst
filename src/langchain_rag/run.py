from src.langchain_rag.rag_chain import get_rag_chain
from src.common_methods.validate_answer import validate_answer

chain = get_rag_chain()

question = "What industries does NVIDIA believe will benefit most from AI?"

out = chain.invoke(question)

answer = out["answer"].content
context = out["context"]

final_answer, report = validate_answer(
    question=question,
    answer=answer,
    context=context
)

print("\nFINAL ANSWER:\n", final_answer)
print("\nVALIDATION REPORT:\n", report)
