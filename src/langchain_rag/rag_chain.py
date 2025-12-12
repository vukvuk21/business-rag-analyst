# rag_chain.py
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough, RunnableLambda

from src.common_methods.query_transform import transform_query
from src.common_methods.rerank import rerank_chunk
from src.common_methods.validate_answer import validate_answer

load_dotenv()

EMBED_MODEL = "text-embedding-3-large"
LLM_MODEL = "gpt-4o-mini"


def format_docs(docs):
    blocks = []
    for d in docs:
        src = d.metadata.get("source", "unknown")
        page = d.metadata.get("page", "?")
        blocks.append(f"[SOURCE: {src} | PAGE: {page}]\n{d.page_content}")
    return "\n\n---\n\n".join(blocks)


def get_rag_chain():
    embeddings = OpenAIEmbeddings(model=EMBED_MODEL)
    vs = FAISS.load_local(
        "data/langchain",
        embeddings,
        allow_dangerous_deserialization=True,
    )

    # ---------- MULTI-QUERY + RERANK ----------
    def retrieve_with_transform(question: str):
        queries = transform_query(question)

        base_retriever = vs.as_retriever(search_kwargs={"k": 20})
        all_docs = []
        seen = set()

        # union of results
        for q in queries:
            docs = base_retriever.get_relevant_documents(q)
            for d in docs:
                key = (d.metadata.get("source"), d.metadata.get("page"))
                if key not in seen:
                    seen.add(key)
                    all_docs.append(d)

        # rerank with LLM
        scored = []
        for d in all_docs:
            score = rerank_chunk(question, d.page_content)["score"]
            scored.append((score, d))

        scored.sort(key=lambda x: x[0], reverse=True)

        top_docs = [d for score, d in scored[:4]]
        return top_docs

    retriever = RunnableLambda(retrieve_with_transform)

    prompt = ChatPromptTemplate.from_messages([
        ("system",
         "You are a business analyst AI assistant. "
         "Use ONLY the provided context. "
         "If the answer is not in the context, say: "
         "\"I could not find the answer in the provided sources.\" "
         "Always cite sources using (SOURCE: ... | PAGE: ...)."),
        ("user",
         "Question:\n{question}\n\nContext:\n{context}\n\nAnswer:")
    ])

    llm = ChatOpenAI(model=LLM_MODEL, temperature=0.2, max_tokens=400)

    def attach_context(inputs):
            return {
                "answer": inputs["answer"],
                "context": inputs["context"],
            }

    chain = (
            {
                "question": RunnablePassthrough(),
                "context": retriever | format_docs,
            }
            | RunnableLambda(
                lambda x: {
                    "prompt": prompt.invoke(x),
                    "context": x["context"],
                }
            )
            | RunnableLambda(
                lambda x: {
                    "answer": llm.invoke(x["prompt"]),
                    "context": x["context"],
                }
            )
        )

    return chain
