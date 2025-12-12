from src.router.router import route_question
from src.sql.sql_agent import ask_sql_agent
from src.langchain_rag.tools.rag_tool import rag_tool


def main():
    print("Business RAG Analyst")
    print("Type 'exit' to quit.\n")

    while True:
        question = input(">> ").strip()

        if question.lower() in {"exit", "quit"}:
            print("Bye 👋")
            break

        route = route_question(question)
        print(f"[ROUTER] → {route.upper()}")

        if route == "sql":
            try:
                answer = ask_sql_agent(question)
                print("\n===== SQL AGENT ANSWER =====")
                print(answer)
            except Exception as e:
                print("SQL agent error:", e)

        else:
            result = rag_tool(question)
            print("\n===== RAG ANSWER =====")
            print(result["answer"])

            print("\n===== SOURCES =====")
            for s in result["sources"]:
                print(f"- {s['source']} (page {s['page']})")


if __name__ == "__main__":
    main()
