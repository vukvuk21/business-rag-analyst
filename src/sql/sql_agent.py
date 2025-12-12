from langchain_community.utilities import SQLDatabase
from langchain_community.agent_toolkits import SQLDatabaseToolkit
from langchain_openai import ChatOpenAI
from langchain.agents import AgentExecutor, create_structured_chat_agent
from langchain import hub
from dotenv import load_dotenv

load_dotenv()


db = SQLDatabase.from_uri("sqlite:///./data/sql/business.db")


llm = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0
)


toolkit = SQLDatabaseToolkit(db=db, llm=llm)
tools = toolkit.get_tools()


prompt = hub.pull("hwchase17/structured-chat-agent")


agent = create_structured_chat_agent(
    llm=llm,
    tools=tools,
    prompt=prompt
)

sql_agent = AgentExecutor(
    agent=agent,
    tools=tools,
    verbose=True,
    handle_parsing_errors=True
)

def ask_sql_agent(question: str) -> str:
    result = sql_agent.invoke({"input": question})
    return result["output"]
