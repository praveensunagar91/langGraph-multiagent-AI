from langchain_google_genai import ChatGoogleGenerativeAI
from tools import search_knowledge,calculator
from langgraph.graph import StateGraph,START,END
from typing import TypedDict,Annotated,Literal
from pydantic import BaseModel,Field
from langgraph.prebuilt import ToolNode,tools_condition
from langchain_core.messages import HumanMessage,AIMessage,SystemMessage,AnyMessage
from langgraph.graph.message import add_messages
from langgraph.checkpoint.sqlite import SqliteSaver
from langchain_core.output_parsers import StrOutputParser
from langchain_community.tools import DuckDuckGoSearchRun

from dotenv import load_dotenv

load_dotenv()

chat_model = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite"
)

class AgentState(TypedDict):
    messages : Annotated[list[AnyMessage],add_messages]
    query_category: str


class ClassifiedQuery(BaseModel):

    category : Literal["knowledge","calculator","general"] = Field(description="category of user query")


structured_llm = chat_model.with_structured_output(ClassifiedQuery)

search_tool = DuckDuckGoSearchRun()

tools = [search_knowledge,calculator,search_tool]

llm_with_tools = chat_model.bind_tools(tools)


def classified_task(state:AgentState):

    user_query = state['messages'][-1].content

    prompt = f"""
            Classify the following user query.

    Categories:

    1. knowledge:
       Questions about company policies,
       refunds, returns, cancellations and
       customer support documents.

    2. calculation:
       Mathematical calculations.

    3. general:
       Greetings and casual conversations.

       user_query : {user_query}

    """

    result = structured_llm.invoke(prompt)

    return {"query_category":result.category}


def agent_task(state:AgentState):

    system_prompt = SystemMessage(
        content = """
                  You are a professional customer support AI assistant.

        Available tools:

        1. search_knowledge_base:
           Retrieve customer support policies.

        2. calculator:
           Perform mathematical calculations.

        Instructions:

        - Use appropriate tools whenever required.
        - Never invent company policies.
        - Answer document questions using retrieved
          information.
        - If information is unavailable, mention it.
        - Give simple and understandable answers.
        - Use conversation history when relevant.
                  """
    )

    response = llm_with_tools.invoke(
        [system_prompt] + state["messages"]
    )

    return {"messages":response}

def general_task(state:agent_task):
    system_prompt = SystemMessage(
        content="""
                 You are a friendly customer support assistant.

        Answer general questions in a simple
        and professional manner.

        Do not invent company-specific policies.
                """
    )

    response = chat_model.invoke(
        [system_prompt] + state["messages"]
    )

    return {"messages" : response}


def condition_route(state:agent_task):

    category = state["query_category"]

    if category in ["knowledge","calculator"] :
        return "agent"

    return "general"


#create graph
graph = StateGraph(AgentState)

#add nodes 
graph.add_node("classify_task",classified_task)
graph.add_node("agent_task",agent_task)
graph.add_node("general_task",general_task)
graph.add_node("tools",ToolNode(tools))

#add edges
graph.add_edge(START,"classify_task")
graph.add_conditional_edges("classify_task",condition_route,{"agent" :"agent_task","general":"general_task"})
graph.add_conditional_edges("agent_task",tools_condition)
graph.add_edge("tools","agent_task")
graph.add_edge("general_task",END)

#compile graph and presistence

def main():
    with SqliteSaver.from_conn_string(
        "checkpoints.sqlite"
    ) as checkpointer :

        checkpointer.setup()

        loaded_graph = graph.compile(checkpointer=checkpointer)

        config = {
            "configurable":{
                "thread_id":"customer-101"
            }
        }

        while True:
            user_query = input("\n user : ")

            if user_query.lower() in ["exit","quit"]:
                print("goodbye")
                break

            response = loaded_graph.invoke({
                "messages":[
                    HumanMessage(content=user_query)
                ]
            },config=config)

            output_parser = StrOutputParser()

            final_response = output_parser.invoke(response["messages"][-1])

            print("\n AI : ", final_response)

if __name__  == "__main__":
    main()

    




