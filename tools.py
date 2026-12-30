from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_core.tools import tool
from dotenv import load_dotenv

load_dotenv()

embedding_model = GoogleGenerativeAIEmbeddings(
    model="gemini-embedding-001"
)

documnets = [
    Document(
        page_content="""
        Customers can return products within 7 days
        from the delivery date.

        Products must be unused and should have
        their original packaging.
        """,
        metadata={"source": "return_policy.txt"}
    ),
    Document(
        page_content="""
        Refunds will be initiated within 5 to 7
        business days after the returned product
        passes quality inspection.
        """,
        metadata={"source": "refund_policy.txt"}
    ),

    Document(
        page_content="""
        Customers can contact customer support
        through support@example.com.

        Support is available Monday to Saturday,
        from 9 AM to 6 PM.
        """,
        metadata={"source": "support_policy.txt"}
    ),

    Document(
        page_content="""
        Customers can cancel orders before the
        product is shipped.

        Once an order is shipped, cancellation
        may not be available.
        """,
        metadata={"source": "cancellation_policy.txt"}
    )

]

doc_chunks = RecursiveCharacterTextSplitter(
    chunk_size = 50,
    chunk_overlap = 10
)

loaded_chunks = doc_chunks.split_documents(documnets)

loaded_embeddings = FAISS.from_documents(
    documents=loaded_chunks,
    embedding=embedding_model
)
loaded_retrivers = loaded_embeddings.as_retriever(
    search_type ="similarity",
    search_kwargs = {"k":3}
)

@tool
def search_knowledge(query:str):
    """
     Search customer support documents for
    information about refunds, returns,
    cancellations and support policies.
    """

    result = loaded_retrivers.invoke(query)

    if not result:
        return "no relevant documnets found"

    response = []

    for doc in result:

        response.append(
            f"""
            Source: {doc.metadata['source']}

            Content: {doc.page_content}
            """
        )

        return "\n".join(response)

@tool
def calculator(expression:str):
    """
     Use this tool to perform basic mathematical
    calculations like addition, subtraction,
    multiplication and division.
    """

    try:

        result = eval(expression,{"__builtins__":{}},{})

        return f"calculaton result : {result}"

    except Exception as e:
        return f"Calculation error: {str(e)}"

 

 