from langchain_community.document_loaders import WebBaseLoader
import bs4
from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain.tools import tool
from langchain.agents import create_agent
from langchain_ollama import ChatOllama
from langchain.messages import HumanMessage,ToolMessage
from dotenv import load_dotenv
load_dotenv()
loader = WebBaseLoader(
    web_paths=("https://lilianweng.github.io/posts/2023-06-23-agent/",),
    bs_kwargs=dict(
        parse_only=bs4.SoupStrainer(
            class_ = ("post-content","post-title","post-header")
        )
    ),
)
docs = loader.load()
assert len(docs) == 1
embeddings = OllamaEmbeddings(model="mxbai-embed-large")
# print(docs[0].page_content[:500])

splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200,
    add_start_index=True,
)
all_splits = splitter.split_documents(docs)
# print(f"Number of splits: {len(all_splits)}")

vector_store = Chroma(
    collection_name="example_collection",
    embedding_function=embeddings,
    persist_directory="./chroma_langchain_db",  # Where to save data locally, remove if not necessary
)
documents_ids = vector_store.add_documents(all_splits)
# print(documents_ids[:3])


@tool(response_format="content_and_artifact")
def retreve_documents(query: str):
    """Retrieve relevant documents from the vector store based on the query."""
    results = vector_store.similarity_search(query, k=3)
    serialized_results = "\n\n".join((f"Metdata {doc.metadata}\nContent: {doc.page_content[:500]}" for doc in results))
    return serialized_results,results


tools = [retreve_documents]
prompt = (
    "You have access to a tool that retrieves context from a blog post.""Use the tool to help answer user queries."
)
model = ChatOllama(model="gpt-oss:20b",temperature=0.0)
agent = create_agent(model,tools,system_prompt=prompt)


# TESTING

query = (
    "What is the standard method for Task Decomposition?\n\n"
    "Once you get the answer, look up common extensions of that method."
)

tool_count = 0

# This works best with streaming enabled

# for event in agent.stream(
#     {"messages":[HumanMessage(content=query)]},
#     stream_mode="values"
# ):
#     msg = event["messages"][-1]

#     if isinstance(msg,ToolMessage):
#         tool_count += 1
    
#     msg.pretty_print()
# print(f"Total tool invocations: {tool_count}")



# RAG chains
from langchain.agents.middleware import dynamic_prompt, ModelRequest

@dynamic_prompt
def prompt_with_context(request: ModelRequest) -> str:
    """Inject context into state messages."""
    last_query = request.state["messages"][-1].text
    retrieved_docs = vector_store.similarity_search(last_query)

    docs_content = "\n\n".join(doc.page_content for doc in retrieved_docs)

    system_message = (
        "You are a helpful assistant. Use the following context in your response:"
        f"\n\n{docs_content}"
    )

    return system_message


agent = create_agent(model, tools=[], middleware=[prompt_with_context])

query = "What is task decomposition?"
for step in agent.stream(
    {"messages": [{"role": "user", "content": query}]},
    stream_mode="values",
):
    step["messages"][-1].pretty_print()

