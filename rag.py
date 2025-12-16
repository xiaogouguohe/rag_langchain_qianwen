import bs4
import os
from langchain.agents import create_agent
from langchain_community.document_loaders import WebBaseLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import DashScopeEmbeddings
from langchain_community.chat_models import ChatTongyi
from langchain_core.tools import tool
from langchain_core.vectorstores import InMemoryVectorStore

# 配置通义千问 API Key
# 方式1：通过环境变量设置（推荐）
# export DASHSCOPE_API_KEY='your-dashscope-api-key'
# 方式2：直接在代码中设置（不推荐，仅用于测试）
dashscope_api_key = os.getenv("DASHSCOPE_API_KEY", "sk-5e388ac228ed46aa8a43241ca3a181c0")

# 初始化通义千问的向量化模型（embeddings）
embeddings = DashScopeEmbeddings(
    model="text-embedding-v2",  # 通义千问的向量化模型
    dashscope_api_key=dashscope_api_key
)

# 初始化通义千问的聊天模型（LLM）
model = ChatTongyi(
    model="qwen-turbo",  # 或 "qwen-plus", "qwen-max" 等
    api_key=dashscope_api_key
)

# Load and chunk contents of the blog
loader = WebBaseLoader(
    web_paths=("https://lilianweng.github.io/posts/2023-06-23-agent/",),
    bs_kwargs=dict(
        parse_only=bs4.SoupStrainer(
            class_=("post-content", "post-title", "post-header")
        )
    ),
)
# 按 page 划分好的文档列表，每一页都是一个 Document
docs = loader.load()

text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
# 按 chunk_size 和 chunk_overlap 划分好的文档列表，每一段都是一个 Chunk
all_splits = text_splitter.split_documents(docs)

# 创建 In-Memory 向量存储（vector_store）
# 使用官方的 InMemoryVectorStore
vector_store = InMemoryVectorStore(embedding=embeddings)
vector_store.add_documents(documents=all_splits)

# Construct a tool for retrieving context
@tool(response_format="content_and_artifact")
def retrieve_context(query: str):
    """Retrieve information to help answer a query."""
    retrieved_docs = vector_store.similarity_search(query, k=2)
    serialized = "\n\n".join(
        (f"Source: {doc.metadata}\nContent: {doc.page_content}")
        for doc in retrieved_docs
    )
    return serialized, retrieved_docs

tools = [retrieve_context]
# If desired, specify custom instructions
prompt = (
    "You have access to a tool that retrieves context from a blog post. "
    "Use the tool to help answer user queries."
)
agent = create_agent(model, tools, system_prompt=prompt)

query = "What is task decomposition?"
for step in agent.stream(
    {"messages": [{"role": "user", "content": query}]},
    stream_mode="values",
):
    step["messages"][-1].pretty_print()