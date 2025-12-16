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

# 使用 "updates" 模式可以看到每一步的详细执行过程
print("=" * 60)
print("Agentic RAG 执行流程演示")
print("=" * 60)
print(f"\n用户问题: {query}\n")

for step in agent.stream(
    {"messages": [{"role": "user", "content": query}]},
    stream_mode="updates",  # 改为 "updates" 可以看到每一步的更新
):
    # 打印每一步的节点名称和输出
    for s, data in step.items():
        print(f"step: {s}")
        print(f"content: {data['messages'][-1].content_blocks}")
        # print(f"\n[节点: {node_name}]")
        # if "messages" in node_output:
        #     last_msg = node_output["messages"][-1]
        #     print(f"消息类型: {type(last_msg).__name__}")
            
        #     # 如果是 AI 消息且包含 tool_calls，说明 LLM 决定调用工具
        #     if hasattr(last_msg, "tool_calls") and last_msg.tool_calls:
        #         print("🔧 LLM 决定调用工具:")
        #         for tool_call in last_msg.tool_calls:
        #             print(f"  - 工具名称: {tool_call.get('name', 'N/A')}")
        #             print(f"  - 工具参数: {tool_call.get('args', {})}")
            
        #     # 如果是 ToolMessage，说明工具执行完成
        #     elif hasattr(last_msg, "name") and last_msg.name == "retrieve_context":
        #         print("📚 工具执行完成，检索结果已返回给 LLM")
        #         print(f"  检索结果长度: {len(str(last_msg.content))} 字符")
            
        #     # 如果是最终的 AI 回答
        #     elif hasattr(last_msg, "content") and not hasattr(last_msg, "tool_calls"):
        #         print("✅ LLM 生成最终回答:")
        #         print(f"  回答: {last_msg.content[:200]}...")  # 只显示前200字符

print("\n" + "=" * 60)
print("执行完成！")
print("=" * 60)