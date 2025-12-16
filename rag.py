import bs4
import os
import argparse
from langchain.agents import create_agent
from langchain_community.document_loaders import WebBaseLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import DashScopeEmbeddings
from langchain_community.chat_models import ChatTongyi
from langchain_core.tools import tool
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver

# 解析命令行参数
parser = argparse.ArgumentParser(description="Agentic RAG with optional debug output")
parser.add_argument(
    "--debug",
    type=str,
    choices=["stream", "llm", "all"],
    help="Debug output mode: 'stream' for stream step details, 'llm' for LLM input/output, 'all' for both"
)
args = parser.parse_args()

# 根据参数设置调试标志
DEBUG_STREAM = args.debug in ["stream", "all"] if args.debug else False
DEBUG_LLM = args.debug in ["llm", "all"] if args.debug else False

# 配置通义千问 API Key
# 方式1：通过环境变量设置（推荐）
# export DASHSCOPE_API_KEY='your-dashscope-api-key'
# 方式2：直接在代码中设置（不推荐，仅用于测试）
dashscope_api_key = os.getenv("DASHSCOPE_API_KEY", "YOUR API KEY")

# 初始化通义千问的向量化模型（embeddings）
embeddings = DashScopeEmbeddings(
    model="text-embedding-v2",  # 通义千问的向量化模型
    dashscope_api_key=dashscope_api_key
)

class DebugChatTongyi(ChatTongyi):
    """简单的调试封装：根据 DEBUG_LLM 标志决定是否打印每次传给 LLM 的 messages。

    注意：覆写 invoke 时保持与父类兼容，用 *args, **kwargs 接收参数。
    """

    def invoke(self, *args, **kwargs):
        # ChatTongyi.invoke 通常是 invoke(messages, config=...) 这种形式
        messages = args[0] if args else kwargs.get("input") or kwargs.get("messages")

        # 只有在 DEBUG_LLM 为 True 时才打印
        if DEBUG_LLM:
            print("\n" + "=" * 60)
            print("🔼 调用 LLM 的输入 messages：")
            print("=" * 60)
            print(messages)
            print("=" * 60)

        # 调用真实的 ChatTongyi.invoke，拿到 AIMessage 结果
        response = super().invoke(*args, **kwargs)

        # 只有在 DEBUG_LLM 为 True 时才打印
        if DEBUG_LLM:
            print("🔽 LLM 返回的响应对象：")
            print("=" * 60)
            print(repr(response))
            print("=" * 60 + "\n")

        return response


# 初始化通义千问的聊天模型（LLM），使用带调试输出的包装类
model = DebugChatTongyi(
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

# 📝 添加 Short-term Memory（短期记忆）
# 使用 InMemorySaver 来保存对话历史，实现多轮对话记忆
print("=" * 60)
print("📝 初始化 Short-term Memory")
print("=" * 60)
checkpointer = InMemorySaver()
print("✅ 已创建 InMemorySaver（内存中的 checkpointer）")
print("   这将让 agent 能够记住同一会话中的历史对话\n")

# If desired, specify custom instructions
prompt = (
    "You are a helpful assistant with access to a tool that retrieves context from a blog post. "
    "IMPORTANT: You MUST use the retrieve_context tool to search the knowledge base before answering any questions. "
    "Do NOT answer directly without using the tool first. "
    "Always call retrieve_context with the user's query to get relevant information, then use that information to answer."
)

# 创建 agent 时传入 checkpointer，启用 short-term memory
agent = create_agent(model, tools, system_prompt=prompt, checkpointer=checkpointer)
print("✅ Agent 已创建，已启用 Short-term Memory\n")


def print_stream_step(step_count, node_name, node_data):
    """打印 stream 步骤的详细信息"""
    print(f"\n{'='*60}")
    print(f"【Step {step_count}】")
    print(f"{'='*60}")
    print(f"\n📍 节点: '{node_name}'")
    
    if "messages" in node_data:
        messages = node_data["messages"]
        last_msg = messages[-1]
        
        print(f"  消息类型: {type(last_msg).__name__}")
        
        # 检查是否有 tool_calls
        if hasattr(last_msg, "tool_calls"):
            tool_calls = last_msg.tool_calls
            print(f"  tool_calls 属性: {tool_calls}")
            if tool_calls:
                print(f"  🔧 LLM 决定调用工具！")
                for i, tc in enumerate(tool_calls, 1):
                    print(f"    工具 {i}: {tc}")
            else:
                print(f"  ⚠️  tool_calls 为空，LLM 没有调用工具")
        else:
            print(f"  ⚠️  消息没有 tool_calls 属性")
        
        # 检查是否是工具消息
        if hasattr(last_msg, "name"):
            print(f"  📚 这是工具消息: {last_msg.name}")
        
        # 显示消息内容
        if hasattr(last_msg, "content"):
            if hasattr(last_msg.content, "__iter__") and not isinstance(last_msg.content, str):
                # content_blocks 格式
                print(f"  内容块数量: {len(last_msg.content)}")
                for i, block in enumerate(last_msg.content):
                    if isinstance(block, dict):
                        print(f"    块 {i+1}: {block.get('type', 'unknown')} - {str(block.get('text', ''))[:100]}")
                    else:
                        print(f"    块 {i+1}: {type(block).__name__} - {str(block)[:100]}")
            else:
                content_str = str(last_msg.content)
                print(f"  内容长度: {len(content_str)} 字符")
                print(f"  内容预览: {content_str[:200]}...")


def extract_final_response_from_step(step):
    """从 step 中提取最终回答（最后一个没有 tool_calls 的 AIMessage）"""
    final_response = None
    for node_name, node_data in step.items():
        if "messages" in node_data:
            for msg in reversed(node_data["messages"]):
                if isinstance(msg, AIMessage) and (not hasattr(msg, "tool_calls") or not msg.tool_calls):
                    final_response = msg
                    break
            if final_response:
                break
    return final_response


def print_final_response(final_response):
    """打印最终回答"""
    if final_response:
        print("\n" + "=" * 60)
        print("💬 Agent 的最终回答：")
        print("=" * 60)
        if hasattr(final_response, "content"):
            content = final_response.content
            if isinstance(content, str):
                print(content)
            else:
                print(str(content))
        else:
            print(str(final_response))
        print("=" * 60)
    else:
        print("\n⚠️  未找到最终回答")


def run_conversation(agent, query, config, round_name, description=""):
    """执行一轮对话并返回最终回答
    
    Args:
        agent: LangChain agent 实例
        query: 用户问题
        config: agent 配置（包含 thread_id）
        round_name: 对话轮次名称（如 "第一轮对话"）
        description: 额外的描述信息
    
    Returns:
        final_response: 最终回答的 AIMessage，如果没有找到则返回 None
    """
    print(f"\n【{round_name}】")
    print(f"用户问题: {query}")
    if description:
        print(f"{description}\n")
    else:
        print()
    
    # 跟踪最终回答（最后一个没有 tool_calls 的 AIMessage）
    final_response = None
    
    if DEBUG_STREAM:
        # 打印详细的 stream 步骤
        step_count = 0
        for step in agent.stream(
            {"messages": [{"role": "user", "content": query}]},
            config=config,
            stream_mode="updates",
        ):
            step_count += 1
            
            # 打印每一步的节点名称和输出
            for node_name, node_data in step.items():
                print_stream_step(step_count, node_name, node_data)
                
                # 跟踪最终回答：如果是 AIMessage 且没有 tool_calls，更新 final_response
                if "messages" in node_data:
                    messages = node_data["messages"]
                    last_msg = messages[-1]
                    if isinstance(last_msg, AIMessage) and (not hasattr(last_msg, "tool_calls") or not last_msg.tool_calls):
                        final_response = last_msg
    else:
        # 执行对话（不打印详细步骤）
        for step in agent.stream(
            {"messages": [{"role": "user", "content": query}]},
            config=config,
            stream_mode="updates",
        ):
            # 跟踪最终回答：从每个 step 中找到最后一个没有 tool_calls 的 AIMessage
            step_final = extract_final_response_from_step(step)
            if step_final:
                final_response = step_final
    
    # 打印最终回答
    print_final_response(final_response)
    
    return final_response


# 📝 多轮对话演示（展示 Short-term Memory 的效果）
print("=" * 60)
print("Agentic RAG 执行流程演示 - 多轮对话（Short-term Memory）")
print("=" * 60)

# 定义一个 thread_id，用于标识同一个会话
thread_id = "conversation-1"
config = {"configurable": {"thread_id": thread_id}}

# 第一轮对话
query1 = "What is task decomposition?"
run_conversation(agent, query1, config, "第一轮对话")

print("\n" + "=" * 60)
print("第一轮对话完成！")
print("=" * 60)

# 第二轮对话 - 测试 Short-term Memory
# 这次 agent 应该能记住第一轮的对话内容
query2 = "Can you tell me more about it?"
run_conversation(
    agent, 
    query2, 
    config, 
    "第二轮对话",
    description="💡 注意：这次 agent 应该能记住第一轮对话的内容"
)

print("\n" + "=" * 60)
print("✅ 多轮对话演示完成！")
print("=" * 60)
print("\n💡 Short-term Memory 说明：")
print("   - 使用相同的 thread_id，agent 会记住同一会话中的所有对话历史")
print("   - 第二轮对话时，LLM 能看到第一轮的完整对话内容")
print("   - 这样 agent 就能回答类似 '刚才提到的那个概念是什么' 这样的问题")
print("=" * 60)