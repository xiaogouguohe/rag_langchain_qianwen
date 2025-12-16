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

# 🔍 关键检查：通义千问是否支持 tool calling？
print("=" * 60)
print("🔍 检查模型和工具绑定情况")
print("=" * 60)

# 1. 检查模型类型
print(f"\n1. 模型类型: {type(model)}")
print(f"   模型: {model}")

# 2. 尝试绑定工具
print(f"\n2. 尝试绑定工具...")
model_with_tools = None
try:
    model_with_tools = model.bind_tools(tools)
    print(f"   ✅ 绑定成功！")
    print(f"   绑定后的模型: {type(model_with_tools)}")
    
    # 检查绑定后的模型是否有工具信息
    if hasattr(model_with_tools, 'bound_tools'):
        print(f"   绑定的工具: {model_with_tools.bound_tools}")
    elif hasattr(model_with_tools, 'kwargs') and 'tools' in model_with_tools.kwargs:
        tools_info = model_with_tools.kwargs.get('tools')
        print(f"   工具在 kwargs 中: {len(tools_info) if tools_info else 0} 个工具")
        if tools_info:
            for i, tool_info in enumerate(tools_info[:2], 1):  # 只显示前2个
                print(f"     工具 {i}: {tool_info}")
    else:
        print(f"   ⚠️  无法找到绑定的工具信息")
        
except Exception as e:
    print(f"   ❌ 绑定失败: {e}")
    print(f"   💡 这说明通义千问可能不支持标准的 tool calling")

# 3. 测试模型是否能生成 tool_calls
print(f"\n3. 测试模型是否能生成 tool_calls...")
if model_with_tools:
    try:
        test_messages = [
            {"role": "user", "content": "请使用 retrieve_context 工具搜索 'task decomposition'"}
        ]
        response = model_with_tools.invoke(test_messages)
        print(f"   响应类型: {type(response)}")
        
        if hasattr(response, "tool_calls"):
            print(f"   tool_calls 属性存在: {response.tool_calls}")
            if response.tool_calls:
                print(f"   ✅ 模型支持 tool calling！")
                for i, tc in enumerate(response.tool_calls, 1):
                    print(f"     工具调用 {i}: {tc}")
            else:
                print(f"   ⚠️  模型没有生成 tool_calls（可能不支持或需要特殊配置）")
                if hasattr(response, "content"):
                    print(f"   模型直接回答了: {str(response.content)[:100]}...")
        else:
            print(f"   ❌ 响应没有 tool_calls 属性")
            print(f"   💡 通义千问可能不支持标准的 tool calling 格式")
            if hasattr(response, "content"):
                print(f"   模型响应: {str(response.content)[:100]}...")
                
    except Exception as e:
        print(f"   ❌ 测试失败: {e}")

print("\n" + "=" * 60)
print("💡 关键发现：")
print("   测试时模型支持 tool calling，但在 agent 中没有调用工具。")
print("   解决方案：手动绑定工具后再传给 create_agent")
print("=" * 60 + "\n")

# 🔧 解决方案：手动绑定工具到模型
print("🔧 手动绑定工具到模型...")
model_with_tools = model.bind_tools(tools)
print(f"   ✅ 工具已绑定到模型\n")

# If desired, specify custom instructions
# 使用更强制性的提示词
prompt = (
    "You are a helpful assistant with access to a tool that retrieves context from a blog post. "
    "IMPORTANT: You MUST use the retrieve_context tool to search the knowledge base before answering any questions. "
    "Do NOT answer directly without using the tool first. "
    "Always call retrieve_context with the user's query to get relevant information, then use that information to answer."
)

# 使用已绑定工具的模型创建 agent
agent = create_agent(model_with_tools, tools, system_prompt=prompt)
print("✅ Agent 已创建（使用已绑定工具的模型）\n")

query = "What is task decomposition?"

# 使用 "updates" 模式可以看到每一步的详细执行过程
print("=" * 60)
print("Agentic RAG 执行流程演示")
print("=" * 60)
print(f"\n用户问题: {query}\n")

step_count = 0
for step in agent.stream(
    {"messages": [{"role": "user", "content": query}]},
    stream_mode="updates",
):
    step_count += 1
    print(f"\n{'='*60}")
    print(f"【Step {step_count}】")
    print(f"{'='*60}")
    
    # 打印每一步的节点名称和输出
    for node_name, node_data in step.items():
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