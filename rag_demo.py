# 极简版 RAG 代码（避开 RetrievalQA 导入问题）
from langchain_ollama import OllamaEmbeddings, OllamaLLM
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS

# 1. 加载并分割本地文档
loader = TextLoader("D:/PythonProject2/my_knowledge.txt", encoding="utf-8")
documents = loader.load()
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500, chunk_overlap=50,
    separators=["\n\n", "\n", "。", "！", "？", "，"]
)
texts = text_splitter.split_documents(documents)

# 2. 构建向量库并检索
embeddings = OllamaEmbeddings(model="qwen:0.5b")
db = FAISS.from_documents(texts, embeddings)
retriever = db.as_retriever(search_kwargs={"k": 3})  # 取最相关的3个片段

# 3. 初始化 LLM（自动 GPU 加速）
llm = OllamaLLM(model="qwen:0.5b")


# 4. 核心 RAG 逻辑：先检索文档，再拼接 prompt 提问
def rag_answer(query):
    # 检索相关文档
    relevant_docs = retriever.invoke(query)
    context = "\n".join([doc.page_content for doc in relevant_docs])

    # 拼接 prompt（告诉模型用文档内容回答）
    prompt = f"""
    请根据以下文档内容回答问题，只使用文档里的信息，不要编造：
    文档内容：
    {context}

    问题：{query}
    """

    # 调用模型生成回答
    answer = llm.invoke(prompt)
    return answer, relevant_docs


# 5. 测试问答
if __name__ == "__main__":
    # 替换成你文档里的问题（补充缺失的 query 变量）
    query = "我是谁"  # 这里改成你要问的问题
    answer, sources = rag_answer(query)

    # 打印结果
    print("✅ 模型回答：\n", answer)
    print("\n📄 引用的文档片段：")
    for i, doc in enumerate(sources, 1):
        print(f"{i}. {doc.page_content[:100]}...")