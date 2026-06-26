"""
之前使用了chromadb存储向量，不过目前之前的实现的存储是临时的，没有真实的保存下来
这个案例中实现了一个内置向量存储和一个外部存储向量
内置就是在一个环境中实现对向量存储的功能，
而外置就是专门独立的一个实现功能
"""
import os
from dotenv import load_dotenv
load_dotenv()
"""
内置数据库
"""
# InMemoryVectorStore，一个在python环境中临时存在的数据库，程序重启之后数据丢失
from langchain_core.vectorstores import  InMemoryVectorStore
from langchain_community.embeddings import DashScopeEmbeddings
from langchain_core.documents import Document

# 初始化向量数据库，初始化默认向量化模型作为传参传入，模型不指定构造参数时采用内置默认参数,但是要指定apikey
vector_store = InMemoryVectorStore(embedding=DashScopeEmbeddings(dashscope_api_key=os.getenv("DASHSCOPE_API_KEY")))

# 创建Document
doc1 = Document(page_content="LLM是大模型语言模型")
doc2 = Document(page_content="RAG是检索增强生成技术")

# 将文档加载到向量数据库，模型会在传入时自动向量化
vector_store.add_documents(documents = [doc1, doc2], ids=["doc1", "doc2"])
query = "什么是LLM？"
result_doc = vector_store.similarity_search(query,k=2)
for doc in result_doc:
    print(doc)
vector_store.delete(ids=["doc1"])
print("删除后")
result_doc = vector_store.similarity_search(query,k=2)
for doc in result_doc:
    print(doc)
"""
外部向量数据库
"""
from langchain_chroma import Chroma
# 初始化向量化模型dashscopeembeddings
model = DashScopeEmbeddings(
    dashscope_api_key=os.getenv("DASHSCOPE_API_KEY"),
    model=os.getenv("DASHSCOPE_MODEL_NAME")
)
# 初始化向量数据库Chroma，包括了表名，模型，保存地址
vector_store = Chroma(
    embedding_function=model,
    collection_name="documents",
    persist_directory="./db/chroma"
)
# 添加文本到数据库中
vector_store.add_documents(documents=[doc1,doc2],ids=["doc1","doc2"])

# 检索问题
result_doc = vector_store.similarity_search(query,k=1)
print(result_doc[0].page_content)