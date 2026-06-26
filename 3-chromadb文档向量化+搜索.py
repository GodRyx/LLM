"""
Chroma（ChromaDB) 就是一个开箱即用的开源向量数据库（Vector Database），
底层默认用 HNSW来做检索，专为 LLM/RAG 应用的语义搜索设计。
"""
from modelscope import snapshot_download
# sentence_transformers用于把句子转换为向量，embedding
from sentence_transformers import SentenceTransformer
# 转换的向量需要有地方存，采用chromadb
import chromadb

# 初始化向量数据库
client = chromadb.Client()# 创建向量数据库
collection = client.get_or_create_collection(name="docs")# 查找或创建一个名为”docs“的表
# 下面初始化embedding模型，模型需要从阿里达摩院获取，需要用阿里提供的snapshot_download方法去下载
model_dir = snapshot_download('damo/nlp_gte_sentence-embedding_chinese-small')
model = SentenceTransformer(model_dir)
# 数据准备，需要存入的知识库模拟
documents = ["langchain是一个LLM应用框架","RAG通过检索增强生成"]
# 用模型的encode方法将数据进行向量化，转换成列表形式，猜测：向量数据库采用列表形式数据作为存储单元
# 猜测错误，向量数据库中是采用numpy数组存储的，用tolist只是为了让python内好读写，序列化
embeddings = model.encode(documents).tolist()# 可以不加tolist，加了其实会多一次转换，内存开支更大
#然后，把向量化数据和原数据存入向量库，并加上对应主键
collection.add(embeddings=embeddings,documents=documents,ids=["doc1","doc2"])
query = "什么是RAG？"
query_embeddings = model.encode(query)
print(collection.query(query_embeddings=query_embeddings,n_results=1))