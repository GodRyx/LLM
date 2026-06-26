
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
# 导入文本资料库并进行切割
loader = TextLoader(
    file_path="datas/tcm.txt",
    encoding="utf-8"
)
doc = loader.load()

splitter = RecursiveCharacterTextSplitter(
    chunk_size=100,
    chunk_overlap=10,
    separators=["\n","。","!","?",","," "],
    length_function = len
)
doc_split = splitter.split_documents(doc)

# 创建embedding模型进行文档向量化，创建chroma向量数据库进行存储查询
from sentence_transformers import SentenceTransformer
from modelscope import snapshot_download
import chromadb
client = chromadb.Client()
collections = client.get_or_create_collection(name="docs")

model_dir = snapshot_download('damo/nlp_gte_sentence-embedding_chinese-small')
model = SentenceTransformer(model_dir)

# print(doc_split)
for i, doc in enumerate(doc_split):
    collections.add(embeddings=model.encode(doc.page_content),documents=doc.page_content,ids=f"doc{i+1}")
query = input("请输入：")
query_embedding = model.encode(query)
result = collections.query(query_embeddings=query_embedding,n_results=10)
search_result = result.get("documents")[0]# 返回的列表是一个二维列表，取第一个元素
for i,doc in enumerate(search_result):
    print(f"第{i+1}条检索匹配：\n {doc}")



