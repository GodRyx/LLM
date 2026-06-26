"""
RAG本质上是把资料文件找出来，和问题一起提交给LLM，相当于让LLM基于参考资料回复
因此需要构造正常的链来调用
这个案例先简单的展示一下检索回复链
"""
import os
from dotenv import load_dotenv
from langchain_community.embeddings import DashScopeEmbeddings
from langchain_community.chat_models import ChatZhipuAI
from langchain_chroma import Chroma
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
load_dotenv()
# 初始化向量化和LLM模型
llm = ChatZhipuAI(
    api_key=os.getenv("ZHIPU_API_KEY"),
    model=os.getenv("ZHIPU_MODEL"),
    temperature=0
)
embedding_model = DashScopeEmbeddings(
    dashscope_api_key=os.getenv("DASHSCOPE_API_KEY"),
    model=os.getenv("DASHSCOPE_MODEL_NAME"),
)
# 创建向量数据库
vector_store = Chroma(
    embedding_function=embedding_model,
    collection_name="newTest",
    persist_directory="./db/chroma"
)

# 存入向量数据库，采用add_texts()方法快速载入列表
vector_store.add_texts([
    "减肥就是要少吃多练",
    "在减脂期间吃东西很重要,清淡少油控制卡路里摄入并运动起来",
    "跑步是很好的运动哦"
])

# 检索
query="如何减肥？"
result_doc = vector_store.similarity_search(query,k=3)
docs=""
for doc in result_doc:
    docs+=f"{doc.page_content}\n"

# 创建调用模板与最终生成链条
prompt = ChatPromptTemplate.from_messages(
    [
        ("system","你是一个专业的问答助手，你需要根据{docs}的内容，整理后返回回答"),
        ("user","{input}")
    ]
)
chain = prompt|llm|StrOutputParser()
re = chain.invoke({"input":query,"docs":docs})
print(re)