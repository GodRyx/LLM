"""
既然是基于知识库的检索，那必然要进行知识库的导入工作，
langchain中的Document是文档是载体
其位于langchain_core中
文档中核心记录了page_content文档内容，metadata文档原数据
langchain中的文档需要用加载器加载，加载方式有
load()一次性加载全部文档
lazy_load()延迟流传入文件，用于大型数据的传入,一个一个加载文档
ps：载入文件主要是为了存储知识库的向量，而不是知识库本身，因此需要分段把各个可切分的数据载入逐步打包为向量存储到向量是数据库中
大部分的loader位于langchain_community的document_loaders中,想要导入简单点直接导入*就可以了
"""
from langchain_community.document_loaders import *
# CSVLoader,你需要有文件源（地址）,
loader1 = CSVLoader(
    file_path="datas/1.csv",
    csv_args={
        "delimiter":",",  # 分割各个数据的内容
        "fieldnames":["姓名","年龄"]  # 第一行为表头时，替换，若没有指定表头，则直接设置为表头
    },
    encoding="utf-8"
)

#JSONLoader
loader2 = JSONLoader(
    file_path="datas/2.json",
    jq_schema=".[].name",  # 需要加载提取的信息，.为全部，.+字段名为需要加载的具体项，需要多个字段数据，写多行jq_schema,如果是一个列表中的字段要用.[].字段名
    text_content=False,  # 为True时仅提取字段中的字符串，适合单字段使用
    json_lines=False,  # 为True时将每一行看成一个json对象
)

# PyPDFLoader
loader3 = PyPDFLoader(
    file_path="datas/3.pdf",
    mode="page" # page模式是把每一页的内容读取加载为一个document，single模式是把整个pdf加载为一个document
)
# TextLoader
loader4 = TextLoader(
    file_path="datas/4.txt",
    encoding="utf-8"
)



loader_list=[loader1, loader2,loader3,loader4]
i = int(input("使用："))-1
# 一次加载
print(loader_list[i].load())
# 逐条加载
for document in loader_list[i].lazy_load():
    print("*"*30)
    print(document)
