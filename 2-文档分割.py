"""
当一个文档过大时，加载起来就会很慢，我们可以按照一定规则，对一个大的文档进行划分
这样，一个大的文档在划分之后，就可以变成很多个相对较小的document
langchain中，实现文档分割并且可以保证上下文语义完善的主要是递归字符文本分割器，根据设定的分割符号，到指定切分字符值时按优先级进行分割
类名为RecursiveCharacterSplitter
"""
# 创建PDF载入器
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

loader = PyPDFLoader(
    file_path="datas/3.pdf",
    mode="single"
)
docs = loader.load()
# 创建分割器

splitter = RecursiveCharacterTextSplitter (
    chunk_size = 200,
    chunk_overlap = 30,
    separators=["\n\n","\n","。","！","？",";","，"," "],
    length_function = len #分割字符单位说明
)
docs_split = splitter.split_documents(docs)
for i,doc in enumerate(docs_split):
    print(i)
    print(doc)
