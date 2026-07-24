# # langchain_community  사용
# from dotenv import load_dotenv
# load_dotenv()

# from langchain_community.document_loaders import PyPDFLoader
# from langchain_text_splitters import RecursiveCharacterTextSplitter
# from langchain_openai import OpenAIEmbeddings, ChatOpenAI
# from langchain_chroma import Chroma
# from langchain_core.prompts import ChatPromptTemplate
# from langchain_classic.chains import create_retrieval_chain
# from langchain_classic.chains.combine_documents import create_stuff_documents_chain

# loader = PyPDFLoader("unsu.pdf")
# pages = loader.load()

# text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=100)
# texts = text_splitter.split_documents(pages)

# embeddings_model = OpenAIEmbeddings()
# db = Chroma.from_documents(texts, embeddings_model, persist_directory="./chroma.db")
# retriever = db.as_retriever()

# prompt = ChatPromptTemplate.from_messages([
#     ("system",
#      "당신은 주어진 문맥만으로 답하는 도우미입니다. "
#      "모르면 모른다고 답하세요.\n\n문맥:\n{context}"),
#     ("human", "{input}"),
# ])

# llm = ChatOpenAI(temperature=0)
# combine_docs_chain = create_stuff_documents_chain(llm, prompt)
# qa_chain = create_retrieval_chain(retriever, combine_docs_chain)

# question = "아내가 먹고 싶어하는 음식은 무엇이야?"
# result = qa_chain.invoke({"input": question})
# print(result["answer"])

"""
from dotenv import load_dotenv
load_dotenv()

import pypdf
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_chroma import Chroma
from langchain_classic.chains import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain


# 1. PDF 로드 (pypdf 직접 사용)
def load_pdf_pages(file_path: str) -> list[Document]:
    reader = pypdf.PdfReader(file_path)
    return [
        Document(
            page_content=page.extract_text() or "",
            metadata={"source": file_path, "page": i},
        )
        for i, page in enumerate(reader.pages)
    ]


file_path = "unsu.pdf"
pages = load_pdf_pages(file_path)
print(f"로드된 페이지 수: {len(pages)}")

# 2. 청크 분할
text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=100)
texts = text_splitter.split_documents(pages)
print(f"생성된 청크 수: {len(texts)}")

# 3. 임베딩 & 벡터스토어
embeddings_model = OpenAIEmbeddings()
db = Chroma.from_documents(texts, embeddings_model)
retriever = db.as_retriever()

# 4. 프롬프트
prompt = ChatPromptTemplate.from_messages([
    ("system",
     "당신은 주어진 문맥만으로 답하는 도우미입니다. "
     "모르면 모른다고 답하세요.\n\n문맥:\n{context}"),
    ("human", "{input}"),
])

# 5. 체인 구성
llm = ChatOpenAI(temperature=0)
combine_docs_chain = create_stuff_documents_chain(llm, prompt)
qa_chain = create_retrieval_chain(retriever, combine_docs_chain)

# 6. 실행
question = "아내가 먹고 싶어하는 음식은 무엇이야?"
result = qa_chain.invoke({"input": question})
print(result["answer"])
"""


# ====================================================
from dotenv import load_dotenv
load_dotenv()

import pypdf
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_openai import ChatOpenAI
from langchain_chroma import Chroma
from langchain_classic.chains import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain


# 1. PDF 로드
def load_pdf_pages(file_path: str) -> list[Document]:
    reader = pypdf.PdfReader(file_path)
    return [
        Document(
            page_content=page.extract_text() or "",
            metadata={"source": file_path, "page": i},
        )
        for i, page in enumerate(reader.pages)
    ]


file_path = "unsu.pdf"
pages = [d for d in load_pdf_pages(file_path) if d.page_content.strip()]
print(f"로드된 페이지 수: {len(pages)}")
# print(f"로드된 페이지 수: {type(pages)}")
# print(f"로드된 페이지 수: {pages[0]}")

# 2. 청크 분할
text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=100)
texts = text_splitter.split_documents(pages)
print(f"생성된 청크 수: {len(texts)}")

# 3. HuggingFace 임베딩 (로컬 실행, API 키 불필요)
embeddings_model = HuggingFaceEmbeddings(
    model_name="intfloat/multilingual-e5-large",
    model_kwargs={"device": "cpu"},          # GPU 있으면 "cuda", 없으면 "cpu"
    encode_kwargs={"normalize_embeddings": True},
)

# 4. 벡터스토어
db = Chroma.from_documents(texts, embeddings_model)
retriever = db.as_retriever(search_kwargs={"k": 4})

# 5. 프롬프트
prompt = ChatPromptTemplate.from_messages([
    ("system",
     "당신은 주어진 문맥만으로 답하는 도우미입니다. "
     "모르면 모른다고 답하세요.\n\n문맥:\n{context}"),
    ("human", "{input}"),
])

# 6. 체인 구성 (답변 생성 LLM은 OpenAI 유지)
llm = ChatOpenAI(temperature=0)
combine_docs_chain = create_stuff_documents_chain(llm, prompt)
qa_chain = create_retrieval_chain(retriever, combine_docs_chain)

# 7. 실행
question = "아내가 먹고 싶어하는 음식은 무엇인가?"
result = qa_chain.invoke({"input": question})
print(result["answer"])