# 파일 맨 첫 줄
__import__('pysqlite3')
import sys
sys.modules['sqlite3'] = sys.modules.pop('pysqlite3')

# 그 다음에 나머지 import
import streamlit as st
from langchain_chroma import Chroma

import os
import tempfile

import streamlit as st
import pypdf
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_openai import ChatOpenAI
from langchain_chroma import Chroma
from langchain_classic.chains import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain

from dotenv import load_dotenv
load_dotenv()


# 제목
st.title("ChatPDF")
st.write("---")

# OPENAI_API_KEY 
openai_key = st.text_input('OPENAI_API_KEY',type="password")

# 파일 업로드
uploaded_file = st.file_uploader("Choose a file", type=["pdf"])
st.write("---")

def pdf_to_document(uploaded_file) -> list[Document]:
    """업로드된 PDF를 임시 파일로 저장한 뒤 Document 리스트로 변환"""
    temp_dir = tempfile.TemporaryDirectory()
    temp_filepath = os.path.join(temp_dir.name, uploaded_file.name)

    with open(temp_filepath, "wb") as f:
        f.write(uploaded_file.getvalue())

    reader = pypdf.PdfReader(temp_filepath)
    pages = [
        Document(
            page_content=page.extract_text() or "",
            metadata={"source": uploaded_file.name, "page": i},
        )
        for i, page in enumerate(reader.pages)
    ]
    return [d for d in pages if d.page_content.strip()]


@st.cache_resource
def load_embeddings():
    """임베딩 모델은 무거우므로 한 번만 로드하고 캐시"""
    return HuggingFaceEmbeddings(
        model_name="intfloat/multilingual-e5-large",
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )


# 업로드 되면 동작하는 코드
if uploaded_file is not None:
    pages = pdf_to_document(uploaded_file)          # ← 인자 수정
    st.write(f"로드된 페이지 수: {len(pages)}")

    # 청크 분할
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500, chunk_overlap=100
    )
    texts = text_splitter.split_documents(pages)
    st.write(f"생성된 청크 수: {len(texts)}")

    # 임베딩 & 벡터스토어
    with st.spinner("문서를 분석하는 중입니다..."):
        embeddings_model = load_embeddings()
        db = Chroma.from_documents(texts, embeddings_model)
        retriever = db.as_retriever(search_kwargs={"k": 4})

    st.write("---")
    st.header("PDF에게 질문해보세요")
    question = st.text_input("질문을 입력하세요", "")

    if st.button("질문하기") and question.strip():
        prompt = ChatPromptTemplate.from_messages([
            ("system",
             "당신은 주어진 문맥만으로 답하는 도우미입니다. "
             "모르면 모른다고 답하세요.\n\n문맥:\n{context}"),
            ("human", "{input}"),
        ])

        llm = ChatOpenAI(temperature=0,openai_api_key=openai_key)
        combine_docs_chain = create_stuff_documents_chain(llm, prompt)
        qa_chain = create_retrieval_chain(retriever, combine_docs_chain)

        with st.spinner("답변을 생성하는 중입니다..."):
            result = qa_chain.invoke({"input": question})

        st.subheader("답변")
        st.write(result["answer"])

        with st.expander("참고한 문서 보기"):
            for i, doc in enumerate(result["context"], 1):
                st.markdown(f"**[근거 {i}] {doc.metadata['page'] + 1}페이지**")
                st.write(doc.page_content)
                st.write("---")