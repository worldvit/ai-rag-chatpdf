# RAG 파이프라인 코드 해설

이 코드는 **PDF 문서를 읽고, 그 내용을 근거로 질문에 답하는 프로그램**이다. 총 60줄 남짓이지만 RAG(Retrieval-Augmented Generation, 검색증강생성)의 전 과정이 들어 있다.

---

## 전체 그림 먼저

```
[PDF] → ① 로드 → ② 분할 → ③ 임베딩 → ④ 벡터DB 저장
                                            ↓
[질문] → 임베딩 → 유사 청크 검색 ←──────────┘
              ↓
        ⑤ 프롬프트에 삽입 → ⑥ LLM → ⑦ 답변
```

①~④는 **인덱싱(준비)** 단계, 그 이후는 **질의응답(실행)** 단계다. 리눅스로 비유하면 인덱싱은 `updatedb`, 질의응답은 `locate`에 해당한다.

---

## 0. 환경변수 로드

```python
from dotenv import load_dotenv
load_dotenv()
```

프로젝트 폴더의 `.env` 파일을 읽어 `os.environ`에 넣는다. 여기서는 `OPENAI_API_KEY`가 목적이다.

**왜 맨 위인가?** 아래에서 `ChatOpenAI()`를 만들 때 키를 환경변수에서 찾는다. 그 전에 로드돼 있어야 한다.

**왜 이렇게 하는가?** API 키를 코드에 직접 쓰면 Git에 그대로 올라간다. GitHub에 키가 노출되면 봇이 몇 분 내에 수집해 도용한다. `.env`는 `.gitignore`에 넣어 커밋에서 제외한다 — Ansible의 `vault`, K8s의 `Secret`과 같은 발상이다.

---

## 1. PDF 로드

```python
def load_pdf_pages(file_path: str) -> list[Document]:
    reader = pypdf.PdfReader(file_path)
    return [
        Document(
            page_content=page.extract_text() or "",
            metadata={"source": file_path, "page": i},
        )
        for i, page in enumerate(reader.pages)
    ]
```

### 하는 일
PDF를 열어 **페이지마다 `Document` 객체 하나씩** 만든다.

### `Document`란
LangChain에서 텍스트를 다루는 표준 자료형이다. 두 부분으로 구성된다.

| 필드 | 내용 |
|------|------|
| `page_content` | 실제 텍스트 (str) |
| `metadata` | 부가 정보 (dict) |

`metadata`가 중요한 이유: 나중에 답변의 **출처를 추적**할 수 있다. "이 답은 unsu.pdf 3페이지에서 나왔습니다"라고 말할 수 있는 근거다. 로그 시스템에서 메시지 본문과 타임스탬프·호스트명을 함께 남기는 것과 같은 이치다.

### 문법 포인트

**`page.extract_text() or ""`**
`extract_text()`는 텍스트 레이어가 없으면 `None`을 반환할 수 있다. `None`이 들어가면 이후 처리에서 터진다. 파이썬의 `or`는 앞이 falsy면 뒤를 반환하므로, `None`을 빈 문자열로 안전하게 치환한다. 셸의 `${VAR:-default}`와 같은 관용구다.

**`enumerate(reader.pages)`**
페이지 객체와 함께 인덱스 `i`를 얻어 페이지 번호로 쓴다. **0부터 시작**하므로 사람에게 보여줄 땐 `i+1`로 표기해야 한다.

**타입 힌트 `-> list[Document]`**
동작에 영향은 없지만, IDE 자동완성과 협업 시 가독성에 도움이 된다.

### 왜 `PyPDFLoader`를 안 쓰는가
`langchain-community` 패키지가 sunset(지원 종료) 예정이라, 공식 문서도 `pypdf` 직접 사용을 권장한다. 의존성을 하나 줄이고 동작도 투명해진다.

```python
pages = [d for d in load_pdf_pages(file_path) if d.page_content.strip()]
```

**빈 페이지 필터링.** 표지·간지처럼 텍스트가 없는 페이지가 벡터DB에 들어가면 검색 노이즈가 된다. `.strip()`으로 공백만 있는 경우까지 걸러낸다.

---

## 2. 청크 분할

```python
text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=100)
texts = text_splitter.split_documents(pages)
```

### 왜 자르는가 — 세 가지 이유

**① 컨텍스트 한계**
LLM에 넣을 수 있는 텍스트 양은 유한하다. PDF 10페이지를 통째로 넣을 순 없다.

**② 검색 정밀도**
페이지 전체를 하나의 벡터로 만들면, 그 안의 다양한 내용이 뭉개져 "평균적인 의미"가 된다. 잘게 나눠야 특정 대목을 정확히 찾는다.

**③ 비용과 속도**
불필요한 텍스트까지 LLM에 보내면 토큰 낭비다.

### `RecursiveCharacterTextSplitter`의 동작

이름의 **Recursive(재귀적)**가 핵심이다. 구분자를 우선순위대로 시도한다.

```
1순위: "\n\n"  (문단)
2순위: "\n"    (줄)
3순위: " "     (단어)
4순위: ""      (글자)
```

먼저 문단으로 나눠본다. 조각이 500자보다 크면 그 조각을 줄 단위로 다시 나눈다. 여전히 크면 단어로... 이렇게 재귀적으로 내려간다.

**목적:** 의미 단위를 최대한 보존하면서 크기를 맞추는 것. 무조건 500자에서 칼같이 자르면 문장 중간이 끊긴다.

### 두 파라미터

**`chunk_size=500`** — 조각 하나의 최대 글자 수

너무 작으면(예: 100) 문맥이 잘려 "설렁탕이 먹고 싶다"의 앞뒤 상황을 잃는다. 너무 크면 검색 정밀도가 떨어지고 토큰이 낭비된다. 한국어 산문은 500~1000이 무난하다.

**`chunk_overlap=100`** — 인접 조각이 겹치는 글자 수

```
청크1: [0 ────────── 500]
청크2:          [400 ────────── 900]
                 └─겹침─┘
```

경계에 걸친 문장이 어느 한쪽에서는 온전히 보존되도록 하는 안전장치다. 보통 `chunk_size`의 10~20%로 잡는다.

### `split_text()` vs `split_documents()`

| 메서드 | 입력 | 출력 | metadata |
|--------|------|------|----------|
| `split_text()` | 문자열 1개 | `list[str]` | 없음 |
| `split_documents()` | `Document` 리스트 | `Document` 리스트 | **유지** |

여기서 `split_documents()`를 쓰는 이유는 **출처 정보를 잃지 않기 위해서**다. 잘린 조각들이 각자 "unsu.pdf 3페이지 출신"이라는 꼬리표를 그대로 물려받는다.

---

## 3. 임베딩 모델

```python
embeddings_model = HuggingFaceEmbeddings(
    model_name="intfloat/multilingual-e5-large",
    model_kwargs={"device": "cpu"},
    encode_kwargs={"normalize_embeddings": True},
)
```

### 임베딩이란
텍스트를 **의미를 담은 숫자 벡터**로 바꾸는 것. 이 모델은 문장 하나를 1024개의 실수로 표현한다.

```
"설렁탕이 먹고 싶다" → [0.021, -0.573, 0.184, ... ] (1024개)
```

의미가 비슷한 문장은 벡터 공간에서 **가까이** 위치한다. 이것이 키워드 검색과 결정적으로 다른 점이다.

### 각 파라미터

**`model_name="intfloat/multilingual-e5-large"`**
HuggingFace Hub의 모델 ID다. `사용자명/모델명` 형식으로, Docker Hub의 이미지 태그와 같은 구조다.

`multilingual`이 핵심이다. 100개 언어로 학습돼 **한국어를 이해**한다. 영어 전용 모델(`e5-large-v2`)을 쓰면 한국어 문서 검색이 제대로 안 된다.

**`model_kwargs={"device": "cpu"}`**
연산 장치 지정. NVIDIA GPU와 CUDA가 설치된 환경이면 `"cuda"`로 바꾸면 수 배~수십 배 빨라진다. 없으면 `"cpu"`.

**`encode_kwargs={"normalize_embeddings": True}`**
벡터의 길이를 1로 정규화한다. 방향(의미)만 남기고 크기는 통일하는 것이다.

이렇게 하면 **코사인 유사도 계산이 단순 내적으로 처리**돼 빨라지고, 문장 길이에 따른 편향도 줄어든다. 벡터 검색에서는 거의 항상 켜두는 옵션이다.

### 로컬 vs API

| | HuggingFace(로컬) | OpenAI(API) |
|---|---|---|
| 실행 위치 | 내 PC | OpenAI 서버 |
| 비용 | 무료 | 토큰당 과금 |
| 데이터 | 외부로 안 나감 | 외부 전송 |
| 준비 | 첫 실행 시 2.2GB 다운로드 | 즉시 |
| 속도(CPU) | 느림 | 빠름 |

사내 문서처럼 **외부 유출이 곤란한 데이터**를 다룰 때 로컬 임베딩은 필수 선택지가 된다.

---

## 4. 벡터스토어

```python
db = Chroma.from_documents(texts, embeddings_model)
retriever = db.as_retriever(search_kwargs={"k": 4})
```

### `from_documents()` — 한 줄에 담긴 세 가지 작업

```
① texts의 각 청크를 embeddings_model로 벡터화
② 벡터 + 원문 + metadata를 Chroma에 저장
③ 유사도 검색용 인덱스 생성
```

이 코드에서 임베딩 모델이 **실제로 돌아가는 지점**이 여기다. 27개 청크면 27번의 추론이 일어난다. 실행 시 잠시 멈추는 구간이 이 부분이다.

### `as_retriever()` — 검색기로 변환

벡터DB를 LangChain 체인이 쓸 수 있는 **Retriever 인터페이스**로 감싼다.

**`search_kwargs={"k": 4}`** — 질문 하나에 상위 **4개** 청크를 가져온다.

- `k`가 작으면: 정답 근거를 놓칠 위험
- `k`가 크면: 관련 없는 내용까지 섞여 LLM이 헷갈리고 토큰도 낭비

문서 성격에 따라 3~8 사이에서 조정한다.

> **DB 수업과 연결:** 인덱스를 만들어 조회 성능을 확보한다는 점에서 RDBMS와 같다. 다만 조건이 `WHERE name = '설렁탕'`(정확히 일치)이 아니라 **"의미가 가까운 순서로 상위 4건"**이라는 점이 다르다.

---

## 5. 프롬프트

```python
prompt = ChatPromptTemplate.from_messages([
    ("system",
     "당신은 주어진 문맥만으로 답하는 도우미입니다. "
     "모르면 모른다고 답하세요.\n\n문맥:\n{context}"),
    ("human", "{input}"),
])
```

### 두 개의 역할(role)

| 역할 | 의미 |
|------|------|
| `system` | 모델의 행동 규칙·정체성 설정 |
| `human` | 사용자의 실제 질문 |

### 두 개의 플레이스홀더

**`{context}`** — 검색된 4개 청크가 여기 삽입된다. **이름이 고정**이며, 다른 이름을 쓰면 체인이 값을 넣지 못한다.

**`{input}`** — 사용자 질문이 들어간다. 마찬가지로 `create_retrieval_chain`이 정한 이름이다.

### 시스템 프롬프트 문구의 의도

"**주어진 문맥만으로** 답하라", "**모르면 모른다고** 답하라" — 이 두 문장이 **환각(hallucination) 억제 장치**다.

이 지시가 없으면 모델은 PDF에 없는 내용도 자기 학습 지식으로 그럴듯하게 지어낸다. RAG의 존재 이유가 "출처 있는 답변"인데, 그것이 무너진다.

실무에서는 여기에 "답변 근거가 된 페이지 번호를 함께 밝혀라" 같은 지시를 추가하기도 한다.

---

## 6. 체인 구성

```python
llm = ChatOpenAI(temperature=0)
combine_docs_chain = create_stuff_documents_chain(llm, prompt)
qa_chain = create_retrieval_chain(retriever, combine_docs_chain)
```

### `temperature=0`

출력의 무작위성을 제어하는 값이다.

- `0` — 가장 확률 높은 토큰만 선택. **결정적(deterministic)**, 재현 가능
- `1` 이상 — 다양하고 창의적이지만 예측 불가

문서 기반 QA는 **정확성과 일관성**이 생명이므로 `0`이 정석이다. 창작이나 브레인스토밍이라면 높인다.

### `create_stuff_documents_chain` — 문서 조립기

**"stuff"**는 "쑤셔 넣다"라는 뜻이다. 검색된 문서를 **전부 프롬프트에 밀어 넣는** 가장 단순한 전략이다.

```
청크1 + 청크2 + 청크3 + 청크4 → {context}에 삽입 → LLM
```

**대안 전략들:**

| 전략 | 방식 | 용도 |
|------|------|------|
| `stuff` | 전부 한 번에 | 기본, 문서 적을 때 |
| `map_reduce` | 개별 요약 후 통합 | 문서 매우 많을 때 |
| `refine` | 순차적으로 답변 개선 | 정교함 필요할 때 |

문서가 컨텍스트 한계를 넘지 않는 한 `stuff`가 가장 빠르고 정확하다.

### `create_retrieval_chain` — 최종 조립

**검색기**와 **답변 생성기**를 하나로 잇는다. 완성된 체인이 하는 일:

```
질문 입력
  ↓
retriever로 관련 청크 4개 검색
  ↓
combine_docs_chain이 프롬프트 완성 + LLM 호출
  ↓
결과 반환
```

이 두 줄이 없다면 검색 → 프롬프트 조립 → LLM 호출 → 결과 파싱을 직접 코딩해야 한다. **파이프라인 추상화**라는 점에서 CI/CD 파이프라인 정의와 발상이 같다.

---

## 7. 실행

```python
question = "아내가 먹고 싶어하는 음식은 무엇이야?"
result = qa_chain.invoke({"input": question})
print(result["answer"])
```

### `.invoke()`

LangChain의 **표준 실행 메서드**다. 모든 체인·모델·리트리버가 이 인터페이스를 공유한다.

구버전의 `chain({"query": ...})`, `.run()`, `.get_relevant_documents()`는 모두 deprecated되고 `.invoke()`로 통일됐다. 인터페이스 통일 덕분에 구성요소를 자유롭게 갈아끼울 수 있다.

### 입출력 키

```python
result = qa_chain.invoke({"input": question})
```

`{"input": ...}` — 프롬프트의 `{input}`과 연결된다. 구버전 `RetrievalQA`는 `"query"`였으나 `"input"`으로 바뀌었다.

반환값은 딕셔너리다.

| 키 | 내용 |
|----|------|
| `result["input"]` | 원래 질문 |
| `result["context"]` | **검색된 청크 4개** (`Document` 리스트) |
| `result["answer"]` | 최종 답변 텍스트 |

**`result["context"]`를 꼭 확인해보라.** 답변이 이상할 때 원인이 "검색이 잘못됐는지" 아니면 "LLM이 잘못 이해했는지" 구분할 수 있는 유일한 단서다.

```python
for i, doc in enumerate(result["context"], 1):
    print(f"[근거 {i}] {doc.metadata['page']+1}p")
    print(doc.page_content[:100], "\n")
```

---

## 마지막 정리 — 이 코드의 핵심 통찰

**① RAG는 LLM에게 "커닝페이퍼"를 주는 기술이다**
모델을 재학습(fine-tuning)하지 않고도, 우리 문서의 내용을 답변에 반영시킨다. 학습에는 GPU와 수일이 필요하지만 RAG는 60줄이면 된다.

**② "설렁탕"을 찾은 것은 키워드 매칭이 아니다**
질문에 "설렁탕"이라는 단어는 없었다. 임베딩이 "아내가 먹고 싶어하는 음식"과 원문의 해당 대목을 **의미 공간에서 가깝다**고 판단한 결과다.

**③ 하이브리드 구성이 가능하다**
임베딩은 로컬(무료·비공개), LLM은 API(고성능). 이렇게 **부분별로 최적의 선택**을 조합하는 것이 실무 아키텍처의 감각이다.

**④ 각 단계가 독립적으로 교체 가능하다**

| 단계 | 대안 |
|------|------|
| 로더 | pypdf → docx, csv, 웹 크롤러 |
| 벡터DB | Chroma → Pinecone, Weaviate, pgvector |
| 임베딩 | HuggingFace → OpenAI, Cohere |
| LLM | OpenAI → Ollama(로컬), Claude |

인터페이스가 통일돼 있어 한 줄만 바꾸면 된다. **느슨한 결합(loose coupling)**이라는 소프트웨어 설계 원칙이 그대로 적용된 사례다.