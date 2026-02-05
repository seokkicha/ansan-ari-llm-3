import streamlit as st  # Streamlit 웹 프레임워크 라이브러리 임포트 (웹 UI 제작용)
import time  # 시간 지연 및 실행 시간 측정을 위한 라이브러리 임포트
import json  # 데이터 저장 및 전송을 위한 JSON 형식 처리 라이브러리 임포트
import os  # 운영체제 상호작용 및 파일 경로 관리를 위한 라이브러리 임포트
import warnings  # 실행 중 불필요한 경고 메시지를 필터링하기 위한 라이브러리 임포트
from datetime import datetime  # 현재 날짜 및 시간 정보를 생성하기 위한 모듈 임포트
from collections import Counter  # 리스트 내 요소의 빈도수를 계산하기 위한 라이브러리 (트렌드 분석용)

# [필독] 56줄 허깅 페이스에서 토큰을 발급받아서 바꿔주셔야 합니다 !!
# 실행 명령어 주석 : 터미널에서 해당 파일을 실행하는 방법 명시
# 실행 명령어 : >> python -m streamlit run "ARI_AI_Chatbot_v1.2.py"  <<

# [설정] Pydantic 라이브러리 버전 차이로 발생하는 사용자 경고 메시지를 화면에서 제외
warnings.filterwarnings("ignore", category=UserWarning, module="pydantic")

# RAG(Retrieval-Augmented Generation) 시스템 구현을 위한 LangChain 라이브러리 모음
from langchain_huggingface import HuggingFaceEmbeddings  # 문장을 수치화(벡터화)하는 임베딩 모델 로드용
from langchain_community.vectorstores import FAISS  # 벡터 데이터베이스(FAISS) 검색 및 관리용
from langchain_huggingface import HuggingFaceEndpoint, ChatHuggingFace  # 허깅페이스 기반 LLM 서버 연결 및 채팅 인터페이스용
from langchain_core.prompts import ChatPromptTemplate  # AI에게 전달할 페르소나 및 질문 템플릿 설계용
from langchain_core.output_parsers import StrOutputParser  # AI의 응답 결과물에서 텍스트만 깔끔하게 추출하는 용도
from langchain_core.runnables import RunnablePassthrough  # 데이터를 가공 없이 다음 단계로 전달하는 파이프라인 구성용

# [1] Streamlit 웹 페이지 기본 레이아웃 및 제목 설정
st.set_page_config(page_title="안산시 행정 도우미 ARI", layout="wide")  # 브라우저 탭 제목 설정 및 화면 너비를 넓게 지정

# [2] CSS 스타일 정의 (Markdown을 활용해 웹 디자인 커스터마이징)
st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Pretendard:wght@400;600;800&display=swap'); /* 가독성 높은 폰트 로드 */
    html, body, [class*="css"] { font-family: 'Pretendard', sans-serif; } /* 앱 전체 폰트 적용 */
    .stApp { background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%); } /* 배경에 부드러운 그라데이션 적용 */
    .header-container { 
        background: linear-gradient(135deg, #003366 0%, #004080 100%); 
        padding: 2rem; border-radius: 0 0 20px 20px; 
        box-shadow: 0 4px 20px rgba(0,51,102,0.3); margin-bottom: 2rem; text-align: center;
    } /* 상단 헤더의 색상, 여백, 그림자 효과 정의 */
    .main-header { font-size: 2.5rem; font-weight: 800; color: white; margin-bottom: 10px; text-shadow: 2px 2px 4px rgba(0,0,0,0.2); } /* 메인 타이틀 강조 스타일 */
    .sub-header { color: #e0e7ff; font-size: 1.1rem; } /* 서브 타이틀 색상 및 크기 정의 */
    .stExpander { border: 2px solid #003366 !important; background: white !important; border-radius: 12px !important; } /* 아코디언 박스 디자인 */
    .stChatMessage { max-width: 900px; margin: 0 auto 1.5rem auto !important; border-radius: 15px !important; box-shadow: 0 2px 8px rgba(0,0,0,0.08) !important; } /* 말풍선 박스 스타일 */
    .source-info { background: #f0f4f8; padding: 1rem; border-radius: 8px; margin-top: 1rem; border-left: 3px solid #0066cc; } /* 근거 자료 표시 박스 디자인 */
    .footer-spacer { height: 120px; } /* 페이지 최하단 여백 */
    section[data-testid="stSidebar"] { background: linear-gradient(180deg, #f8f9fa 0%, #e9ecef 100%); } /* 사이드바 배경 스타일 */
    .feedback-btn { border: 1px solid #e0e0e0; border-radius: 20px; padding: 5px 15px; margin-right: 10px; font-size: 0.8rem; } /* 피드백 버튼 스타일 */
    </style>
    """, unsafe_allow_html=True)  # HTML 태그 사용 허용 설정

# [수정됨] RAG 엔진 초기화 함수 (데이터 재로딩 방지를 위해 캐싱 처리)
@st.cache_resource(show_spinner=False)  # 리소스를 메모리에 유지하여 페이지 새로고침 시에도 다시 로드하지 않음
def initialize_rag_system():
    model_name = "jhgan/ko-sroberta-multitask"  # 한국어 문장 임베딩에 특화된 모델 경로
    embeddings = HuggingFaceEmbeddings(model_name=model_name)  # 임베딩 모델 인스턴스 생성
    # 로컬 경로에 저장된 FAISS 인덱스 파일을 불러옴 (조례 데이터베이스 로드)
    vector_db = FAISS.load_local("ansan_ordinance_index", embeddings, allow_dangerous_deserialization=True)
    
    hf_token = st.secrets["HF_TOKEN"]  # 허깅페이스 API 사용을 위한 인증 토큰
    repo_id = "google/gemma-2-9b-it"  # 사용할 구글 Gemma-2 모델의 리포지토리 ID
    
    # 허깅페이스 엔드포인트를 통해 LLM 모델 서버와 연결 설정
    raw_llm = HuggingFaceEndpoint(
        repo_id=repo_id, huggingfacehub_api_token=hf_token,
        temperature=0.1, max_new_tokens=1024, timeout=300, task="conversational"
    )
    llm = ChatHuggingFace(llm=raw_llm)  # LLM을 대화형 인터페이스(Chat) 형식으로 래핑
    
    # AI의 가이드라인과 답변 형식을 정의하는 시스템 프롬프트 작성
    system_prompt = """당신은 안산 행정 조례 전문 상담 AI '아리(ARI)'입니다. 
제공된 조례 문맥(Context)만을 근거로 정확하게 답변하세요.
Context: {context}
질문: {question}
답변 형식: 핵심 답변 -> 상세 설명 -> [근거 조례] -> [담당부서]"""
    
    prompt = ChatPromptTemplate.from_template(system_prompt)  # 설계한 프롬프트를 템플릿 객체로 변환
    # 검색된 정보(Context)와 질문(Question)을 받아 최종 답변을 생성하는 파이프라인 체인 구성
    chain = ({"context": RunnablePassthrough(), "question": RunnablePassthrough()} | prompt | llm | StrOutputParser())
    return chain, vector_db  # 생성된 엔진 체인과 벡터 DB 객체 반환

# 사용자가 메시지를 보냈을 때 채팅창 최하단으로 부드럽게 스크롤하는 JavaScript 함수
def scroll_to_bottom():
    st.components.v1.html("<script>var mainSection = window.parent.document.querySelector('section.main'); mainSection.scrollTo({ top: mainSection.scrollHeight, behavior: 'smooth' });</script>", height=0)

# [3] 세션 상태 초기화 (페이지 새로고침 시에도 변수 값이 유지되도록 설정)
if "messages" not in st.session_state: st.session_state.messages = []  # 대화 내역(역할, 내용) 저장용 리스트
if "search_history" not in st.session_state: st.session_state.search_history = []  # 검색어와 시간을 저장하는 기록용 리스트
if "current_k" not in st.session_state: st.session_state.current_k = 5  # 기본적으로 검색할 문서의 개수 설정
if "pending_docs" not in st.session_state: st.session_state.pending_docs = []   # 검색 결과로 얻은 조례 리스트 임시 보관함
if "active_query" not in st.session_state: st.session_state.active_query = ""  # 현재 처리 중인 질문 텍스트
if "shown_titles" not in st.session_state: st.session_state.shown_titles = set() # 중복 출력을 방지하기 위해 노출된 조례 제목 저장

# [4] 사이드바 메뉴 구성
with st.sidebar:
    st.markdown("### **안산시 행정 도우미 ARI**")  # 사이드바 메인 타이틀
    st.caption("## ARI v1.2")  # 현재 시스템 버전 정보 표시
    st.divider() # 시각적 구분을 위한 수평선
    
    # 검색된 기록을 바탕으로 실시간 인기 검색 키워드 분석 및 표시
    with st.expander(" 실시간 검색 트렌드", expanded=True):
        if st.session_state.search_history:
            words = [h['query'] for h in st.session_state.search_history]  # 모든 질문 텍스트 수집
            counts = Counter(words).most_common(5)  # 가장 빈번하게 등장한 질문 5개 선정
            st.write("Top 5 인기 검색어")
            for rank, (word, count) in enumerate(counts, 1):
                st.markdown(f"**{rank}. {word}** <span style='color:gray; font-size:0.8em;'>({count}회)</span>", unsafe_allow_html=True)
        else:
            st.caption("아직 데이터가 충분하지 않습니다.") # 데이터가 없을 때의 안내 문구

    # 과거에 사용자가 검색했던 기록 리스트 표시
    with st.expander("  최근 검색 기록"):
        if st.session_state.search_history:
            for h in reversed(st.session_state.search_history[-10:]):  # 최근 10개의 기록만 역순(최신순)으로 표시
                st.caption(f"{h['time']} - {h['query'][:15]}...") # 시간과 질문의 앞부분 노출
                
    # 답변의 스타일이나 텍스트 크기 등 개인화 설정 기능
    with st.expander("  답변 설정", expanded=False):
        ans_style = st.radio("답변 형식", ["표준형 (상세 설명)", "요약형 (핵심만)", "공문 형식"])  # 답변 문체 선택
        include_contact = st.checkbox("담당부서 연락처 포함", value=True)  # 연락처 노출 여부 선택
        font_size = st.slider("텍스트 크기", 1, 30, 15)  # 슬라이더로 폰트 크기 동적 조절
        st.markdown(f"<style>.stMarkdown p {{ font-size: {font_size}px !important; }}</style>", unsafe_allow_html=True) # 선택된 크기 CSS 적용

    # 저장된 세션 데이터를 JSON으로 다운로드하거나 초기화하는 관리 도구
    with st.expander("  데이터 관리"):
        chat_json = json.dumps(st.session_state.messages, ensure_ascii=False, indent=2)  # 전체 대화 내역을 JSON 문자열로 변환
        st.download_button(" 대화 내역 다운로드 (JSON)", chat_json, file_name="안산시_상담기록.json", use_container_width=True)
        if st.button(" 전체 초기화", use_container_width=True):  # 버튼 클릭 시 모든 세션 변수 리셋
            st.session_state.messages = []; st.session_state.search_history = []; st.session_state.pending_docs = []; st.session_state.shown_titles = set(); st.rerun()

# [5] 메인 웹 화면 상단 헤더 출력
st.markdown('<div class="header-container"><p class="main-header"> 안산시 행정 도우미 ARI</p><p class="sub-header">조례·규칙·법령 전문 검색 | 공무원·시민 통합 상담 서비스</p></div>', unsafe_allow_html=True)

# [6] 퀵 메뉴 (사용자가 클릭 한 번으로 바로 질문할 수 있는 버튼 모음)
st.write("#### **자주 찾는 행정 업무**")
q_cols = st.columns(5)  # 한 줄에 5개의 버튼을 배치하기 위해 컬럼 분할
menu_items = ["민원 접수 절차", "인허가 신청 방법", "지원금 신청 자격", "폐기물 배출 기준", "행정 이용 방법"]
selected_prompt = None  # 클릭된 버튼의 값을 임시로 담을 변수
for i, val in enumerate(menu_items):
    with q_cols[i]:
        if st.button(val, key=f"btn_{i}", use_container_width=True): selected_prompt = val  # 클릭 시 해당 텍스트를 질문으로 설정

st.divider()  # 퀵 메뉴와 대화 영역 사이의 구분선

# [7] 저장된 모든 대화 메시지를 루프를 돌며 순차적으로 화면에 출력
for idx, message in enumerate(st.session_state.messages):
    with st.chat_message(message["role"]):  # 'user' 또는 'assistant' 역할에 맞춰 아이콘 및 배경 자동 생성
        st.markdown(message["content"], unsafe_allow_html=True)  # 메시지 내용 렌더링 (HTML 포함)
        
        if message["role"] == "assistant":  # AI가 보낸 메시지인 경우 추가 기능 버튼 표시
            with st.expander(" 답변 복사하기"): st.code(message["content"], language=None)  # 복사를 위해 원본 텍스트 노출
            
            # 사용자의 만족도를 확인하는 좋아요/싫어요 피드백 기능
            feedback_status = message.get("feedback", None)
            if feedback_status is None: # 아직 피드백을 주지 않은 경우
                col_f1, col_f2, col_dummy = st.columns([1, 1, 8]) # 레이아웃 정렬용 컬럼
                with col_f1:
                    if st.button("👍", key=f"thumb_up_{idx}"):
                        st.session_state.messages[idx]["feedback"] = "positive" # 긍정 피드백 기록
                        st.toast("소중한 의견 감사합니다 !") # 알림 메시지 팝업
                        st.rerun() # 상태 업데이트를 위해 페이지 재실행
                with col_f2:
                    if st.button("👎", key=f"thumb_down_{idx}"):
                        st.session_state.messages[idx]["feedback"] = "negative" # 부정 피드백 기록
                        st.toast("소중한 의견 감사합니다 !")
                        st.rerun()
            else:
                st.caption("소중한 의견 감사합니다 !")  # 이미 응답한 경우 감사의 말 표시

# [8] 하단 채팅 입력창 생성 및 입력 데이터 처리 로직
user_input = st.chat_input(" 조례, 규칙, 행정 절차 등 궁금하신 내용을 입력해주세요.")
query = selected_prompt if selected_prompt else user_input  # 퀵 메뉴 클릭 버튼이나 입력창 텍스트 중 하나를 질문으로 결정

if query: # 질문이 존재하는 경우
    st.session_state.active_query = query  # 현재 질문을 세션에 고정
    st.session_state.current_k = 5  # 검색할 조례 개수 초기화
    st.session_state.shown_titles = set() # 새 질문 시 중복 필터 세트 초기화
    st.session_state.search_history.append({"time": datetime.now().strftime("%H:%M"), "query": query})  # 로그에 추가
    st.session_state.messages.append({"role": "user", "content": query})  # 사용자 질문을 대화 리스트에 추가
    
    with st.chat_message("user"): st.markdown(query)  # 화면에 사용자 질문 즉시 노출

    # 단순 인사말 여부를 판별하여 불필요한 DB 조회를 방지하는 로직
    greetings = ["안녕", "안녕하세요", "반가워", "하이", "hi", "hello", "누구니", "뭐하니", "ㅎㅇ", "하이요", "반갑습니다"]
    is_greeting = any(greet in query.replace(" ", "") for greet in greetings)  # 공백 제거 후 인사말 포함 체크

    if is_greeting:
        # 질문이 단순 인사일 경우 미리 준비된 답변을 대화 리스트에 넣고 화면 갱신
        greeting_res = "안녕하세요! 안산시 행정 조례 서비스 아리(ARI)입니다. 무엇을 도와드릴까요? 궁금하신 조례나 행정 절차를 입력해 주세요."
        st.session_state.messages.append({"role": "assistant", "content": greeting_res, "feedback": "greeting"})
        st.rerun()  
    else:
        # 질문이 행정 관련 문의인 경우 RAG 시스템을 통해 실제 조례 검색 시작
        with st.spinner(" 요청하신 관련 조례를 찾고 있습니다."):
            rag_engine, vector_db = initialize_rag_system() # 검색 엔진 로드
            # 벡터 DB에서 유사한 문서를 20개 검색 후 가공
            raw_docs = vector_db.as_retriever(search_kwargs={"k": 20}).invoke(query)
            st.session_state.pending_docs = [] # 검색 결과 리스트 초기화
            for d in raw_docs:
                title = d.metadata.get('title', '정보 없음') # 조례 제목 추출
                if title not in st.session_state.shown_titles: # 중복되지 않은 제목인 경우에만 추가
                    st.session_state.pending_docs.append(d) # 보관함에 추가
                    st.session_state.shown_titles.add(title) # 노출 기록에 추가
                if len(st.session_state.pending_docs) >= 5: break # 상위 5개만 확보되면 루프 종료
        st.rerun()  # 확보된 조례 리스트를 버튼으로 보여주기 위해 페이지 재실행

# [9] 검색된 조례 리스트를 사용자에게 보여주고 선택을 유도하는 로직
if st.session_state.pending_docs: # 검색된 문서가 존재하는 경우
    with st.chat_message("assistant"): # AI의 말풍선 생성
        st.write(f" **'{st.session_state.active_query}' 관련 조례 {len(st.session_state.pending_docs)}건을 찾았습니다. 상세 내용을 확인하실 조례를 선택해 주세요:**")
        
        # 검색된 각 조례를 클릭 가능한 버튼으로 생성
        for idx, doc in enumerate(st.session_state.pending_docs):
            title = doc.metadata.get('title', '관련 조례')  # 조례의 실제 이름
            dept = doc.metadata.get('dept', '부서 확인 필요')  # 담당 부서 정보
            
            if st.button(f" {title} ({dept})", key=f"sel_{idx}", use_container_width=True): # 버튼 클릭 시
                with st.spinner(f"[{title}] 에 대한 조례를 분석 중입니다."):
                    rag_engine, _ = initialize_rag_system() # LLM 체인 로드
                    prompt_q = st.session_state.active_query # 원본 질문 가져오기
                    # 사이드바에서 설정한 답변 스타일에 따라 질문 텍스트 보강 (프롬프트 엔지니어링)
                    if ans_style == "요약형 (핵심만)": prompt_q += "\n(핵심만 3줄 요약해줘)"
                    elif ans_style == "공문 형식": prompt_q += "\n(공문서 양식으로 작성해줘)"
                    
                    # 선택된 특정 조례 본문을 Context로 삼아 AI가 답변 생성
                    answer = rag_engine.invoke({"context": doc.page_content, "question": prompt_q})
                    source_contact = doc.metadata.get('contact', '정보 없음')  # 조례 담당자 연락처 정보
                    
                    # 최종 결과물을 보기 좋게 HTML로 조립
                    final_res = f"""**상세 답변:**\n\n{answer}\n\n---\n<div class="source-info">
                    <b>근거 조례:</b> {title} <br>
                    <b>담당 부서:</b> {dept} <br>
                    {"<b>연락처:</b> " + source_contact if include_contact else ""}</div>"""
                    
                    st.session_state.messages.append({"role": "assistant", "content": final_res, "feedback": None}) # 답변 저장
                    st.session_state.pending_docs = []  # 선택이 끝났으므로 보관함 비우기
                    st.rerun() # 결과 출력을 위해 재실행
        
        # 표시된 조례 중 원하는 내용이 없을 때 범위를 늘려 추가 검색하는 버튼
        if len(st.session_state.shown_titles) < 100: # 최대 100개까지만 확장 허용
            if st.button("➕ 원하는 조례가 없나요? 검색 결과 더보기", use_container_width=True):
                st.session_state.current_k += 10  # 검색 깊이 증가
                with st.spinner(f"새로운 관련 조례를 확장 검색 중입니다..."):
                    _, vector_db = initialize_rag_system()
                    # 훨씬 넓은 범위(k+20)에서 재검색 후 기존에 안 보여준 조례만 추출
                    expanded_docs = vector_db.as_retriever(search_kwargs={"k": st.session_state.current_k + 20}).invoke(st.session_state.active_query)
                    new_added = 0
                    for d in expanded_docs:
                        title = d.metadata.get('title', '정보 없음')
                        if title not in st.session_state.shown_titles: # 완전 새로운 제목만 선정
                            st.session_state.pending_docs.append(d) # 보관함에 추가
                            st.session_state.shown_titles.add(title) # 노출 기록 업데이트
                            new_added += 1
                        if new_added >= 5: break # 5개만 더 추가하고 종료
                st.rerun() # 새 리스트 노출을 위해 재실행

scroll_to_bottom()  # 모든 처리가 끝난 후 채팅창 하단으로 화면 이동

# [10] 웹 페이지 최하단 푸터 영역 (법적 고지 및 저작권 표시)
st.markdown('<div class="footer-spacer"></div>', unsafe_allow_html=True) # 콘텐츠와 푸터 사이 간격
st.markdown("""
<div style="text-align: center; color: #64748b; padding: 2rem;  border-radius: 10px; margin-top: 2rem;">
    <p style="margin: 0; font-size: 0.9rem;">
          <strong>안산시 행정 도우미 ARI</strong>
    </p>
    <p style="margin: 0.8rem 0 0 0; font-size: 0.8rem; color: #94a3b8;">
        본 시스템은 안산시 공식 조례를 기반으로 답변하나, 법적 효력을 갖는 최종 판단은 담당부서에 문의하시기 바랍니다.
    </p>
</div>
""", unsafe_allow_html=True) # HTML을 통한 푸터 디자인 렌더링