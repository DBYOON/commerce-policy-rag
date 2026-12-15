"""질문을 제출하고 답변과 확인된 원문 출처를 함께 보여준다."""

import streamlit as st
from openai import OpenAIError

from config import DEFAULT_TOP_K
from rag.embedding import KURE
from rag.generator import generate_answer
from rag.retriever import retrieve
from ui.sources import show_source
from rag.vectorstore import read_index


def show_chat() -> None:
    index = read_index()
    if index is None:
        st.info("검색 테스트 탭에서 ‘검색 준비’를 눌러 주세요.")
    with st.form("policy-question"):
        question = st.text_input(
            "어떤 정책을 확인하고 싶으세요?",
            placeholder="쿠폰을 쓴 주문을 부분 취소하면 배송비가 어떻게 되나요?",
        )
        submitted = st.form_submit_button("정책 확인", type="primary", disabled=index is None)
    if submitted and question.strip():
        for key in ("main_search", "main_answer", "search_test_results"):
            st.session_state.pop(key, None)
        st.session_state.last_question = question.strip()
        try:
            with st.spinner("관련 정책을 찾고 있어요."):
                result = retrieve(question, DEFAULT_TOP_K, index, KURE)
            st.session_state.main_search = result
            with st.spinner("확인한 정책으로 답변을 정리하고 있어요."):
                st.session_state.main_answer = generate_answer(result)
        except ValueError as error:
            st.warning(str(error))
        except ModuleNotFoundError:
            st.error("KURE-v1 실행에 필요한 패키지를 설치해 주세요.")
        except (OpenAIError, OSError, RuntimeError):
            st.error("모델 또는 검색 서비스에 연결하지 못했어요. 연결 상태를 확인해 주세요.")
    elif submitted:
        st.warning("정책 질문을 입력해 주세요.")

    result = st.session_state.get("main_search")
    if result is None or index is None or result.index_version != index.version:
        return
    answer = st.session_state.get("main_answer")
    answer_col, source_col = st.columns([3, 2], gap="large")
    with answer_col:
        st.subheader("정책 답변")
        if answer is None:
            st.info("현재 검색 근거를 확인할 수 있어요.")
        elif answer.response.status == "answered":
            st.markdown(answer.response.answer)
        else:
            title = "근거가 부족해요" if answer.response.status == "insufficient" else "정책이 충돌해요"
            st.warning(f"**{title}**\n\n{answer.response.answer}")
        st.caption(f"정책 검색 {result.elapsed:.2f}초" + (f" · 답변 생성 {answer.elapsed:.2f}초" if answer else ""))
    with source_col:
        if answer and answer.citations:
            st.subheader("답변에 인용한 조항")
            for chunk in answer.citations:
                show_source(chunk, section="cited", download=True)
        with st.expander(f"검색 근거 {len(result.hits)}개"):
            for rank, hit in enumerate(result.hits, 1):
                show_source(hit.chunk, section="retrieved", rank=rank)
