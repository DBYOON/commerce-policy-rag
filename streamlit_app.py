"""커머스 정책 문서에 질문하고 답변의 원문을 확인하는 화면입니다."""

import os
import re
from threading import Lock

import streamlit as st
from openai import APIConnectionError, APIStatusError, AuthenticationError, OpenAI

from policy_documents import load_registry
from policy_rag import answer_question, open_collection, payment_date, sync_index

st.set_page_config(page_title="커머스 정책 검색", page_icon=":material/policy:")
st.title("커머스 정책 검색")
st.caption("가상 정책 문서에서 쿠폰, 주문 취소, 배송비의 적용 조건과 예외를 확인하세요.")


@st.cache_resource
def index_resources():
    # 같은 Streamlit 프로세스에서 등록과 검색이 겹쳐 인덱스를 읽는 일을 막습니다.
    return open_collection(), Lock()


def readable_answer(text, cited):
    # 모델이 본문에 내부 번호를 쓴 경우 독자가 원문에서 찾을 수 있는 제목으로 바꿉니다.
    titles = {key: source["metadata"]["heading"] for key, source in cited.items()}
    for source in cited.values():
        meta = source["metadata"]
        if meta["clause"]:
            titles[meta["clause"]] = meta["heading"]
    if not titles:
        return text
    codes = "|".join(re.escape(key) for key in sorted(titles, key=len, reverse=True))
    return re.sub(rf"(?<![A-Za-z0-9_-])(?:{codes})(?![A-Za-z0-9_-])",
                  lambda match: titles[match[0]], text)


with st.form("policy_question"):
    question = st.text_area(
        "정책 질문",
        placeholder="예: 2026년 12월 16일에 결제한 주문을 일부 취소하면 배송비가 다시 붙나요?",
        max_chars=1500,
    )
    approved = st.date_input("결제 승인일 (선택)", value=None)
    submit = st.form_submit_button("정책 확인", type="primary")

if submit:
    question = question.strip()
    if not question:
        st.warning("정책 질문을 입력해 주세요.")
        st.stop()
    if not os.getenv("OPENAI_API_KEY"):
        st.info("실행 환경에 OPENAI_API_KEY를 설정한 다음 앱을 다시 실행해 주세요.")
        st.stop()

    try:
        effective_date = payment_date(question, approved)
        with st.spinner("정책을 등록하고 관련 조항을 확인하는 중입니다."):
            with OpenAI(timeout=45.0) as client:
                collection, lock = index_resources()
                with lock:
                    sources = load_registry()
                    sync_index(collection, sources, client)
                    answer, cited, _, _ = answer_question(
                        collection, client, question, effective_date, top_k=8,
                    )
    except AuthenticationError:
        st.error("OpenAI 인증을 확인해 주세요.")
        st.stop()
    except APIStatusError as error:
        st.error(f"OpenAI 요청 오류 (HTTP {error.status_code}). 모델 접근 권한과 사용량을 확인해 주세요.")
        st.stop()
    except APIConnectionError:
        st.error("OpenAI에 연결하지 못했습니다. 네트워크를 확인해 주세요.")
        st.stop()
    except (OSError, ValueError, KeyError) as error:
        st.error(f"정책 등록 또는 질문 입력을 확인해 주세요. {error}")
        st.stop()

    answer_text = readable_answer(answer.text, cited)
    if answer.status == "answered":
        st.subheader("정책 답변")
        st.text(answer_text)
    else:
        st.warning(answer_text)
    if cited:
        with st.expander("참고 정책 보기"):
            originals = {}
            for source in cited.values():
                meta = source["metadata"]
                st.markdown(f'**{meta["heading"]}**')
                # 조항 제목은 위에 표시하므로 인덱스에 저장된 앞 두 줄을 제외합니다.
                st.text(source["text"].split("\n", 2)[-1])
                originals[meta["file"]] = meta["policy"]
            # 한 문서에서 여러 조항을 인용해도 원본 다운로드는 한 번만 표시합니다.
            for name, policy in originals.items():
                st.download_button(
                    f"{policy} 원본 다운로드", data=sources[name].path.read_bytes(),
                    file_name=name, key=f"source-{name}", on_click="ignore",
                )
