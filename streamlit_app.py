"""커머스 정책 질문과 출고 전 부분 취소 배송비 확인 화면입니다."""

import os
import re
from datetime import date
from threading import Lock

import streamlit as st
from openai import APIConnectionError, APIStatusError, AuthenticationError, OpenAI

from partial_shipping import (
    COUPON, CUSTOMER, FREE_SHIPPING, PAID_SHIPPING, SELLER, calculate_partial_shipping,
)
from policy_documents import load_registry
from policy_rag import answer_question, open_collection, payment_date, sync_index

st.set_page_config(page_title="커머스 정책 검색", page_icon=":material/policy:", layout="wide")

for result_key in ("policy_response", "shipping_response"):
    st.session_state.setdefault(result_key, None)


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


def show_sources(references, registry, *, download_key):
    originals = {}
    for source in references:
        meta = source["metadata"]
        start = date.fromordinal(meta["start"]).isoformat()
        end = date.fromordinal(meta["end"]).isoformat() if meta["end"] < date.max.toordinal() else None
        period = f"{start}~{end}" if end else f"{start}부터"
        heading = meta["heading"]
        if meta["clause"] == "SHP-01":
            heading = f'{heading} · v{meta["version"]} · {period}'
        with st.expander(heading, icon=":material/description:"):
            st.caption(f'{meta["policy"]} 정책 v{meta["version"]} · {period} · {meta["locator"]}')
            # 조항 제목과 문서 정보는 따로 표시하므로 청크에서 본문만 꺼냅니다.
            st.text(source["text"].split("\n", 2)[-1])
        originals[meta["file"]] = meta["policy"]

    # 같은 문서의 조항을 여러 번 인용해도 다운로드는 한 번만 표시합니다.
    with st.container(horizontal=True):
        for name, policy in originals.items():
            try:
                original = registry[name].path.read_bytes()
            except OSError:
                st.caption(f"{policy} 원본 파일을 읽을 수 없어요.")
                continue
            st.download_button(
                f"{policy} 원본", data=original,
                file_name=name, key=f"{download_key}-{name}", on_click="ignore",
                icon=":material/download:",
            )


with st.container(horizontal_alignment="center"):
    page = st.container(width=1160, gap="medium")

with page:
    st.subheader("커머스 정책 검색")
    policy_tab, shipping_tab = st.tabs(["정책 질문", "부분 취소 배송비"])

    with policy_tab:
        st.title("어떤 정책이 궁금하세요?")
        st.caption("쿠폰, 주문 취소, 배송비의 적용 조건과 예외를 확인해요.")

        with st.form("policy_question"):
            question = st.text_area(
                "정책 질문",
                placeholder="예: 판매자 품절로 일부 취소하면 무료배송이 유지되나요?",
                max_chars=1500,
            )
            approved = st.date_input("결제 승인일 (선택)", value=None, format="YYYY.MM.DD")
            submit = st.form_submit_button("정책 확인", type="primary", width="stretch")

        if submit:
            st.session_state.policy_response = None
            question = question.strip()
            if not question:
                st.warning("정책 질문을 입력해 주세요.")
            elif not os.getenv("OPENAI_API_KEY"):
                st.info("실행 환경에 OPENAI_API_KEY를 설정한 다음 앱을 다시 실행해 주세요.")
            else:
                try:
                    effective_date = payment_date(question, approved)
                    with st.spinner("결제 승인일과 적용 정책을 확인하고 있어요."):
                        with OpenAI(timeout=45.0) as client:
                            collection, lock = index_resources()
                            with lock:
                                sources = load_registry()
                                sync_index(collection, sources, client)
                                answer, cited, _, _ = answer_question(
                                    collection, client, question, effective_date, top_k=8,
                                )
                    st.session_state.policy_response = (answer, cited, sources)
                except AuthenticationError:
                    st.error("OpenAI 인증을 확인해 주세요.")
                except APIStatusError as error:
                    st.error(f"OpenAI 요청 오류 (HTTP {error.status_code}). 모델 접근 권한과 사용량을 확인해 주세요.")
                except APIConnectionError:
                    st.error("OpenAI에 연결하지 못했습니다. 네트워크를 확인해 주세요.")
                except (OSError, ValueError, KeyError) as error:
                    st.error(f"정책 등록 또는 질문 입력을 확인해 주세요. {error}")

        if st.session_state.policy_response is not None:
            answer, cited, sources = st.session_state.policy_response
            with st.container(border=True):
                st.subheader("정책 답변")
                answer_text = readable_answer(answer.text, cited)
                if answer.status == "answered":
                    st.text(answer_text)
                elif answer.status == "need_date":
                    st.info(answer_text)
                else:
                    st.warning(answer_text)
                if cited:
                    st.markdown("**참고 정책**")
                    show_sources(cited.values(), sources, download_key="question-source")

    with shipping_tab:
        st.title("부분 취소하면 배송비가 붙나요?")
        st.caption("출고 전 부분 취소에 적용되는 기본 배송비를 확인해요.")

        form_column, result_column = st.columns(2, gap="medium")
        with form_column, st.form("partial_shipping"):
            st.subheader("주문 조건")
            shipping_approved = st.date_input("결제 승인일", value=None, format="YYYY.MM.DD")
            benefit = st.selectbox(
                "원래 배송 혜택", [COUPON, FREE_SHIPPING, PAID_SHIPPING],
                index=None, placeholder="주문에 적용된 배송 혜택을 선택해 주세요",
            )
            remaining = st.number_input(
                "남은 상품의 할인 후 금액 (원)", min_value=0, value=None,
                step=1, placeholder="예: 35000",
            )
            reason = st.segmented_control("취소 사유", [CUSTOMER, SELLER], default=CUSTOMER)
            check_shipping = st.form_submit_button("배송비 확인", type="primary", width="stretch")

        if check_shipping:
            st.session_state.shipping_response = None
            if shipping_approved is None or benefit is None or remaining is None or reason is None:
                st.session_state.shipping_response = "결제 승인일, 원래 배송 혜택, 남은 금액, 취소 사유를 모두 입력해 주세요."
            else:
                try:
                    registry = load_registry()
                    result = calculate_partial_shipping(registry, shipping_approved, benefit, remaining, reason)
                    # 다른 탭의 질문을 제출해도 마지막으로 확인한 결과를 유지합니다.
                    st.session_state.shipping_response = (result, registry)
                except (OSError, ValueError, KeyError) as error:
                    st.session_state.shipping_response = f"배송비를 확인할 수 없어요. {error}"

        with result_column, st.container(border=True):
            response = st.session_state.shipping_response
            if response is None:
                st.subheader("배송비 확인 결과")
                st.write("주문 조건을 입력하면 환불금에서 차감될 기본 배송비를 확인할 수 있어요.")
            elif isinstance(response, str):
                st.warning(response)
            else:
                result, registry = response
                st.info(f"**환불금에서 차감되는 기본 배송비**\n\n## {result.deduction:,}원")
                st.write(result.explanation)
                if result.deduction:
                    st.write(f"취소 상품의 실결제액이 {result.deduction:,}원 미만이면 상담원 확인이 필요해요.")
                st.subheader("적용 근거")
                show_sources(result.references, registry, download_key="shipping-source")
