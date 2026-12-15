"""커머스 정책 검색 및 버전 관리 대시보드."""

from pathlib import Path

import streamlit as st

from rag.catalog import ensure_current, today
from ui.chat import show_chat
from ui.comparison import show_comparison
from ui.documents import show_catalog

logo = (Path(__file__).parent / "ui" / "rag-monogram.svg").read_text(encoding="utf-8")
st.set_page_config(page_title="커머스 정책", page_icon=logo, layout="wide",
                   initial_sidebar_state="expanded")


@st.fragment(run_every="30s")
def watch_date(rendered_day):
    # 열린 화면도 한국 날짜가 바뀌면 새 버전으로 전환한다.
    if today() != rendered_day:
        st.rerun()


st.html(Path(__file__).parent / "ui" / "dashboard.css")

day = today()
try:
    current = ensure_current()
except Exception as error:
    st.error(f"현행 정책을 검색에 반영하지 못했습니다. {error}")
    if st.button("다시 확인"):
        st.rerun()
    st.stop()
watch_date(day)
if show_catalog(current) == "search":
    with st.container(border=True, key="workspace_panel"):
        chat_tab, comparison_tab = st.tabs(["정책 질의응답", "검색 테스트"])
        with chat_tab:
            show_chat()
        with comparison_tab:
            show_comparison()
