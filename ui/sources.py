"""검색과 답변에서 같은 조항을 같은 이름과 출처로 표시한다."""

import re

import streamlit as st

from config import POLICY_DIR
from rag.catalog import catalog_token
from rag.splitter import PolicyChunk
from ui.documents import documents_for_revision


def literal(value: str) -> str:
    # 업로드한 문서의 제목과 파일명이 마크다운 링크나 강조로 해석되지 않게 한다.
    return re.sub(r"([^\w\s])", r"\\\1", value)


def clause_label(chunk: PolicyChunk) -> str:
    return f"{chunk.policy_title} · 조항 번호 {chunk.policy_id}"


def show_source(chunk: PolicyChunk, *, section: str, rank: int | None = None, required=False, download=False) -> None:
    documents = documents_for_revision(catalog_token(POLICY_DIR))
    doc = next((doc for doc in documents if doc.source == chunk.source), None)
    page = str(chunk.page) if chunk.page == chunk.page_end else f"{chunk.page}–{chunk.page_end}"
    with st.container(border=True, key=f"section_{section}_{chunk.chunk_id}"):
        with st.container(horizontal=True):
            if rank is not None:
                st.badge(f"검색 순위 {rank}위", color="blue")
            if required:
                st.badge("필수 근거", color="green")
            st.badge(f"조항 번호 {chunk.policy_id}", color="gray")
        st.markdown(f"**조항명　{literal(chunk.policy_title)}**")
        title = doc.title if doc else chunk.source
        st.markdown(f":material/description: **원본 문서**　{literal(title)}　·　{page}쪽")
        st.markdown(f"**문서 버전**　{literal(chunk.version)}　·　**적용일**　{chunk.effective_date}")
        with st.expander("조항 본문 보기"):
            st.text(chunk.text.split("\n", maxsplit=1)[-1])
            st.text(f"원본 PDF 파일　{chunk.source}")
        if download:
            path = POLICY_DIR / chunk.source
            if path.is_file():
                st.download_button("원본 PDF 다운로드", path.read_bytes(), path.name, "application/pdf",
                                   key=f"pdf-{chunk.chunk_id}", on_click="ignore")
