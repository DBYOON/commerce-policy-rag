"""검색에 사용하는 정책 원문, 버전 이력과 업로드 확인 화면."""

import hashlib
from pathlib import Path
from uuid import uuid4

import streamlit as st

from config import POLICY_DIR
from rag.catalog import catalog_token, changes, confirm, preview_pdf, today
from rag.embedding import OPENAI_SMALL
from rag.loader import load_policy_documents
from rag.splitter import active_documents


@st.cache_data(show_spinner=False, max_entries=4)
def documents_for_revision(revision):
    return load_policy_documents(POLICY_DIR)


def navigate(view, doc_id=None):
    st.session_state.policy_view = view
    st.session_state.selected_document = doc_id
    st.session_state.pop("upload_review", None)


def show_catalog(index):
    token = catalog_token(POLICY_DIR)
    docs = documents_for_revision(token)
    day = today()
    active = active_documents(docs, day)
    pending = sorted((d for d in docs if d.status == "published" and d.effective_date > day),
                     key=lambda d: d.effective_date)
    view = st.session_state.get("policy_view", "search")
    with st.sidebar:
        st.image(Path(__file__).with_name("rag-monogram.svg").read_text(encoding="utf-8"),
                 width=57, caption=None)
        with st.container(key="policy_navigation"):
            for target, label, icon in (
                ("search", "대시보드", "dashboard"),
                ("policies", "사용중인 정책", "folder_open"),
                ("upload", "정책 업로드", "upload_file"),
            ):
                selected = target == view or (view == "document" and target == "policies")
                st.button(label, icon=f":material/{icon}:", width="stretch",
                          type="primary" if selected else "secondary",
                          key=f"nav-{target}", on_click=navigate, args=(target,))
    if view == "search":
        st.title("정책 대시보드")
        cols = st.columns(3)
        for col, (key, title, value, icon) in zip(cols, (
            ("active", "사용중인 정책", len(active) if index else 0, "folder_open"),
            ("clauses", "검색 대상 조항", sum(len(d.policies) for d in active.values()) if index else 0, "article"),
            ("scheduled", "적용 예정 버전", len(pending), "event"),
        )):
            with col.container(border=True, key=f"summary_{key}"):
                st.markdown(f":material/{icon}:　{title}")
                st.markdown(f"**{value}개**")
    if view == "policies":
        st.title("사용중인 정책")
        if not index:
            st.info("대시보드의 검색 테스트에서 검색 준비를 실행해 주세요.")
        elif not active:
            st.info("현재 적용 중인 정책이 없습니다.")
        else:
            cols = st.columns(2)
            for i, doc in enumerate(sorted(active.values(), key=lambda d: d.title)):
                with cols[i % 2].container(border=True, key=f"policy_card_{doc.document_id}"):
                    st.markdown(f":material/description:　**{doc.title}**")
                    st.write(f"버전 {doc.version}　·　조항 {len(doc.policies)}개")
                    st.caption(f"적용일 {doc.effective_date}")
                    st.button("정책 상세 보기", key=f"doc-{doc.document_id}", on_click=navigate,
                              args=("document", doc.document_id))
        if pending:
            with st.container(border=True, key="section_pending"):
                st.subheader("적용 예정 정책")
                for doc in pending:
                    st.button(f"{doc.title} v{doc.version} · {doc.effective_date}", icon=":material/event:",
                              key=f"pending-{doc.source}", on_click=navigate, args=("document", doc.document_id))
    if msg := st.session_state.pop("catalog_notice", None):
        st.success(msg)
    if view == "document":
        key = st.session_state.selected_document
        versions = sorted((d for d in docs if d.document_id == key), key=lambda d: d.effective_date, reverse=True)
        st.title((active.get(key) or versions[0]).title)
        def label(d):
            if d == active.get(key):
                status = "사용 중" if index else "인덱스 미구축"
            elif d in pending:
                status = "적용 예정"
            else:
                status = "이전 버전"
            return f"버전 {d.version} · {status} · 적용일 {d.effective_date}"
        with st.container(border=True, key="workspace_panel"):
            doc = st.selectbox("버전 이력", versions, format_func=label, key=f"history-{key}",
                               index=versions.index(active[key]) if key in active else 0)
            st.subheader("문서에 포함된 조항")
            st.dataframe([{"조항명": p.policy_title, "조항 번호": p.policy_id,
                           "원본 페이지": f"{p.page}쪽" if p.page == p.page_end else f"{p.page}–{p.page_end}쪽"}
                          for p in doc.policies], hide_index=True, width="stretch")
            st.text(f"원본 PDF 파일　{doc.source}")
            st.download_button("원본 PDF 다운로드", (POLICY_DIR/doc.source).read_bytes(),
                               file_name=f"{doc.title}_v{doc.version}.pdf", mime="application/pdf")
    if view == "upload":
        st.title("정책 업로드")
        with st.container(border=True, key="workspace_panel"):
            show_upload(docs, token, index)
    return view


def show_upload(docs, token, index):
    mode = st.radio("등록 유형", ["기존 문서의 새 버전", "새 문서"], horizontal=True)
    latest = {d.document_id: d for d in sorted(docs, key=lambda d: d.effective_date)}
    if mode == "새 문서":
        doc_id = st.session_state.setdefault("new_document_id", "DOC-" + uuid4().hex[:12])
        title = st.text_input("문서명").strip()
        kind = st.text_input("정책 유형").strip()
    else:
        doc_id = st.selectbox("교체할 문서", latest, format_func=lambda k: latest[k].title)
        title, kind = latest[doc_id].title, latest[doc_id].policy_type
    upload = st.file_uploader("정책 PDF", type=["pdf"],
                              help="각 조항이 ‘SHIP-001 기본 배송비’처럼 번호와 제목으로 시작하는 텍스트 PDF를 올려 주세요.")
    version_col, date_col = st.columns(2)
    version = version_col.text_input("새 버전", placeholder="예: 1.2").strip()
    start = date_col.date_input("적용일 (한국 시간)", value=today(), min_value=today())
    if upload is None:
        return
    data = upload.getvalue()
    signature = (token, doc_id, title, kind, version, start, hashlib.sha256(data).hexdigest())
    if st.button("변경 사항 확인"):
        st.session_state.pop("upload_review", None)
        try:
            draft = preview_pdf(data, doc_id, title, kind, version, start)
            previous, diff = changes(docs, draft)
            st.session_state.upload_review = (signature, draft, previous, diff)
        except Exception as error:
            st.error(f"PDF를 확인해 주세요. {error}")
    review = st.session_state.get("upload_review")
    if not review or review[0] != signature:
        return
    _, draft, previous, diff = review
    st.subheader("등록 전 확인")
    st.write(f"{title} · {('v' + previous.version + ' → ') if previous else ''}v{version} · {start} 적용")
    removed = [r["조항"] for r in diff if r["구분"] == "제외"]
    if removed:
        st.warning("새 버전 적용일부터 검색에서 제외되는 조항: " + ", ".join(removed))
    st.dataframe(diff, hide_index=True, width="stretch",
                 column_config={"구분": "변경 상태", "조항": "조항 번호", "제목": "조항명"})
    if index and OPENAI_SMALL.collection in index.collections:
        st.caption("비교 인덱스가 활성화되어 있어 등록 시 새 정책 본문을 OpenAI 임베딩 API로 전송합니다.")
    action = "지금 적용" if start == today() else f"{start} 적용 예약"
    if st.button(action, type="primary"):
        try:
            with st.spinner("정책 원문과 검색 인덱스를 저장하고 있어요."):
                confirm(data, draft, token)
            navigate("document", doc_id)
            st.session_state.pop("new_document_id", None)
            st.session_state.catalog_notice = f"{title} v{version} · {action} 완료"
            st.rerun()
        except Exception as error:
            st.error(f"등록하지 못했습니다. {error}")
