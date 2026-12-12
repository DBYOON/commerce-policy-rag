"""Immutable PDF files and an atomically published catalog of confirmed versions."""

import fcntl
import hashlib
import json
import os
from contextlib import contextmanager
from dataclasses import asdict, replace
from datetime import date, datetime, timedelta
from pathlib import Path
from tempfile import NamedTemporaryFile

import pymupdf
from langchain_community.document_loaders import PyMuPDFLoader

from config import DEFAULT_CHUNK_OVERLAP, DEFAULT_CHUNK_SIZE, POLICY_DIR, SEOUL
from rag.embedding import OPENAI_SMALL
from rag.loader import PolicyDocument, PolicyReference, load_policy_documents
from rag.preprocessor import POLICY_HEADING, extract_policies, skip_line
from rag.splitter import ChunkSettings, active_documents, build_chunks
from rag.vectorstore import publish_index, read_index


def today():
    return datetime.now(SEOUL).date()


def catalog_token(directory):
    return hashlib.sha256((directory / "policy_manifest.json").read_bytes()).hexdigest()


@contextmanager
def catalog_lock(directory):
    # 문서 등록과 수동/자동 인덱스 재구축은 같은 순서로 직렬화한다.
    with (directory / ".catalog.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def atomic_save(path, content):
    with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        tmp.write(content)
        tmp.flush()
        os.fsync(tmp.fileno())
    Path(tmp.name).replace(path)


def preview_pdf(data, doc_id, title, kind, version, start):
    if not all(v.strip() for v in (doc_id, title, kind, version)):
        raise ValueError("문서명, 정책 유형, 버전을 입력해 주세요.")
    if ":" in version:
        raise ValueError("버전에는 콜론을 사용할 수 없습니다.")
    with NamedTemporaryFile(suffix=".pdf") as tmp:
        tmp.write(data)
        tmp.flush()
        with pymupdf.open(tmp.name) as pdf:
            if not pdf.is_pdf or pdf.needs_pass:
                raise ValueError("암호가 없는 PDF를 선택해 주세요.")
        pages = tuple(p.page_content for p in PyMuPDFLoader(tmp.name).load())
    if not pages or any(not p.strip() for p in pages):
        raise ValueError("텍스트를 읽을 수 없는 페이지가 있습니다.")
    # 기존 검색 파이프라인과 동일한 제목·본문·페이지 규칙으로 미리 검증한다.
    headings = []
    final_page = 0
    for page_no, page in enumerate(pages, 1):
        for raw in page.splitlines():
            line = " ".join(raw.split())
            if skip_line(line, title, doc_id):
                continue
            heading = POLICY_HEADING.fullmatch(line)
            if heading:
                if headings:
                    headings[-1] = replace(headings[-1], page_end=final_page)
                headings.append(PolicyReference(*heading.groups(), page_no, page_no))
            final_page = page_no
    if not headings or len({h.policy_id for h in headings}) != len(headings):
        raise ValueError("각 조항에 ‘SHIP-001 기본 배송비’ 형식의 고유한 제목이 필요합니다.")
    headings[-1] = replace(headings[-1], page_end=final_page)
    source = "uploads/" + hashlib.sha256((doc_id+"\0"+version).encode()+data).hexdigest() + ".pdf"
    doc = PolicyDocument(doc_id, source, title, kind, version, start, None, "published", tuple(headings), pages)
    extract_policies(doc)
    return doc


def changes(documents, draft):
    related = [d for d in documents if d.document_id == draft.document_id]
    if any(d.version == draft.version or d.effective_date == draft.effective_date for d in related):
        raise ValueError("이 문서에 동일 버전 또는 동일 적용일이 이미 등록되어 있습니다.")
    previous = active_documents(related, draft.effective_date - timedelta(days=1)).get(draft.document_id)
    def contents(doc):
        return {p.reference.policy_id: (p.reference.policy_title, p.text) for p in extract_policies(doc)} if doc else {}
    old, new = contents(previous), contents(draft)
    rows = []
    for key in sorted(old.keys() | new.keys()):
        label = "제외" if key not in new else "추가" if key not in old else "유지" if old[key] == new[key] else "변경"
        rows.append({"구분": label, "조항": key, "제목": (new.get(key) or old[key])[0]})
    return previous, rows


def rebuild(settings=None, compare=None, *, directory=POLICY_DIR):
    with catalog_lock(directory):
        docs = load_policy_documents(directory)
        return _rebuild(docs, directory, settings, compare)


def _rebuild(docs, directory, settings=None, compare=None):
    current = read_index()
    if settings is None:
        settings = ChunkSettings(current.chunk_size, current.chunk_overlap) if current else ChunkSettings(DEFAULT_CHUNK_SIZE, DEFAULT_CHUNK_OVERLAP)
    if compare is None:
        compare = bool(current and OPENAI_SMALL.collection in current.collections)
    day = today()
    return publish_index(build_chunks(docs, settings, day), settings, day.isoformat(),
                         compare_openai=compare, catalog_revision=catalog_token(directory))


def ensure_current(directory=POLICY_DIR):
    # 다음 접속이나 검색 요청도 날짜를 검증하므로 서버가 자정에 꺼져 있어도 예약이 유실되지 않는다.
    state = read_index()
    if state and (state.as_of != today().isoformat() or state.catalog_revision != catalog_token(directory)):
        return rebuild(directory=directory)
    return state


def confirm(data, draft, expected_token, *, directory=POLICY_DIR):
    with catalog_lock(directory):
        if catalog_token(directory) != expected_token:
            raise ValueError("다른 사용자가 문서를 변경했습니다. 변경 사항을 다시 확인해 주세요.")
        if draft.effective_date < today():
            raise ValueError("적용일이 지났습니다. 오늘 또는 이후 날짜로 다시 확인해 주세요.")
        docs = load_policy_documents(directory)
        changes(docs, draft)
        # 미래 예약 간 충돌도 등록 시점에 검사한다.
        for day in {d.effective_date for d in [*docs, draft] if d.effective_date >= draft.effective_date}:
            active_documents([*docs, draft], day)
        manifest_path = directory / "policy_manifest.json"
        original = manifest_path.read_bytes()
        manifest = json.loads(original)
        record = asdict(draft)
        record.pop("pages")
        record.pop("end_date")
        record.update(effective_date=draft.effective_date.isoformat(), end_date_inclusive=None)
        manifest["documents"].append(record)
        path = directory / draft.source
        path.parent.mkdir(exist_ok=True)
        atomic_save(path, data)
        atomic_save(manifest_path, json.dumps(manifest, ensure_ascii=False, indent=2).encode())
        try:
            return _rebuild([*docs, draft], directory)
        except Exception:
            # 기존 인덱스 포인터는 완성 전까지 유지되며 실패한 버전은 등록 목록에서 복원한다.
            atomic_save(manifest_path, original)
            raise
