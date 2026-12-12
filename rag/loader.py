"""등록된 정책 PDF와 문서 관리 정보를 읽는다."""

import json
from dataclasses import dataclass
from datetime import date
from pathlib import Path

from langchain_community.document_loaders import PyMuPDFLoader


@dataclass(frozen=True)
class PolicyReference:
    policy_id: str
    policy_title: str
    page: int
    page_end: int


@dataclass(frozen=True)
class PolicyDocument:
    document_id: str
    source: str
    title: str
    policy_type: str
    version: str
    effective_date: date
    end_date: date | None
    status: str
    policies: tuple[PolicyReference, ...]
    pages: tuple[str, ...]


def load_policy_documents(directory: Path) -> list[PolicyDocument]:
    manifest = json.loads((directory / "policy_manifest.json").read_text(encoding="utf-8"))
    records = manifest["documents"]
    sources = {record["source"] for record in records}
    pdf_files = {path.name for path in directory.glob("*.pdf")}

    if len(records) != len(sources) or {s for s in sources if "/" not in s} != pdf_files or any(not (directory / s).is_file() for s in sources):
        missing = sorted(sources - pdf_files)
        unregistered = sorted(pdf_files - sources)
        raise ValueError(f"정책 PDF 등록 정보를 확인해 주세요. 누락 {missing}, 미등록 {unregistered}")
    if not records:
        raise ValueError("등록된 정책 PDF가 없습니다.")

    documents = []
    seen_versions = set()
    for record in records:
        source = record["source"]
        pages = tuple(page.page_content for page in PyMuPDFLoader(directory / source).load())
        if not pages or any(not page.strip() for page in pages):
            raise ValueError(f"{source}에 추출할 수 있는 텍스트가 없는 페이지가 있습니다.")
        policies = tuple(PolicyReference(**policy) for policy in record["policies"])
        if not policies or len({policy.policy_id for policy in policies}) != len(policies):
            raise ValueError(f"{source} 위치 정보에 누락되거나 중복된 정책 번호가 있습니다.")
        if any(not 1 <= policy.page <= policy.page_end <= len(pages) for policy in policies):
            raise ValueError(f"{source}의 정책 페이지 범위가 실제 PDF와 일치하지 않습니다.")
        start = date.fromisoformat(record["effective_date"])
        end = date.fromisoformat(record["end_date_inclusive"]) if record["end_date_inclusive"] else None
        status = record["status"]
        if status not in {"published", "superseded", "retired"} or (end is not None and end < start):
            raise ValueError(f"{source}의 정책 상태 또는 적용기간을 확인해 주세요.")
        for policy in policies:
            version_key = (record["document_id"], policy.policy_id, record["version"])
            if version_key in seen_versions:
                raise ValueError(f"{source}에 동일 문서·정책·버전이 중복 등록되어 있습니다.")
            seen_versions.add(version_key)
        documents.append(PolicyDocument(
            record["document_id"], source, record["title"], record["policy_type"],
            record["version"], start, end, status, policies, pages,
        ))
    return documents
