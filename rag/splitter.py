"""정책별로 분할하고 공통 청크 스키마를 생성한다."""

from dataclasses import dataclass
from datetime import date
from itertools import groupby

from langchain_text_splitters import RecursiveCharacterTextSplitter

from rag.loader import PolicyDocument
from rag.preprocessor import PolicyText, extract_policies


@dataclass(frozen=True)
class ChunkSettings:
    size: int
    overlap: int

    def __post_init__(self) -> None:
        if self.size < 1 or not 0 <= self.overlap < self.size:
            raise ValueError("최대 청크 길이는 1자 이상이며 겹침은 최대 청크 길이보다 작아야 합니다.")


@dataclass(frozen=True)
class PolicyChunk:
    chunk_id: str
    document_id: str
    policy_id: str
    policy_title: str
    policy_type: str
    source: str
    page: int
    page_end: int
    version: str
    effective_date: str
    is_active: bool
    text: str


def active_documents(documents: list[PolicyDocument], as_of: date) -> dict[str, PolicyDocument]:
    """문서 전체를 교체한다. 최신판에서 빠진 조항이나 만료된 버전은 되살리지 않는다."""
    ordered = sorted(documents, key=lambda d: (d.document_id, d.effective_date))
    active = {}
    owners = {}
    for doc_id, versions in groupby(ordered, key=lambda d: d.document_id):
        due = [d for d in versions if d.effective_date <= as_of]
        if not due:
            continue
        current = due[-1]
        if len(due) > 1 and due[-2].effective_date == current.effective_date:
            raise ValueError(f"{doc_id}의 적용일 {current.effective_date}에 두 버전이 등록되어 있습니다.")
        if current.status == "retired" or (current.end_date and current.end_date < as_of):
            continue
        if current.status == "superseded" and current.end_date is None:
            continue
        for policy in current.policies:
            if policy.policy_id in owners:
                raise ValueError(f"{policy.policy_id} 조항이 두 현행 문서에 중복되어 있습니다.")
            owners[policy.policy_id] = doc_id
        active[doc_id] = current
    return active


def _split_policy(policy: PolicyText, settings: ChunkSettings):
    header = f"{policy.reference.policy_id} {policy.reference.policy_title}"
    prefix = f"{header}\n"
    if len(prefix) + len(policy.text) <= settings.size:
        yield prefix + policy.text, policy.reference.page, policy.reference.page_end
        return

    # 각 청크에 정책 제목을 되붙일 공간을 남겨 최대 길이가 일정하게 유지되도록 한다.
    body_size = settings.size - len(prefix)
    if body_size <= settings.overlap:
        raise ValueError(f"{policy.reference.policy_id}의 제목을 포함하려면 청크를 늘리거나 겹침을 줄여 주세요.")
    splitter = RecursiveCharacterTextSplitter(
        separators=["\n\n", "\n", " ", ""], chunk_size=body_size,
        chunk_overlap=settings.overlap, add_start_index=True,
    )
    # 겹친 청크의 시작 위치를 사용해 실제로 인용할 본문 페이지 범위만 선택한다.
    for part in splitter.create_documents([policy.text]):
        start = part.metadata["start_index"]
        end = start + len(part.page_content)
        if start < 0 or policy.text[start:end] != part.page_content:
            raise ValueError(f"{policy.reference.policy_id} 청크의 원본 위치를 확인하지 못했습니다.")
        pages = [page for left, right, page in policy.locations if left < end and start < right]
        yield prefix + part.page_content, min(pages), max(pages)


def build_chunks(
    documents: list[PolicyDocument], settings: ChunkSettings, as_of: date,
) -> list[PolicyChunk]:
    active = {doc.source for doc in active_documents(documents, as_of).values()}
    chunks = []
    for document in sorted(documents, key=lambda item: (item.document_id, item.effective_date, item.source)):
        for policy in extract_policies(document):
            reference = policy.reference
            for sequence, (text, first, last) in enumerate(_split_policy(policy, settings), start=1):
                chunk_id = f"{document.document_id}:{reference.policy_id}:{document.version}:{sequence}"
                chunks.append(PolicyChunk(
                    chunk_id, document.document_id, reference.policy_id, reference.policy_title,
                    document.policy_type, document.source, first, last, document.version,
                    document.effective_date.isoformat(), document.source in active, text,
                ))
    return chunks
