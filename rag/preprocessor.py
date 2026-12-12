"""머리말과 꼬리말을 정리하고 정책 본문의 페이지 위치를 보존한다."""

import re
from dataclasses import dataclass

from rag.loader import PolicyDocument, PolicyReference


POLICY_HEADING = re.compile(r"^([A-Z]+-\d{3})\s+(.+)$")
PAGE_NUMBER = re.compile(r"\d+\s*/\s*\d+")
SECTION = re.compile(
    r"^(?:적용 조건|예외|처리 기준|계산 기준|신청 기간|고객 사유|판매자 사유|"
    r"사용 적립금|만료와 회수|종료 안내)\s"
)


@dataclass(frozen=True)
class PolicyText:
    reference: PolicyReference
    text: str
    # 각 본문 줄이 차지하는 문자 범위와 PDF 페이지를 함께 기록한다.
    locations: tuple[tuple[int, int, int], ...]


def skip_line(line: str, title: str, document_id: str) -> bool:
    return bool(not line or line == title or line.startswith("가상 쇼핑몰 정책 문서")
                or line.startswith(f"문서 {document_id} ") or line == "커머스 정책 RAG 검증용"
                or PAGE_NUMBER.fullmatch(line))


def extract_policies(document: PolicyDocument) -> list[PolicyText]:
    by_id = {policy.policy_id: policy for policy in document.policies}
    policy_lines: dict[str, list[tuple[int, str]]] = {}
    heading_pages = {}
    current_id = None
    for page_number, page in enumerate(document.pages, start=1):
        for raw_line in page.splitlines():
            line = " ".join(raw_line.split())
            if skip_line(line, document.title, document.document_id):
                continue

            heading = POLICY_HEADING.fullmatch(line)
            if heading:
                current_id, title = heading.groups()
                policy = by_id.get(current_id)
                if policy is None or title != policy.policy_title or current_id in policy_lines:
                    raise ValueError(f"{document.source} {page_number}쪽 정책 제목 확인 필요: {line}")
                policy_lines[current_id] = []
                heading_pages[current_id] = page_number
            elif current_id is not None:
                policy_lines[current_id].append((page_number, line))

    policies = []
    for reference in document.policies:
        lines = policy_lines.get(reference.policy_id)
        if not lines:
            raise ValueError(f"{document.source}의 {reference.policy_id} 본문을 찾을 수 없습니다.")
        # 제목이 앞 페이지 끝에 걸친 경우에도 매니페스트는 제목의 페이지부터 가리킨다.
        if (heading_pages[reference.policy_id], lines[-1][0]) != (reference.page, reference.page_end):
            raise ValueError(f"{document.source}의 {reference.policy_id} 페이지 범위 확인 필요")

        parts = []
        locations = []
        offset = 0
        for page_number, line in lines:
            if parts:
                separator = "\n\n" if SECTION.match(line) else " "
                parts.append(separator)
                offset += len(separator)
            parts.append(line)
            locations.append((offset, offset + len(line), page_number))
            offset += len(line)
        policies.append(PolicyText(reference, "".join(parts), tuple(locations)))
    return policies
