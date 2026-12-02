"""정책 원본을 출처를 추적할 수 있는 조항 단위로 읽습니다."""

import hashlib
import json
import re
from dataclasses import dataclass
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SOURCE_DIR = ROOT / "sample_policies"
REGISTRY = ROOT / "policy_sources.json"
PIPELINE_REVISION = "2"
SECTION = re.compile(r"(?m)^[ \t]*(?:#{1,6}\s+)?([A-Z]{2,}-\d{2,})[ \t]+(.+)$")
FOOTER = re.compile(r"(?m)^RAG 테스트용 가상 데이터\s*/[^\n]*$")


@dataclass(frozen=True)
class PolicySource:
    path: Path
    title: str
    version: str
    start: int
    end: int
    fingerprint: str


def load_registry(registry=REGISTRY, source_dir=SOURCE_DIR):
    """파일 내용과 등록 정보를 함께 서명해 버전이나 적용일 변경도 감지합니다."""
    sources = {}
    for row in json.loads(registry.read_text(encoding="utf-8")):
        name = row["file"]
        path = source_dir / name
        if Path(name).name != name or path.suffix.lower() not in {".pdf", ".md", ".txt"}:
            raise ValueError(f"지원하지 않는 원본 경로: {name}")
        if name in sources or not row["policy"].strip() or not row["version"].strip():
            raise ValueError(f"중복 파일 또는 누락된 정책·버전: {name}")
        start = date.fromisoformat(row["from"]).toordinal()
        end = date.fromisoformat(row["to"]).toordinal() if row["to"] else date.max.toordinal()
        if end < start:
            raise ValueError(f"적용 종료일이 시작일보다 빠릅니다: {name}")
        fingerprint = hashlib.sha256(
            PIPELINE_REVISION.encode()
            + json.dumps(row, sort_keys=True).encode()
            + path.read_bytes()
        ).hexdigest()
        sources[name] = PolicySource(path, row["policy"], row["version"], start, end, fingerprint)
    if not sources:
        raise ValueError("등록된 정책 원본이 없습니다.")
    return sources


def extract_chunks(source):
    from langchain_community.document_loaders import PyMuPDFLoader
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    is_pdf = source.path.suffix.lower() == ".pdf"
    if is_pdf:
        pages = [doc.page_content for doc in PyMuPDFLoader(str(source.path)).load()]
    else:
        pages = [source.path.read_text(encoding="utf-8-sig")]

    splitter = RecursiveCharacterTextSplitter(chunk_size=700, chunk_overlap=100)
    records = []
    for page_number, raw in enumerate(pages, start=1):
        # 샘플 양식의 꼬리말을 기준으로 처리해 화면에 표시하는 이름에 의존하지 않습니다.
        sample_pdf = is_pdf and FOOTER.search(raw) is not None
        raw = FOOTER.sub("", raw)
        headings = list(SECTION.finditer(raw))
        if headings:
            # 조항 제목부터 다음 제목 직전까지 묶어 조건과 예외를 함께 검색합니다.
            sections = [
                (match[1], match[2].strip(), match.end(),
                 headings[index + 1].start() if index + 1 < len(headings) else len(raw))
                for index, match in enumerate(headings)
            ]
        else:
            sections = [("", source.title, 0, len(raw))]

        for clause, title, start, end in sections:
            body = raw[start:end].strip()
            if sample_pdf:
                # 샘플 PDF는 줄 끝과 다음 행 양쪽에 공백이 없을 때 한글 단어가 나뉩니다.
                body = re.sub(r"(?<=[가-힣])\n(?=[가-힣])", "", body)
            body = re.sub(r"[ \t]*\n[ \t]*", " ", body)
            if not body:
                continue
            heading = f"{clause} {title}".strip()
            locator = f"{page_number}쪽" if is_pdf else (
                f"{raw.count(chr(10), 0, max(start - 1, 0)) + 1}행부터"
            )
            for part in splitter.split_text(body):
                records.append((
                    f"{source.title} | v{source.version}\n{heading}\n{part}",
                    {"file": source.path.name, "policy": source.title, "version": source.version,
                     "clause": clause, "heading": title, "locator": locator, "start": source.start,
                     "end": source.end, "fingerprint": source.fingerprint},
                ))
    if not records:
        raise ValueError(f"텍스트를 추출할 수 없습니다: {source.path.name}")
    return records
