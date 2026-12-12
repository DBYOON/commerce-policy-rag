"""검색 근거를 전달하고 모델 응답의 출처를 검증한다."""

import json
from dataclasses import dataclass
from time import perf_counter
from typing import Literal

from pydantic import BaseModel

from config import ANSWER_MODEL
from rag.embedding import openai_client
from rag.prompts import POLICY_INSTRUCTIONS
from rag.retriever import SearchResult
from rag.splitter import PolicyChunk


class ModelAnswer(BaseModel):
    status: Literal["answered", "insufficient", "conflict"]
    answer: str
    citation_ids: list[str]


@dataclass(frozen=True)
class Answer:
    response: ModelAnswer
    citations: tuple[PolicyChunk, ...]
    elapsed: float


def validate_answer(response: ModelAnswer, result: SearchResult) -> tuple[PolicyChunk, ...]:
    allowed = {hit.chunk.chunk_id: hit.chunk for hit in result.hits}
    citation_ids = tuple(dict.fromkeys(response.citation_ids))
    if (
        not response.answer.strip()
        or any(chunk_id not in allowed for chunk_id in citation_ids)
        or (response.status == "answered" and not citation_ids)
    ):
        raise ValueError("답변의 출처를 검색 근거에서 확인할 수 없습니다.")
    return tuple(allowed[chunk_id] for chunk_id in citation_ids)


def generate_answer(result: SearchResult) -> Answer:
    if not result.hits:
        return Answer(ModelAnswer(
            status="insufficient", answer="현재 유효한 정책에서 확인할 근거를 찾지 못했어요.",
            citation_ids=[],
        ), (), 0.0)

    context = {
        "question": result.question,
        "policy_evidence": [
            {
                "chunk_id": hit.chunk.chunk_id, "text": hit.chunk.text, "source": hit.chunk.source,
                "page": hit.chunk.page, "page_end": hit.chunk.page_end,
            }
            for hit in result.hits
        ],
    }
    started = perf_counter()
    with openai_client() as client:
        response = client.responses.parse(
            model=ANSWER_MODEL, instructions=POLICY_INSTRUCTIONS,
            input=json.dumps(context, ensure_ascii=False), text_format=ModelAnswer, store=False,
        )
    answer = response.output_parsed
    if answer is None:
        raise ValueError("답변을 처리하지 못했어요. 잠시 뒤 다시 시도해 주세요.")
    return Answer(answer, validate_answer(answer, result), perf_counter() - started)
