"""고정된 정책 근거를 현재 청크 ID에 연결해 동일 질문으로 두 모델을 평가한다."""

import json
from statistics import mean, median

from config import EVALUATION_PATH, EVALUATION_TOP_K
from evaluation.metrics import score
from rag.embedding import KURE, OPENAI_SMALL, load_kure
from rag.retriever import SearchResult, retrieve
from rag.splitter import PolicyChunk
from rag.vectorstore import CHUNKS_PATH, IndexState


def evaluation_cases(chunks: list[PolicyChunk]) -> dict[str, tuple[str, set[str]]]:
    records = json.loads(EVALUATION_PATH.read_text(encoding="utf-8"))
    cases = {}
    for item in records:
        required = set()
        for criterion in item["evidence"]:
            # 기준 문구는 검색 전에 작성해 분할 설정이 바뀌어도 답의 근거는 동일하게 유지한다.
            # PDF에서 단어 중간에 생긴 줄바꿈도 공백을 제외한 문자열로 비교한다.
            anchor = "".join(criterion["contains"].split())
            matches = [
                chunk.chunk_id for chunk in chunks
                if chunk.is_active and chunk.policy_id == criterion["policy_id"]
                and anchor in "".join(chunk.text.split())
            ]
            if not matches:
                raise ValueError(f"평가 질문의 필수 근거를 새 청크에서 찾지 못했습니다. {item['question']}")
            required.add(matches[0])
        cases[item["question"]] = item["category"], required
    return cases


def current_chunks() -> list[PolicyChunk]:
    return [
        PolicyChunk(**json.loads(line))
        for line in CHUNKS_PATH.read_text(encoding="utf-8").splitlines()
    ]


def score_result(result: SearchResult, required: set[str]):
    return score([hit.chunk.chunk_id for hit in result.hits], required, result.top_k)


def evaluate(index: IndexState, cases: dict[str, tuple[str, set[str]]]) -> tuple[list[dict], dict]:
    # 첫 실행의 모델 초기화 시간을 검색 비교에 포함하지 않는다.
    load_kure()
    rows = []
    missing_by_k = {}
    for model in (KURE, OPENAI_SMALL):
        for top_k in EVALUATION_TOP_K:
            samples = []
            missing_by_question = missing_by_k.setdefault(top_k, {})
            for question, (category, required) in cases.items():
                runs = [retrieve(question, top_k, index, model) for _ in range(3)]
                quality = score_result(runs[0], required)
                # 집계 점수와 누락 내역은 같은 검색 결과를 기준으로 계산한다.
                found = {hit.chunk.chunk_id for hit in runs[0].hits}
                missing_by_question.setdefault(question, {})[model.display_name] = required - found
                samples.append((category, quality, median(result.elapsed for result in runs)))
            for group in ("전체", "복합 정책"):
                selected = [sample for sample in samples if group == "전체" or sample[0] == group]
                if selected:
                    rows.append({
                        "모델": model.display_name, "Top-K": top_k, "유형": group,
                        "Recall": mean(quality.recall for _, quality, _ in selected),
                        "전체 근거 회수율": mean(quality.complete for _, quality, _ in selected),
                        "nDCG": mean(quality.ndcg for _, quality, _ in selected),
                        "검색 시간 중앙값(초)": median(elapsed for _, _, elapsed in selected),
                    })
    return rows, missing_by_k
