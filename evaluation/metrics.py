"""필수 근거의 회수율과 순위를 계산한다."""

from dataclasses import dataclass
from math import log2


@dataclass(frozen=True)
class Quality:
    recall: float
    complete: bool
    ndcg: float


def score(ranked: list[str], required: set[str], top_k: int) -> Quality:
    if not required or top_k < 1:
        raise ValueError("평가에는 필수 정답 청크와 양수 Top-K가 필요합니다.")
    found = set()
    gain = 0.0
    for rank, chunk_id in enumerate(ranked[:top_k], start=1):
        if chunk_id in required and chunk_id not in found:
            found.add(chunk_id)
            gain += 1 / log2(rank + 1)
    ideal = sum(1 / log2(rank + 1) for rank in range(1, min(top_k, len(required)) + 1))
    return Quality(len(found) / len(required), found == required, gain / ideal)
