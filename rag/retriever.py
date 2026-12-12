"""서울 기준 유효 정책을 모델별로 검색한다."""

from dataclasses import dataclass
from time import perf_counter

from config import MAX_TOP_K
from rag.embedding import EmbeddingModel, KURE, embed, load_kure
from rag.splitter import PolicyChunk
from rag.vectorstore import IndexState, get_collection


@dataclass(frozen=True)
class SearchHit:
    chunk: PolicyChunk
    distance: float


@dataclass(frozen=True)
class SearchResult:
    question: str
    top_k: int
    index_version: str
    hits: tuple[SearchHit, ...]
    elapsed: float
    model_load_elapsed: float = 0.0


def retrieve(question: str, top_k: int, index: IndexState, model: EmbeddingModel) -> SearchResult:
    question = question.strip()
    if not question or not 1 <= top_k <= MAX_TOP_K:
        raise ValueError("검색할 질문과 유효한 Top-K를 입력해 주세요.")
    collection = get_collection(index, model)
    if not collection.count():
        return SearchResult(question, top_k, index.version, (), 0.0)
    load_elapsed = 0.0
    if model == KURE:
        load_started = perf_counter()
        load_kure()
        load_elapsed = perf_counter() - load_started

    started = perf_counter()
    vectors = embed(model, [question])
    result = collection.query(
        query_embeddings=vectors, n_results=top_k, where={"is_active": True},
        include=["documents", "metadatas", "distances"],
    )
    elapsed = perf_counter() - started
    hits = tuple(
        SearchHit(PolicyChunk(**metadata, text=text), distance)
        for metadata, text, distance in zip(
            result["metadatas"][0], result["documents"][0], result["distances"][0], strict=True,
        )
    )
    return SearchResult(question, top_k, index.version, hits, elapsed, load_elapsed)
