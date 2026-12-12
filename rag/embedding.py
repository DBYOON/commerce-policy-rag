"""문서와 질문의 임베딩 모델을 모델별로 관리한다."""

import os
from dataclasses import dataclass
from functools import lru_cache

from openai import OpenAI

from config import COMPARISON_MODEL, KURE_MODEL, KURE_MODEL_DIR


@dataclass(frozen=True)
class EmbeddingModel:
    collection: str
    name: str
    dimensions: int

    @property
    def display_name(self) -> str:
        return self.name.removeprefix("nlpai-lab/")


KURE = EmbeddingModel("kure_v1", KURE_MODEL, 1024)
OPENAI_SMALL = EmbeddingModel("openai_small", COMPARISON_MODEL, 1536)


def openai_client() -> OpenAI:
    if not os.getenv("OPENAI_API_KEY"):
        raise ValueError("OpenAI API를 사용하려면 OPENAI_API_KEY 환경변수를 설정해 주세요.")
    return OpenAI()


@lru_cache(maxsize=1)
def load_kure():
    # 미리보기만 열 경우에는 PyTorch를 가져오거나 모델을 다운로드하지 않는다.
    from sentence_transformers import SentenceTransformer

    # 내려받은 모델 파일을 우선 사용해 검색할 때 외부 다운로드에 의존하지 않는다.
    if (KURE_MODEL_DIR / "model.safetensors").is_file():
        return SentenceTransformer(str(KURE_MODEL_DIR), local_files_only=True)
    return SentenceTransformer(KURE.name)


def embed(model: EmbeddingModel, texts: list[str]) -> list[list[float]]:
    if not texts:
        return []
    if model == KURE:
        vectors = load_kure().encode(texts, normalize_embeddings=True, show_progress_bar=False).tolist()
    elif model == OPENAI_SMALL:
        with openai_client() as client:
            response = client.embeddings.create(model=model.name, input=texts)
        vectors = [item.embedding for item in sorted(response.data, key=lambda item: item.index)]
    else:
        raise ValueError(f"지원되지 않는 임베딩 모델입니다: {model.name}")
    if len(vectors) != len(texts) or any(len(vector) != model.dimensions for vector in vectors):
        raise ValueError(f"{model.name} 임베딩 결과의 개수 또는 차원이 예상값과 다릅니다.")
    return vectors
