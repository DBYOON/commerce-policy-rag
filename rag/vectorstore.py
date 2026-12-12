"""같은 청크를 사용한 Chroma 인덱스를 생성하고 검색 버전을 교체한다."""

import fcntl
import hashlib
import json
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path
from tempfile import NamedTemporaryFile

import chromadb

from config import CHROMA_DIR, CHROMA_HOST, CHROMA_PORT, CHROMA_SSL, PROCESSED_DIR
from rag.embedding import EmbeddingModel, KURE, OPENAI_SMALL, embed
from rag.splitter import ChunkSettings, PolicyChunk


INDEX_STATE = PROCESSED_DIR / "index.json"
CHUNKS_PATH = PROCESSED_DIR / "chunks.jsonl"
COLLECTION_MODELS = {model.collection: model for model in (KURE, OPENAI_SMALL)}
BATCH_SIZE = 64


@dataclass(frozen=True)
class IndexState:
    version: str
    collections: dict[str, str]
    chunk_size: int
    chunk_overlap: int
    as_of: str
    catalog_revision: str = ""


@lru_cache(maxsize=1)
def chroma_client():
    if CHROMA_HOST:
        return chromadb.HttpClient(host=CHROMA_HOST, port=CHROMA_PORT, ssl=CHROMA_SSL)
    return chromadb.PersistentClient(path=str(CHROMA_DIR))


def read_index() -> IndexState | None:
    if not INDEX_STATE.exists():
        return None
    return IndexState(**json.loads(INDEX_STATE.read_text(encoding="utf-8")))


def get_collection(index: IndexState, model: EmbeddingModel):
    name = index.collections.get(model.collection)
    if not name:
        raise ValueError(f"{model.name} 인덱스를 먼저 구축해 주세요.")
    collection = chroma_client().get_collection(name, embedding_function=None)
    if (collection.metadata or {}).get("index_version") != index.version:
        raise ValueError("컬렉션과 현재 인덱스 버전이 일치하지 않습니다.")
    return collection


def _atomic_write(path: Path, content: str) -> None:
    # 같은 디렉토리에서 파일을 교체해 읽는 쪽에 반쪽짜리 JSON을 노출하지 않는다.
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as file:
        file.write(content)
        temp = Path(file.name)
    temp.replace(path)


def _fill_collection(collection, previous, model: EmbeddingModel, rows: list[dict]) -> None:
    for offset in range(0, len(rows), BATCH_SIZE):
        batch = rows[offset:offset + BATCH_SIZE]
        ids = [row["chunk_id"] for row in batch]
        texts = [row["text"] for row in batch]
        cached = {}
        # 중단된 구축을 재시도할 때는 새 컬렉션에 이미 기록된 벡터도 재사용한다.
        for candidate in (previous, collection):
            if candidate is None:
                continue
            saved = candidate.get(ids=ids, include=["documents", "embeddings"])
            for chunk_id, text, vector in zip(
                saved["ids"], saved["documents"], saved["embeddings"], strict=True,
            ):
                cached[chunk_id] = (text, vector.tolist())
        missing = [
            (chunk_id, text) for chunk_id, text in zip(ids, texts, strict=True)
            if chunk_id not in cached or cached[chunk_id][0] != text
        ]
        vectors = embed(model, [text for _, text in missing])
        cached.update({
            chunk_id: (text, vector)
            for (chunk_id, text), vector in zip(missing, vectors, strict=True)
        })
        collection.upsert(
            ids=ids, documents=texts,
            embeddings=[cached[chunk_id][1] for chunk_id in ids],
            metadatas=[{key: value for key, value in row.items() if key != "text"} for row in batch],
        )


def publish_index(
    chunks: list[PolicyChunk], settings: ChunkSettings, as_of: str, *, compare_openai: bool, catalog_revision: str = "",
) -> IndexState:
    if not chunks:
        raise ValueError("저장할 정책 청크가 없습니다.")
    rows = [asdict(chunk) for chunk in chunks]
    jsonl = "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows)
    settings_text = json.dumps(asdict(settings), sort_keys=True)
    version = hashlib.sha256(f"{settings_text}\n{jsonl}".encode()).hexdigest()[:24]
    models = (KURE, OPENAI_SMALL) if compare_openai else (KURE,)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    # 다른 세션의 재구축과 겹쳐도 완성된 컬렉션만 활성 인덱스로 연결한다.
    with (PROCESSED_DIR / "index.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        previous = read_index()
        names = dict(previous.collections) if previous and previous.version == version else {}
        for model in models:
            name = f"{model.collection}_{version}"
            collection = chroma_client().get_or_create_collection(
                name=name,
                configuration={"hnsw": {"space": "cosine"}},
                metadata={"index_version": version, "model": model.name},
                embedding_function=None,
            )
            prior = get_collection(previous, model) if previous and model.collection in previous.collections else None
            if prior is None or prior.name != name or collection.count() != len(rows):
                _fill_collection(collection, prior, model, rows)
            if collection.count() != len(rows):
                raise ValueError(f"{model.name} 컬렉션의 청크 개수가 원본과 일치하지 않습니다.")
            names[model.collection] = name

        index = IndexState(version, names, settings.size, settings.overlap, as_of, catalog_revision)
        _atomic_write(CHUNKS_PATH, jsonl)
        _atomic_write(INDEX_STATE, json.dumps(asdict(index), ensure_ascii=False) + "\n")
        return index
