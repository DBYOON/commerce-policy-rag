"""정책 PDF를 청킹하고 로컬 검색 인덱스를 구축하는 진입점."""

import argparse
from datetime import date, datetime

from config import DEFAULT_CHUNK_OVERLAP, DEFAULT_CHUNK_SIZE, POLICY_DIR, SEOUL
from rag.loader import load_policy_documents
from rag.splitter import ChunkSettings, build_chunks
from rag.vectorstore import publish_index


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chunk-size", type=int, default=DEFAULT_CHUNK_SIZE)
    parser.add_argument("--overlap", type=int, default=DEFAULT_CHUNK_OVERLAP)
    parser.add_argument("--as-of", type=date.fromisoformat, default=datetime.now(SEOUL).date())
    parser.add_argument("--compare-openai", action="store_true")
    options = parser.parse_args()
    settings = ChunkSettings(options.chunk_size, options.overlap)
    chunks = build_chunks(load_policy_documents(POLICY_DIR), settings, options.as_of)
    index = publish_index(chunks, settings, options.as_of.isoformat(), compare_openai=options.compare_openai)
    print(f"{len(chunks)}개 청크로 인덱스 {index.version} 구축 완료")


if __name__ == "__main__":
    main()
