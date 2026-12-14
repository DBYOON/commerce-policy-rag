"""프로젝트 경로와 검색 기본값을 한 곳에서 관리한다."""

import os
from pathlib import Path
from zoneinfo import ZoneInfo

from dotenv import load_dotenv


ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env")

# Railway에서는 업로드한 정책과 검색 인덱스를 같은 영구 볼륨에 보관한다.
DATA_DIR = Path(os.getenv("RAILWAY_VOLUME_MOUNT_PATH") or ROOT / "data")
POLICY_DIR = DATA_DIR / "policies"
PROCESSED_DIR = DATA_DIR / "processed"
EVALUATION_PATH = ROOT / "data" / "evaluation" / "questions.json"
SEOUL = ZoneInfo("Asia/Seoul")

DEFAULT_CHUNK_SIZE = 500
DEFAULT_CHUNK_OVERLAP = 50
DEFAULT_TOP_K = 5
MAX_TOP_K = 20
EVALUATION_TOP_K = (3, 5, 8)

KURE_MODEL = "nlpai-lab/KURE-v1"
KURE_MODEL_DIR = ROOT / ".cache" / "kure-v1"
COMPARISON_MODEL = "text-embedding-3-small"
ANSWER_MODEL = os.getenv("OPENAI_ANSWER_MODEL", "gpt-6.2-sol")
CHROMA_DIR = ROOT / os.getenv("CHROMA_DIR", str(PROCESSED_DIR / "chroma"))
CHROMA_HOST = os.getenv("CHROMA_HOST")
CHROMA_PORT = int(os.getenv("CHROMA_PORT", "8000"))
CHROMA_SSL = os.getenv("CHROMA_SSL", "").lower() in {"1", "true"}
