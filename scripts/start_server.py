"""운영 볼륨을 준비하고 Railway가 할당한 포트에서 대시보드를 실행한다."""

import os
import shutil
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from config import DATA_DIR, ROOT


def prepare_volume(root: Path) -> None:
    policies = root / "policies"
    if not policies.exists():
        # 복사 도중 종료되어도 다음 시작에서 불완전한 정책 묶음을 읽지 않는다.
        with TemporaryDirectory(dir=root) as staging:
            snapshot = Path(staging) / "policies"
            shutil.copytree(ROOT / "data" / "policies", snapshot)
            snapshot.rename(policies)
    if not (policies / "policy_manifest.json").is_file():
        raise RuntimeError("운영 볼륨에서 정책 버전 목록을 찾을 수 없습니다.")
    # 모델 파일도 재배포 사이에 재사용한다. 라이브러리를 불러오기 전에 설정한다.
    os.environ.setdefault("HF_HOME", str(root / "huggingface"))


if __name__ == "__main__":
    if os.environ.get("RAILWAY_ENVIRONMENT_ID") and not os.environ.get("RAILWAY_VOLUME_MOUNT_PATH"):
        raise SystemExit("Railway 서비스에 정책 저장용 볼륨을 연결해 주세요.")
    if os.environ.get("RAILWAY_VOLUME_MOUNT_PATH"):
        prepare_volume(DATA_DIR)
    os.execv(sys.executable, [
        sys.executable, "-m", "streamlit", "run", str(ROOT / "app.py"),
        "--server.address=0.0.0.0", "--server.headless=true",
        "--server.port=" + os.getenv("PORT", "8501"),
    ])
