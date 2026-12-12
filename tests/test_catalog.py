"""실제 PDF와 임시 인덱스로 예약 전환 및 누락 조항 제외를 검증한다."""

import shutil
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from config import POLICY_DIR
from rag import catalog, vectorstore
from rag.embedding import KURE
from rag.loader import load_policy_documents
from tests.test_rag import _fake_vectors


class CatalogTest(TestCase):
    def test_full_replacement_and_scheduled_search(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            directory = root / "policies"
            shutil.copytree(POLICY_DIR, directory)
            processed = root / "processed"
            with (
                patch.multiple(vectorstore, PROCESSED_DIR=processed, INDEX_STATE=processed/"index.json",
                               CHUNKS_PATH=processed/"chunks.jsonl", CHROMA_DIR=root/"db", embed=_fake_vectors),
                patch("rag.catalog.today") as clock,
            ):
                vectorstore.chroma_client.cache_clear()
                self.addCleanup(vectorstore.chroma_client.cache_clear)
                clock.return_value = date(2026, 12, 13)
                # 이전판 PDF에는 무료배송 조항만 있어 제외되는 두 조항을 실제로 확인할 수 있다.
                data = (directory/"shipping_policy_v1_0.pdf").read_bytes()
                due = date(2026, 12, 20)
                draft = catalog.preview_pdf(data, "CP-SHIPPING", "배송 정책 개정 이력", "배송", "1.2", due)
                docs = load_policy_documents(directory)
                previous, diff = catalog.changes(docs, draft)
                self.assertEqual(previous.version, "1.1")
                self.assertEqual({r["조항"] for r in diff if r["구분"] == "제외"}, {"SHIP-002", "SHIP-003"})
                token = catalog.catalog_token(directory)
                before = catalog.confirm(data, draft, token, directory=directory)
                def active_shipping(state):
                    metadata = vectorstore.get_collection(state, KURE).get(where={"is_active": True})["metadatas"]
                    return {(m["policy_id"], m["version"]) for m in metadata if m["document_id"] == "CP-SHIPPING"}
                self.assertEqual(len(active_shipping(before)), 3)
                self.assertTrue(all(v == "1.1" for _, v in active_shipping(before)))
                with self.assertRaisesRegex(ValueError, "다른 사용자"):
                    catalog.confirm(data, draft, token, directory=directory)
                clock.return_value = due
                after = catalog.ensure_current(directory)
                self.assertEqual(active_shipping(after), {("SHIP-001", "1.2")})
                self.assertNotEqual(before.version, after.version)
                self.assertTrue((directory / previous.source).is_file())
                self.assertEqual(len(load_policy_documents(directory)), 9)

