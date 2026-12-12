"""정책 PDF, 임시 Chroma 인덱스, 화면 입력의 연결을 검증한다."""

from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from config import POLICY_DIR, ROOT
from evaluation.evaluator import evaluation_cases
from evaluation.metrics import score
from rag import retriever, vectorstore
from rag.embedding import KURE, OPENAI_SMALL
from rag.generator import ModelAnswer, validate_answer
from rag.loader import load_policy_documents
from rag.splitter import ChunkSettings, build_chunks


AS_OF = date(2026, 12, 11)


def _fake_vectors(model, texts):
    # 모델 다운로드나 외부 API 없이 실제 Chroma의 검색과 버전 교체를 검증한다.
    return [[1.0] + [0.0] * (model.dimensions - 1) for _ in texts]


class PolicyRagTest(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.documents = load_policy_documents(POLICY_DIR)
        cls.defaults = ChunkSettings(500, 50)
        cls.chunks = build_chunks(cls.documents, cls.defaults, AS_OF)

    def test_chunking_and_all_evaluation_questions(self):
        smaller = build_chunks(self.documents, ChunkSettings(250, 25), AS_OF)
        self.assertEqual(len(self.documents), 8)
        self.assertEqual(len(self.chunks), 22)
        self.assertEqual(len(smaller), 32)
        self.assertTrue(all(item.page == item.page_end == 1 and len(item.text) <= 250 for item in smaller))
        current_shipping = {
            item.version for item in smaller if item.policy_id == "SHIP-001" and item.is_active
        }
        self.assertEqual(current_shipping, {"1.1"})
        case_types = [category for category, _ in evaluation_cases(self.chunks).values()]
        self.assertEqual(len(case_types), 10)
        self.assertEqual(case_types.count("복합 정책"), 5)

    def test_chroma_versions_top_k_and_citations(self):
        with TemporaryDirectory() as temp:
            directory = Path(temp)
            with (
                patch.multiple(vectorstore, PROCESSED_DIR=directory, INDEX_STATE=directory / "index.json",
                               CHUNKS_PATH=directory / "chunks.jsonl", CHROMA_DIR=directory / "chroma",
                               embed=_fake_vectors),
                patch.multiple(retriever, embed=_fake_vectors, load_kure=lambda: None),
            ):
                vectorstore.chroma_client.cache_clear()
                try:
                    index = vectorstore.publish_index(
                        self.chunks, self.defaults, AS_OF.isoformat(), compare_openai=True,
                    )
                    primary = retriever.retrieve("배송비가 얼마인가요?", 3, index, KURE)
                    secondary = retriever.retrieve(primary.question, 5, index, OPENAI_SMALL)
                    self.assertEqual((len(primary.hits), len(secondary.hits)), (3, 5))
                    self.assertTrue(all(hit.chunk.is_active for hit in primary.hits + secondary.hits))

                    valid_id = primary.hits[0].chunk.chunk_id
                    response = ModelAnswer(
                        status="answered", answer="배송비 정책을 확인했어요.", citation_ids=[valid_id],
                    )
                    self.assertEqual(validate_answer(response, primary)[0].chunk_id, valid_id)
                    with self.assertRaisesRegex(ValueError, "출처"):
                        validate_answer(response.model_copy(update={"citation_ids": ["missing"]}), primary)

                    smaller = ChunkSettings(250, 25)
                    rebuilt = vectorstore.publish_index(
                        build_chunks(self.documents, smaller, AS_OF), smaller, AS_OF.isoformat(),
                        compare_openai=False,
                    )
                    self.assertNotEqual(rebuilt.version, index.version)
                    self.assertNotIn(OPENAI_SMALL.collection, rebuilt.collections)
                finally:
                    vectorstore.chroma_client.cache_clear()

    def test_metrics(self):
        quality = score(["b", "a", "c"], {"a", "c"}, 2)
        self.assertEqual(quality.recall, 0.5)
        self.assertFalse(quality.complete)
        self.assertGreater(quality.ndcg, 0)

    def test_search_preparation_and_top_k_screen(self):
        with (
            patch("ui.chat.read_index", return_value=None),
            patch("ui.comparison.read_index", return_value=None) as index,
            patch("ui.comparison.current_chunks", return_value=self.chunks),
            patch("ui.comparison.retrieve") as search,
            patch("ui.comparison.rebuild_policies") as rebuild,
            patch.dict("os.environ", {"OPENAI_API_KEY": "test-key"}),
        ):
            app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=10).run()
            self.assertFalse(app.exception)
            self.assertNotIn("청크 설정", [item.label for item in app.expander])
            next(b for b in app.button if b.label == "검색 준비").click().run()
            rebuild.assert_called_once_with(compare=False)
            search.assert_not_called()

            active = vectorstore.IndexState("test", {"kure_v1": "test_collection"}, 500, 50, AS_OF.isoformat())
            index.return_value = active
            app.run()
            self.assertNotIn("검색 준비", [b.label for b in app.button])
            next(b for b in app.button if b.label == "모델 비교 준비").click().run()
            rebuild.assert_called_with(compare=True)
            active.collections[OPENAI_SMALL.collection] = "comparison_collection"
            app.run()
            self.assertNotIn("모델 비교 준비", [b.label for b in app.button])
            self.assertIn("두 모델 비교 실행", [b.label for b in app.button])
            question = "무료배송은 얼마부터인가요?"
            search.return_value = retriever.SearchResult(question, 3, active.version, (), 0.01)
            next(widget for widget in app.text_input if widget.label == "검색 테스트 질문").set_value(question)
            next(widget for widget in app.number_input if widget.label == "검색 결과 수(Top-K)").set_value(3)
            next(button for button in app.button if button.label == "검색 실행").click().run()
            self.assertFalse(app.exception)
            search.assert_called_once_with(question, 3, active, KURE)
