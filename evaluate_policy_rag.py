"""같은 정책 질문으로 기존 검색과 적용일·참조 조항 보완을 비교합니다."""

import argparse
import json
import os
import re
from collections import defaultdict
from dataclasses import dataclass
from datetime import date
from math import sqrt
from pathlib import Path
from tempfile import TemporaryDirectory

from openai import OpenAI

from policy_documents import extract_chunks, load_registry
from policy_rag import (
    applies, generate_answer, indexed_clause, make_evidence, open_collection,
    payment_date, prepare_evidence, retrieve, sync_index,
)

TOP_K = 8


@dataclass(frozen=True)
class Case:
    name: str
    question: str
    required: tuple[str, ...] = ()
    status: str = "answered"
    terms: tuple[str, ...] = ()
    approved: date | None = None


# 질문별 기대 조항과 핵심 표현은 원문에서 정하고 검색·생성 단계에는 전달하지 않습니다.
CASES = (
    Case("쿠폰 순서", "상품 할인 쿠폰과 무료배송 쿠폰을 같이 쓰면 어느 쪽부터 적용하나요?",
         ("CPN-01",), terms=(r"먼저|우선", r"상품\s*할인")),
    Case("쿠폰 자격", "무료배송 쿠폰을 쓰려면 할인 후 상품 금액이 얼마 이상이어야 하나요?",
         ("CPN-02",), terms=(r"40,?000\s*원|4만\s*원",)),
    Case("쿠폰 복구", "출고 전에 주문 전체를 취소하면 아직 유효한 무료배송 쿠폰은 어떻게 되나요?",
         ("CPN-03",), terms=(r"복구|돌려",)),
    Case("출고 후", "이미 출고된 상품의 주문 취소 요청은 어떤 절차로 접수하나요?",
         ("CAN-01",), terms=(r"반품",)),
    Case("제주 운임", "제주 추가 운임은 얼마인가요?",
         ("SHP-03",), terms=(r"3,?000\s*원|3천\s*원",)),
    Case("판매자 품절", "판매자 품절로 일부 취소하면 기존 무료배송 혜택은 어떻게 되나요?",
         ("CAN-03",), terms=(r"유지|그대로",)),
    Case("기본 운임 개정 전", "2026년 12월 14일에 결제했어요. 기본 배송비는 얼마인가요?",
         ("SHP-01@1.0",), terms=(r"3,?000\s*원|3천\s*원",)),
    Case("기본 운임 개정 후", "2026년 12월 15일에 결제했어요. 기본 배송비는 얼마인가요?",
         ("SHP-01@2.0",), terms=(r"3,?500\s*원|3천\s*5백\s*원",)),
    Case("복합 개정 전", "무료배송 쿠폰을 썼어요. 출고 전에 고객 요청으로 일부 취소해 할인 후 35,000원이 남으면 어느 버전에서 얼마가 차감되나요?",
         ("CAN-02", "CPN-02", "SHP-01@1.0", "SHP-04@1.0"), terms=(r"3,?000\s*원|3천\s*원",),
         approved=date(2026, 12, 14)),
    Case("복합 개정 후", "무료배송 쿠폰을 썼어요. 출고 전에 고객 요청으로 일부 취소해 할인 후 35,000원이 남으면 어느 버전에서 얼마가 차감되나요?",
         ("CAN-02", "CPN-02", "SHP-01@2.0", "SHP-04@2.0"), terms=(r"3,?500\s*원|3천\s*5백\s*원",),
         approved=date(2026, 12, 15)),
    Case("기준일과 취소일", "배송비 정책이 개정되면 결제 승인일과 취소일 중 무엇을 기준으로 적용하나요?",
         ("SHP-04",), terms=(r"결제\s*승인일",)),
    Case("날짜 누락 기본 운임", "기본 배송비는 얼마인가요?", status="need_date"),
    Case("날짜 누락 무료배송 기준", "기본 무료배송 기준은 얼마인가요?", status="need_date"),
    Case("날짜 누락 일부 취소", "무료배송 쿠폰을 쓰고 일부 취소했는데 배송비가 얼마 붙나요?", status="need_date"),
    Case("날짜 누락 환불 차감", "고객 요청으로 일부 취소하고 남은 금액이 35,000원이면 환불에서 얼마를 차감하나요?",
         status="need_date"),
    Case("근거 없음", "상품 구매 적립 포인트는 몇 퍼센트인가요?", status="insufficient"),
)


def key_for(source):
    metadata = source["metadata"]
    return metadata["clause"], metadata["version"]


def bigrams(text):
    # 키가 없는 환경에선 같은 문서와 Top-K를 쓰는 문자 유사도로 검색 단계를 재현합니다.
    compact = re.sub(r"[^가-힣a-z0-9]", "", text.lower())
    return set(zip(compact, compact[1:]))


def offline_retriever(catalog):
    indexed = [(row, bigrams(row["text"])) for rows in catalog.values() for row in rows]

    def retrieve_offline(question, approved):
        query = bigrams(question)
        eligible = [(row, grams) for row, grams in indexed if applies(row, approved)]
        ranked = sorted(eligible, key=lambda pair: len(query & pair[1]) / sqrt(len(pair[1]) or 1), reverse=True)
        return make_evidence(row for row, _ in ranked[:TOP_K])

    return retrieve_offline


def coverage(evidence, required):
    clauses = set()
    for row in evidence.values():
        code, version = key_for(row)
        clauses.update((code, f"{code}@{version}"))
    return sorted(set(required) - clauses)


def evaluate(case, search, lookup_clause, client):
    approved = payment_date(case.question, case.approved)
    baseline = search(case.question, approved)
    candidate, decision = prepare_evidence(lambda: baseline, lookup_clause, case.question, approved)
    comparison = {"question": case.question, "approved": approved.isoformat() if approved else None,
                  "expected": case.status, "required": case.required, "variants": {}}
    for name, evidence, forced in (("baseline", baseline, None), ("enhanced", candidate, decision)):
        answer, cited = (forced, {}) if forced else (None, {})
        if client and not forced:
            answer, cited = generate_answer(client, case.question, approved, evidence)
        comparison["variants"][name] = {
            "evidence": list(dict.fromkeys(f"{code}@{version}" for code, version in map(key_for, evidence.values()))),
            "missing": coverage(evidence, case.required),
            "chunks": len(evidence),
            "gate": forced.status if forced else None,
            "status": answer.status if answer else None,
            "answer": answer.text if answer else None,
            "cited": list(dict.fromkeys(f"{code}@{version}" for code, version in map(key_for, cited.values()))),
            # 표현 패턴은 핵심 사실의 자동 비교에 쓰며 문장 전체의 사실성은 원문 대조가 필요합니다.
            "answer_pass": (
                answer.status == case.status and all(re.search(pattern, answer.text) for pattern in case.terms)
                and not coverage(cited, case.required)
            ) if client else None,
        }
    return comparison


def summarize(rows, live):
    metrics = {}
    for name in ("baseline", "enhanced"):
        entries = [(row, row["variants"][name]) for row in rows]
        grounded = [variant for row, variant in entries if row["required"]]
        needed = [variant for row, variant in entries if row["expected"] == "need_date"]
        other = [variant for row, variant in entries if row["expected"] != "need_date"]
        metrics[name] = {
            "complete_evidence": [sum(not v["missing"] for v in grounded), len(grounded)],
            "required_clauses": [
                sum(len(row["required"]) - len(v["missing"]) for row, v in entries),
                sum(len(row["required"]) for row, v in entries),
            ],
            "date_gate": [sum(v["gate"] == "need_date" for v in needed), len(needed)],
            "unexpected_date_gate": [sum(v["gate"] == "need_date" for v in other), len(other)],
            "answer_pass": [sum(v["answer_pass"] for _, v in entries), len(entries)] if live else None,
            "mean_chunks": round(sum(v["chunks"] for _, v in entries) / len(entries), 2),
        }
    return metrics


def print_report(report, interactive):
    print(report["mode"])
    for name, metrics in report["metrics"].items():
        print(f"{name}: {metrics}")
    for name, row in report["cases"].items():
        print(f"\n[{name}] {row['question']}")
        for variant, result in row["variants"].items():
            print(f"  {variant}: 조항 {', '.join(result['evidence']) or '없음'}"
                  f" / 누락 {', '.join(result['missing']) or '없음'}"
                  f" / 상태 {result['status'] or '생성 미실행'}")
            if result["answer"] and (interactive or report["mode"].startswith("실제")):
                print(f"    {result['answer']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", help="실제 OpenAI 임베딩·응답과 임시 Chroma로 비교합니다.")
    parser.add_argument("--question", help="기본 평가 질문 대신 입력한 질문 하나를 비교합니다.")
    parser.add_argument("--approved", type=date.fromisoformat, help="직접 입력한 질문의 결제 승인일(YYYY-MM-DD)")
    parser.add_argument("--json", action="store_true", help="질문별 근거와 결과를 JSON으로 출력합니다.")
    args = parser.parse_args()
    if args.live and not os.getenv("OPENAI_API_KEY"):
        parser.error("--live에는 OPENAI_API_KEY가 필요합니다.")
    if args.approved and not args.question:
        parser.error("--approved는 --question과 함께 사용합니다.")

    cases = (Case("직접 입력", args.question, approved=args.approved),) if args.question else CASES
    sources = load_registry()
    if args.live:
        # 평가 인덱스는 임시 디렉터리에 구축해 앱이 쓰는 Chroma에 영향을 주지 않습니다.
        with TemporaryDirectory(prefix="policy-rag-eval-") as path, OpenAI(timeout=45.0, max_retries=1) as client:
            collection = open_collection(Path(path))
            sync_index(collection, sources, client)

            def search(question, approved):
                return retrieve(collection, client, question, approved, TOP_K)

            def lookup_clause(code):
                return indexed_clause(collection, code)

            rows = {case.name: evaluate(case, search, lookup_clause, client) for case in cases}
    else:
        catalog = defaultdict(list)
        for source in sources.values():
            for text, metadata in extract_chunks(source):
                catalog[metadata["clause"]].append({"text": text, "metadata": metadata})
        search = offline_retriever(catalog)
        rows = {case.name: evaluate(case, search, catalog.__getitem__, None) for case in cases}

    report = {
        "mode": "실제 Chroma·OpenAI 평가" if args.live else "오프라인 문자 유사도 비교 · 답변 생성 미측정",
        "metrics": {} if args.question else summarize(list(rows.values()), args.live),
        "cases": rows,
    }
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        print_report(report, interactive=bool(args.question))


if __name__ == "__main__":
    main()
