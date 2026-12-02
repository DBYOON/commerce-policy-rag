"""출고 전 부분 취소 시 새로 발생하는 기본 배송비를 정책 원문으로 계산합니다."""

import re
from dataclasses import dataclass

from policy_documents import extract_chunks

COUPON = "무료배송 쿠폰"
FREE_SHIPPING = "금액 기준 무료배송"
PAID_SHIPPING = "기본 배송비 결제"
CUSTOMER = "고객 요청"
SELLER = "판매자 사유"


@dataclass(frozen=True)
class ShippingResult:
    deduction: int
    explanation: str
    references: tuple


def active_policy(sources, title, approved):
    day = approved.toordinal()
    matches = [
        source for source in sources.values()
        if source.title == title and source.start <= day <= source.end
    ]
    if len(matches) != 1:
        raise ValueError(f"결제 승인일에 적용할 '{title}' 정책을 한 건으로 확인할 수 없어요.")
    return matches[0]


def policy_clauses(source, *codes):
    # 표시할 원문과 계산에 사용할 숫자를 같은 조항에서 가져옵니다.
    chunks = extract_chunks(source)
    clauses = []
    for code in codes:
        parts = [(text, meta) for text, meta in chunks if meta["clause"] == code]
        if len(parts) != 1:
            raise ValueError(f"'{source.title}'의 {code} 조항을 확인할 수 없어요.")
        text, metadata = parts[0]
        clauses.append({"text": text, "metadata": metadata})
    return tuple(clauses)


def policy_amount(clause, pattern):
    body = clause["text"].split("\n", 2)[-1]
    matches = re.findall(pattern, "".join(body.split()))
    if len(matches) != 1:
        raise ValueError(f"'{clause['metadata']['heading']}'의 기준 금액을 확인할 수 없어요.")
    return int(matches[0].replace(",", ""))


def calculate_partial_shipping(sources, approved, benefit, remaining, reason):
    cancellation = active_policy(sources, "주문 취소 및 환불", approved)
    if reason == SELLER:
        references = policy_clauses(cancellation, "CAN-03")
        explanation = (
            "이미 결제한 기본 배송비 외에 새로 차감되는 배송비가 없어요."
            if benefit == PAID_SHIPPING
            else "판매자 사유로 일부 취소하면 기존 무료배송 혜택을 유지해요."
        )
        return ShippingResult(0, explanation, references)

    references = policy_clauses(cancellation, "CAN-02")
    if benefit == PAID_SHIPPING:
        return ShippingResult(0, "이미 결제한 기본 배송비 외에 새로 차감되는 배송비가 없어요.", references)

    shipping = active_policy(sources, "배송비", approved)
    basic, effective_date = policy_clauses(shipping, "SHP-01", "SHP-04")
    references += (basic, effective_date)
    fee = policy_amount(basic, r"기본배송비는주문당([0-9,]+)원")
    threshold = policy_amount(basic, r"상품할인후금액이([0-9,]+)원이상이면")
    explanation = f"금액 기준 무료배송은 할인 후 {threshold:,}원부터 적용돼요."
    eligible = remaining >= threshold

    if benefit == COUPON:
        coupon = active_policy(sources, "쿠폰 및 프로모션", approved)
        (coupon_clause,) = policy_clauses(coupon, "CPN-02")
        references = (coupon_clause,) + references
        minimum = policy_amount(coupon_clause, r"무료배송쿠폰의최소상품금액은([0-9,]+)원")
        # 쿠폰 기준과 일반 무료배송 기준 중 하나를 충족하면 기본 배송비가 면제됩니다.
        eligible = eligible or remaining >= minimum
        explanation = (
            f"무료배송 쿠폰은 {minimum:,}원부터, 금액 기준 무료배송은 {threshold:,}원부터 적용돼요."
        )

    return ShippingResult(0 if eligible else fee, explanation, references)
