"""검색 결과 수를 조정하고 동일 조건에서 검색 모델을 시험한다."""

import os

import pandas as pd
import streamlit as st
from openai import OpenAIError

from config import DEFAULT_TOP_K, EVALUATION_TOP_K, MAX_TOP_K
from evaluation.evaluator import current_chunks, evaluate, evaluation_cases
from rag.catalog import rebuild as rebuild_policies
from rag.embedding import KURE, OPENAI_SMALL
from rag.retriever import retrieve
from rag.vectorstore import IndexState, read_index
from ui.sources import clause_label, literal, show_source


def _show_prepare_button(*, compare: bool) -> None:
    if compare:
        st.caption("모델 비교를 준비하면 등록된 정책 본문을 OpenAI 임베딩 API에 전송하며 사용료가 발생할 수 있습니다.")
    else:
        st.info("등록된 정책 문서로 검색을 준비해 주세요.")
    if not st.button("모델 비교 준비" if compare else "검색 준비"):
        return
    try:
        if compare and not os.getenv("OPENAI_API_KEY"):
            raise ValueError("모델 비교를 준비하려면 OPENAI_API_KEY를 설정해 주세요.")
        with st.spinner("정책 검색을 준비하고 있어요."):
            rebuild_policies(compare=compare)
        st.rerun()
    except ValueError as error:
        st.warning(str(error))
    except ModuleNotFoundError:
        st.error("KURE-v1 실행에 필요한 패키지를 설치해 주세요.")
    except (OpenAIError, OSError, RuntimeError):
        st.error("검색을 준비하지 못했어요. 로컬 모델과 API 연결 상태를 확인해 주세요.")


def _show_results(index: IndexState) -> None:
    with st.form("search-test", enter_to_submit=False):
        question = st.text_input(
            "검색 테스트 질문", value=st.session_state.get("last_question", ""),
            placeholder="제주도도 무료배송인가요?",
        )
        options, comparison = st.columns(2, vertical_alignment="bottom")
        top_k = options.number_input("검색 결과 수(Top-K)", 1, MAX_TOP_K, DEFAULT_TOP_K)
        compare = comparison.checkbox(
            "OpenAI 모델과 비교", disabled=OPENAI_SMALL.collection not in index.collections,
        )
        st.caption("Top-K만 바꾸면 현재 인덱스로 다시 검색해요. 현재 유효한 정책을 대상으로 검색합니다.")
        submitted = st.form_submit_button("검색 실행", type="primary")
    if submitted:
        st.session_state.pop("search_test_results", None)
        try:
            with st.spinner("선택한 조건으로 정책을 검색하고 있어요."):
                original = st.session_state.get("main_search")
                if original and (original.question, original.top_k, original.index_version) == (
                    question.strip(), top_k, index.version,
                ):
                    primary = original
                else:
                    primary = retrieve(question, top_k, index, KURE)
                secondary = retrieve(question, top_k, index, OPENAI_SMALL) if compare else None
            st.session_state.search_test_results = (primary, secondary)
        except ValueError as error:
            st.warning(str(error))
        except ModuleNotFoundError:
            st.error("KURE-v1 실행에 필요한 패키지를 설치해 주세요.")
        except (OpenAIError, OSError, RuntimeError):
            st.error("검색을 완료하지 못했어요. 모델과 인덱스 연결 상태를 확인해 주세요.")

    results = st.session_state.get("search_test_results")
    if results is None or results[0].index_version != index.version:
        return
    primary, secondary = results
    st.subheader("조항 검색 결과")
    st.markdown(f"**검색한 질문**　{literal(primary.question)}")
    st.write(f"각 모델이 질문과 가깝다고 판단한 조항 본문을 상위 {primary.top_k}개까지 순서대로 표시합니다.")
    try:
        chunks = current_chunks()
        required = evaluation_cases(chunks).get(primary.question, (None, set()))[1]
    except ValueError as error:
        st.warning(f"평가 기준을 확인할 수 없어 검색 결과만 표시합니다. {error}")
        required = set()
    else:
        if not required:
            st.info("이 질문은 평가 목록에 없어 검색 순위만 표시합니다. 등록된 질문은 답변에 필요한 조항을 얼마나 찾았는지도 보여줍니다.")
    displayed = [(KURE.display_name, primary)]
    if secondary is not None:
        displayed.append((OPENAI_SMALL.name, secondary))
    for column, (name, result) in zip(st.columns(len(displayed)), displayed, strict=True):
        with column:
            st.subheader(f"검색 모델 · {name}")
            missing = required - {hit.chunk.chunk_id for hit in result.hits}
            if required:
                st.markdown(f"**필수 근거 {len(required)}개 중 {len(required) - len(missing)}개 찾음**")
            if not result.hits:
                st.info("현재 유효한 검색 근거가 없어요.")
            for rank, hit in enumerate(result.hits, start=1):
                show_source(hit.chunk, section=name, rank=rank, required=hit.chunk.chunk_id in required)
            if missing:
                names = [literal(clause_label(c)) for c in chunks if c.chunk_id in missing]
                st.warning("놓친 필수 근거　" + ", ".join(names))
    with st.expander("검색 소요 시간 보기"):
        st.write("검색 시간은 질문을 벡터로 바꾸고 관련 조항을 찾는 데 걸린 시간입니다.")
        for name, result in displayed:
            st.markdown(f"**{name}** · 검색 {result.elapsed:.2f}초")
        if primary.model_load_elapsed >= 0.01:
            st.write(f"KURE-v1은 검색 전에 로컬 모델을 준비하는 데 {primary.model_load_elapsed:.2f}초가 추가로 걸렸습니다.")
        if secondary is not None:
            st.write("OpenAI 모델의 검색 시간에는 API 응답을 기다린 시간도 포함됩니다.")


def _show_evaluation(index: IndexState) -> None:
    with st.expander("정책 질문 10개로 검색 성능 비교"):
        if OPENAI_SMALL.collection not in index.collections:
            _show_prepare_button(compare=True)
            return
        st.write("KURE-v1과 text-embedding-3-small이 같은 10개 질문에서 필요한 정책 조항을 모두 찾았는지 비교합니다.")
        st.caption("상위 3개·5개·8개 결과를 각각 평가합니다. 실행 시 OpenAI 임베딩 API를 호출합니다.")
        top_k = st.radio("비교할 검색 범위", EVALUATION_TOP_K, index=EVALUATION_TOP_K.index(DEFAULT_TOP_K),
                         format_func=lambda k: f"상위 {k}개", horizontal=True)
        if st.button("두 모델 비교 실행", key="evaluate-models"):
            try:
                chunks = current_chunks()
                cases = evaluation_cases(chunks)
                with st.spinner("등록된 질문으로 검색 품질을 측정하고 있어요."):
                    rows, missing = evaluate(index, cases)
                    labels = {c.chunk_id: clause_label(c) for c in chunks}
                    st.session_state.model_comparison = (index.version, rows, missing, cases, labels)
            except ValueError as error:
                st.warning(str(error))
            except ModuleNotFoundError:
                st.error("KURE-v1 실행에 필요한 패키지를 설치해 주세요.")
            except (OpenAIError, OSError, RuntimeError):
                st.error("평가를 완료하지 못했어요. 모델과 인덱스 연결 상태를 확인해 주세요.")
        previous = st.session_state.get("model_comparison")
        if previous is None or previous[0] != index.version:
            return
        _, rows, missing, cases, labels = previous
        if top_k not in missing:
            st.info("이전에 실행한 평가에는 이 범위의 결과가 없습니다. ‘두 모델 비교 실행’을 눌러 주세요.")
            return
        models = (KURE.display_name, OPENAI_SMALL.display_name)
        results = missing[top_k]
        st.markdown("**필수 조항을 모두 찾은 질문**")
        for column, model in zip(st.columns(2), models, strict=True):
            complete = sum(not misses[model] for misses in results.values())
            column.metric(model, f"{complete} / {len(results)}문항")

        st.subheader("어떤 질문에서 무엇을 놓쳤나요?")
        show_all = st.checkbox("두 모델 모두 전부 찾은 질문도 보기")
        visible = 0
        for question, misses in results.items():
            if not show_all and not any(misses.values()):
                continue
            visible += 1
            category, required = cases[question]
            with st.container(border=True, key=f"section_eval_{visible}"):
                st.markdown(f"**{question}**")
                st.markdown(f"**필요한 조항**　" + ", ".join(sorted(literal(labels[i]) for i in required)))
                for model in models:
                    omitted = sorted(literal(labels[i]) for i in misses[model])
                    if omitted:
                        st.warning(f"**{model}** · 놓친 조항　" + ", ".join(omitted))
                    else:
                        st.badge(f"{model} · 모두 찾음", color="green")
        if not visible:
            st.success("두 모델 모두 모든 질문에서 필요한 조항을 전부 찾았습니다.")

        if st.checkbox("상세 지표와 CSV 보기"):
            frame = pd.DataFrame(rows)
            st.caption("Recall은 질문별 필수 조항 회수율의 평균, nDCG는 필수 조항이 상위에 나올수록 높아지는 점수입니다.")
            st.dataframe(frame[frame["Top-K"] == top_k], hide_index=True)
            st.download_button("전체 상세 지표 CSV 다운로드", frame.to_csv(index=False),
                               "search-evaluation.csv", "text/csv")


def show_comparison() -> None:
    index = read_index()
    if index is None:
        _show_prepare_button(compare=False)
        return
    _show_results(index)
    _show_evaluation(index)
