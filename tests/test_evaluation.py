import json
from pathlib import Path

import pytest

from dubai_rag.evaluation import (
    CountingLLM,
    EvalCase,
    calibrate_threshold,
    evaluate,
    load_cases,
    looks_like_abstention,
    threshold_sweep,
)
from dubai_rag.models import Chunk, SearchResult
from dubai_rag.providers import LLMProvider

EVALUATION = Path(__file__).parents[1] / "data" / "evaluation"
CORPUS = Path(__file__).parents[1] / "data" / "corpus"


def _results(sources: list[str]) -> list[SearchResult]:
    return [
        SearchResult(Chunk(str(index), source, source, "text", "", "test", 0), score=1 / index)
        for index, source in enumerate(sources, 1)
    ]


class StubRetriever:
    def search(self, query: str) -> list[SearchResult]:
        sources = ["wrong", "right"] if query == "second" else ["right", "wrong"]
        return _results(sources)


class TableRetriever:
    def __init__(self, table: dict[str, list[str]]):
        self.table = table

    def search(self, query: str) -> list[SearchResult]:
        return _results(self.table[query])


def test_evaluation_calculates_recall_and_mrr():
    metrics = evaluate(
        StubRetriever(),
        [EvalCase("first", ("right",)), EvalCase("second", ("right",))],
    )

    assert metrics["recall_at_1"] == 0.5
    assert metrics["recall_at_3"] == 1.0
    assert metrics["mrr"] == 0.75
    assert metrics["p95_latency_ms"] >= 0


def test_recall_at_5_ndcg_and_duplicate_sources():
    retriever = TableRetriever(
        {
            # Duplicate chunks of one source must not push the relevant source down.
            "dup": ["a", "a", "a", "b", "c", "d", "target"],
            "miss": ["a", "b", "c", "d", "e", "target"],
        }
    )
    metrics = evaluate(
        retriever,
        [EvalCase("dup", ("target",)), EvalCase("miss", ("target",))],
        include_cases=True,
    )

    assert [item["best_rank"] for item in metrics["per_case"]] == [5, 6]
    assert metrics["recall_at_3"] == 0.0
    assert metrics["recall_at_5"] == 0.5
    assert metrics["ndcg_at_5"] == pytest.approx(0.5 * (1 / 2.584962500721156), abs=1e-4)


def test_all_sources_metric_only_counts_complete_cross_document_hits():
    retriever = TableRetriever({"both": ["x", "y"], "one": ["x", "z"], "single": ["x"]})
    metrics = evaluate(
        retriever,
        [
            EvalCase("both", ("x", "y"), "1", "multi_source", True),
            EvalCase("one", ("x", "y"), "2", "multi_source", True),
            EvalCase("single", ("x",), "3", "direct"),
        ],
    )

    assert metrics["recall_at_1"] == 1.0
    assert metrics["all_sources_at_5"] == 0.5
    assert set(metrics["by_type"]) == {"direct", "multi_source"}


def test_v2_dataset_is_well_formed_and_grounded_in_corpus_files():
    corpus = {path.stem for path in CORPUS.glob("*.md")}
    cases = load_cases(EVALUATION / "retrieval_v2.jsonl")
    ids = [case.case_id for case in cases]

    assert len(cases) >= 100
    assert len(set(ids)) == len(ids)
    assert len({case.query for case in cases}) == len(cases)
    for case in cases:
        assert case.expected_sources and set(case.expected_sources) <= corpus
        assert case.kind in {"direct", "paraphrase", "indirect", "multi_detail", "multi_source"}
        if case.requires_all:
            assert len(case.expected_sources) >= 2


def test_unanswerable_set_has_no_expected_sources():
    rows = [
        json.loads(line)
        for line in (EVALUATION / "unanswerable_v2.jsonl").read_text().splitlines()
        if line.strip()
    ]

    assert len(rows) >= 15
    assert all("expected_sources" not in row for row in rows)
    assert {row["type"] for row in rows} == {"near_miss", "dubai_uncovered", "off_domain"}


@pytest.mark.parametrize(
    ("answer", "expected"),
    [
        ("The provided context does not include ticket prices for Burj Khalifa.", True),
        ("There is no information about golf courses in the supplied sources.", True),
        ("I cannot find details about skiing in this guide.", True),
        ("Take the Metro along the main corridor [1].", False),
        ("Hatta is not served by the Metro, so a planned transfer is practical [1].", False),
    ],
)
def test_abstention_classifier(answer: str, expected: bool):
    assert looks_like_abstention(answer) is expected


def test_threshold_calibration_and_sweep():
    answerable = [0.5, 0.6, 0.7, 0.8]
    unanswerable = [0.3, 0.55]

    assert calibrate_threshold(answerable, 0.0) == 0.5
    rows = threshold_sweep(answerable, unanswerable, [0.5, 0.6])
    assert rows[0] == {
        "threshold": 0.5,
        "false_abstention_rate": 0.0,
        "abstention_rate_unanswerable": 0.5,
    }
    assert rows[1]["false_abstention_rate"] == 0.25
    assert rows[1]["abstention_rate_unanswerable"] == 1.0


class ScriptedLLM(LLMProvider):
    def __init__(self, replies: list[str]):
        self.replies = replies

    def chat(self, messages, temperature=0.2):
        return self.replies.pop(0)


def test_counting_llm_flags_unparseable_rerank_replies():
    llm = CountingLLM(ScriptedLLM(['{"a": 3}', "no json here", "{broken: }"]))
    for _ in range(3):
        llm.chat([{"role": "user", "content": "score"}])

    assert llm.stats() == {"calls": 3, "errors": 0, "unparseable": 2}
