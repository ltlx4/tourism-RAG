"""Retrieval and abstention benchmarks.

``dubai-rag-eval`` scores one retrieval configuration on one dataset (v1 behaviour).
``dubai-rag-eval --suite`` runs the full v2 benchmark: every retrieval mode on the same
questions, optional LLM reranking, and abstention on unanswerable questions, and writes
a JSON baseline.
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import re
import subprocess
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from time import perf_counter
from typing import Protocol

import numpy as np

from .config import Settings
from .models import SearchResult
from .providers import (
    EmbeddingProvider,
    LLMProvider,
    ProviderError,
    build_embeddings,
    build_llm,
)
from .retrieval import RETRIEVAL_MODES, HybridRetriever
from .service import RAGService, retrieval_confidence
from .store import ChunkStore

KS = (1, 3, 5)
EVAL_TOP_K = 10


class Retriever(Protocol):
    def search(self, query: str) -> list[SearchResult]: ...


@dataclass(frozen=True)
class EvalCase:
    query: str
    expected_sources: tuple[str, ...]
    case_id: str = ""
    kind: str = "unspecified"
    requires_all: bool = False


def load_cases(path: Path) -> list[EvalCase]:
    cases = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if line.strip():
            item = json.loads(line)
            cases.append(
                EvalCase(
                    item["query"],
                    tuple(item["expected_sources"]),
                    item.get("id", str(number)),
                    item.get("type", "unspecified"),
                    bool(item.get("requires_all", False)),
                )
            )
    return cases


def load_queries(path: Path) -> list[dict[str, str]]:
    return [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]


def ranked_sources(results: list[SearchResult]) -> list[str]:
    """Source ids in rank order, keeping only the first chunk from each source."""
    seen: list[str] = []
    for result in results:
        if result.chunk.source_id not in seen:
            seen.append(result.chunk.source_id)
    return seen


def score_case(sources: list[str], case: EvalCase) -> dict[str, float | int | None]:
    relevant = set(case.expected_sources)
    ranks = [rank for rank, source in enumerate(sources, 1) if source in relevant]
    best = min(ranks) if ranks else None
    dcg = sum(1 / math.log2(rank + 1) for rank in ranks if rank <= 5)
    ideal = sum(1 / math.log2(rank + 1) for rank in range(1, min(len(relevant), 5) + 1))
    return {
        "best_rank": best,
        "reciprocal_rank": 1 / best if best else 0.0,
        "ndcg_at_5": dcg / ideal if ideal else 0.0,
        "all_at_5": relevant <= set(sources[:5]),
    }


def _aggregate(scored: list[dict], cases: list[EvalCase]) -> dict[str, float]:
    count = len(scored) or 1
    metrics: dict[str, float] = {"cases": float(len(scored))}
    for k in KS:
        hits = sum(1 for item in scored if item["best_rank"] and item["best_rank"] <= k)
        metrics[f"recall_at_{k}"] = round(hits / count, 4)
    metrics["mrr"] = round(sum(item["reciprocal_rank"] for item in scored) / count, 4)
    metrics["ndcg_at_5"] = round(sum(item["ndcg_at_5"] for item in scored) / count, 4)
    multi = [item for item, case in zip(scored, cases) if case.requires_all]
    if multi:
        metrics["all_sources_at_5"] = round(sum(item["all_at_5"] for item in multi) / len(multi), 4)
    return metrics


def evaluate(
    retriever: Retriever, cases: list[EvalCase], include_cases: bool = False
) -> dict[str, object]:
    """Recall@1/3/5, MRR and nDCG@5 at source level, plus retrieval latency.

    Recall@k counts a case as a hit when any expected source appears in the top k
    distinct sources. ``all_sources_at_5`` is reported for cases marked
    ``requires_all`` and counts a hit only when every expected source is in the top 5.
    """
    scored = []
    durations = []
    for case in cases:
        started = perf_counter()
        results = retriever.search(case.query)
        durations.append((perf_counter() - started) * 1000)
        scored.append(score_case(ranked_sources(results), case))
    metrics: dict[str, object] = dict(_aggregate(scored, cases))
    metrics["mean_latency_ms"] = round(float(np.mean(durations)), 2) if durations else 0.0
    metrics["p95_latency_ms"] = round(float(np.percentile(durations, 95)), 2) if durations else 0.0
    kinds = sorted({case.kind for case in cases})
    if len(kinds) > 1:
        metrics["by_type"] = {
            kind: _aggregate(
                [item for item, case in zip(scored, cases) if case.kind == kind],
                [case for case in cases if case.kind == kind],
            )
            for kind in kinds
        }
    if include_cases:
        metrics["per_case"] = [
            {"id": case.case_id, "best_rank": item["best_rank"]}
            for case, item in zip(cases, scored)
        ]
    return metrics


# --- Abstention -------------------------------------------------------------------------

_ABSTAIN_PATTERNS = re.compile(
    r"""
    \b(?:context|guide|sources?|information|passages?|documents?|materials?)\b
        [^.\n]{0,80}\b(?:does\ not|doesn't|do\ not|don't|did\ not)\b[^.\n]{0,60}
        \b(?:contain|include|provide|mention|cover|specify|support|list|state|have
           |offer|address|give)
    | \b(?:no|not\ enough|insufficient)\s+(?:specific\s+)?(?:information|details?|data)\b
    | \bnot\s+(?:covered|mentioned|included|provided|specified|available|addressed)\s+in\b
    | \b(?:cannot|can't|can\ not|unable\ to)\s+
        (?:find|provide|answer|confirm|determine|give|help)
    | \boutside\s+(?:the|my|this)\s+(?:scope|context|guide)
    | \bI\ don't\ have\ information\b
    """,
    re.IGNORECASE | re.VERBOSE,
)


def looks_like_abstention(answer: str) -> bool:
    """Heuristic: the answer says the supplied context does not support an answer.

    This is a keyword classifier, so it can miss abstentions phrased unusually and can
    flag answers that answer the question but also note a missing detail. The raw
    answers are stored with the benchmark so the classification can be audited.
    """
    return bool(_ABSTAIN_PATTERNS.search(answer))


def confidence_scores(retriever: Retriever, queries: dict[str, str]) -> dict[str, float]:
    """The service's abstention signal (best semantic similarity among the chunks the
    default retriever returns) for each query id."""
    scores = {}
    for query_id, query in queries.items():
        confidence = retrieval_confidence(retriever.search(query))
        scores[query_id] = float(confidence) if confidence is not None else 0.0
    return scores


def calibrate_threshold(scores: list[float], max_false_abstention: float = 0.05) -> float:
    """Largest threshold that would refuse at most ``max_false_abstention`` of answerable
    calibration questions (the lower percentile of their best similarity)."""
    return round(float(np.percentile(scores, max_false_abstention * 100)), 4)


def threshold_sweep(
    answerable: list[float], unanswerable: list[float], thresholds: list[float]
) -> list[dict[str, float]]:
    rows = []
    for threshold in thresholds:
        rows.append(
            {
                "threshold": round(threshold, 3),
                "false_abstention_rate": round(
                    float(np.mean([score < threshold for score in answerable])), 4
                ),
                "abstention_rate_unanswerable": round(
                    float(np.mean([score < threshold for score in unanswerable])), 4
                ),
            }
        )
    return rows


# --- Suite ------------------------------------------------------------------------------


def _git_commit() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _cpu() -> str:
    try:
        return subprocess.run(
            ["sysctl", "-n", "machdep.cpu.brand_string"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return platform.processor() or platform.machine()


def _retriever(
    store: ChunkStore,
    embeddings: EmbeddingProvider,
    settings: Settings,
    mode: str,
    llm: LLMProvider | None = None,
) -> HybridRetriever:
    return HybridRetriever(
        store,
        embeddings,
        llm,
        settings.candidate_k,
        EVAL_TOP_K,
        enable_rerank=llm is not None,
        mode=mode,
    )


class CountingLLM(LLMProvider):
    """Wraps an LLM to count calls, provider errors and replies without a JSON object.

    The reranker silently keeps fusion order when the LLM fails, so the benchmark
    records how often that happened instead of hiding it inside the rerank metrics.
    """

    def __init__(self, inner: LLMProvider):
        self.inner = inner
        self.calls = 0
        self.errors = 0
        self.unparseable = 0

    def chat(self, messages: list[dict[str, str]], temperature: float = 0.2) -> str:
        self.calls += 1
        try:
            reply = self.inner.chat(messages, temperature)
        except ProviderError:
            self.errors += 1
            raise
        match = re.search(r"\{[^{}]*\}", reply, re.DOTALL)
        try:
            parsed = json.loads(match.group(0)) if match else None
        except json.JSONDecodeError:
            parsed = None
        if not isinstance(parsed, dict):
            self.unparseable += 1
        return reply

    def stats(self) -> dict[str, int]:
        return {"calls": self.calls, "errors": self.errors, "unparseable": self.unparseable}


def _log(message: str) -> None:
    print(message, flush=True)


def run_suite(args: argparse.Namespace) -> dict[str, object]:
    settings = Settings.from_env()
    store = ChunkStore(settings.database_path)
    embeddings = build_embeddings(settings)
    indexed_with = store.metadata().get("embedding_provider")
    if indexed_with != embeddings.name:
        raise SystemExit(
            f"Index uses {indexed_with}, configuration uses {embeddings.name}; run ingest."
        )
    cases = load_cases(args.dataset)
    unanswerable = load_queries(args.unanswerable)
    embeddings.embed(["warm up the embedding model"])

    report: dict[str, object] = {
        "benchmark_version": 2,
        "measured_at": date.today().isoformat(),
        "git_commit": _git_commit(),
        "environment": {
            "cpu": _cpu(),
            "embedding": embeddings.name,
            "llm": f"{settings.llm_provider}:{settings.llm_model}",
            "chunks": store.count(),
            "corpus_topics": len(list(settings.corpus_path.glob("*.md"))),
            "candidate_k": settings.candidate_k,
            "eval_top_k": EVAL_TOP_K,
        },
        "datasets": {
            "answerable": str(args.dataset),
            "answerable_cases": len(cases),
            "answerable_by_type": {
                kind: sum(case.kind == kind for case in cases)
                for kind in sorted({case.kind for case in cases})
            },
            "unanswerable": str(args.unanswerable),
            "unanswerable_cases": len(unanswerable),
            "unanswerable_by_type": {
                kind: sum(item["type"] == kind for item in unanswerable)
                for kind in sorted({item["type"] for item in unanswerable})
            },
        },
    }

    per_case = {
        case.case_id: {
            "id": case.case_id,
            "type": case.kind,
            "query": case.query,
            "expected_sources": list(case.expected_sources),
            "best_rank": {},
        }
        for case in cases
    }
    retrieval: dict[str, object] = {}
    for mode in ("lexical", "semantic", "rrf", "hybrid"):
        _log(f"[retrieval] {mode} on {len(cases)} cases")
        metrics = evaluate(_retriever(store, embeddings, settings, mode), cases, True)
        for item in metrics.pop("per_case"):
            per_case[item["id"]]["best_rank"][mode] = item["best_rank"]
        retrieval[mode] = metrics
    report["retrieval"] = retrieval
    if args.v1_dataset.exists():
        v1 = load_cases(args.v1_dataset)
        report["v1_smoke"] = {
            "dataset": str(args.v1_dataset),
            "cases": len(v1),
            **{
                mode: {
                    key: value
                    for key, value in evaluate(
                        _retriever(store, embeddings, settings, mode), v1
                    ).items()
                    if key in ("recall_at_1", "recall_at_3", "recall_at_5", "mrr")
                }
                for mode in ("lexical", "semantic", "rrf", "hybrid")
            },
        }

    if args.rerank:
        llm = CountingLLM(build_llm(settings))
        llm.chat([{"role": "user", "content": "Reply with {}"}], temperature=0)  # load model
        llm.calls = llm.unparseable = 0
        step = max(1, math.ceil(len(cases) / args.rerank_sample)) if args.rerank_sample else 1
        subset = cases[::step]
        _log(f"[rerank] hybrid+rerank on {len(subset)} cases (every {step} case(s))")
        reranked = evaluate(_retriever(store, embeddings, settings, "hybrid", llm), subset, True)
        for item in reranked.pop("per_case"):
            per_case[item["id"]]["best_rank"]["hybrid+rerank"] = item["best_rank"]
        plain = evaluate(_retriever(store, embeddings, settings, "hybrid"), subset)
        report["rerank"] = {
            "llm": f"{settings.llm_provider}:{settings.llm_model}",
            "cases": len(subset),
            "subset": "all cases" if step == 1 else f"every {step}th case in file order",
            "hybrid": plain,
            "hybrid+rerank": reranked,
            "llm_calls": llm.stats(),
        }
    report["per_case"] = list(per_case.values())

    if args.abstention:
        report["abstention"] = run_abstention(
            args, settings, store, embeddings, cases, unanswerable
        )
    return report


def run_abstention(
    args: argparse.Namespace,
    settings: Settings,
    store: ChunkStore,
    embeddings: EmbeddingProvider,
    cases: list[EvalCase],
    unanswerable: list[dict[str, str]],
) -> dict[str, object]:
    _log("[abstention] semantic confidence scores")
    default = HybridRetriever(store, embeddings, None, settings.candidate_k, settings.top_k, False)
    answerable_scores = confidence_scores(default, {case.case_id: case.query for case in cases})
    unanswerable_scores = confidence_scores(
        default, {item["id"]: item["query"] for item in unanswerable}
    )
    # Calibrate on half the answerable questions only; never on the unanswerable set.
    calibration = [case for index, case in enumerate(cases) if index % 2 == 0]
    held_out = [case for index, case in enumerate(cases) if index % 2 == 1]
    threshold = calibrate_threshold([answerable_scores[case.case_id] for case in calibration])
    held_out_scores = [answerable_scores[case.case_id] for case in held_out]
    unanswerable_values = list(unanswerable_scores.values())
    result: dict[str, object] = {
        "signal": (
            f"best cosine similarity ({embeddings.name}) among the chunks returned by the "
            "default hybrid retriever"
        ),
        "threshold_rule": (
            "5th percentile of best similarity on the even-indexed half of the answerable "
            "set; the unanswerable set is not used for calibration"
        ),
        "threshold": threshold,
        "score_summary": {
            "answerable": _summary(list(answerable_scores.values())),
            "unanswerable": _summary(unanswerable_values),
        },
        "threshold_only": {
            "held_out_answerable_cases": len(held_out),
            "false_abstention_rate_held_out": round(
                float(np.mean([score < threshold for score in held_out_scores])), 4
            ),
            "abstention_rate_unanswerable": round(
                float(np.mean([score < threshold for score in unanswerable_values])), 4
            ),
        },
        "sweep": threshold_sweep(
            list(answerable_scores.values()),
            unanswerable_values,
            [round(value, 3) for value in np.arange(0.40, 0.801, 0.025)],
        ),
    }

    if args.answer_sample:
        llm = build_llm(settings)
        retriever = HybridRetriever(
            store, embeddings, llm, settings.candidate_k, settings.top_k, False
        )
        service = RAGService(settings, retriever, llm)
        step = max(1, math.ceil(len(held_out) / args.answer_sample))
        answer_cases = held_out[::step]
        rows = []
        queries = [(item["id"], item["type"], item["query"], False) for item in unanswerable] + [
            (case.case_id, case.kind, case.query, True) for case in answer_cases
        ]
        for number, (case_id, kind, query, answerable) in enumerate(queries, 1):
            _log(f"[abstention] LLM answer {number}/{len(queries)} {case_id}")
            started = perf_counter()
            try:
                response = service.answer(query)
            except ProviderError as exc:
                rows.append(
                    {
                        "id": case_id,
                        "type": kind,
                        "answerable": answerable,
                        "query": query,
                        "error": str(exc),
                    }
                )
                continue
            confidence = response["retrieval_confidence"]
            llm_abstained = looks_like_abstention(str(response["answer"]))
            rows.append(
                {
                    "id": case_id,
                    "type": kind,
                    "answerable": answerable,
                    "query": query,
                    "retrieval_confidence": round(confidence, 4) if confidence else None,
                    "llm_abstained": llm_abstained,
                    "threshold_abstained": bool(confidence is None or confidence < threshold),
                    "seconds": round(perf_counter() - started, 1),
                    "answer": response["answer"],
                }
            )
        result["llm_answers"] = {
            "llm": f"{settings.llm_provider}:{settings.llm_model}",
            "classifier": "keyword heuristic (looks_like_abstention); raw answers included",
            "answerable_sample": f"{len(answer_cases)} held-out answerable cases",
            "errors": sum("error" in row for row in rows),
            "before": _abstention_rates(rows, use_threshold=False),
            "after_threshold": _abstention_rates(rows, use_threshold=True),
            "answers": rows,
        }
    return result


def _summary(values: list[float]) -> dict[str, float]:
    return {
        "min": round(float(np.min(values)), 4),
        "p05": round(float(np.percentile(values, 5)), 4),
        "median": round(float(np.median(values)), 4),
        "max": round(float(np.max(values)), 4),
    }


def _abstention_rates(rows: list[dict], use_threshold: bool) -> dict[str, object]:
    def abstained(row: dict) -> bool:
        return row["llm_abstained"] or (use_threshold and row["threshold_abstained"])

    rows = [row for row in rows if "error" not in row]
    unanswerable = [row for row in rows if not row["answerable"]]
    answerable = [row for row in rows if row["answerable"]]
    kinds = sorted({row["type"] for row in unanswerable})
    return {
        "abstention_rate_unanswerable": round(
            float(np.mean([abstained(row) for row in unanswerable])), 4
        ),
        "by_type": {
            kind: round(
                float(np.mean([abstained(row) for row in unanswerable if row["type"] == kind])),
                4,
            )
            for kind in kinds
        },
        "false_abstention_rate_answerable": round(
            float(np.mean([abstained(row) for row in answerable])), 4
        )
        if answerable
        else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark retrieval quality")
    parser.add_argument("--dataset", type=Path, default=None)
    parser.add_argument("--mode", choices=RETRIEVAL_MODES, default="hybrid")
    parser.add_argument("--rerank", action="store_true", help="Enable LLM reranking")
    parser.add_argument("--suite", action="store_true", help="Run the full v2 benchmark")
    parser.add_argument(
        "--unanswerable", type=Path, default=Path("data/evaluation/unanswerable_v2.jsonl")
    )
    parser.add_argument("--v1-dataset", type=Path, default=Path("data/evaluation/retrieval.jsonl"))
    parser.add_argument(
        "--rerank-sample",
        type=int,
        default=0,
        help="With --suite --rerank, rerank only about this many evenly spaced cases",
    )
    parser.add_argument(
        "--abstention", action="store_true", help="With --suite, measure abstention"
    )
    parser.add_argument(
        "--answer-sample",
        type=int,
        default=0,
        help="With --abstention, also generate LLM answers for the unanswerable set and "
        "about this many held-out answerable cases",
    )
    parser.add_argument("--output", type=Path, default=None, help="Write the report as JSON")
    args = parser.parse_args()

    if args.suite:
        args.dataset = args.dataset or Path("data/evaluation/retrieval_v2.jsonl")
        report = run_suite(args)
    else:
        args.dataset = args.dataset or Path("data/evaluation/retrieval.jsonl")
        settings = Settings.from_env()
        embeddings = build_embeddings(settings)
        llm = build_llm(settings) if args.rerank else None
        retriever = HybridRetriever(
            ChunkStore(settings.database_path),
            embeddings,
            llm,
            settings.candidate_k,
            max(settings.top_k, max(KS)),
            args.rerank,
            args.mode,
        )
        report = evaluate(retriever, load_cases(args.dataset))
    text = json.dumps(report, indent=2, ensure_ascii=False)
    if args.output:
        args.output.write_text(text + "\n", encoding="utf-8")
        _log(f"Wrote {args.output}")
    else:
        print(text)


if __name__ == "__main__":
    main()
