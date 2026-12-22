"""Evaluation harness: answer regression gates, and retrieval metrics that need no LLM calls (#142)."""

from __future__ import annotations

import argparse
import importlib
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Any, Sequence


@dataclass
class EvaluationThresholds:
    min_results: int = 1
    min_citations: int = 1


def _validate_thresholds(thresholds: EvaluationThresholds) -> None:
    if thresholds.min_results < 0:
        raise ValueError("min_results must be >= 0")
    if thresholds.min_citations < 0:
        raise ValueError("min_citations must be >= 0")


def load_cases(cases_path: Path) -> list[dict[str, Any]]:
    payload = json.loads(cases_path.read_text(encoding="utf-8"))
    if not isinstance(payload, list):
        raise ValueError("evaluation cases file must contain a list")
    if len(payload) == 0:
        raise ValueError("evaluation cases file must contain at least one case")
    return payload


def run_regression_gates(engine, cases: list[dict[str, Any]], thresholds: EvaluationThresholds) -> dict[str, Any]:
    _validate_thresholds(thresholds)
    if len(cases) == 0:
        raise ValueError("evaluation cases must contain at least one case")

    results = []
    for case in cases:
        if not isinstance(case, dict):
            raise ValueError("each evaluation case must be a JSON object")

        query = str(case.get("query", "")).strip()
        top_k = int(case.get("top_k", 5))
        if not query:
            raise ValueError("each evaluation case must include a non-empty query")
        if top_k <= 0:
            raise ValueError("each evaluation case must include top_k > 0")

        expected_min_results = int(case.get("min_results", thresholds.min_results))
        expected_min_citations = int(case.get("min_citations", thresholds.min_citations))
        if expected_min_results < 0:
            raise ValueError("min_results must be >= 0")
        if expected_min_citations < 0:
            raise ValueError("min_citations must be >= 0")

        payload = engine.answer(query, top_k=top_k)
        observed_results = len(payload.get("results", []))
        observed_citations = len(payload.get("citations", []))
        passed = observed_results >= expected_min_results and observed_citations >= expected_min_citations

        results.append(
            {
                "query": query,
                "top_k": top_k,
                "observed_results": observed_results,
                "observed_citations": observed_citations,
                "expected_min_results": expected_min_results,
                "expected_min_citations": expected_min_citations,
                "passed": passed,
            }
        )

    passed_cases = sum(1 for item in results if item["passed"])
    return {
        "total_cases": len(results),
        "passed_cases": passed_cases,
        "failed_cases": len(results) - passed_cases,
        "pass": passed_cases == len(results),
        "results": results,
    }


@dataclass
class RetrievalThresholds:
    """Gates for ``run_retrieval_eval``. ``min_hit_rate`` applies at the largest k."""

    min_hit_rate: float = 0.0
    min_mrr: float = 0.0


def _normalize_for_match(text: Any) -> str:
    """Lower-case and collapse whitespace, so line breaks and spacing do not hide a match."""
    return " ".join(str(text).lower().split())


def _result_haystack(metadata: dict[str, Any], result_text: str) -> str:
    """The text an expectation is matched against.

    For a chunk it is the chunk only: the record also carries the whole source document, and matching
    that would count every chunk of the document as correct. For an unchunked record it is every
    string field, so an expectation can name a value from any column.
    """
    if "chunk_index" in metadata:
        return _normalize_for_match(result_text)
    return _normalize_for_match(" ".join(value for value in metadata.values() if isinstance(value, str)))


def _retrieval_expectations(case: dict[str, Any], position: int) -> tuple[list[str], set[int]]:
    expected_text = case.get("expected_text", [])
    if isinstance(expected_text, str):
        expected_text = [expected_text]
    expected_ids = case.get("expected_record_ids", [])
    if isinstance(expected_ids, int) and not isinstance(expected_ids, bool):
        expected_ids = [expected_ids]
    if not isinstance(expected_text, list) or not isinstance(expected_ids, list):
        raise ValueError(f"case {position}: expected_text and expected_record_ids must be lists")
    phrases = [_normalize_for_match(phrase) for phrase in expected_text]
    if any(not phrase for phrase in phrases):
        raise ValueError(f"case {position}: expected_text entries must be non-empty")
    try:
        ids = {int(record_id) for record_id in expected_ids}
    except (TypeError, ValueError) as exc:
        raise ValueError(f"case {position}: expected_record_ids must be integers") from exc
    if not phrases and not ids:
        raise ValueError(
            f"case {position} ({case.get('query')!r}) has no expectation: add expected_text (a phrase "
            "the right result contains) or expected_record_ids"
        )
    return phrases, ids


def run_retrieval_eval(
    engine,
    cases: list[dict[str, Any]],
    thresholds: RetrievalThresholds | None = None,
    k_values: Sequence[int] = (1, 3, 5),
    mode: str | None = None,
) -> dict[str, Any]:
    """Measure whether ``engine.search()`` returns the right records, and what its results cost.

    Each case is ``{"query": ..., "expected_text": ..., "expected_record_ids": ...}`` with at least
    one expectation. A result is correct when it contains any ``expected_text`` phrase (compared
    case- and whitespace-insensitively against its text and string fields) or its record id is in
    ``expected_record_ids``. Prefer ``expected_text``: record ids change when chunking changes.

    Only ``search()`` is called, so a run costs one embedding request per case and no LLM requests.

    ``mode`` ("semantic", "keyword" or "hybrid") is passed to ``search()``; None uses the engine's
    own ``search_mode``. Run the same cases with two modes to compare them. Keyword mode makes no
    embedding requests.

    Returns hit rate at each k (the share of cases with a correct result in the top k), MRR (mean of
    1/rank of the first correct result, 0 when there is none), the mean estimated tokens of the
    results an agent would read, mean latency, and ``pass`` against ``thresholds``.
    """
    from .engine import RagSearchEngine, estimate_tokens

    thresholds = thresholds or RetrievalThresholds()
    if not 0.0 <= thresholds.min_hit_rate <= 1.0 or not 0.0 <= thresholds.min_mrr <= 1.0:
        raise ValueError("min_hit_rate and min_mrr must be between 0 and 1")
    k_values = sorted({int(k) for k in k_values})
    if not k_values or k_values[0] <= 0:
        raise ValueError("k_values must contain positive integers")
    if len(cases) == 0:
        raise ValueError("evaluation cases must contain at least one case")
    depth = k_values[-1]

    results = []
    for position, case in enumerate(cases, start=1):
        if not isinstance(case, dict):
            raise ValueError("each evaluation case must be a JSON object")
        query = str(case.get("query", "")).strip()
        if not query:
            raise ValueError("each evaluation case must include a non-empty query")
        phrases, ids = _retrieval_expectations(case, position)

        started = perf_counter()
        retrieved = engine.search(query, top_k=depth, **({} if mode is None else {"mode": mode}))
        latency_ms = round((perf_counter() - started) * 1000.0, 3)

        first_hit_rank = None
        retrieved_ids = []
        result_tokens = 0
        for rank, result in enumerate(retrieved[:depth], start=1):
            metadata = result.get("metadata") or {}
            record_id = (result.get("citation") or {}).get("record_id")
            retrieved_ids.append(record_id)
            result_text = RagSearchEngine._result_text(metadata)
            result_tokens += estimate_tokens(result_text)
            if first_hit_rank is None:
                haystack = _result_haystack(metadata, result_text)
                if record_id in ids or any(phrase in haystack for phrase in phrases):
                    first_hit_rank = rank

        results.append(
            {
                "query": query,
                "first_hit_rank": first_hit_rank,
                "reciprocal_rank": 0.0 if first_hit_rank is None else round(1.0 / first_hit_rank, 4),
                "retrieved_record_ids": retrieved_ids,
                "result_tokens": result_tokens,
                "latency_ms": latency_ms,
            }
        )

    total = len(results)
    ranks = [item["first_hit_rank"] for item in results]
    hit_rate = {str(k): round(sum(1 for rank in ranks if rank is not None and rank <= k) / total, 4) for k in k_values}
    mrr = round(sum(item["reciprocal_rank"] for item in results) / total, 4)
    passed = hit_rate[str(depth)] >= thresholds.min_hit_rate and mrr >= thresholds.min_mrr
    return {
        "total_cases": total,
        "k_values": k_values,
        "hit_rate": hit_rate,
        "mrr": mrr,
        "mean_result_tokens": round(sum(item["result_tokens"] for item in results) / total, 1),
        "mean_latency_ms": round(sum(item["latency_ms"] for item in results) / total, 3),
        "mode": mode or getattr(engine, "search_mode", "semantic"),
        "embedding_requests": 0 if (mode or getattr(engine, "search_mode", "semantic")) == "keyword" else total,
        "llm_requests": 0,
        "missed_queries": [item["query"] for item in results if item["first_hit_rank"] is None],
        "thresholds": {"min_hit_rate": thresholds.min_hit_rate, "min_mrr": thresholds.min_mrr},
        "pass": passed,
        "results": results,
    }


def _load_engine_factory(path: str):
    if "." not in path:
        raise ValueError("engine factory must be a dotted path, e.g. module.factory")
    module_name, attr_name = path.rsplit(".", 1)
    module = importlib.import_module(module_name)
    factory = getattr(module, attr_name)
    if not callable(factory):
        raise ValueError("engine factory path must point to a callable")
    return factory


def _run_cli(argv: list[str] | None = None) -> int:
    # Subcommands that live in their own modules: "agent ...", "generate ..." (#151) and "report ...".
    arguments = sys.argv[1:] if argv is None else list(argv)
    subcommands = {"agent": ".agent_eval", "generate": ".eval_generation", "report": ".eval_report"}
    if arguments and arguments[0] in subcommands:
        module = importlib.import_module(subcommands[arguments[0]], __package__)
        return module._run_cli(arguments[1:])

    parser = argparse.ArgumentParser(description="Run ragsearch evaluation regression gates")
    parser.add_argument(
        "--engine-factory",
        required=True,
        help="Dotted path to callable that returns an engine (e.g. mymodule.build_engine)",
    )
    parser.add_argument("--cases", required=True, help="Path to JSON file with evaluation cases")
    parser.add_argument("--min-results", type=int, default=1, help="Default minimum expected retrieval results")
    parser.add_argument("--min-citations", type=int, default=1, help="Default minimum expected citations")
    parser.add_argument("--summary-only", action="store_true", help="Print only pass/fail summary")
    parser.add_argument(
        "--retrieval",
        action="store_true",
        help="Measure retrieval only (hit rate, MRR, result tokens) with search(); makes no LLM calls. "
        "Cases need expected_text or expected_record_ids",
    )
    parser.add_argument("--k", default="1,3,5", help="With --retrieval: comma-separated k values (default 1,3,5)")
    parser.add_argument(
        "--min-hit-rate", type=float, default=0.0, help="With --retrieval: minimum hit rate at the largest k (0-1)"
    )
    parser.add_argument("--min-mrr", type=float, default=0.0, help="With --retrieval: minimum MRR (0-1)")
    parser.add_argument(
        "--mode",
        choices=["semantic", "keyword", "hybrid"],
        help="With --retrieval: search mode to measure (default: the engine's own search_mode)",
    )
    args = parser.parse_args(argv)

    cases = load_cases(Path(args.cases))
    if args.retrieval:
        try:
            k_values = [int(value) for value in str(args.k).split(",") if value.strip()]
        except ValueError:
            parser.error("--k must be a comma-separated list of integers, e.g. 1,3,5")
        engine = _load_engine_factory(args.engine_factory)()
        summary = run_retrieval_eval(
            engine,
            cases,
            RetrievalThresholds(min_hit_rate=args.min_hit_rate, min_mrr=args.min_mrr),
            k_values=k_values,
            mode=args.mode,
        )
        if args.summary_only:
            rates = " ".join(f"hit_rate@{k}={rate}" for k, rate in summary["hit_rate"].items())
            print(
                f"pass={summary['pass']} total_cases={summary['total_cases']} {rates} mrr={summary['mrr']} "
                f"mean_result_tokens={summary['mean_result_tokens']} llm_requests=0"
            )
        else:
            print(json.dumps(summary, indent=2, sort_keys=True))
        return 0 if summary["pass"] else 1

    thresholds = EvaluationThresholds(
        min_results=int(args.min_results),
        min_citations=int(args.min_citations),
    )

    engine_factory = _load_engine_factory(args.engine_factory)
    engine = engine_factory()
    summary = run_regression_gates(engine, cases, thresholds)

    if args.summary_only:
        print(
            f"pass={summary['pass']} total_cases={summary['total_cases']} "
            f"passed_cases={summary['passed_cases']} failed_cases={summary['failed_cases']}"
        )
    else:
        print(json.dumps(summary, indent=2, sort_keys=True))

    return 0 if summary["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(_run_cli())
