"""Measure comparable web questions and separate document-only questions."""

import argparse
from collections.abc import Callable
from contextlib import closing, redirect_stdout
from datetime import datetime, timezone
from io import StringIO
import json
import os
from pathlib import Path
from statistics import mean
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

from dotenv import load_dotenv
from langchain_core.callbacks import get_usage_metadata_callback

from evaluation.judge import METRICS, ragas_judge
from evaluation.metrics import (
    Answer, baseline_answer, deterministic_metrics, load_pricing, supervised_answer, usage_metrics,
)

ROOT = Path(__file__).resolve().parent
SYSTEMS = ("baseline", "supervised")
FIELDS = (
    "task_success", "citation_accuracy", "citation_coverage", "expected_source_hit", "expected_workers_used",
    "pipeline_quality_passed", *METRICS, "latency_seconds", "chat_tokens", "estimated_chat_cost_usd",
)


def aggregate_metrics(rows: list[dict]) -> dict:
    result = {}
    for system in SYSTEMS:
        selected = [row for row in rows if row["system"] == system]
        metrics = {}
        for field in FIELDS:
            values = [row[field] for row in selected if row.get(field) is not None]
            metrics[field] = {"mean": mean(values) if values else None, "count": len(values)}
        result[system] = {
            "ok": sum(row["status"] == "ok" for row in selected),
            "error": sum(row["status"] == "error" for row in selected),
            "unsupported": sum(row["status"] == "unsupported" for row in selected),
            "metrics": metrics,
        }
    return result


def comparable_metrics(rows: list[dict]) -> dict:
    indexed = {(row["case_id"], row["system"]): row for row in rows}
    paired = {}
    for field in FIELDS:
        pairs = []
        for row in rows:
            if row["system"] != "baseline":
                continue
            counterpart = indexed.get((row["case_id"], "supervised"))
            if counterpart and row.get(field) is not None and counterpart.get(field) is not None:
                if field == "task_success" or (row["status"] == counterpart["status"] == "ok"):
                    pairs.append((row[field], counterpart[field]))
        paired[field] = {
            "count": len(pairs),
            **{system: mean(pair[index] for pair in pairs) if pairs else None for index, system in enumerate(SYSTEMS)},
        }
    return paired


def run_benchmark(
    cases: list[dict], runners: dict, *, pricing: dict | None = None, judge=None,
    progress: Callable[[str], None] | None = None,
) -> dict:
    rows = []
    with get_usage_metadata_callback() as usage:
        for case in cases:
            for system in SYSTEMS:
                row = {
                    "case_id": case["id"], "category": case["category"], "scope": case["scope"],
                    "system": system, **dict.fromkeys(FIELDS), "usage_by_model": None, "notes": [],
                }
                if system == "baseline" and case["scope"] == "documents":
                    row["status"] = "unsupported"
                    row["notes"] = ["The original pipeline has no document ingestion or retrieval."]
                    rows.append(row)
                    continue
                if progress:
                    progress(f"Running {system} · {case['id']}")
                usage.usage_metadata.clear()
                started = perf_counter()
                try:
                    answer: Answer = runners[system](case)
                except Exception as error:
                    row["latency_seconds"] = perf_counter() - started
                    row["status"] = "error"
                    row["task_success"] = False
                    row["notes"] = [f"Pipeline failed: {type(error).__name__}."]
                else:
                    row["latency_seconds"] = perf_counter() - started
                    row["status"] = "ok"
                    row.update(deterministic_metrics(case, answer))
                row.update(usage_metrics(dict(usage.usage_metadata), pricing or {}))
                if row["status"] == "error":
                    row["estimated_chat_cost_usd"] = None
                if row["status"] == "ok" and judge is not None:
                    # Pipeline timing and usage are recorded before making judge calls.
                    try:
                        scores, notes = judge(case, answer)
                        row.update(scores)
                        row["notes"].extend(notes)
                    except Exception as error:
                        row["notes"].append(f"RAGAS scoring unavailable: {type(error).__name__}.")
                rows.append(row)
    return {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "rows": rows,
        "by_scope": {
            scope: aggregate_metrics([row for row in rows if row["scope"] == scope])
            for scope in sorted({row["scope"] for row in rows})
        },
        "paired_web": comparable_metrics([row for row in rows if row["scope"] == "web"]),
    }


def live_baseline(case: dict) -> Answer:
    from baseline_pipeline import run_research_pipeline

    # The original CLI prints report content. Keep the benchmark output structured.
    with redirect_stdout(StringIO()):
        return baseline_answer(run_research_pipeline(case["question"]))


def live_supervised(case: dict, *, rounds: int | None, revisions: int | None) -> Answer:
    from langchain_core.embeddings import Embeddings
    from qdrant_client import QdrantClient

    from pipeline import run_research_pipeline
    from rag import index_document
    from research_workers import document_research

    options = {"max_rounds": rounds, "max_revisions": revisions}
    if case["scope"] == "web":
        return supervised_answer(run_research_pipeline(case["question"], mode="Web", **options))

    class KeywordIndexVectors(Embeddings):
        """Qdrant requires a vector for each point. BM25+ never queries these vectors."""

        def embed_documents(self, texts: list[str]) -> list[list[float]]:
            return [[1.0] for _ in texts]

        def embed_query(self, text: str) -> list[float]:
            raise RuntimeError("The evaluation document worker must use keyword retrieval.")

    with TemporaryDirectory(prefix="research-evaluation-") as path:
        # Index the fixture as part of the measured run without using paid embeddings.
        embeddings = KeywordIndexVectors()
        fixture = ROOT / case.get("fixture", "lab-notes.txt")
        with closing(QdrantClient(path=path)) as store:
            index_document(store, embeddings, fixture.name, fixture.read_bytes())

        def research(query):
            with closing(QdrantClient(path=path)) as store:
                return document_research(store, None, query, mode="Keyword")[0]

        return supervised_answer(run_research_pipeline(
            case["question"], mode="Documents", document_worker=research, **options,
        ))


def load_cases(suite: str) -> list[dict]:
    cases = json.loads((ROOT / "dataset.json").read_text())
    if suite == "full":
        cases.extend(json.loads((ROOT / "extended-dataset.json").read_text()))
    return cases


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--suite", choices=["starter", "full"], default="starter")
    parser.add_argument("--case", action="append", help="Run selected case IDs. Repeat for more cases.")
    parser.add_argument("--ragas", action="store_true", help="Enable optional RAGAS judge calls.")
    parser.add_argument("--judge-model", default="gpt-4o-mini")
    parser.add_argument("--pricing", type=Path, help="Optional chat prices keyed by exact model name.")
    parser.add_argument("--max-rounds", type=int)
    parser.add_argument("--max-revisions", type=int)
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")
    from config import report_quality_threshold, research_concurrency, research_round_limit, revision_limit

    load_dotenv()
    cases = load_cases(args.suite)
    if args.case:
        unknown = set(args.case) - {case["id"] for case in cases}
        if unknown:
            parser.error("Unknown cases: " + ", ".join(sorted(unknown)))
        cases = [case for case in cases if case["id"] in args.case]
    if not os.getenv("OPENAI_API_KEY"):
        parser.error("Set OPENAI_API_KEY before running the benchmark.")
    if any(case["scope"] == "web" for case in cases) and not os.getenv("TAVILY_API_KEY"):
        parser.error("Set TAVILY_API_KEY before running web cases.")
    try:
        prices = load_pricing(args.pricing)
        rounds = research_round_limit(args.max_rounds)
        revisions = revision_limit(args.max_revisions)
        concurrency = research_concurrency()
        threshold = report_quality_threshold()
        judge = ragas_judge(args.judge_model) if args.ragas else None
    except (ValueError, KeyError, TypeError, OSError, AttributeError) as error:
        parser.error(f"Invalid evaluation configuration: {type(error).__name__}.")
    except ImportError:
        parser.error("Install requirements-eval.txt to use --ragas.")
    data = run_benchmark(cases, {
        "baseline": live_baseline,
        "supervised": lambda case: live_supervised(case, rounds=rounds, revisions=revisions),
    }, pricing=prices, judge=judge, progress=lambda message: print(message, file=sys.stderr))
    data["settings"] = {
        "suite": args.suite, "document_retrieval": "Keyword",
        "max_concurrency": concurrency, "quality_threshold": threshold,
        "pricing_usd_per_million": prices or None,
        "case_ids": [case["id"] for case in cases], "judge_model": args.judge_model if args.ragas else None,
        "max_rounds": rounds, "max_revisions": revisions,
        "supervised_model": os.getenv("RESEARCH_MODEL", "gpt-4o-mini"),
        "usage_scope": "Reported research chat usage. Excludes search-provider charges and RAGAS judge calls.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as output:
        json.dump(data, output, indent=2)
        output.write("\n")
    print(f"Saved {len(data['rows'])} runs to {args.output}")


if __name__ == "__main__":
    main()
