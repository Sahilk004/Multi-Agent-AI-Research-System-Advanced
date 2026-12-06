"""Compare sequential and concurrent dispatch using the same offline tasks."""

import argparse
import json
from statistics import median
from time import perf_counter, sleep

from config import research_concurrency
from evidence import Evidence, ResearchResult, aggregate_evidence
from research_execution import run_tasks
from state import ResearchTask

TASKS = [
    ResearchTask(worker="web", query="Market overview"),
    ResearchTask(worker="academic", query="Measured efficiency"),
    ResearchTask(worker="web", query="Deployment costs"),
    ResearchTask(worker="academic", query="Study limitations"),
]


def fixture_worker(worker, delay):
    def search(query):
        sleep(delay)
        return ResearchResult(worker, query, [
            Evidence(query, "Fixture evidence", "search snippet", url=f"https://example.org/{query.replace(' ', '-')}"),
        ])

    return search


def benchmark(max_concurrency: int, repetitions: int) -> dict:
    workers = {"web": fixture_worker("web", 0.24), "academic": fixture_worker("academic", 0.16)}
    measurements = {"sequential": [], "parallel": []}
    for run in range(repetitions):
        plans = [("sequential", 1), ("parallel", max_concurrency)]
        if run % 2:
            plans.reverse()
        for label, concurrency in plans:
            start = perf_counter()
            runs = run_tasks(TASKS, workers, max_concurrency=concurrency)
            evidence = aggregate_evidence([item.result for item in runs])
            elapsed = perf_counter() - start
            if evidence.missing_tasks or len(evidence.citations) != len(TASKS):
                raise RuntimeError("Fixture tasks did not return equivalent evidence.")
            if list(evidence.by_task) != [task.query for task in TASKS]:
                raise RuntimeError("Fixture evidence order changed.")
            measurements[label].append({
                "elapsed_seconds": elapsed,
                "worker_seconds": [item.seconds for item in runs],
            })

    medians = {
        label: median(run["elapsed_seconds"] for run in runs)
        for label, runs in measurements.items()
    }
    return {
        "workload": "offline fixtures with simulated I/O delays",
        "tasks": [task.model_dump() for task in TASKS],
        "parallel_concurrency": max_concurrency,
        "repetitions": repetitions,
        "median_seconds": medians,
        "median_speedup": medians["sequential"] / medians["parallel"],
        "runs": measurements,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-concurrency", type=int, default=3)
    parser.add_argument("--repetitions", type=int, default=5)
    args = parser.parse_args()
    if args.repetitions < 1:
        parser.error("--repetitions must be at least one.")
    try:
        limit = research_concurrency(args.max_concurrency)
    except ValueError as error:
        parser.error(str(error))
    print(json.dumps(benchmark(limit, args.repetitions), indent=2))


if __name__ == "__main__":
    main()
