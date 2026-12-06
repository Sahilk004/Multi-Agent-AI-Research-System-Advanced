"""Execute independent research tasks and keep results in plan order."""

import asyncio
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from time import perf_counter

from config import research_concurrency
from evidence import ResearchResult, Worker
from state import ResearchTask

WorkerFunction = Callable[[str], ResearchResult]


@dataclass
class TaskRun:
    result: ResearchResult
    seconds: float


def _run_task(task: ResearchTask, workers: dict[Worker, WorkerFunction]) -> TaskRun:
    started = perf_counter()
    try:
        result = workers[task.worker](task.query)
    except Exception:
        result = ResearchResult(task.worker, task.query, notes=["The worker could not complete this task."])
    return TaskRun(result, perf_counter() - started)


async def _run_parallel(
    tasks: list[ResearchTask], workers: dict[Worker, WorkerFunction], max_concurrency: int,
) -> list[TaskRun]:
    slots = asyncio.Semaphore(max_concurrency)
    document_slot = asyncio.Lock()

    async def execute(task: ResearchTask) -> TaskRun:
        async with slots:
            return await asyncio.to_thread(_run_task, task, workers)

    async def dispatch(task: ResearchTask) -> TaskRun:
        if task.worker == "documents":
            # A local Qdrant directory allows one client at a time.
            async with document_slot:
                return await execute(task)
        return await execute(task)

    return await asyncio.gather(*(dispatch(task) for task in tasks))


def run_tasks(
    tasks: list[ResearchTask], workers: dict[Worker, WorkerFunction], *, max_concurrency: int,
) -> list[TaskRun]:
    max_concurrency = research_concurrency(max_concurrency)
    if max_concurrency == 1 or len(tasks) < 2 or all(task.worker == "documents" for task in tasks):
        return [_run_task(task, workers) for task in tasks]

    def run_batch() -> list[TaskRun]:
        return asyncio.run(_run_parallel(tasks, workers, max_concurrency))

    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return run_batch()
    # The synchronous API also works when called from a notebook event loop.
    with ThreadPoolExecutor(max_workers=1) as executor:
        return executor.submit(run_batch).result()
