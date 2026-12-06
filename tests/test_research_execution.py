import asyncio
from threading import Barrier, Event, Lock, get_ident

from evidence import ResearchResult
from research_execution import run_tasks
from state import ResearchTask


def test_concurrency_limit_and_plan_order():
    active = 0
    peak = 0
    guard = Lock()
    overlap = Barrier(2, timeout=3)
    second_finished = Event()

    def work(query):
        nonlocal active, peak
        with guard:
            active += 1
            peak = max(peak, active)
        try:
            overlap.wait()
            if query == "first":
                assert second_finished.wait(timeout=3)
            if query == "second":
                second_finished.set()
            return ResearchResult("web", query)
        finally:
            with guard:
                active -= 1

    queries = ["first", "second", "third", "fourth"]
    tasks = [ResearchTask(worker="web", query=query) for query in queries]
    runs = run_tasks(tasks, {"web": work}, max_concurrency=2)

    assert peak == 2
    assert all(not run.result.notes and run.seconds >= 0 for run in runs)
    assert [run.result.task for run in runs] == queries


def test_one_task_uses_calling_thread_and_failures_preserve_other_results():
    thread_id = get_ident()
    seen = []

    def good(query):
        seen.append(get_ident())
        return ResearchResult("web", query)

    def bad(query):
        raise ValueError("hidden provider details")

    task = ResearchTask(worker="web", query="good")
    run_tasks([task], {"web": good}, max_concurrency=3)
    assert seen == [thread_id]

    results = run_tasks(
        [ResearchTask(worker="academic", query="bad"), task],
        {"web": good, "academic": bad},
        max_concurrency=2,
    )
    assert results[0].result.notes == ["The worker could not complete this task."]
    assert results[1].result.task == "good"
    assert not results[1].result.notes


def test_document_tasks_are_serialized_but_can_overlap_with_public_search():
    documents = []
    guard = Lock()
    rendezvous = Barrier(2, timeout=3)

    def document(query):
        assert guard.acquire(blocking=False), "A second document task opened the workspace."
        try:
            documents.append(query)
            if query == "first document":
                rendezvous.wait()
            return ResearchResult("documents", query)
        finally:
            guard.release()

    def web(query):
        rendezvous.wait()
        return ResearchResult("web", query)

    tasks = [
        ResearchTask(worker="documents", query="first document"),
        ResearchTask(worker="documents", query="second document"),
        ResearchTask(worker="web", query="public search"),
    ]
    runs = run_tasks(tasks, {"documents": document, "web": web}, max_concurrency=2)

    assert all(not run.result.notes for run in runs)
    assert documents == ["first document", "second document"]


def test_sync_dispatch_works_inside_running_loop():
    async def check():
        task = ResearchTask(worker="web", query="query")
        return run_tasks([task, task], {"web": lambda query: ResearchResult("web", query)}, max_concurrency=2)

    assert len(asyncio.run(check())) == 2
