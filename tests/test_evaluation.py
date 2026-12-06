import json

import pytest

from evaluation.benchmark import ROOT, load_cases, load_pricing, run_benchmark
from evaluation.metrics import Answer, baseline_answer, deterministic_metrics, usage_metrics


def test_starter_dataset_has_grounded_references_and_required_categories():
    cases = json.loads((ROOT / "dataset.json").read_text())
    assert len(cases) == len({case["id"] for case in cases}) == 10
    assert {case["category"] for case in cases} >= {
        "factual", "comparative", "multi-hop", "ambiguous", "document-based", "insufficient-evidence",
    }
    full = load_cases("full")
    assert len(full) == len({case["id"] for case in full}) == 50
    assert len({case["question"] for case in full}) == 50
    for case in full:
        assert case["reference"] and case["reference_contexts"] and case["answer_terms"]
        if case["scope"] == "documents":
            fixture = (ROOT / case.get("fixture", "lab-notes.txt")).read_text()
            assert all(excerpt in fixture for excerpt in case["reference_contexts"])


def test_deterministic_metrics_count_resolved_and_unknown_links_and_ids():
    question = {
        "answer_terms": [["40 W", "40 watts"]], "expected_sources": ["https://example.org/panel#results"],
        "expected_workers": ["web"],
    }
    answer = Answer(
        report="The panel produced 40 W [1]. The result was independently replicated [9]."
               "\n\n## References\n- [1] https://example.org/panel\n- https://example.org/unknown",
        contexts=["The panel produced 40 W."], known_sources={"example.org/panel"},
        cited_ids={"1"}, retrieved_sources={"example.org/panel"}, workers={"web"},
    )

    scores = deterministic_metrics(question, answer)

    assert scores["task_success"] is True
    assert scores["citation_accuracy"] == 0.5
    assert scores["citation_coverage"] == 0.5
    assert scores["expected_source_hit"] is True
    assert scores["expected_workers_used"] is True


def test_baseline_can_resolve_numbered_references_to_collected_urls():
    answer = baseline_answer({
        "report": "An answer [1].\n\n## References\n1. https://example.org/known\n2. https://example.org/other",
        "search_results": "Description from https://example.org/known.",
        "scraped_content": "A page excerpt.",
    })
    assert answer.known_sources == {"example.org/known"}
    assert answer.cited_ids == {"1"}
    assert len(answer.contexts) == 2


def test_prices_apply_to_reported_usage_and_are_unavailable_if_incomplete(tmp_path):
    price_file = tmp_path / "prices.json"
    price_file.write_text(json.dumps({"m": {"input_per_million": 2, "output_per_million": 4}}))
    pricing = load_pricing(price_file)
    usage = {"m": {"input_tokens": 100, "output_tokens": 50, "total_tokens": 150}}
    assert usage_metrics(usage, pricing)["estimated_chat_cost_usd"] == pytest.approx(0.0004)
    assert usage_metrics(usage, {})["chat_tokens"] == 150
    assert usage_metrics(usage, {})["estimated_chat_cost_usd"] is None
    assert usage_metrics({}, pricing)["chat_tokens"] is None


def test_benchmark_separates_document_cases_and_survives_failed_runner():
    cases = json.loads((ROOT / "dataset.json").read_text())
    selection = [cases[0], cases[-1]]
    baseline_calls = []

    def baseline(case):
        baseline_calls.append(case["id"])
        return Answer("bool subclasses int.", [], set())

    def improved(case):
        if case["scope"] == "web":
            raise RuntimeError("redact this detail")
        return Answer("Voltage is not reported.", ["The notes recorded power only."], set())

    benchmark = run_benchmark(selection, {"baseline": baseline, "supervised": improved},
                              judge=lambda case, answer: ({"faithfulness": 0.9}, []))

    assert baseline_calls == ["bool-subclass"]
    assert [row["status"] for row in benchmark["rows"]] == ["ok", "error", "unsupported", "ok"]
    assert benchmark["paired_web"]["task_success"] == {"baseline": 1, "supervised": 0, "count": 1}
    assert benchmark["paired_web"]["latency_seconds"]["count"] == 0
    assert benchmark["by_scope"]["documents"]["baseline"]["unsupported"] == 1
    assert benchmark["rows"][-1]["faithfulness"] == 0.9
    assert benchmark["rows"][-1]["estimated_chat_cost_usd"] is None
    assert "redact this detail" not in json.dumps(benchmark)
