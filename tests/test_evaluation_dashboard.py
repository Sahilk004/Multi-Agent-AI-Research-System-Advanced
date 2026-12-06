import json
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

import evaluation_dashboard

APP = Path(__file__).resolve().parents[1] / "app.py"


def result_row(system, *, scope="web", status="ok", **metrics):
    return {"case_id": scope, "system": system, "scope": scope, "status": status, **metrics}


def test_dashboard_compares_paired_cases_and_keeps_missing_cost_visible(monkeypatch, tmp_path):
    monkeypatch.setattr(evaluation_dashboard, "RESULTS_DIR", tmp_path)
    (tmp_path / "run.json").write_text(json.dumps({"rows": [
        result_row("baseline", faithfulness=0, latency_seconds=3),
        result_row("supervised", faithfulness=0.8, latency_seconds=2),
        result_row("baseline", scope="documents", status="unsupported"),
        result_row("supervised", scope="documents", answer_relevancy=0.7),
    ]}))
    app = AppTest.from_file(APP).run()
    app.segmented_control[0].set_value("Evaluation").run()
    assert not app.exception and not app.error
    assert any(title.value == "Research evaluation" for title in app.title)
    table = app.dataframe[0].value.set_index("Metric")
    assert table.loc["Faithfulness", "Original"] == "0.000"
    assert table.loc["Faithfulness", "Supervised"] == "0.800"
    assert table.loc["Estimated chat cost (USD)", "Supervised"] == "Unavailable"
    assert table.loc["Faithfulness", "Pairs"] == 1
    assert len(app.get("vega_lite_chart")) == 1

    scope = next(control for control in app.segmented_control if "Documents" in control.options)
    scope.set_value("documents").run()
    assert not app.exception
    assert "Original" not in app.dataframe[0].value.columns
    assert app.dataframe[0].value.set_index("Metric").loc["Answer relevancy", "Supervised"] == "0.700"


def test_dashboard_empty_state(monkeypatch, tmp_path):
    monkeypatch.setattr(evaluation_dashboard, "RESULTS_DIR", tmp_path)
    app = AppTest.from_file(APP).run()
    app.segmented_control[0].set_value("Evaluation").run()

    assert not app.exception
    assert "No benchmark results found" in app.info[0].value
    assert not app.dataframe


@pytest.mark.parametrize("payload", [
    {"rows": "invalid"},
    {"rows": [result_row("baseline", task_success=float("nan"))]},
    {"rows": [result_row("baseline"), result_row("baseline")]},
])
def test_dashboard_rejects_malformed_results(tmp_path, payload):
    path = tmp_path / "bad.json"
    path.write_text(json.dumps(payload))
    with pytest.raises(ValueError):
        evaluation_dashboard.load_result(path)
