from types import SimpleNamespace
from unittest.mock import Mock


def test_baseline_passes_each_stage_output_to_the_next(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "offline-test")
    monkeypatch.setenv("TAVILY_API_KEY", "offline-test")
    import baseline_pipeline

    calls = Mock()
    calls.search.invoke.return_value = {"messages": [SimpleNamespace(content="Search evidence")]}
    calls.reader.invoke.return_value = {"messages": [SimpleNamespace(content="Page evidence")]}
    calls.writer.invoke.return_value = "Research report"
    calls.critic.invoke.return_value = "Critic feedback"

    monkeypatch.setattr(baseline_pipeline, "build_search_agent", lambda: calls.search)
    monkeypatch.setattr(baseline_pipeline, "build_reader_agent", lambda: calls.reader)
    monkeypatch.setattr(baseline_pipeline, "writer_chain", calls.writer)
    monkeypatch.setattr(baseline_pipeline, "critic_chain", calls.critic)

    result = baseline_pipeline.run_research_pipeline("Solar energy")

    assert [call[0] for call in calls.mock_calls] == [
        "search.invoke", "reader.invoke", "writer.invoke", "critic.invoke",
    ]
    assert "Solar energy" in calls.search.invoke.call_args.args[0]["messages"][0][1]
    assert "Search evidence" in calls.reader.invoke.call_args.args[0]["messages"][0][1]
    writer_input = calls.writer.invoke.call_args.args[0]
    assert writer_input["topic"] == "Solar energy"
    assert "Search evidence" in writer_input["research"]
    assert "Page evidence" in writer_input["research"]
    calls.critic.invoke.assert_called_once_with({"report": "Research report"})
    assert result == {
        "search_results": "Search evidence",
        "scraped_content": "Page evidence",
        "report": "Research report",
        "feedback": "Critic feedback",
    }
