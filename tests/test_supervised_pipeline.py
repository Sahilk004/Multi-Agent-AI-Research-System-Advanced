from pathlib import Path
from unittest.mock import Mock

import pytest
from streamlit.testing.v1 import AppTest

import pipeline
from evidence import Evidence, EvidenceCollection, ResearchResult
from state import Coverage, CriticFeedback, ResearchPlan, ResearchTask
from verification import ClaimVerification, VerificationReport


def decision(*tasks):
    return ResearchPlan(
        action="search", summary="Selected sources for the question.",
        tasks=[ResearchTask(worker=worker, query=query) for worker, query in tasks],
    )


def review_feedback(score=9, *, accepts=True, missing=None, unsupported=None):
    return CriticFeedback(
        score=score, strengths=["Clear discussion"], weaknesses=[],
        missing_information=missing or [], unsupported_claims=unsupported or [],
        revision_instructions=[], recommends_acceptance=accepts,
    )


def supported_verification(*args):
    return VerificationReport([ClaimVerification("Example", "Supported", ["1"], "Matches excerpt")])


def initial_state():
    return {
        "query": "How useful are solar cells?", "research_round": 0, "results": [], "attempted": [],
        "decisions": [], "timings": {}, "evidence": EvidenceCollection(), "context": [],
        "coverage": Coverage(sufficient=False, missing_information=["No supporting excerpts were collected."]),
    }


def test_graph_routes_and_retries_without_sending_evidence_to_planner():
    web = Mock(return_value=ResearchResult(
        "web", "solar efficiency", [Evidence("Web source", "Public excerpt", "page excerpt", url="https://example.org/")],
    ))
    private = Mock(return_value=ResearchResult(
        "documents", "lab results", [Evidence("private.pdf", "Private lab notes", "document excerpt", document_id="file", page=4)],
    ))
    academic_result = ResearchResult("academic", "solar studies", [
        Evidence("Paper", "Evidence from an abstract", "abstract", url="https://openalex.org/W1"),
    ])
    academic = Mock(return_value=academic_result)
    plan = Mock(side_effect=[
        decision(("web", "solar efficiency"), ("documents", "lab results")),
        decision(("web", " SOLAR   EFFICIENCY "), ("academic", "solar studies")),
    ])
    assess = Mock(side_effect=[
        Coverage(sufficient=False, missing_information=["A private topic mentioned only in evaluation."]),
        Coverage(sufficient=True, missing_information=[]),
    ])
    write = Mock(return_value="Draft with citations [1] and [3]")
    feedback = Mock(return_value=review_feedback())
    graph = pipeline.build_research_graph(
        {"web": web, "academic": academic, "documents": private},
        plan, assess, write, feedback, verify=supported_verification, max_rounds=3,
    )

    result = graph.invoke(initial_state())

    assert result["research_round"] == 2
    assert result["coverage"].sufficient
    assert result["quality_passed"]
    assert "Quality score: 9/10" in result["feedback"]
    assert "## References" in result["report"]
    assert result["evidence"].by_task == {"solar efficiency": [1], "lab results": [2], "solar studies": [3]}
    web.assert_called_once_with("solar efficiency")
    private.assert_called_once_with("lab results")
    academic.assert_called_once_with("solar studies")
    write.assert_called_once()
    feedback.assert_called_once()
    assert "Private lab notes" not in str(plan.call_args_list)
    assert "A private topic" not in str(plan.call_args_list)
    assert "Private lab notes" in str(assess.call_args_list)


def test_graph_bounds_rounds_and_skips_drafting_without_evidence():
    worker = Mock(side_effect=RuntimeError("provider unavailable"))
    assess, write, critique = Mock(), Mock(), Mock()
    graph = pipeline.build_research_graph(
        {"web": worker}, Mock(side_effect=[decision(("web", "one")), decision(("web", "two"))]),
        assess, write, critique, verify=supported_verification, max_rounds=2,
    )

    result = graph.invoke(initial_state())

    assert result["research_round"] == 2
    assert worker.call_count == 2
    assert "research-round limit" in result["report"]
    assert "No supporting excerpts" in result["report"]
    assert len(result["evidence"].notes) == 2
    assess.assert_not_called()
    write.assert_not_called()
    critique.assert_not_called()


def test_graph_stops_repeated_plan_and_keeps_partial_evidence():
    document = Mock(return_value=ResearchResult(
        "documents", "question", [Evidence("source", "excerpt", "document excerpt", document_id="doc")],
    ))
    graph = pipeline.build_research_graph(
        {"documents": document}, Mock(return_value=decision(("web", "public"), ("documents", "question"))),
        Mock(return_value=Coverage(sufficient=False, missing_information=["No independent measurement"])),
        Mock(return_value="Partial report [1]"), Mock(return_value=review_feedback()), verify=supported_verification, max_rounds=3, max_revisions=0,
    )

    result = graph.invoke(initial_state())

    document.assert_called_once_with("question")
    assert result["research_round"] == 1
    assert "Partial report" in result["report"] and "No independent measurement" in result["report"]
    assert "no new eligible tasks" in result["stop_reason"]


def test_failed_planner_falls_back_within_allowed_mode(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "offline-test")
    monkeypatch.setattr(pipeline, "ChatOpenAI", Mock())
    monkeypatch.setattr(pipeline, "plan_research", Mock(side_effect=RuntimeError))
    monkeypatch.setattr(pipeline, "evaluate_coverage", Mock(return_value=Coverage(
        sufficient=True, missing_information=[],
    )))
    monkeypatch.setattr(pipeline, "draft_report", Mock(return_value="Report [1]"))
    monkeypatch.setattr(pipeline, "verify_report", supported_verification)
    monkeypatch.setattr(pipeline, "critique_report", Mock(return_value=review_feedback()))
    public_web, public_academic = Mock(), Mock()
    monkeypatch.setattr(pipeline, "web_research", public_web)
    monkeypatch.setattr(pipeline, "academic_research", public_academic)
    document = Mock(return_value=ResearchResult(
        "documents", "my question", [Evidence("source", "excerpt", "document excerpt", document_id="doc")],
    ))

    result = pipeline.run_research_pipeline("my question", mode="Documents", document_worker=document)

    assert result["coverage"].sufficient
    document.assert_called_once_with("my question")
    public_web.assert_not_called()
    public_academic.assert_not_called()


def test_unconfigured_provider_is_rejected_before_model_calls(monkeypatch):
    monkeypatch.setattr(pipeline, "load_dotenv", Mock())
    monkeypatch.delenv("OPENALEX_API_KEY", raising=False)
    model = Mock()
    monkeypatch.setattr(pipeline, "ChatOpenAI", model)
    with pytest.raises(ValueError, match="OPENALEX_API_KEY"):
        pipeline.run_research_pipeline("solar", mode="Academic")
    model.assert_not_called()


def test_round_limit_validation(monkeypatch):
    monkeypatch.setenv("RESEARCH_MAX_ROUNDS", "bad")
    with pytest.raises(ValueError, match="whole number"):
        pipeline.run_research_pipeline("solar")


def test_streamlit_calls_shared_pipeline(monkeypatch):
    result = {
        **initial_state(), "report": "Offline report", "feedback": "Offline critique",
        "research_round": 1, "timings": {"Planning": 0.1}, "verification": supported_verification(),
    }
    run = Mock(return_value=result)
    monkeypatch.setattr(pipeline, "run_research_pipeline", run)

    app = AppTest.from_file(Path(__file__).resolve().parents[1] / "app.py").run()
    app.radio[0].set_value("Academic").run()
    app.text_input[0].set_value("Solar cell evidence").run()
    next(button for button in app.button if button.label == "Run").click().run()

    assert not app.exception and not app.error
    assert run.call_args.args == ("Solar cell evidence",)
    assert run.call_args.kwargs["mode"] == "Academic"
    assert any(element.value == "Offline report" for element in app.markdown)
    assert any(tab.label == "Fact Verification" for tab in app.tabs)
    assert {metric.label: metric.value for metric in app.metric}["Supported"] == "1"


def graph_with_evidence(write, critique, *, max_rounds=1, max_revisions=3, plan=None, verify=supported_verification):
    source = Mock(side_effect=lambda query: ResearchResult(
        "web", query, [Evidence("Source", "Source text", "page excerpt", url="https://example.org/")],
    ))
    graph = pipeline.build_research_graph(
        {"web": source}, plan or Mock(return_value=decision(("web", "initial search"))),
        Mock(return_value=Coverage(sufficient=True, missing_information=[])),
        write, critique, verify=verify, max_rounds=max_rounds, max_revisions=max_revisions,
    )
    return graph, source


def test_invalid_citation_forces_revision_despite_high_critic_score():
    writer = Mock(side_effect=["Initial draft [999]", "Revised draft [1]"])
    critic = Mock(return_value=review_feedback(9))
    graph, source = graph_with_evidence(writer, critic)

    result = graph.invoke(initial_state())

    assert result["quality_passed"] and result["revision_count"] == 1
    assert "Revised draft [1]" in result["report"]
    assert "[999]" not in result["report"]
    previous = writer.call_args.args[3]
    assert "[999]" in previous.citation_issues[0]
    assert critic.call_count == 2
    source.assert_called_once()


def test_revision_limit_returns_best_draft_with_warning():
    writer = Mock(side_effect=[
        "First draft [1]", "Best draft [1]", "Weaker draft [1]", "Broken draft [99]",
    ])
    critic = Mock(side_effect=[
        review_feedback(5), review_feedback(7), review_feedback(6), review_feedback(10),
    ])
    graph, _ = graph_with_evidence(writer, critic)

    result = graph.invoke(initial_state())

    assert writer.call_count == critic.call_count == 4
    assert result["revision_count"] == 3
    assert not result["quality_passed"]
    assert result["quality_score"] == 7
    assert "The revision limit was reached." in result["quality_warning"]
    assert "Best draft [1]" in result["report"] and "Broken draft" not in result["report"]


def test_critic_gap_requests_more_research_without_sharing_gap_text():
    plan = Mock(side_effect=[decision(("web", "initial")), decision(("web", "follow-up"))])
    writer = Mock(side_effect=["First draft [1]", "Revised draft [1]"])
    critic = Mock(side_effect=[review_feedback(9, missing=["Sensitive gap description"]), review_feedback(9)])
    graph, source = graph_with_evidence(writer, critic, max_rounds=2, plan=plan)

    result = graph.invoke(initial_state())

    assert result["quality_passed"] and result["revision_count"] == 1
    assert result["research_round"] == source.call_count == 2
    assert {"follow_up_requested_by_critic": True} in plan.call_args.args[2]
    assert "Sensitive gap description" not in str(plan.call_args_list)
    assert writer.call_args.args[3].critic.missing_information == ["Sensitive gap description"]


def test_writer_failure_after_review_keeps_previous_draft():
    writer = Mock(side_effect=["First draft [1]", RuntimeError("unavailable")])
    critic = Mock(return_value=review_feedback(7))
    graph, _ = graph_with_evidence(writer, critic)

    result = graph.invoke(initial_state())

    assert "First draft [1]" in result["report"]
    assert "Report generation failed" in result["quality_warning"]
    assert result["revision_count"] == 1
    critic.assert_called_once()


def test_model_references_section_is_removed_and_not_counted_as_inline_citation():
    writer = Mock(return_value="Report without citations.\n\n## References\n[1] Invented reference")
    graph, _ = graph_with_evidence(writer, Mock(return_value=review_feedback(10)), max_revisions=0)

    result = graph.invoke(initial_state())

    assert not result["quality_passed"]
    assert "Add inline numeric citations" in result["feedback"]
    assert "Invented reference" not in result["report"]
    assert "## References" not in result["report"]


def test_flagged_unsupported_claim_blocks_acceptance():
    graph, _ = graph_with_evidence(
        Mock(return_value="Unsupported statement [1]"),
        Mock(return_value=review_feedback(10, unsupported=["The statement"])),
        max_revisions=0,
    )
    result = graph.invoke(initial_state())
    assert not result["quality_passed"]
    assert "Unsupported claims flagged by the critic" in result["feedback"]


def test_verification_fails_high_scoring_draft_and_rechecks_revision():
    critic = Mock(return_value=review_feedback(10))
    failed = VerificationReport([ClaimVerification("Initial statement", "Contradicted", ["1"], "Direct conflict")])
    accepted = supported_verification()
    verify = Mock(side_effect=[failed, accepted])
    writer = Mock(side_effect=["Initial statement [1]", "Corrected statement [1]"])
    graph, _ = graph_with_evidence(writer, critic, verify=verify)

    result = graph.invoke(initial_state())

    assert result["quality_passed"] and result["revision_count"] == 1
    assert [call.args[0] for call in verify.call_args_list] == ["Initial statement [1]", "Corrected statement [1]"]
    assert critic.call_args_list[0].args[3] is failed
    assert writer.call_args.args[3].verification is failed
    assert result["verification"] is accepted


def test_verification_failure_reports_unavailable_without_accepting_draft():
    verify = Mock(side_effect=RuntimeError("verification unavailable"))
    graph, _ = graph_with_evidence(
        Mock(return_value="An assertion [1]"), Mock(return_value=review_feedback(10)),
        verify=verify, max_revisions=0,
    )

    result = graph.invoke(initial_state())

    assert not result["quality_passed"]
    assert "Claim verification was unavailable" in result["verification"].note
    assert "Quality warning" in result["report"]
