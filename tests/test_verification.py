import json
from unittest.mock import Mock

from verification import (
    ClaimAssessment, ClaimAssessments, ClaimExtraction, ExtractedClaim, QuotedEvidence, verify_report,
)


def excerpt(citation, text, *, page=None):
    return {"citation": citation, "title": f"Source {citation}", "page": page, "excerpt": text}


def fixture_model(extracted, assessed=(), *, complete=True):
    extractor = Mock()
    extractor.invoke.return_value = ClaimExtraction(
        truncated=not complete,
        claims=[ExtractedClaim(sentence_id=sentence_id, claim=claim) for sentence_id, claim in extracted],
    )
    assessor = Mock()
    assessor.invoke.return_value = ClaimAssessments(claims=[
        ClaimAssessment(claim_id=index, status=status, explanation="Assessment", quotes=[
            QuotedEvidence(citation_id=citation, quote=text) for citation, text in quotes
        ])
        for index, status, quotes in assessed
    ])
    model = Mock()
    model.with_structured_output.side_effect = [extractor, assessor]
    return model, extractor, assessor


def test_claim_citations_are_read_from_draft_and_only_cited_excerpts_are_sent():
    model, _, assessor = fixture_model(
        [(1, "Output was 40 W"), (2, "The test used three panels"), (3, "The coating was red")],
        [(1, "Supported", [(1, "Output was 40 W")])],
    )
    result = verify_report(
        model,
        "Output was 40 W [1]. The test used three panels. The coating was red [99].",
        [excerpt(1, "Output was 40 W", page=2), excerpt(2, "Uncited private notes")],
    )
    assert [item.status for item in result.claims] == ["Supported", "Unsupported", "Unsupported"]
    assert [item.citation_ids for item in result.claims] == [["1"], [], ["99"]]
    assert result.claims[0].supporting_evidence[0].page == 2
    payload = json.loads(assessor.invoke.call_args.args[0][-1][1])
    assert payload["claims"] == {"1": {"claim": "Output was 40 W", "citation_ids": ["1"]}}
    assert len(payload["excerpts"]) == 1 and payload["excerpts"][0]["citation"] == 1
    assert not result.passed


def test_conflicting_sources_and_direct_contradiction_are_distinct_from_no_support():
    model, _, _ = fixture_model(
        [(1, "Output was 40 W"), (2, "Fixture used three panels"), (3, "The panel was red")],
        [
            (1, "Uncertain", [(1, "Output was 40 W"), (2, "Output was 44 W")]),
            (2, "Contradicted", [(3, "Only two panels were tested")]),
            (3, "Unsupported", []),
        ],
    )
    result = verify_report(
        model, "Output was 40 W [1] [2]. Fixture used three panels [3]. The panel was red [3].",
        [excerpt(1, "Output was 40 W"), excerpt(2, "Output was 44 W"), excerpt(3, "Only two panels were tested")],
    )
    assert result.counts() == {"Supported": 0, "Uncertain": 1, "Unsupported": 1, "Contradicted": 1}
    assert len(result.claims[0].supporting_evidence) == 2
    assert result.claims[1].supporting_evidence[0].citation_id == 3
    assert not result.claims[2].supporting_evidence


def test_fabricated_or_uncited_quotes_cannot_support_a_verdict():
    model, _, _ = fixture_model(
        [(1, "Output was 40 W"), (2, "Temperature was 21 C")],
        [
            (1, "Supported", [(1, "Fabricated quote")]),
            (2, "Contradicted", [(2, "Temperature was 22 C")]),
        ],
    )
    result = verify_report(
        model, "Output was 40 W [1]. Temperature was 21 C [1].",
        [excerpt(1, "Output was 40 W"), excerpt(2, "Temperature was 22 C")],
    )
    assert [claim.status for claim in result.claims] == ["Uncertain", "Uncertain"]
    assert not any(claim.supporting_evidence for claim in result.claims)


def test_unanchored_extraction_and_missing_verdict_cannot_pass():
    model, _, _ = fixture_model([(1, "Fabricated claim"), (1, "Output was 40 W")])
    result = verify_report(model, "Output was 40 W [1].", [excerpt(1, "Output was 40 W")])
    assert result.incomplete and not result.passed
    assert len(result.claims) == 1 and result.claims[0].status == "Uncertain"


def test_supported_claim_with_valid_quote_passes():
    model, _, _ = fixture_model([(1, "Output was 40 W.")], [(1, "Supported", [(1, "Output was 40 W")])])
    result = verify_report(model, "Output was 40 W [1].", [excerpt(1, "Output was\n40 W")])
    assert result.passed
