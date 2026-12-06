"""Deterministic citation checks and review formatting."""

import re

from state import ReviewedDraft

from verification import CITATION, verification_summary
REFERENCE_HEADING = re.compile(r"(?im)^#{1,6}[ \t]+(?:references|sources|bibliography)[ \t]*#*[ \t]*$")


def check_citations(report: str, context: list[dict]) -> tuple[set[int], list[str]]:
    allowed = {item["citation"] for item in context}
    # Work in canonical string form so malformed, overly long IDs never reach int().
    known = {str(citation_id): citation_id for citation_id in allowed}
    cited = set(CITATION.findall(strip_draft_references(report)))
    issues = []
    if not cited:
        issues.append("Add inline numeric citations such as [1].")
    unknown = sorted(cited - known.keys())
    if unknown:
        labels = ", ".join(f"[{value[:24]}]" for value in unknown[:10])
        issues.append(f"Replace citation IDs absent from the supplied evidence: {labels}.")
    if REFERENCE_HEADING.search(report):
        issues.append("Remove the draft's references section. References are generated from evidence.")
    return {known[value] for value in cited if value in known}, issues


def draft_rank(draft: ReviewedDraft) -> tuple[bool, bool, bool, int, int, float]:
    counts = draft.verification.counts()
    return (
        draft.passed,
        not draft.citation_issues,
        not draft.verification.incomplete,
        -counts["Contradicted"],
        -counts["Unsupported"] - counts["Uncertain"],
        draft.critic.score if draft.critic else -1,
    )


def feedback_text(draft: ReviewedDraft) -> str:
    critic = draft.critic
    sections = [f"Quality score: {critic.score:g}/10" if critic else "Structured review unavailable."]
    if critic:
        for label, items in (
            ("Strengths", critic.strengths), ("Weaknesses", critic.weaknesses),
            ("Missing information", critic.missing_information), ("Unsupported claims flagged by the critic", critic.unsupported_claims),
            ("Revision instructions", critic.revision_instructions),
        ):
            if items:
                sections.append(f"### {label}\n" + "\n".join(f"- {item}" for item in items))
    if draft.citation_issues:
        sections.append("### Citation checks\n" + "\n".join(f"- {issue}" for issue in draft.citation_issues))
    sections.append("### Verification\n" + verification_summary(draft.verification))
    return "\n\n".join(sections)


def strip_draft_references(report: str) -> str:
    """Remove model-written reference sections before adding collected sources."""
    cleaned = []
    reference_level = 0
    for line in report.splitlines():
        heading = re.match(r"^(#{1,6})\s", line)
        if heading and len(heading[1]) <= reference_level:
            reference_level = 0
        if REFERENCE_HEADING.fullmatch(line):
            reference_level = len(heading[1])
        elif not reference_level:
            cleaned.append(line)
    return "\n".join(cleaned).strip()
