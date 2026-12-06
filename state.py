"""Structured plans and shared state for the research graph."""

from dataclasses import dataclass
from typing import Annotated, Literal, TypedDict

from pydantic import BaseModel, Field

from evidence import EvidenceCollection, ResearchResult, Worker
from verification import VerificationReport

ResearchMode = Literal["Auto", "Web", "Academic", "Documents", "Hybrid"]


class ResearchTask(BaseModel):
    worker: Worker
    query: str = Field(min_length=1, max_length=2000)


class ResearchPlan(BaseModel):
    action: Literal["search", "finish"]
    summary: str = Field(max_length=240, description="Short user-facing explanation of the selection.")
    tasks: list[ResearchTask] = Field(max_length=4)


class Coverage(BaseModel):
    sufficient: bool
    missing_information: list[str] = Field(max_length=5)


ReviewNote = Annotated[str, Field(max_length=500)]


class CriticFeedback(BaseModel):
    score: float = Field(ge=0, le=10)
    strengths: list[ReviewNote] = Field(max_length=5)
    weaknesses: list[ReviewNote] = Field(max_length=5)
    missing_information: list[ReviewNote] = Field(max_length=5)
    unsupported_claims: list[ReviewNote] = Field(max_length=5)
    revision_instructions: list[ReviewNote] = Field(max_length=5)
    recommends_acceptance: bool


@dataclass
class ReviewedDraft:
    text: str
    context: list[dict]
    coverage: Coverage
    citation_ids: set[int]
    citation_issues: list[str]
    verification: VerificationReport
    critic: CriticFeedback | None
    passed: bool


class TaskTiming(TypedDict):
    worker: Worker
    query: str
    seconds: float


class ResearchState(TypedDict, total=False):
    query: str
    tasks: list[ResearchTask]
    attempted: list[ResearchTask]
    decisions: list[str]
    results: list[ResearchResult]
    evidence: EvidenceCollection
    context: list[dict]
    coverage: Coverage
    research_round: int
    stop_reason: str
    draft: str
    draft_error: str
    draft_attempts: int
    revision_count: int
    draft_verification: VerificationReport
    verification: VerificationReport
    latest_review: ReviewedDraft
    best_draft: ReviewedDraft
    quality_passed: bool
    quality_score: float | None
    quality_warning: str
    quality_stop: str
    last_research_for_review: int
    next_step: Literal["supervisor", "draft", "report"]
    report: str
    feedback: str
    timings: dict[str, float]
    task_timings: list[TaskTiming]
    search_results: str
    scraped_content: str
