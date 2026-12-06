"""Settings shared by the research entry points."""

import os

DEFAULT_RESEARCH_ROUNDS = 3
MAX_TASKS_PER_ROUND = 4
MAX_QUERY_CHARS = 2000


def research_round_limit(value: int | None = None) -> int:
    if value is None:
        try:
            value = int(os.getenv("RESEARCH_MAX_ROUNDS", str(DEFAULT_RESEARCH_ROUNDS)))
        except ValueError:
            raise ValueError("RESEARCH_MAX_ROUNDS must be a whole number from 1 to 10.") from None
    if not 1 <= value <= 10:
        raise ValueError("Research rounds must be between 1 and 10.")
    return value


def revision_limit(value: int | None = None) -> int:
    if value is None:
        try:
            value = int(os.getenv("RESEARCH_MAX_REVISIONS", "3"))
        except ValueError:
            raise ValueError("RESEARCH_MAX_REVISIONS must be a whole number from 0 to 3.") from None
    if not 0 <= value <= 3:
        raise ValueError("Report revisions must be between 0 and 3.")
    return value


def report_quality_threshold(value: float | None = None) -> float:
    if value is None:
        try:
            value = float(os.getenv("RESEARCH_QUALITY_THRESHOLD", "8"))
        except ValueError:
            raise ValueError("RESEARCH_QUALITY_THRESHOLD must be a number from 0 to 10.") from None
    if not 0 <= value <= 10:
        raise ValueError("The quality threshold must be between 0 and 10.")
    return value


def research_concurrency(value: int | None = None) -> int:
    if value is None:
        try:
            value = int(os.getenv("RESEARCH_MAX_CONCURRENCY", "3"))
        except ValueError:
            raise ValueError("RESEARCH_MAX_CONCURRENCY must be a whole number from 1 to 4.") from None
    if not 1 <= value <= MAX_TASKS_PER_ROUND:
        raise ValueError("Research concurrency must be between 1 and 4.")
    return value
