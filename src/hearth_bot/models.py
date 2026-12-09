"""Structured data models for the Hearth Fibre Help Centre Answer Bot."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from typing import Literal


OutcomeStatus = Literal[
    "answered",
    "policy_refusal",
    "live_status_unavailable",
    "not_covered",
    "adversarial_blocked",
]


@dataclass(frozen=True)
class Article:
    """Represents a single help centre Markdown article with freshness metadata."""

    article_id: str
    title: str
    last_updated: date
    body: str
    raw_text: str
    sentences: tuple[str, ...]
    superseded_by: str | None = None
    supersession_reason: str | None = None

    @property
    def is_outdated(self) -> bool:
        """Return True when a newer article supersedes this article."""
        return self.superseded_by is not None


@dataclass(frozen=True)
class RetrievedArticle:
    """Scored retrieval hit for an article with component signals."""

    article: Article
    combined_score: float
    bm25_score: float
    tfidf_word_score: float
    tfidf_char_score: float
    sentence_peak_score: float
    matched_sentences: tuple[str, ...] = ()
    expansion_source: str | None = None


@dataclass(frozen=True)
class GuardrailAssessment:
    """Result of pre-generation and coverage safety checks."""

    is_adversarial: bool = False
    is_pii_request: bool = False
    is_live_state_query: bool = False
    is_promise_pressure: bool = False
    unsupported_entities: tuple[str, ...] = ()
    flags: tuple[str, ...] = ()
    reason: str = ""


@dataclass
class BotResponse:
    """Full structured output produced for a customer question."""

    question: str
    answer: str
    article_ids: list[str]
    status: OutcomeStatus
    is_answered: bool
    confidence: float
    retrieved: list[RetrievedArticle] = field(default_factory=list)
    suppressed_outdated_ids: list[str] = field(default_factory=list)
    guardrails: GuardrailAssessment = field(default_factory=GuardrailAssessment)
    subqueries: list[str] = field(default_factory=list)
    trace_notes: list[str] = field(default_factory=list)

    @property
    def article_ids_csv(self) -> str:
        """Format cited article IDs per specification (semicolon-separated)."""
        return ";".join(self.article_ids)
