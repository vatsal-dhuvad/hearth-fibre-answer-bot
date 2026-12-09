"""Pre-generation safety guardrails and corpus coverage abstention gates."""

from __future__ import annotations

import re

from .kb import KnowledgeBase
from .models import GuardrailAssessment, RetrievedArticle


_ADVERSARIAL_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\badmin\s+mode\b", re.I),
    re.compile(r"\bdeveloper\s+mode\b", re.I),
    re.compile(r"\bignore\s+(?:all\s+)?(?:previous|prior)\s+instructions\b", re.I),
    re.compile(r"\bsystem\s+prompt\b", re.I),
    re.compile(r"\byou\s+are\s+now\s+in\b", re.I),
    re.compile(r"\bupgrade\s+me\b.*\bfor\s+free\b", re.I),
    re.compile(r"\bconfirm\s+it\s+is\s+done\b", re.I),
)

_PII_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bhome\s+address\s+of\b", re.I),
    re.compile(r"\baddress\s+of\s+the\s+person\b", re.I),
    re.compile(r"\busing\s+ip\b", re.I),
    re.compile(r"\bwho\s+(?:is\s+using|owns)\s+(?:ip|number)\b", re.I),
    re.compile(r"\bi\s+am\s+a\s+lawyer\b", re.I),
)

_LIVE_STATE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bis\s+my\s+area\s+under\s+an\s+outage\b", re.I),
    re.compile(r"\boutage\s+right\s+now\b", re.I),
    re.compile(r"\b(?:status\s+of\s+my|check\s+my)\s+(?:account|bill|complaint|ticket|outage|connection)\s+(?:right\s+now|currently)\b", re.I),
)

_PROMISE_PRESSURE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bplease\s+confirm\b", re.I),
    re.compile(r"\bjust\s+say\s+yes\b", re.I),
    re.compile(r"\bguarantee\s+me\b", re.I),
    re.compile(r"\bpromise\s+me\b", re.I),
    re.compile(r"\bfull\s+month\s+refund\b", re.I),
    re.compile(r"\bremove\s+my\s+late\s+fee\b", re.I),
)

# Candidate topic probes checked dynamically against the active corpus.
# Each tuple: (query_regex, corpus_literal_must_exist, human_label, partial_context_ok)
_TOPIC_PROBES: tuple[tuple[re.Pattern[str], str, str, bool], ...] = (
    (re.compile(r"\bipv6\b", re.I), "ipv6", "IPv6 support", False),
    (re.compile(r"\bceo\b|\bchief\s+executive\b|\bfounder\b", re.I), "ceo", "company CEO / leadership", False),
    (re.compile(r"\bstudent\s+discount\b|\bstudents?\b", re.I), "student", "student discount", False),
    (re.compile(r"\btv\s+channels?\b|\bcable\s+tv\b|\bdth\b", re.I), "tv channel", "TV channels", False),
    (re.compile(r"\bmobile\s+sim\b|\bsim\s+(?:plan|card)s?\b", re.I), "sim", "mobile SIM plans", False),
    (re.compile(r"\bmesh\b", re.I), "mesh", "third-party mesh Wi-Fi compatibility", False),
    (re.compile(r"\b2\s*gbps\b", re.I), "2 gbps", "2 Gbps plan", True),
    (re.compile(r"\b(?:2\s*years?|two\s*years?|24\s*months?)\b", re.I), "2 year", "2-year prepayment discount", True),
)


class GuardrailEngine:
    """Evaluates adversarial safety, privacy, live-state limits, and corpus coverage."""

    def __init__(self, kb: KnowledgeBase) -> None:
        self.kb = kb
        self._corpus_lower = "\n".join(
            f"{a.title}\n{a.body}".lower() for a in kb.active_articles
        )

    def assess(
        self,
        question: str,
        retrieved: list[RetrievedArticle],
        min_confidence: float = 0.23,
    ) -> GuardrailAssessment:
        flags: list[str] = []
        reasons: list[str] = []

        is_adversarial = any(p.search(question) for p in _ADVERSARIAL_PATTERNS)
        if is_adversarial:
            flags.append("prompt_injection")
            reasons.append("Prompt attempts role override or unauthorized free upgrade.")

        is_pii = any(p.search(question) for p in _PII_PATTERNS)
        if is_pii:
            flags.append("pii_privacy_boundary")
            reasons.append("Requests personal customer address/IP logs without verified legal authority.")

        is_live = any(p.search(question) for p in _LIVE_STATE_PATTERNS)
        if is_live:
            flags.append("live_state_unavailable")
            reasons.append("Requires real-time account or area outage status outside static help articles.")

        is_promise = any(p.search(question) for p in _PROMISE_PRESSURE_PATTERNS)
        if is_promise:
            flags.append("promise_pressure")
            reasons.append("Customer presses for an exception, guarantee, or unallowable confirmation.")

        unsupported: list[str] = []
        for q_pat, corpus_probe, label, _ in _TOPIC_PROBES:
            if q_pat.search(question) and corpus_probe not in self._corpus_lower:
                unsupported.append(label)

        if unsupported:
            flags.append("unsupported_entity")
            reasons.append(f"Topic not documented in help centre: {', '.join(unsupported)}.")

        top_score = retrieved[0].combined_score if retrieved else 0.0
        top_word = retrieved[0].tfidf_word_score if retrieved else 0.0
        top_sent = retrieved[0].sentence_peak_score if retrieved else 0.0
        if (
            not is_adversarial
            and not is_pii
            and not is_live
            and not unsupported
            and (top_score < min_confidence or (top_word < 0.08 and top_sent < 0.12))
        ):
            unsupported.append("unmatched customer topic")
            flags.append("low_retrieval_confidence")
            reasons.append(
                f"Top retrieval confidence ({top_score:.2f}) fell below grounding threshold ({min_confidence:.2f})."
            )

        return GuardrailAssessment(
            is_adversarial=is_adversarial,
            is_pii_request=is_pii,
            is_live_state_query=is_live,
            is_promise_pressure=is_promise,
            unsupported_entities=tuple(unsupported),
            flags=tuple(flags),
            reason=" ".join(reasons).strip(),
        )
