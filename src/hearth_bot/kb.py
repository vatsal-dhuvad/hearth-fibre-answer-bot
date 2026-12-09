"""Knowledge base ingestion, sentence chunking, and freshness/supersession audit."""

from __future__ import annotations

import re
from datetime import date
from pathlib import Path
from typing import Iterable

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .models import Article


_ARTICLE_ID_RE = re.compile(r"^Article:\s*(A\d+)\s*$", re.MULTILINE)
_DATE_RE = re.compile(r"^Last updated:\s*(\d{4}-\d{2}-\d{2})\s*$", re.MULTILINE)
_TITLE_RE = re.compile(r"^#\s+(.+?)\s*$", re.MULTILINE)

# Canonical policy clusters used alongside TF-IDF similarity and date deltas to
# confirm when two articles govern the exact same mutable policy (preventing
# false positives on complementary pairs such as A10/A36 or A15/A16).
_POLICY_CLUSTERS: dict[str, tuple[str, ...]] = {
    "broadband_plans_pricing": ("basic", "plus", "max", "prepay", "gst"),
    "installation_fee": ("installation fee", "new connection", "new connections"),
    "vacation_mode": ("pause your connection", "vacation mode"),
}


def split_sentences(text: str) -> tuple[str, ...]:
    """Split article body into clean factual statements and bullet items."""
    items: list[str] = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("- "):
            line = line[2:].strip()
        elif re.match(r"^\d+\.\s+", line):
            line = re.sub(r"^\d+\.\s+", "", line).strip()
        # Split multi-sentence lines while preserving decimal/abbreviation safety
        parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9])", line)
        for part in parts:
            cleaned = part.strip()
            if cleaned:
                items.append(cleaned)
    return tuple(items)


def parse_article(path: Path) -> Article:
    """Parse a Markdown help centre article into an Article dataclass."""
    raw = path.read_text(encoding="utf-8").strip()
    title_match = _TITLE_RE.search(raw)
    id_match = _ARTICLE_ID_RE.search(raw)
    date_match = _DATE_RE.search(raw)

    if not (title_match and id_match and date_match):
        raise ValueError(f"Malformed article header in {path}")

    title = title_match.group(1).strip()
    article_id = id_match.group(1).strip()
    last_updated = date.fromisoformat(date_match.group(1).strip())

    # Body starts after the metadata block (after Last updated line)
    body = raw[date_match.end() :].strip()
    sentences = split_sentences(body)

    return Article(
        article_id=article_id,
        title=title,
        last_updated=last_updated,
        body=body,
        raw_text=raw,
        sentences=sentences,
    )


def _shared_policy_cluster(a: Article, b: Article) -> str | None:
    """Check whether two articles both strongly govern the same mutable policy domain."""
    text_a = f"{a.title}\n{a.body}".lower()
    text_b = f"{b.title}\n{b.body}".lower()
    for cluster_name, markers in _POLICY_CLUSTERS.items():
        hits_a = sum(1 for m in markers if m in text_a)
        hits_b = sum(1 for m in markers if m in text_b)
        min_required = 2 if len(markers) <= 3 else 4
        if hits_a >= min_required and hits_b >= min_required:
            return cluster_name
    return None


def detect_superseded_articles(articles: Iterable[Article]) -> list[Article]:
    """Identify outdated articles that are superseded by newer policy articles.

    Uses TF-IDF similarity, date gap (>= 180 days), and shared policy cluster
    signals so complementary articles with the same/close date (e.g. A15 & A16)
    are preserved while stale duplicates (e.g. A02, A09, A29) are flagged.
    """
    ordered = sorted(articles, key=lambda x: x.article_id)
    if len(ordered) < 2:
        return ordered

    docs = [f"{a.title} {a.body}" for a in ordered]
    vec = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
    mat = vec.fit_transform(docs)
    sim = cosine_similarity(mat)

    superseded_map: dict[str, tuple[str, str]] = {}
    for i, old_art in enumerate(ordered):
        best_newer: tuple[date, float, Article, str] | None = None
        for j, new_art in enumerate(ordered):
            if i == j:
                continue
            date_gap = (new_art.last_updated - old_art.last_updated).days
            if date_gap < 180:
                continue
            cluster = _shared_policy_cluster(old_art, new_art)
            pair_sim = float(sim[i, j])
            if cluster is not None and pair_sim >= 0.18:
                reason = (
                    f"Superseded by {new_art.article_id} ({new_art.title}, "
                    f"updated {new_art.last_updated.isoformat()}; cosine={pair_sim:.2f}, "
                    f"topic={cluster}, +{date_gap} days newer)"
                )
                if best_newer is None or new_art.last_updated > best_newer[0]:
                    best_newer = (new_art.last_updated, pair_sim, new_art, reason)
        if best_newer is not None:
            superseded_map[old_art.article_id] = (best_newer[2].article_id, best_newer[3])

    enriched: list[Article] = []
    for art in ordered:
        if art.article_id in superseded_map:
            newer_id, reason = superseded_map[art.article_id]
            enriched.append(
                Article(
                    article_id=art.article_id,
                    title=art.title,
                    last_updated=art.last_updated,
                    body=art.body,
                    raw_text=art.raw_text,
                    sentences=art.sentences,
                    superseded_by=newer_id,
                    supersession_reason=reason,
                )
            )
        else:
            enriched.append(art)
    return enriched


class KnowledgeBase:
    """In-memory repository of help centre articles with freshness views."""

    def __init__(self, articles_dir: Path) -> None:
        self.articles_dir = Path(articles_dir)
        parsed = [parse_article(p) for p in sorted(self.articles_dir.glob("*.md"))]
        self.all_articles: list[Article] = detect_superseded_articles(parsed)
        self.by_id: dict[str, Article] = {a.article_id: a for a in self.all_articles}
        self.active_articles: list[Article] = [
            a for a in self.all_articles if not a.is_outdated
        ]
        self.outdated_articles: list[Article] = [
            a for a in self.all_articles if a.is_outdated
        ]

    def get(self, article_id: str) -> Article:
        return self.by_id[article_id]

    def summary(self) -> dict[str, object]:
        return {
            "total_articles": len(self.all_articles),
            "active_articles": len(self.active_articles),
            "outdated_articles": len(self.outdated_articles),
            "superseded_pairs": [
                {
                    "outdated_id": a.article_id,
                    "outdated_title": a.title,
                    "outdated_date": a.last_updated.isoformat(),
                    "superseded_by": a.superseded_by,
                    "reason": a.supersession_reason,
                }
                for a in self.outdated_articles
            ],
        }
