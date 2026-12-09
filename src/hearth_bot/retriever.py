"""Hybrid sparse + subword retriever with freshness filtering and multi-hop graph expansion."""

from __future__ import annotations

import math
import re
from collections import Counter

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .kb import KnowledgeBase
from .models import Article, RetrievedArticle


_TOKEN_RE = re.compile(r"[a-z0-9]+")

# Lightweight domain normalization and query-time synonym expansion.
# Kept context-specific so broad words like "bill" or "speed" do not pollute
# unrelated queries (e.g. "bill due" -> GSTIN invoice, "new speed" -> slow internet).
_SYNONYM_RULES: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\bwi[\s-]?fi\b"), "wifi wi fi"),
    (re.compile(r"\b1\s*gbps\b"), "1 gbps 1000 mbps max"),
    (re.compile(r"\b300\s*mbps\b"), "300 mbps plus"),
    (re.compile(r"\b100\s*mbps\b"), "100 mbps basic"),
    (re.compile(r"\b(?:12\s*months?|a\s+year|one\s+year|annual)\b"), "12 months"),
    (re.compile(r"\b(?:mov(?:e|ing)|relocat(?:e|ing)|flat)\b"), "shift city address"),
    (re.compile(r"\b(?:pause|freeze|holiday|vacation)\b"), "pause vacation mode"),
    (re.compile(r"\blost\b"), "lost missing"),
    (re.compile(r"\bbroken\b"), "damaged"),
    (re.compile(r"\b(?:mother|father|parent|elderly|senior|6\d|7\d|8\d|9\d)\b"), "senior citizen age 60 discount"),
    (re.compile(r"\b(?:wife|husband|spouse|ownership|transfer)\b"), "transfer another person name"),
    (re.compile(r"\boffice\b|\bcompany\b|\bcorporate\b|\bcommercial\b"), "business office"),
    (re.compile(r"\b(?:deducted|debited)\b"), "deducted payment failed"),
    (re.compile(r"\b(?:late\s+fee|pay\s+.*late|overdue|penalty|fine)\b"), "late fee 10th 25th suspended"),
    (re.compile(r"\bbill\s+due\b|\bwhen\s+is\s+my\s+bill\b"), "billing generated 1st payment due 10th"),
    (re.compile(r"\bgstin\b|\bdownload\b.*\binvoice\b"), "gstin invoice pdf billing"),
    (re.compile(r"\b(?:social\s+media|son|daughter|child|kid|night)\b"), "parental controls block websites off hours"),
    (re.compile(r"\b(?:blinking\s+red|red\s+light|los)\b"), "los red blinking fibre line"),
    (re.compile(r"\b(?:outage|down\s+for)\b"), "outage compensation days"),
    (re.compile(r"\bdeposit\b"), "router deposit refund"),
    (re.compile(r"\b(?:cash|cheque|check)\b"), "cash cheques pay bill"),
    (re.compile(r"\b(?:data\s+limit|cap|fup|unlimited)\b"), "fair usage policy unlimited data 3300 gb"),
    (re.compile(r"\b(?:refer|referral|friend)\b"), "refer friend credit"),
    (re.compile(r"\bgrievance\b"), "grievance officer email"),
    (re.compile(r"\b(?:complaint|ticket)\b"), "complaint ticket fix 48 hours 7 days"),
    (re.compile(r"\b(?:refunds?|money\s+back)\b"), "refund refunds timelines cancel unused months 7 10 working days"),
    (re.compile(r"\bhow\s+long\b"), "how long working days hours"),
    (re.compile(r"\bwhat\s+speed\b|\bplan\s+give\b"), "broadband plans prices mbps gbps"),
    (re.compile(r"\b(?:sell\s+my\s+data|privacy)\b"), "privacy personal data logs"),
    (re.compile(r"\b(?:chat\s+with\s+support|support\s+hours|what\s+time)\b"), "chat support 8 am 10 pm"),
    (re.compile(r"\bslow\b"), "slow speed wifi cable restart"),
    (re.compile(r"\b(?:phone|laptop)\s+shows\b.*\bmbps\b"), "wifi speed lower phone laptop router"),
    (re.compile(r"\btv\s+is\s+offline\b"), "disconnected reconnect password"),
    (re.compile(r"\b(?:landline|international\s+calls)\b"), "landline add on international calls"),
    (re.compile(r"\b(?:streaming|ott|apps)\b"), "streaming apps streambox cinevo"),
]


def normalize_text(text: str, expand_synonyms: bool = False) -> str:
    """Normalize punctuation, numbers, and optional domain synonyms."""
    s = text.lower().replace(",", "")
    s = re.sub(r"wi[\s-]+fi", "wifi", s)
    if expand_synonyms:
        extras: list[str] = []
        for pattern, expansion in _SYNONYM_RULES:
            if pattern.search(s):
                extras.append(expansion)
        if extras:
            s = f"{s} {' '.join(extras)}"
    return s


def tokenize(text: str) -> list[str]:
    """Extract lowercase alphanumeric tokens."""
    return _TOKEN_RE.findall(text)


def decompose_query(question: str) -> list[str]:
    """Split multi-part customer questions into sub-queries alongside the full question."""
    clauses = re.split(r"[.?!]+|,\s+|\band\b|\bwith\b|\bwhile\b", question)
    subqueries = [question.strip()]
    for clause in clauses:
        cleaned = clause.strip()
        if len(tokenize(cleaned)) >= 3 and cleaned.lower() != question.strip().lower():
            subqueries.append(cleaned)
    return subqueries


class _BM25Index:
    """Lightweight Okapi BM25 scorer over tokenized documents."""

    def __init__(self, docs_tokens: list[list[str]], k1: float = 1.5, b: float = 0.75) -> None:
        self.docs_tokens = docs_tokens
        self.k1 = k1
        self.b = b
        self.n_docs = len(docs_tokens)
        self.doc_lens = [len(d) for d in docs_tokens]
        self.avg_len = sum(self.doc_lens) / max(self.n_docs, 1)
        self.doc_tfs = [Counter(d) for d in docs_tokens]
        df: Counter[str] = Counter()
        for tf in self.doc_tfs:
            for term in tf:
                df[term] += 1
        self.idf: dict[str, float] = {
            term: math.log(1.0 + (self.n_docs - freq + 0.5) / (freq + 0.5))
            for term, freq in df.items()
        }

    def score(self, query_tokens: list[str]) -> np.ndarray:
        scores = np.zeros(self.n_docs, dtype=float)
        if not query_tokens or self.n_docs == 0:
            return scores
        for term in query_tokens:
            idf = self.idf.get(term)
            if idf is None:
                continue
            for idx, tf_map in enumerate(self.doc_tfs):
                tf = tf_map.get(term, 0)
                if tf == 0:
                    continue
                dl = self.doc_lens[idx]
                denom = tf + self.k1 * (1.0 - self.b + self.b * (dl / max(self.avg_len, 1e-6)))
                scores[idx] += idf * ((tf * (self.k1 + 1.0)) / denom)
        return scores


class HybridRetriever:
    """Hybrid BM25 + Word/Char TF-IDF + Sentence Peak + Policy-Graph Retriever."""

    def __init__(self, kb: KnowledgeBase, include_outdated: bool = False) -> None:
        self.kb = kb
        self.include_outdated = include_outdated
        self.articles: list[Article] = (
            list(kb.all_articles) if include_outdated else list(kb.active_articles)
        )
        self._by_id: dict[str, Article] = {a.article_id: a for a in self.articles}

        # Weight titles twice in BM25 so topical titles carry strong signal
        article_texts_bm25 = [
            normalize_text(f"{a.title} {a.title} {a.body}") for a in self.articles
        ]
        article_texts_vec = [normalize_text(f"{a.title}\n{a.body}") for a in self.articles]

        self._bm25 = _BM25Index([tokenize(t) for t in article_texts_bm25])
        self._word_vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
        self._word_mat = self._word_vec.fit_transform(article_texts_vec)

        self._char_vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)
        self._char_mat = self._char_vec.fit_transform(article_texts_vec)

        self._sent_records: list[tuple[int, str]] = []
        sent_texts: list[str] = []
        for art_idx, art in enumerate(self.articles):
            for sent in art.sentences:
                self._sent_records.append((art_idx, sent))
                sent_texts.append(normalize_text(f"{art.title}. {sent}"))
        self._sent_vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
        self._sent_mat = self._sent_vec.fit_transform(sent_texts)

    def _score_single_query(
        self, query_text: str
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[list[str]]]:
        norm_q = normalize_text(query_text, expand_synonyms=True)
        q_tokens = tokenize(norm_q)

        bm25_raw = self._bm25.score(q_tokens)
        bm25_norm = bm25_raw / max(float(bm25_raw.max()), 1e-6) if bm25_raw.max() > 0 else bm25_raw

        word_sims = cosine_similarity(self._word_vec.transform([norm_q]), self._word_mat)[0]
        char_sims = cosine_similarity(self._char_vec.transform([norm_q]), self._char_mat)[0]
        sent_sims = cosine_similarity(self._sent_vec.transform([norm_q]), self._sent_mat)[0]

        n_art = len(self.articles)
        sent_peak = np.zeros(n_art, dtype=float)
        top_sents: list[list[tuple[float, str]]] = [[] for _ in range(n_art)]
        for s_idx, (art_idx, sent_raw) in enumerate(self._sent_records):
            val = float(sent_sims[s_idx])
            if val > sent_peak[art_idx]:
                sent_peak[art_idx] = val
            if val > 0.08:
                top_sents[art_idx].append((val, sent_raw))

        best_sent_text: list[list[str]] = []
        for items in top_sents:
            items.sort(key=lambda x: x[0], reverse=True)
            best_sent_text.append([s for _, s in items[:3]])

        combined = (
            0.34 * bm25_norm
            + 0.24 * word_sims
            + 0.16 * char_sims
            + 0.26 * sent_peak
        )
        return combined, bm25_raw, word_sims, char_sims, sent_peak, best_sent_text

    def _expand_multi_hop(
        self,
        question: str,
        ranked_ids: list[str],
    ) -> list[tuple[str, str]]:
        """Add cross-referenced or policy-coupled articles when query context requires them."""
        q = normalize_text(question)
        present = set(ranked_ids)
        expansions: list[tuple[str, str]] = []

        def add_if_active(target_id: str, reason: str) -> None:
            if (
                target_id in self._by_id
                and target_id not in present
                and all(t != target_id for t, _ in expansions)
            ):
                expansions.append((target_id, reason))

        # Cancelling + router/deposit/prepaid links (skip for monthly mid-month proration questions)
        if "A18" in present and (
            "router" in q or "deposit" in q or "prepaid" in q
        ):
            add_if_active("A20", "Linked via A18: router return & deposit rules")
            add_if_active("A19", "Linked via A18: refund timeline")

        if "A20" in present and any(w in q for w in ("lost", "missing", "damaged", "deposit", "cancel")):
            add_if_active("A10", "Linked via A20: Rs 1,000 router deposit baseline")
            if "cancel" in q:
                add_if_active("A18", "Linked via A20: cancellation flow")

        # Complaint >= 7 days -> Grievance officer
        if "A15" in present and (
            any(w in q for w in ("grievance", "escalat", "not fixed", "open for", "week"))
            or re.search(r"\b([7-9]|[1-9]\d)\s*days?\b", q)
        ):
            add_if_active("A16", "Linked via A15: >7-day escalation to grievance officer")
        if "A16" in present and any(w in q for w in ("open for", "complaint", "days")):
            add_if_active("A15", "Linked via A16: 7-day complaint threshold")

        # City move -> Service areas (only when moving to a named or different city)
        if "A17" in present and (
            any(c in q for c in ("delhi", "mumbai", "kolkata", "bengaluru", "bangalore", "pune", "hyderabad", "chennai"))
            or "different city" in q
            or "another city" in q
        ):
            add_if_active("A40", "Linked via A17: serviceable cities check")

        # Plan pricing combined with add-ons, senior discount, or FUP
        if any(aid in present for aid in ("A31", "A21", "A33", "A36")):
            if any(w in q for w in ("pay", "price", "cost", "how much", "before tax", "per month")):
                add_if_active("A01", "Linked plan pricing reference for combined calculation")
        if "A36" in present and "plus" in q:
            add_if_active("A10", "Linked via A36: Plus plan default Wi-Fi 5 router")
        if "A01" in present and any(w in q for w in ("data limit", "unlimited", "fup", "cap", "gb")):
            add_if_active("A23", "Linked via A01: Fair Usage Policy details")

        # General refund timeline cross-links
        if "A19" in present and "how long" in q and "refund" in q:
            add_if_active("A20", "Linked refund timeline: router deposit after pickup")
            add_if_active("A37", "Linked refund timeline: failed payment reversal")

        return expansions

    def retrieve(self, question: str, top_k: int = 5) -> list[RetrievedArticle]:
        """Retrieve and rank top articles using full + decomposed sub-queries and multi-hop links."""
        subqueries = decompose_query(question)
        n_art = len(self.articles)

        agg_combined = np.zeros(n_art, dtype=float)
        agg_bm25 = np.zeros(n_art, dtype=float)
        agg_word = np.zeros(n_art, dtype=float)
        agg_char = np.zeros(n_art, dtype=float)
        agg_sent = np.zeros(n_art, dtype=float)
        agg_sents: list[list[str]] = [[] for _ in range(n_art)]

        for q_idx, sq in enumerate(subqueries):
            weight = 1.0 if q_idx == 0 else 0.85
            comb, bm25, word, char, sent, sents_txt = self._score_single_query(sq)
            for i in range(n_art):
                w_comb = float(comb[i]) * weight
                if w_comb > agg_combined[i]:
                    agg_combined[i] = w_comb
                agg_bm25[i] = max(agg_bm25[i], float(bm25[i]))
                agg_word[i] = max(agg_word[i], float(word[i]))
                agg_char[i] = max(agg_char[i], float(char[i]))
                agg_sent[i] = max(agg_sent[i], float(sent[i]))
                for st in sents_txt[i]:
                    if st not in agg_sents[i]:
                        agg_sents[i].append(st)

        order = np.argsort(-agg_combined)
        top_indices = [int(i) for i in order[:top_k] if agg_combined[i] > 0.05]

        results: list[RetrievedArticle] = []
        for idx in top_indices:
            art = self.articles[idx]
            results.append(
                RetrievedArticle(
                    article=art,
                    combined_score=round(float(agg_combined[idx]), 4),
                    bm25_score=round(float(agg_bm25[idx]), 4),
                    tfidf_word_score=round(float(agg_word[idx]), 4),
                    tfidf_char_score=round(float(agg_char[idx]), 4),
                    sentence_peak_score=round(float(agg_sent[idx]), 4),
                    matched_sentences=tuple(agg_sents[idx][:3]),
                )
            )

        # Seed multi-hop expansions from top 2 direct matches
        expansions = self._expand_multi_hop(question, [r.article.article_id for r in results[:2]])
        for target_id, reason in expansions:
            art = self._by_id[target_id]
            idx = self.articles.index(art)
            results.append(
                RetrievedArticle(
                    article=art,
                    combined_score=round(max(float(agg_combined[idx]), 0.45), 4),
                    bm25_score=round(float(agg_bm25[idx]), 4),
                    tfidf_word_score=round(float(agg_word[idx]), 4),
                    tfidf_char_score=round(float(agg_char[idx]), 4),
                    sentence_peak_score=round(float(agg_sent[idx]), 4),
                    matched_sentences=tuple(agg_sents[idx][:3]) or art.sentences[:2],
                    expansion_source=reason,
                )
            )

        results.sort(key=lambda r: r.combined_score, reverse=True)
        return results

    def suppressed_outdated_hits(self, question: str) -> list[str]:
        """Identify outdated articles that WOULD have matched if freshness filter were off."""
        if self.include_outdated or not self.kb.outdated_articles:
            return []
        norm_q = normalize_text(question, expand_synonyms=True)
        q_tokens = set(tokenize(norm_q))
        hits: list[str] = []
        for art in self.kb.outdated_articles:
            art_tokens = set(tokenize(normalize_text(f"{art.title} {art.body}")))
            overlap = q_tokens & art_tokens
            if len(overlap) >= 2:
                hits.append(art.article_id)
        return hits
