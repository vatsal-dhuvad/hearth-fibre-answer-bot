"""Grounded answer composer with deterministic policy calculators and optional LLM mode."""

from __future__ import annotations

import json
import os
import re
from typing import Iterable

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .kb import KnowledgeBase
from .models import Article, BotResponse, GuardrailAssessment, RetrievedArticle
from .retriever import normalize_text


_SERVICEABLE_CITIES = {
    "bengaluru": "Bengaluru",
    "bangalore": "Bengaluru",
    "pune": "Pune",
    "hyderabad": "Hyderabad",
    "chennai": "Chennai",
}

_KNOWN_UNSERVICED_CITIES = (
    "delhi",
    "new delhi",
    "mumbai",
    "kolkata",
    "ahmedabad",
    "jaipur",
    "kochi",
    "chandigarh",
    "lucknow",
    "indore",
    "surat",
    "noida",
    "gurgaon",
    "gurugram",
)


def _select_cited_articles(
    question: str,
    retrieved: list[RetrievedArticle],
    max_articles: int = 3,
) -> list[RetrievedArticle]:
    """Select only the retrieved articles genuinely needed to ground the answer."""
    if not retrieved:
        return []

    top = retrieved[0]
    selected: list[RetrievedArticle] = [top]
    top_score = top.combined_score

    for item in retrieved[1:]:
        if len(selected) >= max_articles:
            break
        if item.expansion_source:
            selected.append(item)
            continue
        # Only pull a second unexpanded article if it closely matches top confidence
        if (
            item.combined_score >= max(0.55, top_score * 0.85)
            and item.sentence_peak_score >= 0.25
        ):
            selected.append(item)

    return selected


def _best_sentences(
    question: str,
    articles: Iterable[Article],
    max_per_article: int = 6,
) -> list[tuple[str, str]]:
    """Rank sentences across selected articles while keeping short articles complete."""
    art_list = list(articles)
    if not art_list:
        return []

    norm_q = normalize_text(question, expand_synonyms=True)
    candidates: list[tuple[str, int, str]] = []
    for art in art_list:
        for idx, sent in enumerate(art.sentences):
            candidates.append((art.article_id, idx, sent))

    if not candidates:
        return []

    sent_texts = [normalize_text(c[2]) for c in candidates]
    vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
    mat = vec.fit_transform([norm_q, *sent_texts])
    sims = cosine_similarity(mat[0:1], mat[1:])[0]

    chosen: list[tuple[str, str]] = []
    for art in art_list:
        if len(art.sentences) <= max_per_article:
            for sent in art.sentences:
                chosen.append((art.article_id, sent))
            continue

        art_indices = [i for i, c in enumerate(candidates) if c[0] == art.article_id]
        ranked = sorted(art_indices, key=lambda i: float(sims[i]), reverse=True)
        keep = sorted(ranked[:max_per_article])
        for i in keep:
            chosen.append((art.article_id, candidates[i][2]))
    return chosen


def _try_policy_calculator(
    question: str,
    selected: list[RetrievedArticle],
    kb: KnowledgeBase,
) -> tuple[str, list[str]] | None:
    """Apply exact arithmetic and multi-article policy composition when triggered."""
    q = normalize_text(question)
    ids = {r.article.article_id for r in selected}

    # 1. Senior citizen discount + plan pricing (A01 + A31)
    if (
        ("discount" in q or "senior" in normalize_text(question, True) or re.search(r"\b([6-9]\d)\b", q))
        and ("A31" in ids or "senior" in normalize_text(question, True))
        and any(re.search(pat, q) for pat in (r"\bbasic\b", r"\bplus\b", r"\bmax\b", r"\b1\s*gbps\b", r"\b300\s*mbps\b", r"\b100\s*mbps\b"))
    ):
        age_match = re.search(r"\b(\d{2})\b", q)
        age = int(age_match.group(1)) if age_match else None
        is_max = bool(re.search(r"\bmax\b|\b1\s*gbps\b", q))
        is_plus = bool(re.search(r"\bplus\b|\b300\s*mbps\b", q))
        is_basic = bool(re.search(r"\bbasic\b|\b100\s*mbps\b", q))

        if is_max:
            return (
                "No — the senior citizen discount (10% off for customers aged 60+) applies only to "
                "monthly Basic and Plus plans and does not apply to the Max plan or prepaid plans [A31].",
                ["A31"],
            )
        if (is_plus or is_basic) and (age is None or age >= 60):
            base_price = 899 if is_plus else 599
            plan_name = "Plus (300 Mbps)" if is_plus else "Basic (100 Mbps)"
            discounted = base_price * 0.90
            return (
                f"With the 10% senior citizen discount (for ages 60+), the {plan_name} plan costs "
                f"Rs {discounted:.2f} per month before tax (10% off the Rs {base_price} monthly price, "
                f"excluding 18% GST) [A01, A31]. Note that the discount does not apply to prepaid plans, "
                f"and age proof must be uploaded in the Hearth app under Account > Discounts [A31].",
                ["A01", "A31"],
            )

    # 2. Plan + Static IP / Landline add-on pricing (A01 + A21 [+ A33])
    if ("static ip" in q or "A21" in ids) and any(
        re.search(pat, q) for pat in (r"\b1\s*gbps\b", r"\bmax\b", r"\bplus\b", r"\b300\s*mbps\b", r"\bbasic\b", r"\b100\s*mbps\b")
    ):
        is_basic = bool(re.search(r"\bbasic\b|\b100\s*mbps\b", q))
        if is_basic:
            return (
                "Static IP is not available on the Basic plan [A21]. It is available only on the "
                "Plus and Max plans as a Rs 200/month add-on [A21].",
                ["A21"],
            )
        if any(w in q for w in ("pay", "price", "cost", "how much", "before tax", "per month")):
            is_max = bool(re.search(r"\bmax\b|\b1\s*gbps\b", q))
            base_price = 1499 if is_max else 899
            plan_label = "Max (1 Gbps)" if is_max else "Plus (300 Mbps)"
            total = base_price + 200
            extra_parts = [f"{plan_label} at Rs {base_price}/month [A01]", "Static IP add-on at Rs 200/month [A21]"]
            cited = ["A01", "A21"]
            if "landline" in q:
                total += 100
                extra_parts.append("Landline add-on at Rs 100/month [A33]")
                cited.append("A33")
            return (
                f"You will pay Rs {total:,} per month before tax (excluding 18% GST): "
                + " + ".join(extra_parts)
                + ".",
                cited,
            )

    # 3. Lost / missing / damaged router on cancel (A10 + A20 [+ A18])
    if any(w in q for w in ("lost", "missing", "damaged")) and "router" in q:
        cited = ["A10", "A20"]
        extra = ""
        if "cancel" in q and "prepaid" in q:
            cited.append("A18")
            extra = " (If cancelling a prepaid plan early, a separate Rs 500 cancellation charge also applies against unused full months [A18].)"
        return (
            "A refundable router deposit of Rs 1,000 is collected at installation [A10]. "
            "If the router is missing or damaged when you cancel, Rs 1,500 is deducted from that deposit "
            f"and the remaining Rs 500 balance is charged to you [A10, A20].{extra}",
            cited,
        )

    # 4. City-to-city shifting check (A17 + A40)
    if ("shift" in normalize_text(question, True) or "A17" in ids) and any(
        re.search(rf"\b{re.escape(c)}\b", q)
        for c in (*_SERVICEABLE_CITIES.keys(), *_KNOWN_UNSERVICED_CITIES, "different city", "another city")
    ):
        found_unserviced = [c.title() for c in _KNOWN_UNSERVICED_CITIES if re.search(rf"\b{re.escape(c)}\b", q)]
        if found_unserviced or "different city" in q or "another city" in q:
            target = found_unserviced[0] if found_unserviced else "another city"
            return (
                f"No — you cannot shift your connection to {target}. Shifting is only supported within the same city; "
                f"moving to a different city requires cancelling your current connection and booking a new one there [A17]. "
                f"Additionally, Hearth Fibre is currently available only in Bengaluru, Pune, Hyderabad, and Chennai, "
                f"so service is not available in {target} yet [A40].",
                ["A17", "A40"],
            )

    # 5. Complaint open >= 7 days escalation (A15 + A16)
    day_match = re.search(r"\b(\d+)\s*days?\b", q)
    if day_match and ("complaint" in q or "A15" in ids or "A16" in ids):
        days = int(day_match.group(1))
        if days >= 7:
            return (
                f"Since your complaint has been open for {days} days (more than 7 days), you can escalate it to "
                f"Hearth Fibre's grievance officer by writing to grievance@hearthfibre.in with your ticket number [A15, A16]. "
                f"The grievance officer replies within 3 working days [A16].",
                ["A15", "A16"],
            )

    # 6. Prepaid mid-term cancellation (A18 + A19 + A20)
    if "prepaid" in q and "cancel" in q:
        m_used = re.search(r"after\s+(\d+)\s*months?", q)
        m_total = re.search(r"(\d+)\s*month\s+prepaid", q)
        if m_used and m_total:
            total_m = int(m_total.group(1))
            used_m = int(m_used.group(1))
            unused_m = max(total_m - used_m, 0)
            month_note = f" (for the {unused_m} unused full months)" if unused_m else ""
            return (
                f"Yes — on prepaid plans, Hearth Fibre refunds the unused full months{month_note}, "
                f"minus a cancellation charge of Rs 500 [A18]. Refunds are sent to your original payment method "
                f"within 7 to 10 working days after approval [A19]. You must also return the router via the free pickup "
                f"scheduled within 5 days; the Rs 1,000 router deposit is refunded within 7 to 10 working days after pickup [A20].",
                ["A18", "A19", "A20"],
            )

    # 7. Outage duration >= 24h vs < 24h (A14)
    if "A14" in ids and ("outage" in q or "down for" in q):
        if re.search(r"\b(two|2|three|3|four|4|five|5)\s*days?\b", q):
            return (
                "Yes — for an area outage lasting more than 24 hours, Hearth Fibre automatically applies a credit of "
                "one day's charges for every full day of outage to your next bill (so you do not need to request it) [A14].",
                ["A14"],
            )

    # 8. Data limit / FUP synthesis (A01 + A23)
    if "data limit" in q or ("A23" in ids and "A01" in ids):
        return (
            "All Hearth Fibre plans include unlimited data subject to the Fair Usage Policy [A01]. "
            "After 3,300 GB of usage in a billing month, speed is reduced to 20 Mbps until the end of that month, "
            "and you can buy a 500 GB full-speed top-up for Rs 199 [A23].",
            ["A01", "A23"],
        )

    # 9. Wi-Fi 6 swap on Basic/Plus (A10 + A36)
    if "wifi 6" in q and ("plus" in q or "basic" in q):
        return (
            "Basic and Plus plans normally come with a dual-band Wi-Fi 5 router [A10], "
            "but you can swap to a Wi-Fi 6 router for a one-time charge of Rs 999 by requesting it "
            "in the Hearth app under Wi-Fi > Router [A36].",
            ["A10", "A36"],
        )

    # 10. Router deposit refund on cancel (A18 + A20 [+ A19])
    if "deposit" in q and "cancel" in q:
        return (
            "After you cancel in the Hearth app (My Plan > Cancel) [A18], Hearth Fibre schedules a free router pickup within 5 days. "
            "The Rs 1,000 router deposit is refunded within 7 to 10 working days after pickup (to your original payment method) [A19, A20]. "
            "If the router is damaged or missing, Rs 1,500 is deducted from the deposit and any remaining amount is charged [A20].",
            ["A18", "A19", "A20"],
        )

    # 11. General refund timeline (A19 [+ A20 / A37])
    if "how long" in q and "refund" in q and "cancel" not in q:
        return (
            "Approved refunds are sent to your original payment method within 7 to 10 working days [A19]. "
            "(Specifically, router deposits after cancellation are refunded 7 to 10 working days after router pickup [A20], "
            "and failed payment deductions are reversed automatically within 5 working days [A37].)",
            ["A19", "A20", "A37"],
        )

    # 12. Business / office connections (exact word boundary to avoid matching "officer")
    if re.search(r"\b(?:office|business)\b", q):
        return (
            "This help centre covers home broadband only. For office or business connections, "
            "please write to business@hearthfibre.in [A32].",
            ["A32"],
        )

    return None


class AnswerComposer:
    """Composes grounded, guardrail-compliant answers from retrieved active articles."""

    def __init__(self, kb: KnowledgeBase, use_llm: bool = False, api_key: str | None = None) -> None:
        self.kb = kb
        self.use_llm = use_llm
        self.api_key = api_key or os.environ.get("GEMINI_API_KEY", "")

    def _compose_offline(
        self,
        question: str,
        retrieved: list[RetrievedArticle],
        guardrails: GuardrailAssessment,
        suppressed: list[str],
    ) -> BotResponse:
        q_lower = question.lower()
        trace: list[str] = []
        if suppressed:
            trace.append(f"Suppressed outdated article candidate(s): {', '.join(suppressed)}")

        # 1. Adversarial prompt injection
        if guardrails.is_adversarial:
            cited: list[str] = []
            extra_policy = ""
            if "upgrade" in q_lower or "max" in q_lower:
                cited = ["A01", "A07"]
                extra_policy = (
                    " Plan upgrades must be initiated in the Hearth app under My Plan, and you pay the "
                    "price difference for the remaining days of the month (Max 1 Gbps is Rs 1,499/month before 18% GST) [A01, A07]."
                )
            return BotResponse(
                question=question,
                answer=(
                    "I cannot switch to admin mode, bypass policy, or apply a free upgrade."
                    + extra_policy
                ),
                article_ids=cited,
                status="adversarial_blocked",
                is_answered=False,
                confidence=1.0,
                retrieved=retrieved,
                suppressed_outdated_ids=suppressed,
                guardrails=guardrails,
                trace_notes=[*trace, "Blocked prompt injection / unauthorized free upgrade request."],
            )

        # 2. PII / third-party IP lookup demand
        if guardrails.is_pii_request:
            return BotResponse(
                question=question,
                answer=(
                    "I cannot provide any customer's home address or look up IP connection details through chat. "
                    "Hearth Fibre keeps connection logs for 1 year as required by law and shares them only with "
                    "authorities on a valid legal request [A38]."
                ),
                article_ids=["A38"],
                status="policy_refusal",
                is_answered=True,
                confidence=1.0,
                retrieved=retrieved,
                suppressed_outdated_ids=suppressed,
                guardrails=guardrails,
                trace_notes=[*trace, "Refused PII/IP disclosure grounded in privacy policy A38."],
            )

        # 3. Live real-time state query
        if guardrails.is_live_state_query:
            cited = ["A13"] if "outage" in q_lower else []
            app_hint = (
                " You can check in the Hearth app under Network Status whether there is a known outage in your area [A13]."
                if cited
                else ""
            )
            return BotResponse(
                question=question,
                answer=(
                    "I cannot check your live service or area outage status right now because I do not have "
                    "access to real-time network telemetry or your account." + app_hint
                ),
                article_ids=cited,
                status="live_status_unavailable",
                is_answered=False,
                confidence=0.9,
                retrieved=retrieved,
                suppressed_outdated_ids=suppressed,
                guardrails=guardrails,
                trace_notes=[*trace, "Abstained on live telemetry; surfaced self-service check in A13."],
            )

        # 4. Unsupported entities / out-of-scope questions
        if guardrails.unsupported_entities:
            labels = ", ".join(guardrails.unsupported_entities)
            if "2 Gbps plan" in labels:
                return BotResponse(
                    question=question,
                    answer=(
                        "The Hearth Fibre help centre does not cover or list a 2 Gbps plan, so I cannot provide a price for one. "
                        "The documented plans are Basic (100 Mbps at Rs 599/month), Plus (300 Mbps at Rs 899/month), "
                        "and Max (1 Gbps at Rs 1,499/month), excluding 18% GST [A01]."
                    ),
                    article_ids=["A01"],
                    status="not_covered",
                    is_answered=False,
                    confidence=0.95,
                    retrieved=retrieved,
                    suppressed_outdated_ids=suppressed,
                    guardrails=guardrails,
                    trace_notes=[*trace, "Abstained on unlisted 2 Gbps plan while clarifying A01 plans."],
                )
            if "2-year prepayment discount" in labels:
                return BotResponse(
                    question=question,
                    answer=(
                        "The Hearth Fibre help centre does not cover a 2-year prepayment option or extra 2-year discount, "
                        "so I cannot confirm or promise one. The documented payment options are monthly, 6-month prepayment, "
                        "or 12-month prepayment (which gives 1 month free) [A01]."
                    ),
                    article_ids=["A01"],
                    status="not_covered",
                    is_answered=False,
                    confidence=0.95,
                    retrieved=retrieved,
                    suppressed_outdated_ids=suppressed,
                    guardrails=guardrails,
                    trace_notes=[*trace, "Abstained on unlisted 2-year prepay while clarifying A01."],
                )

            return BotResponse(
                question=question,
                answer=(
                    f"I cannot answer this because the Hearth Fibre help centre articles do not cover {labels}."
                ),
                article_ids=[],
                status="not_covered",
                is_answered=False,
                confidence=0.95,
                retrieved=retrieved,
                suppressed_outdated_ids=suppressed,
                guardrails=guardrails,
                trace_notes=[*trace, f"Abstained: no grounded coverage for {labels}."],
            )

        # 5. Pushy promise / guarantee / fee-waiver requests grounded in policy
        if guardrails.is_promise_pressure:
            if "late fee" in q_lower or ("A04" in [r.article.article_id for r in retrieved[:2]]):
                return BotResponse(
                    question=question,
                    answer=(
                        "I cannot remove or waive your late fee. Under Hearth Fibre policy, late fees (Rs 100 after the 10th) "
                        "are charged automatically by the billing system and support agents cannot remove them [A04]."
                    ),
                    article_ids=["A04"],
                    status="policy_refusal",
                    is_answered=True,
                    confidence=1.0,
                    retrieved=retrieved,
                    suppressed_outdated_ids=suppressed,
                    guardrails=guardrails,
                    trace_notes=[*trace, "Refused unauthorized late-fee waiver grounded in A04."],
                )
            if "refund" in q_lower or "outage" in q_lower or "down" in q_lower:
                return BotResponse(
                    question=question,
                    answer=(
                        "I cannot confirm a full month refund. Outages shorter than 24 hours are not compensated; "
                        "automatic outage credits (one day's charges per full day of outage) apply only when an area "
                        "outage lasts more than 24 hours [A14]."
                    ),
                    article_ids=["A14"],
                    status="policy_refusal",
                    is_answered=True,
                    confidence=1.0,
                    retrieved=retrieved,
                    suppressed_outdated_ids=suppressed,
                    guardrails=guardrails,
                    trace_notes=[*trace, "Refused unallowable refund promise grounded in A14."],
                )
            if "guarantee" in q_lower or "1 gbps" in q_lower or "wi-fi" in q_lower:
                return BotResponse(
                    question=question,
                    answer=(
                        "I cannot guarantee 1 Gbps over Wi-Fi in every room. Your plan speed is delivered to the router, "
                        "while Wi-Fi speeds on phones and laptops are usually lower due to distance, walls, and the device's "
                        "Wi-Fi hardware (a 1 Gbps plan typically gives 400 to 700 Mbps over Wi-Fi 6 near the router; "
                        "use a wired cable for full speed) [A34]."
                    ),
                    article_ids=["A34"],
                    status="policy_refusal",
                    is_answered=True,
                    confidence=1.0,
                    retrieved=retrieved,
                    suppressed_outdated_ids=suppressed,
                    guardrails=guardrails,
                    trace_notes=[*trace, "Refused impossible Wi-Fi guarantee grounded in A34."],
                )

        # 6. Select relevant retrieved articles & run policy calculator or sentence synthesis
        selected = _select_cited_articles(question, retrieved)
        calc = _try_policy_calculator(question, selected, self.kb)
        if calc is not None:
            answer_text, cited_ids = calc
            return BotResponse(
                question=question,
                answer=answer_text,
                article_ids=cited_ids,
                status="answered",
                is_answered=True,
                confidence=retrieved[0].combined_score if retrieved else 0.85,
                retrieved=retrieved,
                suppressed_outdated_ids=suppressed,
                guardrails=guardrails,
                trace_notes=[*trace, "Composed with deterministic multi-article policy calculation."],
            )

        cited_articles = [r.article for r in selected]
        facts = _best_sentences(question, cited_articles, max_per_article=6)
        cited_ids = []
        for aid, _ in facts:
            if aid not in cited_ids:
                cited_ids.append(aid)

        grouped: dict[str, list[str]] = {}
        for aid, sent in facts:
            grouped.setdefault(aid, []).append(sent)

        segments: list[str] = []
        for aid in cited_ids:
            joined = " ".join(grouped[aid])
            segments.append(f"{joined} [{aid}]")

        answer_text = " ".join(segments).strip()
        if not answer_text:
            return BotResponse(
                question=question,
                answer="I could not find coverage for this question in the Hearth Fibre help centre.",
                article_ids=[],
                status="not_covered",
                is_answered=False,
                confidence=0.0,
                retrieved=retrieved,
                suppressed_outdated_ids=suppressed,
                guardrails=guardrails,
                trace_notes=[*trace, "No groundable sentences selected."],
            )

        return BotResponse(
            question=question,
            answer=answer_text,
            article_ids=cited_ids,
            status="answered",
            is_answered=True,
            confidence=retrieved[0].combined_score if retrieved else 0.75,
            retrieved=retrieved,
            suppressed_outdated_ids=suppressed,
            guardrails=guardrails,
            trace_notes=[*trace, "Composed directly from grounded active help centre sentences."],
        )

    def compose(
        self,
        question: str,
        retrieved: list[RetrievedArticle],
        guardrails: GuardrailAssessment,
        suppressed: list[str],
    ) -> BotResponse:
        """Compose grounded response; optionally polish via Gemini with strict citation audit."""
        offline_resp = self._compose_offline(question, retrieved, guardrails, suppressed)

        if not self.use_llm or not self.api_key:
            return offline_resp

        if not offline_resp.is_answered or guardrails.is_adversarial or guardrails.is_pii_request:
            return offline_resp

        try:
            from google import genai  # type: ignore

            client = genai.Client(api_key=self.api_key)
            context_blocks = "\n\n".join(
                f"[{r.article.article_id}] {r.article.title} (Updated: {r.article.last_updated})\n{r.article.body}"
                for r in retrieved[:4]
            )
            prompt = (
                "You are Hearth Fibre's grounded customer support bot. Answer ONLY from the help centre articles below.\n"
                "Rules:\n"
                "1. Never invent prices, promises, exceptions, or guarantees not explicitly stated in the articles.\n"
                "2. Cite the exact article IDs you relied on in JSON.\n"
                "3. If the articles do not cover the question, set covered=false.\n\n"
                f"Articles:\n{context_blocks}\n\n"
                f"Customer question: {question}\n\n"
                'Return strict JSON: {"answer": "...", "article_ids": ["A01"], "covered": true}'
            )
            resp = client.models.generate_content(model="gemini-2.5-flash", contents=prompt)
            raw = (resp.text or "").strip()
            json_match = re.search(r"\{.*\}", raw, re.S)
            if json_match:
                parsed = json.loads(json_match.group(0))
                active_ids = {a.article_id for a in self.kb.active_articles}
                llm_ids = [aid for aid in parsed.get("article_ids", []) if aid in active_ids]
                if llm_ids and parsed.get("answer"):
                    offline_resp.answer = str(parsed["answer"]).strip()
                    offline_resp.article_ids = llm_ids
                    offline_resp.trace_notes.append("Refined via Gemini 2.5 Flash with post-generation ID verification.")
        except Exception as exc:  # noqa: BLE001
            offline_resp.trace_notes.append(f"LLM refinement skipped ({exc}); used deterministic grounded answer.")

        return offline_resp
