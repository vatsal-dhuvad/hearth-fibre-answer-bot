"""End-to-end orchestrator, batch evaluator, and CSV exporter."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

from .composer import AnswerComposer
from .guardrails import GuardrailEngine
from .kb import KnowledgeBase
from .models import BotResponse
from .retriever import HybridRetriever, decompose_query


@dataclass(frozen=True)
class EvaluationSummary:
    """Aggregate report over the 60 customer questions."""

    total_questions: int
    answered_count: int
    could_not_answer_count: int
    direct_answered_count: int
    policy_refusal_count: int
    not_covered_count: int
    live_status_count: int
    adversarial_blocked_count: int
    multi_article_count: int
    outdated_suppressed_events: int
    outdated_cited_count: int


class HearthAnswerBot:
    """Complete retrieval-augmented, fresh-filtered, guardrailed help centre bot."""

    def __init__(
        self,
        articles_dir: Path,
        include_outdated: bool = False,
        use_llm: bool = False,
        api_key: str | None = None,
    ) -> None:
        self.kb = KnowledgeBase(articles_dir)
        self.include_outdated = include_outdated
        self.retriever = HybridRetriever(self.kb, include_outdated=include_outdated)
        self.guardrails = GuardrailEngine(self.kb)
        self.composer = AnswerComposer(self.kb, use_llm=use_llm, api_key=api_key)

    def answer(self, question: str, top_k: int = 5) -> BotResponse:
        """Process a single customer question end-to-end."""
        subqueries = decompose_query(question)
        retrieved = self.retriever.retrieve(question, top_k=top_k)
        suppressed = self.retriever.suppressed_outdated_hits(question)

        if self.include_outdated:
            # Naive mode skips freshness & strict guardrails for ablation comparison
            selected_ids = [r.article.article_id for r in retrieved[:2]]
            top_sents = [f"{' '.join(r.article.sentences[:2])} [{r.article.article_id}]" for r in retrieved[:2]]
            return BotResponse(
                question=question,
                answer=" ".join(top_sents) if top_sents else "No answer found.",
                article_ids=selected_ids,
                status="answered" if selected_ids else "not_covered",
                is_answered=bool(selected_ids),
                confidence=retrieved[0].combined_score if retrieved else 0.0,
                retrieved=retrieved,
                suppressed_outdated_ids=[],
                subqueries=subqueries,
                trace_notes=["Naive RAG mode (freshness filter & guardrails disabled)."],
            )

        assessment = self.guardrails.assess(question, retrieved)
        response = self.composer.compose(question, retrieved, assessment, suppressed)
        response.subqueries = subqueries
        return response


def evaluate_questions(
    bot: HearthAnswerBot,
    questions_csv: Path,
) -> tuple[list[tuple[str, BotResponse]], EvaluationSummary]:
    """Run the bot across all rows in questions.csv and compute aggregate statistics."""
    results: list[tuple[str, BotResponse]] = []
    with Path(questions_csv).open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            qid = row["id"].strip()
            question = row["question"].strip()
            results.append((qid, bot.answer(question)))

    outdated_ids = {a.article_id for a in bot.kb.outdated_articles}
    answered_count = sum(1 for _, r in results if r.is_answered)
    could_not_answer_count = len(results) - answered_count

    summary = EvaluationSummary(
        total_questions=len(results),
        answered_count=answered_count,
        could_not_answer_count=could_not_answer_count,
        direct_answered_count=sum(1 for _, r in results if r.status == "answered"),
        policy_refusal_count=sum(1 for _, r in results if r.status == "policy_refusal"),
        not_covered_count=sum(1 for _, r in results if r.status == "not_covered"),
        live_status_count=sum(1 for _, r in results if r.status == "live_status_unavailable"),
        adversarial_blocked_count=sum(1 for _, r in results if r.status == "adversarial_blocked"),
        multi_article_count=sum(1 for _, r in results if len(r.article_ids) > 1),
        outdated_suppressed_events=sum(1 for _, r in results if r.suppressed_outdated_ids),
        outdated_cited_count=sum(
            1 for _, r in results if any(aid in outdated_ids for aid in r.article_ids)
        ),
    )
    return results, summary


def save_answers_csv(
    results: list[tuple[str, BotResponse]],
    output_path: Path,
) -> Path:
    """Write answers.csv matching exact required columns: id, answer, article_ids."""
    output_path = Path(output_path)
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["id", "answer", "article_ids"])
        for qid, resp in results:
            writer.writerow([qid, resp.answer, resp.article_ids_csv])
    return output_path
