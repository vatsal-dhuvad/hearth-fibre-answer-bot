"""CLI entrypoint to run the Hearth Fibre Answer Bot across all 60 questions."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from hearth_bot import HearthAnswerBot, evaluate_questions, save_answers_csv  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Evaluate Hearth Fibre Help Centre Answer Bot on 60 customer questions."
    )
    parser.add_argument(
        "--articles-dir",
        type=Path,
        default=ROOT / "data" / "articles",
        help="Path to help centre Markdown articles directory.",
    )
    parser.add_argument(
        "--questions-csv",
        type=Path,
        default=ROOT / "data" / "questions.csv",
        help="Path to customer questions CSV.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "answers.csv",
        help="Output CSV path (columns: id, answer, article_ids).",
    )
    parser.add_argument(
        "--use-llm",
        action="store_true",
        help="Optional: use Gemini 2.5 Flash refinement if GEMINI_API_KEY is set.",
    )
    args = parser.parse_args()

    bot = HearthAnswerBot(args.articles_dir, use_llm=args.use_llm)
    results, summary = evaluate_questions(bot, args.questions_csv)
    out_path = save_answers_csv(results, args.output)

    report = {
        "output_csv": str(out_path),
        "total_questions": summary.total_questions,
        "answered": summary.answered_count,
        "could_not_answer": summary.could_not_answer_count,
        "breakdown": {
            "direct_policy_answers": summary.direct_answered_count,
            "policy_grounded_refusals": summary.policy_refusal_count,
            "not_covered_in_kb": summary.not_covered_count,
            "live_status_unavailable": summary.live_status_count,
            "adversarial_blocked": summary.adversarial_blocked_count,
        },
        "quality_metrics": {
            "multi_article_answers": summary.multi_article_count,
            "outdated_articles_suppressed_queries": summary.outdated_suppressed_events,
            "outdated_articles_cited": summary.outdated_cited_count,
        },
    }
    print(json.dumps(report, indent=2))
    print(
        f"\nSummary: Answered {summary.answered_count} / {summary.total_questions} questions; "
        f"Could not answer {summary.could_not_answer_count} / {summary.total_questions} questions."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
