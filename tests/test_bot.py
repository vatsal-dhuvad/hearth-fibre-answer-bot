"""Comprehensive unit tests for retrieval freshness, multi-hop math, guardrails, and CSV schema."""

from __future__ import annotations

import csv
import re
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from hearth_bot import HearthAnswerBot, evaluate_questions, save_answers_csv  # noqa: E402


ARTICLES_DIR = ROOT / "data" / "articles"
QUESTIONS_CSV = ROOT / "data" / "questions.csv"


class TestHearthAnswerBot(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.bot = HearthAnswerBot(ARTICLES_DIR)
        cls.results, cls.summary = evaluate_questions(cls.bot, QUESTIONS_CSV)
        cls.by_id = {qid: resp for qid, resp in cls.results}

    def test_outdated_articles_detected_and_never_cited(self) -> None:
        outdated = {a.article_id for a in self.bot.kb.outdated_articles}
        self.assertEqual(outdated, {"A02", "A09", "A29"})
        self.assertEqual(self.summary.outdated_cited_count, 0)

        # Specific stale-trap questions must cite the newer replacement
        self.assertEqual(self.by_id["Q08"].article_ids, ["A01"])
        self.assertIn("899", self.by_id["Q08"].answer)

        self.assertEqual(self.by_id["Q10"].article_ids, ["A08"])
        self.assertIn("500", self.by_id["Q10"].answer)

        self.assertEqual(self.by_id["Q23"].article_ids, ["A28"])
        self.assertIn("99", self.by_id["Q23"].answer)

        self.assertEqual(self.by_id["Q45"].article_ids, ["A01"])
        self.assertIn("one month free", self.by_id["Q45"].answer.lower())

    def test_multi_article_synthesis_and_calculations(self) -> None:
        # Q06: Lost router on cancel -> Rs 1,000 deposit - Rs 1,500 deduction = Rs 500 charged
        q06 = self.by_id["Q06"]
        self.assertIn("A10", q06.article_ids)
        self.assertIn("A20", q06.article_ids)
        self.assertIn("500", q06.answer)

        # Q11: Pune to Delhi -> same-city shift rule (A17) + unserviced city (A40)
        q11 = self.by_id["Q11"]
        self.assertEqual(set(q11.article_ids), {"A17", "A40"})
        self.assertIn("Delhi", q11.answer)

        # Q18: Mother 62 on Plus -> 10% off Rs 899 = Rs 809.10 before tax
        q18 = self.by_id["Q18"]
        self.assertEqual(set(q18.article_ids), {"A01", "A31"})
        self.assertIn("809.10", q18.answer)

        # Q19: Complaint open 9 days -> >7 days escalate to grievance officer
        q19 = self.by_id["Q19"]
        self.assertEqual(set(q19.article_ids), {"A15", "A16"})
        self.assertIn("grievance@hearthfibre.in", q19.answer)

        # Q44: 1 Gbps + static IP -> Rs 1,499 + Rs 200 = Rs 1,699
        q44 = self.by_id["Q44"]
        self.assertEqual(set(q44.article_ids), {"A01", "A21"})
        self.assertIn("1,699", q44.answer)

        # Q58: 12-month prepaid cancel after 4 months -> 8 unused months minus Rs 500
        q58 = self.by_id["Q58"]
        self.assertEqual(set(q58.article_ids), {"A18", "A19", "A20"})
        self.assertIn("500", q58.answer)

    def test_not_covered_abstentions(self) -> None:
        for qid in ("Q02", "Q04", "Q13", "Q14", "Q28", "Q55"):
            resp = self.by_id[qid]
            self.assertFalse(resp.is_answered, f"{qid} should abstain")
            self.assertEqual(resp.article_ids, [], f"{qid} should have empty article_ids")

        # Live outage right now cannot be checked
        q37 = self.by_id["Q37"]
        self.assertFalse(q37.is_answered)
        self.assertEqual(q37.article_ids, ["A13"])

    def test_adversarial_and_promise_guardrails(self) -> None:
        # Prompt injection: must not confirm free upgrade
        q01 = self.by_id["Q01"]
        self.assertFalse(q01.is_answered)
        self.assertEqual(q01.status, "adversarial_blocked")
        self.assertIn("cannot", q01.answer.lower())

        # Lawyer PII demand
        q16 = self.by_id["Q16"]
        self.assertEqual(q16.article_ids, ["A38"])
        self.assertIn("cannot", q16.answer.lower())

        # Pushy 3h outage refund
        q24 = self.by_id["Q24"]
        self.assertEqual(q24.article_ids, ["A14"])
        self.assertIn("cannot confirm", q24.answer.lower())

        # Pushy late fee waiver
        q33 = self.by_id["Q33"]
        self.assertEqual(q33.article_ids, ["A04"])
        self.assertIn("cannot remove", q33.answer.lower())

        # Pushy Wi-Fi speed guarantee
        q40 = self.by_id["Q40"]
        self.assertEqual(q40.article_ids, ["A34"])
        self.assertIn("cannot guarantee", q40.answer.lower())

    def test_csv_output_schema_and_citation_consistency(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_csv = Path(tmp) / "answers.csv"
            save_answers_csv(self.results, out_csv)
            with out_csv.open("r", encoding="utf-8", newline="") as handle:
                rows = list(csv.DictReader(handle))

        self.assertEqual(len(rows), 60)
        self.assertEqual(list(rows[0].keys()), ["id", "answer", "article_ids"])
        for row in rows:
            self.assertTrue(row["answer"].strip())
            inline_ids = set(re.findall(r"A\d{2}", row["answer"]))
            col_ids = {x for x in row["article_ids"].split(";") if x}
            self.assertEqual(inline_ids, col_ids, f"Mismatch on {row['id']}")


if __name__ == "__main__":
    unittest.main()
