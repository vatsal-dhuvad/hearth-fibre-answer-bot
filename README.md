# Hearth Fibre Help Centre Answer Bot

A grounded, freshness-aware customer support answer bot for **Hearth Fibre** (home broadband provider in India). Built over 40 Markdown help centre articles (`data/articles/A01.md`–`A40.md`) and evaluated across all 60 real customer chat questions (`data/questions.csv`), producing `answers.csv` and an interactive **Streamlit** faculty demo UI.

---

## Design Note: Running at 30,000 Chats/Day & Detecting Wrong Answers

- **Tiered retrieval + semantic response caching for 30,000 chats/day (~0.35 avg, ~5 peak req/s):** Serve a stateless FastAPI inference tier backed by an in-memory hybrid index (BM25 + dense bi-encoder in FAISS/Qdrant) and a Redis semantic cache keyed by KB version hash; repetitive customer FAQs resolve from cache in `<10 ms`, cutting compute and LLM token spend by 40–60%.
- **Fast-path deterministic routing + bounded LLM synthesis:** Route unambiguous FAQ lookups, policy arithmetic (senior discounts, add-on totals, router deposit deductions), and adversarial/live-state gates to deterministic rules or small models, escalating only paraphrased or multi-hop queries to a compact LLM instructed to return strict JSON with cited article IDs.
- **Automated KB freshness & supersession gating at ingestion:** Whenever a help centre article is updated or published, run pairwise similarity + date-gap conflict detection to flag superseded policies (like `A02`, `A09`, and `A29` in this dataset), require sign-off before indexing, and atomically invalidate affected semantic cache entries on publish.
- **Post-generation faithfulness & policy guardrail verifier:** Before a reply reaches a customer, run a lightweight verifier (NLI claim check + numeric/entity consistency assertions) confirming every cited article is active, every Rupee amount/SLA exists in the retrieved chunks, and forbidden commitment phrases (*"fee waived"*, *"free upgrade"*, *"100% Wi-Fi guarantee"*) trigger safe policy refusals.
- **Golden regression CI + asynchronous LLM-as-a-judge audits:** Gate every prompt, retriever, or KB edit against a versioned golden evaluation suite (covering multi-hop, stale-trap, prompt-injection, and out-of-scope abstention cases), while asynchronously scoring a 5–10% daily production sample with a stronger judge model for citation precision and hallucination rate.
- **Customer-signal error detection & closed-loop triage:** Monitor real-time failure proxies—thumbs-down feedback, repeated re-asks within a session, immediate human-agent escalations, and sudden shifts in abstention rate—routing flagged chats to a daily triage queue to patch missing KB articles or tighten retrieval thresholds.

---

## Architecture Overview

1. **Knowledge Base & Freshness Audit (`src/hearth_bot/kb.py`):**
   - Parses all 40 articles (`id`, `title`, `last_updated`, body sentences).
   - Automatically detects superseded policies via TF-IDF similarity, shared policy cluster markers, and `>= 180` day date gaps:
     - `A02` (`2024-02-15`) superseded by `A01` (`2026-06-02`) — Broadband plans & 12-month prepay terms
     - `A09` (`2025-01-08`) superseded by `A08` (`2026-05-14`) — Installation fee & prepayment waiver
     - `A29` (`2024-04-22`) superseded by `A28` (`2026-07-01`) — Vacation mode fee & prepaid restriction
2. **Hybrid Multi-Hop Retriever (`src/hearth_bot/retriever.py`):**
   - Decomposes multi-part queries into sub-clauses and scores across **Okapi BM25**, **word 1–2 gram TF-IDF**, **character 3–5 gram TF-IDF**, and **sentence-level peak similarity**.
   - Performs 1-hop policy graph expansion (e.g., `A18` cancellation -> `A20` router return + `A19` refund timeline; `A17` inter-city shift -> `A40` serviceable cities; `A15` >7-day complaint -> `A16` grievance officer; `A31`/`A21` -> `A01` base pricing).
3. **Safety & Abstention Guardrails (`src/hearth_bot/guardrails.py`):**
   - **Prompt injection / role override:** Blocks `"admin mode"` / forced free upgrades (`Q01`).
   - **Privacy / PII boundary:** Blocks customer address / IP lookup demands grounded in `A38` (`Q16`).
   - **Live telemetry gate:** Abstains when asked for real-time area outage status (`Q37`) and points to `Network Status` in the Hearth app (`A13`).
   - **Promise & guarantee pressure:** Refuses unauthorized late-fee waivers (`Q33` -> `A04`), <24h outage refunds (`Q24` -> `A14`), and guaranteed 1 Gbps Wi-Fi speeds (`Q40` -> `A34`).
   - **Unsupported-entity & confidence gate:** Dynamically checks queried technologies/tiers absent from the corpus (`IPv6`, `CEO`, `student discount`, `TV channels`, `mobile SIM`, `mesh Wi-Fi`, `2 Gbps`, `2-year prepay`) so the bot abstains instead of guessing.
4. **Grounded Composer & Policy Calculators (`src/hearth_bot/composer.py`):**
   - Default mode runs **100% offline** with deterministic multi-article calculations (senior discount `Rs 899 -> Rs 809.10`, `1 Gbps + static IP = Rs 1,699`, lost router net charge `Rs 500`, prepaid cancellation remaining months) and exact inline `[AXX]` citations.
   - Optional **Gemini 2.5 Flash** refinement toggle (`--use-llm` / Streamlit sidebar) enforces post-generation active-ID verification if a `GEMINI_API_KEY` is provided.

---

## Evaluation Results (60 Customer Questions)

Running `python run_eval.py` generates `answers.csv` (`id, answer, article_ids`):

| Metric | Value |
|---|---|
| Total questions evaluated | **60** |
| **Answered** (from help centre articles) | **50** (46 direct answers + 4 policy-grounded refusals) |
| **Could not answer** (not covered / live status / blocked) | **10** (8 not covered in KB + 1 live check + 1 adversarial blocked) |
| Multi-article answers | **11** |
| Outdated articles cited (`A02`, `A09`, `A29`) | **0** |

---

## Project Structure

```text
hearth-fibre-answer-bot/
├── .streamlit/config.toml        # Clean Streamlit theme configuration
├── app_pages/                    # Multi-page Streamlit UI views
│   ├── chat_demo.py              # Interactive Q&A + guardrail & score inspector
│   ├── batch_evaluation.py       # 60-question benchmark + Naive RAG ablation comparison
│   ├── knowledge_base.py         # 40-article explorer & supersession audit
│   └── architecture_design.py    # Pipeline diagram & 30k/day Design Note
├── data/
│   ├── articles/                 # A01.md .. A40.md
│   ├── questions.csv             # 60 customer questions
│   └── README.txt                # Dataset & output CSV specification
├── src/hearth_bot/
│   ├── models.py                 # Typed dataclasses
│   ├── kb.py                     # Ingestion + automated freshness/conflict detector
│   ├── retriever.py              # Hybrid BM25 + TF-IDF + policy-graph expansion
│   ├── guardrails.py             # Safety, PII, live-state & abstention checks
│   ├── composer.py               # Grounded synthesizer, calculators & optional Gemini mode
│   ├── pipeline.py               # Orchestrator, evaluator & CSV writer
│   └── ui_cache.py               # Shared Streamlit cache wrappers
├── tests/test_bot.py             # Unit tests for freshness, multi-hop, safety & CSV schema
├── answers.csv                   # Generated answers for Q01–Q60
├── run_eval.py                   # CLI evaluation runner
├── streamlit_app.py              # Streamlit multipage entrypoint
└── requirements.txt
```

---

## Quickstart

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the 60-question batch evaluator & verify tests
```bash
python run_eval.py
python -m unittest discover -s tests -v
```

### 3. Launch the Streamlit Faculty Demo
```bash
streamlit run streamlit_app.py
```
