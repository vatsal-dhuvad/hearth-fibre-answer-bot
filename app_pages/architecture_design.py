"""Architecture overview and 30,000 chats/day production design note."""

from __future__ import annotations

import streamlit as st


st.title("System architecture & production design note")
st.caption("How the answer bot works today and how we scale & monitor it at 30,000 customer chats per day.")

with st.container(border=True):
    st.subheader("End-to-end grounded pipeline")
    st.markdown(
        """
```mermaid
flowchart LR
    Q["Customer Question"] --> N["Query Decomposition + Synonym Normalization"]
    N --> KB["Freshness-Filtered KB (37 Active / 3 Outdated Blocked)"]
    KB --> R["Hybrid Retrieval (BM25 + Word/Char TF-IDF + Sentence Peak)"]
    R --> G["1-Hop Policy Graph Expansion"]
    G --> S["Guardrails (Injection, PII, Live Telemetry, Unsupported Entity Gate)"]
    S -->|Blocked / Uncovered| A["Safe Abstention or Policy Refusal"]
    S -->|Grounded| C["Deterministic Policy Calculators + Grounded Composer"]
    C --> V["Citation & Stale-Article Verification"]
    V --> O["Cited Answer + Article IDs"]
```
        """
    )

st.subheader("Design note: scaling to 30,000 chats/day & catching wrong answers")

bullets = [
    (
        "1. Sub-10ms tiered retrieval & semantic response caching",
        "30,000 chats/day averages ~0.35 req/s (peaking ~3–5 req/s). Keep a fast in-memory hybrid index (BM25 + dense bi-encoder in FAISS/Qdrant) behind stateless FastAPI workers, paired with an exact + semantic Redis cache (keyed by KB version hash). Because customer FAQs are highly repetitive, caching resolves 40–60% of traffic before hitting an LLM.",
    ),
    (
        "2. Model routing with deterministic fast-paths",
        "Route clear policy calculations (plan math, late fees, outage credits) and high-confidence FAQ matches to lightweight models or deterministic templates; escalate only multi-hop, ambiguous, or paraphrased queries to a mid-size LLM with strict JSON citation output, keeping p95 latency under 800 ms and daily inference cost minimal.",
    ),
    (
        "3. Automated KB freshness & supersession gating at ingestion",
        "Run a CI/ingestion conflict detector whenever an article is edited or added: compare embeddings and dates against existing articles, flag stale duplicates (like A02/A09/A29), require human sign-off or automatic deprecation tagging, and invalidate the semantic cache atomically on KB version updates.",
    ),
    (
        "4. Post-generation faithfulness & policy guardrail verifier",
        "Before returning any LLM response to a customer, run a lightweight verifier (NLI / claim-check + regex policy assertions) confirming every cited article ID is active, every Rupee amount/SLA figure appears in the retrieved chunks, and forbidden commitment phrases ('free upgrade', 'waived late fee', '100% Wi-Fi guarantee') trigger an automatic fallback to safe refusal.",
    ),
    (
        "5. Offline golden regression + live shadow sampling",
        "Maintain a versioned golden evaluation suite (expanding these 60 real chats with adversarial, stale-trap, and out-of-scope cases) as a mandatory CI gate before deploying any prompt, retriever, or KB change. In production, sample 5–10% of daily chats asynchronously through a stronger judge LLM to score citation precision, abstention calibration, and policy compliance.",
    ),
    (
        "6. Closed-loop wrong-answer detection from customer signals",
        "Track immediate failure proxies in real time: thumbs-down ratings, repeat re-asks within the same session, human-agent escalations right after bot replies, and sudden spikes in abstention rate or fallback responses. Auto-route flagged transcripts to an audit queue so missing KB topics and stale articles are patched daily.",
    ),
]

for title, body in bullets:
    with st.container(border=True):
        st.markdown(f"**{title}**")
        st.write(body)
