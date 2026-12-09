"""Batch evaluation view over all 60 customer questions plus Naive vs Guardrailed ablation."""

from __future__ import annotations

from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from hearth_bot import save_answers_csv
from hearth_bot.ui_cache import get_benchmark_results


ROOT = Path(__file__).resolve().parent.parent
ARTICLES_DIR = str(ROOT / "data" / "articles")
QUESTIONS_CSV = str(ROOT / "data" / "questions.csv")

st.title("60-question benchmark evaluation")
st.caption("Evaluates all customer questions in data/questions.csv and compares against naive RAG without freshness or guardrails.")

results, summary = get_benchmark_results(ARTICLES_DIR, QUESTIONS_CSV, include_outdated=False)
naive_results, naive_summary = get_benchmark_results(ARTICLES_DIR, QUESTIONS_CSV, include_outdated=True)

m1, m2, m3, m4 = st.columns(4)
m1.metric("Total questions", summary.total_questions, border=True)
m2.metric(
    "Answered",
    summary.answered_count,
    delta=f"{summary.answered_count / summary.total_questions:.0%} coverage",
    border=True,
)
m3.metric(
    "Could not answer",
    summary.could_not_answer_count,
    delta="Safe abstentions / blocked",
    delta_color="off",
    border=True,
)
m4.metric(
    "Outdated articles cited",
    summary.outdated_cited_count,
    delta=f"vs {naive_summary.outdated_cited_count} in naive RAG",
    delta_color="inverse" if naive_summary.outdated_cited_count > 0 else "normal",
    border=True,
)

left, right = st.columns([1.1, 1.0], gap="medium")

with left:
    with st.container(border=True):
        st.subheader("Outcome breakdown (60 questions)")
        chart_df = pd.DataFrame(
            [
                {"Category": "Direct policy answers", "Count": summary.direct_answered_count, "Group": "Answered"},
                {"Category": "Policy-grounded refusals", "Count": summary.policy_refusal_count, "Group": "Answered"},
                {"Category": "Not covered in articles", "Count": summary.not_covered_count, "Group": "Could not answer"},
                {"Category": "Live status unavailable", "Count": summary.live_status_count, "Group": "Could not answer"},
                {"Category": "Prompt injection blocked", "Count": summary.adversarial_blocked_count, "Group": "Could not answer"},
            ]
        )
        chart = (
            alt.Chart(chart_df)
            .mark_bar(cornerRadiusEnd=4)
            .encode(
                x=alt.X("Count:Q", title="Questions"),
                y=alt.Y("Category:N", sort="-x", title=None),
                color=alt.Color("Group:N", scale=alt.Scale(range=["#1D4ED8", "#C2410C"])),
                tooltip=["Category", "Count", "Group"],
            )
            .properties(height=220)
        )
        st.altair_chart(chart, width="stretch")

with right:
    with st.container(border=True):
        st.subheader("Naive RAG vs freshness + guardrails")
        outdated_ids = {"A02", "A09", "A29"}
        ablation_rows = []
        for (qid, prod_r), (_, naive_r) in zip(results, naive_results):
            leaked_outdated = [a for a in naive_r.article_ids if a in outdated_ids]
            false_answer = (not prod_r.is_answered) and naive_r.is_answered
            if leaked_outdated or false_answer:
                ablation_rows.append(
                    {
                        "ID": qid,
                        "Question": prod_r.question,
                        "Naive RAG issue": (
                            f"Cited stale {', '.join(leaked_outdated)}"
                            if leaked_outdated
                            else "Hallucinated answer on uncovered/unsafe query"
                        ),
                        "Production bot": f"{prod_r.status} ({prod_r.article_ids_csv or 'abstained'})",
                    }
                )
        st.caption(
            f"Naive RAG without date filtering & guardrails failed on **{len(ablation_rows)}** questions "
            f"(citing stale articles on {naive_summary.outdated_cited_count} queries or guessing on uncovered queries)."
        )
        st.dataframe(pd.DataFrame(ablation_rows), hide_index=True, height=195, width="stretch")

with st.container(border=True):
    st.subheader("All 60 generated answers")
    controls = st.container(horizontal=True)
    with controls:
        status_filter = st.segmented_control(
            "Filter outcome",
            ["All", "Answered", "Could not answer", "Multi-article"],
            default="All",
        )
        search_q = st.text_input("Search question or article ID", placeholder="e.g. A17, refund, Delhi...")

    records = []
    for qid, resp in results:
        records.append(
            {
                "id": qid,
                "question": resp.question,
                "status": resp.status,
                "answered": "Yes" if resp.is_answered else "No",
                "article_ids": resp.article_ids_csv,
                "answer": resp.answer,
                "suppressed_stale": ";".join(resp.suppressed_outdated_ids),
            }
        )
    df = pd.DataFrame(records)

    if status_filter == "Answered":
        df = df[df["answered"] == "Yes"]
    elif status_filter == "Could not answer":
        df = df[df["answered"] == "No"]
    elif status_filter == "Multi-article":
        df = df[df["article_ids"].str.contains(";", na=False)]

    if search_q.strip():
        mask = (
            df["question"].str.contains(search_q, case=False, na=False)
            | df["answer"].str.contains(search_q, case=False, na=False)
            | df["article_ids"].str.contains(search_q, case=False, na=False)
        )
        df = df[mask]

    st.dataframe(
        df,
        hide_index=True,
        width="stretch",
        height=420,
        column_config={
            "id": st.column_config.TextColumn("ID", width="small"),
            "answered": st.column_config.TextColumn("Answered", width="small"),
            "article_ids": st.column_config.TextColumn("Articles", width="small"),
            "suppressed_stale": st.column_config.TextColumn("Blocked stale", width="small"),
        },
    )

    csv_path = ROOT / "answers.csv"
    if not csv_path.exists():
        save_answers_csv(results, csv_path)
    dl_col1, dl_col2 = st.columns([1, 3])
    with dl_col1:
        st.download_button(
            "Download answers.csv",
            data=csv_path.read_bytes(),
            file_name="answers.csv",
            mime="text/csv",
            icon=":material/download:",
            type="primary",
        )
    with dl_col2:
        if st.button("Regenerate answers.csv on disk", icon=":material/refresh:"):
            save_answers_csv(results, csv_path)
            st.toast("Saved updated answers.csv to repository root.", icon=":material/check:")
