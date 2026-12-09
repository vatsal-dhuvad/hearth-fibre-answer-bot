"""Knowledge base browser and automated freshness / supersession audit."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from hearth_bot.ui_cache import get_bot


ARTICLES_DIR = str(Path(__file__).resolve().parent.parent / "data" / "articles")

st.title("Knowledge base & freshness audit")
st.caption(
    "Automatically flags outdated help centre articles when a newer article (>= 180 days newer) "
    "governs the same policy domain with high lexical overlap."
)

kb = get_bot(ARTICLES_DIR).kb

with st.container(border=True):
    st.subheader("Detected outdated / superseded policies")
    for old_art in kb.outdated_articles:
        new_art = kb.get(old_art.superseded_by)
        st.warning(old_art.supersession_reason, icon=":material/update:")
        c1, c2 = st.columns(2, gap="medium")
        with c1:
            with st.container(border=True):
                st.badge(f"Outdated · {old_art.article_id} ({old_art.last_updated})", color="red")
                st.markdown(f"**{old_art.title}**")
                st.text(old_art.body)
        with c2:
            with st.container(border=True):
                st.badge(f"Active · {new_art.article_id} ({new_art.last_updated})", color="green")
                st.markdown(f"**{new_art.title}**")
                st.text(new_art.body)

st.subheader("All 40 help centre articles")
controls = st.container(horizontal=True)
with controls:
    view_mode = st.segmented_control("Status", ["All", "Active only", "Outdated only"], default="All")
    query = st.text_input("Filter by ID, title, or text", placeholder="e.g. grievance, A18, router...")

articles = kb.all_articles
if view_mode == "Active only":
    articles = kb.active_articles
elif view_mode == "Outdated only":
    articles = kb.outdated_articles

if query.strip():
    ql = query.lower()
    articles = [
        a for a in articles
        if ql in a.article_id.lower() or ql in a.title.lower() or ql in a.body.lower()
    ]

table = pd.DataFrame(
    [
        {
            "ID": a.article_id,
            "Title": a.title,
            "Last updated": a.last_updated.isoformat(),
            "Status": f"Outdated (-> {a.superseded_by})" if a.is_outdated else "Active",
            "Sentences": len(a.sentences),
        }
        for a in articles
    ]
)
st.dataframe(table, hide_index=True, width="stretch", height=280)

if articles:
    selected_id = st.selectbox(
        "Inspect full article",
        options=[a.article_id for a in articles],
        format_func=lambda aid: f"{aid} — {kb.get(aid).title}",
    )
    art = kb.get(selected_id)
    with st.container(border=True):
        st.markdown(f"#### {art.article_id}: {art.title}")
        st.caption(f"Last updated: {art.last_updated.isoformat()}")
        if art.is_outdated:
            st.badge(f"Superseded by {art.superseded_by}", color="red", icon=":material/block:")
        else:
            st.badge("Active policy", color="green", icon=":material/verified:")
        st.markdown(art.body)
