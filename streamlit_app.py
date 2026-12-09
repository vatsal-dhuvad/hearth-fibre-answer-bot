"""Streamlit faculty demo entrypoint for the Hearth Fibre Help Centre Answer Bot."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from hearth_bot.ui_cache import get_benchmark_results, get_bot  # noqa: E402


st.set_page_config(
    page_title="Hearth Fibre Answer Bot",
    page_icon=":material/support_agent:",
    layout="wide",
)

ARTICLES_DIR = str(ROOT / "data" / "articles")


if "use_llm" not in st.session_state:
    st.session_state.use_llm = False
if "gemini_api_key" not in st.session_state:
    st.session_state.gemini_api_key = os.environ.get("GEMINI_API_KEY", "")

with st.sidebar:
    st.markdown("### :material/router: Hearth Fibre AI")
    st.caption("Help centre grounded QA & safety guardrails")

    st.session_state.use_llm = st.toggle(
        "Optional Gemini 2.5 polish",
        value=st.session_state.use_llm,
        help="Default mode runs 100% offline with zero API dependency. Enable only if you enter a Gemini API key.",
    )
    if st.session_state.use_llm:
        st.session_state.gemini_api_key = st.text_input(
            "Gemini API key",
            value=st.session_state.gemini_api_key,
            type="password",
            placeholder="AIza...",
        )

    kb = get_bot(ARTICLES_DIR).kb
    with st.container(border=True):
        st.caption("Knowledge base snapshot")
        st.markdown(
            f"- **Active articles:** `{len(kb.active_articles)}` / `{len(kb.all_articles)}`\n"
            f"- **Outdated blocked:** `{len(kb.outdated_articles)}` (`A02`, `A09`, `A29`)\n"
            f"- **Eval set:** `60` real customer chats"
        )

pages = [
    st.Page("app_pages/chat_demo.py", title="Live answer bot", icon=":material/chat:", default=True),
    st.Page("app_pages/batch_evaluation.py", title="60-question benchmark", icon=":material/fact_check:"),
    st.Page("app_pages/knowledge_base.py", title="Knowledge base & freshness", icon=":material/library_books:"),
    st.Page("app_pages/architecture_design.py", title="Design note & 30k/day scale", icon=":material/architecture:"),
]

nav = st.navigation(pages)
nav.run()
