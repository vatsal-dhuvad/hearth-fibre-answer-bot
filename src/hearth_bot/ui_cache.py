"""Shared Streamlit cache helpers for bot initialization and benchmark evaluation."""

from __future__ import annotations

from pathlib import Path

import streamlit as st

from .pipeline import HearthAnswerBot, evaluate_questions


@st.cache_resource(show_spinner=False)
def get_bot(
    articles_dir: str,
    include_outdated: bool = False,
    use_llm: bool = False,
    api_key: str = "",
) -> HearthAnswerBot:
    return HearthAnswerBot(
        articles_dir=Path(articles_dir),
        include_outdated=include_outdated,
        use_llm=use_llm,
        api_key=api_key,
    )


@st.cache_data(show_spinner=False)
def get_benchmark_results(articles_dir: str, questions_csv: str, include_outdated: bool = False):
    bot = get_bot(articles_dir=articles_dir, include_outdated=include_outdated)
    return evaluate_questions(bot, Path(questions_csv))
