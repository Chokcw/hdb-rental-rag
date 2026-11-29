"""Demo web page for the HDB rental RAG.

    pip install -r requirements.txt
    streamlit run app.py

It calls the same answer() function the CLI and the evals use, so what you see here is what was
scored. Nothing in this file touches search, prompts or models.
"""
from __future__ import annotations

import time

import streamlit as st

import config  # noqa: F401  (loads .env first)
from answer import DEFAULT_K, answer
from llm import ChatError, chat_model
from search import DEFAULT_ALPHA

EXAMPLES = [
    "Can a Singapore PR rent out their whole HDB flat?",
    "How many bedrooms can I rent out in a 4-room flat, and how many people can stay in total?",
    "How many tenants can I have in a 4-room flat, and until when?",
    "What is the stamp duty on a 2-year lease at $3,000 a month?",
    "I want to rent my whole flat to two PRs. What limits apply?",
    "Can I evict my tenant early if they are noisy?",
    "Which HDB town is the best to rent in?",
]

STATUS_LABEL = {
    "answered": ":green[**Answered**] from the sources",
    "partial": ":orange[**Partly answered**]: the sources cover only some of it",
    "not_covered": ":red[**Not covered**]: the sources do not answer this",
    "unknown": ":gray[**Unknown status**]: the model skipped the STATUS line",
}


def safe(text: str) -> str:
    """Streamlit markdown reads $...$ as maths; rents and fees are full of dollar signs."""
    return text.replace("$", r"\$")


st.set_page_config(page_title="HDB rental rules Q&A", page_icon="🏠", layout="centered")
st.title("HDB rental rules Q&A")
st.caption("Answers come only from official HDB, IRAS, CEA and gov.sg pages, with citations. "
           "Information only, not legal advice. Check the linked page before you act.")

with st.sidebar:
    st.header("Settings")
    audience = st.selectbox("Who is asking?", ["Anyone", "Flat owner", "Tenant"],
                            help="Owner and tenant questions search different pages; "
                                 "'Anyone' searches everything.")
    k = st.slider("Passages retrieved (k)", 3, 10, DEFAULT_K)
    alpha = st.slider("Search mix (0 = keywords, 1 = meaning)", 0.0, 1.0, float(DEFAULT_ALPHA), 0.1)
    st.caption(f"Answer model: `{chat_model()}`")
    st.divider()
    st.subheader("Try one")
    for i, ex in enumerate(EXAMPLES):
        if st.button(ex, key=f"ex{i}", use_container_width=True):
            st.session_state["question"] = ex
            st.session_state["run"] = True

question = st.text_area("Your question", key="question", height=80,
                        placeholder="e.g. Can I rent out a bedroom in my 3-room flat?")
if st.button("Ask", type="primary"):
    st.session_state["run"] = True

if st.session_state.pop("run", False) and question.strip():
    aud = {"Anyone": None, "Flat owner": "owner", "Tenant": "tenant"}[audience]
    t0 = time.time()
    try:
        with st.spinner("Searching the sources and writing the answer..."):
            st.session_state["result"] = answer(question.strip(), k=k, alpha=alpha, audience=aud)
            st.session_state["secs"] = time.time() - t0
    except ChatError as e:
        st.session_state.pop("result", None)
        st.error(str(e))
    except SystemExit as e:  # embed/index setup problems exit with a message
        st.session_state.pop("result", None)
        st.error(f"Setup problem: {e}")

r = st.session_state.get("result")
if r:
    st.divider()
    st.markdown(STATUS_LABEL.get(r["status"], STATUS_LABEL["unknown"]))
    st.markdown(safe(r["answer"]))

    if r["cited"]:
        st.subheader("Sources")
        for c in r["cited"]:
            where = f" > {c['heading_path']}" if c["heading_path"] else ""
            st.markdown(f"**[{c['n']}]** {c['publisher']}: [{c['title']}{where}]({c['url']})  \n"
                        f"<small>last checked {c['last_checked']}</small>", unsafe_allow_html=True)

    for p in r["problems"]:
        st.warning(f"Check this answer: {p}")

    with st.expander(f"What the system retrieved ({len(r['sources'])} passages)"):
        st.caption("These are the exact passages the model was given. Cited ones are marked.")
        cited = {c["n"] for c in r["cited"]}
        for s in r["sources"]:
            mark = " (cited)" if s["n"] in cited else ""
            st.markdown(f"**[{s['n']}] {s['publisher']}: {s['title']}**{mark}")
            if s["heading_path"]:
                st.caption(s["heading_path"])
            st.text(s["text"])

    u = r.get("usage") or {}
    st.caption(f"{u.get('model', '?')} · {u.get('prompt_tokens', '?')} prompt + "
               f"{u.get('completion_tokens', '?')} answer tokens · {st.session_state.get('secs', 0):.1f}s")
