"""Tests the demo page's logic with a stubbed ask(): no model, no index.   python test_app.py"""
import sys, types
from pathlib import Path
HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))

calls = []
src = {"n": 1, "chunk_id": "c", "page_id": "p", "publisher": "IRAS", "title": "Stamp duty", "heading_path": "Leases",
       "url": "https://www.iras.gov.sg/x", "last_checked": "2026-11-15", "text": "0.4% of total rent $3,000"}
usage = {"model": "m", "prompt_tokens": 10, "completion_tokens": 5}


def fake_ask(q, k=6, alpha=0.7, audience=None, force_route=None):
    calls.append((q, k, alpha, audience, force_route))
    if "boom" in q:
        from llm import ChatError
        raise ChatError("Chat call failed for model 'x'")
    if force_route == "sql" or "median" in q:
        s = {**src, "publisher": "data.gov.sg", "title": "Quarterly median rent", "heading_path": "median_rent_by_town_flat_type"}
        return {"question": q, "route": "sql", "route_reason": "needs figures", "status": "answered",
                "answer": "The median is $3,400 in 2026-Q3 [1].", "sql": "SELECT quarter, median_rent FROM t",
                "columns": ["quarter", "median_rent"], "rows": [["2026-Q3", 3400.0]], "row_count": 1, "truncated": False,
                "sources": [s], "cited": [s], "problems": [], "retrieved": [], "usage": usage}
    return {"question": q, "route": "rag", "route_reason": "a rule", "status": "partial", "answer": "Duty is $72 on $18,000 [1].",
            "sources": [src], "cited": [{**src}], "problems": ["answer has no citations"], "retrieved": ["c"], "usage": usage}


fa, fs, fk = types.ModuleType("answer"), types.ModuleType("search"), types.ModuleType("ask")
fa.DEFAULT_K, fs.DEFAULT_ALPHA, fk.ask = 6, 0.7, fake_ask
sys.modules.update({"answer": fa, "search": fs, "ask": fk})

from streamlit.testing.v1 import AppTest  # noqa: E402

at = AppTest.from_file(str(HERE / "app.py"), default_timeout=20).run()
assert not at.exception, at.exception


def ask_button():
    return [b for b in at.button if b.label == "Ask"][0]


def text(at):
    return " ".join(m.value for m in at.markdown) + " " + " ".join(c.value for c in at.caption)


# a rules question
at.text_area[0].set_value("duty on $3,000 a month?"); ask_button().click(); at.run()
assert not at.exception, at.exception
md = text(at)
assert "Partly answered" in md and r"\$72" in md and "[Stamp duty > Leases](https://www.iras.gov.sg/x)" in md, md
assert "Route: rules pages (RAG)" in md and at.warning and "no citations" in at.warning[0].value
assert calls[-1] == ("duty on $3,000 a month?", 6, 0.7, None, None), calls[-1]

# a rent-figure question shows the query and rows, not retrieved passages
at.text_area[0].set_value("median rent 4-room Tampines?"); ask_button().click(); at.run()
assert not at.exception, at.exception
assert "Route: rent data (SQL)" in text(at) and at.code and "SELECT quarter" in at.code[0].value
assert len(at.dataframe) == 1 and "What the system retrieved" not in " ".join(e.label for e in at.expander)

# forcing a route, and audience, are passed through
at.selectbox[0].select("Flat owner"); at.selectbox[1].select("Rent data (SQL)"); at.run()
at.text_area[0].set_value("anything"); ask_button().click(); at.run()
assert calls[-1][3] == "owner" and calls[-1][4] == "sql", calls[-1]

# an example button fills the box and runs
[b for b in at.button if b.label.startswith("Can a Singapore PR")][0].click(); at.run()
assert calls[-1][0].startswith("Can a Singapore PR"), calls[-1]

# errors show as messages, not stack traces
at.text_area[0].set_value("boom"); ask_button().click(); at.run()
assert at.error and "Chat call failed" in at.error[0].value
print("app tests pass;", len(calls), "calls")
