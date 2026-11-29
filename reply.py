"""Parsing shared by the RAG answer and the SQL answer: the STATUS line and [n] citations.

Kept apart from answer.py so the SQL route can use it without importing the search stack.
"""
from __future__ import annotations

import re

from tracing import trace

STATUS_RE = re.compile(r"^\s*STATUS:\s*(answered|partial|not_covered)\s*\n?", re.I)
CITE_RE = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")


def parse_status(text: str) -> tuple[str, str]:
    m = STATUS_RE.match(text)
    if not m:
        return "unknown", text.strip()
    return m.group(1).lower(), text[m.end():].strip()


@trace("check_citations", run_type="tool")
def check_citations(answer: str, n_sources: int) -> dict:
    cited = [int(n) for grp in CITE_RE.findall(answer) for n in re.split(r"\s*,\s*", grp)]
    return {"cited": sorted(set(c for c in cited if 1 <= c <= n_sources)),
            "invalid": sorted(set(c for c in cited if not 1 <= c <= n_sources))}
