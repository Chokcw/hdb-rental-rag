"""One entry point: a question goes to the right route, and comes back in one shape.

    python ask.py "What is the median rent for a 4-room flat in Tampines?"   # -> sql
    python ask.py "Can a PR rent out their whole flat?"                       # -> rag
    python ask.py "..." --route sql|rag     # skip the router
    python ask.py "..." --json

    from ask import ask
    result = ask("...")     # result["route"] is "sql" or "rag"; everything else matches answer()
"""
from __future__ import annotations

import argparse
import json
import sys

from answer import DEFAULT_K, answer, render
from llm import ChatError
from rent_sql import SqlError, format_rows, add_usage, route, sql_answer
from search import DEFAULT_ALPHA
from tracing import trace


@trace("ask", run_type="chain")
def ask(question: str, k: int = DEFAULT_K, alpha: float = DEFAULT_ALPHA, audience: str | None = None,
        force_route: str | None = None) -> dict:
    if force_route in ("sql", "rag"):
        chosen, why, route_usage = force_route, "chosen by the caller", None
    else:
        chosen, why, route_usage = route(question)
    result = sql_answer(question) if chosen == "sql" else answer(question, k=k, alpha=alpha, audience=audience)
    result["route"], result["route_reason"] = chosen, why
    result["usage"] = add_usage(result.get("usage"), route_usage)
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("question")
    ap.add_argument("--route", choices=["sql", "rag"], help="skip the router")
    ap.add_argument("--k", type=int, default=DEFAULT_K)
    ap.add_argument("--alpha", type=float, default=DEFAULT_ALPHA)
    ap.add_argument("--audience", choices=["owner", "tenant"])
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()
    try:
        r = ask(args.question, args.k, args.alpha, args.audience, args.route)
    except (ChatError, SqlError) as e:
        sys.exit(str(e))
    if args.json:
        print(json.dumps(r, indent=2, ensure_ascii=False, default=str))
        return
    print(f"route: {r['route']} ({r['route_reason']})\n")
    print(render(r))
    if r["route"] == "sql" and r.get("sql"):
        print(f"\nSQL:\n{r['sql']}\n\n{format_rows(r['columns'], r['rows'])}")


if __name__ == "__main__":
    main()
