"""Router check: does each question go to the right route?  Cheap: one short model call per question,
no index and no LangSmith needed.

    python evals/run_routing.py
    python evals/run_routing.py --show-all
"""
from __future__ import annotations

import argparse
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rent_sql import route, router_model  # noqa: E402


def load() -> list[dict]:
    qs = yaml.safe_load((ROOT / "evals" / "questions.yaml").read_text(encoding="utf-8"))["questions"]
    items = [{"id": q["id"], "question": q["question"], "want": "sql" if q["expect"] == "route_sql" else "rag"}
             for q in qs]
    extra = yaml.safe_load((ROOT / "evals" / "routing.yaml").read_text(encoding="utf-8"))["questions"]
    items += [{"id": f"extra{i + 1}", "question": q["question"], "want": q["route"]} for i, q in enumerate(extra)]
    return items


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--show-all", action="store_true", help="list every question, not just the misrouted ones")
    ap.add_argument("--concurrency", type=int, default=4)
    args = ap.parse_args()

    items = load()
    print(f"router={router_model()}  questions={len(items)}", flush=True)
    with ThreadPoolExecutor(args.concurrency) as pool:
        got = list(pool.map(lambda it: route(it["question"]), items))

    conf = Counter()
    for it, (r, why, _) in zip(items, got):
        it["got"], it["why"] = r, why
        conf[(it["want"], r)] += 1
    right = sum(1 for it in items if it["got"] == it["want"])
    print(f"\nrouting accuracy: {right}/{len(items)} = {right / len(items):.2f}\n")
    print(f"{'wanted':<8}{'->sql':>7}{'->rag':>7}")
    for w in ("sql", "rag"):
        print(f"{w:<8}{conf[(w, 'sql')]:>7}{conf[(w, 'rag')]:>7}")
    shown = items if args.show_all else [it for it in items if it["got"] != it["want"]]
    if shown:
        print("\n" + ("all questions:" if args.show_all else "misrouted:"))
        for it in shown:
            flag = "ok " if it["got"] == it["want"] else "BAD"
            print(f"  {flag} [{it['id']}] wanted {it['want']}, got {it['got']}: {it['question']}\n        {it['why']}")


if __name__ == "__main__":
    main()
