"""SQL route: rent-figure questions answered from the data.gov.sg tables in data/rentals.db.

    python rent_sql.py "What is the median rent for a 4-room flat in Tampines?"
    python rent_sql.py --schema          # print exactly what the model is told about the tables
    python rent_sql.py --route "..."     # only show which route a question would take

Steps (each is a span in LangSmith):  route -> generate_sql -> run_query -> explain

Why this is separate from RAG: rows of numbers answer "what is the median rent" correctly only
when the arithmetic is done by a database, not by a model reading text chunks.

Safety, because the SQL is written by a model. Three independent layers:
  1. the database is opened read-only;
  2. an SQLite authorizer allows SELECT on the known tables and nothing else (no PRAGMA, ATTACH,
     sqlite_master, writes), so even a clever query cannot do more;
  3. a time limit stops runaway queries, and results are capped at MAX_ROWS.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sqlite3
import sys
import time
from pathlib import Path

import yaml

import config  # noqa: F401  (loads .env first)
from llm import ChatError, chat, chat_model
from reply import check_citations, parse_status
from tracing import trace

ROOT = Path(__file__).parent
MAX_ROWS = 200        # most rows a query may return
SHOW_ROWS = 40        # most rows shown to the model and to the person
QUERY_SECONDS = 5.0   # a query running longer than this is aborted
DISTINCT_LIMIT = 40   # list a column's values in the schema when it has this few


class SqlError(Exception):
    """The query was rejected or failed. The message is shown to the model on a retry."""


def db_path() -> Path:
    return Path(os.getenv("RENTALS_DB") or ROOT / "data" / "rentals.db")


def router_model() -> str:
    return os.getenv("ROUTER_MODEL") or chat_model()


def sql_model() -> str:
    return os.getenv("SQL_MODEL") or chat_model()


def dataset_meta() -> dict[str, dict]:
    seeds = yaml.safe_load((ROOT / "seeds.yaml").read_text(encoding="utf-8"))
    return {d["id"]: d for d in seeds.get("datasets", [])}


def add_usage(*usages: dict | None) -> dict:
    us = [u for u in usages if u]
    return {"model": us[0].get("model") if us else None,
            "prompt_tokens": sum(u.get("prompt_tokens") or 0 for u in us),
            "completion_tokens": sum(u.get("completion_tokens") or 0 for u in us)}


# ------------------------------------------------------------------ 1. route

ROUTER_PROMPT = """You decide how to answer a question about renting HDB flats in Singapore.
Reply with one JSON object only: {"route": "sql" or "rag", "reason": "<one short sentence>"}

Use "sql" only when the answer has to be looked up or calculated from rental records: the median
or typical rent for a town and flat type, how rents compare between towns or change over time, or
the number of rental approvals.

Use "rag" for everything else: rules, eligibility, fees, rental periods, quotas, forms, tenancy
agreements, tax and stamp duty (even when the question contains numbers or dollar amounts), and
anything outside HDB flats. If you are unsure, choose "rag".

Examples:
"What is the median rent for a 4-room flat in Tampines?" -> sql
"How many rental approvals were there for 3-room flats last quarter?" -> sql
"Is Bedok cheaper to rent in than Tampines?" -> sql
"How many bedrooms can I rent out in a 4-room flat?" -> rag
"What is the stamp duty on a 2-year lease at $3,000 a month?" -> rag
"What is the fee to apply to rent out a bedroom?" -> rag"""


@trace("route", run_type="chain")
def route(question: str) -> tuple[str, str, dict]:
    """Returns (route, reason, usage). Anything unreadable falls back to 'rag'."""
    text, usage = chat([{"role": "system", "content": ROUTER_PROMPT},
                        {"role": "user", "content": question}],
                       temperature=0.0, max_tokens=800, model=router_model())
    m = re.search(r"\{.*\}", text, re.S)
    try:
        obj = json.loads(m.group(0)) if m else {}
    except json.JSONDecodeError:
        obj = {}
    r = str(obj.get("route", "")).lower()
    if r not in ("sql", "rag"):
        return "rag", "router reply was unreadable; defaulted to rag", usage
    return r, str(obj.get("reason", "")), usage


# ------------------------------------------------------------------ 2. schema the model sees

_schema_cache: dict[tuple, str] = {}


def _connect_ro() -> sqlite3.Connection:
    p = db_path()
    if not p.exists():
        raise SqlError(f"{p} not found. Build it first: python fetch_datasets.py")
    return sqlite3.connect(f"{p.resolve().as_uri()}?mode=ro", uri=True)


def allowed_tables(conn: sqlite3.Connection) -> list[str]:
    have = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    wanted = [t for t in dataset_meta() if t in have]
    return wanted or sorted(t for t in have if not t.startswith("sqlite_"))


NUMERIC_LOOKING = re.compile(r"^\$?[\d,]+(\.\d+)?$")


def _mostly_numbers(conn: sqlite3.Connection, table: str, col: str) -> bool:
    """True when most of a column's values look like numbers (stored as numbers or as text like '3,400')."""
    vals = [r[0] for r in conn.execute(
        f'SELECT "{col}" FROM "{table}" WHERE "{col}" IS NOT NULL LIMIT 200')]
    nums = sum(1 for v in vals if isinstance(v, (int, float)) or NUMERIC_LOOKING.match(str(v).strip()))
    return bool(vals) and nums / len(vals) >= 0.5


def describe_schema() -> str:
    """Tables, columns, the values that exist and a few rows: so the model uses real spellings,
    knows the latest period, and knows which placeholder values (like '-') sit in numeric columns."""
    p = db_path()
    key = (str(p), p.stat().st_mtime if p.exists() else 0)
    if key in _schema_cache:
        return _schema_cache[key]
    conn = _connect_ro()
    meta, out = dataset_meta(), []
    try:
        for t in allowed_tables(conn):
            n = conn.execute(f'SELECT COUNT(*) FROM "{t}"').fetchone()[0]
            cols = [r[1] for r in conn.execute(f'PRAGMA table_info("{t}")')]
            out.append(f'TABLE {t}  ({n} rows)\n  {meta.get(t, {}).get("description", "")}')
            for c in cols:
                d = conn.execute(f'SELECT COUNT(DISTINCT "{c}") FROM "{t}"').fetchone()[0]
                if d <= DISTINCT_LIMIT:
                    vals = [r[0] for r in conn.execute(f'SELECT DISTINCT "{c}" FROM "{t}" ORDER BY 1')]
                    info = "values: " + ", ".join(repr(v) for v in vals)
                else:
                    lo, hi = conn.execute(f'SELECT MIN("{c}"), MAX("{c}") FROM "{t}"').fetchone()
                    info = f"{d} distinct values, from {lo!r} to {hi!r}"
                    if _mostly_numbers(conn, t, c):
                        odd = [r[0] for r in conn.execute(
                            f'SELECT DISTINCT "{c}" FROM "{t}" WHERE "{c}" IS NOT NULL '
                            f'AND TRIM("{c}") GLOB \'*[^0-9.,$ ]*\' LIMIT 8')]
                        if odd:
                            info += f"; NOT numbers (placeholders): {odd}"
                out.append(f"  - {c}: {info}")
            rows = conn.execute(f'SELECT * FROM "{t}" LIMIT 3').fetchall()
            out.append("  sample rows: " + "; ".join(str(r) for r in rows) + "\n")
    finally:
        conn.close()
    _schema_cache[key] = "\n".join(out)
    return _schema_cache[key]


# ------------------------------------------------------------------ 3. write and run SQL

SQL_PROMPT = """You write one read-only SQLite query that answers a question about HDB rentals in Singapore, using only the tables below.

Rules:
1. One statement: SELECT, or WITH ... SELECT. Use only the tables and columns listed.
2. Columns have no declared types and values may be stored as text. For numbers use CAST(col AS REAL) or CAST(col AS INTEGER), and remove placeholder values (such as '-', '*' or 'na') before calculating. Remove commas or $ with replace() if the sample rows show them.
3. Match towns and flat types exactly as spelled in the values lists below.
4. For "last quarter", "latest" or "recent", use the latest period in that table (see the ranges below), not today's date.
5. For median rent, use the quarterly median table. SQLite has no MEDIAN(); only calculate a median from individual rows (with window functions) when the quarterly table cannot answer the question.
6. Always return the period column(s) (quarter or month) next to the figures. Add ORDER BY, and LIMIT 200 or less.
7. If the tables cannot answer the question (private property, forecasts, a town or flat type that does not exist in the data, rules or fees), reply with one line: CANNOT: <short reason>.

Reply with the SQL in a ```sql block, or the CANNOT line, and nothing else.

Tables:
"""


def extract_sql(text: str) -> str | None:
    """None means the model declined (CANNOT)."""
    if re.match(r"\s*CANNOT\b", text, re.I):
        return None
    m = re.search(r"```(?:sql)?\s*(.*?)```", text, re.S | re.I)
    return (m.group(1) if m else text).strip()


@trace("generate_sql", run_type="chain")
def generate_sql(question: str, error: str | None = None, previous: str | None = None) -> tuple[str | None, str, dict]:
    """Returns (sql or None, decline reason, usage)."""
    messages = [{"role": "system", "content": SQL_PROMPT + describe_schema()},
                {"role": "user", "content": question}]
    if error:
        messages += [{"role": "assistant", "content": f"```sql\n{previous}\n```"},
                     {"role": "user", "content": f"That query failed: {error}\nWrite a corrected query."}]
    text, usage = chat(messages, temperature=0.0, max_tokens=1500, model=sql_model())
    sql = extract_sql(text)
    reason = re.sub(r"(?i)^\s*cannot:?\s*", "", text).strip() if sql is None else ""
    return sql, reason, usage


FORBIDDEN = re.compile(r"\b(insert|update|delete|drop|alter|create|attach|detach|pragma|vacuum|reindex|"
                       r"analyze|begin|commit|rollback|savepoint|load_extension)\b", re.I)


def _strip_literals(sql: str) -> str:
    return re.sub(r"'(?:[^']|'')*'", "''", sql)


def validate_sql(sql: str) -> str:
    """Early, readable rejection. The authorizer below is the layer that actually enforces safety."""
    s = (sql or "").strip().rstrip(";").strip()
    bare = _strip_literals(s)
    if not s:
        raise SqlError("the query is empty")
    if ";" in bare:
        raise SqlError("only one statement is allowed")
    if not re.match(r"(?is)^(select|with)\b", s):
        raise SqlError("only SELECT queries are allowed")
    m = FORBIDDEN.search(bare)
    if m:
        raise SqlError(f"'{m.group(1)}' is not allowed")
    return s


def _code(name: str, default: int) -> int:
    return getattr(sqlite3, name, default)


def _authorizer(allowed: set[str], seen: set[str]):
    SELECT, READ = _code("SQLITE_SELECT", 21), _code("SQLITE_READ", 20)
    FUNCTION, RECURSIVE = _code("SQLITE_FUNCTION", 31), _code("SQLITE_RECURSIVE", 33)
    OK, DENY = _code("SQLITE_OK", 0), _code("SQLITE_DENY", 1)

    def check(action, arg1, arg2, dbname, source):
        if action in (SELECT, RECURSIVE):
            return OK
        if action == READ:
            if dbname is None:  # a WITH alias or subquery, not a stored table
                return OK
            if arg1 in allowed:
                seen.add(arg1)
                return OK
            return DENY  # any stored table that is not one of ours, including sqlite_master
        if action == FUNCTION:
            return DENY if (arg2 or "").lower() == "load_extension" else OK
        return DENY  # writes, PRAGMA, ATTACH, schema access: everything else
    return check


@trace("run_query", run_type="tool")
def run_query(sql: str, validate: bool = True) -> dict:
    """Runs the query read-only. Returns {sql, columns, rows, truncated, tables}. Raises SqlError."""
    s = validate_sql(sql) if validate else sql
    conn = _connect_ro()
    seen: set[str] = set()
    try:
        conn.set_authorizer(_authorizer(set(allowed_tables(conn)), seen))
        deadline = time.time() + QUERY_SECONDS
        conn.set_progress_handler(lambda: 1 if time.time() > deadline else 0, 10_000)
        try:
            cur = conn.execute(s)
            rows = cur.fetchmany(MAX_ROWS + 1)
            cols = [d[0] for d in cur.description or []]
        except sqlite3.OperationalError as e:
            if "interrupted" in str(e).lower():
                raise SqlError(f"the query took longer than {QUERY_SECONDS:g}s") from e
            raise SqlError(str(e)) from e
        except (sqlite3.DatabaseError, sqlite3.Warning) as e:
            raise SqlError(str(e)) from e
    finally:
        conn.close()
    return {"sql": s, "columns": cols, "rows": [list(r) for r in rows[:MAX_ROWS]],
            "truncated": len(rows) > MAX_ROWS, "tables": sorted(seen)}


# ------------------------------------------------------------------ 4. explain the rows

DATA_NOTES = """- Rents are as declared by owners in the rental application forms.
- The published median rents are rounded to the nearest $10.
- A '-' means there were no rental transactions that quarter. A '*' (or 'na') means the median is not shown because there were fewer than 20 transactions for that town and flat type. Explain this if you see it; never treat it as zero."""

EXPLAIN_PROMPT = """You answer a question about HDB rentals in Singapore using ONLY the query result you are given.

Rules:
1. Use only the numbers in the result. Never estimate, extend a trend or use outside knowledge.
2. Say which period the figures cover (the quarter or months in the result), and cite the dataset as [1] (or [2]...) as numbered under Sources.
3. Say how the figure should be read, using the notes below when they apply (they are HDB's published notes on its rental statistics).
4. If the result is empty or does not answer the question, say so plainly and say what the data does cover.
5. Be brief: the answer first, then a short note on the period and how to read the figure. Do not mention SQL, tables or columns.

The first line must be exactly one of:
STATUS: answered      (the result fully answers the question)
STATUS: partial       (it answers only part of it)
STATUS: not_covered   (it does not answer it)
Then a blank line, then your answer.

Notes on the data:
""" + DATA_NOTES


def format_rows(columns: list[str], rows: list[list], limit: int = SHOW_ROWS) -> str:
    lines = ["\t".join(columns)] + ["\t".join("" if v is None else str(v) for v in r) for r in rows[:limit]]
    if len(rows) > limit:
        lines.append(f"... {len(rows) - limit} more rows not shown")
    return "\n".join(lines)


def _sources(tables: list[str], result: dict) -> list[dict]:
    meta = dataset_meta()
    p = db_path()
    checked = time.strftime("%Y-%m-%d", time.localtime(p.stat().st_mtime)) if p.exists() else ""
    preview = (f"SQL: {result['sql']}\n\n" + format_rows(result["columns"], result["rows"])
               + "\n\nNotes on the data (HDB rental statistics page):\n" + DATA_NOTES)
    return [{"n": i, "chunk_id": f"sql:{t}", "page_id": f"dataset:{t}", "publisher": "data.gov.sg",
             "title": (meta.get(t, {}).get("description") or t), "heading_path": t,
             "url": f"https://data.gov.sg/datasets/{meta[t]['dataset_id']}/view" if t in meta else "https://data.gov.sg",
             "last_checked": checked, "text": preview} for i, t in enumerate(tables, 1)]


@trace("explain", run_type="chain")
def explain(question: str, result: dict, sources: list[dict]) -> tuple[str, str, dict]:
    src = "\n".join(f"[{s['n']}] data.gov.sg dataset: {s['title']}" for s in sources)
    shown = f"{len(result['rows'])} rows" + (" (more existed; capped)" if result["truncated"] else "")
    user = (f"Sources:\n{src}\n\nQuery used:\n{result['sql']}\n\nQuery result ({shown}):\n"
            f"{format_rows(result['columns'], result['rows'])}\n\nQuestion: {question}")
    raw, usage = chat([{"role": "system", "content": EXPLAIN_PROMPT}, {"role": "user", "content": user}],
                      temperature=0.0, max_tokens=1200, model=chat_model())
    status, text = parse_status(raw)
    return status, text, usage


# ------------------------------------------------------------------ the whole route

def _empty(question: str, status: str, text: str, problems: list[str], usage: dict, sql: str = "") -> dict:
    return {"question": question, "route": "sql", "status": status, "answer": text, "sql": sql,
            "columns": [], "rows": [], "row_count": 0, "truncated": False, "sources": [], "cited": [],
            "problems": problems, "retrieved": [], "usage": usage}


@trace("sql_answer", run_type="chain")
def sql_answer(question: str) -> dict:
    """Same result shape as answer.answer(), plus sql / columns / rows."""
    usages: list[dict] = []
    try:
        describe_schema()
    except SqlError as e:
        return _empty(question, "not_covered", f"The rent data is not available: {e}", [str(e)], add_usage())

    sql, reason, u = generate_sql(question)
    usages.append(u)
    if sql is None:
        msg = ("I can't answer that from HDB's rent data, which covers median rents by town and flat "
               "type and the number of rental approvals." + (f" ({reason})" if reason else ""))
        return _empty(question, "not_covered", msg, [], add_usage(*usages))

    result, error = None, ""
    for attempt in range(2):  # one retry, with the error shown to the model
        try:
            result = run_query(sql)
            break
        except SqlError as e:
            error = str(e)
            if attempt == 0:
                sql2, reason, u = generate_sql(question, error=error, previous=sql)
                usages.append(u)
                if sql2 is None:
                    break
                sql = sql2
    if result is None:
        return _empty(question, "not_covered", "I could not turn that into a query the data can answer.",
                      [f"query failed: {error}"], add_usage(*usages), sql=sql or "")

    sources = _sources(result["tables"], result) if result["tables"] else []
    status, text, u = explain(question, result, sources)
    usages.append(u)
    cites = check_citations(text, len(sources))
    problems = []
    if cites["invalid"]:
        problems.append(f"cites sources that do not exist: {cites['invalid']}")
    if status in ("answered", "partial") and not cites["cited"]:
        problems.append("answer has no citations")
    if status == "unknown":
        problems.append("model did not start with a STATUS line")
    cited = [{k: sources[n - 1][k] for k in ("n", "page_id", "title", "heading_path", "url", "publisher", "last_checked")}
             for n in cites["cited"]]
    return {"question": question, "route": "sql", "status": status, "answer": text, "sql": result["sql"],
            "columns": result["columns"], "rows": result["rows"], "row_count": len(result["rows"]),
            "truncated": result["truncated"], "sources": sources, "cited": cited, "problems": problems,
            "retrieved": [s["chunk_id"] for s in sources], "usage": add_usage(*usages)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("question", nargs="?")
    ap.add_argument("--schema", action="store_true", help="print what the model is told about the tables")
    ap.add_argument("--route", action="store_true", help="only show the route chosen for the question")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()
    try:
        if args.schema:
            print(describe_schema())
            return
        if not args.question:
            ap.error("give a question, or use --schema")
        if args.route:
            r, why, _ = route(args.question)
            print(f"{r}: {why}")
            return
        r = sql_answer(args.question)
    except (SqlError, ChatError) as e:
        sys.exit(str(e))
    if args.json:
        print(json.dumps(r, indent=2, ensure_ascii=False, default=str))
        return
    print(f"[{r['status']}]\n\n{r['answer']}\n\nSQL:\n{r['sql']}\n\n{format_rows(r['columns'], r['rows'])}")
    for c in r["cited"]:
        print(f"\n[{c['n']}] {c['publisher']}: {c['title']} (file last built {c['last_checked']})\n    {c['url']}")
    for p in r["problems"]:
        print(f"! {p}")


if __name__ == "__main__":
    main()
