"""Tests for the SQL route. No network and no real model: the model is replaced by a script,
and the database is a small synthetic copy of the real tables.   python test_rent_sql.py"""
from __future__ import annotations

import os
import sqlite3
import sys
import tempfile
import types
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))

TMP = Path(tempfile.mkdtemp())
os.environ["RENTALS_DB"] = str(TMP / "rentals.db")


def build_db():
    """Same shape as fetch_datasets.write_table: untyped columns, values stored as text."""
    db = sqlite3.connect(os.environ["RENTALS_DB"])
    def table(name, cols, rows):
        db.execute(f'CREATE TABLE "{name}" ({", ".join(chr(34) + c + chr(34) for c in cols)})')
        db.executemany(f'INSERT INTO "{name}" VALUES ({", ".join("?" * len(cols))})', rows)
    med = [(q, t, f, v) for q, vals in {"2026-Q2": ("3300", "2700"), "2026-Q3": ("3400", "2800")}.items()
           for t in ("TAMPINES", "BEDOK") for f, v in zip(("4-ROOM", "3-ROOM"), vals)]
    med = [("2025-Q1", "BISHAN", "1-ROOM", "-")] + med + [("2026-Q3", "BISHAN", "2-ROOM", "-"), ("2026-Q3", "BISHAN", "1-ROOM", "na")]
    table("median_rent_by_town_flat_type", ["quarter", "town", "flat_type", "median_rent"], med)
    table("rental_approvals_by_flat_type", ["quarter", "flat_type", "rental_approvals"],
          [("2026-Q2", "3-ROOM", "900"), ("2026-Q3", "3-ROOM", "1000"), ("2026-Q3", "4-ROOM", "1500")])
    table("renting_out_of_flats", ["rent_approval_date", "town", "block", "street_name", "flat_type", "monthly_rent"],
          [("2026-07", "TAMPINES", "1", "ST A", "4-ROOM", "3400"), ("2026-08", "BEDOK", "2", "ST B", "3-ROOM", "2800")])
    db.commit()
    db.close()


build_db()

import rent_sql as rs  # noqa: E402


class FakeChat:
    """Replaces llm.chat. Replies are queued; every call is recorded."""
    def __init__(self, replies):
        self.replies, self.calls = list(replies), []

    def __call__(self, messages, temperature=0.0, max_tokens=900, model=None):
        self.calls.append(messages)
        return self.replies.pop(0), {"model": "fake", "prompt_tokens": 10, "completion_tokens": 5}


def expect_error(fn, *args, contains="", **kw):
    try:
        fn(*args, **kw)
    except rs.SqlError as e:
        assert contains.lower() in str(e).lower(), f"error was {e!r}, wanted {contains!r}"
        return
    raise AssertionError(f"expected SqlError containing {contains!r}")


def test_validate_accepts_select_and_with():
    assert rs.validate_sql("SELECT 1;") == "SELECT 1"
    assert rs.validate_sql("with a as (select 1) select * from a").startswith("with")
    assert rs.validate_sql("SELECT replace(town, 'A', 'B') FROM median_rent_by_town_flat_type")  # replace() is fine
    assert rs.validate_sql("SELECT 'drop; table' AS x")  # words inside a string literal are fine


def test_validate_rejects_the_rest():
    for sql, why in [("", "empty"), ("SELECT 1; SELECT 2", "one statement"), ("DROP TABLE x", "only select"),
                     ("INSERT INTO x VALUES (1)", "only select"), ("SELECT 1 FROM t WHERE x=1 UNION SELECT 1; DROP TABLE t", "one statement"),
                     ("WITH a AS (SELECT 1) DELETE FROM t", "delete"), ("SELECT * FROM t -- pragma\n, pragma_table_info('t')", "pragma")]:
        expect_error(rs.run_query, sql, contains=why.split()[0])


def test_authorizer_blocks_what_validation_would_miss():
    """validate=False skips the early check, to prove the authorizer enforces safety on its own."""
    for sql in ["SELECT * FROM sqlite_master", "WITH x AS (SELECT * FROM sqlite_master) SELECT * FROM x",
                "SELECT * FROM main.sqlite_schema", "PRAGMA table_info(renting_out_of_flats)",
                "ATTACH DATABASE ':memory:' AS x", "CREATE TABLE z (a)", "DELETE FROM renting_out_of_flats",
                "SELECT load_extension('x')"]:
        try:
            rs.run_query(sql, validate=False)
        except rs.SqlError:
            continue
        raise AssertionError(f"was allowed: {sql}")
    # and the data is untouched
    conn = sqlite3.connect(os.environ["RENTALS_DB"])
    assert conn.execute("SELECT COUNT(*) FROM renting_out_of_flats").fetchone()[0] == 2
    conn.close()


def test_run_query_reads_allowed_tables():
    r = rs.run_query('SELECT quarter, CAST(median_rent AS REAL) AS rent FROM median_rent_by_town_flat_type '
                     "WHERE town='TAMPINES' AND flat_type='4-ROOM' ORDER BY quarter")
    assert r["columns"] == ["quarter", "rent"] and r["rows"] == [["2026-Q2", 3300.0], ["2026-Q3", 3400.0]]
    assert r["tables"] == ["median_rent_by_town_flat_type"] and not r["truncated"]


def test_row_cap_and_time_limit():
    r = rs.run_query("WITH RECURSIVE n(i) AS (SELECT 1 UNION ALL SELECT i+1 FROM n WHERE i < 1000) "
                     "SELECT i FROM n, renting_out_of_flats LIMIT 1000")
    assert len(r["rows"]) == rs.MAX_ROWS and r["truncated"]
    old, rs.QUERY_SECONDS = rs.QUERY_SECONDS, 0.3
    try:
        expect_error(rs.run_query, "WITH RECURSIVE n(i) AS (SELECT 1 UNION ALL SELECT i+1 FROM n) "
                     "SELECT COUNT(*) FROM n", contains="took longer")
    finally:
        rs.QUERY_SECONDS = old


def test_missing_database():
    old = os.environ["RENTALS_DB"]
    os.environ["RENTALS_DB"] = str(TMP / "nope.db")
    try:
        expect_error(rs.run_query, "SELECT 1", contains="fetch_datasets")
    finally:
        os.environ["RENTALS_DB"] = old


def test_schema_shows_values_period_range_and_placeholders():
    s = rs.describe_schema()
    assert "TABLE median_rent_by_town_flat_type" in s and "'TAMPINES'" in s and "'4-ROOM'" in s
    assert "'2026-Q3'" in s                      # periods listed (few enough to list)
    assert "'-'" in s and "'na'" in s            # placeholder values in a numeric column are surfaced
    assert "sqlite_master" not in s


GOOD_SQL = ("```sql\nSELECT quarter, CAST(median_rent AS REAL) AS median_rent FROM median_rent_by_town_flat_type "
            "WHERE town='TAMPINES' AND flat_type='4-ROOM' ORDER BY quarter DESC LIMIT 1\n```")
ANSWER = "STATUS: answered\n\nThe median rent for a 4-room flat in Tampines was $3,400 in 2026-Q3 [1]. Rents are as declared by owners."


def test_full_route_happy_path():
    rs.chat = FakeChat([GOOD_SQL, ANSWER])
    r = rs.sql_answer("What is the median rent for a 4-room flat in Tampines?")
    assert r["route"] == "sql" and r["status"] == "answered" and r["problems"] == []
    assert r["rows"] == [["2026-Q3", 3400.0]] and r["row_count"] == 1
    assert [c["n"] for c in r["cited"]] == [1] and r["cited"][0]["publisher"] == "data.gov.sg"
    assert r["cited"][0]["url"].startswith("https://data.gov.sg/datasets/d_")
    assert "3400" in r["sources"][0]["text"] and "SELECT" in r["sources"][0]["text"]
    assert r["usage"]["prompt_tokens"] == 20  # two model calls summed
    # the explain call saw the rows and the HDB notes, not outside knowledge
    explain_user = rs.chat.calls[1][-1]["content"]
    assert "3400" in explain_user and "Sources:" in explain_user


def test_retry_shows_the_error_to_the_model():
    bad = "```sql\nSELECT median FROM median_rent_by_town_flat_type\n```"
    rs.chat = FakeChat([bad, GOOD_SQL, ANSWER])
    r = rs.sql_answer("median rent 4-room Tampines")
    assert r["status"] == "answered" and len(rs.chat.calls) == 3
    retry_msgs = rs.chat.calls[1]
    assert "no such column" in retry_msgs[-1]["content"].lower() and "SELECT median" in retry_msgs[-2]["content"]


def test_two_failures_decline_cleanly():
    bad = "```sql\nSELECT nope FROM median_rent_by_town_flat_type\n```"
    rs.chat = FakeChat([bad, bad])
    r = rs.sql_answer("anything")
    assert r["status"] == "not_covered" and r["rows"] == [] and r["problems"] and r["sql"]


def test_model_can_decline_with_cannot():
    rs.chat = FakeChat(["CANNOT: private condo rents are not in the data"])
    r = rs.sql_answer("rent for a condo in Orchard")
    assert r["status"] == "not_covered" and "private condo" in r["answer"] and len(rs.chat.calls) == 1


def test_invalid_citation_is_flagged():
    rs.chat = FakeChat([GOOD_SQL, "STATUS: answered\n\n$3,400 [4]"])
    r = rs.sql_answer("q")
    assert any("do not exist" in p for p in r["problems"])


def test_router():
    for reply, want in [('{"route": "sql", "reason": "needs figures"}', "sql"),
                        ('Sure! {"route":"rag","reason":"rules"}', "rag"),
                        ("no idea", "rag"), ('{"route": "banana"}', "rag")]:
        rs.chat = FakeChat([reply])
        assert rs.route("q")[0] == want, reply


def test_ask_dispatch():
    fake_answer = types.ModuleType("answer")
    fake_answer.DEFAULT_K = 6
    fake_answer.answer = lambda q, k=6, alpha=0.7, audience=None: {"status": "answered", "answer": "rules", "usage": {"model": "m", "prompt_tokens": 1, "completion_tokens": 1}}
    fake_answer.render = lambda r: ""
    fake_search = types.ModuleType("search")
    fake_search.DEFAULT_ALPHA = 0.7
    sys.modules["answer"], sys.modules["search"] = fake_answer, fake_search
    import ask as ask_mod
    rs.chat = FakeChat(['{"route":"rag","reason":"a rule"}'])
    r = ask_mod.ask("Can a PR rent out a flat?")
    assert r["route"] == "rag" and r["answer"] == "rules" and r["route_reason"] == "a rule"
    rs.chat = FakeChat([GOOD_SQL, ANSWER])
    r = ask_mod.ask("median rent?", force_route="sql")
    assert r["route"] == "sql" and r["rows"] and r["route_reason"] == "chosen by the caller"


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    for name, fn in tests:
        fn()
        print("ok  ", name)
    print(f"\n{len(tests)} tests passed")
