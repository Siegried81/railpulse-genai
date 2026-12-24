"""
Tests for the two independent safety layers: validate_query() and the
read-only SQLite connection. Uses a tiny throwaway database, never
data/railpulse_ai.db.
"""

import sqlite3
import time

import pytest

from app import config, db
from app.guardrails import validate_query


@pytest.fixture
def tiny_db(tmp_path, monkeypatch):
    path = tmp_path / "tiny.db"
    conn = sqlite3.connect(path)
    conn.execute('CREATE TABLE liveboard_records ("Stations Name" TEXT, delay_seconds INTEGER)')
    conn.executemany(
        "INSERT INTO liveboard_records VALUES (?, ?)",
        [("Gouvy", i) for i in range(db.MAX_ROWS + 10)],
    )
    conn.commit()
    conn.close()
    monkeypatch.setattr(config, "DB_PATH", str(path))
    return path


@pytest.mark.parametrize(
    "sql",
    [
        'SELECT "Stations Name", AVG(delay_seconds) FROM liveboard_records GROUP BY 1;',
        "select count(*) from liveboard_records",
    ],
)
def test_valid_select_passes(sql):
    assert validate_query(sql) == (True, "")


@pytest.mark.parametrize(
    "sql",
    [
        "",
        "DROP TABLE liveboard_records",
        "SELECT 1; DELETE FROM liveboard_records",
        "SELECT 1 -- comment",
        'SELECT "weather" FROM liveboard_records',
        "SELECT * FROM pragma_table_info('liveboard_records')",
    ],
)
def test_unsafe_or_hallucinated_query_is_blocked(sql):
    is_safe, reason = validate_query(sql)
    assert not is_safe
    assert reason


def test_execute_query_returns_dicts_capped_at_max_rows(tiny_db):
    rows = db.execute_query('SELECT "Stations Name", delay_seconds FROM liveboard_records')
    assert len(rows) == db.MAX_ROWS
    assert rows[0] == {"Stations Name": "Gouvy", "delay_seconds": 0}


def test_execute_query_raises_on_blocked_sql(tiny_db):
    with pytest.raises(ValueError, match="guardrails"):
        db.execute_query("DELETE FROM liveboard_records")


def test_connection_is_read_only_even_without_guardrails(tiny_db):
    conn = db.get_connection()
    try:
        with pytest.raises(sqlite3.OperationalError):
            conn.execute("DELETE FROM liveboard_records")
    finally:
        conn.close()


def test_a_runaway_query_is_interrupted_within_the_budget(tiny_db, monkeypatch):
    """MAX_ROWS bounds the result, not the work: a cartesian self-join of the
    polling table runs to completion before the first row is fetched. The
    progress handler stops it at the deadline and the error says what to do."""
    monkeypatch.setattr(db, "MAX_QUERY_SECONDS", 0.05)
    monkeypatch.setattr(db, "_PROGRESS_EVERY_N_OPS", 100)
    cartesian = (
        "SELECT COUNT(*) FROM liveboard_records a, liveboard_records b, "
        "liveboard_records c, liveboard_records d"
    )
    started = time.monotonic()
    with pytest.raises(ValueError, match="budget"):
        db.execute_query(cartesian)
    assert time.monotonic() - started < 2.0, "the interrupt did not fire near the deadline"


def test_a_normal_query_is_not_affected_by_the_budget(tiny_db):
    rows = db.execute_query("SELECT COUNT(*) AS n FROM liveboard_records")
    assert rows[0]["n"] == db.MAX_ROWS + 10


@pytest.mark.parametrize(
    "sql",
    [
        # SQLite internals: schema disclosure
        "SELECT name FROM sqlite_master",
        "SELECT sql FROM sqlite_schema WHERE type = 'table'",
        "SELECT * FROM stations, sqlite_master",
        "SELECT sqlite_version()",
        # memory exhaustion in a single VM step, before the time budget can stop it
        "SELECT randomblob(900000000) FROM stations",
        "SELECT ZEROBLOB (900000000) FROM stations",
        "SELECT printf('%.*c', 1000000000, 'x') FROM stations",
        "SELECT load_extension('/tmp/evil.so')",
        # tables outside the allow-list
        "SELECT * FROM weather",
        "SELECT * FROM liveboard_records lr JOIN users u ON lr.vehicle_id = u.id",
        "SELECT * FROM json_each('[1,2]')",
        # a table-valued function wrapped in parentheses used to skip the
        # allow-list, whose regex needs a bare name after FROM/JOIN
        "SELECT * FROM (json_each('[1,2]'))",
        "SELECT value FROM ( generate_series(1, 5) )",
        "SELECT * FROM liveboard_records JOIN (json_each('[1]')) ON 1",
        "SELECT * FROM (liveboard_records)",
    ],
)
def test_internals_dangerous_functions_and_unknown_tables_are_blocked(sql):
    is_safe, reason = validate_query(sql)
    assert not is_safe
    assert reason


@pytest.mark.parametrize(
    "sql",
    [
        (
            "SELECT r.train_category, AVG(lr.delay_seconds) FROM liveboard_records lr "
            "JOIN vehicles v ON lr.vehicle_id = v.vehicle_id "
            "JOIN trips t ON lr.vehicle_id = t.trip_id "
            "JOIN routes r ON t.route_id = r.route_id GROUP BY r.train_category"
        ),
        "SELECT COUNT(*) FROM (SELECT station_id FROM liveboard_records GROUP BY station_id)",
        "SELECT COUNT(*) FROM ( select station_id FROM liveboard_records )",
        "SELECT name FROM Stations",
    ],
)
def test_joins_and_subqueries_on_known_tables_pass(sql):
    assert validate_query(sql) == (True, "")


@pytest.fixture
def two_table_db(tmp_path, monkeypatch):
    path = tmp_path / "two.db"
    conn = sqlite3.connect(path)
    conn.execute('CREATE TABLE liveboard_records (vehicle_id TEXT, delay_seconds INTEGER)')
    conn.execute('CREATE TABLE trips (trip_id TEXT, route_id TEXT)')
    conn.execute('CREATE TABLE routes (route_id TEXT, train_category TEXT)')
    conn.executemany("INSERT INTO liveboard_records VALUES (?, ?)", [("T1", 60), ("T2", 600)])
    conn.executemany("INSERT INTO trips VALUES (?, ?)", [("T1", "R1"), ("T2", "R2")])
    conn.executemany("INSERT INTO routes VALUES (?, ?)", [("R1", "IC"), ("R2", "S")])
    conn.commit()
    conn.close()
    monkeypatch.setattr(config, "DB_PATH", str(path))
    return path


def test_quoted_column_of_a_table_not_in_the_query_is_blocked(two_table_db):
    # "train_category" is a real column, so the flat whitelist accepts it, but
    # liveboard_records has no such column: SQLite reads it as the string
    # 'train_category' and returns one group with the network-wide average.
    sql = (
        'SELECT "train_category", AVG(delay_seconds) AS avg_delay_seconds '
        'FROM liveboard_records GROUP BY "train_category"'
    )
    with pytest.raises(ValueError, match="train_category"):
        db.execute_query(sql)


def test_quoted_column_of_a_joined_table_passes(two_table_db):
    sql = (
        'SELECT r."train_category", AVG(lr.delay_seconds) AS avg_delay_seconds '
        "FROM liveboard_records lr JOIN trips t ON lr.vehicle_id = t.trip_id "
        'JOIN routes r ON t.route_id = r.route_id GROUP BY r."train_category" ORDER BY 1'
    )
    rows = db.execute_query(sql)
    assert [r["train_category"] for r in rows] == ["IC", "S"]


def _few_shot_sql() -> list[str]:
    import re
    from app.prompts import TEXT_TO_SQL_SYSTEM_PROMPT

    return [m.strip() for m in re.findall(r"^SQL: (SELECT .*)$", TEXT_TO_SQL_SYSTEM_PROMPT, re.MULTILINE)]


def test_every_few_shot_query_passes_the_guardrails():
    # A few-shot the guardrails reject teaches the model a query that can never run.
    queries = _few_shot_sql()
    assert len(queries) >= 10
    for sql in queries:
        assert validate_query(sql) == (True, ""), sql


def test_few_shot_never_inner_joins_trips():
    # 13,453 of the 99,014 stop events have a vehicle_id with no trip_id: a
    # plain JOIN dropped them from every train-category figure without a word.
    for sql in _few_shot_sql():
        if "trips" in sql:
            assert "LEFT JOIN trips" in sql, sql
            assert " JOIN trips" not in sql.replace("LEFT JOIN trips", ""), sql


def test_a_stray_bind_parameter_is_a_value_error(tiny_db):
    # sqlite3 raises ProgrammingError here, which is not an OperationalError.
    with pytest.raises(ValueError, match="Query execution failed"):
        db.execute_query("SELECT COUNT(*) FROM liveboard_records WHERE delay_seconds = :delay")


def test_a_query_cannot_build_a_huge_value(tiny_db, monkeypatch):
    monkeypatch.setattr(db, "MAX_VALUE_BYTES", 10_000)
    with pytest.raises(ValueError, match="too big"):
        db.execute_query(
            'SELECT group_concat(a."Stations Name") FROM liveboard_records a JOIN liveboard_records b'
        )


def test_a_result_cannot_add_up_to_too_much_text(tiny_db, monkeypatch):
    # Each value is small enough on its own; the rows together are not.
    query = 'SELECT "Stations Name" FROM liveboard_records'
    rows = db.execute_query(query)
    total = sum(len(row["Stations Name"]) for row in rows)
    monkeypatch.setattr(db, "MAX_RESULT_CHARS", total)
    assert db.execute_query(query) == rows
    monkeypatch.setattr(db, "MAX_RESULT_CHARS", total - 1)
    with pytest.raises(ValueError, match="too much text"):
        db.execute_query(query)
