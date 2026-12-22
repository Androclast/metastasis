"""Tests for metastasis.migrations."""

import codecs
import hashlib
import logging
import shutil
import sqlite3
import sys
import threading
from collections.abc import Iterator
from contextlib import closing
from pathlib import Path
from unittest import mock

import pytest

from metastasis.migrations import (
    Migration, MigrationError, MigrationLocked, apply, discover, lint_expand_only, pending,
    split_statements)

BASELINE = "-- BACKUP = False\nCREATE TABLE IF NOT EXISTS orders (id INTEGER PRIMARY KEY);\n"
ADD_NOTES = "ALTER TABLE orders ADD COLUMN notes TEXT;\n"
INSERT = "def up(conn, ctx):\n    conn.execute('INSERT INTO orders (id) VALUES (1)')\n"


def write(folder: Path, files: dict[str, str]) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    for name, text in files.items():
        (folder / name).write_text(text, encoding="utf-8")
    return folder


def load(folder: Path) -> list[Migration]:
    return discover(extra={"k": folder})


def py(*lines: str) -> str:
    """A migration that inserts an order, then runs ``lines``."""
    return INSERT + "".join(f"    {line}\n" for line in lines)


def tables(db: Path) -> set[str]:
    with closing(sqlite3.connect(db)) as conn:
        return {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}


def columns(db: Path) -> list[str]:
    with closing(sqlite3.connect(db)) as conn:
        return [r[1] for r in conn.execute("PRAGMA table_info(orders)")]


def orders(db: Path) -> list[tuple[int]]:
    with closing(sqlite3.connect(db)) as conn:
        return conn.execute("SELECT id FROM orders").fetchall()


def recorded(db: Path) -> list[tuple[str, int, str]]:
    with closing(sqlite3.connect(db)) as conn:
        return [(r[0], r[1], r[2]) for r in conn.execute(
            "SELECT module, version, name FROM schema_migrations ORDER BY module, version")]


def versions(db: Path) -> list[int]:
    return [r[1] for r in recorded(db)]


def lint(*paths: Path) -> list[str]:
    """Each problem as ``file:line: message``, sorted, with the file's name only."""
    out: list[str] = []
    for problem in lint_expand_only(paths):
        path, _, line = (problem.location or "").rpartition(":")
        out.append(f"{Path(path).name}:{line}: {problem.message}")
    return sorted(out)


def assert_lint(got: list[str], *expected: str) -> None:
    assert len(got) == len(expected), got
    assert all(g.startswith(e) for g, e in zip(got, sorted(expected))), got


# -- discovery ---------------------------------------------------------------------

@pytest.fixture
def shop(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    root = tmp_path / "pkgs"
    pkg = root / "mst_shop"
    write(pkg, {"__init__.py": ""})
    write(pkg / "orders", {"__init__.py": ""})
    write(pkg / "orders" / "migrations", {
        "001_baseline.sql": BASELINE, "002_notes.sql": ADD_NOTES})
    write(pkg / "shipping", {"__init__.py": ""})
    write(pkg / "shipping" / "migrations", {
        "001_baseline.sql": "-- BACKUP = False\nCREATE TABLE IF NOT EXISTS waybills (n TEXT);",
        "002_index.py": (
            "def up(conn, ctx):\n"
            "    ctx.execute('CREATE INDEX IF NOT EXISTS waybill_n ON waybills (n)')\n")})
    write(pkg / "no_migrations", {"__init__.py": ""})
    monkeypatch.syspath_prepend(str(root))
    yield
    sys.modules.pop("mst_shop", None)


@pytest.mark.usefixtures("shop")
def test_discover_package() -> None:
    assert [(m.module, m.version, m.name, m.backup) for m in discover("mst_shop")] == [
        ("mst_shop.orders", 1, "baseline", False),
        ("mst_shop.orders", 2, "notes", True),
        ("mst_shop.shipping", 1, "baseline", False),
        ("mst_shop.shipping", 2, "index", True),
    ]


def test_py_migration_backup_false(tmp_path: Path) -> None:
    folder = write(tmp_path / "m", {
        "001_base.py": "BACKUP = False\ndef up(conn, ctx):\n    pass\n"})
    assert load(folder)[0].backup is False


def test_sql_with_bom_reads_backup_line(tmp_path: Path) -> None:
    folder = tmp_path / "m"
    folder.mkdir()
    (folder / "001_base.sql").write_bytes(codecs.BOM_UTF8 + BASELINE.encode())
    (migration,) = load(folder)
    assert migration.backup is False
    db = tmp_path / "app.db"
    assert apply(db, [migration]) == [migration]
    assert "orders" in tables(db)


@pytest.mark.parametrize("files, message", [
    ({"001_a.sql": "", "003_c.sql": ""}, "missing [2]"),
    ({"002_b.sql": ""}, "missing [1]"),
    ({"001_a.sql": "", "001_b.sql": ""}, "duplicate versions [1]"),
    ({"1_a.sql": ""}, "is not named NNN_name"),
    ({"001_Bad-Name.sql": ""}, "is not named NNN_name"),
    ({"001_a.py": "x = 1\n"}, "defines no up"),
])
def test_discover_refuses_bad_set(tmp_path: Path, files: dict[str, str], message: str) -> None:
    folder = write(tmp_path / "m", files)
    with pytest.raises(MigrationError, match=message.replace("[", r"\[").replace("]", r"\]")):
        load(folder)


def test_discover_ignores_other_files(tmp_path: Path) -> None:
    folder = write(tmp_path / "m", {
        "001_a.sql": BASELINE, "__init__.py": "", "README.md": "notes"})
    assert len(load(folder)) == 1


@pytest.mark.parametrize("source, cause", [
    ("import mst_no_such_module\ndef up(conn, ctx):\n    pass\n", ModuleNotFoundError),
    ("def up(conn, ctx)\n    pass\n", SyntaxError),
    ("raise RuntimeError('top level')\n", RuntimeError),
    ("from . import helpers\ndef up(conn, ctx):\n    pass\n", ImportError),  # no relative imports
])
def test_py_migration_import_error(
        tmp_path: Path, source: str, cause: type[BaseException]) -> None:
    folder = write(tmp_path / "m", {"__init__.py": "", "helpers.py": "X = 1\n",
                                    "001_base.sql": BASELINE, "002_bad.py": source})
    with pytest.raises(MigrationError,
                       match=rf"k: importing .*002_bad\.py failed: {cause.__name__}") as raised:
        load(folder)
    assert type(raised.value.__cause__) is cause
    assert (raised.value.module, raised.value.version, raised.value.name) == ("k", 2, "bad")


@pytest.mark.parametrize("together", [True, False])
def test_keys_run_in_the_order_given(tmp_path: Path, together: bool) -> None:
    core = write(tmp_path / "core", {"001_base.sql": BASELINE})
    printing = write(tmp_path / "printing", {
        "001_base.sql": "CREATE TABLE print_jobs (order_id REFERENCES orders (id));\n"
                        "INSERT INTO print_jobs SELECT id FROM orders;"})
    if together:
        found = discover(extra={"core": core, "addons.printing": printing})
    else:
        found = discover(extra={"core": core}) + discover(extra={"addons.printing": printing})
    assert [m.module for m in found] == ["core", "addons.printing"]
    # The add-on's baseline reads core's table, so this order is required.
    assert [m.module for m in apply(tmp_path / "app.db", found)] == ["core", "addons.printing"]


# -- applying ----------------------------------------------------------------------

def test_apply_records_and_runs_once(tmp_path: Path) -> None:
    folder = write(tmp_path / "m", {"001_base.sql": BASELINE, "002_notes.sql": ADD_NOTES})
    db = tmp_path / "app.db"
    migrations = discover(extra={"shop.orders": folder})
    assert [m.version for m in apply(db, migrations)] == [1, 2]
    assert recorded(db) == [("shop.orders", 1, "base"), ("shop.orders", 2, "notes")]
    assert apply(db, migrations) == []


def test_each_key_has_its_own_sequence(tmp_path: Path) -> None:
    a = write(tmp_path / "a", {"001_base.sql": "CREATE TABLE a (x);"})
    b = write(tmp_path / "b", {"001_base.sql": "CREATE TABLE b (x);",
                               "002_more.sql": "CREATE TABLE b2 (x);"})
    db = tmp_path / "app.db"
    apply(db, discover(extra={"core": a, "addons.printing": b}))
    assert recorded(db) == [("addons.printing", 1, "base"), ("addons.printing", 2, "more"),
                            ("core", 1, "base")]


@pytest.mark.parametrize("file, source, match", [
    ("002_broken.sql", "CREATE TABLE half (x);\nINSERT INTO nowhere VALUES (1);\n",
     "002_broken failed"),
    ("002_broken.py", "def up(conn, ctx):\n"
                      "    ctx.execute('CREATE TABLE half (x)')\n"
                      "    raise RuntimeError('data check failed')\n",
     "RuntimeError: data check failed"),
    ("002_broken.py", "def up(conn, ctx):\n"
                      "    conn.execute('SAVEPOINT s')\n"
                      "    conn.execute('ALTER TABLE orders ADD COLUMN a TEXT')\n"
                      "    conn.execute('RELEASE s')\n"
                      "    raise RuntimeError('later check failed')\n",
     "later check failed"),
])
def test_failed_migration_rolls_back(tmp_path: Path, file: str, source: str, match: str) -> None:
    folder = write(tmp_path / "m", {"001_base.sql": BASELINE, file: source})
    db = tmp_path / "app.db"
    with pytest.raises(MigrationError, match=match) as raised:
        apply(db, load(folder))
    assert tables(db) == {"orders", "schema_migrations"} and columns(db) == ["id"]
    assert recorded(db) == [("k", 1, "base")]
    error = raised.value
    assert (error.module, error.version, error.name) == ("k", 2, "broken")
    assert [str(m) for m in error.applied] == ["k 001_base"]


def test_existing_database_adopted_by_baseline(tmp_path: Path) -> None:
    db = tmp_path / "app.db"
    with closing(sqlite3.connect(db)) as conn:
        conn.execute("CREATE TABLE orders (id INTEGER PRIMARY KEY)")
        conn.execute("INSERT INTO orders (id) VALUES (7)")
        conn.commit()
    folder = write(tmp_path / "m", {"001_base.sql": BASELINE, "002_notes.sql": ADD_NOTES})
    apply(db, load(folder))
    with closing(sqlite3.connect(db)) as conn:
        assert conn.execute("SELECT id, notes FROM orders").fetchall() == [(7, None)]
    assert versions(db) == [1, 2]


def test_newer_database_is_logged(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    db = tmp_path / "app.db"
    apply(db, load(write(tmp_path / "new", {"001_base.sql": BASELINE,
                                            "002_notes.sql": ADD_NOTES})))
    older = write(tmp_path / "old", {"001_base.sql": BASELINE})
    with caplog.at_level(logging.WARNING, logger="metastasis.migrations"):
        assert apply(db, load(older)) == []
    assert "at version 2, newer than the code's 1" in caplog.text


def test_backup_runs_once_before_first_migration_wanting_it(tmp_path: Path) -> None:
    folder = write(tmp_path / "m", {
        "001_base.sql": BASELINE, "002_a.sql": ADD_NOTES,
        "003_b.sql": "ALTER TABLE orders ADD COLUMN c TEXT;"})
    db = tmp_path / "app.db"
    migrations = load(folder)
    calls: list[set[str]] = []
    apply(db, migrations[:1], backup=lambda: calls.append(tables(db)))
    assert calls == []  # the baseline has BACKUP = False
    apply(db, migrations, backup=lambda: calls.append(tables(db)))
    assert len(calls) == 1 and "orders" in calls[0]
    apply(db, migrations, backup=lambda: calls.append(tables(db)))
    assert len(calls) == 1


def test_failing_backup_propagates(tmp_path: Path) -> None:
    folder = write(tmp_path / "m", {"001_base.sql": BASELINE, "002_notes.sql": ADD_NOTES})
    db = tmp_path / "app.db"

    def backup() -> None:
        raise OSError("disk full")

    with pytest.raises(OSError, match="disk full"):
        apply(db, load(folder), backup=backup)
    assert versions(db) == [1]


def test_apply_connects_through_sqlite3_connect(tmp_path: Path) -> None:
    folder = write(tmp_path / "m", {"001_base.sql": BASELINE})
    with mock.patch.object(sqlite3, "connect", side_effect=sqlite3.connect) as spy:
        apply(tmp_path / "app.db", load(folder))
    assert spy.called


def test_four_threads_on_one_fresh_database(tmp_path: Path) -> None:
    folder = write(tmp_path / "m", {
        "001_base.sql": BASELINE,
        "002_notes.sql": ADD_NOTES,
        "003_more.sql": "CREATE TABLE more (x);\nCREATE INDEX more_x ON more (x);\n"})
    migrations = load(folder)
    db = tmp_path / "app.db"
    gate = threading.Barrier(4)
    errors: list[BaseException] = []
    applied: list[int] = []

    def run() -> None:
        try:
            gate.wait()
            applied.extend(m.version for m in apply(db, migrations))
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=run) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert errors == []
    assert sorted(applied) == [1, 2, 3]
    assert recorded(db) == [("k", 1, "base"), ("k", 2, "notes"), ("k", 3, "more")]


@pytest.mark.parametrize("fresh, match, migration, retried", [
    (True, "database is locked", (None, None, None), [1]),
    (False, "k 002_notes: the database is locked", ("k", 2, "notes"), [2]),
])
def test_locked_database(tmp_path: Path, fresh: bool, match: str,
                         migration: tuple[str | None, int | None, str | None],
                         retried: list[int]) -> None:
    folder = write(tmp_path / "m", {"001_base.sql": BASELINE})
    db = tmp_path / "app.db"
    if not fresh:
        apply(db, load(folder))
        write(folder, {"002_notes.sql": ADD_NOTES})
    holder = sqlite3.connect(db, isolation_level=None)
    try:
        holder.execute("BEGIN IMMEDIATE")
        with pytest.raises(MigrationLocked, match=match) as raised:
            apply(db, load(folder), timeout=0.1)
    finally:
        holder.execute("ROLLBACK")
        holder.close()
    error = raised.value
    assert isinstance(error, MigrationError)
    assert (error.module, error.version, error.name) == migration and error.applied == []
    assert [m.version for m in apply(db, load(folder))] == retried


def test_lock_within_own_connection_is_not_contention(tmp_path: Path) -> None:
    folder = write(tmp_path / "m", {
        "001_base.sql": BASELINE,
        "002_drop.py": ("def up(conn, ctx):\n"
                        "    conn.executemany('INSERT INTO orders (id) VALUES (?)', [(1,), (2,)])\n"
                        "    cur = conn.execute('SELECT * FROM orders')\n"
                        "    cur.fetchone()\n"
                        "    conn.execute('DROP TABLE orders')  # SQLITE_LOCKED: cur reads it\n")})
    with pytest.raises(MigrationError, match="002_drop failed: OperationalError") as raised:
        apply(tmp_path / "app.db", load(folder))
    assert not isinstance(raised.value, MigrationLocked)


# -- the transaction guard ---------------------------------------------------------

ENDS = "runs in its own transaction; remove"
IGNORED = "is ignored by SQLite inside a transaction"
PER_CONNECTION = "is per-connection, and lost when the migration's connection closes"

REFUSED = [
    ("002_p.sql", "INSERT INTO orders (id) VALUES (1);\nBEGIN;\nCREATE TABLE t (x);\nCOMMIT;\n",
     "remove BEGIN"),
    *(("002_p.py", py(line), match) for line, match in [
        ("conn.commit()", "does not commit"),
        ("conn.rollback()", "do not roll back"),
        ("conn.executescript('ALTER TABLE orders ADD COLUMN a TEXT;')", "executescript"),
        ("conn.cursor().executescript('SELECT 1;')", "executescript"),
        ("conn.execute('COMMIT')", ENDS),
        ("ctx.execute('ROLLBACK')", ENDS),
        ("conn.cursor().execute('COMMIT')", ENDS),
        ("conn.cursor().executemany('ROLLBACK', [()])", ENDS),
        ("conn.execute('SELECT 1').execute('commit')", ENDS),
        ("conn.execute('ROLLBACK TRANSACTION')", ENDS),
        ("conn.execute('end transaction')", ENDS),
        *((f"conn.execute({statement!r})", ENDS) for statement in [
            ";COMMIT", " ;  COMMIT", "\n;\t;rollback", "/* x */ -- y\n ; END",
            "\ufeffCOMMIT", "\vCOMMIT", "  \f\vCOMMIT",
            "-- x /*\nCOMMIT\n-- */",  # a /* inside a line comment opens no block comment
        ]),
        *((f"conn.execute({statement!r})", f"PRAGMA [a-z_]+ {why}") for statement, why in [
            ("PRAGMA foreign_keys = ON", IGNORED),
            ("pragma Foreign_Keys=off", IGNORED),
            ("PRAGMA main.journal_mode = WAL", IGNORED),
            ("/* setup */ PRAGMA journal_mode=DELETE", IGNORED),
            ("; PRAGMA foreign_keys=ON", IGNORED),
            ("PRAGMA  synchronous ( NORMAL )", PER_CONNECTION),
        ]),
        *((f"conn.{name} = {value!r}", f"setting {name} can commit")
          for name, value in [("isolation_level", None), ("isolation_level", ""),
                              ("autocommit", True)]),
    ]),
]


@pytest.mark.parametrize("file, source, match", REFUSED)
def test_guard_refuses(tmp_path: Path, file: str, source: str, match: str) -> None:
    folder = write(tmp_path / "m", {"001_base.sql": BASELINE, file: source})
    db = tmp_path / "app.db"
    with pytest.raises(MigrationError, match=match):
        apply(db, load(folder))
    assert orders(db) == [] and versions(db) == [1]


@pytest.mark.parametrize("lines, match", [
    ([], "NOT recorded"),
    (["raw.execute('BEGIN')",
      "conn.execute('ALTER TABLE orders ADD COLUMN b TEXT')",
      "raw.execute('COMMIT')",
      "raise RuntimeError('boom')"],
     "RuntimeError: boom; and its transaction was no longer open: .* NOT recorded; "
     "check the schema"),
])
def test_transaction_ended_behind_the_guard(
        tmp_path: Path, lines: list[str], match: str) -> None:
    source = py("raw = conn.cursor().connection", "raw.execute('COMMIT')", *lines)
    folder = write(tmp_path / "m", {"001_base.sql": BASELINE, "002_sneaky.py": source})
    db = tmp_path / "app.db"
    with pytest.raises(MigrationError, match=match):
        apply(db, load(folder))
    assert versions(db) == [1]


def test_sqlite_rollback_names_both_causes(tmp_path: Path) -> None:
    folder = write(tmp_path / "m", {
        "001_base.sql": "CREATE TABLE t (x UNIQUE);\nINSERT INTO t VALUES (1);\n",
        "002_dup.sql": "CREATE TABLE n (a);\nINSERT OR ROLLBACK INTO t VALUES (1);\n"})
    db = tmp_path / "app.db"
    with pytest.raises(MigrationError, match="IntegrityError") as raised:
        apply(db, load(folder))
    message = str(raised.value)
    assert "SQLite rolled the migration back itself" in message
    assert "a statement ended it behind the guard" in message
    assert "n" not in tables(db) and versions(db) == [1]


def test_guarded_connection_and_cursor_work_normally(tmp_path: Path) -> None:
    folder = write(tmp_path / "m", {
        "001_base.sql": BASELINE,
        "002_rows.py": (
            "import sqlite3\n"
            "def up(conn, ctx):\n"
            "    assert conn.execute('PRAGMA foreign_keys').fetchone() is not None\n"
            "    assert [row for row in conn.execute('PRAGMA journal_mode')]\n"
            "    conn.executemany('INSERT INTO orders (id) VALUES (?)', [(1,), (2,)])\n"
            "    cur = conn.execute('SELECT id FROM orders ORDER BY id')\n"
            "    assert next(cur) == (1,) and next(cur) == (2,)\n"
            "    assert next(cur, None) is None\n"
            "    cur = conn.cursor()\n"
            "    cur.row_factory = sqlite3.Row\n"
            "    assert cur.execute('SELECT id FROM orders').fetchone()['id'] == 1\n"
            "    conn.row_factory = sqlite3.Row\n"
            "    assert conn.execute('SELECT id FROM orders').fetchone()['id'] == 1\n"
            "    conn.row_factory = lambda cursor, row: {'id': row[0]}\n"),
        "003_after.sql": "INSERT INTO orders (id) VALUES (3);"})
    # 003's bookkeeping reads rows by index, so 002's row_factory must be reset.
    assert [m.version for m in apply(tmp_path / "app.db", load(folder))] == [1, 2, 3]


def test_savepoints_nest(tmp_path: Path) -> None:
    folder = write(tmp_path / "m", {
        "001_base.sql": BASELINE,
        "002_sp.py": ("def up(conn, ctx):\n"
                      "    conn.execute('SAVEPOINT first')\n"
                      "    conn.execute('ALTER TABLE orders ADD COLUMN a TEXT')\n"
                      "    conn.execute('RELEASE first')\n"
                      "    cur = conn.cursor()\n"
                      "    cur.execute('SAVEPOINT second')\n"
                      "    cur.execute('ALTER TABLE orders ADD COLUMN b TEXT')\n"
                      "    cur.execute('ROLLBACK TO second')\n"
                      "    conn.execute('release savepoint second')\n"),
        "003_sql.sql": ("SAVEPOINT s;\nALTER TABLE orders ADD COLUMN c TEXT;\n"
                        "ROLLBACK TRANSACTION TO SAVEPOINT s;\nRELEASE s;\n")})
    db = tmp_path / "app.db"
    assert [m.version for m in apply(db, load(folder))] == [1, 2, 3]
    assert columns(db) == ["id", "a"]


# -- pending -----------------------------------------------------------------------

def test_pending_reads_only(tmp_path: Path) -> None:
    folder = write(tmp_path / "m", {"001_base.sql": BASELINE, "002_notes.sql": ADD_NOTES})
    migrations = load(folder)
    db = tmp_path / "app.db"
    apply(db, migrations[:1])
    copy = tmp_path / "copy.db"
    shutil.copyfile(db, copy)
    with closing(sqlite3.connect(copy)) as conn:
        assert [m.version for m in pending(conn, migrations)] == [2]
    assert versions(db) == [1]
    with closing(sqlite3.connect(tmp_path / "empty.db")) as conn:
        assert [m.version for m in pending(conn, migrations)] == [1, 2]
    assert "schema_migrations" not in tables(tmp_path / "empty.db")


# -- what the database recorded ----------------------------------------------------

def test_different_migration_under_recorded_number(tmp_path: Path) -> None:
    db = tmp_path / "app.db"
    apply(db, load(write(tmp_path / "master", {
        "001_base.sql": BASELINE, "002_add_foo.sql": "ALTER TABLE orders ADD foo TEXT;"})))
    branch = write(tmp_path / "branch", {"001_base.sql": BASELINE,
                                         "002_add_bar.sql": "ALTER TABLE orders ADD bar TEXT;",
                                         "003_more.sql": "CREATE TABLE more (x);"})
    with pytest.raises(MigrationError, match="two different migrations under one number") as raised:
        apply(db, load(branch))
    assert "k 002_add_foo" in str(raised.value) and "k 002_add_bar" in str(raised.value)
    error = raised.value
    assert (error.module, error.version, error.name, error.applied) == ("k", 2, "add_bar", [])
    assert "more" not in tables(db)
    with closing(sqlite3.connect(db)) as conn, pytest.raises(MigrationError, match="add_foo"):
        pending(conn, load(branch))


def test_checksum_ignores_crlf_and_bom(tmp_path: Path) -> None:
    folder = write(tmp_path / "m", {"001_base.sql": BASELINE})
    expected = hashlib.sha256(BASELINE.encode()).hexdigest()
    db = tmp_path / "app.db"
    (migration,) = load(folder)
    apply(db, [migration])
    with closing(sqlite3.connect(db)) as conn:
        assert conn.execute("SELECT checksum FROM schema_migrations").fetchone() == (expected,)
    crlf = BASELINE.replace("\n", "\r\n").encode()
    (folder / "001_base.sql").write_bytes(crlf)
    assert migration.checksum == expected
    (folder / "001_base.sql").write_bytes(codecs.BOM_UTF8 + crlf)
    assert migration.checksum == expected


def test_edited_migration_is_logged_not_rerun(
        tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    folder = write(tmp_path / "m", {"001_base.sql": BASELINE, "002_notes.sql": ADD_NOTES})
    db = tmp_path / "app.db"
    apply(db, load(folder))
    write(folder, {"002_notes.sql": ADD_NOTES + "ALTER TABLE orders ADD COLUMN extra TEXT;\n"})
    with caplog.at_level(logging.WARNING, logger="metastasis.migrations"):
        assert apply(db, load(folder)) == []
    assert "k 002_notes was edited after it was applied" in caplog.text
    assert columns(db) == ["id", "notes"]
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="metastasis.migrations"), \
            closing(sqlite3.connect(db)) as conn:
        assert pending(conn, load(folder)) == []
    assert "k 002_notes was edited" in caplog.text


def test_crlf_checkout_is_not_an_edit(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    folder = write(tmp_path / "m", {"001_base.sql": BASELINE})
    db = tmp_path / "app.db"
    apply(db, load(folder))
    (folder / "001_base.sql").write_bytes(BASELINE.replace("\n", "\r\n").encode())
    with caplog.at_level(logging.WARNING, logger="metastasis.migrations"):
        apply(db, load(folder))
    assert "edited" not in caplog.text


def test_table_without_checksum_column(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    db = tmp_path / "app.db"
    with closing(sqlite3.connect(db)) as conn:
        conn.execute(BASELINE.split("\n")[1])
        conn.execute("CREATE TABLE schema_migrations (module TEXT NOT NULL, "
                     "version INTEGER NOT NULL, name TEXT NOT NULL, applied_at TEXT NOT NULL, "
                     "PRIMARY KEY (module, version))")
        conn.execute("INSERT INTO schema_migrations VALUES ('k', 1, 'base', '2026-01-01')")
        conn.commit()
    folder = write(tmp_path / "m", {"001_base.sql": BASELINE + "-- since edited\n",
                                    "002_notes.sql": ADD_NOTES})
    with closing(sqlite3.connect(db)) as conn:  # pending() reads the old table as it is
        assert [m.version for m in pending(conn, load(folder))] == [2]
    with caplog.at_level(logging.WARNING, logger="metastasis.migrations"):
        assert [m.version for m in apply(db, load(folder))] == [2]
        apply(db, load(folder))
    assert "edited" not in caplog.text  # a NULL checksum is never compared
    with closing(sqlite3.connect(db)) as conn:
        rows = conn.execute(
            "SELECT version, checksum IS NULL FROM schema_migrations ORDER BY version").fetchall()
    assert rows == [(1, 1), (2, 0)]


# -- splitting ---------------------------------------------------------------------

def test_split_where_sqlite_says() -> None:
    statements = split_statements(
        "CREATE TABLE a (x TEXT DEFAULT 'a;b'); -- note; here\n"
        "CREATE TRIGGER t AFTER INSERT ON a BEGIN UPDATE a SET x = 'y'; END;\n"
        "/* a block; comment */ CREATE TABLE b (y);\n"
        "INSERT INTO t VALUES ('-- not a comment; /* nor this');\nCOMMIT;")
    assert len(statements) == 5
    assert "'a;b'" in statements[0] and "END;" in statements[1]
    assert "'-- not a comment; /* nor this'" in statements[3]


@pytest.mark.parametrize("sql, count", [
    ("CREATE TABLE a (x);\nCREATE TABLE b (y)\n", 2),
    ("SELECT 1 -- trailing", 1),
    ("CREATE TABLE a (x);\nCREATE TABLE b (y) -- the last one, no newline", 2),
])
def test_split_unterminated_last_statement(sql: str, count: int) -> None:
    statements = split_statements(sql)
    assert len(statements) == count
    with closing(sqlite3.connect(":memory:")) as conn:
        for statement in statements:
            conn.execute(statement)


def test_split_refuses_open_string() -> None:
    with pytest.raises(MigrationError, match="unterminated") as raised:
        split_statements("CREATE TABLE a (x);\nINSERT INTO a VALUES ('open")
    error = raised.value
    assert (error.module, error.version, error.name, error.applied) == (None, None, None, [])


# -- lint --------------------------------------------------------------------------

def test_lint_flags_breaking_changes(tmp_path: Path) -> None:
    folder = write(tmp_path / "m", {
        "001_base.sql": "DROP TABLE IF EXISTS legacy;\nCREATE TABLE t (x NOT NULL);",
        "002_bad.sql": ("ALTER TABLE t RENAME TO t2;\n"
                        "-- DROP TABLE in a comment is fine\n"
                        "DROP INDEX t_x;\n"
                        "ALTER TABLE t ADD COLUMN y TEXT NOT NULL;\n"),
        "003_fine.sql": ("ALTER TABLE t ADD COLUMN z TEXT NOT NULL DEFAULT '';\n"
                         "CREATE TABLE fresh (id INTEGER NOT NULL);\n"
                         "ALTER TABLE t ADD COLUMN w TEXT;\n"),
        "004_py.py": "def up(conn, ctx):\n    ctx.execute('ALTER TABLE t DROP COLUMN z')\n",
        "005_drop.sql": "ALTER TABLE orders DROP notes;",
    })
    assert_lint(lint(folder), "002_bad.sql:1: RENAME", "002_bad.sql:3: DROP",
                "002_bad.sql:4: a NOT NULL column without a DEFAULT",
                "004_py.py:2: DROP", "005_drop.sql:1: DROP")


def test_lint_ignores_comments_strings_and_quoted_names(tmp_path: Path) -> None:
    folder = write(tmp_path / "m", {
        "002_ids.sql": ("CREATE TABLE [drop] (x);\n"
                        "CREATE TABLE `rename` (`drop table` TEXT);\n"
                        "INSERT INTO log VALUES ('--'); DROP TABLE x;\n"),
        "003_str.sql": "INSERT INTO log (msg) VALUES ('please drop table x; then rename');",
        "004_quoted.sql": 'CREATE TABLE t ("rename" TEXT);',
        "005_py.py": ("# DROP TABLE orders  <- a Python comment, not SQL\n"
                      "def up(conn, ctx):\n"
                      "    ctx.execute('INSERT INTO log VALUES (\\'drop\\')')\n"
                      "    ctx.execute(\n"
                      "        'ALTER TABLE t RENAME TO t2'\n"
                      "    )\n"),
    })
    assert lint(folder) == [
        "002_ids.sql:3: DROP is not expand-only; an older version of the code would break "
        "on the migrated database",
        "005_py.py:5: RENAME is not expand-only; an older version of the code would break "
        "on the migrated database"]


def test_lint_joins_adjacent_python_literals(tmp_path: Path) -> None:
    folder = write(tmp_path / "m", {
        "002_py.py": ("def up(conn, ctx):\n"
                      "    ctx.execute(\n"
                      "        'ALTER TABLE orders '  # a comment between the parts\n"
                      "        'ADD COLUMN y TEXT NOT NULL'\n"
                      "    )\n"
                      "    ctx.execute('CREATE TABLE a (x); '\n"
                      "                'DROP TABLE b')\n"
                      "    ctx.execute('ALTER TABLE orders ADD COLUMN z TEXT')\n"
                      "    ctx.execute('NOT NULL')  # another call, not joined\n"),
    })
    assert_lint(lint(folder), "002_py.py:3: a NOT NULL column without a DEFAULT",
                "002_py.py:7: DROP")


def test_lint_reads_python_literals_by_value(tmp_path: Path) -> None:
    folder = write(tmp_path / "m", {
        "002_py.py": ("def up(conn, ctx):\n"
                      "    n, t = 1, 'orders'\n"
                      "    ctx.execute('ALTER TABLE t \\x44ROP COLUMN x')\n"
                      "    ctx.execute('SELECT 1 -- a note\\nDROP TABLE b')\n"
                      "    ctx.execute(f'SELECT {n:DROP}')\n"
                      "    ctx.execute(f'ALTER TABLE {t} '\n"
                      "                'RENAME TO u')\n"
                      "    ctx.execute(b'DROP TABLE bytes_are_not_sql')\n"
                      "    ctx.execute('''\n"
                      "        SELECT {{1}};\n"
                      "        DROP TABLE c\n"
                      "    ''')\n"),
    })
    assert_lint(lint(folder), "002_py.py:11: DROP", "002_py.py:3: DROP",
                "002_py.py:4: DROP", "002_py.py:7: RENAME")


@pytest.mark.parametrize("literal", [
    '"""SELECT 1;\\n\\n\\nDROP TABLE a"""',  # escaped newlines in a triple-quoted string
    '"""SELECT 1; \\\nSELECT 2; \\\nDROP TABLE a"""',  # backslash-continued lines
    '"SELECT 1; \\\nDROP TABLE a"',
    'f"""SELECT {\n        n\n    }; DROP TABLE a"""',  # a field spanning lines
])
def test_lint_reports_odd_literal_at_its_start(tmp_path: Path, literal: str) -> None:
    folder = write(tmp_path / "m", {
        "002_py.py": f"def up(conn, ctx):\n    n = 1\n    conn.execute({literal})\n"})
    assert_lint(lint(folder), "002_py.py:3: DROP")


def test_lint_paths(tmp_path: Path) -> None:
    root = tmp_path / "shop"
    write(root / "orders" / "migrations", {"001_base.sql": "DROP TABLE x;",
                                           "002_bad.sql": "DROP TABLE x;"})
    write(root / "shipping" / "migrations", {"002_bad.py": "SQL = 'ALTER TABLE t RENAME TO u'\n",
                                             "notes.sql": "DROP TABLE ignored;"})
    assert_lint(lint(root), "002_bad.py:1: RENAME", "002_bad.sql:1: DROP")
    assert_lint(lint(root / "orders" / "migrations" / "002_bad.sql"), "002_bad.sql:1: DROP")
    assert lint(write(tmp_path / "base", {"001_base.sql": "DROP TABLE x;"})) == []


@pytest.mark.parametrize("path, match", [
    (None, "no paths"),
    ("no/such/dir", "no such file or folder"),
    ("empty", "no migration files"),
    ("m/notes.sql", "neither a migration file"),
])
def test_lint_refuses_paths_that_check_nothing(
        tmp_path: Path, path: str | None, match: str) -> None:
    write(tmp_path / "empty", {"README.md": "no migrations here"})
    write(tmp_path / "m", {"notes.sql": "DROP TABLE x;", "002_bad.sql": "DROP TABLE x;"})
    with pytest.raises(ValueError, match=match):
        lint_expand_only([] if path is None else [tmp_path / path])
