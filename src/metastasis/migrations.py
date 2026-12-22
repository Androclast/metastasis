"""SQLite migrations (the ``migrations`` extra, standard library only).

Numbered migrations (``001_baseline.sql``, ``002_add_notes.py``) live in
``migrations/`` folders. ``schema_migrations`` records what ran, per key
(``core``, ``shop.orders``), each key with its own version sequence.

- Each migration and its bookkeeping row run in one ``BEGIN IMMEDIATE``
  transaction, so it applies completely or not at all. Several processes
  can apply at once, since a migration already recorded is skipped.
- A ``.sql`` file runs statement by statement, never through
  ``executescript``, which commits on its own.
- A ``.py`` migration defines ``up(conn, ctx)``. It is not imported as part
  of a package, so it must use absolute imports.
- Version 1 is the baseline. A migration that needs no backup sets
  ``BACKUP = False`` (in ``.sql``, a ``-- BACKUP = False`` line).
"""

from __future__ import annotations

import ast
import codecs
import dataclasses
import datetime
import hashlib
import importlib.util
import io
import logging
import re
import sqlite3
import tokenize
import types
import warnings
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

from .errors import MetastasisError, Problem

__all__ = [
    "Migration",
    "MigrationContext",
    "MigrationError",
    "MigrationLocked",
    "MigrationConnection",
    "MigrationCursor",
    "discover",
    "apply",
    "pending",
    "lint_expand_only",
    "split_statements",
    "check_sequence",
]

_logger = logging.getLogger("metastasis.migrations")

_FILENAME = re.compile(r"^(\d{3,})_([a-z0-9_]+)\.(sql|py)$")
_NO_BACKUP = re.compile(r"^\s*--\s*BACKUP\s*=\s*False\s*$", re.M)
# SAVEPOINT, RELEASE and ROLLBACK TO are allowed since they nest in the transaction.
_TRANSACTION_CONTROL = re.compile(
    r"^(?:BEGIN|COMMIT|END|ROLLBACK(?!\s+(?:TRANSACTION\s+)?TO\b))\b", re.I)
_SESSION_PRAGMA = re.compile(
    r"^PRAGMA\s+(?:\w+\s*\.\s*)?(foreign_keys|journal_mode|synchronous)\s*[=(]", re.I)

_TABLE = "schema_migrations"
_CREATE_TABLE = f"""CREATE TABLE IF NOT EXISTS {_TABLE} (
    module TEXT NOT NULL,
    version INTEGER NOT NULL,
    name TEXT NOT NULL,
    applied_at TEXT NOT NULL,
    checksum TEXT,
    PRIMARY KEY (module, version)
)"""


class MigrationError(MetastasisError):
    """Raised for migrations the runner refuses, or for a migration that failed.

    ``module``, ``version`` and ``name`` identify the migration, if any.
    ``applied`` lists what the raising ``apply()`` call applied before failing.
    """

    def __init__(self, message: str, *, module: str | None = None,
                 version: int | None = None, name: str | None = None,
                 applied: Sequence[Migration] = ()) -> None:
        super().__init__(message)
        self.module = module
        self.version = version
        self.name = name
        self.applied: list[Migration] = list(applied)

    @classmethod
    def about(cls, migration: Migration, message: str) -> MigrationError:
        """Return an error about ``migration``."""
        return cls(message, module=migration.module, version=migration.version,
                   name=migration.name)


class MigrationLocked(MigrationError):
    """Raised when another connection held the write lock past
    ``apply(timeout=)`` (``SQLITE_BUSY``). Nothing of the migration was
    applied, and retrying is safe.

    ``SQLITE_LOCKED``, a conflict within the migration's own connection, is a
    plain ``MigrationError``. A second connection opened by the migration and
    blocked by its lock also gets ``SQLITE_BUSY`` and lands here.
    """


@dataclasses.dataclass(frozen=True)
class Migration:
    """One migration file. ``module`` is its key and ``version`` its number."""

    module: str
    version: int
    name: str
    path: Path
    backup: bool = True

    @property
    def baseline(self) -> bool:
        """Whether this is version 1 of its key."""
        return self.version == 1

    @property
    def checksum(self) -> str:
        """The file's sha256, ignoring a UTF-8 BOM and CRLF line endings."""
        data = self.path.read_bytes()
        if data.startswith(codecs.BOM_UTF8):
            data = data[len(codecs.BOM_UTF8):]
        return hashlib.sha256(data.replace(b"\r\n", b"\n")).hexdigest()

    def __str__(self) -> str:
        return f"{self.module} {self.version:03d}_{self.name}"


class MigrationConnection:
    """The connection that a ``.py`` migration's ``up(conn, ctx)`` receives.

    It refuses anything that would end the migration's transaction early:
    ``commit()``, ``rollback()``, ``executescript()``, setting
    ``isolation_level`` or ``autocommit``, and ``BEGIN``, ``COMMIT``, ``END``
    and ``ROLLBACK`` statements. ``SAVEPOINT``, ``RELEASE`` and
    ``ROLLBACK TO`` are allowed. It also refuses ``PRAGMA foreign_keys`` and
    ``journal_mode``, which SQLite ignores inside a transaction, and
    ``synchronous``, which would be lost with the connection. Other attributes
    pass through to the ``sqlite3.Connection``.
    """

    _OWN = frozenset({"_conn", "_migration"})

    def __init__(self, conn: sqlite3.Connection, migration: Migration) -> None:
        object.__setattr__(self, "_conn", conn)
        object.__setattr__(self, "_migration", migration)

    def execute(self, sql: str,
                params: Sequence[Any] | Mapping[str, Any] = ()) -> MigrationCursor:
        """Run one statement inside the migration's transaction."""
        return self.cursor().execute(sql, params)

    def executemany(self, sql: str,
                    rows: Iterable[Sequence[Any] | Mapping[str, Any]]) -> MigrationCursor:
        """Run one statement for each of ``rows``, inside the transaction."""
        return self.cursor().executemany(sql, rows)

    def executescript(self, sql: str) -> None:
        """Refused, since it commits. Use ``ctx.execute_script``."""
        raise MigrationError.about(
            self._migration,
            f"{self._migration}: executescript() commits on its own; use ctx.execute_script()")

    def commit(self) -> None:
        """Refused. The migration commits when ``up()`` returns."""
        raise MigrationError.about(
            self._migration,
            f"{self._migration}: a migration does not commit; it commits once, when up() returns")

    def rollback(self) -> None:
        """Refused. Raise an exception to undo the migration."""
        raise MigrationError.about(
            self._migration, f"{self._migration}: raise to undo a migration, do not roll back")

    def cursor(self) -> MigrationCursor:
        """Return a ``MigrationCursor``."""
        return MigrationCursor(self._conn.cursor(), self._migration)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._conn, name)

    def __setattr__(self, name: str, value: Any) -> None:
        if name in self._OWN:
            object.__setattr__(self, name, value)
        elif name in ("isolation_level", "autocommit"):
            raise MigrationError.about(
                self._migration, f"{self._migration}: setting {name} can commit the "
                "migration's transaction; a migration does not change it")
        else:
            setattr(self._conn, name, value)


class MigrationCursor:
    """A cursor with the same checks as ``MigrationConnection``."""

    _OWN = frozenset({"_cursor", "_migration"})

    def __init__(self, cursor: sqlite3.Cursor, migration: Migration) -> None:
        object.__setattr__(self, "_cursor", cursor)
        object.__setattr__(self, "_migration", migration)

    def execute(self, sql: str,
                params: Sequence[Any] | Mapping[str, Any] = ()) -> MigrationCursor:
        """Run one statement inside the migration's transaction."""
        _refuse_transaction_control(sql, self._migration)
        self._cursor.execute(sql, params)
        return self

    def executemany(self, sql: str,
                    rows: Iterable[Sequence[Any] | Mapping[str, Any]]) -> MigrationCursor:
        """Run one statement for each of ``rows``, inside the transaction."""
        _refuse_transaction_control(sql, self._migration)
        self._cursor.executemany(sql, rows)
        return self

    def executescript(self, sql: str) -> None:
        """Refused, since it commits. Use ``ctx.execute_script``."""
        raise MigrationError.about(
            self._migration,
            f"{self._migration}: executescript() commits on its own; use ctx.execute_script()")

    def __iter__(self) -> Iterator[Any]:
        return self

    def __next__(self) -> Any:
        return next(self._cursor)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._cursor, name)

    def __setattr__(self, name: str, value: Any) -> None:
        if name in self._OWN:
            object.__setattr__(self, name, value)
        else:
            setattr(self._cursor, name, value)


def _refuse_transaction_control(sql: str, migration: Migration) -> None:
    # A BOM, vertical tab or empty statement must not hide the keyword.
    statement = _strip_comments(sql).lstrip(" \t\r\n\f\v\ufeff;")
    if _TRANSACTION_CONTROL.match(statement):
        raise MigrationError.about(
            migration, f"{migration}: a migration runs in its own transaction; "
            f"remove {statement.split()[0]}")
    pragma = _SESSION_PRAGMA.match(statement)
    if pragma:
        name = pragma.group(1).lower()
        why = ("is per-connection, and lost when the migration's connection closes"
               if name == "synchronous" else
               "is ignored by SQLite inside a transaction, and a migration always runs in one")
        raise MigrationError.about(
            migration, f"{migration}: PRAGMA {name} {why}; set it on the application's "
            "connections, outside the migrations")


class MigrationContext:
    """The ``ctx`` of a ``.py`` migration's ``up(conn, ctx)``."""

    def __init__(self, conn: MigrationConnection, migration: Migration) -> None:
        self.conn = conn
        self.migration = migration

    def execute(self, sql: str,
                params: Sequence[Any] | Mapping[str, Any] = ()) -> MigrationCursor:
        """Run one statement inside the migration's transaction."""
        return self.conn.execute(sql, params)

    def execute_script(self, sql: str) -> None:
        """Run each statement of ``sql`` inside the migration's transaction."""
        for statement in split_statements(sql):
            self.conn.execute(statement)


def split_statements(sql: str) -> list[str]:
    """Split ``sql`` into statements with ``sqlite3.complete_statement``.

    The last ``;`` is optional. An unterminated statement raises
    ``MigrationError``."""
    statements: list[str] = []
    start = 0
    for index, char in enumerate(sql):
        if char == ";" and sqlite3.complete_statement(sql[start:index + 1]):
            statement = sql[start:index + 1]
            if _strip_comments(statement).strip(" \t\r\n;"):
                statements.append(statement)
            start = index + 1
    tail = sql[start:]
    if _strip_comments(tail).strip():
        # The newline ends a trailing "--" comment.
        if not sqlite3.complete_statement(tail + "\n;"):
            raise MigrationError(f"an unterminated statement: {tail.strip()[:60]!r}")
        statements.append(tail)
    return statements


def _strip_comments(sql: str) -> str:
    """Replace each comment in ``sql`` with a space, leaving quoted text alone."""
    def keep_quoted(found: re.Match[str]) -> str:
        text = found.group(0)
        return " " if text.startswith(("--", "/*")) else text

    return _IGNORED.sub(keep_quoted, sql)


# -- discovery ---------------------------------------------------------------------

def discover(package: str | types.ModuleType | None = None, *,
             extra: Mapping[str, str | Path] | None = None) -> list[Migration]:
    """Find the migrations of each ``<package>/<sub>/migrations/`` folder
    (key ``<package>.<sub>``) and each ``extra`` folder (``{key: folder}``).

    ``extra`` keys come first, in the order given, then the package's keys by
    name, each key's versions ascending. Files must be named ``NNN_name.sql``
    or ``NNN_name.py``, versions must run 1, 2, 3 without duplicates, and a
    ``.py`` migration must import and define ``up``. Otherwise
    ``MigrationError`` is raised.
    """
    folders: list[tuple[str, Path]] = []
    for key, folder in (extra or {}).items():
        if not Path(folder).is_dir():
            raise MigrationError(f"{key}: no migrations folder at {folder}", module=key)
        folders.append((key, Path(folder)))
    if package is not None:
        root = importlib.import_module(package) if isinstance(package, str) else package
        paths = getattr(root, "__path__", None)
        if paths is None:
            raise TypeError(f"discover() takes a package, not the module {root.__name__!r}")
        for base in paths:
            for sub in sorted(Path(base).iterdir()):
                if sub.is_dir() and (sub / "migrations").is_dir():
                    folders.append((f"{root.__name__}.{sub.name}", sub / "migrations"))

    found: list[Migration] = []
    for key, folder in folders:
        for path in sorted(folder.iterdir()):
            if path.suffix not in (".sql", ".py") or path.name == "__init__.py":
                continue
            match = _FILENAME.match(path.name)
            if not match:
                raise MigrationError(
                    f"{key}: {path.name} is not named NNN_name.sql or NNN_name.py", module=key)
            found.append(_load(key, int(match.group(1)), match.group(2), path))
    check_sequence(found)
    keys = [key for key, _ in folders]
    return sorted(found, key=lambda m: (keys.index(m.module), m.version))


def _load(key: str, version: int, name: str, path: Path) -> Migration:
    if path.suffix == ".sql":
        backup = not _NO_BACKUP.search(path.read_text(encoding="utf-8-sig"))
        return Migration(key, version, name, path, backup)
    module = _import(key, version, name, path)
    if not callable(getattr(module, "up", None)):
        raise MigrationError(f"{key}: {path.name} defines no up(conn, ctx)",
                             module=key, version=version, name=name)
    return Migration(key, version, name, path, bool(getattr(module, "BACKUP", True)))


def _import(key: str, version: int, name: str, path: Path) -> types.ModuleType:
    spec = importlib.util.spec_from_file_location(
        f"_metastasis_migration_{key.replace('.', '_')}_{version:03d}", path)
    if spec is None or spec.loader is None:
        raise MigrationError(f"{key}: cannot load {path}", module=key, version=version, name=name)
    module = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(module)
    except Exception as exc:
        raise MigrationError(
            f"{key}: importing {path} failed: {type(exc).__name__}: {exc}",
            module=key, version=version, name=name) from exc
    return module


def check_sequence(migrations: Iterable[Migration]) -> None:
    """Raise ``MigrationError`` for duplicate or missing versions in a key."""
    by_key: dict[str, list[Migration]] = {}
    for migration in migrations:
        by_key.setdefault(migration.module, []).append(migration)
    for key, items in by_key.items():
        versions = sorted(m.version for m in items)
        duplicates = sorted({v for v in versions if versions.count(v) > 1})
        if duplicates:
            raise MigrationError(f"{key}: duplicate versions {duplicates}", module=key)
        expected = list(range(1, len(versions) + 1))
        if versions != expected:
            missing = sorted(set(range(1, versions[-1] + 1)) - set(versions))
            raise MigrationError(f"{key}: versions must run 1, 2, 3...; missing {missing}",
                                 module=key)


# -- applying ----------------------------------------------------------------------

def _applied(conn: sqlite3.Connection) -> dict[tuple[str, int], tuple[str, str | None]]:
    """Map each recorded ``(module, version)`` to ``(name, checksum or None)``."""
    exists = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?", (_TABLE,)).fetchone()
    if not exists:
        return {}
    checksum = "checksum" if _has_checksum(conn) else "NULL"
    return {(row[0], int(row[1])): (row[2], row[3]) for row in conn.execute(
        f"SELECT module, version, name, {checksum} FROM {_TABLE}")}


def _has_checksum(conn: sqlite3.Connection) -> bool:
    return any(row[1] == "checksum" for row in conn.execute(f"PRAGMA table_info({_TABLE})"))


def _add_checksum_column(conn: sqlite3.Connection) -> None:
    """Add the ``checksum`` column to an older table."""
    if _has_checksum(conn):
        return
    conn.execute("BEGIN IMMEDIATE")
    try:
        if not _has_checksum(conn):  # another run may have added it
            conn.execute(f"ALTER TABLE {_TABLE} ADD COLUMN checksum TEXT")
        conn.execute("COMMIT")
    except BaseException:
        if conn.in_transaction:
            conn.execute("ROLLBACK")
        raise


def _diverged(migration: Migration, recorded_name: str) -> MigrationError:
    return MigrationError.about(
        migration, f"{migration.module} {migration.version:03d}: the database recorded "
        f"{migration.module} {migration.version:03d}_{recorded_name}, the code has "
        f"{migration}; two different migrations under one number (renumber the one "
        "that is not yet released)")


def _check_recorded(migrations: Sequence[Migration],
                    done: Mapping[tuple[str, int], tuple[str, str | None]],
                    log: logging.Logger) -> None:
    """Refuse renamed recorded versions and warn about edited applied files."""
    for migration in migrations:
        row = done.get((migration.module, migration.version))
        if row is None:
            continue
        name, checksum = row
        if name != migration.name:
            raise _diverged(migration, name)
        if checksum is not None and checksum != migration.checksum:
            log.warning("%s was edited after it was applied (its checksum differs from the "
                        "recorded one); it does not run again", migration)


def _ordered(migrations: Sequence[Migration]) -> list[Migration]:
    """Sort by key, in order of first appearance, then by version."""
    keys = list(dict.fromkeys(m.module for m in migrations))
    return sorted(migrations, key=lambda m: (keys.index(m.module), m.version))


def pending(conn: sqlite3.Connection, migrations: Sequence[Migration], *,
            logger: logging.Logger | None = None) -> list[Migration]:
    """Return what ``apply`` would run, in order, after the same checks, without writing."""
    check_sequence(migrations)
    done = _applied(conn)
    _check_recorded(migrations, done, logger or _logger)
    return [m for m in _ordered(migrations) if (m.module, m.version) not in done]


def apply(database: str | Path, migrations: Sequence[Migration], *,
          backup: Callable[[], None] | None = None, timeout: float = 30.0,
          logger: logging.Logger | None = None) -> list[Migration]:
    """Apply the pending migrations and return the ones this call applied.

    Keys run in the order they first appear in ``migrations``, each key's
    versions ascending. ``backup`` is called once, before the first pending
    migration with ``BACKUP`` true, and its exceptions propagate unwrapped.
    A failed migration is rolled back and raises ``MigrationError``. Earlier
    ones stay applied and are listed in its ``applied``.

    A recorded version whose name differs from the code's is refused before
    anything runs. One whose file changed since (by checksum) is logged and
    not rerun. A recorded version newer than the code's is logged, so a
    rolled-back release still starts.
    """
    log = logger or _logger
    check_sequence(migrations)
    conn = sqlite3.connect(str(database), timeout=timeout, isolation_level=None)
    applied: list[Migration] = []
    try:
        try:
            conn.execute(_CREATE_TABLE)
            _add_checksum_column(conn)
            done = _applied(conn)
            _warn_newer(conn, migrations, log)
        except sqlite3.Error as exc:
            kind = MigrationLocked if _locked(exc) else MigrationError
            raise kind(f"cannot prepare {_TABLE}: {exc}") from exc
        _check_recorded(migrations, done, log)
        backed_up = False
        for migration in _ordered(migrations):
            if (migration.module, migration.version) in done:
                continue
            if migration.backup and backup is not None and not backed_up:
                backup()
                backed_up = True
            if _apply_one(conn, migration):
                applied.append(migration)
        return applied
    except MigrationError as exc:
        exc.applied = list(applied)
        raise
    finally:
        conn.close()


def _locked(exc: BaseException) -> bool:
    """Whether ``exc`` is ``SQLITE_BUSY`` (``SQLITE_LOCKED`` does not count)."""
    if not isinstance(exc, sqlite3.OperationalError):
        return False
    code = getattr(exc, "sqlite_errorcode", None)
    if isinstance(code, int):
        return code & 0xFF == sqlite3.SQLITE_BUSY
    return str(exc) == "database is locked"  # SQLITE_BUSY's message


_ENDED = (
    "either SQLite rolled the migration back itself (INSERT OR ROLLBACK, RAISE(ROLLBACK) "
    "in a trigger, a full disk) and what ran after that was committed statement by "
    "statement, or a statement ended it behind the guard and what ran before that is "
    "committed. The migration is NOT recorded; check the schema before repairing it")


def _apply_one(conn: sqlite3.Connection, migration: Migration) -> bool:
    """Run one migration. Return False if another run already applied it."""
    try:
        conn.execute("BEGIN IMMEDIATE")
        row = conn.execute(f"SELECT name FROM {_TABLE} WHERE module = ? AND version = ?",
                           (migration.module, migration.version)).fetchone()
        if row:
            conn.execute("ROLLBACK")
            if row[0] != migration.name:  # another run recorded a different migration
                raise _diverged(migration, row[0])
            return False
        guarded = MigrationConnection(conn, migration)
        ctx = MigrationContext(guarded, migration)
        factories = conn.row_factory, conn.text_factory
        try:
            if migration.path.suffix == ".sql":
                ctx.execute_script(migration.path.read_text(encoding="utf-8-sig"))
            else:
                _import(migration.module, migration.version, migration.name,
                        migration.path).up(guarded, ctx)
        except Exception as exc:
            if not conn.in_transaction:
                raise MigrationError.about(
                    migration, f"{migration} failed: {type(exc).__name__}: {exc}; and its "
                    f"transaction was no longer open: {_ENDED}") from exc
            raise
        finally:
            conn.row_factory, conn.text_factory = factories
        if not conn.in_transaction:
            raise MigrationError.about(
                migration, f"{migration}: up() returned, but the migration's transaction was "
                f"no longer open: {_ENDED}")
        conn.execute(
            f"INSERT INTO {_TABLE} (module, version, name, applied_at, checksum) "
            "VALUES (?, ?, ?, ?, ?)",
            (migration.module, migration.version, migration.name,
             datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
             migration.checksum))
        conn.execute("COMMIT")
        return True
    except Exception as exc:
        if conn.in_transaction:
            conn.execute("ROLLBACK")
        if isinstance(exc, sqlite3.IntegrityError) and conn.execute(
                f"SELECT 1 FROM {_TABLE} WHERE module = ? AND version = ?",
                (migration.module, migration.version)).fetchone():
            return False  # another run applied it
        if isinstance(exc, MigrationError):
            if exc.module is None:  # from split_statements, so name the migration
                raise MigrationError.about(migration, f"{migration}: {exc}") from exc
            raise
        if _locked(exc):
            raise MigrationLocked.about(
                migration, f"{migration}: the database is locked by another connection; "
                f"nothing of it was applied ({exc})") from exc
        raise MigrationError.about(
            migration, f"{migration} failed: {type(exc).__name__}: {exc}") from exc
    except BaseException:
        if conn.in_transaction:
            conn.execute("ROLLBACK")
        raise


def _warn_newer(conn: sqlite3.Connection, migrations: Sequence[Migration],
                log: logging.Logger) -> None:
    newest: dict[str, int] = {}
    for migration in migrations:
        newest[migration.module] = max(newest.get(migration.module, 0), migration.version)
    for key, version in conn.execute(f"SELECT module, MAX(version) FROM {_TABLE} GROUP BY module"):
        if key in newest and version > newest[key]:
            log.warning("%s: the database is at version %d, newer than the code's %d "
                        "(a rollback?); continuing", key, version, newest[key])


# -- lint ----------------------------------------------------------------------------

_DROP = re.compile(r"\bDROP\b", re.I)
_RENAME = re.compile(r"\bRENAME\b", re.I)
_ADD_COLUMN = re.compile(r"\bALTER\s+TABLE\b.*?\bADD\b(?:\s+COLUMN)?\b(?P<column>.*)", re.I | re.S)
# Comments and quoted text in one pass, so a "--" inside a string is not a comment.
_IGNORED = re.compile(
    r"/\*.*?(?:\*/|\Z)|--[^\n]*|'(?:[^']|'')*'|\"(?:[^\"]|\"\")*\"|`(?:[^`]|``)*`|\[[^\]]*\]",
    re.S)


def lint_expand_only(paths: Iterable[str | Path]) -> list[Problem]:
    """Report changes that would break an older version of the code on the
    migrated database: ``DROP``, ``RENAME``, and a ``NOT NULL`` column added
    without a ``DEFAULT``. Baselines are skipped.

    ``paths`` are migration files or folders, searched recursively. A path
    with no migrations raises ``ValueError``, so a misdirected lint cannot
    pass silently. In ``.py`` files only string literals are checked, so SQL
    built at run time is not seen.
    """
    items = list(paths)
    if not items:
        raise ValueError("lint_expand_only() got no paths: nothing to check")
    files: list[Path] = []
    for item in items:
        files.extend(_migration_files(Path(item)))
    problems: list[Problem] = []
    for path in files:
        match = _FILENAME.match(path.name)
        if match is None or int(match.group(1)) == 1:
            continue
        text = path.read_text(encoding="utf-8-sig")
        sources = _python_strings(text) if path.suffix == ".py" else [(text, [(0, 1, True)])]
        for sql, starts in sources:
            for offset, message in _lint_sql(_blank_sql(sql)):
                problems.append(Problem(message, f"{path}:{_line_of(sql, starts, offset)}"))
    return problems


# (offset in the joined value, source line, multiline)
_Part = tuple[int, int, bool]


def _line_of(sql: str, starts: Sequence[_Part], offset: int) -> int:
    """Return the source line of ``offset`` in ``sql``."""
    part, line, multiline = max((s for s in starts if s[0] <= offset), default=(0, 1, True))
    return line + (sql.count("\n", part, offset) if multiline else 0)


def _migration_files(path: Path) -> list[Path]:
    if path.is_dir():
        found = sorted(p for p in path.rglob("*") if p.is_file() and _FILENAME.match(p.name))
        if not found:
            raise ValueError(f"{path}: no migration files (NNN_name.sql / NNN_name.py) in it")
        return found
    if path.is_file() and _FILENAME.match(path.name):
        return [path]
    if not path.exists():
        raise ValueError(f"{path}: no such file or folder")
    raise ValueError(f"{path} is neither a migration file (NNN_name.sql / NNN_name.py) "
                     "nor a folder")


def _lint_sql(code: str) -> list[tuple[int, str]]:
    """Return ``(offset, message)`` for each problem in blanked SQL."""
    found: list[tuple[int, str]] = []
    start = 0
    for index in [i for i, char in enumerate(code) if char == ";"] + [len(code)]:
        statement = code[start:index + 1]
        for pattern, what in ((_DROP, "DROP"), (_RENAME, "RENAME")):
            for hit in pattern.finditer(statement):
                found.append((start + hit.start(),
                              f"{what} is not expand-only; an older version of the code "
                              "would break on the migrated database"))
        added = _ADD_COLUMN.search(statement)
        if added:
            column = added.group("column")
            if re.search(r"\bNOT\s+NULL\b", column, re.I) and not re.search(
                    r"\bDEFAULT\b", column, re.I):
                found.append((start + added.start(),
                              "a NOT NULL column without a DEFAULT; an older version of "
                              "the code inserting rows would fail"))
        start = index + 1
    return found


def _blank_sql(text: str) -> str:
    """Blank out comments and quoted text, keeping offsets and lines."""
    def blank(found: re.Match[str]) -> str:
        return re.sub(r"[^\n]", " ", found.group(0))

    return _IGNORED.sub(blank, text)


def _python_strings(text: str) -> list[tuple[str, list[_Part]]]:
    """Return the string literals in Python source, adjacent ones joined."""
    lines = [0]  # the offset each source line starts at
    for source_line in text.split("\n"):
        lines.append(lines[-1] + len(source_line) + 1)

    def at(position: tuple[int, int]) -> int:
        return lines[position[0] - 1] + position[1]

    groups: list[list[tuple[int, str, bool]]] = [[]]  # each: (line, value, multiline)
    # Python 3.12+ tokenizes f-strings as FSTRING_START ... FSTRING_END.
    fstring_start = getattr(tokenize, "FSTRING_START", None)
    fstring_end = getattr(tokenize, "FSTRING_END", None)
    depth = 0
    opened = (0, 0)
    try:
        for token in tokenize.generate_tokens(io.StringIO(text).readline):
            if depth == 0 and token.type == tokenize.STRING:
                groups[-1].extend(_literal(token.string, token.start[0], token.end[0]))
            elif fstring_start is not None and token.type == fstring_start:
                if depth == 0:
                    opened = token.start
                depth += 1
            elif fstring_end is not None and token.type == fstring_end:
                depth -= 1
                if depth == 0:
                    groups[-1].extend(
                        _literal(text[at(opened):at(token.end)], opened[0], token.end[0]))
            elif depth == 0 and token.type not in (tokenize.NL, tokenize.COMMENT) and groups[-1]:
                groups.append([])  # anything else ends a run of adjacent literals
    except (tokenize.TokenError, SyntaxError):
        return [(text, [(0, 1, True)])]  # not valid Python, so check all of it
    out: list[tuple[str, list[_Part]]] = []
    for group in groups:
        if group:
            starts: list[_Part] = []
            offset = 0
            for line, value, multiline in group:
                starts.append((offset, line, multiline))
                offset += len(value)
            out.append(("".join(value for _, value, _ in group), starts))
    return out


def _literal(source: str, line: int, end_line: int) -> list[tuple[int, str, bool]]:
    """Return a string literal's ``(line, value, multiline)``, or nothing for bytes."""
    prefix = re.match(r"[a-zA-Z]*", source)
    letters = prefix.group(0).lower() if prefix else ""
    if "b" in letters:
        return []
    multiline = source[len(letters):len(letters) + 3] in ('"""', "'''")
    try:
        with warnings.catch_warnings():  # invalid escapes are not the lint's concern
            warnings.simplefilter("ignore")
            node = ast.parse(source, mode="eval").body
    except SyntaxError:
        node = None
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        value = node.value
    elif isinstance(node, ast.JoinedStr):
        value = "".join(part.value if isinstance(part, ast.Constant)
                        and isinstance(part.value, str) else " " for part in node.values)
    else:  # not expected; use the text between the quotes
        quote = source[len(letters):len(letters) + (3 if multiline else 1)]
        value = source[len(letters) + len(quote):len(source) - len(quote)]
    return [(line, value, multiline and value.count("\n") == end_line - line)]
