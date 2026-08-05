"""Everything already mined, in one SQLite file, keyed by DOI.

SQLWriter, SQLLoader and CollectorReconstructor collapse into one workflow whose
start event carries an `action`:

    WRITE   persist what a builder produced      -> WriteReport
    QUERY   natural language (or raw SQL) -> DataFrame -> rebuilt collectors
    PLAN    what is already covered, what still has to be mined -> WorkPlan

QUERY is the reason the three merged. The old loader hard-coded three statements
(`SELECT * FROM metadata|fulltext|property`) and the reconstructor rebuilt three
collectors from them; joining, filtering or aggregating had to happen in pandas,
after everything was in memory. Here the statement itself is the parameter: an
llm writes it against the live schema, `pd.read_sql_query` runs it read-only, and
the frame that comes back is rebuilt into the same three mappings the builders
already exchange. Whatever a SELECT can express is now a supported request.

    stop = await store.run(action='query', request='fulltexts of perovskite '
                           'papers with no band gap extracted yet')
    DatasetBuilderStartEvent(property_names=['band_gap'],
                             fulltext_by_doi=stop.fulltext_by_doi)

`paper_index` is gone. It was positional, so every write had to offset it by the
current row count, and a second run over the same corpus stored the same paper
twice under a new index. DOI is the key the other three modules already use, so
it is the key here: re-running a corpus updates rows instead of duplicating them.

Six tables, three views, and an fts5 index over the fulltext when the build has
one (`document`, `fulltext`, `property`, `coverage`, `screening`, `run`;
`measurement`, `screened` and `corpus`). `coverage` is the ledger that makes reruns cheap: it records one row
per (doi, property_name) *attempted*, so a document that was mined for band gap
and yielded nothing is not mined for band gap again, while the same document is
still offered to the next run asking for melting point. That, plus stored
fulltext, is what PLAN returns:

    plan = await store.run(action='plan', dois=[...], property_names=['melting_point'])
    plan.plan.new_dois          # never seen  -> LiteratureRetriever
    plan.plan.needs_fulltext    # xml only    -> FulltextBuilder
    plan.fulltext_by_doi        # reusable    -> DatasetBuilder, no rebuild

__main__ runs the whole cycle against a temporary database with synthetic rows:
write, survey, plan, a raw SELECT, the materialized collectors, and -- when
`Settings.planner_llm` is set -- one natural-language request per example.
"""
# No `from __future__ import annotations`: workflow steps are dispatched on the
# runtime annotation object of their event parameter. Needs Python >= 3.11.

import asyncio
import json
import logging
import re
import uuid
from collections.abc import Iterable, Sequence
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import pandas as pd
from llama_index.core.llms import ChatMessage, MessageRole
from pydantic import BaseModel, ConfigDict, Field, computed_field, model_validator
from sqlalchemy import Engine, create_engine, event, text
from workflows import Workflow, step
from workflows.context import Context
from workflows.events import Event, StartEvent, StopEvent

import utils
from schemas import MaterialDatasetBase, create_material_dataset

logger = logging.getLogger('sql_store')

DB_PATH = Path('mining.db')
MAX_ROWS = 1_000   # rows returned by one query; the wrap asks for one more to detect overflow
SQL_RETRIES = 2    # self-correction rounds after the first text-to-sql attempt

FINAL_MARKER = 'assistantfinal'  # only present when the server leaves harmony unparsed

# Context store paths, mirroring retrieval.py so a shared context accumulates.
LAST_QUERY_KEY = 'last_sql_query'   # {'sql': ..., 'rows': ..., 'request': ...}
LAST_WRITE_KEY = 'last_sql_write'   # WriteReport of the latest write


# --------------------------------------------------------------------------- #
# Schema
# --------------------------------------------------------------------------- #

# One statement per entry: sqlite3 refuses to execute a script through the DBAPI,
# and keeping them separate makes a failing DDL statement obvious.
SCHEMA_SQL: tuple[str, ...] = (
    """
    CREATE TABLE IF NOT EXISTS document (
        doi          TEXT PRIMARY KEY,
        title        TEXT,
        journal      TEXT,
        publisher    TEXT,
        cover_date   TEXT,
        year         INTEGER,       -- derived from cover_date, for range filters
        provider     TEXT,          -- scopus | sciencedirect
        search_query TEXT,          -- retrieval query that surfaced the paper
        first_seen   TEXT NOT NULL,
        updated_at   TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS fulltext (
        doi       TEXT PRIMARY KEY REFERENCES document(doi) ON DELETE CASCADE,
        fulltext  TEXT NOT NULL,
        n_chars   INTEGER NOT NULL,
        n_tokens  INTEGER,          -- harmony tokenizer, when it is importable
        rewritten INTEGER NOT NULL DEFAULT 1,  -- 0 when the llm pass was skipped
        run_id    TEXT,
        built_at  TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS property (
        property_id   INTEGER PRIMARY KEY AUTOINCREMENT,
        doi           TEXT NOT NULL REFERENCES document(doi) ON DELETE CASCADE,
        material_name TEXT NOT NULL,
        discriminator TEXT NOT NULL DEFAULT '{}',  -- canonical json, sorted keys
        property_name TEXT NOT NULL,
        value         REAL NOT NULL,
        unit          TEXT NOT NULL DEFAULT '',
        verified      INTEGER,      -- 1 kept by the verifier, 0 kept unverified, NULL not run
        run_id        TEXT,
        extracted_at  TEXT NOT NULL,
        UNIQUE (doi, material_name, discriminator, property_name, value, unit)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS coverage (
        doi           TEXT NOT NULL REFERENCES document(doi) ON DELETE CASCADE,
        property_name TEXT NOT NULL,
        status        TEXT NOT NULL,   -- ok | empty | failed
        rows_kept     INTEGER NOT NULL DEFAULT 0,
        detail        TEXT,
        run_id        TEXT,
        checked_at    TEXT NOT NULL,
        PRIMARY KEY (doi, property_name)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS run (
        run_id     TEXT PRIMARY KEY,
        stage      TEXT,             -- retrieval | fulltext | dataset | ...
        started_at TEXT NOT NULL,
        params     TEXT,             -- json
        report     TEXT              -- json, the stage BuildReport
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS screening (
        property_id     INTEGER NOT NULL REFERENCES property(property_id) ON DELETE CASCADE,
        constraint_name TEXT NOT NULL,   -- label the value was screened under
        verdict         INTEGER NOT NULL,-- 1 satisfies the constraint, 0 does not
        constraint_text TEXT,
        run_id          TEXT,
        checked_at      TEXT NOT NULL,
        PRIMARY KEY (property_id, constraint_name)
    )
    """,
    'CREATE INDEX IF NOT EXISTS property_by_name ON property(property_name)',
    'CREATE INDEX IF NOT EXISTS property_by_doi ON property(doi)',
    'CREATE INDEX IF NOT EXISTS property_by_material ON property(material_name)',
    'CREATE INDEX IF NOT EXISTS coverage_by_name ON coverage(property_name, status)',
    'CREATE INDEX IF NOT EXISTS screening_by_name ON screening(constraint_name, verdict)',
    # views are dropped first so a schema change lands on an existing file
    'DROP VIEW IF EXISTS measurement',
    """
    CREATE VIEW measurement AS
    SELECT p.property_id, p.doi, d.title, d.journal, d.year, d.cover_date,
           p.material_name, p.discriminator, p.property_name, p.value, p.unit,
           p.verified, p.run_id, p.extracted_at
    FROM property p JOIN document d ON d.doi = p.doi
    """,
    'DROP VIEW IF EXISTS screened',
    """
    CREATE VIEW screened AS
    SELECT s.constraint_name, s.verdict, s.constraint_text, s.checked_at,
           m.property_id, m.doi, m.title, m.year, m.material_name, m.discriminator,
           m.property_name, m.value, m.unit
    FROM screening s JOIN measurement m ON m.property_id = s.property_id
    """,
    'DROP VIEW IF EXISTS corpus',
    """
    CREATE VIEW corpus AS
    SELECT d.doi, d.title, d.journal, d.year, d.publisher, d.provider, d.cover_date,
           (f.doi IS NOT NULL) AS has_fulltext,
           f.n_tokens,
           (SELECT COUNT(*) FROM property p WHERE p.doi = d.doi) AS n_values,
           (SELECT GROUP_CONCAT(DISTINCT p.property_name)
              FROM property p WHERE p.doi = d.doi) AS property_names,
           (SELECT GROUP_CONCAT(DISTINCT c.property_name)
              FROM coverage c WHERE c.doi = d.doi) AS attempted_property_names
    FROM document d LEFT JOIN fulltext f ON f.doi = d.doi
    """,
)

# Optional: keyword search over the fulltext. Skipped when the sqlite build has
# no fts5, in which case the planner is simply never told about it.
FTS_SQL: tuple[str, ...] = (
    """
    CREATE VIRTUAL TABLE IF NOT EXISTS fulltext_fts
    USING fts5(fulltext, doi UNINDEXED, content='fulltext', content_rowid='rowid')
    """,
    """
    CREATE TRIGGER IF NOT EXISTS fulltext_ai AFTER INSERT ON fulltext BEGIN
        INSERT INTO fulltext_fts(rowid, fulltext, doi)
        VALUES (new.rowid, new.fulltext, new.doi);
    END
    """,
    """
    CREATE TRIGGER IF NOT EXISTS fulltext_ad AFTER DELETE ON fulltext BEGIN
        INSERT INTO fulltext_fts(fulltext_fts, rowid, fulltext, doi)
        VALUES ('delete', old.rowid, old.fulltext, old.doi);
    END
    """,
    """
    CREATE TRIGGER IF NOT EXISTS fulltext_au AFTER UPDATE ON fulltext BEGIN
        INSERT INTO fulltext_fts(fulltext_fts, rowid, fulltext, doi)
        VALUES ('delete', old.rowid, old.fulltext, old.doi);
        INSERT INTO fulltext_fts(rowid, fulltext, doi)
        VALUES (new.rowid, new.fulltext, new.doi);
    END
    """,
)

TABLES = ('document', 'fulltext', 'property', 'coverage', 'screening', 'run')

UPSERT_DOCUMENT = """
INSERT INTO document (doi, title, journal, publisher, cover_date, year, provider,
                      search_query, first_seen, updated_at)
VALUES (:doi, :title, :journal, :publisher, :cover_date, :year, :provider,
        :search_query, :now, :now)
ON CONFLICT(doi) DO UPDATE SET
    title        = COALESCE(excluded.title, document.title),
    journal      = COALESCE(excluded.journal, document.journal),
    publisher    = COALESCE(excluded.publisher, document.publisher),
    cover_date   = COALESCE(excluded.cover_date, document.cover_date),
    year         = COALESCE(excluded.year, document.year),
    provider     = COALESCE(excluded.provider, document.provider),
    search_query = COALESCE(excluded.search_query, document.search_query),
    updated_at   = excluded.updated_at
"""

UPSERT_FULLTEXT = """
INSERT INTO fulltext (doi, fulltext, n_chars, n_tokens, rewritten, run_id, built_at)
VALUES (:doi, :fulltext, :n_chars, :n_tokens, :rewritten, :run_id, :now)
ON CONFLICT(doi) DO UPDATE SET
    fulltext  = excluded.fulltext,
    n_chars   = excluded.n_chars,
    n_tokens  = excluded.n_tokens,
    rewritten = excluded.rewritten,
    run_id    = excluded.run_id,
    built_at  = excluded.built_at
"""

# duplicates across runs collide on the UNIQUE key and are dropped, not stacked
INSERT_PROPERTY = """
INSERT OR IGNORE INTO property (doi, material_name, discriminator, property_name,
                                value, unit, verified, run_id, extracted_at)
VALUES (:doi, :material_name, :discriminator, :property_name,
        :value, :unit, :verified, :run_id, :now)
"""

UPSERT_COVERAGE = """
INSERT INTO coverage (doi, property_name, status, rows_kept, detail, run_id, checked_at)
VALUES (:doi, :property_name, :status, :rows_kept, :detail, :run_id, :now)
ON CONFLICT(doi, property_name) DO UPDATE SET
    status     = excluded.status,
    rows_kept  = MAX(coverage.rows_kept, excluded.rows_kept),
    detail     = excluded.detail,
    run_id     = excluded.run_id,
    checked_at = excluded.checked_at
"""

UPSERT_SCREENING = """
INSERT INTO screening (property_id, constraint_name, verdict, constraint_text,
                       run_id, checked_at)
VALUES (:property_id, :constraint_name, :verdict, :constraint_text, :run_id, :now)
ON CONFLICT(property_id, constraint_name) DO UPDATE SET
    verdict         = excluded.verdict,
    constraint_text = excluded.constraint_text,
    run_id          = excluded.run_id,
    checked_at      = excluded.checked_at
"""

INSERT_RUN = """
INSERT OR REPLACE INTO run (run_id, stage, started_at, params, report)
VALUES (:run_id, :stage, :now, :params, :report)
"""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


def _year(cover_date: str | None) -> int | None:
    match = re.match(r'\s*(\d{4})', cover_date or '')
    return int(match.group(1)) if match else None


def _canonical(discriminator: dict | str | None) -> str:
    """Sorted-key json, matching `PropertyRow.discriminator_json` in dataset_builder."""
    if isinstance(discriminator, str):
        try:
            discriminator = json.loads(discriminator)
        except (TypeError, ValueError):
            discriminator = {}
    if not isinstance(discriminator, dict):
        discriminator = {}
    return json.dumps({str(k): str(v) for k, v in discriminator.items()}, sort_keys=True)


def _count_tokens(text_value: str) -> int | None:
    """Harmony token count, or None when the tokenizer is not importable here."""
    try:
        from harmony_batch import HarmonyConversationBatch
    except Exception:
        return None
    try:
        return HarmonyConversationBatch.count_tokens(text_value)
    except Exception:
        return None


# --------------------------------------------------------------------------- #
# Database layer
# --------------------------------------------------------------------------- #

class Database:
    """One SQLite file. Blocking by design; the workflow calls it off-thread.

    Writes go through the read-write engine. Everything a query touches goes
    through `readonly()`, opened with `mode=ro`, which is what makes running an
    llm-written statement safe regardless of what the statement says.
    """

    def __init__(self, path: Path | str = DB_PATH) -> None:
        self.path = Path(path).expanduser()
        if self.path.parent != Path(''):
            self.path.parent.mkdir(parents=True, exist_ok=True)
        self.engine = create_engine(f'sqlite:///{self.path}')
        event.listen(self.engine, 'connect', self._on_connect)
        self._readonly: Engine | None = None
        self.has_fts = False
        self.ensure_schema()

    @staticmethod
    def _on_connect(dbapi_connection, _record) -> None:
        dbapi_connection.execute('PRAGMA foreign_keys=ON')

    def ensure_schema(self) -> None:
        with self.engine.begin() as conn:
            conn.exec_driver_sql('PRAGMA journal_mode=WAL')
            for statement in SCHEMA_SQL:
                conn.exec_driver_sql(statement)
        try:
            with self.engine.begin() as conn:
                for statement in FTS_SQL:
                    conn.exec_driver_sql(statement)
                # backfill rows written before the index existed
                conn.exec_driver_sql(
                    "INSERT INTO fulltext_fts(rowid, fulltext, doi) "
                    "SELECT f.rowid, f.fulltext, f.doi FROM fulltext f "
                    "WHERE f.rowid NOT IN (SELECT rowid FROM fulltext_fts)"
                )
            self.has_fts = True
        except Exception as exc:  # sqlite built without fts5
            logger.info('fts5 unavailable, keyword search disabled: %s', exc)

    def readonly(self) -> Engine:
        if self._readonly is None:
            self._readonly = create_engine(
                f'sqlite:///file:{self.path.as_posix()}?mode=ro&uri=true'
            )
        return self._readonly

    # -- writes ------------------------------------------------------------- #

    def counts(self) -> dict[str, int]:
        with self.engine.connect() as conn:
            return {
                table: conn.execute(text(f'SELECT COUNT(*) FROM {table}')).scalar_one()
                for table in TABLES
            }

    def write(
        self,
        documents: list[dict],
        fulltexts: list[dict],
        properties: list[dict],
        coverage: list[dict],
        verdicts: list[dict] | None = None,
        run: dict | None = None,
    ) -> dict[str, int]:
        """One transaction. Returns the row delta per table."""
        before = self.counts()
        now = _now()
        with self.engine.begin() as conn:
            for statement, rows in (
                (UPSERT_DOCUMENT, documents),
                (UPSERT_FULLTEXT, fulltexts),
                (INSERT_PROPERTY, properties),
                (UPSERT_COVERAGE, coverage),
                (UPSERT_SCREENING, verdicts or []),
            ):
                if rows:
                    conn.execute(text(statement), [{**row, 'now': now} for row in rows])
            if run:
                conn.execute(text(INSERT_RUN), {**run, 'now': now})
        after = self.counts()
        return {table: after[table] - before[table] for table in TABLES}

    # -- reads -------------------------------------------------------------- #

    def read_sql(self, sql: str, params: dict | None = None) -> pd.DataFrame:
        with self.readonly().connect() as conn:
            return pd.read_sql_query(text(sql), conn, params=params or {})

    def known_dois(self, dois: Sequence[str] | None = None) -> set[str]:
        if dois is None:
            return set(self.read_sql('SELECT doi FROM document')['doi'])
        return set(self._in_query('SELECT doi FROM document WHERE doi IN', dois)['doi'])

    def fulltexts(self, dois: Sequence[str] | None = None) -> dict[str, str]:
        frame = (
            self.read_sql('SELECT doi, fulltext FROM fulltext')
            if dois is None
            else self._in_query('SELECT doi, fulltext FROM fulltext WHERE doi IN', dois)
        )
        return dict(zip(frame['doi'], frame['fulltext']))

    def metadata(self, dois: Sequence[str] | None = None) -> dict[str, dict[str, str]]:
        columns = ', '.join(METADATA_COLUMNS)
        frame = (
            self.read_sql(f'SELECT {columns} FROM document')
            if dois is None
            else self._in_query(f'SELECT {columns} FROM document WHERE doi IN', dois)
        )
        return rebuild_metadata(frame)

    def property_rows(
        self,
        dois: Sequence[str] | None = None,
        property_names: Sequence[str] | None = None,
    ) -> pd.DataFrame:
        """Stored values in the shape `rebuild_datasets` consumes."""
        select = ('SELECT doi, material_name, discriminator, property_name, value, unit '
                  'FROM property')
        shared: dict[str, Any] = {}
        clauses: list[str] = []
        if property_names is not None:
            if not property_names:
                return pd.DataFrame()
            clauses.append('property_name IN ('
                           + ', '.join(f':p{i}' for i in range(len(property_names))) + ')')
            shared = {f'p{i}': name for i, name in enumerate(property_names)}

        chunks: list[list[str] | None] = [None]
        if dois is not None:
            values = list(dois)
            if not values:
                return pd.DataFrame()
            chunks = [values[i:i + 500] for i in range(0, len(values), 500)]

        frames = []
        for chunk in chunks:
            where, params = list(clauses), dict(shared)
            if chunk is not None:
                where.append('doi IN (' + ', '.join(f':d{i}' for i in range(len(chunk))) + ')')
                params |= {f'd{i}': doi for i, doi in enumerate(chunk)}
            statement = select + (' WHERE ' + ' AND '.join(where) if where else '')
            frames.append(self.read_sql(statement, params))
        return pd.concat(frames, ignore_index=True)

    def screening_rows(
        self, property_names: Sequence[str], dois: Sequence[str] | None = None
    ) -> pd.DataFrame:
        """Stored values joined to the evidence a constraint is judged against."""
        select = (
            'SELECT p.property_id, p.doi, p.material_name, p.discriminator, '
            'p.property_name, p.value, p.unit, f.fulltext '
            'FROM property p LEFT JOIN fulltext f ON f.doi = p.doi'
        )
        if not property_names:
            return pd.DataFrame()
        clause = ('p.property_name IN ('
                  + ', '.join(f':p{i}' for i in range(len(property_names))) + ')')
        shared = {f'p{i}': name for i, name in enumerate(property_names)}

        chunks: list[list[str] | None] = [None]
        if dois is not None:
            values = list(dois)
            if not values:
                return pd.DataFrame()
            chunks = [values[i:i + 500] for i in range(0, len(values), 500)]

        frames = []
        for chunk in chunks:
            where, params = [clause], dict(shared)
            if chunk is not None:
                where.append('p.doi IN ('
                             + ', '.join(f':d{i}' for i in range(len(chunk))) + ')')
                params |= {f'd{i}': doi for i, doi in enumerate(chunk)}
            frames.append(self.read_sql(f'{select} WHERE ' + ' AND '.join(where), params))
        return pd.concat(frames, ignore_index=True)

    def verdicts(
        self, constraint_names: Sequence[str], dois: Sequence[str] | None = None
    ) -> dict[tuple[int, str], bool]:
        """The screening ledger: which (value, constraint) pairs already have an answer."""
        if not constraint_names:
            return {}
        placeholders = ', '.join(f':c{i}' for i in range(len(constraint_names)))
        shared = {f'c{i}': name for i, name in enumerate(constraint_names)}
        select = ('SELECT s.property_id, s.constraint_name, s.verdict FROM screening s '
                  f'WHERE s.constraint_name IN ({placeholders})')

        chunks: list[list[str] | None] = [None]
        if dois is not None:
            values = list(dois)
            if not values:
                return {}
            chunks = [values[i:i + 500] for i in range(0, len(values), 500)]

        answers: dict[tuple[int, str], bool] = {}
        for chunk in chunks:
            statement, params = select, dict(shared)
            if chunk is not None:
                statement += (' AND s.property_id IN (SELECT property_id FROM property '
                              'WHERE doi IN ('
                              + ', '.join(f':d{i}' for i in range(len(chunk))) + '))')
                params |= {f'd{i}': doi for i, doi in enumerate(chunk)}
            frame = self.read_sql(statement, params)
            answers |= {(int(row.property_id), row.constraint_name): bool(row.verdict)
                        for row in frame.itertuples()}
        return answers

    def coverage(
        self, property_names: Sequence[str], dois: Sequence[str] | None = None
    ) -> dict[tuple[str, str], str]:
        if not property_names:
            return {}
        placeholders = ', '.join(f':p{i}' for i in range(len(property_names)))
        shared = {f'p{i}': name for i, name in enumerate(property_names)}
        select = ('SELECT doi, property_name, status FROM coverage '
                  f'WHERE property_name IN ({placeholders})')

        chunks: list[list[str] | None] = [None]
        if dois is not None:
            values = list(dois)
            if not values:
                return {}
            chunks = [values[i:i + 500] for i in range(0, len(values), 500)]

        status: dict[tuple[str, str], str] = {}
        for chunk in chunks:
            statement, params = select, dict(shared)
            if chunk is not None:
                statement += (' AND doi IN ('
                              + ', '.join(f':d{i}' for i in range(len(chunk))) + ')')
                params |= {f'd{i}': doi for i, doi in enumerate(chunk)}
            frame = self.read_sql(statement, params)
            status |= {(row.doi, row.property_name): row.status
                       for row in frame.itertuples()}
        return status

    def _in_query(self, prefix: str, values: Sequence[str]) -> pd.DataFrame:
        """`prefix` ends with `IN`; chunked because SQLite caps bound parameters."""
        frames = []
        values = list(values)
        for start in range(0, len(values), 500):
            chunk = values[start:start + 500]
            placeholders = ', '.join(f':v{i}' for i in range(len(chunk)))
            frames.append(self.read_sql(
                f'{prefix} ({placeholders})',
                {f'v{i}': value for i, value in enumerate(chunk)},
            ))
        return pd.concat(frames, ignore_index=True) if frames else self.read_sql(
            f'{prefix} (NULL)'
        )

    # -- text-to-sql context ------------------------------------------------ #

    def schema_text(self) -> str:
        """The live DDL, so the planner is never shown a stale schema."""
        frame = self.read_sql(
            "SELECT sql FROM sqlite_master "
            "WHERE sql IS NOT NULL AND name NOT LIKE 'sqlite_%' "
            "AND type IN ('table', 'view') ORDER BY type DESC, name"
        )
        return '\n\n'.join(frame['sql'])

    def vocabulary(self, max_values: int = 60) -> dict[str, Any]:
        """Values the planner would otherwise have to guess."""
        counts = self.counts()
        names = self.read_sql(
            'SELECT property_name, COUNT(*) AS n FROM property '
            f'GROUP BY property_name ORDER BY n DESC LIMIT {max_values}'
        )
        attempted = self.read_sql(
            'SELECT DISTINCT property_name FROM coverage '
            f'ORDER BY property_name LIMIT {max_values}'
        )
        units = self.read_sql(
            'SELECT property_name, unit, COUNT(*) AS n FROM property '
            f'GROUP BY property_name, unit ORDER BY n DESC LIMIT {max_values}'
        )
        years = self.read_sql(
            'SELECT MIN(year) AS lo, MAX(year) AS hi FROM document WHERE year IS NOT NULL'
        )
        try:
            keys = self.read_sql(
                'SELECT DISTINCT key FROM property, json_each(property.discriminator) '
                f'ORDER BY key LIMIT {max_values}'
            )
            discriminator_keys = list(keys['key'])
        except Exception:  # sqlite built without json1
            discriminator_keys = []
        constraints = self.read_sql(
            'SELECT DISTINCT constraint_name FROM screening '
            f'ORDER BY constraint_name LIMIT {max_values}'
        )
        return {
            'rows_per_table': counts,
            'constraint_names': list(constraints['constraint_name']),
            'property_names': list(names['property_name']),
            'attempted_property_names': list(attempted['property_name']),
            'units': {f'{row.property_name}': row.unit for row in units.itertuples()},
            'discriminator_keys': discriminator_keys,
            'year_range': [
                None if pd.isna(bound) else int(bound)
                for bound in (years['lo'].iloc[0], years['hi'].iloc[0])
            ] if len(years) else [None, None],
            'fts5': self.has_fts,
        }


_DATABASES: dict[Path, Database] = {}


def open_database(path: Path | str | None = None) -> Database | None:
    """Cached handle. None when `Settings.db_path` is unset, which is how the
    builders stay usable with no database at all."""
    configured = utils.setting('db_path', None) if path is None else path
    if configured is None:
        return None
    resolved = Path(configured).expanduser()
    if resolved not in _DATABASES:
        _DATABASES[resolved] = Database(resolved)
    return _DATABASES[resolved]


# --------------------------------------------------------------------------- #
# Statement guard
# --------------------------------------------------------------------------- #

_OPENS_READ = re.compile(r'^\s*(select|with)\b', re.IGNORECASE)
_WRITES = re.compile(
    r'\b(insert|update|delete|drop|alter|create|replace|attach|detach|pragma|'
    r'vacuum|reindex|trigger)\b',
    re.IGNORECASE,
)


def validate_sql(sql: str) -> str:
    """Reject anything that is not a single read-only statement.

    The read-only connection is the actual guarantee; this is the fast, legible
    rejection whose message goes straight back to the planner as a correction.
    A literal like `LIKE '%create%'` trips it -- a false positive costs one round
    trip, and the planner rewrites it.
    """
    body = sql.strip().rstrip(';').strip()
    if not body:
        raise ValueError('empty statement')
    if ';' in body:
        raise ValueError('only one statement is allowed')
    if not _OPENS_READ.match(body):
        raise ValueError('statement must start with SELECT or WITH')
    found = _WRITES.search(body)
    if found:
        raise ValueError(f'{found.group(0)!r} is not allowed in a read-only query')
    return body


def cap_rows(sql: str, max_rows: int) -> str:
    """Wrap so an unbounded SELECT cannot pull the whole table into memory."""
    return f'SELECT * FROM (\n{sql}\n) LIMIT {max_rows + 1}'


# --------------------------------------------------------------------------- #
# Materialization: DataFrame -> the mappings the builders exchange
# --------------------------------------------------------------------------- #

METADATA_COLUMNS = ('doi', 'title', 'journal', 'publisher', 'cover_date', 'year', 'provider')
DATASET_COLUMNS = ('doi', 'material_name', 'property_name', 'value', 'unit')


def _clean(value: Any) -> str:
    return '' if value is None or (isinstance(value, float) and pd.isna(value)) else str(value)


def rebuild_metadata(frame: pd.DataFrame) -> dict[str, dict[str, str]]:
    """`metadata_by_doi`, as FulltextBuilder and LiteratureRetriever return it."""
    columns = [c for c in METADATA_COLUMNS if c in frame.columns]
    if 'doi' not in columns or len(columns) < 2:
        return {}
    rows = frame[columns].drop_duplicates(subset='doi').to_dict('records')
    return {
        str(row['doi']): {key: _clean(row[key]) for key in columns}
        for row in rows if row.get('doi')
    }


def rebuild_fulltexts(frame: pd.DataFrame) -> dict[str, str]:
    """`fulltext_by_doi`, ready for DatasetBuilderStartEvent."""
    if not {'doi', 'fulltext'} <= set(frame.columns):
        return {}
    rows = frame[['doi', 'fulltext']].dropna().drop_duplicates(subset='doi')
    return {str(row.doi): str(row.fulltext) for row in rows.itertuples()}


def rebuild_datasets(
    frame: pd.DataFrame, property_names: Sequence[str] | None = None
) -> dict[str, MaterialDatasetBase]:
    """`dataset_by_doi`, as DatasetBuilder returns it.

    This is what CollectorReconstructor did, minus the assumption that the frame
    is `SELECT * FROM property`: any result carrying the five columns works,
    including a join, a filter or a window over them.
    """
    if not set(DATASET_COLUMNS) <= set(frame.columns):
        return {}
    rows = frame.dropna(subset=['doi', 'material_name', 'property_name', 'value'])
    if rows.empty:
        return {}

    names = list(property_names) if property_names else sorted(
        {str(name) for name in rows['property_name'].unique()}
    )
    dataset_type = create_material_dataset(names)
    allowed = set(names)

    datasets: dict[str, MaterialDatasetBase] = {}
    for doi, group in rows.groupby('doi', sort=False):
        materials: dict[tuple[str, str], list[dict]] = {}
        for row in group.itertuples():
            if str(row.property_name) not in allowed:
                continue  # the dynamic Literal would reject it at validation time
            key = (str(row.material_name), _canonical(getattr(row, 'discriminator', None)))
            materials.setdefault(key, []).append({
                'property_name': str(row.property_name),
                'value': float(row.value),
                'unit': _clean(getattr(row, 'unit', '')),
            })
        if not materials:
            continue
        datasets[str(doi)] = dataset_type.model_validate([
            {
                'material_name': material_name,
                'discriminator': json.loads(discriminator),
                'properties': properties,
            }
            for (material_name, discriminator), properties in materials.items()
        ])
    return datasets


# --------------------------------------------------------------------------- #
# Planner
# --------------------------------------------------------------------------- #

@runtime_checkable
class PlannerLLM(Protocol):
    async def achat(self, messages: list[ChatMessage], **kwargs: Any) -> Any: ...


class Returns(str, Enum):
    MEASUREMENTS = 'measurements'  # one row per stored value
    FULLTEXTS = 'fulltexts'        # doi + fulltext
    DOCUMENTS = 'documents'        # one row per paper
    SUMMARY = 'summary'            # aggregate, nothing to rebuild


class SQLPlan(BaseModel):
    """Llm-facing arguments; the descriptions are the schema the planner sees."""

    sql: str = Field(description='one read-only SQLite SELECT, no trailing semicolon')
    returns: Returns = Field(
        default=Returns.SUMMARY,
        description='shape of the result set, so the caller knows what to rebuild')
    note: str = Field(default='', description='one line on how the request was read')


PLAN_EXTRA_BODY: dict[str, Any] = {'guided_json': SQLPlan.model_json_schema()}

SQL_SYSTEM_PROMPT = """\
You translate a request into one SQLite SELECT over the schema below.
Answer with one JSON object and nothing else.

SCHEMA
{schema}

VOCABULARY
{vocabulary}

RULES
- One statement. SELECT, or WITH ... SELECT. Read-only: no INSERT/UPDATE/DELETE/DDL.
- Prefer the views: `measurement` is one row per stored value joined to its paper,
  `corpus` is one row per paper with what has been mined from it.
- Always select `doi`. Add `fulltext` only when the request asks for the text, and
  then select `doi, fulltext` from the `fulltext` table and nothing else heavy.
- `property_name` is snake_case, exactly as listed in the vocabulary.
- `discriminator` is a JSON object of the conditions a value holds under; filter it
  with json_extract(discriminator, '$.temperature').
- `coverage` records which (doi, property_name) pairs were already attempted:
  status 'ok' found values, 'empty' found none, 'failed' could not be processed.
  "not extracted yet" means NOT EXISTS (SELECT 1 FROM coverage c WHERE c.doi = ...
  AND c.property_name = '...').
- `screening` holds one yes/no verdict per stored value under a named constraint;
  the `screened` view joins it to the value. verdict 1 satisfies the constraint,
  0 does not, no row means it was never screened.
- Set `returns` to what the statement produces: measurements, fulltexts, documents
  or summary.

Do not invent columns, tables or filters that were not asked for."""

FTS_HINT = """\
- Keyword search over the text: SELECT doi FROM fulltext_fts WHERE fulltext_fts
  MATCH 'perovskite AND stability'. Use it for topic filters instead of LIKE."""

SQL_RETRY_PROMPT = 'That statement was rejected: {error}\nReturn a corrected statement.'


# --------------------------------------------------------------------------- #
# Events
# --------------------------------------------------------------------------- #

class Action(str, Enum):
    WRITE = 'write'  # persist a builder's output
    QUERY = 'query'  # request or sql -> frame -> collectors
    PLAN = 'plan'    # what is missing, what can be reused


class Stage(str, Enum):
    WRITE = 'write'
    PLAN_SQL = 'plan_sql'  # one structured call, request -> statement
    EXECUTE = 'execute'
    SURVEY = 'survey'      # coverage lookups behind PLAN


class Coverage(str, Enum):
    OK = 'ok'          # values were stored for this (doi, property_name)
    EMPTY = 'empty'    # asked, nothing found or nothing survived verification
    FAILED = 'failed'  # the document could not be processed at all


class WriteReport(BaseModel):
    """Row deltas, not row counts: an upsert of a known doi adds nothing."""

    run_id: str
    stage: str = ''
    documents: int = 0
    fulltexts: int = 0
    properties: int = 0        # rows actually stored
    properties_seen: int = 0   # rows offered; the difference collided on UNIQUE
    coverage: int = 0
    verdicts: int = 0          # screening answers upserted
    totals: dict[str, int] = Field(default_factory=dict)  # rows per table afterwards

    @computed_field
    @property
    def properties_duplicate(self) -> int:
        return self.properties_seen - self.properties


class WorkPlan(BaseModel):
    """What the next run has to do, given what is already stored."""

    property_names: list[str] = Field(default_factory=list)
    known_dois: list[str] = Field(default_factory=list)      # already in `document`
    new_dois: list[str] = Field(default_factory=list)        # never seen: retrieve
    needs_fulltext: list[str] = Field(default_factory=list)  # known, no text: build
    reusable_dois: list[str] = Field(default_factory=list)   # text stored: reuse
    pending_by_property: dict[str, list[str]] = Field(default_factory=dict)
    covered_by_property: dict[str, dict[str, int]] = Field(default_factory=dict)

    @computed_field
    @property
    def pending_dois(self) -> list[str]:
        """Dois with stored text that still owe at least one property."""
        return sorted({doi for dois in self.pending_by_property.values() for doi in dois})


class SQLStoreStartEvent(StartEvent):
    """One event, three actions. Fields outside the chosen action are ignored."""

    action: Action = Action.QUERY

    # --- write --------------------------------------------------------------
    metadata_by_doi: dict[str, dict[str, Any]] = Field(default_factory=dict)
    fulltext_by_doi: dict[str, str] = Field(default_factory=dict)
    dataset_by_doi: dict[str, Any] = Field(default_factory=dict)  # MaterialDatasetBase
    attempted_dois: list[str] = Field(default_factory=list)  # default: what was passed in
    attempted_by_property: dict[str, list[str]] = Field(default_factory=dict)  # exact ledger
    skipped: dict[str, str] = Field(default_factory=dict)    # doi -> reason, from a report
    rewritten: bool = True          # False when the fulltext llm pass was skipped
    verified: bool | None = None    # True when the rows survived the yes/no pass
    verdicts: list[dict[str, Any]] = Field(default_factory=list)  # from ConstraintScreener
    stage: str = ''                 # retrieval | fulltext | dataset, for the run row
    report: dict[str, Any] = Field(default_factory=dict)  # BuildReport.model_dump()

    # --- query --------------------------------------------------------------
    request: str = ''               # natural language, planned into a statement
    sql: str = ''                   # explicit statement, skips the planner
    params: dict[str, Any] = Field(default_factory=dict)
    max_rows: int | None = None
    materialize: bool = True        # rebuild collectors from the frame

    # --- plan ---------------------------------------------------------------
    dois: list[str] = Field(default_factory=list)  # empty: every doi in the database
    refresh: bool = False           # ignore coverage and re-offer everything
    include_fulltext: bool = True   # load reusable text into the stop event

    # --- write and plan -----------------------------------------------------
    property_names: list[str] = Field(default_factory=list)

    @model_validator(mode='after')
    def _validate(self) -> 'SQLStoreStartEvent':
        if self.action is Action.QUERY and not (self.request.strip() or self.sql.strip()):
            raise ValueError("action='query' needs 'request' or 'sql'")
        if self.action is Action.PLAN and not self.property_names:
            raise ValueError("action='plan' needs 'property_names'")
        if self.action is Action.WRITE and not (
            self.metadata_by_doi or self.fulltext_by_doi or self.dataset_by_doi
            or self.verdicts
        ):
            raise ValueError("action='write' needs something to write")
        self.property_names = ['_'.join(name.lower().split()) for name in self.property_names]
        self.attempted_by_property = {
            '_'.join(name.lower().split()): dois
            for name, dois in self.attempted_by_property.items()
        }
        return self


class WriteRequestEvent(Event):
    start: SQLStoreStartEvent


class QueryRequestEvent(Event):
    start: SQLStoreStartEvent


class PlanRequestEvent(Event):
    start: SQLStoreStartEvent


class ExecuteEvent(Event):
    sql: str
    params: dict[str, Any]
    max_rows: int
    materialize: bool
    property_names: list[str]
    request: str = ''
    returns: Returns = Returns.SUMMARY
    note: str = ''


class SQLStoreProgressEvent(Event):
    stage: Stage
    done: int
    total: int


class SQLStoreStopEvent(StopEvent):
    """Every action returns this; the fields the action does not fill stay empty."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    action: Action
    db_path: Path

    write: WriteReport | None = None
    plan: WorkPlan | None = None

    sql: str = ''
    note: str = ''
    frame: pd.DataFrame | None = None
    truncated: bool = False  # the row cap was hit; the frame is not the whole answer

    # rebuilt collectors, named as the builders name them
    metadata_by_doi: dict[str, dict[str, str]] = Field(default_factory=dict)
    fulltext_by_doi: dict[str, str] = Field(default_factory=dict)
    dataset_by_doi: dict[str, MaterialDatasetBase] = Field(default_factory=dict)

    @computed_field
    @property
    def rows(self) -> int:
        return 0 if self.frame is None else len(self.frame)


# --------------------------------------------------------------------------- #
# Workflow
# --------------------------------------------------------------------------- #

class SQLStore(Workflow):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)

        self.db_path = Path(utils.setting('db_path', DB_PATH)).expanduser()
        self.max_rows = utils.setting('max_rows', MAX_ROWS)
        self.sql_retries = utils.setting('sql_retries', SQL_RETRIES)
        # the same chat endpoint retrieval.py plans queries with
        self.llm: PlannerLLM | None = utils.setting('planner_llm', None)
        self.plan_extra_body = utils.setting('plan_extra_body', PLAN_EXTRA_BODY)
        self.db = open_database(self.db_path)

    @staticmethod
    def _progress(ctx: Context, stage: Stage):
        def on_progress(done: int, total: int) -> None:
            ctx.write_event_to_stream(
                SQLStoreProgressEvent(stage=stage, done=done, total=total)
            )

        return on_progress

    @step
    async def route(
        self, ctx: Context, ev: SQLStoreStartEvent
    ) -> WriteRequestEvent | QueryRequestEvent | PlanRequestEvent:
        if ev.action is Action.WRITE:
            return WriteRequestEvent(start=ev)
        if ev.action is Action.PLAN:
            return PlanRequestEvent(start=ev)
        return QueryRequestEvent(start=ev)

    # -- write -------------------------------------------------------------- #

    @step
    async def write_records(
        self, ctx: Context, ev: WriteRequestEvent
    ) -> SQLStoreStopEvent:
        start = ev.start
        run_id = uuid.uuid4().hex[:12]
        on_progress = self._progress(ctx, Stage.WRITE)
        on_progress(0, 1)

        documents, fulltexts, properties, coverage, verdicts = self._rows(start, run_id)
        delta = await asyncio.to_thread(
            self.db.write, documents, fulltexts, properties, coverage, verdicts,
            {
                'run_id': run_id,
                'stage': start.stage or start.action.value,
                'params': json.dumps(
                    {'property_names': start.property_names,
                     'documents': len(documents), 'fulltexts': len(fulltexts)},
                    ensure_ascii=False),
                'report': json.dumps(start.report, ensure_ascii=False, default=str),
            },
        )
        totals = await asyncio.to_thread(self.db.counts)

        report = WriteReport(
            run_id=run_id,
            stage=start.stage,
            documents=delta['document'],
            fulltexts=delta['fulltext'],
            properties=delta['property'],
            properties_seen=len(properties),
            coverage=len(coverage),
            verdicts=len(verdicts),
            totals=totals,
        )
        await ctx.store.set(LAST_WRITE_KEY, report.model_dump())
        on_progress(1, 1)
        logger.info('write %s: +%d documents, +%d fulltexts, +%d values, %d verdict(s)',
                    run_id, report.documents, report.fulltexts, report.properties,
                    report.verdicts)

        return SQLStoreStopEvent(
            action=Action.WRITE, db_path=self.db_path, write=report
        )

    @staticmethod
    def _rows(
        start: SQLStoreStartEvent, run_id: str
    ) -> tuple[list[dict], list[dict], list[dict], list[dict], list[dict]]:
        """Flatten the three collectors into rows, and derive the coverage ledger."""
        touched = {
            *start.metadata_by_doi, *start.fulltext_by_doi, *start.dataset_by_doi,
            *start.attempted_dois, *start.skipped,
            *(doi for dois in start.attempted_by_property.values() for doi in dois),
        }

        documents = []
        for doi in sorted(touched):
            meta = start.metadata_by_doi.get(doi, {})
            cover_date = meta.get('cover_date') or meta.get('date')
            documents.append({
                'doi': doi,
                'title': meta.get('title') or None,
                'journal': meta.get('journal') or None,
                'publisher': meta.get('publisher') or None,
                'cover_date': cover_date or None,
                'year': _year(cover_date),
                'provider': meta.get('provider') or None,
                'search_query': meta.get('query') or meta.get('search_query') or None,
            })

        fulltexts = [
            {
                'doi': doi,
                'fulltext': body,
                'n_chars': len(body),
                'n_tokens': _count_tokens(body),
                'rewritten': int(start.rewritten),
                'run_id': run_id,
            }
            for doi, body in sorted(start.fulltext_by_doi.items())
        ]

        verified = None if start.verified is None else int(start.verified)
        properties = []
        kept: dict[tuple[str, str], int] = {}
        for doi, dataset in sorted(start.dataset_by_doi.items()):
            for material in getattr(dataset, 'root', []):
                discriminator = _canonical(getattr(material, 'discriminator', {}))
                for entry in material.properties:
                    properties.append({
                        'doi': doi,
                        'material_name': material.material_name,
                        'discriminator': discriminator,
                        'property_name': entry.property_name,
                        'value': float(entry.value),
                        'unit': entry.unit,
                        'verified': verified,
                        'run_id': run_id,
                    })
                    key = (doi, entry.property_name)
                    kept[key] = kept.get(key, 0) + 1

        # the ledger only means anything when the run was asked for named properties
        coverage: list[dict] = []
        asked_by_property = start.attempted_by_property
        if not asked_by_property and start.property_names:
            attempted = start.attempted_dois or sorted(
                {*start.dataset_by_doi, *start.fulltext_by_doi, *start.skipped}
            )
            asked_by_property = {name: attempted for name in start.property_names}
        for name, dois in asked_by_property.items():
            for doi in dois:
                rows_kept = kept.get((doi, name), 0)
                if rows_kept:
                    status, detail = Coverage.OK, None
                elif doi in start.skipped:
                    status, detail = Coverage.FAILED, start.skipped[doi]
                else:
                    status, detail = Coverage.EMPTY, None
                coverage.append({
                    'doi': doi,
                    'property_name': name,
                    'status': status.value,
                    'rows_kept': rows_kept,
                    'detail': detail,
                    'run_id': run_id,
                })

        verdicts = [
            {
                'property_id': int(verdict['property_id']),
                'constraint_name': '_'.join(str(verdict['constraint_name']).lower().split()),
                'verdict': int(bool(verdict['verdict'])),
                'constraint_text': verdict.get('constraint_text'),
                'run_id': run_id,
            }
            for verdict in start.verdicts
        ]

        return documents, fulltexts, properties, coverage, verdicts

    # -- query -------------------------------------------------------------- #

    @staticmethod
    def _parse_plan(answer: str) -> SQLPlan:
        opener, closer = utils.get_schema_delimiters(SQLPlan)
        payload = answer.rsplit(FINAL_MARKER, 1)[-1]
        return SQLPlan.model_validate_json(
            payload[payload.find(opener): payload.rfind(closer) + 1]
        )

    async def _plan_sql(self, request: str, max_rows: int) -> SQLPlan:
        """One guided chat call, retried with the rejection appended.

        A rejection is either the guard refusing the statement or SQLite refusing
        to run it; both come back as text the planner can act on.
        """
        if self.llm is None:
            raise RuntimeError(
                "Settings.planner_llm is unset; set it or pass an explicit 'sql'")

        schema = await asyncio.to_thread(self.db.schema_text)
        vocabulary = await asyncio.to_thread(self.db.vocabulary)
        system = SQL_SYSTEM_PROMPT.format(
            schema=schema,
            vocabulary=json.dumps(vocabulary, ensure_ascii=False, indent=2),
        )
        if self.db.has_fts:
            system += '\n' + FTS_HINT

        messages = [ChatMessage(role=MessageRole.SYSTEM, content=system),
                    ChatMessage(role=MessageRole.USER, content=request)]
        error: Exception | None = None

        for attempt in range(self.sql_retries + 1):
            answer = ''
            try:
                response = await self.llm.achat(messages, extra_body=self.plan_extra_body)
                answer = response.message.content or ''
                plan = self._parse_plan(answer)
                plan.sql = validate_sql(plan.sql)
                # a dry run: LIMIT 0 costs nothing and turns a bad column name
                # into a message the next attempt can read
                await asyncio.to_thread(self.db.read_sql, cap_rows(plan.sql, 0))
                return plan
            except Exception as exc:
                error = exc
                logger.warning('sql attempt %d rejected: %s', attempt + 1, exc)
                if answer:
                    messages.append(ChatMessage(role=MessageRole.ASSISTANT, content=answer))
                messages.append(ChatMessage(role=MessageRole.USER,
                                            content=SQL_RETRY_PROMPT.format(error=exc)))

        raise RuntimeError(f'could not plan a statement for the request: {error}')

    @step
    async def plan_sql(self, ctx: Context, ev: QueryRequestEvent) -> ExecuteEvent:
        start = ev.start
        max_rows = start.max_rows or self.max_rows
        on_progress = self._progress(ctx, Stage.PLAN_SQL)
        on_progress(0, 1)

        if start.sql.strip():
            plan = SQLPlan(sql=validate_sql(start.sql), note='caller-supplied statement')
        else:
            plan = await self._plan_sql(start.request, max_rows)

        on_progress(1, 1)
        logger.info('sql: %s', ' '.join(plan.sql.split())[:200])

        return ExecuteEvent(
            sql=plan.sql,
            params=start.params,
            max_rows=max_rows,
            materialize=start.materialize,
            property_names=start.property_names,
            request=start.request,
            returns=plan.returns,
            note=plan.note,
        )

    @step
    async def execute_sql(self, ctx: Context, ev: ExecuteEvent) -> SQLStoreStopEvent:
        on_progress = self._progress(ctx, Stage.EXECUTE)
        on_progress(0, ev.max_rows)

        frame = await asyncio.to_thread(
            self.db.read_sql, cap_rows(ev.sql, ev.max_rows), ev.params
        )
        truncated = len(frame) > ev.max_rows
        if truncated:
            frame = frame.head(ev.max_rows)
            logger.warning('result capped at %d rows', ev.max_rows)
        on_progress(len(frame), ev.max_rows)

        stop = SQLStoreStopEvent(
            action=Action.QUERY,
            db_path=self.db_path,
            sql=ev.sql,
            note=ev.note,
            frame=frame,
            truncated=truncated,
        )
        if ev.materialize:
            stop.metadata_by_doi = rebuild_metadata(frame)
            stop.fulltext_by_doi = rebuild_fulltexts(frame)
            stop.dataset_by_doi = rebuild_datasets(frame, ev.property_names or None)

        await ctx.store.set(LAST_QUERY_KEY, {
            'request': ev.request, 'sql': ev.sql,
            'rows': len(frame), 'truncated': truncated,
        })
        return stop

    # -- plan --------------------------------------------------------------- #

    @step
    async def plan_work(self, ctx: Context, ev: PlanRequestEvent) -> SQLStoreStopEvent:
        start = ev.start
        names = start.property_names
        on_progress = self._progress(ctx, Stage.SURVEY)
        on_progress(0, len(names) or 1)

        requested = list(dict.fromkeys(start.dois))
        known = await asyncio.to_thread(self.db.known_dois, requested or None)
        known_dois = sorted(known & set(requested)) if requested else sorted(known)
        new_dois = [doi for doi in requested if doi not in known]

        stored = await asyncio.to_thread(self.db.fulltexts, known_dois)
        reusable = sorted(stored)
        needs_fulltext = [doi for doi in known_dois if doi not in stored]

        coverage = await asyncio.to_thread(self.db.coverage, names, known_dois)
        pending_by_property: dict[str, list[str]] = {}
        covered_by_property: dict[str, dict[str, int]] = {}
        for index, name in enumerate(names, 1):
            pending, covered = [], {}
            for doi in reusable:  # only text that exists can be extracted from
                status = coverage.get((doi, name))
                if status is None or start.refresh:
                    pending.append(doi)
                else:
                    covered[status] = covered.get(status, 0) + 1
            pending_by_property[name] = pending
            covered_by_property[name] = covered
            on_progress(index, len(names))

        plan = WorkPlan(
            property_names=names,
            known_dois=known_dois,
            new_dois=new_dois,
            needs_fulltext=needs_fulltext,
            reusable_dois=reusable,
            pending_by_property=pending_by_property,
            covered_by_property=covered_by_property,
        )
        logger.info('plan: %d known, %d new, %d need fulltext, %d pending',
                    len(known_dois), len(new_dois), len(needs_fulltext),
                    len(plan.pending_dois))

        fulltext_by_doi = (
            {doi: stored[doi] for doi in plan.pending_dois}
            if start.include_fulltext else {}
        )
        return SQLStoreStopEvent(
            action=Action.PLAN,
            db_path=self.db_path,
            plan=plan,
            fulltext_by_doi=fulltext_by_doi,
        )


if __name__ == '__main__':
    import argparse
    import os
    import tempfile

    from llama_index.core import Settings

    WIDTH = 96

    cli = argparse.ArgumentParser(
        description='Exercise the store end to end: write two synthetic runs, survey '
                    'what landed, plan the next extraction, run a raw SELECT and '
                    'rebuild the collectors from it. With LLM_API_BASE set, the same '
                    'requests are also planned in natural language.'
    )
    cli.add_argument('--db', default='', help='database file (default: a temporary one)')
    cli.add_argument('--request', action='append', default=[],
                     help='natural-language request; repeatable')
    cli.add_argument('--no-llm', action='store_true', help='skip the text-to-sql part')
    cli.add_argument('--timeout', type=float, default=None, help='workflow timeout')
    cli.add_argument('-v', '--verbose', action='store_true', help='DEBUG logging')
    args = cli.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format='%(asctime)s %(levelname)-7s %(message)s',
        datefmt='%H:%M:%S',
    )
    if not args.verbose:
        for noisy in ('httpx', 'httpcore', 'openai', 'openai._base_client'):
            logging.getLogger(noisy).setLevel(logging.WARNING)

    DEFAULT_REQUESTS = [
        'which papers still have no band gap extracted, and do we have their fulltext?',
        'average band gap per material, only values the verifier kept',
        'give me the fulltext of every paper published after 2021',
    ]

    def configure_settings(db_path: Path) -> None:
        """The one tuning point. Unset keys keep the module defaults."""
        Settings.db_path = db_path
        Settings.max_rows = MAX_ROWS
        if not args.no_llm and os.environ.get('LLM_API_BASE'):
            from llama_index.llms.openai_like import OpenAILike

            from llm_batch import CONTEXT_WINDOW
            # same endpoint as retrieval.py's planner: a chat call at temperature 0
            # whose schema is enforced by guided_json, not by a tool-call parser
            Settings.planner_llm = OpenAILike(
                model=os.environ.get('LLM_MODEL'),
                api_base=os.environ.get('LLM_API_BASE'),
                api_key=os.environ.get('LLM_API_KEY', 'EMPTY'),
                context_window=CONTEXT_WINDOW,
                is_chat_model=True,
                is_function_calling_model=False,
                temperature=0.0,
                timeout=600.0,
            )

    def _rule(title: str) -> None:
        print(f'\n{"=" * WIDTH}\n{title}\n{"=" * WIDTH}')

    def _clip(value: object, width: int) -> str:
        body = ' '.join(str(value or '').split())
        return body if len(body) <= width else body[: width - 1] + '\u2026'

    def synthetic(offset: int, count: int, names: list[str]) -> dict:
        """Two runs' worth of builder output, without calling an llm."""
        dataset_type = create_material_dataset(names)
        metadata, fulltexts, datasets = {}, {}, {}
        for index in range(offset, offset + count):
            doi = f'10.1016/j.demo.{2020 + index % 4}.{index:04d}'
            metadata[doi] = {
                'doi': doi,
                'title': f'Synthetic study {index} of perovskite thin films',
                'journal': 'Journal of Demo Materials',
                'publisher': 'elsevier',
                'cover_date': f'{2020 + index % 4}-0{1 + index % 9}-01',
                'provider': 'scopus' if index % 2 else 'sciencedirect',
            }
            fulltexts[doi] = (
                f'Sample {index}. We measured the properties of MAPbI3 thin films '
                f'annealed at {100 + 10 * index} C. The band gap was '
                f'{1.5 + 0.01 * index:.2f} eV and the stability improved.'
            )
            if index % 3:  # one document in three yields nothing, as in a real run
                datasets[doi] = dataset_type.model_validate([{
                    'material_name': 'MAPbI3',
                    'discriminator': {'annealing_temperature': f'{100 + 10 * index} C'},
                    'properties': [{'property_name': names[0],
                                    'value': round(1.5 + 0.01 * index, 3),
                                    'unit': 'eV'}],
                }])
        return {'metadata_by_doi': metadata, 'fulltext_by_doi': fulltexts,
                'dataset_by_doi': datasets}

    async def run(store: SQLStore, ctx: Context, **kwargs) -> SQLStoreStopEvent:
        start = SQLStoreStartEvent(**kwargs)
        stop = await store.run(start_event=start, ctx=ctx)
        assert isinstance(stop, SQLStoreStopEvent)
        return stop

    async def main() -> int:
        temporary = None
        if args.db:
            db_path = Path(args.db).expanduser()
        else:
            temporary = tempfile.TemporaryDirectory()
            db_path = Path(temporary.name) / 'mining.db'
        configure_settings(db_path)

        store = SQLStore(timeout=args.timeout, verbose=args.verbose)
        ctx = Context(store)
        names = ['band_gap']

        _rule('WRITE  (two runs; the second overlaps the first)')
        for offset, count in ((0, 6), (4, 6)):  # dois 4 and 5 are written twice
            payload = synthetic(offset, count, names)
            stop = await run(store, ctx, action='write', stage='dataset',
                             property_names=names, verified=True, **payload)
            report = stop.write
            print(f'  run {report.run_id}  +{report.documents:>2} documents  '
                  f'+{report.fulltexts:>2} fulltexts  +{report.properties:>2} values  '
                  f'({report.properties_duplicate} duplicate)  '
                  f'coverage {report.coverage}')
        print(f'  totals: {stop.write.totals}')

        _rule('SURVEY  (raw SELECT, no llm)')
        stop = await run(store, ctx, action='query',
                         sql='SELECT doi, year, has_fulltext, n_values, '
                             'attempted_property_names FROM corpus ORDER BY doi')
        for row in stop.frame.itertuples():
            print(f'  {row.doi:<28} {row.year}  text={row.has_fulltext}  '
                  f'values={row.n_values}  attempted={row.attempted_property_names}')

        _rule('PLAN  (a property nobody has extracted yet)')
        stop = await run(store, ctx, action='plan',
                         property_names=['melting point'],  # normalized to melting_point
                         dois=[*stop.frame['doi'], '10.1016/j.demo.never.seen'])
        plan = stop.plan
        print(f'  known         {len(plan.known_dois)}')
        print(f'  new           {plan.new_dois}')
        print(f'  needs text    {plan.needs_fulltext}')
        print(f'  pending       {len(plan.pending_dois)} doi(s) for '
              f'{plan.property_names}')
        print(f'  covered       {plan.covered_by_property}')
        print(f'  fulltext_by_doi handed to DatasetBuilder: {len(stop.fulltext_by_doi)}')

        _rule('PLAN  (band gap: everything is already in the ledger)')
        stop = await run(store, ctx, action='plan', property_names=names)
        print(f'  pending       {len(stop.plan.pending_dois)}')
        print(f'  covered       {stop.plan.covered_by_property}')

        _rule('QUERY -> COLLECTORS  (what CollectorReconstructor used to return)')
        stop = await run(store, ctx, action='query', property_names=names,
                         sql="SELECT doi, title, year, material_name, discriminator, "
                             "property_name, value, unit FROM measurement "
                             "WHERE property_name = 'band_gap' AND value > 1.53")
        print(f'  {stop.rows} row(s), truncated={stop.truncated}')
        print(f'  metadata_by_doi  {len(stop.metadata_by_doi)}')
        print(f'  dataset_by_doi   {len(stop.dataset_by_doi)}')
        first = next(iter(stop.dataset_by_doi.values()), None)
        if first is not None:
            print('\n'.join(f'  {line}' for line in str(first).splitlines()[:6]))

        _rule('QUERY -> FULLTEXTS  (feeds DatasetBuilderStartEvent directly)')
        stop = await run(store, ctx, action='query',
                         sql='SELECT f.doi, f.fulltext FROM fulltext f '
                             'JOIN document d ON d.doi = f.doi WHERE d.year >= 2022')
        print(f'  fulltext_by_doi  {len(stop.fulltext_by_doi)}')
        for doi, body in list(stop.fulltext_by_doi.items())[:3]:
            print(f'    {doi:<28} {_clip(body, 50)}')

        if getattr(Settings, 'planner_llm', None) is not None:
            _rule('TEXT TO SQL  (natural language -> statement -> collectors)')
            for request in args.request or DEFAULT_REQUESTS:
                print(f'\n  request: {request}')
                try:
                    stop = await run(store, ctx, action='query', request=request,
                                     property_names=names)
                except Exception as exc:
                    print(f'    failed: {exc}')
                    continue
                print('\n'.join(f'    {line}' for line in stop.sql.splitlines()))
                print(f'    -> {stop.rows} row(s)  note: {_clip(stop.note, 60)}')
                print(f'    -> metadata {len(stop.metadata_by_doi)}  '
                      f'fulltexts {len(stop.fulltext_by_doi)}  '
                      f'datasets {len(stop.dataset_by_doi)}')
                if stop.rows:
                    print('\n'.join(f'    {line}' for line in
                                    stop.frame.head(3).to_string().splitlines()))
        else:
            _rule('TEXT TO SQL  (skipped)')
            print('  set LLM_API_BASE and LLM_MODEL to plan these statements with an llm')

        print(f'\n  database: {db_path}')
        if temporary is not None:
            temporary.cleanup()
        return 0

    raise SystemExit(asyncio.run(main()))