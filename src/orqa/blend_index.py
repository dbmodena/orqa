"""
BLEND index for the classical discovery pipeline: build it, search it.

Building (``build_blend_index``, the ``index`` step). DuckDB writes BLEND's
index table (``all_tables``: one row per non-empty cell) straight from each
table file, in passes that stream: column aggregates, cleaned cells, the XASH
of each DISTINCT value, then the per-row super key as a ``bit_or``. Peak memory
follows the DuckDB ``memory_limit``, not the table size: BLEND's own
``parse_table`` held a table about 140 times its in-memory size (5.9 GB for a
43 MB NYC frame). The rows are those of ``blend.utils.parse_table`` (checked
cell for cell on NYC and UK tables), with these deliberate differences:

- Aliases. Tables are indexed as ``t000000``, ``t000001``, ... and columns by
  position, so no table id or column label ever reaches BLEND's SQL or Polars
  expressions. ``aliases.json`` next to the index maps both back. This is what
  makes UUID ids (BLEND's id check rejected most UK tables) and labels such as
  ``*``, ``^code$`` or ``bl_row_index`` (which BLEND silently failed to index)
  safe.
- Apostrophes are removed from cell values. BLEND's query SQL removes them
  from query values, so a value with an apostrophe could never match.
- Only tables discovery can use are indexed: at most ``limit_to_n_columns``
  columns and at least one row, as in the semantic pipeline.
- No primary key; an ART index on ``cell_value`` when ``create_value_index``.

Searching (``BlendSearch``). The four searches discovery runs, with results
translated back to real table ids and column labels. Query values are cleaned
by the same SQL as the index. Single-column join, union and join-correlation
run BLEND's SQL with the query values joined from a registered Arrow table
instead of spelled out as ``IN ('...', ...)`` text (which grows with the
column). Multi-column join runs BLEND's own MATE seeker on an aliased,
pre-cleaned frame, over this module's DuckDB connection.
"""

from __future__ import annotations

import itertools
import json
import logging
import os
import threading
import time
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path
from typing import Callable, Iterable, Optional, TypeVar

import duckdb
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq
from tqdm import tqdm

from conf import OrQAConfig

from .utils import dataset_index_shape, pl_read_dataset, remove_file_extension
from .utils.memory_guard import InsufficientMemoryError, check_load

logger = logging.getLogger(__name__)

MANIFEST_NAME = "aliases.json"
MANIFEST_VERSION = 1
INDEX_TABLE = "all_tables"

# DuckDB types a parquet column may have for the streaming path; any other
# type goes through Polars first (see ``textualize``), as the query side does.
_INTEGER_TYPES = {
    "TINYINT", "SMALLINT", "INTEGER", "BIGINT", "HUGEINT",
    "UTINYINT", "USMALLINT", "UINTEGER", "UBIGINT", "UHUGEINT",
}
_FLOAT_TYPES = {"FLOAT", "DOUBLE"}
_STREAMABLE_TYPES = _INTEGER_TYPES | _FLOAT_TYPES | {"BOOLEAN", "VARCHAR"}
_POLARS_KEPT_TYPES = (
    pl.Int8, pl.Int16, pl.Int32, pl.Int64,
    pl.UInt8, pl.UInt16, pl.UInt32, pl.UInt64,
    pl.Float32, pl.Float64, pl.Boolean, pl.String,
)

# Whitespace stripped around a value: what Polars' ``strip_chars()`` (Rust's
# ``char::is_whitespace``) strips, in RE2 syntax. DuckDB's ``trim`` strips
# spaces only.
_WS = r"[\t\n\x{0B}\f\r\x{85}\p{Z}]"
_M64 = (1 << 64) - 1

T = TypeVar("T")


# ── Cleaning: one SQL definition for the index and the queries ───────────────


@dataclass(frozen=True)
class CleanSettings:
    """How a cell becomes an index token. Stored in the manifest, so a search
    refuses an index built with different settings."""

    lowercase: bool
    replace_whitespaces: bool
    bad_tokens: tuple[str, ...]
    max_cell_length: Optional[int]
    xash_size: int
    strip_apostrophes: bool = True

    @classmethod
    def from_config(cls, cfg: OrQAConfig) -> "CleanSettings":
        opts = cfg.blend_opts
        if opts is None:
            raise ValueError(
                "The BLEND index needs the workflow yaml's `blend` block "
                "(clean_args, xash_size, max_cell_length)."
            )
        args = dict(opts.clean_args or {})
        # BLEND's index-side defaults (blend.utils._clean).
        filter_bad = args.get("filter_bad_tokens", True)
        bad = tuple(args.get("bad_tokens") or ("nan", "null", "none")) if filter_bad else ()
        xash = int(opts.xash_size)
        if xash not in (-1, 64, 128):
            raise ValueError(
                f"blend.xash_size must be 64, 128 or -1 (no multi-column join), got {xash}: "
                "BLEND stores the super key in 16 bytes"
            )
        length = opts.max_cell_length
        if length is not None and int(length) <= 0:
            raise ValueError("blend.max_cell_length must be positive or null")
        return cls(
            lowercase=bool(args.get("lowercase", True)),
            replace_whitespaces=bool(args.get("replace_whitespaces", True)),
            bad_tokens=tuple(sorted({str(t) for t in bad})),
            max_cell_length=int(length) if length is not None else None,
            xash_size=xash,
        )


def _sql_str(value) -> str:
    return "'" + str(value).replace("'", "''") + "'"


def cleaned_sql(expr: str, s: CleanSettings) -> str:
    """SQL for BLEND's cleaning of one value: text, lowercase, tab/newline to
    space, whitespace stripped at both ends (``blend.utils._clean``)."""
    v = f"CAST({expr} AS VARCHAR)"
    if s.lowercase:
        v = f"lower({v})"
    if s.replace_whitespaces:
        v = f"regexp_replace({v}, '[\\t\\n\\r]', ' ', 'g')"
        v = f"regexp_replace({v}, '^{_WS}+|{_WS}+$', '', 'g')"
    return v


def token_sql(expr: str, s: CleanSettings) -> str:
    """SQL for the token a cell is indexed (and searched) under: the cleaned
    value, '' for a bad token, apostrophes removed, truncated. NULL stays NULL;
    callers drop NULL and ''."""
    cleaned = cleaned_sql(expr, s)
    out = cleaned
    if s.strip_apostrophes:
        out = f"replace({out}, '''', '')"
    if s.max_cell_length:
        out = f"left({out}, {s.max_cell_length})"
    if s.bad_tokens:
        bad = ", ".join(_sql_str(t) for t in s.bad_tokens)
        out = f"CASE WHEN {cleaned} IN ({bad}) THEN '' ELSE {out} END"
    return out


def textualize(df: pl.DataFrame) -> pl.DataFrame:
    """Columns DuckDB casts to text exactly as Polars does (integers, floats,
    booleans, strings) are kept; any other type is turned into text by Polars.
    Used on both sides (index and queries), so both agree. Run it on an
    ``aliased`` frame: ``pl.col`` reads a label such as ``*`` or ``^d$`` as a
    wildcard or a regex."""
    exprs = []
    for name, dtype in df.schema.items():
        if isinstance(dtype, _POLARS_KEPT_TYPES):
            continue
        if dtype == pl.Null or dtype.is_temporal() or dtype.is_decimal() or dtype == pl.Categorical or dtype == pl.Enum:
            exprs.append(pl.col(name).cast(pl.String))
        else:  # nested and other types: Python's text form
            exprs.append(
                pl.col(name).map_elements(lambda v: None if v is None else str(v), return_dtype=pl.String)
            )
    return df.with_columns(exprs) if exprs else df


def aliased(df: pl.DataFrame) -> pl.DataFrame:
    """The frame with its columns renamed ``c0, c1, ...`` by position."""
    return df.rename({c: f"c{i}" for i, c in enumerate(df.columns)})


def connect(path: Path, opts, *, read_only: bool, temp_directory: Path) -> duckdb.DuckDBPyConnection:
    temp_directory.mkdir(parents=True, exist_ok=True)
    config = {
        "memory_limit": str(opts.duckdb_memory_limit),
        "threads": int(opts.duckdb_threads),
        "temp_directory": str(temp_directory),
    }
    if not read_only:
        config["preserve_insertion_order"] = False
    return duckdb.connect(str(path), read_only=read_only, config=config)


def temp_directory_for(cfg: OrQAConfig) -> Path:
    configured = cfg.blend_opts.duckdb_temp_directory
    return Path(configured) if configured else cfg.indexing.index_folder_path / "duckdb_tmp"


# ── Building ─────────────────────────────────────────────────────────────────


def _register_xash(con: duckdb.DuckDBPyConnection, xash_size: int) -> None:
    from blend.utils import calculate_xash

    @lru_cache(maxsize=1 << 16)
    def xash(value: str) -> int:
        return calculate_xash(value, xash_size)

    def hi(values: pa.Array) -> pa.Array:
        return pa.array([None if v is None else xash(v) >> 64 for v in values.to_pylist()], pa.uint64())

    def lo(values: pa.Array) -> pa.Array:
        return pa.array([None if v is None else xash(v) & _M64 for v in values.to_pylist()], pa.uint64())

    ubigint, varchar = duckdb.sqltype("UBIGINT"), duckdb.sqltype("VARCHAR")
    con.create_function("orqa_xash_hi", hi, [varchar], ubigint, type="arrow", side_effects=False)
    con.create_function("orqa_xash_lo", lo, [varchar], ubigint, type="arrow", side_effects=False)


def _source_relation(con, path: Path, read_opts: dict) -> tuple[str, list[str], list[str], Optional[str]]:
    """The table as a SQL relation with columns ``c0..cN-1`` and ``rn`` (row
    number), its original labels, its DuckDB types, and the name of a
    registered view to drop afterwards (``None`` for a streamed parquet file)."""
    if path.suffix == ".parquet":
        labels = list(pq.read_schema(path).names)
        types = [row[1] for row in con.execute(
            f"DESCRIBE SELECT * FROM read_parquet({_sql_str(path)})"
        ).fetchall()]
        if len(types) == len(labels) and all(t in _STREAMABLE_TYPES for t in types):
            names = ", ".join([f"c{i}" for i in range(len(labels))] + ["rn"])
            return (
                f"read_parquet({_sql_str(path)}, file_row_number=true) AS src({names})",
                labels,
                types,
                None,
            )
    # CSV, or a parquet column type DuckDB and Polars turn into different text:
    # read with OrQA's reader, like the query side.
    check_load(path)
    df = pl_read_dataset(path, read_opts)
    labels = list(df.columns)
    frame = textualize(aliased(df)).with_row_index("rn")
    view = "orqa_src"
    con.register(view, frame.to_arrow())
    types = [row[1] for row in con.execute(f"DESCRIBE SELECT * FROM {view}").fetchall()][1:]
    cols = ", ".join([f"c{i}" for i in range(len(labels))] + ["rn"])
    return f"(SELECT {cols} FROM {view}) AS src", labels, types, view


def _ingest_table(con, path: Path, alias: str, s: CleanSettings, read_opts: dict) -> list[str]:
    """Write one table's index rows; returns its kept column labels in
    ``column_id`` order (empty when nothing was indexed)."""
    relation, labels, types, view = _source_relation(con, path, read_opts)
    try:
        n = len(labels)
        numeric = [i for i in range(n) if types[i] in _INTEGER_TYPES or types[i] in _FLOAT_TYPES]
        # Pass 1: non-null counts (all-null columns are dropped, as BLEND
        # does) and the mean of each numeric column (the quadrant).
        aggs = [f"count(c{i})" for i in range(n)] + [f"avg(c{i})" for i in numeric]
        row = con.execute(f"SELECT {', '.join(aggs)} FROM {relation}").fetchone() if aggs else ()
        kept = [i for i in range(n) if row[i] > 0]
        if not kept:
            return []
        means = dict(zip(numeric, row[n:]))

        # Pass 2: one scan per kept column (parquet is columnar: each column
        # is read once); column ids are positions among the kept columns.
        parts = []
        for column_id, i in enumerate(kept):
            mean = means.get(i)
            quadrant = (
                f"(c{i} >= CAST({_sql_str(repr(float(mean)))} AS DOUBLE))"
                if i in means and mean is not None
                else "NULL::BOOLEAN"
            )
            parts.append(
                f"SELECT rn::UINTEGER AS row_id, {column_id}::UINTEGER AS column_id, "
                f"{quadrant} AS quadrant, {token_sql(f'c{i}', s)} AS cell_value FROM {relation}"
            )
        con.execute("DROP TABLE IF EXISTS orqa_cells")
        con.execute(
            "CREATE TEMP TABLE orqa_cells AS SELECT * FROM ("
            + " UNION ALL ".join(parts)
            + ") WHERE cell_value IS NOT NULL AND cell_value <> ''"
        )

        # Passes 3-4: XASH once per distinct value, super key = OR per row,
        # stored as BLEND does (16 bytes, big-endian; one zero byte without).
        if s.xash_size > 0:
            con.execute(
                "CREATE OR REPLACE TEMP TABLE orqa_xash AS SELECT v, orqa_xash_hi(v) AS hi, "
                "orqa_xash_lo(v) AS lo FROM (SELECT DISTINCT cell_value AS v FROM orqa_cells)"
            )
            con.execute(f"""
                INSERT INTO {INDEX_TABLE}
                WITH sk AS (
                    SELECT row_id, bit_or(hi) AS hi, bit_or(lo) AS lo
                    FROM orqa_cells JOIN orqa_xash ON cell_value = v GROUP BY row_id
                )
                SELECT {_sql_str(alias)}, column_id, row_id, quadrant, cell_value,
                       from_hex(printf('%016x%016x', sk.hi, sk.lo))
                FROM orqa_cells JOIN sk USING (row_id)""")
            con.execute("DROP TABLE orqa_xash")
        else:
            con.execute(f"""
                INSERT INTO {INDEX_TABLE}
                SELECT {_sql_str(alias)}, column_id, row_id, quadrant, cell_value, '\\x00'::BLOB
                FROM orqa_cells""")
        con.execute("DROP TABLE orqa_cells")
        return [labels[i] for i in kept]
    finally:
        if view is not None:
            con.unregister(view)


def _indexable_tables(cfg: OrQAConfig) -> tuple[list[Path], dict[str, str]]:
    """Tables discovery can use (as in the semantic pipeline's index): at most
    ``limit_to_n_columns`` columns and at least one row."""
    max_columns = cfg.candidates_discovery.limit_to_n_columns
    usable, skipped = [], {}
    paths = sorted(cfg.datasets_path.glob(f"*.{cfg.datasets_format}"))
    for path in tqdm(paths, desc="Checking table shapes"):
        try:
            n_columns, has_rows = dataset_index_shape(path, cfg.polars_opts.scan)
        except Exception as exc:  # noqa: BLE001 — an unreadable file is skipped
            skipped[path.stem] = f"unreadable: {exc}"
            continue
        if n_columns == 0 or not has_rows:
            skipped[path.stem] = "empty"
        elif n_columns > max_columns:
            skipped[path.stem] = f"{n_columns} columns > limit_to_n_columns {max_columns}"
        else:
            usable.append(path)
    return usable, skipped


def build_blend_index(cfg: OrQAConfig) -> dict:
    """Build the BLEND index of every usable table; returns the manifest."""
    s = CleanSettings.from_config(cfg)
    folder = cfg.indexing.index_folder_path
    folder.mkdir(parents=True, exist_ok=True)
    final_path = cfg.indexing.index_database_path
    building = final_path.with_name(final_path.stem + ".building" + final_path.suffix)
    for stale in (building, Path(str(building) + ".wal")):
        stale.unlink(missing_ok=True)

    tables, skipped = _indexable_tables(cfg)
    print(f"Indexing {len(tables)} tables ({len(skipped)} skipped: empty, too wide or unreadable)")

    con = connect(building, cfg.blend_opts, read_only=False, temp_directory=temp_directory_for(cfg))
    started = time.time()
    entries: dict[str, dict] = {}
    try:
        con.execute(f"""CREATE TABLE {INDEX_TABLE} (
            table_id VARCHAR, column_id UINTEGER, row_id UINTEGER,
            quadrant BOOLEAN, cell_value VARCHAR, super_key BLOB)""")
        if s.xash_size > 0:
            _register_xash(con, s.xash_size)
        aliases = (f"t{n:06d}" for n in itertools.count())
        for path in tqdm(tables, desc="Indexing tables"):
            table_id = remove_file_extension(path.name)
            alias = next(aliases)
            try:
                columns = _ingest_table(con, path, alias, s, cfg.polars_opts.read)
            except InsufficientMemoryError as exc:
                skipped[table_id] = f"not enough memory: {exc}"
                continue
            except Exception as exc:  # noqa: BLE001 — one bad table never stops the index
                logger.warning("BLEND index: %s failed: %s", table_id, exc)
                skipped[table_id] = f"failed: {exc}"
                continue
            if columns:
                entries[alias] = {"table_id": table_id, "columns": columns}
            else:
                skipped[table_id] = "no non-null column"
        ingest_seconds = time.time() - started
        if cfg.blend_opts.create_value_index:
            # DuckDB builds an ART index in memory: on ~300M cells it did not
            # fit in an 8 GB memory_limit. A failed build leaves the table as
            # it was, so the index is kept without it rather than lost.
            print("Creating the cell_value index...")
            try:
                con.execute(f"CREATE INDEX cell_value_idx ON {INDEX_TABLE} (cell_value)")
            except duckdb.Error as exc:
                logger.warning("BLEND index: cell_value index not created (%s); searches scan instead", exc)
                print(f"cell_value index not created ({type(exc).__name__}); the index is kept without it")
        n_cells = con.execute(f"SELECT count(*) FROM {INDEX_TABLE}").fetchone()[0]
        con.execute("CHECKPOINT")
    finally:
        con.close()

    os.replace(building, final_path)
    Path(str(final_path) + ".wal").unlink(missing_ok=True)
    manifest = {
        "version": MANIFEST_VERSION,
        "settings": asdict(s),
        "tables": entries,
        "skipped": skipped,
    }
    manifest_path = folder / MANIFEST_NAME
    tmp = manifest_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(manifest))
    os.replace(tmp, manifest_path)
    print(
        f"BLEND index: {len(entries)} tables, {n_cells:,} cells, "
        f"{final_path.stat().st_size / 1e9:.2f} GB, {time.time() - started:.0f} s "
        f"(ingestion {ingest_seconds:.0f} s); {len(skipped)} tables skipped"
    )
    return manifest


# ── Searching ────────────────────────────────────────────────────────────────


class BlendSearch:
    """BLEND's searches over an index built by ``build_blend_index``, returning
    real table ids and column labels."""

    def __init__(self, cfg: OrQAConfig):
        from blend import BLEND

        self.settings = CleanSettings.from_config(cfg)
        folder = cfg.indexing.index_folder_path
        manifest_path = folder / MANIFEST_NAME
        db_path = cfg.indexing.index_database_path
        if not manifest_path.exists() or not db_path.exists():
            raise FileNotFoundError(
                f"No BLEND index at {folder} (or it predates aliasing): run the `index` step first"
            )
        manifest = json.loads(manifest_path.read_text())
        built = manifest.get("settings") or {}
        if manifest.get("version") != MANIFEST_VERSION or CleanSettings(**{
            **built, "bad_tokens": tuple(built.get("bad_tokens", ()))
        }) != self.settings:
            raise ValueError(
                f"The BLEND index at {folder} was built with other settings than the workflow "
                "yaml's `blend` block: rebuild it with the `index` step"
            )
        self._tables: dict[str, dict] = manifest["tables"]
        self._alias_of = {entry["table_id"]: alias for alias, entry in self._tables.items()}
        self.con = connect(db_path, cfg.blend_opts, read_only=True, temp_directory=temp_directory_for(cfg))
        self._names = (f"orqa_q{n}" for n in itertools.count())
        # The table set ``join_tables`` is restricted to, registered once.
        self._allowed_ids: Optional[frozenset] = None
        self._allowed_view: Optional[str] = None

        # BLEND's MATE seeker (multi-column join) runs over this connection,
        # with its memory limit, instead of opening default ones per query.
        self._blend = BLEND(
            db_path,
            clean_args=dict(cfg.blend_opts.clean_args or {}),
            xash_size=max(self.settings.xash_size, 64),
            max_cell_length=self.settings.max_cell_length,
        )
        handler = self._blend.db_handler

        def fetchall(query: str):
            query = handler.clean_query(query).replace("TO_BITSTRING(super_key)", "super_key")
            return self.con.execute(query).fetchall()

        def fetchyield(query: str, params=None):
            query = handler.clean_query(query).replace("TO_BITSTRING(super_key)", "super_key")
            cursor = self.con.execute(query, params)
            while rows := cursor.fetchmany(500):
                yield from rows

        handler.execute_and_fetchall = fetchall
        handler.execute_and_fetchyield = fetchyield

    # -- helpers ---------------------------------------------------------

    def close(self) -> None:
        self.con.close()

    def table_ids(self) -> set[str]:
        """Real ids of the indexed tables."""
        return set(self._alias_of)

    @property
    def supports_multi_join(self) -> bool:
        return self.settings.xash_size > 0

    def _table(self, alias: str) -> Optional[dict]:
        entry = self._tables.get(alias)
        if entry is None:
            logger.warning("BLEND index returned unknown table alias %s", alias)
        return entry

    def _with_timeout(self, seconds: Optional[float], run: Callable[[], T]) -> T:
        """Run with a deadline: the connection's query is interrupted."""
        if not seconds:
            return run()
        timer = threading.Timer(seconds, self.con.interrupt)
        timer.start()
        try:
            return run()
        except duckdb.InterruptException as exc:
            raise TimeoutError(f"BLEND search exceeded {seconds} s") from exc
        finally:
            timer.cancel()

    def _registered(self, df: pl.DataFrame) -> str:
        name = next(self._names)
        self.con.register(name, textualize(aliased(df)).to_arrow())
        return name

    def _token(self, column: str) -> str:
        return token_sql(column, self.settings)

    def _allowed(self, table_ids: Iterable[str]) -> str:
        """Name of a registered view holding the aliases of ``table_ids``;
        registered again only when the set changes."""
        key = frozenset(table_ids)
        if key != self._allowed_ids:
            if self._allowed_view is not None:
                self.con.unregister(self._allowed_view)
            aliases = sorted(self._alias_of[t] for t in key if t in self._alias_of)
            self._allowed_view = next(self._names)
            self.con.register(self._allowed_view, pl.DataFrame({"alias": aliases}, schema={"alias": pl.String}).to_arrow())
            self._allowed_ids = key
        return self._allowed_view

    # -- searches --------------------------------------------------------

    def single_join(self, values: pl.Series, k: int, timeout: Optional[float] = None) -> list[tuple[str, str, int]]:
        """Tables with a column sharing the most distinct values with ``values``:
        ``(table_id, column_label, overlap)``."""
        name = self._registered(values.to_frame())
        try:
            rows = self._with_timeout(timeout, lambda: self.con.execute(f"""
                WITH qv AS (SELECT DISTINCT {self._token('c0')} AS v FROM {name})
                SELECT table_id, column_id, COUNT(DISTINCT cell_value) AS n
                FROM {INDEX_TABLE}
                WHERE cell_value IN (SELECT v FROM qv WHERE v IS NOT NULL AND v <> '')
                GROUP BY table_id, column_id
                ORDER BY n DESC, table_id, column_id
                LIMIT {int(k)}""").fetchall())
        finally:
            self.con.unregister(name)
        out = []
        for alias, column_id, n in rows:
            entry = self._table(alias)
            if entry:
                out.append((entry["table_id"], entry["columns"][column_id], int(n)))
        return out

    def join_tables(
        self,
        values: pl.Series,
        k: int,
        exclude: Iterable[str] = (),
        allowed: Optional[Iterable[str]] = None,
        timeout: Optional[float] = None,
    ) -> list[tuple[str, str, int]]:
        """The ``k`` TABLES whose best column shares the most distinct values
        with ``values``: ``(table_id, best column_label, overlap)``, best first,
        one entry per table.

        ``single_join`` (BLEND's own search) ranks (table, column) hits, so one
        table can take several of its k places, and so can the query table
        itself. Here a place is a table, as the OrQA paper describes the
        search (each seed column returns K candidate tables): the tables in
        ``exclude`` (the query table) and outside ``allowed`` (when given)
        take no place. Ties: by table, then column, as ``single_join``."""
        name = self._registered(values.to_frame())
        conditions = ["cell_value IN (SELECT v FROM qv WHERE v IS NOT NULL AND v <> '')"]
        excluded = sorted(self._alias_of[t] for t in exclude if t in self._alias_of)
        if excluded:
            conditions.append(f"table_id NOT IN ({', '.join(_sql_str(a) for a in excluded)})")
        if allowed is not None:
            conditions.append(f"table_id IN (SELECT alias FROM {self._allowed(allowed)})")
        try:
            rows = self._with_timeout(timeout, lambda: self.con.execute(f"""
                WITH qv AS (SELECT DISTINCT {self._token('c0')} AS v FROM {name}),
                hits AS (
                    SELECT table_id, column_id, COUNT(DISTINCT cell_value) AS n
                    FROM {INDEX_TABLE}
                    WHERE {' AND '.join(conditions)}
                    GROUP BY table_id, column_id
                ),
                best AS (
                    SELECT table_id, column_id, n,
                           row_number() OVER (PARTITION BY table_id ORDER BY n DESC, column_id) AS place
                    FROM hits
                )
                SELECT table_id, column_id, n FROM best WHERE place = 1
                ORDER BY n DESC, table_id, column_id
                LIMIT {int(k)}""").fetchall())
        finally:
            self.con.unregister(name)
        out = []
        for alias, column_id, n in rows:
            entry = self._table(alias)
            if entry:
                out.append((entry["table_id"], entry["columns"][column_id], int(n)))
        return out

    def union(self, df: pl.DataFrame, k: int, timeout: Optional[float] = None) -> list[str]:
        """BLEND's union search: a single-column search (top ``10 k``) per query
        column, tables ranked by how many of those searches return them."""
        if df.width == 0:
            return []
        name = self._registered(df)
        per_column = " UNION ALL ".join(
            f"SELECT {i} AS col, {self._token(f'c{i}')} AS v FROM {name}" for i in range(df.width)
        )
        try:
            rows = self._with_timeout(timeout, lambda: self.con.execute(f"""
                WITH qv AS (
                    SELECT DISTINCT col, v FROM ({per_column}) WHERE v IS NOT NULL AND v <> ''
                ),
                hits AS (
                    SELECT qv.col, a.table_id, a.column_id, COUNT(DISTINCT a.cell_value) AS n
                    FROM {INDEX_TABLE} a JOIN qv ON a.cell_value = qv.v
                    GROUP BY qv.col, a.table_id, a.column_id
                ),
                ranked AS (
                    SELECT table_id, row_number() OVER (
                        PARTITION BY col ORDER BY n DESC, table_id, column_id) AS r
                    FROM hits
                )
                SELECT table_id FROM ranked WHERE r <= {int(k) * 10}
                GROUP BY table_id ORDER BY count(*) DESC, table_id
                LIMIT {int(k)}""").fetchall())
        finally:
            self.con.unregister(name)
        return [entry["table_id"] for (alias,) in rows if (entry := self._table(alias))]

    def correlation(
        self, keys: pl.Series, targets: pl.Series, k: int, hash_size: int, timeout: Optional[float] = None
    ) -> list[tuple[str, str, str, float]]:
        """BLEND's join-correlation search (QCR sketch over the first
        ``hash_size`` rows of each table): ``(table_id, key_label,
        target_label, qcr)``."""
        frame = pl.DataFrame({"key": keys, "target": targets.cast(pl.Float64, strict=False)})
        name = self._registered(frame)
        h = int(hash_size)
        try:
            rows = self._with_timeout(timeout, lambda: self.con.execute(f"""
                WITH src AS (
                    SELECT coalesce({self._token('c0')}, '') AS v, c1 AS t FROM {name} WHERE c1 IS NOT NULL
                ),
                grouped AS (SELECT v, avg(t) AS t FROM src GROUP BY v),
                qv AS (SELECT v, t >= (SELECT avg(t) FROM grouped) AS flag FROM grouped)
                SELECT table_id, catcol, numcol, qcr
                FROM (
                    SELECT table_id, catcol, numcol,
                        (2 * SUM((flag = quadrant)::INT) - COUNT(*)) AS score,
                        (2 * SUM((flag = quadrant)::INT) - COUNT(*)) / COUNT(*) AS qcr
                    FROM (
                        SELECT categorical.cell_value, categorical.table_id,
                            categorical.column_id AS catcol, numerical.column_id AS numcol,
                            any_value(categorical.flag) AS flag,
                            SUM(numerical.quadrant::INT) / COUNT(*) > 0.5 AS quadrant,
                            COUNT(DISTINCT numerical.cell_value) AS num_unique,
                            MIN(numerical.cell_value) AS any_cellvalue
                        FROM (
                            SELECT a.table_id, a.row_id, a.column_id, a.cell_value, qv.flag
                            FROM {INDEX_TABLE} a JOIN qv ON a.cell_value = qv.v
                            WHERE a.row_id < {h}
                        ) categorical
                        JOIN (
                            SELECT table_id, row_id, column_id, cell_value, quadrant
                            FROM {INDEX_TABLE} WHERE row_id < {h} AND quadrant IS NOT NULL
                        ) numerical
                        ON categorical.table_id = numerical.table_id AND categorical.row_id = numerical.row_id
                        GROUP BY categorical.table_id, categorical.column_id, numerical.column_id, categorical.cell_value
                    ) grouped_cellvalues
                    GROUP BY table_id, catcol, numcol
                    HAVING COUNT(*) > 1 AND (COUNT(DISTINCT any_cellvalue) > 1 OR SUM(num_unique) > COUNT(*))
                ) scores
                WHERE catcol != numcol
                ORDER BY ABS(score) DESC, table_id, catcol, numcol
                LIMIT {int(k)}""").fetchall())
        finally:
            self.con.unregister(name)
        out = []
        for alias, key_id, target_id, qcr in rows:
            entry = self._table(alias)
            if entry:
                out.append((entry["table_id"], entry["columns"][key_id], entry["columns"][target_id], float(qcr)))
        return out

    def multi_join(self, df: pl.DataFrame, k: int, timeout: Optional[float] = None) -> list[tuple[str, list[str], float]]:
        """BLEND's MATE multi-column join search: ``(table_id, [column_labels],
        score)``, labels in the query's column order."""
        if not self.supports_multi_join:
            raise RuntimeError("multi-column join needs blend.xash_size 64 or 128")
        name = self._registered(df)
        try:
            cleaned = self.con.execute(
                "SELECT " + ", ".join(
                    f"coalesce({self._token(f'c{i}')}, '') AS c{i}" for i in range(df.width)
                ) + f" FROM {name}"
            ).pl()
        finally:
            self.con.unregister(name)
        rows = self._with_timeout(
            timeout, lambda: self._blend.multi_column_join_search(cleaned, int(k), clean=False)
        )
        out = []
        for alias, column_ids, score in rows:
            entry = self._table(alias)
            if entry:
                out.append((entry["table_id"], [entry["columns"][c] for c in column_ids], float(score)))
        return out
