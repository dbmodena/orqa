"""The column value index: BLEND's join search without one row per cell.

BLEND's index (``orqa.blend_index``) stores one row per cell because BLEND
serves six searches, two of which need row positions (correlation,
multi-column join). OrQA uses one: single-column join search, which counts
the DISTINCT tokens a query column shares with each indexed column. So this
index stores, per column, each distinct token once, with the number of rows
holding it:

    t (table number), col (column position among the kept columns),
    h (``md5_number_lower`` of the BLEND token), n (rows)

Tokens are BLEND's exactly (``blend_index.token_sql`` over the same source
relation), so ``ValueSearch.join_tables`` returns what
``BlendSearch.join_tables`` returns on the cell index of the same tables
(``experiments/blend_streaming/check_value_index.py``); a 64-bit hash
collision between two compared columns has probability ~n1*n2/2**64. On NYC
the distinct (column, token) pairs are 6.2% of the cells (blend_revival.md
7.5): ~21 GB instead of ~1 TB.

The build also records per-column facts (kind, rows, non-null, distinct
tokens, row-number flag), which the search uses to leave row-number columns
out on the partner side (``blend.exclude_row_number_partners``).

Layout under ``<index folder>/value_index/``: ``tables/<alias>.parquet``
(one zstd parquet per table, sorted by column then hash), ``facts/<alias>.json``
(written with it, so a build resumes table by table), ``manifest.json``.
Tables are built in child processes, a batch each: DuckDB 1.5.5 segfaulted
once in a long-lived build process, and a crash then costs one table (logged
as skipped), not the build.
"""

from __future__ import annotations

import json
import logging
import multiprocessing as mp
import os
import threading
import time
from dataclasses import asdict
from pathlib import Path
from typing import Iterable, Optional

import duckdb
import numpy as np
import polars as pl
import pyarrow.parquet as pq

from conf import OrQAConfig

from .blend_index import (
    _FLOAT_TYPES,
    _INTEGER_TYPES,
    _STREAMABLE_TYPES,
    CleanSettings,
    _indexable_tables,
    _sql_str,
    aliased,
    textualize,
    token_sql,
)
from .utils import pl_read_dataset, remove_file_extension
from .utils.memory_guard import InsufficientMemoryError, check_load

logger = logging.getLogger(__name__)

VERSION = 1
FOLDER = "value_index"
# Tables a build child handles before it is replaced by a fresh process.
BATCH = 200
# Row-number test (``is_record_number``) only on numeric columns with at least
# this many values, all distinct (the statistics' own minimum).
_ROW_NUMBER_MIN = 20


def index_folder(cfg: OrQAConfig) -> Path:
    return cfg.indexing.index_folder_path / FOLDER


def _connect(opts, temp_directory: Path) -> duckdb.DuckDBPyConnection:
    temp_directory.mkdir(parents=True, exist_ok=True)
    return duckdb.connect(config={
        "memory_limit": str(opts.duckdb_memory_limit),
        "threads": int(opts.duckdb_threads),
        "temp_directory": str(temp_directory),
        "preserve_insertion_order": False,
    })


def _kind_of_duckdb(t: str) -> str:
    if t in _INTEGER_TYPES or t in _FLOAT_TYPES or t.startswith("DECIMAL"):
        return "number"
    if t == "BOOLEAN":
        return "bool"
    if t.startswith(("DATE", "TIME")):
        return "date"
    return "text"


def _kind_of_polars(dtype: pl.DataType) -> str:
    if dtype == pl.Boolean:
        return "bool"
    if dtype.is_numeric():
        return "number"
    if dtype.is_temporal():
        return "date"
    return "text"


def _source(con, path: Path, read_opts: dict):
    """The table as a relation with columns c0..cN-1 (``blend_index``'s own
    rule: streamed parquet, or OrQA's reader + ``textualize`` for CSV and
    other column types), its labels, each column's kind, and the view to
    drop afterwards."""
    if path.suffix == ".parquet":
        labels = list(pq.read_schema(path).names)
        types = [row[1] for row in con.execute(f"DESCRIBE SELECT * FROM read_parquet({_sql_str(path)})").fetchall()]
        if len(types) == len(labels) and all(t in _STREAMABLE_TYPES for t in types):
            names = ", ".join(f"c{i}" for i in range(len(labels)))
            return (f"read_parquet({_sql_str(path)}) AS src({names})", labels,
                    [_kind_of_duckdb(t) for t in types], types, None)
    check_load(path)
    df = pl_read_dataset(path, read_opts)
    labels = list(df.columns)
    kinds = [_kind_of_polars(dtype) for dtype in df.schema.values()]
    frame = textualize(aliased(df))
    view = "orqa_vsrc"
    con.register(view, frame.to_arrow())
    types = [row[1] for row in con.execute(f"DESCRIBE SELECT * FROM {view}").fetchall()]
    return f"{view} AS src", labels, kinds, types, view


def _row_number(con, relation: str, i: int) -> bool:
    from .discovery.nominators import is_record_number

    values = con.execute(f"SELECT DISTINCT c{i} FROM {relation} WHERE c{i} IS NOT NULL").fetchnumpy()[f"c{i}"]
    return bool(is_record_number(pl.Series(np.asarray(values))))


def _build_table(con, path: Path, number: int, s: CleanSettings, read_opts: dict, out: Path) -> dict:
    """Write one table's entries; returns its facts."""
    relation, labels, kinds, types, view = _source(con, path, read_opts)
    try:
        n = len(labels)
        aggs = [f"count(c{i})" for i in range(n)]
        numeric = [i for i in range(n) if types[i] in _INTEGER_TYPES or types[i] in _FLOAT_TYPES]
        aggs += [f"count(DISTINCT c{i})" for i in numeric]
        row = con.execute(f"SELECT count(*), {', '.join(aggs)} FROM {relation}").fetchone()
        rows, nonnull = row[0], list(row[1:n + 1])
        distinct_raw = dict(zip(numeric, row[n + 1:]))
        kept = [i for i in range(n) if nonnull[i] > 0]
        if not kept:
            return {"table_number": number, "columns": [], "rows": rows}
        parts = [
            f"SELECT {number}::UINTEGER AS t, {column_id}::USMALLINT AS col, md5_number_lower(v) AS h, "
            f"count(*)::UBIGINT AS n FROM (SELECT {token_sql(f'c{i}', s)} AS v FROM {relation}) "
            f"WHERE v IS NOT NULL AND v <> '' GROUP BY v"
            for column_id, i in enumerate(kept)
        ]
        tmp = out.with_suffix(".part")
        con.execute(
            f"COPY (SELECT * FROM ({' UNION ALL '.join(parts)}) ORDER BY col, h) TO {_sql_str(tmp)} "
            "(FORMAT parquet, COMPRESSION zstd, ROW_GROUP_SIZE 122880)"
        )
        per_column = dict(con.execute(
            f"SELECT col, count(*) FROM read_parquet({_sql_str(tmp)}) GROUP BY col"
        ).fetchall())
        columns = []
        for column_id, i in enumerate(kept):
            row_number = (
                i in distinct_raw
                and distinct_raw[i] == nonnull[i]
                and nonnull[i] >= _ROW_NUMBER_MIN
                and _row_number(con, relation, i)
            )
            columns.append({
                "label": labels[i],
                "kind": kinds[i],
                "nonnull": int(nonnull[i]),
                "distinct": int(per_column.get(column_id, 0)),
                "row_number": bool(row_number),
            })
        os.replace(tmp, out)
        return {"table_number": number, "columns": columns, "rows": int(rows)}
    finally:
        if view is not None:
            con.unregister(view)


def _child(jobs: list, settings: dict, read_opts: dict, opts: dict, folder: str) -> None:
    """Build ``jobs`` [(path, alias, number)] one by one; each table's facts
    file is written last, so its presence marks the table done."""
    from types import SimpleNamespace

    folder = Path(folder)
    s = CleanSettings(**{**settings, "bad_tokens": tuple(settings["bad_tokens"])})
    con = _connect(SimpleNamespace(**opts), folder / "duckdb_tmp")
    for path, alias, number in jobs:
        facts_path = folder / "facts" / f"{alias}.json"
        try:
            facts = _build_table(con, Path(path), number, s, read_opts, folder / "tables" / f"{alias}.parquet")
        except InsufficientMemoryError as exc:
            facts = {"table_number": number, "skipped": f"not enough memory: {exc}"}
        except Exception as exc:  # noqa: BLE001 — one bad table never stops the index
            facts = {"table_number": number, "skipped": f"failed: {type(exc).__name__}: {exc}"[:500]}
        source = Path(path).stat()
        facts.update({"table_id": remove_file_extension(Path(path).name), "source_size": source.st_size,
                      "source_mtime": int(source.st_mtime)})
        tmp = facts_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(facts))
        os.replace(tmp, facts_path)
    con.close()


def build_value_index(cfg: OrQAConfig) -> dict:
    """Build (or resume) the value index of every usable table; returns the
    manifest. Table numbers follow the sorted table list, as the cell index's
    aliases do, so ties break the same way in both."""
    s = CleanSettings.from_config(cfg)
    folder = index_folder(cfg)
    (folder / "tables").mkdir(parents=True, exist_ok=True)
    (folder / "facts").mkdir(parents=True, exist_ok=True)
    settings = asdict(s)
    settings_path = folder / "settings.json"
    if settings_path.exists() and json.loads(settings_path.read_text()) != json.loads(json.dumps(settings)):
        raise ValueError(
            f"The value index at {folder} was built with other `blend` settings: delete the folder to rebuild"
        )
    settings_path.write_text(json.dumps(settings))

    tables, skipped = _indexable_tables(cfg)
    jobs, done = [], 0
    for number, path in enumerate(tables):
        alias = f"t{number:06d}"
        facts_path = folder / "facts" / f"{alias}.json"
        if facts_path.exists():
            facts = json.loads(facts_path.read_text())
            stat = path.stat()
            if (facts.get("table_id") == remove_file_extension(path.name) and facts.get("source_size") == stat.st_size
                    and facts.get("source_mtime") == int(stat.st_mtime)):
                done += 1
                continue
        jobs.append((str(path), alias, number))
    print(f"Value index: {len(tables)} tables ({done} already built, {len(jobs)} to build; "
          f"{len(skipped)} skipped: empty, too wide or unreadable)")

    opts = {"duckdb_memory_limit": cfg.blend_opts.duckdb_memory_limit, "duckdb_threads": cfg.blend_opts.duckdb_threads}
    ctx = mp.get_context("spawn")
    started, pending = time.time(), list(jobs)
    while pending:
        batch, pending = pending[:BATCH], pending[BATCH:]
        proc = ctx.Process(target=_child, args=(batch, settings, cfg.polars_opts.read, opts, str(folder)))
        proc.start()
        proc.join()
        missing = [job for job in batch if not (folder / "facts" / f"{job[1]}.json").exists()]
        if proc.exitcode != 0 and missing:
            crashed = missing[0]
            logger.warning("Value index: build process died (exit %s) on %s", proc.exitcode, crashed[0])
            facts = {"table_number": crashed[2], "table_id": remove_file_extension(Path(crashed[0]).name),
                     "skipped": f"build process died (exit {proc.exitcode})"}
            (folder / "facts" / f"{crashed[1]}.json").write_text(json.dumps(facts))
            pending = missing[1:] + pending
        elif missing:
            pending = missing + pending
        built = len(jobs) - len(pending)
        print(f"  {built}/{len(jobs)} tables, {time.time() - started:.0f} s", flush=True)

    entries, n_entries = {}, 0
    for number, path in enumerate(tables):
        alias = f"t{number:06d}"
        facts = json.loads((folder / "facts" / f"{alias}.json").read_text())
        if facts.get("skipped"):
            skipped[facts["table_id"]] = facts["skipped"]
        elif not facts.get("columns"):
            skipped[facts["table_id"]] = "no non-null column"
        else:
            entries[alias] = {"table_id": facts["table_id"], "number": number, "rows": facts["rows"],
                              "columns": [c["label"] for c in facts["columns"]], "facts": facts["columns"]}
            n_entries += sum(c["distinct"] for c in facts["columns"])
    # Files of tables no longer in the listing are left out of the search.
    manifest = {"version": VERSION, "settings": settings, "tables": entries, "skipped": skipped}
    tmp = folder / "manifest.json.tmp"
    tmp.write_text(json.dumps(manifest))
    os.replace(tmp, folder / "manifest.json")
    size = sum(f.stat().st_size for f in (folder / "tables").glob("*.parquet"))
    print(f"Value index: {len(entries)} tables, {n_entries:,} entries, {size / 1e9:.2f} GB, "
          f"{time.time() - started:.0f} s; {len(skipped)} tables skipped")
    return manifest


class ValueSearch:
    """BLEND's single-column join search over the value index, with the same
    contract as ``BlendSearch.join_tables`` (real ids and labels)."""

    def __init__(self, cfg: OrQAConfig):
        self.settings = CleanSettings.from_config(cfg)
        folder = index_folder(cfg)
        manifest_path = folder / "manifest.json"
        if not manifest_path.exists():
            raise FileNotFoundError(f"No value index at {folder}: run the `index` step first")
        manifest = json.loads(manifest_path.read_text())
        built = manifest.get("settings") or {}
        if manifest.get("version") != VERSION or CleanSettings(**{
            **built, "bad_tokens": tuple(built.get("bad_tokens", ()))
        }) != self.settings:
            raise ValueError(f"The value index at {folder} was built with other settings: rebuild it")
        self._tables = {entry["number"]: entry for entry in manifest["tables"].values()}
        self._number_of = {entry["table_id"]: number for number, entry in self._tables.items()}
        opts = cfg.blend_opts
        self.con = _connect(opts, Path(opts.duckdb_temp_directory) if opts.duckdb_temp_directory else folder / "duckdb_tmp")
        files = sorted(str(folder / "tables" / f"t{number:06d}.parquet") for number in self._tables)
        self.con.execute(
            "CREATE VIEW vidx AS SELECT t, col, h FROM read_parquet(["
            + ", ".join(_sql_str(f) for f in files) + "])"
        ) if files else self.con.execute("CREATE VIEW vidx AS SELECT 0::UINTEGER t, 0::USMALLINT col, 0::UBIGINT h WHERE false")
        self.exclude_row_numbers = bool(getattr(opts, "exclude_row_number_partners", False))
        rownum = [(number, column_id) for number, entry in self._tables.items()
                  for column_id, fact in enumerate(entry["facts"]) if fact.get("row_number")]
        self.con.register("orqa_rownum", pl.DataFrame(
            {"t": [r[0] for r in rownum], "col": [r[1] for r in rownum]},
            schema={"t": pl.UInt32, "col": pl.UInt16}).to_arrow())
        self._n = 0

    def close(self) -> None:
        self.con.close()

    def table_ids(self) -> set[str]:
        return set(self._number_of)

    def facts(self, table_id: str) -> Optional[list[dict]]:
        number = self._number_of.get(table_id)
        return None if number is None else self._tables[number]["facts"]

    def _name(self) -> str:
        self._n += 1
        return f"orqa_v{self._n}"

    def _with_timeout(self, seconds: Optional[float], run):
        if not seconds:
            return run()
        timer = threading.Timer(seconds, self.con.interrupt)
        timer.start()
        try:
            return run()
        except duckdb.InterruptException as exc:
            raise TimeoutError(f"value index search exceeded {seconds} s") from exc
        finally:
            timer.cancel()

    def join_tables(self, values: pl.Series, k: int, exclude: Iterable[str] = (), allowed: Optional[Iterable[str]] = None,
                    timeout: Optional[float] = None) -> list[tuple[str, str, int]]:
        """The ``k`` TABLES whose best column shares the most distinct tokens
        with ``values``: ``(table_id, best column label, overlap)``, best
        first, one per table; ties by table, then column (as the cell index)."""
        return self.join_tables_many({"q": values}, k, exclude, allowed, timeout)["q"]

    def join_tables_many(self, seeds: dict, k: int, exclude: Iterable[str] = (), allowed: Optional[Iterable[str]] = None,
                         timeout: Optional[float] = None) -> dict[str, list[tuple[str, str, int]]]:
        """``join_tables`` for several seed columns in one scan of the index."""
        if not seeds:
            return {}
        names = list(seeds)
        frame = pl.DataFrame({f"c{i}": seeds[name] for i, name in enumerate(names)}) if len(
            {len(seeds[n]) for n in names}) == 1 else None
        registered = []
        try:
            parts = []
            if frame is not None:
                view = self._name()
                self.con.register(view, textualize(frame).to_arrow())
                registered.append(view)
                for i in range(len(names)):
                    parts.append(f"SELECT {i} AS s, {token_sql(f'c{i}', self.settings)} AS v FROM {view}")
            else:
                for i, name in enumerate(names):
                    view = self._name()
                    self.con.register(view, textualize(pl.DataFrame({"c0": seeds[name]})).to_arrow())
                    registered.append(view)
                    parts.append(f"SELECT {i} AS s, {token_sql('c0', self.settings)} AS v FROM {view}")
            conditions = []
            excluded = sorted(self._number_of[t] for t in exclude if t in self._number_of)
            if excluded:
                conditions.append(f"i.t NOT IN ({', '.join(map(str, excluded))})")
            if allowed is not None:
                view = self._name()
                numbers = sorted(self._number_of[t] for t in set(allowed) if t in self._number_of)
                self.con.register(view, pl.DataFrame({"t": numbers}, schema={"t": pl.UInt32}).to_arrow())
                registered.append(view)
                conditions.append(f"i.t IN (SELECT t FROM {view})")
            if self.exclude_row_numbers:
                conditions.append("NOT EXISTS (SELECT 1 FROM orqa_rownum r WHERE r.t = i.t AND r.col = i.col)")
            where = ("WHERE " + " AND ".join(conditions)) if conditions else ""
            sql = f"""
                WITH q AS (
                    SELECT DISTINCT s, md5_number_lower(v) AS h FROM ({' UNION ALL '.join(parts)})
                    WHERE v IS NOT NULL AND v <> ''
                ),
                hits AS (
                    SELECT q.s, i.t, i.col, count(*) AS n
                    FROM vidx i JOIN q ON i.h = q.h {where}
                    GROUP BY q.s, i.t, i.col
                ),
                best AS (
                    SELECT *, row_number() OVER (PARTITION BY s, t ORDER BY n DESC, col) AS place FROM hits
                ),
                ranked AS (
                    SELECT s, t, col, n, row_number() OVER (PARTITION BY s ORDER BY n DESC, t, col) AS r
                    FROM best WHERE place = 1
                )
                SELECT s, t, col, n FROM ranked WHERE r <= {int(k)} ORDER BY s, r"""
            rows = self._with_timeout(timeout, lambda: self.con.execute(sql).fetchall())
        finally:
            for view in registered:
                self.con.unregister(view)
        out: dict[str, list] = {name: [] for name in names}
        for s, t, col, n in rows:
            entry = self._tables.get(t)
            if entry:
                out[names[s]].append((entry["table_id"], entry["columns"][col], int(n)))
        return out
