"""Evidence for a nominated pair, read from the two tables, and the claim
checks (blend_revival.md section 4.2, steps 2-5).

The data decides whether a relation CAN exist; the pair selector decides
whether it is worth keeping. Shared by every nominator.

- ``TableTokens``: per column, each distinct BLEND token (``token_sql``, the
  value index's tokens) with its row count, and the column's facts (kind,
  distinct tokens, unique per row, row number, identifier-like). Computed
  once per table.
- ``shared_pairs``: for every column pair (row-number columns left out on
  both sides), the distinct tokens both share: BLEND's own overlap count.
- ``render_value_evidence``: the selector's "Column pairs sharing values"
  block (with each side's kind, so a coincidence between two columns of
  amounts is told apart from a shared code, blend_revival.md 4.5).
- ``check_join``, ``check_union``, ``check_join_correlation_tokens``: each
  claim executed. Joins count rows from per-key counts (never building the
  join) on BLEND tokens, and on raw text too (``needs_normalising`` when only
  tokens meet); the fan-out ratio F = sum(a*b) / sum(max(a, b)) over shared
  key values is 1 for a lookup join and > 1 when key values repeat on both
  sides.
"""

from __future__ import annotations

import os
import threading
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import duckdb
import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.compute as pc

from ..blend_index import CleanSettings, aliased, textualize, token_sql

KEY_SEPARATOR = "\x1f"
# Identifier-like: a text column unique per row over at least this many rows.
IDENTIFIER_MIN_ROWS = 10

_local = threading.local()
# Per-thread connection settings (``configure``): a small memory limit each,
# spilling to a folder on the data disk, so pair workers stay bounded.
_CONFIG = {"threads": 2, "memory_limit": "2GB"}


def configure(temp_directory: Optional[str] = None, memory_limit: str = "2GB", threads: int = 2) -> None:
    """Settings of the connections opened from now on (the loop calls it)."""
    _CONFIG.clear()
    _CONFIG.update({"threads": threads, "memory_limit": memory_limit})
    if temp_directory:
        _CONFIG["temp_directory"] = str(temp_directory)


def _con() -> duckdb.DuckDBPyConnection:
    """One in-memory DuckDB connection per thread (pair workers), each spilling
    into its own subfolder of the configured temp directory: DuckDB instances
    name their spill files alike (duckdb_temp_storage_S128K-0.tmp), so two
    sharing a folder overwrite each other's spilled blocks: IO errors and
    segfaults (NYC discovery, 2026-11-28; experiments/nyc_generation/PLAN.md 8b)."""
    con = getattr(_local, "con", None)
    if con is None:
        config = dict(_CONFIG)
        if config.get("temp_directory"):
            config["temp_directory"] = str(Path(config["temp_directory"]) / f"c{os.getpid()}-{uuid.uuid4().hex[:8]}")
        con = duckdb.connect(config=config)
        _local.con = con
        _local.n = 0
    return con


def _name() -> str:
    _local.n += 1
    return f"orqa_e{_local.n}"


def kind_of(dtype: pl.DataType) -> str:
    if dtype == pl.Boolean:
        return "bool"
    if dtype.is_numeric():
        return "number"
    if dtype.is_temporal():
        return "date"
    return "text"


@dataclass
class ColumnFacts:
    label: str
    kind: str
    rows: int
    distinct: int
    token_rows: int
    unique: bool
    row_number: bool
    identifier_like: bool


@dataclass
class TableTokens:
    facts: list[ColumnFacts]
    entries: pa.Table  # col (int), h (int64, 63-bit hash), n (int)
    by_label: dict = field(default_factory=dict)

    def __post_init__(self):
        self.by_label = {f.label: i for i, f in enumerate(self.facts)}


def _whole(series: pl.Series) -> bool:
    values = series.drop_nulls()
    if values.len() == 0:
        return False
    if values.dtype.is_integer():
        return True
    if values.dtype.is_float():
        arr = values.to_numpy()
        arr = arr[np.isfinite(arr)]
        return arr.size > 0 and bool(np.all(arr == np.round(arr)))
    return False


def table_tokens(df: pl.DataFrame, settings: CleanSettings) -> TableTokens:
    from .nominators import is_record_number

    con = _con()
    view = _name()
    con.register(view, textualize(aliased(df)).to_arrow())
    try:
        parts = [
            # 63 bits, signed: DuckDB pushes join filters into Arrow scans, where
            # an unsigned value above 2**63 overflows (evidence hashes are only
            # compared with each other, never with the value index's).
            f"SELECT {i}::INTEGER AS col, (md5_number_lower(v) >> 1)::BIGINT AS h, count(*)::BIGINT AS n "
            f"FROM (SELECT {token_sql(f'c{i}', settings)} AS v FROM {view}) WHERE v IS NOT NULL AND v <> '' GROUP BY v"
            for i in range(df.width)
        ]
        entries = con.execute(" UNION ALL ".join(parts)).fetch_arrow_table() if parts else pa.table(
            {"col": pa.array([], pa.int32()), "h": pa.array([], pa.int64()), "n": pa.array([], pa.int64())})
    finally:
        con.unregister(view)
    per_col = pl.from_arrow(entries).group_by("col").agg(pl.len().alias("d"), pl.col("n").sum().alias("r")) if entries.num_rows else None
    stats = {row["col"]: (row["d"], row["r"]) for row in per_col.iter_rows(named=True)} if per_col is not None else {}
    facts = []
    for i, (label, dtype) in enumerate(df.schema.items()):
        series = df.get_column(label)
        distinct, token_rows = stats.get(i, (0, 0))
        kind = kind_of(dtype)
        unique = token_rows > 0 and distinct == token_rows
        row_number = kind == "number" and unique and is_record_number(series)
        # Text only: a unique whole-number column is as often a measurement
        # (grid coordinates, amounts) as a code; its kind is shown instead.
        identifier_like = unique and not row_number and token_rows >= IDENTIFIER_MIN_ROWS and kind == "text"
        facts.append(ColumnFacts(label, kind, df.height, int(distinct), int(token_rows), bool(unique),
                                 bool(row_number), bool(identifier_like)))
    return TableTokens(facts, entries)


def shared_pairs(q: TableTokens, r: TableTokens) -> list[dict]:
    """Every column pair sharing at least one token, most shared first (ties
    by column positions); row-number columns left out on both sides."""
    if q.entries.num_rows == 0 or r.entries.num_rows == 0:
        return []
    con = _con()
    qv, rv = _name(), _name()
    con.register(qv, q.entries)
    con.register(rv, r.entries)
    try:
        rows = con.execute(
            f"SELECT a.col, b.col, count(*) FROM {qv} a JOIN {rv} b ON a.h = b.h GROUP BY a.col, b.col"
        ).fetchall()
    finally:
        con.unregister(qv)
        con.unregister(rv)
    out = []
    for qi, ri, n in rows:
        qf, rf = q.facts[qi], r.facts[ri]
        if qf.row_number or rf.row_number:
            continue
        out.append({"q": qf.label, "r": rf.label, "shared": int(n), "qi": qi, "ri": ri})
    out.sort(key=lambda p: (-p["shared"], p["qi"], p["ri"]))
    return out


def _side(f: ColumnFacts) -> str:
    parts = [f.kind, f"{f.distinct:,} distinct"]
    if f.unique:
        parts.append("unique per row")
    if f.identifier_like:
        parts.append("identifier-like")
    return ", ".join(parts)


def render_value_evidence(pairs: list[dict], q: TableTokens, r: TableTokens, limit: int) -> str:
    """The selector's shared-values block (appended to the relation
    evidence): the ``limit`` column pairs sharing the most values, the rest
    summarised, and the rule that a join key must share values."""
    if not pairs:
        return ("\n- Column pairs sharing values: none (no column of Q shares a value with a column of R, "
                "row numbers left out), so no join between them can return rows.")
    lines = ["\n- Column pairs sharing values (q_col <-> r_col: distinct values both contain; "
             "each side's kind, distinct values, unique per row, identifier-like):"]
    for p in pairs[:limit]:
        qf, rf = q.facts[p["qi"]], r.facts[p["ri"]]
        lines.append(f"  {p['q']} <-> {p['r']}: {p['shared']:,} shared (Q: {_side(qf)}; R: {_side(rf)})")
    rest = pairs[limit:]
    if rest:
        lines.append(f"  {len(rest)} more column pairs share values (at most {rest[0]['shared']:,} each).")
    lines.append(
        "  A join key must share values: a join on columns sharing none returns no rows. Shared numbers are "
        "key evidence only for codes and identifiers, not for measurements (amounts, costs, counts), whose "
        "values coincide by chance."
    )
    return "\n".join(lines)


# ── Claim checks ─────────────────────────────────────────────────────────────


def _key_counts(df: pl.DataFrame, cols: list[str], settings: Optional[CleanSettings]) -> pa.Table:
    """Per-key row counts (k, n) of ``cols`` (a multi-column key joined with
    a separator); a row whose key part is null or empty is dropped, as an
    inner join drops it. ``settings`` None: raw text (DuckDB's cast)."""
    con = _con()
    view = _name()
    frame = textualize(pl.DataFrame({f"c{i}": df.get_column(c) for i, c in enumerate(cols)}))
    con.register(view, frame.to_arrow())
    try:
        exprs = [token_sql(f"c{i}", settings) if settings else f"CAST(c{i} AS VARCHAR)" for i in range(len(cols))]
        parts = ", ".join(f"p{i}" for i in range(len(cols)))
        conds = " AND ".join(f"p{i} IS NOT NULL AND p{i} <> ''" for i in range(len(cols)))
        sel = ", ".join(f"{e} AS p{i}" for i, e in enumerate(exprs))
        return con.execute(
            f"SELECT concat_ws('{KEY_SEPARATOR}', {parts}) AS k, count(*)::BIGINT AS n "
            f"FROM (SELECT {sel} FROM {view}) WHERE {conds} GROUP BY k"
        ).fetch_arrow_table()
    finally:
        con.unregister(view)


def join_counts(qk: pa.Table, rk: pa.Table) -> dict:
    """From per-key counts: joined rows (sum a*b), lookup rows (sum max(a,b)),
    the fan-out ratio, matched keys, uniqueness of each side."""
    con = _con()
    a, b = _name(), _name()
    con.register(a, qk)
    con.register(b, rk)
    try:
        joined, lookup, matched = con.execute(
            f"SELECT coalesce(sum(x.n::HUGEINT * y.n::HUGEINT), 0), coalesce(sum(greatest(x.n, y.n)), 0), count(*) "
            f"FROM {a} x JOIN {b} y ON x.k = y.k"
        ).fetchone()
    finally:
        con.unregister(a)
        con.unregister(b)
    q_rows = int(pc.sum(qk["n"]).as_py() or 0) if qk.num_rows else 0
    r_rows = int(pc.sum(rk["n"]).as_py() or 0) if rk.num_rows else 0
    joined, lookup = int(joined), int(lookup)
    return {
        "joined_rows": joined,
        "lookup_rows": lookup,
        "fan_out": round(joined / lookup, 4) if lookup else None,
        "matched_keys": int(matched),
        "q_key_unique": qk.num_rows == q_rows and q_rows > 0,
        "r_key_unique": rk.num_rows == r_rows and r_rows > 0,
    }


def check_join(Q: pl.DataFrame, R: pl.DataFrame, q_cols: list[str], r_cols: list[str], settings: CleanSettings,
               min_rows: int, max_fanout: Optional[float]) -> tuple[bool, Optional[str], dict]:
    """A join claim executed: ``(keep, drop reason, metrics)``."""
    if not q_cols or len(q_cols) != len(r_cols):
        return False, "bad_columns", {}
    token = join_counts(_key_counts(Q, q_cols, settings), _key_counts(R, r_cols, settings))
    raw = join_counts(_key_counts(Q, q_cols, None), _key_counts(R, r_cols, None))
    metrics = {**token, "joined_rows_raw": raw["joined_rows"],
               "needs_normalising": raw["joined_rows"] < min_rows <= token["joined_rows"]}
    if token["joined_rows"] < min_rows:
        return False, "too_few_rows", metrics
    if max_fanout is not None and (token["fan_out"] or 0) > max_fanout:
        return False, "fan_out", metrics
    return True, None, metrics


def kind_after_casts(df: pl.DataFrame, column: str) -> str:
    """A column's kind once numbers or dates stored as text are read as such
    (every non-null value must parse)."""
    series = df.get_column(column)
    kind = kind_of(series.dtype)
    if kind != "text" or series.dtype != pl.String:
        return kind
    values = series.drop_nulls().str.strip_chars()
    values = values.filter(values != "")
    if values.len() == 0:
        return "text"
    for cast in (lambda s: s.cast(pl.Float64),
                 lambda s: s.str.replace_all(r"[£$€,*%]", "").cast(pl.Float64)):
        try:
            cast(values)
            return "number"
        except pl.exceptions.PolarsError:
            pass
    try:
        parsed = values.str.to_datetime(strict=False)
        if parsed.null_count() == 0:
            return "date"
    except pl.exceptions.PolarsError:
        pass
    return "text"


def _row_keys(df: pl.DataFrame, cols: list[str], settings: CleanSettings) -> pa.Table:
    """Distinct rows of ``cols`` as one key each (tokens, null as \\x00)."""
    con = _con()
    view = _name()
    con.register(view, textualize(pl.DataFrame({f"c{i}": df.get_column(c) for i, c in enumerate(cols)})).to_arrow())
    try:
        parts = ", ".join(f"coalesce({token_sql(f'c{i}', settings)}, '\\x00')" for i in range(len(cols)))
        return con.execute(f"SELECT DISTINCT concat_ws('{KEY_SEPARATOR}', {parts}) AS k FROM {view}").fetch_arrow_table()
    finally:
        con.unregister(view)


def check_union(Q: pl.DataFrame, R: pl.DataFrame, q_cols: list[str], r_cols: list[str], settings: CleanSettings,
                min_coverage: float, copy_share: float) -> tuple[bool, Optional[str], dict]:
    """A union claim executed: >= 2 aligned columns covering >= min_coverage
    of the wider table, each pair of one kind after casts, and not a copy
    (< copy_share of the smaller table's distinct rows in the other)."""
    if not q_cols or len(q_cols) != len(r_cols):
        return False, "bad_columns", {}
    pairs = list(dict.fromkeys(zip(q_cols, r_cols)))
    aligned = len(pairs)
    coverage = aligned / max(Q.width, R.width)
    kinds = [(kind_after_casts(Q, a), kind_after_casts(R, b)) for a, b in pairs]
    mismatched = [[a, b, ka, kb] for (a, b), (ka, kb) in zip(pairs, kinds) if ka != kb]
    metrics = {"aligned": aligned, "coverage": round(coverage, 4), "kind_mismatches": mismatched}
    if aligned < 2:
        return False, "too_few_columns", metrics
    if coverage < min_coverage:
        return False, "low_coverage", metrics
    if mismatched:
        return False, "kind_mismatch", metrics
    qk = _row_keys(Q, [a for a, _ in pairs], settings)
    rk = _row_keys(R, [b for _, b in pairs], settings)
    con = _con()
    a, b = _name(), _name()
    con.register(a, qk)
    con.register(b, rk)
    try:
        common = con.execute(f"SELECT count(*) FROM {a} JOIN {b} USING (k)").fetchone()[0]
    finally:
        con.unregister(a)
        con.unregister(b)
    smaller = min(qk.num_rows, rk.num_rows)
    share = common / smaller if smaller else 0.0
    metrics["copy_share"] = round(share, 4)
    if share >= copy_share:
        return False, "copy", metrics
    return True, None, metrics


def check_join_correlation_tokens(Q: pl.DataFrame, R: pl.DataFrame, q_key: str, r_key: str, q_target: str,
                                  r_target: str, settings: CleanSettings, threshold: float, method: str,
                                  min_rows: int, max_correlation: Optional[float],
                                  max_fanout: float) -> tuple[Optional[float], Optional[str], dict]:
    """A join-correlation claim joined on BLEND tokens (the join check's
    rule), built only when the fan-out ratio allows it (so at most
    max_fanout x the two tables' rows): ``(|r| or None, reason, metrics)``."""
    from ..embedding_discovery.verification import as_numeric

    q_targets, r_targets = as_numeric(Q, q_target), as_numeric(R, r_target)
    if q_targets is None or r_targets is None:
        return None, "not_numeric", {}
    counts = join_counts(_key_counts(Q, [q_key], settings), _key_counts(R, [r_key], settings))
    metrics = dict(counts)
    if counts["joined_rows"] < min_rows:
        return None, "too_few_rows", metrics
    if (counts["fan_out"] or 0) > max_fanout:
        return None, "fan_out", metrics
    con = _con()
    a, b = _name(), _name()
    con.register(a, textualize(pl.DataFrame({"c0": Q.get_column(q_key), "c1": q_targets})).to_arrow())
    con.register(b, textualize(pl.DataFrame({"c0": R.get_column(r_key), "c1": r_targets})).to_arrow())
    try:
        joined = con.execute(
            f"SELECT x.t1 AS x, y.t1 AS y FROM (SELECT {token_sql('c0', settings)} AS k, c1::DOUBLE AS t1 FROM {a}) x "
            f"JOIN (SELECT {token_sql('c0', settings)} AS k, c1::DOUBLE AS t1 FROM {b}) y ON x.k = y.k "
            "WHERE x.k IS NOT NULL AND x.k <> '' AND x.t1 IS NOT NULL AND y.t1 IS NOT NULL "
            "AND isfinite(x.t1) AND isfinite(y.t1)"
        ).pl()
    finally:
        con.unregister(a)
        con.unregister(b)
    if joined.height < min_rows:
        return None, "too_few_rows", metrics
    corr = joined.select(pl.corr("x", "y", method=method)).item()
    if corr is None or not np.isfinite(corr):
        return None, "no_correlation", metrics
    corr = abs(float(corr))
    metrics["correlation_rows"] = joined.height
    if corr < threshold:
        return None, "weak_correlation", metrics
    if max_correlation is not None and corr >= max_correlation:
        return None, "near_copy", metrics
    return corr, None, metrics
