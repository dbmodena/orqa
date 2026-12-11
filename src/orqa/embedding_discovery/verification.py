"""
Pair verification for candidates discovery.

Two checks run per nominated (Q, R) pair:
- Valentine schema matching gates the pair before any LLM tokens are spent.
- An actual join + correlation computation verifies join-correlation tasks
  (Valentine has no notion of correlation).
"""

import logging
import time
from typing import Literal, Optional

import pandas as pd
import polars as pl

from ..schema_matching.valentine_matcher import instantiate_matcher, schema_matching
from ..utils import select_columns, take_columns

logger = logging.getLogger(__name__)

# Rows of each table handed to Valentine for the pair schema gate: coma is
# O(cols²) and schema-oriented, so a slim slice is enough evidence. Shared by
# both discovery pipelines.
VALENTINE_MAX_ROWS = 200


def schema_frame(df: pl.DataFrame, limit_to_n_columns: int) -> pd.DataFrame:
    """The slice of a table Valentine sees: the columns ``select_columns``
    keeps and the first ``VALENTINE_MAX_ROWS`` rows. Columns are taken by exact
    name: ``df.select`` reads a label such as ``*`` as a wildcard and
    ``^code$`` as a regex, which made the gate fail on those tables."""
    head = df.head(VALENTINE_MAX_ROWS)
    return take_columns(head, select_columns(head.columns, limit_to_n_columns)).to_pandas()

# Cap on the JC verification join's exact (pre-computed) row count — a join
# key producing more than this many rows is fanning out combinatorially
# (low-cardinality key shared by many rows on both sides), which both risks
# Polars' Rust join panicking past its 32-bit row-index limit and is not a
# meaningful join-key candidate in the first place. Matches the row-count
# safety cap already used elsewhere in this codebase (see
# PandasValidator.MAX_RESULT_ROWS).
MAX_JOIN_ROWS = 5_000_000


def join_size(left_keys: pl.Series, right_keys: pl.Series) -> int:
    """Exact row count of the inner join of two key columns, without building
    it: the sum over shared keys of (rows with that key on the left) x (rows
    with it on the right). Memory grows with the distinct keys, not with the
    join, so it is safe to call before any join, however large.

    The per-key counts are cast to Int64 before multiplying: Polars counts in
    UInt32, and a UInt32 product wraps silently (65,536 x 65,537 rows on one
    key, a 4.3-billion-row join, came out as 65,536 and passed the cap)."""
    left = pl.DataFrame({"__key": left_keys}).group_by("__key").len(name="__n")
    right = pl.DataFrame({"__key": right_keys}).group_by("__key").len(name="__n_r")
    total = (
        left.join(right, on="__key", how="inner")
        .select((pl.col("__n").cast(pl.Int64) * pl.col("__n_r").cast(pl.Int64)).sum())
        .item()
    )
    return int(total or 0)


def verify_pair_schema(
    Q: pd.DataFrame,
    R: pd.DataFrame,
    matcher_name: str,
    matcher_kwargs: dict | None = None,
) -> dict:
    """Run Valentine over the full pair and return the match evidence.

    Returns ``{"matches": [(q_col, r_col, score), ...] sorted by score desc,
    "sm_macro_avg": float, "sm_micro_avg": float, "sm_n_matches": int,
    "sm_time": float}``. ``sm_micro_avg`` here is the best single column
    match — the pair-level analogue of the old task-specific average, useful
    to keep a pair alive on one excellent join-key match.
    """
    matcher = instantiate_matcher(matcher_name, **(matcher_kwargs or {}))
    start = time.time()
    matches, global_avg, _ = schema_matching(
        matcher, "U", Q, R, q_columns=list(Q.columns)
    )
    elapsed = time.time() - start

    match_list = sorted(
        ((q_col, r_col, round(score, 3)) for (q_col, r_col), score in matches.items()),
        key=lambda m: -m[2],
    )
    best = match_list[0][2] if match_list else 0.0
    return {
        "matches": match_list,
        "sm_macro_avg": round(global_avg, 3),
        "sm_micro_avg": best,
        "sm_n_matches": len(match_list),
        "sm_time": round(elapsed, 3),
    }


def passes_schema_gate(
    evidence: dict, macro_threshold: float, micro_threshold: float
) -> bool:
    """A pair proceeds when the schemas match globally OR one column pair
    matches strongly (an excellent join key must not be killed by a low
    global average)."""
    return (
        evidence["sm_macro_avg"] >= macro_threshold
        or evidence["sm_micro_avg"] >= micro_threshold
    )


def as_numeric(df: pl.DataFrame, column: str) -> Optional[pl.Series]:
    """Return the column cast to numeric, trying progressively laxer casts.

    Works on the Series, not ``pl.col(column)``: a label such as ``*`` or
    ``^code$`` would be read as a wildcard or a regex."""
    series = df.get_column(column)
    if series.dtype.is_numeric():
        return series

    casts = [
        lambda s: s.cast(pl.Float32),
        lambda s: s.str.strip_chars().str.replace_all(r"[£,*]", "", literal=False).cast(pl.Float32),
        lambda s: s.cast(pl.Float32, strict=False),
    ]
    for cast in casts:
        try:
            return cast(series)
        except pl.exceptions.PolarsError:
            continue
    return None


def check_join_correlation(
    Q: pl.DataFrame,
    R: pl.DataFrame,
    q_key: str,
    r_key: str,
    q_target: str,
    r_target: str,
    threshold: float,
    method: Literal["pearson", "spearman"] = "pearson",
    min_joined_rows: int = 10,
    max_correlation: Optional[float] = None,
) -> Optional[float]:
    """Join Q and R on their keys and correlate the target columns.

    Returns the absolute correlation when the join yields enough rows and
    ``threshold <= |corr| < max_correlation``; None otherwise (the JC task is
    then dropped). ``|corr| >= max_correlation`` is the same measure in
    another copy, release, resolution or unit of the table (an area against
    the same area in the next boundary release, easting against longitude):
    true, but a question built on it has a foregone answer. None keeps them.
    """
    q_targets = as_numeric(Q, q_target)
    r_targets = as_numeric(R, r_target)
    if q_targets is None or r_targets is None:
        return None

    # Fixed internal names on both sides: self-pair joins can't collide, and a
    # key labelled `*` or `^code$` is never read as a wildcard or a regex.
    left = pl.DataFrame({"__q_key": Q.get_column(q_key).cast(pl.String), "__q_target": q_targets})
    right = pl.DataFrame({"__r_key": R.get_column(r_key).cast(pl.String), "__r_target": r_targets})

    # Fan-out guard: a low-cardinality key (few distinct values shared by many
    # rows on both sides) makes the join fan out combinatorially and can
    # exhaust the machine's memory. Its exact size comes from per-key counts
    # first (`join_size`), and the join is only built under the cap. Such a key
    # is not a meaningful join key for this check anyway.
    estimated_rows = join_size(left.get_column("__q_key"), right.get_column("__r_key"))
    if estimated_rows > MAX_JOIN_ROWS:
        logger.debug(
            "JC join skipped on %s=%s: estimated %d rows exceeds the %d cap",
            q_key, r_key, estimated_rows, MAX_JOIN_ROWS,
        )
        return None

    try:
        joined = left.join(
            right,
            left_on="__q_key",
            right_on="__r_key",
            how="inner",
        ).drop_nulls(["__q_target", "__r_target"])
    except KeyboardInterrupt:
        raise
    except BaseException as exc:
        # BaseException on purpose: Polars/Rust join panics (e.g. exceeding
        # the 32-bit row-index limit on an unexpectedly large fan-out) raise
        # pyo3_runtime.PanicException, which does NOT subclass Exception —
        # `except Exception` here silently let that crash the whole
        # candidates-discovery run instead of just skipping this one pair.
        logger.debug("JC join failed on %s=%s: %s", q_key, r_key, exc)
        return None

    if joined.height < min_joined_rows:
        return None

    corr = joined.select(
        pl.corr("__q_target", "__r_target", method=method)
    ).item()
    if corr is None:
        return None

    corr = abs(float(corr))
    if not corr >= threshold:  # also NaN (a constant column)
        return None
    if max_correlation is not None and corr >= max_correlation:
        logger.debug(
            "JC dropped on %s=%s (%s ~ %s): |r| %.4f, the same measure in another copy",
            q_key, r_key, q_target, r_target, corr,
        )
        return None
    return corr
