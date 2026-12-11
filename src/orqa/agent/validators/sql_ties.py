"""Ties at the final ``ORDER BY ... LIMIT n`` of a SQL query.

The SQL counterpart of :mod:`orqa.agent.validators.ties`: when a query ends
with ``ORDER BY <keys> LIMIT n`` and row n holds the same keys as row n+1, the
rows it keeps among the tied ones are arbitrary. DuckDB's own parser
(``json_serialize_sql``) gives the query's syntax tree; the probe query is the
same tree with the order keys added as extra output columns and a larger
limit, rebuilt with ``json_deserialize_sql``. Every way of filling the tied
places is then a different choice among the probe's rows — no re-run per
choice.

Covered: a top-level SELECT (not a UNION, not SELECT DISTINCT) ending with
ORDER BY and a constant LIMIT, without OFFSET. Not covered: limits inside
subqueries or CTEs, and per-group ranks (``ROW_NUMBER() OVER (...)``).
"""
from __future__ import annotations

import copy
import itertools
import json
import math
from typing import Any, Optional

import duckdb
import pandas as pd

# Rows the probe fetches beyond the cut: a tied block longer than this is far
# beyond any alternatives cap anyway.
PROBE_EXTRA_ROWS = 1_000
KEY_PREFIX = "__orqa_tie_k"


def _constant_int(node: dict) -> Optional[int]:
    if not isinstance(node, dict) or node.get("class") != "CONSTANT":
        return None
    value = (node.get("value") or {})
    if value.get("is_null"):
        return None
    try:
        return int(value.get("value"))
    except (TypeError, ValueError):
        return None


def tie_probe(sql: str) -> Optional[tuple[str, int, int, list]]:
    """``(probe_sql, n, key_count, key_names)`` for a query ending with
    ``ORDER BY ... LIMIT n``, or None when the query has no such final cut
    (or is a shape the probe does not handle). ``key_names`` holds each order
    key's column name, or None for an expression."""
    con = duckdb.connect()
    try:
        tree = json.loads(con.execute("SELECT json_serialize_sql(?)", [sql.rstrip().rstrip(";")]).fetchone()[0])
        if tree.get("error") or len(tree.get("statements") or []) != 1:
            return None
        node = tree["statements"][0]["node"]
        if node.get("type") != "SELECT_NODE":
            return None
        modifiers = node.get("modifiers") or []
        kinds = [m.get("type") for m in modifiers]
        if "DISTINCT_MODIFIER" in kinds or "ORDER_MODIFIER" not in kinds or "LIMIT_MODIFIER" not in kinds:
            return None
        order = next(m for m in modifiers if m["type"] == "ORDER_MODIFIER")
        limit = next(m for m in modifiers if m["type"] == "LIMIT_MODIFIER")
        if limit.get("offset") is not None:
            return None
        n = _constant_int(limit.get("limit"))
        if not n or n <= 0:
            return None
        select_list = node.get("select_list") or []
        keys = []
        names = []
        for i, item in enumerate(order.get("orders") or []):
            expr = item["expression"]
            position = _constant_int(expr)
            if position is not None:  # ORDER BY 2 -> the 2nd output column
                if not 1 <= position <= len(select_list):
                    return None
                expr = select_list[position - 1]
            column = expr.get("column_names") if expr.get("class") == "COLUMN_REF" else None
            names.append(column[-1] if column else (expr.get("alias") or None))
            key = copy.deepcopy(expr)
            key["alias"] = f"{KEY_PREFIX}{i}"
            keys.append(key)
        if not keys:
            return None
        node["select_list"] = select_list + keys
        limit["limit"]["value"]["value"] = n + PROBE_EXTRA_ROWS
        probe = con.execute("SELECT json_deserialize_sql(?)", [json.dumps(tree)]).fetchone()[0]
        return probe, n, len(keys), names
    except (duckdb.Error, KeyError, TypeError, ValueError, StopIteration):
        return None
    finally:
        con.close()


def _same_key(a: tuple, b: tuple) -> bool:
    for x, y in zip(a, b):
        try:
            if pd.isna(x) and pd.isna(y):
                continue
        except (TypeError, ValueError):
            pass
        try:
            if not bool(x == y):
                return False
        except Exception:
            return False
    return True


def tie_alternatives(probe: pd.DataFrame, n: int, key_count: int, max_alternatives: int,
                     key_names: Optional[list] = None, planned_keys: Optional[list] = None):
    """From the probe's rows: ``(tie, alternatives)`` — the tie record
    (``None`` when the cut falls between different keys) and every result
    the cut could equally have kept, as frames without the key columns, or
    ``alternatives=None`` when there are more than ``max_alternatives``."""
    if len(probe) <= n:
        return None, []
    all_keys = [c for c in probe.columns if str(c).startswith(KEY_PREFIX)][:key_count]
    data_cols = [c for c in probe.columns if c not in all_keys]
    # A tie is judged on the order keys the plan names: an ORDER BY column
    # the query adds on its own is an arbitrary tie-break.
    keys = all_keys
    if planned_keys and key_names:
        planned = {str(k) for k in planned_keys}
        chosen = [k for k, name in zip(all_keys, key_names) if name is not None and str(name) in planned]
        keys = chosen or all_keys
    rows = [tuple(r) for r in probe[keys].itertuples(index=False, name=None)]
    cut = rows[n - 1]
    if not _same_key(cut, rows[n]):
        return None, []
    start = n - 1
    while start > 0 and _same_key(rows[start - 1], cut):
        start -= 1
    end = n + 1
    while end < len(rows) and _same_key(rows[end], cut):
        end += 1
    pool, pick = end - start, n - start
    tie = {"how": "ORDER BY ... LIMIT", "n": int(n), "keys": [str(k) for k in keys],
           "value": str(cut[0])[:60], "pool": int(pool), "pick": int(pick)}
    # The probe stops PROBE_EXTRA_ROWS past the cut: a tied block reaching
    # its last row may go on beyond it, unless the probe got every row.
    complete = len(probe) < n + PROBE_EXTRA_ROWS
    if (end >= len(rows) and not complete) or math.comb(pool, pick) > max_alternatives:
        return tie, None
    head = probe.iloc[:start][data_cols]
    choices = []
    for chosen in itertools.combinations(range(start, end), pick):
        frame = pd.concat([head, probe.iloc[list(chosen)][data_cols]], ignore_index=True)
        choices.append(frame)
    return tie, choices
