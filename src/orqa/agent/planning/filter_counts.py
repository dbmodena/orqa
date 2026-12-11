"""A plan's filters, checked against the rows they really keep.

A `filter` step states its condition as one expression over its table
(``params.condition``: a pandas boolean expression, or a SQL WHERE predicate)
and how many of the table's rows it keeps (``params.rows_kept``, read from the
column statistics). The condition is run on the real table; a count far from
the stated one means the step does not do what it says — e.g. keeping council
codes starting `E08` "to keep England" keeps 259 of 11,336 rows, while the plan
meant to drop only the 878 Welsh ones.

Only filters whose input rows are known are checked: a filter on the table as
loaded, after any earlier filters on the same table (their conditions are
combined). Once a join, union, group, aggregate, limit, a row-dropping clean or a
filter without a condition touches a table, later filters on it are not
checked. A condition that does not run on the raw table (it uses a derived
column, a cast) is skipped too.
"""
from __future__ import annotations

import ast
from typing import Any, Optional

# Ops that keep a table's rows as they are.
_ROW_KEEPING_OPS = {"derive", "select", "sort"}
# |kept - stated| allowed: a count read off the statistics may be approximate.
TOLERANCE_ROWS = 2
TOLERANCE_SHARE = 0.05


def checkable_filters(plan: Any) -> list:
    """``[(step, alias, conditions, stated_rows)]`` for every filter whose
    input rows are known, ``conditions`` holding the earlier filters' too."""
    known: dict = {}  # alias -> conditions applied so far, None when unknown
    out = []
    for step in getattr(plan, "steps", None) or []:
        op = getattr(step, "op", "")
        tables = list(getattr(step, "tables", None) or [])
        params = getattr(step, "params", None) or {}
        if op == "filter" and len(tables) == 1:
            alias = tables[0]
            before = known.get(alias, [])
            condition = str(params.get("condition") or "").strip()
            if before is None or not condition:
                known[alias] = None
                continue
            conditions = before + [condition]
            known[alias] = conditions
            stated = params.get("rows_kept")
            try:
                stated = int(stated) if stated is not None and str(stated).strip() != "" else None
            except (TypeError, ValueError):
                stated = None
            if stated is not None:
                out.append((step, alias, conditions, stated))
        elif op in _ROW_KEEPING_OPS:
            continue
        elif op == "clean":
            actions = params.get("actions") or []
            if any(isinstance(a, dict) and a.get("action") == "drop_rows" for a in actions):
                for alias in tables:
                    known[alias] = None
        else:
            for alias in tables:
                known[alias] = None
    return out


def count_kept(kind: str, alias: str, frame: Any, conditions: list) -> Optional[int]:
    """Rows of ``frame`` satisfying every condition; None when a condition
    cannot run on the table as loaded. Runs in the code sandbox."""
    import numpy as np
    import pandas as pd

    if str(kind).upper() == "SQL":
        import duckdb

        con = duckdb.connect()
        try:
            con.register(alias, frame)
            where = " AND ".join(f"({c})" for c in conditions)
            return int(con.execute(f'SELECT count(*) FROM "{alias}" WHERE {where}').fetchone()[0])  # noqa: S608 (plan predicate on an in-memory table)
        except Exception:
            return None
        finally:
            con.close()

    import builtins

    from orqa.agent.validators.PandasValidator import _BUILTINS_WITHHELD, _check_code_policy

    safe_builtins = {k: v for k, v in vars(builtins).items() if k not in _BUILTINS_WITHHELD}
    namespace = {"pd": pd, "np": np, alias: frame, "__builtins__": safe_builtins}
    mask = None
    try:
        for condition in conditions:
            tree = ast.parse(condition, mode="eval")
            _check_code_policy(tree)
            value = eval(compile(tree, "<filter>", "eval"), namespace)  # noqa: S307 (policy-checked, sandboxed)
            if not isinstance(value, pd.Series) or len(value) != len(frame):
                return None
            value = value.reindex(frame.index) if not value.index.equals(frame.index) else value
            if not pd.api.types.is_bool_dtype(value):
                if value.dtype != object or not value.dropna().map(
                    lambda v: isinstance(v, (bool, np.bool_))
                ).all():
                    return None
            value = value.fillna(False).astype(bool)
            mask = value if mask is None else (mask & value)
    except Exception:
        return None
    return int(mask.sum()) if mask is not None else None


def filter_count_errors(plan: Any, frames: dict, kind: str, timeout: float) -> list:
    """One message per filter whose real kept rows are far from its stated
    ``rows_kept``."""
    if not frames:
        return []
    from orqa.agent.validators.QueryValidator import run_in_sandbox

    errors = []
    for step, alias, conditions, stated in checkable_filters(plan):
        frame = frames.get(alias)
        if frame is None:
            continue
        try:
            kept = run_in_sandbox(count_kept, (kind, alias, frame, conditions), timeout=timeout)
        except Exception:
            continue
        if kept is None:
            continue
        if abs(kept - stated) <= max(TOLERANCE_ROWS, TOLERANCE_SHARE * max(stated, 1)):
            continue
        earlier = " (with the earlier filters on it)" if len(conditions) > 1 else ""
        errors.append(
            f"step {step.order} (filter) `{conditions[-1]}`: on the real table it keeps {kept} of "
            f"{len(frame)} rows of {alias}{earlier}, but the step says it keeps {stated}. The "
            "condition does not select what the step means (a code, prefix or value that covers "
            "only part of it — check that column's values in COLUMN STATISTICS), or `rows_kept` is "
            "wrong: make the condition, the description and `rows_kept` agree."
        )
    return errors
