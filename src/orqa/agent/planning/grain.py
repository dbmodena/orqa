"""What one row of a table is, for checking what a count counts.

A count of rows answers "how many X" only when one row is one X. The column
statistics say when it is not: an identifier whose values fix other columns
(``kind == "fixes"``, e.g. a stop code that fixes the stop's address) but
repeats across rows names an entity that spans several rows (a bus stop listed
once per line serving it: 4,183 rows, 1,308 stops); ``unique_distinct_rows``
means repeated rows are copies of one record. Both make "count the rows" a
different number from "count the entities".

:func:`grain_facts` states this per table for the plan judges, next to each
count's declared unit (``ResultColumn.counts``): rows, or distinct values of a
column.
"""
from __future__ import annotations

from typing import Iterable, Optional

# Identifier kinds that name an entity repeating across rows.
_REPEATING_IDENTIFIER_KINDS = {"fixes", "unique_distinct_rows"}


def repeating_identifiers(table_stats) -> list:
    """``[(column, distinct values)]`` of the table's identifiers that repeat
    across rows (fewer distinct values than rows)."""
    out = []
    for col in getattr(table_stats, "columns", None) or []:
        kind = (getattr(col, "identifier", None) or {}).get("kind")
        distinct = getattr(col, "cardinality", None)
        if kind in _REPEATING_IDENTIFIER_KINDS and distinct and distinct < table_stats.num_rows:
            out.append((col.column, int(distinct)))
    return out


def grain_facts(stats: Iterable) -> dict:
    """``{alias: [fact, ...]}``: per table, each identifier that repeats, so a
    count of rows is not a count of that identifier's entities."""
    facts = {}
    for table in stats or []:
        notes = [
            f"{table.num_rows} rows, but the identifier {column} has {distinct} distinct values: "
            f"a row is not one {column}; counting rows does not count {column} entities "
            f"(count distinct {table.alias}.{column} for those)"
            for column, distinct in repeating_identifiers(table)
        ]
        if notes:
            facts[table.alias] = notes
    return facts


def parse_count_unit(unit: Optional[str]) -> Optional[tuple]:
    """A count column's declared unit: ``("rows", [aliases])`` for ``rows`` or
    ``rows of Table_0``, ``("distinct", ["Table_0.col", ...])`` for
    ``distinct Table_0.col[, Table_1.col]``; None when unparseable/absent."""
    text = (unit or "").strip()
    if not text:
        return None
    low = text.lower()
    if low == "rows":
        return ("rows", [])
    if low.startswith("rows of "):
        return ("rows", [a.strip() for a in text[8:].split(",") if a.strip()])
    if low.startswith("distinct "):
        cols = [c.strip().strip("()") for c in text[9:].split(",") if c.strip().strip("()")]
        return ("distinct", cols) if cols else None
    return None
