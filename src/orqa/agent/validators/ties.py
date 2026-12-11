"""Ties at a ranking cut: detecting them while pandas code runs, and steering
which tied rows a cut keeps.

A question such as "the three forums with the most districts" has no unique
answer when rows 3 and 4 hold the same count: the code keeps whichever tied
row pandas happened to place first. The answer is then one of several equally
correct ones. :class:`TieWatch` wraps the pandas calls that rank and cut
(``sort_values``/``value_counts`` mark a result as ranked; ``head``,
``iloc[0]``/``iloc[:n]``, ``nlargest``/``nsmallest`` and Series
``idxmax``/``idxmin`` cut it) and records every cut that falls inside a block
of equal values: how many rows tie (``pool``) and how many of them the cut
keeps (``pick``).

Given ``steering`` (for each recorded tie, in the order the code meets them,
the positions within the tied block to keep), the same cuts keep those rows
instead, so re-running the code once per choice yields every equally valid
answer (``PandasValidator._record_tie_alternatives``).

Per group, the same choice is made by ``GroupBy.rank(method="first")`` (rank
1 among rows tied at a group's top value), ``SeriesGroupBy.idxmax``/``idxmin``,
``GroupBy.head(n)`` on a ranked frame, and ``Series.mode()`` (several equally
common values, then the first taken): each tied group is one tie.

Not covered: ``first()``/``last()``/``nth()`` and ``drop_duplicates(keep=...)``
after a sort, and ties below a group's top rank. SQL: see ``sql_ties``.
"""
from __future__ import annotations

import itertools
import math
import sys
from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np
import pandas as pd
from pandas.core.groupby.generic import SeriesGroupBy
from pandas.core.groupby.groupby import GroupBy
from pandas.core.indexing import _iLocIndexer

# More equally valid answers than this and the question is not worth keeping:
# listing 171 alternatives (19 rows tied at 0, choose 2) helps no scorer.
MAX_TIE_ALTERNATIVES = 20

_ATTR = "_orqa_ranked"
# Marks a Series.mode() result holding several equally common values.
_TIED_SET = "_orqa_tied_set"
# The filename PandasValidator._exec compiles the generated code under: only
# cuts the generated code makes itself are watched or steered, never the
# head/iloc calls pandas makes internally.
USER_CODE_FILENAME = "<string>"


def _called_from_user_code(depth: int = 2) -> bool:
    try:
        return sys._getframe(depth).f_code.co_filename == USER_CODE_FILENAME
    except ValueError:
        return False


class TiedResultError(ValueError):
    """The result depends on how tied rows are ordered, in more ways than
    :data:`MAX_TIE_ALTERNATIVES`: no code change makes it unique, so the query
    fails without correction cycles."""


@dataclass
class CheckedResult:
    """What a validator sandbox run returns: the result, plus the ties the
    code cut through (picklable: crosses the sandbox queue)."""

    result: Any
    ties: list = field(default_factory=list)


def reference_json(value: Any) -> Any:
    """A result as LakeGen stores a reference (``reference_execution.
    _json_result``): a DataFrame as records, a Series as one ``{label: value}``
    record, a list as a list, a scalar as itself — so a stored alternative is
    compared exactly like ``reference_result``."""
    if isinstance(value, pd.DataFrame):
        return [reference_json(row) for row in value.to_dict(orient="records")]
    if isinstance(value, pd.Series):
        return [{str(key): reference_json(item) for key, item in value.items()}]
    if isinstance(value, dict):
        return {str(key): reference_json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [reference_json(item) for item in value]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, (pd.Timestamp, pd.Timedelta)):
        return str(value)
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    return value


def planned_sort_keys(plan: Any) -> list:
    """The columns a plan ranks by: each ``sort`` step's ``params.by`` (or its
    ``columns`` when it names no ``by``), and ``params.by`` of ``rank`` and
    ``limit`` steps. A tie is judged on these only (``TieWatch``): a column
    the code adds to the sort on its own is an arbitrary tie-break, not an
    order the question asked for."""
    steps = plan.get("steps") if isinstance(plan, dict) else getattr(plan, "steps", None)
    keys: list = []
    for step in steps or []:
        get = step.get if isinstance(step, dict) else (lambda k, d=None, _s=step: getattr(_s, k, d))
        op = get("op")
        params = get("params") or {}
        if op not in ("sort", "rank", "limit"):
            continue
        by = params.get("by") if isinstance(params, dict) else None
        if isinstance(by, str):
            by = [by]
        if not by and op == "sort":
            by = list(get("columns") or [])
        for key in by or []:
            if isinstance(key, str) and key not in keys:
                keys.append(key)
    return keys


def tie_combinations(ties: list) -> Optional[list]:
    """Every steering for ``ties`` (one tuple of kept positions per tie), or
    None when there are more than :data:`MAX_TIE_ALTERNATIVES`."""
    total = 1
    for tie in ties:
        total *= math.comb(int(tie["pool"]), int(tie["pick"]))
        if total > MAX_TIE_ALTERNATIVES:
            return None
    per_tie = [list(itertools.combinations(range(int(t["pool"])), int(t["pick"]))) for t in ties]
    return [list(choice) for choice in itertools.product(*per_tie)]


def _same(a: Any, b: Any) -> bool:
    try:
        if pd.isna(a) and pd.isna(b):
            return True
    except (TypeError, ValueError):
        pass
    try:
        return bool(a == b)
    except Exception:
        return False


def _rows_equal(frame: pd.DataFrame, i: int, j: int) -> bool:
    return all(_same(x, y) for x, y in zip(frame.iloc[i], frame.iloc[j]))


class TieWatch:
    """Install with :meth:`install`, undo with the function it returns."""

    def __init__(self, steering: Optional[list] = None, planned_keys: Optional[list] = None):
        self.steering = steering or []
        self.planned_keys = [str(k) for k in (planned_keys or [])]
        self.ties: list = []
        self._busy = False

    def _effective_keys(self, keys: list) -> list:
        """The sort keys a tie is judged on: those the plan names, in the
        code's order; all of them when the plan names none of them (the
        code's column names differ from the plan's)."""
        if not self.planned_keys:
            return list(keys)
        kept = [k for k in keys if str(k) in self.planned_keys]
        return kept or list(keys)

    # ----------------------------------------------------------- bookkeeping
    def _next_choice(self, pool: int, pick: int) -> Optional[tuple]:
        """The kept positions the steering asks for at this tie (recorded)."""
        index = len(self.ties)
        choice = None
        if index < len(self.steering):
            wanted = tuple(self.steering[index])
            if len(wanted) == pick and all(0 <= p < pool for p in wanted):
                choice = wanted
        return choice

    def _record(self, how: str, n: int, keys: list, value: Any, pool: int, pick: int) -> None:
        self.ties.append({
            "how": how, "n": int(n), "keys": [str(k) for k in keys],
            "value": str(value)[:60], "pool": int(pool), "pick": int(pick),
        })

    @staticmethod
    def _mark(obj: Any, keys: list, ascending: Any) -> None:
        try:
            obj.attrs = {**obj.attrs, _ATTR: {"keys": keys, "ascending": ascending}}
        except Exception:
            pass

    def _key_frame(self, obj: Any) -> Optional[pd.DataFrame]:
        """The ranking keys of a result marked as ranked, row-aligned (only
        the keys the plan names, see ``_effective_keys``)."""
        info = getattr(obj, "attrs", {}).get(_ATTR)
        if not info:
            return None
        keys = self._effective_keys(info["keys"])
        if isinstance(obj, pd.Series):
            return obj.to_frame("__value__").reset_index(drop=True) if keys == ["__self__"] else None
        if isinstance(obj, pd.DataFrame) and keys and all(k in obj.columns for k in keys):
            return obj[keys].reset_index(drop=True)
        return None

    @staticmethod
    def _sorted(keys: pd.DataFrame, ascending: Any) -> bool:
        first = keys.iloc[:, 0].dropna()
        asc = ascending[0] if isinstance(ascending, (list, tuple)) else ascending
        try:
            return bool(first.is_monotonic_increasing if asc else first.is_monotonic_decreasing)
        except Exception:
            return False

    def _cut(self, obj: Any, n: int, how: str, take, iloc_take):
        """Apply a cut of the first ``n`` rows of a ranked ``obj``; when it
        falls inside a block of equal keys, record the tie and, if steered,
        move the chosen tied rows to the front of the block first."""
        if self._busy or not n or n <= 0 or len(obj) <= n:
            return take(obj)
        self._busy = True
        try:
            if getattr(obj, "attrs", {}).get(_TIED_SET):
                pool, pick = len(obj), n
                choice = self._next_choice(pool, pick)
                self._record(f"mode() then {how}", n, ["__count__"], obj.iloc[0], pool, pick)
                if choice is None:
                    return take(obj)
                rest = [p for p in range(pool) if p not in choice]
                return take(iloc_take(obj, list(choice) + rest))
            keys = self._key_frame(obj)
            info = getattr(obj, "attrs", {}).get(_ATTR) or {}
            if keys is None or not self._sorted(keys, info.get("ascending", True)):
                return take(obj)
            if not _rows_equal(keys, n - 1, n):
                return take(obj)
            start = n - 1
            while start > 0 and _rows_equal(keys, start - 1, n - 1):
                start -= 1
            end = n + 1
            while end < len(keys) and _rows_equal(keys, end, n - 1):
                end += 1
            pool, pick = end - start, n - start
            choice = self._next_choice(pool, pick)
            self._record(how, n, list(keys.columns) if keys.columns[0] != "__value__" else ["__self__"], keys.iloc[n - 1, 0], pool, pick)
            if choice is None:
                return take(obj)
            rest = [p for p in range(pool) if p not in choice]
            order = (list(range(start)) + [start + p for p in choice]
                     + [start + p for p in rest] + list(range(end, len(obj))))
            return take(iloc_take(obj, order))
        except Exception:
            return take(obj)
        finally:
            self._busy = False

    # ---------------------------------------------------------------- install
    def install(self):
        """Wrap the pandas methods; returns the function that restores them."""
        watch = self
        originals: list = []

        def patch(owner, name, wrapper):
            originals.append((owner, name, getattr(owner, name)))
            setattr(owner, name, wrapper)

        orig_iloc_getitem = _iLocIndexer.__getitem__

        def iloc_take(obj, positions):
            return orig_iloc_getitem(obj.iloc, positions)

        for cls in (pd.DataFrame, pd.Series):
            orig_sort = cls.sort_values

            def sort_values(self, *args, _orig=orig_sort, **kwargs):
                out = _orig(self, *args, **kwargs)
                if not watch._busy:
                    target = self if kwargs.get("inplace") else out
                    if isinstance(target, pd.DataFrame):
                        by = kwargs.get("by", args[0] if args else None)
                        keys = list(by) if isinstance(by, (list, tuple)) else [by]
                    else:
                        keys = ["__self__"]
                    if target is not None:
                        watch._mark(target, keys, kwargs.get("ascending", True))
                return out

            patch(cls, "sort_values", sort_values)

            orig_vc = cls.value_counts

            def value_counts(self, *args, _orig=orig_vc, **kwargs):
                out = _orig(self, *args, **kwargs)
                if not watch._busy and kwargs.get("sort", True) and isinstance(out, pd.Series):
                    watch._mark(out, ["__self__"], kwargs.get("ascending", False))
                return out

            patch(cls, "value_counts", value_counts)

            orig_head = cls.head

            def head(self, n=5, _orig=orig_head):
                if not _called_from_user_code():
                    return _orig(self, n)
                return watch._cut(self, n, "head", lambda o: _orig(o, n), iloc_take)

            patch(cls, "head", head)

            for name in ("nlargest", "nsmallest"):
                orig_n = getattr(cls, name)

                def nfun(self, n=5, *args, _orig=orig_n, _name=name, **kwargs):
                    kept = _orig(self, n, *args, **kwargs)
                    if watch._busy or not _called_from_user_code():
                        return kept
                    watch._busy = True
                    try:
                        if isinstance(self, pd.Series):
                            every = _orig(self, n, *args, **{**kwargs, "keep": "all"})
                            keys = ["__self__"]
                            key_frame = every.to_frame("__value__").reset_index(drop=True)
                        else:
                            cols = kwargs.get("columns", args[0] if args else None)
                            cols = list(cols) if isinstance(cols, (list, tuple)) else [cols]
                            # Ties are judged on the planned columns only: a
                            # column the code adds can't hide them.
                            keys = watch._effective_keys(cols)
                            every = _orig(self, n, keys, keep="all")
                            key_frame = every[keys].reset_index(drop=True)
                        if len(every) <= len(kept):
                            return kept
                        start = n - 1
                        while start > 0 and _rows_equal(key_frame, start - 1, n - 1):
                            start -= 1
                        pool, pick = len(every) - start, n - start
                        choice = watch._next_choice(pool, pick)
                        watch._record(_name, n, keys, key_frame.iloc[n - 1, 0], pool, pick)
                        if choice is None:
                            return kept
                        return iloc_take(every, list(range(start)) + [start + p for p in choice])
                    except Exception:
                        return kept
                    finally:
                        watch._busy = False

                patch(cls, name, nfun)

        for name in ("idxmax", "idxmin"):
            orig_i = getattr(pd.Series, name)

            def ifun(self, *args, _orig=orig_i, _name=name, **kwargs):
                label = _orig(self, *args, **kwargs)
                if watch._busy or not _called_from_user_code():
                    return label
                watch._busy = True
                try:
                    values = self[self.notna()]
                    best = values.max() if _name == "idxmax" else values.min()
                    tied = list(values.index[values == best])
                    if len(tied) <= 1:
                        return label
                    choice = watch._next_choice(len(tied), 1)
                    watch._record(_name, 1, ["__self__"], best, len(tied), 1)
                    return tied[choice[0]] if choice else label
                except Exception:
                    return label
                finally:
                    watch._busy = False

            patch(pd.Series, name, ifun)

        # ---- per group -------------------------------------------------
        orig_mode = pd.Series.mode

        def mode(self, *args, _orig=orig_mode, **kwargs):
            out = _orig(self, *args, **kwargs)
            if not watch._busy and len(out) > 1 and _called_from_user_code():
                try:
                    out.attrs = {**out.attrs, _TIED_SET: True}
                except Exception:
                    pass
            return out

        patch(pd.Series, "mode", mode)

        def group_ids(gb) -> np.ndarray:
            return np.asarray(gb.ngroup())

        orig_grank = GroupBy.rank

        def grank(self, *args, _orig=orig_grank, **kwargs):
            out = _orig(self, *args, **kwargs)
            if (watch._busy or not _called_from_user_code() or kwargs.get("method", "average") != "first"
                    or kwargs.get("pct", False) or not isinstance(self._selected_obj, pd.Series)):
                return out
            watch._busy = True
            try:
                values = self._selected_obj
                ascending = kwargs.get("ascending", True)
                frame = pd.DataFrame({"g": group_ids(self), "v": values.to_numpy(), "p": np.arange(len(values))})
                frame = frame[frame["v"].notna() & (frame["g"] >= 0)]
                best = frame.groupby("g")["v"].transform("min" if ascending else "max")
                tops = frame[frame["v"] == best]
                moved = False
                order = frame["p"].to_numpy().copy()
                position_of = {p: i for i, p in enumerate(frame["p"].to_numpy())}
                for g, block in tops.groupby("g", sort=True):
                    rows = block["p"].tolist()  # appearance order
                    if len(rows) < 2:
                        continue
                    choice = watch._next_choice(len(rows), 1)
                    watch._record("groupby.rank(first)", 1, ["__self__"], block["v"].iloc[0], len(rows), 1)
                    if choice and choice[0] != 0:
                        # the chosen row takes the first appearance slot of the block
                        a, b = position_of[rows[0]], position_of[rows[choice[0]]]
                        order[a], order[b] = order[b], order[a]
                        moved = True
                if not moved:
                    return out
                frame = frame.assign(p=order)
                ranked = frame.sort_values(["g", "v", "p"], ascending=[True, ascending, True], kind="mergesort")
                ranks = ranked.groupby("g").cumcount().to_numpy() + 1
                result = np.full(len(values), np.nan)
                result[ranked.index.to_numpy()] = ranks
                return pd.Series(result, index=values.index, name=out.name)
            except Exception:
                return out
            finally:
                watch._busy = False

        patch(GroupBy, "rank", grank)

        for name in ("idxmax", "idxmin"):
            orig_gi = getattr(SeriesGroupBy, name)

            def gidx(self, *args, _orig=orig_gi, _name=name, **kwargs):
                out = _orig(self, *args, **kwargs)
                if watch._busy or not _called_from_user_code() or not isinstance(out, pd.Series):
                    return out
                watch._busy = True
                try:
                    values = self._selected_obj
                    frame = pd.DataFrame({"g": group_ids(self), "v": values.to_numpy()}, index=values.index)
                    frame = frame[frame["v"].notna() & (frame["g"] >= 0)]
                    best = frame.groupby("g")["v"].transform("max" if _name == "idxmax" else "min")
                    tied = frame[frame["v"] == best]
                    steered = out.copy()
                    changed = False
                    for g, block in tied.groupby("g", sort=True):
                        labels = list(block.index)
                        if len(labels) < 2:
                            continue
                        choice = watch._next_choice(len(labels), 1)
                        watch._record(f"groupby.{_name}", 1, ["__self__"], block["v"].iloc[0], len(labels), 1)
                        if choice and choice[0] != 0 and 0 <= g < len(steered):
                            steered.iloc[g] = labels[choice[0]]
                            changed = True
                    return steered if changed else out
                except Exception:
                    return out
                finally:
                    watch._busy = False

            patch(SeriesGroupBy, name, gidx)

        orig_ghead = GroupBy.head

        def ghead(self, n=5, _orig=orig_ghead):
            out = _orig(self, n)
            if watch._busy or not _called_from_user_code() or n <= 0:
                return out
            watch._busy = True
            try:
                obj = self.obj
                keys = watch._key_frame(obj)
                info = getattr(obj, "attrs", {}).get(_ATTR) or {}
                if keys is None:
                    return out
                ids = group_ids(self)
                selected = []
                changed = False
                for g in sorted(set(ids[ids >= 0].tolist())):
                    rows = np.flatnonzero(ids == g).tolist()  # positions, in the ranked order
                    if len(rows) <= n or not _rows_equal(keys, rows[n - 1], rows[n]):
                        selected.extend(rows[:n])
                        continue
                    start = n - 1
                    while start > 0 and _rows_equal(keys, rows[start - 1], rows[n - 1]):
                        start -= 1
                    end = n + 1
                    while end < len(rows) and _rows_equal(keys, rows[end], rows[n - 1]):
                        end += 1
                    pool, pick = end - start, n - start
                    choice = watch._next_choice(pool, pick)
                    watch._record("groupby.head", n, list(keys.columns), keys.iloc[rows[n - 1], 0], pool, pick)
                    chosen = list(choice) if choice else list(range(pick))
                    changed = changed or chosen != list(range(pick))
                    selected.extend(rows[:start] + [rows[start + c] for c in chosen])
                if not changed:
                    return out
                return iloc_take(obj, sorted(selected))
            except Exception:
                return out
            finally:
                watch._busy = False

        patch(GroupBy, "head", ghead)

        def iloc_getitem(self, key):
            if not watch._busy and _called_from_user_code():
                first = key[0] if isinstance(key, tuple) else key
                if isinstance(first, (int, np.integer)) and not isinstance(first, bool) and first == 0:
                    return watch._cut(self.obj, 1, "iloc[0]",
                                      lambda o: orig_iloc_getitem(o.iloc, key), iloc_take)
                if (isinstance(first, slice) and first.start in (None, 0) and first.step in (None, 1)
                        and isinstance(first.stop, (int, np.integer)) and first.stop > 0):
                    return watch._cut(self.obj, int(first.stop), "iloc[:n]",
                                      lambda o: orig_iloc_getitem(o.iloc, key), iloc_take)
            return orig_iloc_getitem(self, key)

        patch(_iLocIndexer, "__getitem__", iloc_getitem)

        def restore():
            for owner, name, original in reversed(originals):
                setattr(owner, name, original)

        return restore
