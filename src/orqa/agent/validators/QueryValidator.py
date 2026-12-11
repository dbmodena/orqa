from abc import ABC, abstractmethod
from typing import List, Dict, Tuple, Any
import difflib
import logging
import math
import os
import pickle
import time
import queue as queue_module
import re
import multiprocessing as mp
import numbers
import unicodedata
import warnings
from datetime import date, datetime
import numpy as np
import pandas as pd

# Generated code routinely computes correlations/statistics over messy
# real-world data, where a constant (zero-variance) column makes the result
# mathematically undefined (0/0 = NaN) rather than wrong — numpy's
# cov/corrcoef internals (df.corr(), Series.corr()) print a RuntimeWarning
# for this well-defined edge case regardless, which reads as an alarming
# crash signal it isn't. Silenced by _sandbox_worker (below) around the
# actual execution — just this message family, not RuntimeWarning at
# large, so a genuine numeric problem (e.g. a real overflow) still surfaces.
_BENIGN_NUMPY_STATS_WARNING = r"(invalid value encountered|divide by zero encountered|Degrees of freedom)"

from orqa.utils import prepare_dataframe
from .ties import CheckedResult, TiedResultError  # noqa: F401 (TiedResultError: re-exported)
from orqa.agent.planning.grain import parse_count_unit
from orqa.utils import memory_guard
from orqa.utils.undecodable_names import escaped_literal, is_undecodable, resolve_undecodable_name


def _spellings(column: str) -> tuple:
    """How generated code can write a column name inside quotes: as it is,
    and for a header holding U+FFFD also with the ASCII escape \\ufffd the
    prompts teach."""
    if is_undecodable(column):
        return column, escaped_literal(column)[1:-1]
    return (column,)

TECHNICAL_TERMS = [
    'dataframe', 'dataframes', 'dataset', 'datasets',
    'schema', 'dtype', 'index', 'indices',
    'null', 'nan', 'none',
    'record', 'records', 'row', 'rows',
    'column', 'columns', 'field', 'fields',
    'table', 'tables', 'entry', 'entries',
    'query', 'select', 'distinct',
    'join', 'merge', 'union', 'concat',
    'groupby', 'group by', 'order by',
    'pivot', 'unpivot', 'melt',
    'primary key', 'foreign key',
    'pd.', 'df.', 'sql', 'duckdb',
    'str.lower', 'astype', 'fillna', 'dropna',
    'coefficient',
    'pearson', 'spearman', 'kendall',
    'covariance', 'r-squared',
    'percentile', 'quantile', 'variance',
    'p-value', 'hypothesis', 'significance',
    'aggregate', 'aggregation',
    'reshape', 'subset', 'slice',
]

TERM_SUGGESTIONS = {
    'join':        '"combine", "match", or "link" — e.g. "link customers with their orders".',
    'merge':       '"combine" or "bring together" — e.g. "combine sales data with location info".',
    'coefficient': 'Drop it — ask "how much do X and Y correlate" or "is there a correlation between X and Y" without naming the statistic.',
    'pearson':     'Drop the method name — ask "how much do X and Y correlate" or "is there a correlation between X and Y", never which formula computes it.',
    'spearman':    'Drop the method name — ask "how much do X and Y correlate" or "is there a correlation between X and Y", never which formula computes it.',
    'kendall':     'Drop the method name — ask "how much do X and Y correlate" or "is there a correlation between X and Y", never which formula computes it.',
    'groupby':     '"for each" or "broken down by" — e.g. "average revenue for each region".',
    'group by':    '"for each" or "per" — e.g. "total sales per category".',
    'aggregate':   '"total" or "combined" — e.g. "total revenue per store".',
    'aggregation': '"summary" or "total" — e.g. "summary of sales by region".',
    'filter':      '"where", "only", or "that have" — e.g. "restaurants with more than 10 inspections".',
    'query':       'Describe the business question directly — e.g. "Which customers spent the most last month?".',
    'select':      '"find", "show", or "list" — e.g. "Show the top 10 restaurants by revenue".',
    'pivot':       '"broken down by" or "compared across" — e.g. "Revenue across regions and categories".',
    'null':        '"missing" or "without a value" — e.g. "restaurants without a listed address".',
    'nan':         '"missing" or "not available" — e.g. "restaurants where the phone number is not available".',
    'none':        '"missing" or "not available" — e.g. "restaurants without a listed address".',
    'schema':      'Describe the data directly — e.g. "restaurant name, address, and inspection date".',
    'dataframe':   '"data" or describe the subject — e.g. "the restaurant data".',
    'dataframes':  '"data" or describe the subject — e.g. "the restaurant data".',
    'dataset':     '"data" or name the subject — e.g. "the inspection records".',
    'datasets':    '"data" or name the subject — e.g. "the inspection records".',
    'row':         'Name the subject — e.g. "each restaurant" instead of "each row".',
    'rows':        'Name the subject — e.g. "restaurants" instead of "rows".',
    'column':      'Name the information — e.g. "the restaurant name" instead of "the name column".',
    'columns':     'Name the information — e.g. "the name and address" instead of "the columns".',
    'table':       'Name the subject directly — e.g. "the restaurants" instead of "the table".',
    'tables':      'Name the subject directly — e.g. "the restaurants" instead of "the tables".',
    'field':       'Name the information — e.g. "the phone number" instead of "the field".',
    'fields':      'Name the information — e.g. "the phone number and address" instead of "the fields".',
    'record':      'Name the subject — e.g. "each restaurant" instead of "each record".',
    'records':     'Name the subject — e.g. "restaurants" instead of "records".',
    'entry':       'Name the subject — e.g. "each inspection" instead of "each entry".',
    'entries':     'Name the subject — e.g. "inspections" instead of "entries".',
    'index':       'Name what distinguishes it — e.g. describe the identifying detail, not "the index".',
    'indices':     'Name what distinguishes them, or name the subject directly instead of "indices".',
    'union':       '"combined" or "across both" — e.g. "restaurants across both lists".',
}


logger = logging.getLogger(__name__)


# Cap on error text shipped back from the sandbox: exception messages can
# embed whole DataFrame reprs, and the text ends up verbatim in LLM feedback.
_SANDBOX_ERROR_MAX_CHARS = 2000


def _default_memory_limit_mb() -> int:
    """Half the machine's RAM. The judge-time executor runs the same code
    with no limit at all, so a validator limit far below the machine (the
    former 512 MB) rejected correct queries over 64M-row tables: a COUNT
    DISTINCT in DuckDB, a plain left merge in pandas."""
    try:
        total = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
        return max(2048, int(total / 2 / (1024 ** 2)))
    except (ValueError, OSError, AttributeError):
        return 4096


def _sandbox_error_text(e: BaseException) -> str:
    if isinstance(e, KeyError) and len(e.args) == 1 and isinstance(e.args[0], str):
        # str(KeyError(msg)) is repr(msg): every KeyError hint crossed back
        # quoted, with its line breaks as "\n" and every backslash doubled —
        # `df["Total �"]` reached the model as `df["Total \\ufffd"]`,
        # which is another name. The in-process path reads args[0] already.
        msg = e.args[0] or type(e).__name__
    else:
        msg = str(e) or type(e).__name__
    if len(msg) > _SANDBOX_ERROR_MAX_CHARS:
        msg = msg[:_SANDBOX_ERROR_MAX_CHARS] + " … [truncated]"
    return msg


def _is_allocation_failure(e: BaseException) -> bool:
    text = str(e).strip().lower()
    return not text or "unable to allocate" in text or "bad_alloc" in text or "out of memory" in text


def _sandbox_worker(queue: mp.Queue, fn, args: tuple, cap=None) -> None:
    """Execute *fn* inside the sandbox process.

    The parent process enforces a timeout via p.join(timeout=...).
    Memory: ``cap`` (memory_guard.ChildCap) puts this process in its own
    cgroup with a kernel-enforced limit, or sets its data limit; the parent
    also polls the machine's free memory.

    Every outcome — including BaseException escapes like a generated
    ``raise SystemExit`` and results the queue cannot pickle — must be
    reported through the queue: an empty queue makes the parent report a
    misleading "sandbox crashed" error.
    """
    memory_guard.child_cap_enter(cap)
    try:
        # Out of memory, the kernel kills this process, not the run that
        # forked it: a filter copying most of a 45 GB table (nyc taxi trips)
        # then fails as this code's error (exit -9), the run goes on.
        with open("/proc/self/oom_score_adj", "w") as f:
            f.write("1000")
    except OSError:
        pass
    try:
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore", category=RuntimeWarning, message=_BENIGN_NUMPY_STATS_WARNING
            )
            result = fn(*args)
    except MemoryError as e:
        # The validators raise MemoryError with a specific diagnosis (which
        # join exploded, how large the result is); only a bare interpreter
        # MemoryError (empty message) gets the generic text.
        queue.put((
            "error",
            "MemoryError",
            # Under RLIMIT_DATA a failed allocation (numpy's "Unable to
            # allocate", Arrow's or C++'s bad_alloc, a bare MemoryError) is the
            # cap's doing; a validator's own diagnosis is kept.
            memory_guard.child_cap_feedback(cap)
            if cap is not None and cap.rlimit and _is_allocation_failure(e) else
            _sandbox_error_text(e) if str(e).strip() else (
                "The code ran out of memory. "
                "Likely cause: a huge intermediate result (a join on a non-unique key, a cartesian product, "
                "a sort or distinct over the whole raw table).\n"
                "Fix: filter and aggregate before joining, select only the needed columns, join on the full key."
            )
        ))
        return
    except BaseException as e:
        # BaseException on purpose: generated code can raise SystemExit /
        # KeyboardInterrupt, which `except Exception` would let kill the
        # worker silently (empty queue -> bogus "segfault" report upstream).
        queue.put(("error", type(e).__name__, _sandbox_error_text(e)))
        return

    # mp.Queue pickles in a background feeder thread, so an unpicklable
    # result raises AFTER put() returns and the item is silently lost.
    # Pre-pickle here so the failure is caught and reported as feedback.
    try:
        payload = pickle.dumps(result)
    except MemoryError:
        queue.put((
            "error",
            "MemoryError",
            "Query result too large to return from the sandbox.\n"
            "Fix: aggregate or filter the result down before returning it."
        ))
        return
    except BaseException as e:
        queue.put((
            "error",
            "TypeError",
            f"Query result of type {type(result).__name__!r} cannot be "
            f"returned from the sandbox ({_sandbox_error_text(e)}).\n"
            "End the query with a DataFrame, Series, or plain Python value."
        ))
        return
    queue.put(("ok", payload))


# Exception types the sandbox worker may report back by name. Anything
# unknown becomes RuntimeError (message text is preserved either way).
SANDBOX_EXC_TYPES = {
    "KeyError": KeyError, "ValueError": ValueError, "TypeError": TypeError,
    "MemoryError": MemoryError, "SyntaxError": SyntaxError,
    "IndentationError": SyntaxError, "TabError": SyntaxError,
    "TimeoutError": TimeoutError, "NameError": NameError,
    "AttributeError": AttributeError, "IndexError": IndexError,
    "ZeroDivisionError": ZeroDivisionError, "OverflowError": OverflowError,
    "RecursionError": RecursionError, "ImportError": ImportError,
    "ModuleNotFoundError": ImportError, "ArithmeticError": ArithmeticError,
    "FloatingPointError": ArithmeticError, "UnicodeDecodeError": ValueError,
    "UnicodeEncodeError": ValueError, "StopIteration": RuntimeError,
    "SystemExit": RuntimeError, "KeyboardInterrupt": RuntimeError,
    "MergeError": ValueError, "ParserError": ValueError,
    "OutOfBoundsDatetime": ValueError, "InvalidIndexError": KeyError,
    "DataError": ValueError, "SpecificationError": ValueError,
    "DuplicateLabelError": ValueError, "IndexingError": IndexError,
    # duckdb exceptions the SQL validator doesn't translate itself.
    "OutOfMemoryException": MemoryError, "CatalogException": KeyError,
    "SyntaxException": SyntaxError,
}


def run_in_sandbox(fn, args: tuple = (), *, timeout: float, exc_types: "dict | None" = None) -> Any:
    """Run ``fn(*args)`` in a forked child and return its result.

    The child shares the parent's frames copy-on-write and is the OOM
    killer's first choice (_sandbox_worker), so code that copies a huge
    table fails as its own error instead of killing the run. Exceptions come
    back by type name, mapped through ``exc_types`` (``SANDBOX_EXC_TYPES``).
    """
    exc_types = SANDBOX_EXC_TYPES if exc_types is None else exc_types
    # Heavy work waits while the memory watchdog has paused it (others hold
    # the machine's memory).
    memory_guard.wait_if_paused("a code run")
    result_queue = mp.Queue()
    # The child's own memory cap (kernel-enforced with a delegated cgroup).
    cap = memory_guard.child_cap_begin()
    p = mp.Process(
        target=_sandbox_worker,
        args=(result_queue, fn, args, cap),
        daemon=True,
    )
    # The machine's free memory when the child starts: the child is stopped
    # when it takes the machine under the floor (memory_guard), well before
    # the kernel's OOM killer, which acts only once the machine thrashes.
    free_at_start = memory_guard.available_bytes()
    try:
        p.start()
    except BaseException:
        memory_guard.child_cap_end(cap)
        raise
    cap_info: dict = {}
    try:
        # Read the queue WHILE the worker runs. mp.Queue feeds its payload
        # through a pipe from a background thread, and the child cannot exit
        # until the parent has drained it: joining first (what this used to
        # do) deadlocked on any result above the pipe buffer (~64 KB, a few
        # thousand rows) until the timeout, which was then reported as a
        # cartesian product.
        deadline = time.monotonic() + timeout
        message = None
        while message is None:
            try:
                message = result_queue.get(timeout=0.2)
            except queue_module.Empty:
                free = memory_guard.sandbox_should_stop(free_at_start) if p.is_alive() else None
                if free is not None:
                    p.kill()
                    p.join()
                    raise MemoryError(memory_guard.sandbox_memory_feedback(free))
                if not p.is_alive():
                    # Dead without a message: one last short read, the feeder
                    # thread may have flushed just before exit.
                    try:
                        message = result_queue.get(timeout=2)
                    except queue_module.Empty:
                        break
                elif time.monotonic() > deadline:
                    p.kill()
                    p.join()
                    raise TimeoutError(
                        f"The code ran for more than {timeout}s and was stopped.\n"
                        "Likely causes: a join on a non-unique or missing key (a cartesian product), "
                        "a row-by-row loop or apply over a large table, a sort/distinct over the whole "
                        "raw table, or a regex over millions of rows.\n"
                        "Fix: join on the full key the plan declares, filter and aggregate before joining, "
                        "and use vectorised column operations instead of loops or apply."
                    )
        p.join(timeout=10)
        if p.is_alive():
            p.kill()
            p.join()
    finally:
        if p.is_alive():
            p.kill()
            p.join()
        cap_info = memory_guard.child_cap_end(cap, p.exitcode)

    if message is None:
        exit_code = p.exitcode
        if cap_info.get("oom_kill"):
            raise MemoryError(memory_guard.child_cap_feedback(cap))
        hint = (
            " Exit code -9 usually means the OS killed it (out of memory)."
            if exit_code == -9 else ""
        )
        raise RuntimeError(
            f"Sandbox process exited unexpectedly without returning a result "
            f"(exit code: {exit_code}).{hint}\n"
            "The code may have crashed the interpreter or been killed by the OS.\n"
            "Fix: reduce the data processed — pre-filter rows, select fewer "
            "columns, or aggregate earlier."
        )

    status, *rest = message
    if status == "error":
        exc_type_name, exc_msg = rest[0], rest[1]
        exc_type = exc_types.get(exc_type_name, RuntimeError)
        if exc_type is RuntimeError and exc_type_name not in exc_types:
            exc_msg = f"{exc_type_name}: {exc_msg}"
        raise exc_type(exc_msg)

    # The worker ships the result pre-pickled (see _sandbox_worker).
    try:
        return pickle.loads(rest[0])
    except Exception as exc:
        raise RuntimeError(
            f"Sandbox result could not be decoded: {exc}\n"
            "End the query with a DataFrame, Series, or plain Python value."
        )


class QueryValidator(ABC):

    # LakeGen re-executes every reference_code with 180 s for loading its
    # tables AND running it (reference_execution.py): code LakeGen would stop
    # is rejected here. None: that budget minus the tables' load time, as
    # utils.prepare_dataset measured it (df.attrs["orqa_load_seconds"]).
    LAKEGEN_TIMEOUT   = 180
    MIN_TIMEOUT       = 10
    DEFAULT_TIMEOUT   = None
    # None: half the machine's RAM (see _default_memory_limit_mb).
    DEFAULT_MEM_LIMIT = None

    def __init__(
        self,
        dataframes:   List,
        table_names:  List[str],
        lookup_dict:  dict,
        mem_limit_mb: "int | None" = DEFAULT_MEM_LIMIT,
        timeout:      "int | None" = DEFAULT_TIMEOUT,
    ):
        self.dataframes   = dataframes
        self.table_names  = table_names
        self.lookup_dict  = lookup_dict
        self.mem_limit_mb = mem_limit_mb or _default_memory_limit_mb()
        self.timeout      = timeout if timeout is not None else self._lakegen_timeout(dataframes)

        self.validation_errors: list = []
        self.good_queries:      dict = {}
        self.errors:            list = []
        # Aliases the QUESTION leaked (set by _check_table_names_in_question).
        # Kept separate from `unused_tables`, which that check also writes but
        # with the OPPOSITE meaning (the aliases it did NOT find) — reusing one
        # attribute for both made the leak feedback name the wrong tables.
        self.question_table_leaks: set = set()

    # ------------------------------------------------------------------
    # Table Name Sanitization
    # ------------------------------------------------------------------
    @staticmethod
    def _sanitize_name(name: str) -> str | None:
        """Convert a single table name to a valid Python identifier.

        Rules:
        1. Replace all non-alphanumeric, non-underscore characters with '_'
        2. If result starts with a digit, prefix with '_'
        3. If result is empty or all underscores, return None
           (caller handles fallback with Table_{index})
        """
        # Replace all non-alphanumeric, non-underscore characters with '_'
        sanitized = re.sub(r'[^A-Za-z0-9_]', '_', name)

        # If result is empty or all underscores, return None
        if not sanitized or all(c == '_' for c in sanitized):
            return None

        # If result starts with a digit, prefix with '_'
        if sanitized[0].isdigit():
            sanitized = '_' + sanitized

        return sanitized

    def _sanitize_table_names(self, names: list[str]) -> tuple[list[str], dict[str, str]]:
        """Sanitize a list of table names, resolving collisions.

        For each name in *names*:
        1. Call ``_sanitize_name()``; use ``Table_{index}`` as fallback when
           the result is None (all-illegal-character names).
        2. Resolve collisions by appending numeric suffixes (``_2``, ``_3``, …).

        Returns:
            (sanitized_names, rewrite_map) where *rewrite_map* maps each
            original name to its sanitized counterpart (only entries that
            actually changed are included).
        """
        sanitized_names: list[str] = []
        rewrite_map: dict[str, str] = {}
        seen: dict[str, int] = {}  # base_name -> count of times seen

        for index, raw_name in enumerate(names):
            base = self._sanitize_name(raw_name)
            if base is None:
                base = f"Table_{index}"

            # Resolve collisions
            if base in seen:
                seen[base] += 1
                unique_name = f"{base}_{seen[base]}"
                # Keep incrementing if the suffixed name also collides
                while unique_name in seen:
                    seen[base] += 1
                    unique_name = f"{base}_{seen[base]}"
                seen[unique_name] = 1
                sanitized_names.append(unique_name)
                rewrite_map[raw_name] = unique_name
            else:
                seen[base] = 1
                sanitized_names.append(base)
                if raw_name != base:
                    rewrite_map[raw_name] = base

        return sanitized_names, rewrite_map

    def _rewrite_query(self, query: str, rewrite_map: dict[str, str]) -> str:
        """Replace all occurrences of original table names in query with sanitized versions.

        Keys are processed longest-first to avoid partial replacements when one
        name is a prefix of another.  Uses word-boundary regex (``\\b``) so that
        only standalone identifier occurrences are replaced.
        """
        # Sort by length descending so longer names are replaced first
        for original in sorted(rewrite_map.keys(), key=len, reverse=True):
            sanitized = rewrite_map[original]
            query = re.sub(rf'\b{re.escape(original)}\b', sanitized, query)
        return query

    # ------------------------------------------------------------------
    # Sandbox
    # ------------------------------------------------------------------
    # Exception types the sandbox worker may report back by name (see
    # SANDBOX_EXC_TYPES).
    _SANDBOX_EXC_TYPES = SANDBOX_EXC_TYPES

    @classmethod
    def _lakegen_timeout(cls, dataframes: List) -> int:
        loading = sum(float(getattr(df, "attrs", {}).get("orqa_load_seconds", 0.0)) for df in dataframes or [])
        return max(cls.MIN_TIMEOUT, math.floor(cls.LAKEGEN_TIMEOUT - loading))

    def _run_in_sandbox(self, fn, args: tuple = ()) -> Any:
        return run_in_sandbox(fn, args, timeout=self.timeout, exc_types=self._SANDBOX_EXC_TYPES)

    # ------------------------------------------------------------------
    # Expected-result-type enforcement (plan contract)
    # ------------------------------------------------------------------

    @staticmethod
    def _total_rows(result: Any) -> int:
        """The row count of the full result: the sandbox ships only the
        head of a large frame and notes the true count on it."""
        try:
            return int(result.attrs.get("orqa_total_rows", len(result)))
        except Exception:
            return len(result)

    @staticmethod
    def _all_null_columns(result: Any) -> list:
        """Columns of a non-empty result that hold no value in any row
        (a Series counts as one column named by it)."""
        try:
            if isinstance(result, pd.DataFrame):
                if result.empty:
                    return []
                return [str(c) for c in result.columns if result[c].isna().all()]
            if isinstance(result, pd.Series):
                return [str(result.name) if result.name is not None else "the result"] if len(result) and result.isna().all() else []
        except Exception:
            return []
        return []

    @classmethod
    def _describe_result_shape(cls, result: Any) -> str:
        """Human-readable one-liner of what the executed result actually is,
        for the mismatch feedback message."""
        try:
            if isinstance(result, pd.DataFrame):
                return (
                    f"a DataFrame with {cls._total_rows(result)} row(s) and "
                    f"{result.shape[1]} column(s) ({', '.join(map(str, result.columns[:6]))}"
                    f"{', …' if result.shape[1] > 6 else ''})"
                )
            if isinstance(result, pd.Series):
                return f"a Series of {cls._total_rows(result)} value(s) (dtype {result.dtype})"
            if isinstance(result, bool):
                return f"a boolean ({result})"
            if isinstance(result, numbers.Number):
                return f"a single number ({result})"
            if isinstance(result, str):
                shown = result if len(result) <= 60 else result[:60] + "…"
                return f"a string ({shown!r})"
            if isinstance(result, (list, tuple)):
                return f"a {type(result).__name__} of {len(result)} element(s)"
        except Exception:
            pass
        return f"a {type(result).__name__}"

    @staticmethod
    def _unwrap_scalar(r: Any) -> Any:
        """1x1 DataFrame or 1-element Series/list -> the inner scalar value."""
        try:
            if isinstance(r, pd.DataFrame) and r.shape == (1, 1):
                return r.iloc[0, 0]
            if isinstance(r, pd.Series) and len(r) == 1:
                return r.iloc[0]
            if isinstance(r, (list, tuple)) and len(r) == 1:
                return r[0]
        except Exception:
            pass
        return r

    @classmethod
    def _matches_expected_result_type(cls, result: Any, expected: str) -> bool:
        """True when ``result``'s shape satisfies the plan's declared
        ``expected_result_type``.

        Deliberately generous at the borders so the check catches GROSS
        mismatches (a 50-row table where one number was promised; a bare
        number where a per-group table was promised) without burning
        correction cycles on packaging trivia:
          * a 1x1 DataFrame / 1-element Series wrapping a scalar counts as
            that scalar type;
          * an indexed Series counts as 'table' (a per-group aggregate
            legitimately comes back as a Series);
          * a single-column DataFrame counts as 'list'.
        Polars frames/series are duck-typed via shape/len rather than
        imported here.
        """
        _unwrap_scalar = cls._unwrap_scalar

        is_df = isinstance(result, pd.DataFrame) or (
            hasattr(result, "shape") and hasattr(result, "columns")
        )
        is_series = (not is_df) and (
            isinstance(result, pd.Series)
            or (hasattr(result, "dtype") and hasattr(result, "__len__") and not isinstance(result, str))
        )

        if expected == "table":
            return is_df or is_series
        if expected == "list":
            if is_series or isinstance(result, (list, tuple)):
                return True
            if is_df:
                try:
                    return result.shape[1] == 1
                except Exception:
                    return False
            return False

        scalar = _unwrap_scalar(result)
        # np.bool_ covers numpy's boolean scalar under BOTH numpy 1.x
        # (numpy.bool_) and 2.x (numpy.bool) — it is not a subclass of
        # Python bool, so isinstance(scalar, bool) alone misses it.
        is_bool = isinstance(scalar, (bool, np.bool_))
        if expected == "boolean":
            # bool first: bool is a subclass of int, so the number branch
            # would otherwise swallow it.
            return is_bool
        if expected == "number":
            if is_bool:
                return False
            return isinstance(scalar, numbers.Number) or (
                hasattr(scalar, "item") and isinstance(getattr(scalar, "item", lambda: None)(), numbers.Number)
            )
        if expected == "text":
            return isinstance(scalar, str)
        return True  # unknown/absent declaration — nothing to enforce

    def _check_expected_result_type(self, query: dict, result: Any) -> None:
        """Enforce the plan's declared result contract on the executed result.

        Raises ``ValueError`` with a correction-ready message when the
        result's shape contradicts ``expected_result_type`` — the message is
        what the coding agent sees in its correction prompt, so it names the
        contract, what actually came back, and what to change.
        """
        expected = str(query.get("expected_result_type") or "").strip().lower()
        if expected not in ("table", "list", "number", "text", "boolean"):
            return  # no declared contract (older plans) — nothing to enforce
        if self._matches_expected_result_type(result, expected):
            return

        description = str(query.get("expected_result_description") or "").strip()
        described = f'\nThe plan describes the expected result as: "{description}"' if description else ""
        raise ValueError(
            "RESULT TYPE MISMATCH — the executed result does not have the "
            "shape the approved plan promised.\n"
            f"Expected result type (from the plan): '{expected}'.{described}\n"
            f"The code actually returned: {self._describe_result_shape(result)}.\n"
            "Fix the CODE's final result — do not change the question or the "
            "plan: "
            + {
                "number": "end with the single numeric value itself (e.g. "
                          "`result = float(total)`), not a DataFrame of "
                          "context columns around it.",
                "boolean": "end with the single True/False answer itself "
                           "(e.g. `result = bool(condition)`), not a "
                           "DataFrame or a count.",
                "text": "end with the single string value itself (e.g. the "
                        "winning category's name), not a table containing it.",
                "list": "end with one Series / single-column selection of "
                        "the values, not a multi-column DataFrame or a "
                        "single scalar.",
                "table": "end with the tabular result (a DataFrame, or a "
                         "per-group Series), not a lone scalar value.",
            }[expected]
        )

    def _check_result_finite(self, result: Any) -> None:
        """Reject a NaN/inf scalar final answer.

        A `number`-typed result is the plan's single final answer, so NaN/inf
        means the underlying computation is mathematically undefined (e.g. a
        correlation coefficient with zero variance on one side, or a ratio
        dividing by zero) — never a valid business answer, regardless of how
        many tables fed into it. Unlike ``_is_empty_result``/
        ``_empty_result_is_error`` (gated off for multi-table queries because
        sample-data key mismatches can legitimately yield zero rows), this
        check always applies: an undefined number is never the right shape
        for ANY query, single- or multi-table.
        """
        scalar = self._unwrap_scalar(result)
        if isinstance(scalar, bool) or isinstance(scalar, np.bool_):
            return
        if not isinstance(scalar, numbers.Number):
            return
        try:
            finite = math.isfinite(float(scalar))
        except (TypeError, ValueError):
            return
        if finite:
            return
        raise ValueError(
            "UNDEFINED RESULT — the executed result is NaN/infinite, not a "
            "valid business answer.\n"
            "This usually means a correlation (or other ratio) was computed "
            "against a column that has zero variance in this query's scope "
            "(e.g. an averaged year derived from a table already filtered "
            "to a single year), or a division landed on zero.\n"
            "Fix the CODE if the zero-variance/zero-denominator input is a "
            "mistake; if the input is genuinely constant given the plan's "
            "own scope, the question cannot be meaningfully answered this "
            "way and the PLAN needs a different final computation."
        )

    def _check_result_not_all_null(self, result: Any, ordered_names: list) -> None:
        """Reject a result whose column(s) hold no value at all.

        A cast with the wrong recipe (`pd.to_numeric` on decimal-comma text,
        a date parse with the wrong format, `TRY_CAST` on number text) yields
        NaN/NULL everywhere and the query then "succeeds" with an answer
        nobody can use. Single-table: any all-null column fires. Multi-table:
        only when EVERY column is null (a left join whose right side never
        matched on sample data leaves its columns null legitimately)."""
        if not isinstance(result, (pd.DataFrame, pd.Series)) or self._is_empty_result(result):
            return
        try:
            null_columns = list(result.attrs.get("orqa_null_columns", self._all_null_columns(result)))
        except Exception:
            null_columns = self._all_null_columns(result)
        # A column that is all null in the SOURCE table projects to an all-null
        # result column legitimately (the block says `all null` for it).
        null_columns = [c for c in null_columns if not self._null_in_source(c)]
        if not null_columns:
            return
        if len(ordered_names) > 1:
            width = result.shape[1] if isinstance(result, pd.DataFrame) else 1
            if len(null_columns) < width:
                return
        shown = ", ".join(f'"{c}"' for c in null_columns[:6])
        raise ValueError(
            f"RESULT IS ALL NULL — column(s) {shown} hold no value in any result row "
            f"({self._total_rows(result)} rows).\n"
            "A cast or parse produced nothing: the number-text or date-text recipe did not match "
            "how the values are stored (e.g. pd.to_numeric / TRY_CAST on text with a decimal "
            "comma or a thousands separator, a date format that is not the one shown). Re-read "
            "the column's `number text` / `date text` fact in Column Statistics and apply exactly "
            "that recipe; if the join or filter kept only rows whose value is null, exclude them "
            "before aggregating. A result that answers nothing is not a valid answer."
        )

    @staticmethod
    def _null_cells(result: Any) -> dict:
        """``{column: missing cells}`` over the whole result (a Series is one
        column named by it); computed in the sandbox before the result is cut
        to its head."""
        try:
            frame = result.to_frame() if isinstance(result, pd.Series) else result
            if not isinstance(frame, pd.DataFrame) or frame.empty:
                return {}
            counts = frame.isna().sum()
            return {str(c): int(n) for c, n in counts.items() if int(n) > 0}
        except Exception:
            return {}

    def _check_result_no_nulls(self, result: Any) -> None:
        """Reject a result with a missing value in any cell.

        A benchmark answer is compared value by value: a missing cell left by
        an outer join (a group with no rows in one table), a ratio with no
        previous period, or a group whose label is missing cannot be matched
        by anyone who computed the same thing correctly."""
        if not isinstance(result, (pd.DataFrame, pd.Series)) or self._is_empty_result(result):
            return
        try:
            cells = result.attrs.get("orqa_null_cells")
        except Exception:
            cells = None
        if cells is None:
            cells = self._null_cells(result)
        if not cells:
            return
        shown = ", ".join(f'"{c}" in {n} row{"s" if n != 1 else ""}' for c, n in list(cells.items())[:6])
        raise ValueError(
            f"MISSING VALUES IN THE RESULT — cells with no value: {shown} "
            f"(of {self._total_rows(result)} rows).\n"
            "Every cell of the answer must hold a value:\n"
            "- a count or total for a group with no matching rows is 0: fill it after the join "
            "or merge (e.g. `.fillna(0)` on that count/total column);\n"
            "- a row whose value cannot be computed (no previous period to compare with, a group "
            "missing from one of the tables) is dropped, not left empty;\n"
            "- a group whose label is missing is dropped, unless the question asks about records "
            "with no label.\n"
            "Never invent a value to fill the cell (0, \"\", \"N/A\" where the quantity does not "
            "exist for that row): a 0 is only right when the quantity exists and is zero.\n"
            "Fix the CODE; do not change the question or the plan."
        )

    # -------------------------------------------------- result schema (plan)
    _DATE_TEXT = re.compile(r"^\d{4}-\d{2}(-\d{2})?([ T].*)?$")

    @staticmethod
    def _label_key(value: Any) -> str:
        """A label as compared with its source column: whole numbers without
        a decimal part, text without case, accents or extra spaces."""
        if isinstance(value, (bool, np.bool_)):
            return str(bool(value)).casefold()
        if isinstance(value, numbers.Number):
            number = float(value)
            return str(int(number)) if number.is_integer() else repr(number)
        if isinstance(value, (pd.Timestamp, datetime, date)):
            return pd.Timestamp(value).isoformat()
        text = unicodedata.normalize("NFKD", str(value))
        text = "".join(ch for ch in text if not unicodedata.combining(ch))
        return " ".join(text.split()).casefold()

    @classmethod
    def _dtype_mismatch(cls, values: list, dtype: str) -> list:
        """The values (first few) that do not have the declared dtype."""
        def ok(v: Any) -> bool:
            if dtype == "boolean":
                return isinstance(v, (bool, np.bool_))
            if isinstance(v, (bool, np.bool_)):
                return False
            if dtype == "integer":
                return isinstance(v, numbers.Number) and float(v).is_integer()
            if dtype == "decimal":
                return isinstance(v, numbers.Number)
            if dtype == "text":
                return isinstance(v, str)
            if dtype == "date":
                return isinstance(v, (pd.Timestamp, datetime, date, np.datetime64, pd.Period)) or (
                    isinstance(v, str) and bool(cls._DATE_TEXT.match(v.strip()))
                )
            return True
        return [v for v in values if not ok(v)][:5]

    def _source_labels(self, source: str) -> "set | None":
        """The label keys of a stored column (``Alias.column``), cached."""
        cache = self.__dict__.setdefault("_source_label_cache", {})
        if source in cache:
            return cache[source]
        alias, _, column = source.partition(".")
        frames = dict(zip(self.table_names, self.dataframes))
        frame = frames.get(alias)
        labels = None
        if frame is not None and column in frame.columns:
            labels = {self._label_key(v) for v in frame[column].dropna().unique()}
        cache[source] = labels
        return labels

    def _result_columns(self, result: Any, expected: str, declared: list) -> "tuple[pd.DataFrame, int]":
        """The result as a frame whose columns line up with the schema, and
        its full row count."""
        if expected in ("number", "text", "boolean"):
            value = self._unwrap_scalar(result)
            return pd.DataFrame({declared[0]["name"]: [value]}), 1
        total = self._total_rows(result) if hasattr(result, "__len__") else 1
        if isinstance(result, pd.Series):
            if expected == "table":
                index_named = any(name is not None for name in result.index.names)
                if index_named or not isinstance(result.index, pd.RangeIndex):
                    return result.reset_index(), total
            return result.to_frame(name=declared[0]["name"] if len(declared) == 1 else result.name), total
        if isinstance(result, pd.DataFrame):
            if expected == "list" and result.shape[1] == 1:
                return result.set_axis([declared[0]["name"]], axis=1), total
            return result, total
        if isinstance(result, (list, tuple)):
            if len(declared) == 1:
                return pd.DataFrame({declared[0]["name"]: list(result)}), len(result)
            return pd.DataFrame(list(result)), len(result)
        return pd.DataFrame({declared[0]["name"]: [result]}), 1

    def _count_bound(self, unit_text: Any) -> "tuple[int, str] | None":
        """The most a count with this declared unit can be: the distinct
        values of the counted column(s), or the rows of the counted table(s)."""
        unit = parse_count_unit(unit_text if isinstance(unit_text, str) else None)
        if unit is None:
            return None
        frames = dict(zip(self.table_names, self.dataframes))
        try:
            if unit[0] == "distinct":
                if len(unit[1]) != 1:
                    return None
                alias, _, column = unit[1][0].partition(".")
                frame = frames.get(alias)
                if frame is None or column not in frame.columns:
                    return None
                return int(frame[column].nunique(dropna=True)), f"{unit[1][0]} has that many distinct values"
            aliases = unit[1] or list(frames)
            total = sum(len(frames[a]) for a in aliases if a in frames)
            return (total, "rows in the counted table(s)") if total else None
        except Exception:
            return None

    def _check_result_schema(self, query: dict, result: Any) -> None:
        """Enforce the plan's ``result_schema`` on the executed result: the
        row count, the columns by name, each column's dtype, and that every
        label is a value of the column (or set) it is declared to come from.

        Missing values are left to ``_check_result_no_nulls``; a result whose
        shape contradicts ``expected_result_type`` never gets here."""
        schema = query.get("result_schema") or {}
        if hasattr(schema, "model_dump"):
            schema = schema.model_dump()
        declared = [dict(c.model_dump() if hasattr(c, "model_dump") else c) for c in (schema.get("columns") or [])]
        if not declared or self._is_empty_result(result):
            return
        expected = str(query.get("expected_result_type") or "").strip().lower()
        frame, total = self._result_columns(result, expected, declared)
        problems = []
        rows = schema.get("rows")
        if rows is not None and total != rows:
            problems.append(f"it has {total} row(s); the plan declares exactly {rows}.")
        names = [str(c["name"]) for c in declared]
        actual = [str(c) for c in frame.columns]
        if expected in ("table", "list"):
            missing = [n for n in names if n not in actual]
            extra = [a for a in actual if a not in names]
            if missing or extra:
                problems.append(
                    f"its columns are {actual}; the plan declares {names}"
                    + (f" (missing {missing}" if missing else " (")
                    + (f"{', ' if missing else ''}not declared {extra}" if extra else "")
                    + ")."
                )
        for column in declared:
            name = str(column["name"])
            if name not in frame.columns:
                continue
            values = [v for v in frame[name].tolist() if not (v is None or (isinstance(v, float) and math.isnan(v)))]
            bad = self._dtype_mismatch(values, str(column.get("dtype") or ""))
            if bad:
                problems.append(
                    f"column '{name}' must hold {column.get('dtype')} values; it holds e.g. {bad[:3]!r}."
                )
                continue
            bound = self._count_bound(column.get("counts"))
            if bound is not None:
                over = [v for v in values if isinstance(v, numbers.Number) and v > bound[0]][:3]
                if over:
                    problems.append(
                        f"column '{name}' counts {column.get('counts')}, at most {bound[0]} ({bound[1]}); "
                        f"it holds {over!r}: the code counts something else (rows where it should count "
                        "distinct values, or a duplicating join)."
                    )
            allowed = column.get("allowed_values") or []
            source = (column.get("values_from") or "").strip()
            if allowed:
                keys = {self._label_key(a) for a in allowed}
                outside = [v for v in values if self._label_key(v) not in keys][:5]
                if outside:
                    problems.append(
                        f"column '{name}' must be one of {allowed}; it holds {outside!r}."
                    )
            elif source:
                labels = self._source_labels(source)
                if labels is not None:
                    outside = [v for v in values if self._label_key(v) not in labels][:5]
                    if outside:
                        problems.append(
                            f"column '{name}' must hold values of {source} as stored; "
                            f"{outside!r} is not one of them."
                        )
        if not problems:
            return
        raise ValueError(
            "RESULT SCHEMA MISMATCH — the executed result is not the result the approved plan "
            "declares:\n" + "\n".join(f"- {p}" for p in problems) + "\n"
            "Fix the CODE's final result to match the plan's result schema (row count, column "
            "names and types, label values taken from the declared column): rename or "
            "reset_index at the end, cast a column to its type, and return the labels themselves "
            "rather than codes or counts. Do not change the question or the plan."
        )

    def _null_in_source(self, column: str) -> bool:
        for df in self.dataframes:
            try:
                if column in df.columns and df[column].isna().all():
                    return True
            except Exception:
                continue
        return False

    def _check_result_no_infinity(self, result: Any) -> None:
        """Reject a table/series result holding +/-inf: a division by zero
        (DuckDB's `/ 0` and pandas' `/ 0` give inf, not an error)."""
        try:
            frame = result.to_frame() if isinstance(result, pd.Series) else result
            if not isinstance(frame, pd.DataFrame) or frame.empty:
                return
            numeric = frame.select_dtypes(include=[np.number])
            if numeric.empty:
                return
            infinite = [str(c) for c in numeric.columns if np.isinf(numeric[c].to_numpy(dtype=float, na_value=np.nan)).any()]
        except Exception:
            return
        if not infinite:
            return
        raise ValueError(
            f"UNDEFINED VALUES — column(s) {', '.join(repr(c) for c in infinite[:6])} hold inf: a division "
            "by zero (a ratio whose denominator is 0 for some rows, a rate per zero count). Guard the "
            "denominator — SQL `x / NULLIF(d, 0)`, pandas `x / d.replace(0, np.nan)` — or exclude those "
            "rows; an infinite value is never a valid business answer."
        )

    def _build_none_result_feedback(self) -> str:
        return (
            "The code produced no value (None). Its last statement must be the result — a "
            "DataFrame, Series or scalar — as a bare expression or an assignment; a method called "
            "with inplace=True, a print(...), or a variable never assigned leaves None."
        )

    # ------------------------------------------------------------------
    # Main validation loop
    # ------------------------------------------------------------------
    def validate_queries(self, result: Dict) -> Tuple[bool, Dict, Dict, List[str]]:
        all_valid = True

        # Sanitize table names early so downstream methods receive valid identifiers
        sanitized_names, rewrite_map = self._sanitize_table_names(self.table_names)
        # Build a mapping from original ordered_name -> sanitized name
        sanitize_lookup = dict(zip(self.table_names, sanitized_names))

        for idx, q in enumerate(result["queries"]):
            actual_query = q
            try:
                dataframes, ordered_names = self.prefilter_dataframes(
                    actual_query['tables'],
                    q.get("code") or "",
                    frozenset(q.get("derived_columns") or ()),
                )
                raw_code = q.get("code") or ""
                if not raw_code.strip():
                    raise ValueError("query 'code' field is missing or empty")

                query_code = self.replace_aliases(raw_code, self.lookup_dict)
                # Rewrite original table name references to sanitized identifiers
                query_code = self._rewrite_query(query_code, rewrite_map)
                query_code = self._preprocess_query(query_code.strip())
                actual_query["code"] = query_code
                # Map ordered_names to their sanitized counterparts
                sanitized_ordered = [sanitize_lookup[n] for n in ordered_names]
                # Read by the tie watch in the sandboxed runs (forked: they see it).
                self._planned_sort_keys = list(actual_query.get("sort_keys") or [])
                result_data = self._execute_query(query_code, dataframes, sanitized_ordered)

                if result_data is None:
                    raise ValueError(self._build_none_result_feedback())
                # Empty-result rejection is gated through _empty_result_is_error(),
                # which subclasses can override. For multi-table queries, sample data may
                # have no overlapping keys, so a logically correct merge will return 0 rows —
                # rejecting it here generates spurious correction cycles and token waste.
                if self._is_empty_result(result_data) and self._empty_result_is_error(ordered_names):
                    raise ValueError(self._build_empty_result_feedback())
                # Plan contract: the executed result must have the shape the
                # approved plan declared (expected_result_type). Checked after
                # the empty-result gate so an empty result gets its own, more
                # specific feedback rather than a shape complaint.
                self._check_expected_result_type(actual_query, result_data)
                self._check_result_finite(result_data)
                self._check_result_no_infinity(result_data)
                self._check_result_not_all_null(result_data, ordered_names)
                self._check_result_no_nulls(result_data)
                self._check_result_schema(actual_query, result_data)
                if not self._check_table_usage(query_code, sanitized_names):
                    raise ValueError(self._build_unused_tables_feedback())
                if not self._check_tables_field_coverage(actual_query):
                    raise ValueError(self._build_tables_field_coverage_feedback())
                if self._check_table_names_in_question(actual_query["question"]):
                    raise ValueError(self._build_question_tables_feedback())
                # Last, once the result passed every check: a result whose
                # ranking cut went through tied rows keeps every equally
                # valid answer (or fails when there are too many).
                self._record_tie_alternatives(
                    actual_query, query_code, dataframes, sanitized_ordered,
                    result_data, getattr(self, "_last_ties", []),
                )

                #technical_terms = self._check_technical_terms_in_question(actual_query["question"])
                #if technical_terms:
                #    raise ValueError(self._build_technical_terms_feedback(technical_terms))
                self.good_queries[idx] = actual_query

            except Exception as e:
                all_valid = False
                error_msg = e.args[0] if e.args else str(e)
                self.validation_errors.append({"query": actual_query, "error": f"{type(e).__name__}: {error_msg}"})
                self.errors.append(f"Error {type(e).__name__}: {error_msg}")

        # The second element is a legacy placeholder: no caller consumes it
        # (StatementValidator._run_static_validator discards it into
        # `_conv_errors` and builds its own per-query correction prompts from
        # `self.errors`/`self.validation_errors` instead — see ErrorFormatter,
        # which corrects exactly one query per call with no cross-query
        # batching). Kept only so the 4-tuple return shape doesn't change.
        return all_valid, {}, self.good_queries, self.errors

    # ------------------------------------------------------------------
    # Abstract interface
    # ------------------------------------------------------------------
    @abstractmethod
    def _preprocess_query(self, query: str) -> str:
        pass

    @abstractmethod
    def _run_query(self, query: str, dataframes: list, table_names: list) -> Any:
        pass

    def _execute_query(self, query: str, dataframes: list, table_names: list) -> Any:
        """The code's result; the ties its cuts went through (pandas only)
        are kept on ``self._last_ties`` for ``_record_tie_alternatives``."""
        out = self._run_in_sandbox(self._run_query, args=(query, dataframes, table_names))
        if isinstance(out, CheckedResult):
            self._last_ties = list(out.ties or [])
            return out.result
        self._last_ties = []
        return out

    def _record_tie_alternatives(self, query: dict, code: str, dataframes: list,
                                 table_names: list, result: Any, ties: list) -> None:
        """Keep every equally valid answer of a result that went through a
        tie. No tie is watched for SQL; PandasValidator implements it."""
        query.pop("alternative_results", None)
        query.pop("result_ties", None)

    @abstractmethod
    def _build_empty_result_feedback(self) -> str:
        pass

    @abstractmethod
    def _get_language_name(self) -> str:
        pass

    def _empty_result_is_error(self, ordered_names: list) -> bool:
        """
        Controls whether an empty execution result is treated as a hard validation error.
        Default: always reject empty results.
        Subclasses can override to be more lenient — e.g. skip rejection for multi-table
        queries where sample data may have no overlapping keys.
        """
        return True

    # ------------------------------------------------------------------
    # Shared helpers
    # ------------------------------------------------------------------
    def prefilter_dataframes(self, tables, code: str = "", derived_columns=frozenset()):
        """Resolve each declared table to its prepared DataFrame.

        Also checks each entry's ``columns_involved`` against the real frame.
        A declared column that is missing from the raw table is an error
        UNLESS the plan itself creates it: ``derived_columns`` is the set of
        names the planner declared and resolved to a column of origin (see
        :mod:`orqa.agent.planning.provenance`), and it is authoritative.
        ``code`` only feeds the legacy fallback for plans that predate those
        declarations — see :meth:`_is_column_created_by_code`.

        Args:
            tables: The query's ``tables`` entries (name + columns_involved).
            code: The generated code, for the legacy derived-column fallback.
            derived_columns: Names the plan declared it creates.

        Returns:
            ``(dataframes, ordered_names)`` aligned with *tables*.

        Raises:
            KeyError: On an unknown table, or a ``columns_involved`` entry that
                is neither a real column nor a declared derived one.
        """
        df_by_name = dict(zip(self.table_names, self.dataframes))
        # Build reverse map: file-path/UUID → canonical table name (e.g. "xahu-rkwn" → "Table_0")
        # so that tables[].name entries still holding raw dataset IDs are resolved correctly.
        alias_by_file = {v: k for k, v in self.lookup_dict.items()}
        # Also index underscore variants (e.g. "qvir_knu3") so that table name
        # entries generated by LLMs — which convert dashes to underscores to form
        # valid identifiers — resolve to the correct canonical alias.
        for canonical, file_id in list(self.lookup_dict.items()):
            if "-" in file_id:
                alias_by_file.setdefault(file_id.replace("-", "_"), canonical)

        _logger = logging.getLogger(__name__)
        dataframes, ordered_names = [], []
        for table in tables:
            raw_name = table["name"]
            # Resolve UUID/file-path to canonical name if needed; fall back to raw_name
            name = alias_by_file.get(raw_name, raw_name)
            dataframe = df_by_name.get(name)
            if dataframe is None:
                available_tables = self.table_names
                suggestions = self._suggest_columns(name, available_tables)
                suggestion_msg = ""
                if suggestions:
                    suggestion_msg = f"\nDid you mean: {', '.join(suggestions)}?"
                raise KeyError(
                    f"Table '{name}' not found. Available: {self.table_names}.{suggestion_msg}\n"
                    "Check for a typo or stale table name."
                )
            # Safety net: ensure column labels are strings even if the DataFrame
            # was not loaded through the standard pipeline path.
            dataframe = prepare_dataframe(dataframe, alias=name, logger=_logger)
            cols = table.get("columns_involved") or []
            if cols:
                # `columns_involved` is a label list, not code: "Total £" written
                # for the header "Total �" (U+FFFD where the source file's
                # byte could not be decoded) is resolved to it when that is the
                # only header it can spell — see orqa.utils.undecodable_names.
                resolved = [
                    c if c in dataframe.columns or c in derived_columns
                    else (resolve_undecodable_name(c, dataframe.columns) or c)
                    for c in cols
                ]
                if resolved != list(cols):
                    table["columns_involved"] = cols = resolved
                missing = [c for c in cols if c not in dataframe.columns]
                if missing:
                    # A `derive`/`aggregate` step's own OUTPUT column
                    # legitimately doesn't exist in the raw table yet — the
                    # code creates it itself (df['x'] = ..., .assign(x=...),
                    # a named-aggregation x=('col', 'func'), or a rename
                    # target).
                    #
                    # `derived_columns` is the AUTHORITATIVE answer to which
                    # columns those are: the planner resolved every one
                    # against its declared column of origin (each step's
                    # `produces`, see orqa.agent.planning.provenance)
                    # and rejected the plan otherwise. A name in that set is
                    # known-good; a name outside it gets no free pass.
                    #
                    # _is_column_created_by_code is a LEGACY fallback for
                    # plans predating `produces` (older traces, the free-text
                    # fallback plan, single-table paths that bypass the
                    # planner). It re-derives the answer by pattern-matching
                    # the generated code and is deliberately biased toward
                    # false positives, so it is consulted only when the
                    # declared set does not already settle the question.
                    missing = [
                        c for c in missing
                        if c not in derived_columns
                        and not (code and self._is_column_created_by_code(c, code))
                    ]
                if missing:
                    available_cols = list(dataframe.columns)
                    suggestions_per_col = []
                    for m in missing:
                        col_suggestions = self._suggest_columns(m, available_cols)
                        if col_suggestions:
                            suggestions_per_col.append(f"  '{m}' → did you mean: {', '.join(col_suggestions[:3])}?")
                    suggestion_msg = ""
                    if suggestions_per_col:
                        suggestion_msg = "\nSuggestions:\n" + "\n".join(suggestions_per_col)
                    raise KeyError(
                        f"columns_involved has unknown columns in '{name}': {missing}.{suggestion_msg}\n"
                        "Check for typos or stale references."
                    )
                # Reconcile the declaration with the code instead of slicing
                # the frame to it: executing on a columns_involved-sliced frame
                # turned every real-but-undeclared column reference into a fake
                # runtime KeyError — with a suggestion list computed from the
                # UNSLICED frame, so the feedback ("Closest columns: X" for a
                # KeyError on X itself) sent correction loops in circles.
                # Execution always gets the full prepared frame; columns the
                # code references that exist but were not declared are added
                # to columns_involved so the saved metadata stays truthful.
                if code:
                    # Check membership directly against each real column name
                    # (quoted form found in the code) rather than extracting
                    # "identifier-shaped" tokens from quotes: a column with
                    # spaces/punctuation/non-ASCII characters or a purely
                    # numeric name (see utils.clean_columns — these are no
                    # longer dropped) never matches `[A-Za-z_][A-Za-z0-9_]*`,
                    # so the old token-extraction regex silently never
                    # detected such a column as "used", even when the code
                    # correctly referenced it in quotes.
                    undeclared = [
                        c for c in dataframe.columns
                        if c not in cols and any(
                            f"'{s}'" in code or f'"{s}"' in code for s in _spellings(c)
                        )
                    ]
                    if undeclared:
                        table["columns_involved"] = list(cols) + undeclared
            dataframes.append(dataframe)
            ordered_names.append(name)
        return dataframes, ordered_names

    def replace_aliases(self, code: str, aliases: dict) -> str:
        if code is None:
            return ""
        for table_name, alias in aliases.items():
            # Also handle the underscore variant of the alias (e.g. "qvir_knu3"
            # for "qvir-knu3") since LLMs convert dashes to underscores to
            # produce valid SQL / Python identifiers.
            alias_variants = {alias}
            if "-" in alias:
                alias_variants.add(alias.replace("-", "_"))
            for variant in alias_variants:
                code = code.replace(f'"{variant}"', table_name)
                code = code.replace(f"'{variant}'", table_name)
                code = re.sub(rf'\b{re.escape(variant)}\b', table_name, code)
        return code

    def _is_empty_result(self, result: Any) -> bool:
        if result is None:
            return True
        if hasattr(result, 'empty'):
            return result.empty
        if hasattr(result, 'is_empty'):
            return result.is_empty()
        if hasattr(result, '__len__'):
            return len(result) == 0
        return False

    def _check_table_usage(self, query_text: str, table_names: list[str] | None = None) -> bool:
        # Word-boundary match, not plain substring: a bare `in` check treats
        # "Table_1" as "used" whenever "Table_10" (or a sanitizer collision
        # suffix like "Table_0_2") appears in the query, letting a query that
        # never actually joins "Table_1" pass the all-tables-used check.
        names = table_names if table_names is not None else self.table_names
        if len(names) == 1:
            if re.search(rf'\b{re.escape(names[0])}\b', query_text):
                return True
            self.unused_tables = {names[0]}
            return False
        self.unused_tables = {
            t for t in names if not re.search(rf'\b{re.escape(t)}\b', query_text)
        }
        return len(self.unused_tables) == 0

    def _check_table_names_in_question(self, question: str) -> bool:
        question_lower = question.lower()
        found = {
            t for t in self.table_names
            if re.search(rf'\b{re.escape(t.lower())}\b', question_lower)
        }
        self.question_table_leaks = found
        self.unused_tables = set(self.table_names) - found
        return len(found) > 0

    def _check_technical_terms_in_question(self, question: str) -> List[str]:
        question_lower = question.lower()
        return [t for t in TECHNICAL_TERMS if re.search(rf'\b{re.escape(t)}\b', question_lower)]

    def _check_tables_field_coverage(self, query: dict) -> bool:
        alias_by_name = {v: k for k, v in self.lookup_dict.items()}
        raw_tables = query.get("tables") or query.get("Tables") or []
        normalised = []
        for t in raw_tables:
            entry = dict(t)
            raw_name = entry.get("name", "").strip()
            entry["name"] = alias_by_name.get(raw_name, raw_name)
            normalised.append(entry)
        query.pop("Tables", None)
        query["tables"] = normalised
        declared = {t["name"] for t in normalised}
        self.tables_field_missing = set(self.table_names) - declared
        self.tables_field_extra   = declared - set(self.table_names)
        return len(self.tables_field_missing) == 0

    # ------------------------------------------------------------------
    # Feedback builders
    # ------------------------------------------------------------------
    def _build_tables_field_coverage_feedback(self) -> str:
        lines = [
            "'tables' must carry exactly one entry per table this query uses — "
            f"required aliases: {', '.join(self.table_names)}."
        ]
        if self.tables_field_missing:
            lines.append("Missing entries: " + ", ".join(sorted(self.tables_field_missing)))
        if self.tables_field_extra:
            lines.append(
                "Unknown aliases (remove — they are not tables in this query): "
                + ", ".join(sorted(self.tables_field_extra))
            )
        lines.append(
            "Fix: each entry needs 'name' (the exact alias, verbatim) and "
            "'columns_involved' (only the columns the code actually reads)."
        )
        return "\n".join(lines)

    def _build_unused_tables_feedback(self) -> str:
        missing = ", ".join(sorted(self.unused_tables))
        return (
            f"Unused table(s): {missing} — every table in this query's plan must be "
            f"referenced by the code. Required aliases: {', '.join(self.table_names)}.\n"
            "Fix: bring the missing table in through the relationship the plan declares "
            "for it (its verified join/union keys), and actually USE one of its columns "
            "in the output, a filter, or an aggregation — a table referenced only as a "
            "join key still counts as unused. Never drop a table, and never invent a "
            "relationship that the plan does not list."
        )

    def _build_question_tables_feedback(self) -> str:
        leaked = ", ".join(sorted(self.question_table_leaks)) or "a table alias"
        return (
            f"The question names a table alias ({leaked}). It is read by someone who "
            "has never seen these tables.\n"
            "Fix: replace the alias with the real-world subject that table holds — the "
            "topic, entity type, agency, place, or period from its description — and "
            "leave the rest of the wording unchanged."
        )

    def _build_technical_terms_feedback(self, technical_terms_found: List[str]) -> str:
        found_str = ", ".join(technical_terms_found)
        lines = [
            f"Question contains technical terms: {found_str}.",
            "Rephrase as a non-technical business question.",
        ]
        specific = [f"{t} → {TERM_SUGGESTIONS[t]}" for t in technical_terms_found if t in TERM_SUGGESTIONS]
        if specific:
            lines.append("Suggestions: " + " | ".join(specific))
        return "\n".join(lines)

    # ------------------------------------------------------------------
    # Column suggestion & error wrapping helpers
    # ------------------------------------------------------------------
    MAX_RESULT_ROWS = 5_000_000

    def _check_result_size(self, result) -> None:
        """Detect results exceeding 5M rows before full materialization.

        Raises MemoryError if the result has more than MAX_RESULT_ROWS rows.
        """
        if result is None:
            return
        row_count = None
        shape = getattr(result, 'shape', None)
        if isinstance(shape, tuple):
            # A numpy scalar (what `.sum()`, `.count()`, `.mean()` return) or a
            # 0-d array has shape (): one value, no rows to count. Indexing it
            # raised IndexError, reported to the model as its own mistake.
            row_count = shape[0] if shape else None
        elif hasattr(result, '__len__'):
            row_count = len(result)
        if row_count is not None and row_count > self.MAX_RESULT_ROWS:
            raise MemoryError(
                f"The result has {row_count:,} rows, over the {self.MAX_RESULT_ROWS:,}-row limit: it "
                "returns raw rows where a benchmark answer is an aggregate, a ranking or a short list.\n"
                "Fix: aggregate (group, count, sum), rank and keep the top rows, or filter to the "
                "subset the question asks about."
            )

    @staticmethod
    def _is_column_created_by_code(col: str, code: str) -> bool:
        """LEGACY fallback: whether *code* itself creates column *col*.

        Superseded by the plan's own ``produces`` declarations, which name
        every created column and the column(s) it came from, resolved at
        planning time (see
        :mod:`orqa.agent.planning.provenance`). Callers pass that set as
        ``prefilter_dataframes(derived_columns=...)`` and it settles the
        question exactly; this function is consulted only when it does not —
        a plan predating the declarations, the free-text fallback plan, or a
        path that bypasses the planner.

        Heuristic, not a parse: matches the common ways pandas code
        introduces a new column, so a false POSITIVE just lets a query
        through to real execution (which still raises an accurate error if
        the column genuinely never materializes) — cheaper than a false
        NEGATIVE, which permanently kills a correct query on a misleading
        "typo" message before it ever runs. That bias is why it is a fallback
        and not the primary check: it is deliberately permissive, so a
        hallucinated column can slip past it, which is exactly what the
        declared set closes off.
        """
        if not code:
            return False
        escaped = re.escape(col)
        # df['col'] = ...  /  df.loc[mask, 'col'] = ...  (bracket assignment
        # target — the quoted name immediately precedes `] =`, not `==`).
        if re.search(rf"""['"]{escaped}['"]\s*\]\s*=(?!=)""", code):
            return True
        # .assign(col=...), .agg(col=('src', 'func')), pd.NamedAgg output —
        # bare identifier immediately followed by `=` (kwarg-style, not a
        # comparison), not itself a dict/attribute access.
        if re.search(rf"(?<![.\w]){escaped}\s*=(?!=)", code):
            return True
        # .rename(columns={'old': 'col'}) — appears as a mapping's target value.
        if re.search(rf":\s*['\"]{escaped}['\"]", code):
            return True
        return False

    def _suggest_columns(self, missing_col: str, available: list[str], max_suggestions: int = 10) -> list[str]:
        """Return up to *max_suggestions* column names from *available* ordered by
        ascending edit distance from *missing_col*.

        Uses difflib.get_close_matches with a generous cutoff so that even
        moderately distant matches are surfaced.  The result is further sorted
        by SequenceMatcher ratio (descending) to guarantee the first element is
        the closest match.
        """
        if not available or not missing_col:
            return []

        # get_close_matches returns results sorted by similarity (best first)
        # Use a low cutoff to be generous with suggestions
        matches = difflib.get_close_matches(
            missing_col, available, n=max_suggestions, cutoff=0.3
        )
        return matches

    @staticmethod
    def _wrap_unknown_exception(e: Exception) -> str:
        """Wrap an unknown exception type into a structured error message.

        Includes the exception type name and at most 200 characters of the
        original message.
        """
        type_name = type(e).__name__
        raw_msg = str(e)
        truncated = raw_msg[:200] if len(raw_msg) > 200 else raw_msg
        return f"{type_name}: {truncated}"

