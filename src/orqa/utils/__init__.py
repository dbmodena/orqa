import threading
from typing import Any, Optional, Literal
import copy
import io
import json
import logging
import re
from pathlib import Path
import tempfile
import time
import polars as pl
import pandas as pd
from bs4 import BeautifulSoup
import os

SQL_KEYWORDS = {
    "SELECT", "FROM", "WHERE", "GROUP BY", "ORDER BY", "HAVING",
    "JOIN", "LEFT JOIN", "RIGHT JOIN", "INNER JOIN", "OUTER JOIN", "FULL JOIN", "CROSS JOIN",
    "UNION", "UNION ALL", "INTERSECT", "EXCEPT","LOWER", "UPPER",
    "SUM", "AVG", "MIN", "MAX", "COUNT", "RANK", "ROW_NUMBER", "DENSE_RANK", "CORR",
    "CAST", "COALESCE", "NULLIF", "CASE", "WHEN", "THEN", "ELSE",
    "DISTINCT", "LIMIT", "OFFSET", "WITH", "AS", "ON", "AND", "OR", "NOT", "IN", "EXISTS",
}

PANDAS_KEYWORDS = {
    "merge", "join", "concat", "groupby", "agg", "aggregate","corr", "lower","upper",
    "sum", "mean", "avg", "min", "max", "count", "nunique", "rank",
    "sort_values", "sort_index", "drop_duplicates", "fillna", "dropna",
    "apply", "map", "filter", "query", "where", "assign", "pivot", "melt",
    "stack", "unstack", "explode", "resample", "rolling", "expanding", "fit","predict"
}

_SEP_RUN_RE = re.compile(r"_{2,}")


def split_dataset_stem(stem: str) -> tuple[str, str]:
    """Split a dataset filename stem into (name_prefix, resource_id).

    Downloaders join an optional human-readable name and the resource id
    with a run of underscores whose length isn't fixed across portals/runs
    (ulod's CKAN bulk downloader has produced both ``__`` and ``___``), so
    this splits on the LAST run of two-or-more underscores rather than a
    hardcoded separator string. A single underscore belongs to the id itself
    (ODS dataset ids such as ``troncon_voie``), so a stem with no such run is
    a bare resource id: ``("", stem)``.
    """
    last_run = None
    for last_run in _SEP_RUN_RE.finditer(stem):
        pass
    if last_run is None:
        return "", stem
    return stem[: last_run.start()], stem[last_run.end() :]


def dataset_id_to_resource_id(dataset_id: str) -> str:
    """Map a dataset filename stem to its metadata resource id.

    Stems are either ``<resource_id>`` or ``<name>__<resource_id>``. Normalized
    metadata is keyed by resource id, so look records up through this rather
    than by the raw stem (which never matches for name-prefixed CKAN files).
    """
    return split_dataset_stem(dataset_id)[1]


def _pl_csv_opts_with_sniffed_separator(dataset_path: Path, opts: dict) -> dict:
    """Merge in a sniffed delimiter for Polars' CSV reader, unless the caller
    already pinned one — Polars (unlike pandas' sep=None) has no built-in
    auto-detection, so without this every non-comma-delimited file (common
    on EU open-data portals) silently mis-parses into a single column."""
    csv_defaults = {"infer_schema_length": None}
    csv_opts = {**csv_defaults, **opts.get("csv", {})}
    if "separator" not in csv_opts:
        sniffed = _sniff_csv_separator(dataset_path)
        if sniffed is not None:
            csv_opts["separator"] = sniffed
    return csv_opts


class PolarsPanicError(RuntimeError):
    """A polars read that panicked on every attempt, as an ordinary error."""


# Reads after the first that a polars panic gets before it becomes an error.
PANIC_RETRIES = 2


def _read_csv_retrying_panics(
    dataset_path: Path, csv_opts: dict, source: Optional[io.BytesIO] = None
) -> pl.DataFrame:
    """``pl.read_csv``, retried when polars panics.

    A polars panic (pyo3's PanicException) derives from BaseException, so the
    ``except Exception`` around a read does not see it and it ends the
    process. One such panic stopped the Bologna BLEND discovery run on
    2026-11-26 ("slice index starts at 1 but ends at 0" in polars-io's CSV
    builder) after thousands of clean reads, and the same files then read
    fine 600 times over, sequentially and in 8 threads. So retry, then raise
    an ordinary error the caller's handler can deal with. ``source``, when
    given, is the file's content re-encoded as UTF-8, read instead of the
    path."""
    for attempt in range(PANIC_RETRIES + 1):
        try:
            if source is not None:
                source.seek(0)
                return pl.read_csv(source, **csv_opts)
            return pl.read_csv(dataset_path, **csv_opts)
        except pl.exceptions.PanicException as exc:
            logging.getLogger(__name__).warning(
                f"polars panicked reading {dataset_path.name} (attempt {attempt + 1}): {exc}"
            )
            last = str(exc)
    raise PolarsPanicError(f"polars panicked {PANIC_RETRIES + 1} times reading {dataset_path.name}: {last}")


def pl_read_dataset(dataset_path: Path, opts: dict = {}) -> pl.DataFrame:
    match dataset_path.suffix:
        case ".csv":
            csv_opts = _pl_csv_opts_with_sniffed_separator(dataset_path, opts)
            recoded = _csv_bytes_if_not_utf8(dataset_path)
            if recoded is not None:
                return _read_csv_retrying_panics(dataset_path, csv_opts, io.BytesIO(recoded))
            return _read_csv_retrying_panics(dataset_path, csv_opts)
        case ".parquet":
            return pl.read_parquet(dataset_path, **opts.get("parquet", {}))
        case _:
            raise ValueError(
                f"Unknown dataset format for file {dataset_path.absolute()}"
            )


def pl_scan_dataset(dataset_path: Path, opts: dict = {}) -> pl.LazyFrame:
    match dataset_path.suffix:
        case ".csv":
            csv_opts = _pl_csv_opts_with_sniffed_separator(dataset_path, opts)
            recoded = _csv_bytes_if_not_utf8(dataset_path)
            if recoded is not None:
                # scan_csv takes a path only; a cp1252 file is small enough to read.
                return pl.read_csv(io.BytesIO(recoded), **csv_opts).lazy()
            return pl.scan_csv(dataset_path, **csv_opts)
        case ".parquet":
            return pl.scan_parquet(dataset_path, **opts.get("parquet", {}))
        case _:
            raise ValueError(
                f"Unknown dataset format for file {dataset_path.absolute()}"
            )


def dataset_index_shape(dataset_path: Path, scan_opts: dict = {}) -> tuple[int, bool]:
    """Return ``(column_count, has_at_least_one_data_row)`` from a cheap lazy scan.

    Only the header (schema) and a single row are ever materialized, and CSV
    schema inference is capped since column dtypes are irrelevant to a pure
    shape probe — this stays cheap on the large CSVs in this corpus.
    Propagates whatever the polars scan raises on an unreadable file —
    callers decide how to treat that.
    """
    opts = dict(scan_opts)
    if dataset_path.suffix == ".csv":
        opts["csv"] = {**opts.get("csv", {}), "infer_schema_length": 100}
    lf = pl_scan_dataset(dataset_path, opts)
    n_columns = len(lf.collect_schema())
    if n_columns == 0:
        return 0, False
    return n_columns, lf.head(1).collect().height > 0


def pl_write_dataset(df: pl.DataFrame, dataset_path: Path, opts: dict = {}):
    match dataset_path.suffix:
        case ".csv":
            df.write_csv(dataset_path, **opts.get("csv", {}))
        case ".parquet":
            df.write_parquet(dataset_path, **opts.get("parquet", {}))
        case _:
            raise ValueError(
                f"Unknown dataset format for file {dataset_path.absolute()}"
            )


def remove_null_rows(df: pl.DataFrame, *exclude_columns) -> pl.DataFrame:
    expr = pl.all() if not exclude_columns else pl.all().exclude(*exclude_columns)
    return df.filter(~pl.all_horizontal(expr.is_null()))


def remove_null_columns(df: pl.DataFrame) -> pl.DataFrame:
    return df[[s.name for s in df if not (s.null_count() == df.height)]]


def remove_file_extension(filename: str) -> str:
    # convert to Path object and stem it
    return Path(filename).stem


def clean_html_from_metadata_notes(html_text):
    """
    Clean HTML from notes field and extract plain text.
    """
    if not html_text:
        return ""

    # Parse HTML
    soup = BeautifulSoup(html_text, "html.parser")

    # Extract text and clean up whitespace
    text = soup.get_text(separator=" ", strip=True)

    # Replace multiple spaces with single space
    text = re.sub(r"\s+", " ", text)

    # Remove &nbsp; and other HTML entities that might remain
    text = text.replace("\xa0", " ")

    return text.strip()


def load_datasets_metadata(
    metadata_path: Path,
    dataset_ids: Optional[list[str]] = None,
    field: str = "id",
    source: Literal["ckan", "socrata"] = "ckan",
) -> dict[str, dict]:
    """
    Load the datasets metadata from the main JSON file.
    This function is targeted for the CKAN formatted metadata.

    :param metadata_path: the path object to the metadata JSON file
    :param dataset_ids: a single dataset ID or a list of IDs
    :param field: the key field on which search for the metadata
    :return: a list of dictionaries containing the metadata, one for each identified dataset
    """
    if dataset_ids is not None:
        dataset_ids = copy.copy(dataset_ids)
        dataset_ids = set(dataset_ids)  # ty: ignore

    with open(metadata_path, "r") as file:
        metadata = json.load(file)

    rv = {}

    if source == "ckan":
        for package in metadata:
            resources = package.get("resources", [])
            for resource in resources:
                if dataset_ids is None or resource.get(field) in dataset_ids:
                    if dataset_ids is not None:
                        dataset_ids.remove(resource.get(field))
                    rv[resource.get(field)] = {
                        "package.title": package.get("title", "N/A"),
                        "resource.title": resource.get("title", "N/A"),
                        "notes": clean_html_from_metadata_notes(
                            package.get("notes", "N/A")
                        ),
                        "organization": package.get("organization", {}).get(
                            "title", "N/A"
                        ),
                        "tags": [
                            tag.get("display_name", "")
                            for tag in package.get("tags", [])
                        ],
                        # "metadata_created": obj.get("metadata_created", "N/A"),
                        # "metadata_modified": obj.get("metadata_modified", "N/A"),
                        # "license": obj.get("license_title", "N/A"),
                        # "url": obj.get("url", "N/A"),
                    }
    else:
        for dataset in metadata:
            resource = dataset.get("resource", {})
            cls_dict = dataset.get("classification", {})

            rv[resource["id"]] = {
                "package.title": "N/A",
                "resource.title": resource.get("name", "N/A"),
                "notes": resource.get("description", "N/A"),
                "organization": "N/A",
                "tags": [
                    tag
                    for tag in cls_dict.get("domain_tags", [])
                    + cls_dict.get("tags", [])
                    + cls_dict.get("categories", [])
                ],
            }

    return rv


def load_normalized_datasets_metadata(metadata_path: Path) -> dict[str, dict]:
    """Load normalized metadata and index it by resource identifier."""
    with open(metadata_path, "r", encoding="utf-8") as file:
        metadata = json.load(file)

    if not isinstance(metadata, list):
        raise ValueError(
            f"Expected normalized metadata to be a JSON list, got {type(metadata)}"
        )

    rv = {}

    for record in metadata:
        if not isinstance(record, dict):
            continue

        resource_id = record.get("resource_id") or record.get("dataset_id")
        if not resource_id:
            continue

        rv[resource_id] = prepare_normalized_metadata_for_prompt(record)

    return rv


def prepare_normalized_metadata_for_prompt(record: dict) -> dict:
    """Adapt a normalized metadata record to the shape consumed by prompts.

    ``dataset_id`` and ``resource_id`` are deliberately NOT carried: they are
    portal-internal identifiers (UUIDs on CKAN) that tell a model nothing about
    the data, so no prompt built from this dict can ever show them. Neither are
    ``dataset_url`` / ``download_url``, which embed those same ids (on the UK
    CKAN corpus in a quarter of the download URLs) and are as uninformative.
    Callers that need to look a record up already have its resource id — this
    dict is keyed by it (see ``load_normalized_datasets_metadata``)."""
    return {
        "title": record.get("title", "N/A"),
        "resource_name": record.get("resource_name", "N/A"),
        "resource_description": record.get("resource_description", "N/A"),
        "description": record.get("description", "N/A"),
        "publisher": record.get("publisher", "N/A"),
        "responsible_entity": record.get("responsible_entity", "N/A"),
        "tags": record.get("tags", []),
        "temporal_coverage": record.get("temporal_coverage", "N/A"),
        "source": record.get("source", "N/A"),
        "created_at": record.get("created_at", "N/A"),
        "modified_at": record.get("modified_at", "N/A"),
        "format": record.get("format", "N/A"),
    }


def select_columns(
    all_columns: list,
    limit_to_n_columns: int,
    involved_cols: list | None = None,
) -> list:
    """
    Pick at most ``limit_to_n_columns`` columns out of ``all_columns``:
    any ``involved_cols`` (known join/union columns, matched case-
    insensitively) are force-included first, then the remaining budget is
    filled with the rest of the columns in their original file order.

    With no ``involved_cols`` this is simply "the first N columns" —
    deterministic and reproducible across runs/phases for the same table.

    NOTE: since indexing now drops any table WIDER than
    ``limit_to_n_columns`` outright (see ``candidates_discovery`` config /
    ``embedding_discovery.pipeline.build_embedding_texts``), every table that
    reaches this function has ``len(all_columns) <= limit_to_n_columns`` and
    the result is the whole table — this call only ever re-orders columns to
    front-load ``involved_cols``, it no longer truncates.
    """
    col_map = {str(c).strip().lower(): c for c in all_columns}
    resolved_cols = [
        col_map[str(c).strip().lower()]
        for c in (involved_cols or [])
        if str(c).strip().lower() in col_map
    ]

    remaining_budget = max(0, limit_to_n_columns - len(resolved_cols))
    other_cols = [c for c in all_columns if c not in resolved_cols]
    return resolved_cols + other_cols[:remaining_budget]


def polars_column_details(df: pl.DataFrame) -> tuple[str, dict]:
    """
    Build the per-column dtype/null/unique-count text block and the
    numeric-typing map for an ALREADY column-limited polars DataFrame —
    callers are responsible for narrowing ``df`` to the columns that
    matter before calling this (no truncation happens here).
    """
    column_typings = {}
    coldetails = ""
    for col in df.columns:
        coldetails += f"\n- {col} {df[col].dtype}: {df[col].null_count()} nulls, {df[col].n_unique()} unique values."
        column_typings[col] = df[col].dtype.is_numeric()
    return coldetails, column_typings


def take_columns(df: pl.DataFrame, names: list) -> pl.DataFrame:
    """``df`` restricted to ``names``, matched exactly. ``df.select(names)``
    parses each name as an expression: a label ``*`` selects every column and
    ``^code$`` is a regex, which crashes on, or silently changes, tables with
    such labels."""
    return pl.DataFrame([df.get_column(name) for name in names])


# Held while rendering a table with temporarily changed global display
# settings (polars ``pl.Config``, pandas ``to_string(max_colwidth=...)``, which
# sets ``display.max_colwidth`` for the call): those settings are process-wide.
FORMAT_LOCK = threading.RLock()


def load_dataset_info(
    dataset_path: Path,
    polars_opts: dict = {},
    limit_to_n_columns: int = 20,
    sample_size: int = 5,
    seed: int = 0,
) -> tuple[dict, dict]:
    """
    Load CSV and extract relevant information for the LLM.
    Returns a dict ready to be unpacked as kwargs for load_prompt.

    ``num_columns_raw`` reports the table's true width BEFORE any column
    selection, so callers can drop a table that is too wide to work with
    (indexing already does this upstream for the semantic pipeline; the
    classical discovery agent re-checks here). For a table that survives
    that gate ``select_columns`` returns every column — the LLM sees the
    whole table, only re-ordered to front-load relationship columns.
    """
    from .memory_guard import check_load

    check_load(dataset_path)  # the whole table is read: refuse what would not fit
    df = pl_read_dataset(dataset_path, polars_opts)
    num_columns_raw = df.width
    df = take_columns(df, select_columns(df.columns, limit_to_n_columns))

    coldetails, column_typings = polars_column_details(df)

    sample = shield_polars_df_for_prompt(df.sample(min(sample_size, df.height), seed=seed))

    # pl.Config changes process-wide settings and restores them on exit:
    # under concurrent calls (discovery's pair workers) one thread's exit
    # resets another's mid-print. FORMAT_LOCK serializes every such render.
    with FORMAT_LOCK, pl.Config(
        tbl_formatting="MARKDOWN",
        tbl_hide_dataframe_shape=True,
    ):
        sample = str(sample)

    # Return dictionary with keys matching load_prompt parameters
    info = {
        "id": dataset_path.stem,
        "dataset_name": dataset_path.stem,
        "num_rows": len(df),
        "num_columns": len(df.columns),
        "num_columns_raw": num_columns_raw,
        "columns_details": coldetails,
        "sample_data": sample,
        "columns": df.columns,
    }

    return info, column_typings


# Separators a portal CSV uses, in the order a tie is broken.
CSV_SEPARATORS = (",", ";", "\t", "|")


def decode_csv_bytes(raw: bytes) -> str:
    """CSV bytes as text: UTF-8 (a BOM dropped) or, when that fails, cp1252,
    the other encoding the portals publish in (Valencia)."""
    try:
        return raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        return raw.decode("cp1252", errors="replace")


def csv_header_separator(text: str) -> Optional[str]:
    """The most frequent of ``CSV_SEPARATORS`` in the first line of ``text``;
    None when the line holds none of them (a single-column file).

    Not ``csv.Sniffer``: on Paris' and Bologna's ";" headers it returned
    nothing or ",", and a ";" header whose names hold commas ("Fundacion CV
    Promo., Desarr.") fooled it into "," on Valencia. This rule gives the
    header LakeGen's tables have for every Valencia, Paris and Bologna CSV
    (experiments/metadata_columns/PLAN.md, 2026-11-30)."""
    first_line = text.split("\n", 1)[0]
    best = max(CSV_SEPARATORS, key=first_line.count)
    return best if first_line.count(best) else None


def _sniff_csv_separator(dataset_path: Path, sample_bytes: int = 65_536) -> Optional[str]:
    """A CSV's delimiter from its header line (:func:`csv_header_separator`),
    so the full read can stay on pandas' C engine with an explicit ``sep``
    instead of ``sep=None`` + ``engine="python"`` over the whole file. None
    (the caller falls back to the comma default) for a single-column file or
    an unreadable one."""
    try:
        with open(dataset_path, "rb") as f:
            sample = f.read(sample_bytes)
    except OSError:
        return None
    return csv_header_separator(decode_csv_bytes(sample))


def _csv_bytes_if_not_utf8(dataset_path: Path) -> Optional[bytes]:
    """The file re-encoded as UTF-8 when it is not valid UTF-8 (cp1252),
    else None. Polars reads only UTF-8: without this, Valencia's cp1252
    headers came out as "APLICACI\ufffdN"."""
    raw = Path(dataset_path).read_bytes()
    try:
        raw.decode("utf-8")
        return None
    except UnicodeDecodeError:
        return decode_csv_bytes(raw).encode("utf-8")


def _read_csv_resilient(dataset_path: Path, csv_opts: dict) -> pd.DataFrame:
    """``pd.read_csv`` with automatic, narrowest-first fallbacks for the two
    malformed-CSV patterns actually seen in this corpus (both on Valencia's
    CKAN) — neither is detectable upfront, only once the parser hits the
    specific byte/row that trips it:

    - Legacy Windows-codepage encoding instead of UTF-8 -> retry decoded as
      latin-1, which (unlike cp1252) maps every byte 0x00-0xFF to a code
      point and so cannot raise the same way twice.
    - An unescaped delimiter inside an unquoted free-text cell, desyncing the
      C parser's field count for just that row -> retry with bad lines
      skipped rather than losing the whole table over one dirty row.

    Each fallback is tried at most once (``csv_opts`` already carrying the
    fallback value is the signal not to retry it again), so a file broken in
    some third way still raises instead of looping.
    """
    try:
        return pd.read_csv(dataset_path, **csv_opts)
    except UnicodeDecodeError:
        if "encoding" in csv_opts:
            raise
        return _read_csv_resilient(dataset_path, {**csv_opts, "encoding": "latin-1"})
    except pd.errors.ParserError:
        if "on_bad_lines" in csv_opts:
            raise
        logging.getLogger(__name__).warning(
            "%s has malformed row(s) (unescaped delimiter in an unquoted "
            "cell) — dropping the bad line(s) instead of the whole table.",
            dataset_path,
        )
        return _read_csv_resilient(dataset_path, {**csv_opts, "on_bad_lines": "skip"})


def pd_read_dataset(dataset_path: Path, opts: dict = {}) -> pd.DataFrame:
    # A table the machine cannot hold is refused before it is read (on a
    # shared machine without swap, reading it froze everyone's work).
    from .memory_guard import check_load

    check_load(dataset_path)
    match dataset_path.suffix:
        case ".csv":
            csv_opts = dict(opts.get("csv", {}))
            if "sep" not in csv_opts and "delimiter" not in csv_opts:
                sniffed = _sniff_csv_separator(dataset_path)
                if sniffed is not None:
                    csv_opts["sep"] = sniffed
            return _read_csv_resilient(dataset_path, csv_opts)
        case ".parquet":
            return pd.read_parquet(dataset_path, **opts.get("parquet", {}))
        case _:
            raise ValueError(
                f"Unknown dataset format for file {dataset_path.absolute()}"
            )


def prepare_dataframe(df: pd.DataFrame, alias: str, logger=None) -> pd.DataFrame:
    """Normalize a DataFrame for pipeline processing.

    - Converts numeric column labels to strings
    - Logs warning if conversion was needed (with alias and count)

    Returns the normalized DataFrame.
    """
    if logger is None:
        logger = logging.getLogger(__name__)

    # Detect columns that are not already strings
    non_str_cols = [c for c in df.columns if not isinstance(c, str)]
    if non_str_cols:
        logger.warning(
            "Dataset '%s' has %d numeric column label(s) — converting to str.",
            alias,
            len(non_str_cols),
        )

    df.columns = df.columns.astype(str)
    return df


import re

def _is_usable_column_label(col) -> bool:
    """
    Returns False only if the column name is unusable outright: blank or
    whitespace-only after stripping — there's no meaningful way to label,
    show, or reference such a column, so it's dropped.

    Everything else is kept, INCLUDING names that aren't safe to reference
    as a bare SQL/pandas identifier: purely numeric strings ("2023"), names
    with spaces/punctuation/non-ASCII characters, or names matching a SQL
    reserved word (e.g. "from", "group", "limit"). DuckDB and pandas accept
    any string as a column label — such names just require a quoted/bracketed
    reference (`"col name"` in SQL, `df["col name"]` in pandas) instead of a
    bare identifier, which is enforced via the statement-generation prompts
    and SQLValidator's unquoted-special-column check, not by dropping the
    column here.
    """
    return str(col).strip() != ""


# ---------------------------------------------------------------------------
# Prompt-size shielding for oversized cell values.
#
# A raw WKT geometry cell (e.g. a parking-meter rate-zone MULTIPOLYGON) can
# run to hundreds of thousands of characters — thousands of coordinate pairs
# concatenated at full precision, possibly bundling several disjoint rings.
# Every place that renders a table SAMPLE or an executed RESULT into an LLM
# prompt (task proposer, table-description generation, query planning, code
# generation, code validation's error feedback, code judging) must go
# through ``summarize_large_value``/``shield_dataframe_for_prompt`` below
# instead of embedding the raw value. The dataframe used for actual code
# EXECUTION (and the persisted query-result JSON) must stay untouched, or a
# query that genuinely needs the real value would silently operate on the
# summary string instead of the data.
# ---------------------------------------------------------------------------

LARGE_VALUE_CHARS = 300
_VALUE_EDGE_CHARS = 100

# Target size for a SIMPLIFIED-but-still-real WKT geometry (see
# _simplify_wkt_geometry) — deliberately larger than LARGE_VALUE_CHARS: the
# point of simplifying instead of just describing is to keep an actually
# readable rough shape, not to match the terse metadata line's size.
WKT_SIMPLIFIED_BUDGET_CHARS = 800
_WKT_SIMPLIFY_SEED_FRACTION = 0.003   # 0.3% of the geometry's bbox diagonal
_WKT_SIMPLIFY_GROWTH_FACTOR = 3
_WKT_SIMPLIFY_MAX_ATTEMPTS = 8
_WKT_ROUNDING_PRECISION = 6           # ~11cm at the equator for lon/lat data

_WKT_GEOM_RE = re.compile(
    r'^\s*(MULTI)?(POINT|LINESTRING|POLYGON|GEOMETRYCOLLECTION)\s*[ZM]{0,2}\s*\(',
    re.IGNORECASE,
)
_WKT_COORD_RE = re.compile(r'(-?\d+(?:\.\d+)?)\s+(-?\d+(?:\.\d+)?)')

try:
    from shapely import wkt as _shapely_wkt
    _SHAPELY_AVAILABLE = True
except ImportError:  # pragma: no cover - shapely is a normal dependency
    _SHAPELY_AVAILABLE = False


def _simplify_wkt_geometry(value: str) -> Optional[str]:
    """Shrink a WKT geometry literal to a real, valid, lower-fidelity
    version of the SAME shape — coordinate-precision rounding plus
    scale-aware adaptive Douglas-Peucker simplification (shapely) — rather
    than replacing it with metadata about it.

    Returns ``None`` (caller falls back to the metadata-only descriptor)
    when shapely isn't installed, ``value`` doesn't parse as WKT, or no
    simplification attempt fits ``WKT_SIMPLIFIED_BUDGET_CHARS`` — a
    MULTIPOLYGON bundling thousands of disjoint rings (e.g. every census
    block in a borough) has a hard size floor no tolerance can beat, since
    simplify() thins vertices WITHIN a ring but never drops whole rings.
    """
    if not _SHAPELY_AVAILABLE:
        return None
    try:
        geom = _shapely_wkt.loads(value)
    except Exception:
        return None
    if geom.is_empty:
        return None

    def _serialize(g) -> str:
        return _shapely_wkt.dumps(g, rounding_precision=_WKT_ROUNDING_PRECISION)

    try:
        minx, miny, maxx, maxy = geom.bounds
    except Exception:
        return None
    diagonal = ((maxx - minx) ** 2 + (maxy - miny) ** 2) ** 0.5

    # A degenerate/point-like geometry has no meaningful tolerance scale —
    # precision-rounding alone is the only lever available.
    if diagonal <= 0:
        candidate = _serialize(geom)
        return candidate if len(candidate) <= WKT_SIMPLIFIED_BUDGET_CHARS else None

    tolerance = diagonal * _WKT_SIMPLIFY_SEED_FRACTION
    for _ in range(_WKT_SIMPLIFY_MAX_ATTEMPTS):
        try:
            candidate = _serialize(geom.simplify(tolerance, preserve_topology=True))
        except Exception:
            return None
        if len(candidate) <= WKT_SIMPLIFIED_BUDGET_CHARS:
            return candidate
        tolerance *= _WKT_SIMPLIFY_GROWTH_FACTOR
    return None


def _summarize_wkt(value: str) -> Optional[str]:
    """Collapse a full-precision WKT geometry literal (POINT/LINESTRING/
    POLYGON/MULTI*/GEOMETRYCOLLECTION) down to something prompt-sized.

    Prefers a real, simplified version of the SAME shape (see
    ``_simplify_wkt_geometry``) — an LLM (or a person) can still tell what
    the shape roughly looks like, not just that one exists. Falls back to a
    compact structural summary — geometry type, ring count, vertex count,
    bounding box — when shapely is unavailable, the value doesn't parse, or
    the geometry is too complex (too many disjoint rings) to fit the
    simplification budget at any tolerance. Returns ``None`` for any string
    that isn't WKT at all, so the caller falls back to generic truncation.
    """
    header = _WKT_GEOM_RE.match(value)
    if not header:
        return None

    simplified = _simplify_wkt_geometry(value)
    if simplified is not None:
        return f"{simplified} [simplified: {len(value):,} -> {len(simplified):,} chars]"

    geom_type = f"{(header.group(1) or '').upper()}{header.group(2).upper()}"

    coords = _WKT_COORD_RE.findall(value)
    n_vertices = len(coords)
    n_rings = value.count("((") or (1 if coords else 0)

    bbox = ""
    if coords:
        xs = [float(x) for x, _ in coords]
        ys = [float(y) for _, y in coords]
        bbox = f", bbox=[{min(xs):.6f}, {min(ys):.6f}, {max(xs):.6f}, {max(ys):.6f}]"

    return (
        f"<{geom_type} WKT: {n_rings} ring(s), {n_vertices:,} vertices{bbox}, "
        f"{len(value):,} chars — full value omitted, too large for prompt>"
    )


def summarize_large_value(value: Any, max_chars: int = LARGE_VALUE_CHARS) -> Any:
    """Return ``value`` unchanged unless it is a string longer than
    ``max_chars`` — in which case return a compact PATTERN summary instead
    of either the full raw blob or a context-free truncation.

    A WKT geometry literal gets a real, simplified version of the SAME
    shape when possible, otherwise a structural summary (type, ring/vertex
    counts, bounding box) — see ``_summarize_wkt``. Any other oversized
    string (long free text, or a validator's exception message with a huge
    value embedded mid-sentence) gets a head+tail excerpt, so context on
    BOTH ends survives — error messages often carry the useful part (e.g.
    "... to type DOUBLE") at the very end, not the start.
    """
    if not isinstance(value, str) or len(value) <= max_chars:
        return value

    wkt_summary = _summarize_wkt(value)
    if wkt_summary is not None:
        return wkt_summary

    head = value[:_VALUE_EDGE_CHARS]
    tail = value[-_VALUE_EDGE_CHARS:]
    elided = len(value) - 2 * _VALUE_EDGE_CHARS
    return f"{head} …[{elided:,} chars elided]… {tail}"


def shield_dataframe_for_prompt(
    df: pd.DataFrame, max_chars: int = LARGE_VALUE_CHARS
) -> pd.DataFrame:
    """Return a COPY of ``df`` with oversized cell values (see
    ``summarize_large_value``) replaced by compact pattern summaries.

    For LLM-facing rendering ONLY (sample previews, table descriptions,
    judge payloads) — never use the return value for code execution or for
    the persisted query-result JSON.
    """
    return df.map(lambda v: summarize_large_value(v, max_chars))


def shield_polars_df_for_prompt(
    df: pl.DataFrame, max_chars: int = LARGE_VALUE_CHARS
) -> pl.DataFrame:
    """Polars counterpart of :func:`shield_dataframe_for_prompt` — same
    contract, for the polars-based ``load_dataset_info`` sample view."""
    string_cols = [c for c in df.columns if df[c].dtype == pl.Utf8]
    if not string_cols:
        return df
    # Series, not pl.col(name): a label such as ``*`` or ``^code$`` would be
    # read as a wildcard or a regex.
    return df.with_columns([
        df.get_column(c).map_elements(
            lambda v: summarize_large_value(v, max_chars), return_dtype=pl.Utf8
        )
        for c in string_cols
    ])


def clean_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Column-level cleaning shared by ``prepare_dataset`` (the view shown to
    the LLM during analysis/planning) and ``QueryExecutor.load_tables`` (the
    view the generated code actually runs against) — kept as ONE function
    specifically so those two call sites can never silently diverge again
    (see ``QueryExecutor``'s docstring for the history of that happening).

    Stringifies non-string column labels (int/float/complex — can occur with
    parquet/Excel sources) rather than dropping them, then drops only blank/
    whitespace-only labels (see ``_is_usable_column_label``) — columns with
    spaces, punctuation, non-ASCII characters, purely-numeric names, or SQL
    reserved words are kept as-is; generated code references them via a
    quoted/bracketed identifier instead of a bare one (see the
    statement-generation prompts and ``SQLValidator``'s unquoted-special-
    column check). It deliberately does NOT touch cell values: no bad-token
    conversion, no numeric coercion, no null handling — those are now
    decisions the query planner makes explicitly (see the ``clean`` plan
    op), informed by the raw per-column statistics ``ColumnStatistics``
    computes. Also deliberately NOT row- or column-COUNT limiting: that's a
    prompt-size concern specific to the analysis view, never safe to apply
    at execution time (see ``QueryExecutor``).
    """
    # Both steps only when they change something: on a 113M-row table each
    # was a full copy of the frame (rename and column selection copy).
    if any(not isinstance(c, str) for c in df.columns):
        df = df.rename(columns={c: str(c) for c in df.columns if not isinstance(c, str)})
    valid_columns = [c for c in df.columns if _is_usable_column_label(c)]
    if len(valid_columns) == len(df.columns):
        return df
    return df[valid_columns]


def prepare_dataset(
    dataset_path: Path,
    involved_cols: list[str],
    limit_to_n_columns: int = 20,
    sample_size: int = 5,
    limit_to_n_rows: Optional[int] = None,
    seed: int = 0,
) -> tuple[dict, dict]:
    # Loaded raw: no bad-token->NaN conversion, no numeric coercion, no
    # null-row dropping (not even on the mandatory link columns) — those
    # were previously forced here unconditionally, but are now judgment
    # calls the query planner makes explicitly via a ``clean`` plan step,
    # informed by the raw per-column statistics ``ColumnStatistics``
    # computes from exactly this view. Pandas' own default NA-token
    # detection (blank cells, "NaN", "NULL", ...) still applies via
    # ``pd_read_dataset``'s underlying ``pd.read_csv``/``read_parquet`` —
    # that's an unambiguous "this cell is empty" signal, not a portal-
    # specific convention needing a judgment call.
    started = time.perf_counter()
    df = pd_read_dataset(dataset_path, opts={"csv": {"low_memory": False}})
    load_seconds = time.perf_counter() - started

    # Row cap for the LLM-facing view only — opt-in. The statement-generation
    # pipeline passes ``None`` (no cap): the model still sees just a handful
    # of sample rows, but column statistics are computed over every row, and
    # generated code is executed against the full unfiltered table
    # (QueryExecutor.load_tables), so nothing is judged on a truncated slice.
    sliced = limit_to_n_rows is not None and limit_to_n_rows < len(df)
    if sliced:
        df = df.head(limit_to_n_rows)

    df = clean_columns(df)

    selected_cols = select_columns(df.columns.tolist(), limit_to_n_columns, involved_cols)
    # A copy only when the frame is a slice of the loaded one: the frame
    # just read is already owned here (the copy cost a second full frame on
    # the largest tables).
    if sliced or selected_cols != df.columns.tolist():
        df = df[selected_cols].copy()

    # No per-column null / distinct counts: the statement-generation prompts
    # take them from the Column Statistics block (the nunique pass alone took
    # 45 s on a 113M-row table and nothing read it).
    dataset_info, column_typings = extract_dataset_info(
        df, sample_size=sample_size, seed=seed, column_details=False
    )
    dataset_info["dataset_name"] = dataset_path.stem
    dataset_info["id"] = dataset_path.stem
    # LakeGen's time limit covers loading the table too (QueryValidator).
    df.attrs["orqa_load_seconds"] = load_seconds

    return df, dataset_info

def extract_dataset_info(
    df: pd.DataFrame,
    sample_size: int = 5,
    seed: int = 0,
    column_details: bool = True,
) -> tuple[dict, dict]:
    """
    Extract dataset info from an already-filtered pandas DataFrame.
    Returns a dict ready to be unpacked as kwargs for load_prompt, and column typings.
    With ``column_details=False`` the ``columns_details`` entry (a full
    null and distinct count per column) is left out.
    """
    # Build detailed column information string
    column_typings = {}
    coldetails = ""
    for col in df.columns:
        column_typings[col] = pd.api.types.is_numeric_dtype(df[col])
        if column_details:
            null_count = df[col].isna().sum()
            n_unique = df[col].nunique()
            dtype = df[col].dtype
            coldetails += f"\n- {col} {dtype}: {null_count} nulls, {n_unique} unique values."

    sample = df.sample(min(sample_size, len(df)), random_state=seed)
    sample_md = shield_dataframe_for_prompt(sample).to_markdown(index=False)

    info = {
        "id": "dataframe",
        "dataset_name": "dataframe",
        "num_rows": len(df),
        "num_columns": len(df.columns),
        "sample_data": sample_md,
        "columns": df.columns.tolist(),
    }
    if column_details:
        info["columns_details"] = coldetails

    return info, column_typings
#def remove_bad_tokens(df,bad_tokens):
#    if bad_tokens:
#        mask = ~df.apply(
#            lambda col: col.astype(str).isin([str(t) for t in bad_tokens])
#        ).any(axis=1)
#        df = df[mask]
#    return df 
#def remove_bad_tokens(df,bad_tokens):
#    df = pd_read_dataset(dataset_path,na_values=bad_tokens)
#    df.dropna()
#    return df

def save_json(data, path: Path, indent: int = 2) -> None:
        # Written next to the file and renamed over it: a run killed while
        # saving (out of memory, the memory watchdog) keeps the previous
        # complete file instead of a truncated one.
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
        try:
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=indent, ensure_ascii=False)
            os.replace(tmp, path)
        finally:
            if tmp.exists():
                tmp.unlink()

def load_json(path: Path):
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)

def count_keywords(query: str, kind: str = "SQL") -> dict[str, int]:
        keywords = SQL_KEYWORDS if kind == "SQL" else PANDAS_KEYWORDS
        query_upper = query.upper() if kind == "SQL" else query
        counts = {}
        for kw in sorted(keywords):
            kw_pattern = kw.upper() if kind == "SQL" else kw
            pattern = rf'\b{re.escape(kw_pattern)}\b'
            matches = re.findall(pattern, query_upper, flags=re.IGNORECASE)
            if matches:
                counts[kw] = len(matches)
        return counts

