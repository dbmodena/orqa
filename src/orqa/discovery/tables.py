"""Which tables discovery works with, and the seeds it starts from. Shared by
every nominator, so all methods see the same tables and the same seeds."""

import logging
import random
from pathlib import Path

from conf import OrQAConfig

from ..embedding_discovery.embeddings import load_raw_normalized_metadata
from ..utils import dataset_id_to_resource_id, dataset_index_shape, remove_file_extension, split_dataset_stem

logger = logging.getLogger(__name__)


def eligible_tables(cfg: OrQAConfig, verbose: bool = True) -> dict[str, Path]:
    """``{dataset_id: path}`` of the tables discovery may use, in file order.

    A table is left out when it has no portal metadata record, no rows, no
    columns, or more than ``limit_to_n_columns`` columns: agents only ever
    get whole tables, and a table too wide for that is dropped instead of
    shown as a lossy slice. An unreadable file is left out too.
    """
    raw_metadata = load_raw_normalized_metadata(cfg.normalized_metadata_filepath)
    scan_opts = cfg.polars_opts.scan
    max_columns = cfg.candidates_discovery.limit_to_n_columns

    tables: dict[str, Path] = {}
    skipped = skipped_empty = skipped_wide = 0
    for filepath in sorted(cfg.datasets_path.iterdir()):
        if not filepath.is_file():
            continue
        dataset_id = remove_file_extension(filepath.name)
        if raw_metadata.get(dataset_id_to_resource_id(dataset_id)) is None:
            skipped += 1
            continue
        try:
            n_columns, has_rows = dataset_index_shape(filepath, scan_opts)
        except Exception as exc:
            logger.warning("Could not inspect %s (%s); excluding it.", filepath.name, exc)
            n_columns, has_rows = 0, False
        if n_columns == 0 or not has_rows:
            skipped_empty += 1
            continue
        if n_columns > max_columns:
            skipped_wide += 1
            continue
        tables[dataset_id] = filepath

    if verbose:
        if skipped:
            print(f"Skipped {skipped} datasets without metadata records.")
        if skipped_empty:
            print(f"Skipped {skipped_empty} datasets with no rows or columns.")
        if skipped_wide:
            print(f"Skipped {skipped_wide} datasets wider than {max_columns} columns (limit_to_n_columns).")
    return tables


def queue_entry(dataset_id: str, filepath: Path) -> tuple[str, Path, str, str]:
    return (dataset_id, filepath, *split_dataset_stem(dataset_id))  # ty: ignore


def sample_seed_datasets(
    datasets_path: Path,
    n_datasets_to_sample: int,
    seed: int,
    allowed_ids: set[str] | None = None,
) -> list[tuple[str, Path, str, str]]:
    """Seeds sampled from a sorted listing (the same seed gives the same
    sample on any filesystem), restricted to ``allowed_ids``."""
    datasets = [f for f in sorted(datasets_path.iterdir()) if f.is_file()]
    if allowed_ids is not None:
        datasets = [f for f in datasets if remove_file_extension(f.name) in allowed_ids]
    assert len(datasets) >= n_datasets_to_sample, (
        f"Too many datasets to sample: {len(datasets)} < {n_datasets_to_sample}"
    )
    random.seed(seed)
    sample = random.sample(datasets, n_datasets_to_sample)
    return [queue_entry(remove_file_extension(f.name), f) for f in sample]


def get_seed_datasets(cfg: OrQAConfig, allowed_ids: set[str] | None = None) -> list[tuple[str, Path, str, str]]:
    return sample_seed_datasets(
        cfg.datasets_path, cfg.candidates_discovery.n_random_dataset_seeds, cfg.seed, allowed_ids
    )


def fixed_query_tables(cfg: OrQAConfig) -> list[tuple[str, Path, str, str]]:
    """Fixed-query-table mode (``candidates_discovery.query_tables``): every
    eligible table in one seeded random order, the same for every method.
    The loop takes them in this order (popping from the end, so the list is
    reversed) and stops after ``query_tables`` usable ones; tables it skips
    (too small, unreadable) do not count, by the same rule for every method."""
    tables = eligible_tables(cfg, verbose=False)
    order = sorted(tables)
    random.Random(cfg.seed).shuffle(order)
    return [queue_entry(t, tables[t]) for t in reversed(order)]


def table_sizes(cfg: OrQAConfig):
    """The size rule (``max_table_load_gb``) over the estimates cache in
    ``load_estimates_path``, shared with generation."""
    from ..utils.memory_guard import TableSizes

    return TableSizes(cfg.candidates_discovery.load_estimates_path, cfg.max_table_load_gb)


def raw_load_estimates(cfg: OrQAConfig, table_ids, workers: int = 8) -> dict:
    """``memory_guard.estimate_load_bytes`` of each table (the peak of loading
    it whole), cached by file size and mtime; ``None`` for a table whose
    first rows cannot be decoded."""
    files = {t: cfg.datasets_path / f"{t}.{cfg.datasets_format}" for t in sorted(table_ids)}
    return table_sizes(cfg).estimates(files, workers=workers)


def load_estimates(cfg: OrQAConfig, table_ids, workers: int = 8) -> dict[str, int]:
    """``raw_load_estimates`` with an unknown estimate counted as 0, as the
    pair memory rule always did (``check_load`` still guards the read)."""
    return {t: (e or 0) for t, e in raw_load_estimates(cfg, table_ids, workers).items()}
