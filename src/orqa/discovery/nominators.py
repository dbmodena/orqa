"""Partner nominators: the one step that differs between discovery methods.

A nominator ranks, for a query table, the partner tables worth showing the
pair selector. Everything after nomination (schema gate, pair selector,
execution checks, storage) is the shared loop in ``discovery.loop``.

- ``SemanticNominator``: cluster-mates by metadata-embedding cosine.
- ``BlendNominator``: value overlap in the BLEND index, searched as in the
  OrQA paper (every informative column, every hit a partner), optionally
  fused to the semantic method's fan-out or seeded by the task proposer.
- ``HeaderNominator``: Jaccard of column names, the trivial baseline.
- ``RandomNominator``: random eligible tables, a control.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import duckdb
import numpy as np
import pandas as pd
import polars as pl

from conf import OrQAConfig

from ..utils import pl_scan_dataset, split_dataset_stem

# Reciprocal rank fusion constant (Cormack et al., 2009).
RRF_K = 60

# Seconds a single BLEND search may run before it is interrupted.
SEARCH_TIMEOUT = 30

_SEARCH_ERRORS = (TimeoutError, RuntimeError, MemoryError, duckdb.Error)


@dataclass
class Nomination:
    """Ranked partners (best first, with the nominator's score), plus what
    nominating cost: LLM tokens and the record to log (task-proposer seeding
    only).

    ``ranks`` gives each partner the place that put it in the list (1 =
    best): its position for a single ranking, its best place in any seed
    column's search for BLEND's paper search. A partner is in the list cut
    at K exactly when its rank is <= K, so one run at the largest K yields
    every smaller one. ``details`` is what the nominations log keeps beyond
    the partners (BLEND: every seed column's hits)."""

    partners: list[tuple[str, float]]
    token_usage: Optional[dict] = None
    record: Optional[dict] = None
    searches: int = 0
    ranks: dict[str, int] = field(default_factory=dict)
    details: Optional[dict] = None


def _positions(partners: list[tuple[str, float]]) -> dict[str, int]:
    return {table_id: place for place, (table_id, _) in enumerate(partners, start=1)}


@dataclass
class _Ranked:
    scores: dict = field(default_factory=dict)

    def add(self, ranking: list[str]) -> None:
        for rank, table_id in enumerate(ranking, start=1):
            self.scores[table_id] = self.scores.get(table_id, 0.0) + 1.0 / (RRF_K + rank)

    def top(self, k: int) -> list[tuple[str, float]]:
        ordered = sorted(self.scores.items(), key=lambda item: (-item[1], item[0]))
        return [(table_id, round(score, 6)) for table_id, score in ordered[:k]]


def is_record_number(series: pl.Series) -> bool:
    """The column statistics' "record id (sequence)" fact: whole numbers,
    distinct in every row, filling a regular run (``numeric_profile``), not
    dates written as numbers. A row number of one file shares its values
    with every other file's row numbers by coincidence."""
    from ..agent.prompting.statistics import _date_as_number, numeric_profile

    values = series.drop_nulls()
    if not values.dtype.is_numeric() or values.len() == 0:
        return False
    codes, uniques = pd.factorize(values.to_numpy())
    counts = np.bincount(codes, minlength=len(uniques))
    if "sequence" not in numeric_profile(uniques, counts, codes):
        return False
    whole = np.all(np.mod(uniques, 1) == 0)
    return not (whole and _date_as_number(uniques.astype(np.int64)))


class ExactNeighborIndex:
    """Every other table by cosine of the metadata embeddings (one
    matrix-vector product per query), above the threshold, ties by id: the
    exact top k, where cluster-mates missed half of it (blend_revival.md
    4.3)."""

    def __init__(self, ids: list[str], vectors: np.ndarray):
        self.ids = list(ids)
        self._row_of = {dataset_id: row for row, dataset_id in enumerate(self.ids)}
        matrix = np.asarray(vectors, dtype=np.float32)
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        self.unit = matrix / norms

    def query_neighbors(self, dataset_id: str, top_k: int, cos_threshold: float,
                        allowed: Optional[set[str]] = None) -> list[tuple[str, float]]:
        row = self._row_of.get(dataset_id)
        if row is None:
            return []
        sims = self.unit @ self.unit[row]
        candidates = np.flatnonzero(sims >= cos_threshold)
        scored = [
            (self.ids[i], float(sims[i]))
            for i in candidates
            if i != row and (allowed is None or self.ids[i] in allowed)
        ]
        scored.sort(key=lambda pair: (-pair[1], pair[0]))
        return scored[:top_k]


class SemanticNominator:
    """Cluster-mates by cosine of metadata embeddings, above
    ``cosine_similarity_threshold``."""

    name = "semantic"
    score_key = "cosine_sim"

    def __init__(self, cfg: OrQAConfig):
        from ..embedding_discovery import pipeline as semantic

        self.cfg = cfg
        self.ids, self.index = semantic.build_neighbor_index(cfg)
        if cfg.candidates_discovery.exact_neighbors:
            self.index = ExactNeighborIndex(self.ids, self.index.vectors)

    def table_ids(self) -> set[str]:
        return set(self.ids)

    def nominate(self, dataset_id: str, dataset_path: Path, Q_df: pl.DataFrame, k: int,
                 allowed: Optional[set[str]] = None) -> Nomination:
        """``allowed``: the partners the pair memory rule leaves (None: all);
        the top k is taken among them."""
        cd = self.cfg.candidates_discovery
        if allowed is None:
            neighbors = self.index.query_neighbors(dataset_id, k, cd.cosine_similarity_threshold)
        else:
            neighbors = self.index.query_neighbors(dataset_id, k, cd.cosine_similarity_threshold, allowed=allowed)
        partners = [(r_id, round(cosine, 3)) for r_id, cosine in neighbors]
        return Nomination(partners, ranks=_positions(partners))

    def close(self) -> None:
        pass


class BlendNominator:
    """Partners by value overlap in the BLEND index.

    Seeds (``blend.seed_with_proposer`` false, the default) are the OrQA
    paper's: every informative column of the query table (at least
    ``seed_min_distinct`` distinct values, at most ``seed_max_null_share``
    missing), without row-number columns (``is_record_number``), each
    searched with BLEND's single-column join for its
    ``top_k_results_per_task`` best TABLES (``BlendSearch.join_tables``: the
    query table and ineligible tables take no place). With the task
    proposer, its join columns are the seeds.

    ``blend.paper_search`` true (the paper): every hit's table is a partner,
    scored by the most distinct values it shares with a seed column
    (``blend_overlap``), ranked by its best place in any seed's search (then
    overlap, then id); ``k`` is not applied. False: one union search with the
    whole table is added (with the proposer, only if it proposed a union),
    the rankings are fused by reciprocal rank (``blend_score``) and the best
    ``k`` are the partners. Either way every seed's hits go to the
    nominations log (``Nomination.details``).
    """

    name = "blend"

    def __init__(self, cfg: OrQAConfig, eligible: set[str], metadata: dict):
        self.cfg = cfg
        self.paper_search = cfg.blend_opts.paper_search
        self.score_key = "blend_overlap" if self.paper_search else "blend_score"
        if cfg.blend_opts.index_format == "value":
            from ..value_index import ValueSearch

            self.search = ValueSearch(cfg)
        else:
            from ..blend_index import BlendSearch

            self.search = BlendSearch(cfg)
        indexed = self.search.table_ids()
        self.ids = set(eligible) & indexed
        missing = len(set(eligible) - indexed)
        if missing:
            print(f"BLEND index lacks {missing} eligible tables: rebuild it with the `index` step to include them.")
        self.metadata = metadata
        self.proposer = None
        if cfg.blend_opts.seed_with_proposer:
            from ..agent.agent import CandidatesDiscoveryAgent

            self.proposer = CandidatesDiscoveryAgent(cfg.llm_config_path / "litellm.yaml")

    def table_ids(self) -> set[str]:
        return self.ids

    def seed_columns(self, Q_df: pl.DataFrame) -> list[str]:
        opts = self.cfg.blend_opts
        seeds = []
        for name in Q_df.columns:
            column = Q_df.get_column(name)
            if Q_df.height == 0 or column.null_count() / Q_df.height > opts.seed_max_null_share:
                continue
            if column.n_unique() < opts.seed_min_distinct or is_record_number(column):
                continue
            seeds.append(name)
        return seeds

    def _proposer_seeds(self, dataset_id: str, dataset_path: Path, Q_df: pl.DataFrame):
        cd = self.cfg.candidates_discovery
        resource_id = split_dataset_stem(dataset_id)[-1]
        proposal = self.proposer.propose_tasks(
            dataset_path,
            dataset_path.suffix.lstrip("."),
            self.metadata.get(resource_id) or {},
            self.cfg.polars_opts.scan,
            cd.min_dataset_height,
            cd.limit_to_n_columns,
            cd.sample_size,
            self.cfg.seed,
        )
        if not proposal or not isinstance(proposal.get("tasks"), dict):
            return [], False, proposal
        tasks = proposal["tasks"]
        named = [c for t in tasks.get("join_tasks", []) for c in t.get("columns", [])]
        named += [t["join_column"] for t in tasks.get("join_correlation_tasks", []) if t.get("join_column")]
        seeds = [c for c in dict.fromkeys(named) if c in Q_df.columns]
        return seeds, bool(tasks.get("union_tasks")), proposal

    def nominate(self, dataset_id: str, dataset_path: Path, Q_df: pl.DataFrame, k: int,
                 allowed: Optional[set[str]] = None) -> Nomination:
        """``allowed``: the partners the pair memory rule leaves (None: all)."""
        if dataset_id not in self.ids:
            return Nomination([])
        depth = self.cfg.candidates_discovery.top_k_results_per_task
        token_usage = record = None
        if self.proposer is None:
            seeds, with_union = self.seed_columns(Q_df), True
        else:
            seeds, with_union, proposal = self._proposer_seeds(dataset_id, dataset_path, Q_df)
            if proposal:
                token_usage = proposal.get("token_usage")
                record = {"dataset": dataset_id, "seeds": proposal.get("tasks"), "token_usage": token_usage}

        candidates = self.ids if allowed is None else self.ids & allowed
        allowed = candidates - {dataset_id}
        searches = len(seeds)
        if hasattr(self.search, "join_tables_many"):
            hits_of = self._join_hits_many(dataset_id, Q_df, seeds, depth, candidates)
            per_seed = [(column, hits_of.get(column, [])) for column in seeds]
        else:
            per_seed = [(column, self._join_hits(dataset_id, Q_df, column, depth, candidates)) for column in seeds]
        details = {
            "seeds": [
                {"column": column, "hits": [[t, r_column, n] for t, r_column, n in hits]}
                for column, hits in per_seed
            ]
        }
        if self.paper_search:
            # Every hit counts; a table hit by several seeds keeps its best
            # overlap and its best place.
            overlap: dict[str, int] = {}
            ranks: dict[str, int] = {}
            for _, hits in per_seed:
                for place, (table_id, _, n) in enumerate(hits, start=1):
                    if table_id in allowed:
                        overlap[table_id] = max(overlap.get(table_id, 0), n)
                        ranks[table_id] = min(ranks.get(table_id, place), place)
            partners = sorted(overlap.items(), key=lambda item: (ranks[item[0]], -item[1], item[0]))
            return Nomination(partners, token_usage, record, searches, ranks, details)

        ranked = _Ranked()
        if with_union:
            searches += 1
            try:
                union_hits = [t for t in self.search.union(Q_df, depth, timeout=SEARCH_TIMEOUT) if t in allowed]
            except _SEARCH_ERRORS as e:
                print(f"Union search failed for {dataset_id}: {type(e).__name__}: {e}")
                union_hits = []
            ranked.add(union_hits)
            details["union"] = union_hits
        for _, hits in per_seed:
            ranked.add([t for t in dict.fromkeys(t for t, _, _ in hits) if t in allowed])
        partners = ranked.top(k)
        return Nomination(partners, token_usage, record, searches, _positions(partners), details)

    def _join_hits(self, dataset_id: str, Q_df: pl.DataFrame, column: str, depth: int,
                   candidates: Optional[set[str]] = None) -> list[tuple[str, str, int]]:
        """The ``depth`` best tables for one seed column, the query table and
        ineligible tables excluded; [] when the search fails."""
        try:
            return self.search.join_tables(
                Q_df.get_column(column), depth, exclude=(dataset_id,),
                allowed=self.ids if candidates is None else candidates, timeout=SEARCH_TIMEOUT
            )
        except _SEARCH_ERRORS as e:
            print(f"Join search failed for {dataset_id} on {column!r}: {type(e).__name__}: {e}")
            return []

    def _join_hits_many(self, dataset_id: str, Q_df: pl.DataFrame, seeds: list[str], depth: int,
                        candidates: set[str]) -> dict[str, list[tuple[str, str, int]]]:
        """Every seed's hits in one scan of the value index; a seed whose
        batch failed is searched alone ([] when that fails too)."""
        if not seeds:
            return {}
        try:
            return self.search.join_tables_many(
                {c: Q_df.get_column(c) for c in seeds}, depth, exclude=(dataset_id,), allowed=candidates,
                timeout=SEARCH_TIMEOUT * len(seeds),
            )
        except _SEARCH_ERRORS as e:
            print(f"Batched join search failed for {dataset_id}: {type(e).__name__}: {e}; searching seed by seed")
            return {c: self._join_hits(dataset_id, Q_df, c, depth, candidates) for c in seeds}

    def close(self) -> None:
        self.search.close()


class HeaderNominator:
    """Partners by Jaccard similarity of lowercased column names: the trivial
    baseline every method must beat."""

    name = "header"
    score_key = "header_jaccard"

    def __init__(self, cfg: OrQAConfig, eligible: dict[str, Path]):
        self.cfg = cfg
        self.paths = eligible
        self._columns: Optional[dict[str, frozenset]] = None

    def table_ids(self) -> set[str]:
        return set(self.paths)

    def _all_columns(self) -> dict[str, frozenset]:
        if self._columns is None:
            scan = self.cfg.polars_opts.scan
            self._columns = {
                table_id: frozenset(str(c).strip().lower() for c in pl_scan_dataset(path, scan).collect_schema().names())
                for table_id, path in self.paths.items()
            }
        return self._columns

    def nominate(self, dataset_id: str, dataset_path: Path, Q_df: pl.DataFrame, k: int) -> Nomination:
        columns = self._all_columns()
        mine = frozenset(str(c).strip().lower() for c in Q_df.columns)
        scored = []
        for table_id, theirs in columns.items():
            if table_id == dataset_id:
                continue
            union = len(mine | theirs)
            score = len(mine & theirs) / union if union else 0.0
            if score > 0:
                scored.append((table_id, round(score, 6)))
        scored.sort(key=lambda item: (-item[1], item[0]))
        return Nomination(scored[:k], ranks=_positions(scored[:k]))

    def close(self) -> None:
        pass


class RandomNominator:
    """``k`` random eligible tables other than the query table (seeded by the
    run seed and the query table): a control the pair selector should reject.
    Tables of the query's own dataset are drawn like any other: same-dataset
    partners get no special treatment anywhere in discovery."""

    name = "random"
    score_key = "random_rank"

    def __init__(self, cfg: OrQAConfig, eligible: set[str]):
        self.seed = cfg.seed
        self.ids = sorted(eligible)

    def table_ids(self) -> set[str]:
        return set(self.ids)

    def nominate(self, dataset_id: str, dataset_path: Path, Q_df: pl.DataFrame, k: int) -> Nomination:
        pool = [t for t in self.ids if t != dataset_id]
        picked = random.Random(f"{self.seed}:{dataset_id}").sample(pool, min(k, len(pool)))
        partners = [(t, float(rank)) for rank, t in enumerate(picked, start=1)]
        return Nomination(partners, ranks=_positions(partners))

    def close(self) -> None:
        pass
