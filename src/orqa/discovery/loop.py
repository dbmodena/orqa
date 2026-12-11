"""
Candidates discovery: one loop for every method.

For each query table (a breadth-first frontier seeded with a random sample of
the eligible tables, or, with ``query_tables``, a fixed list drawn once and
the same for every method, without expansion):
    1. A nominator ranks partner tables (``discovery.nominators``): the only
       step that differs between methods (``candidates_discovery.method``:
       semantic = metadata embeddings, blend = value overlap). With
       ``max_pair_load_gb`` only partners that fit in memory together with
       the query table are candidates (the pair memory rule).
    2. Each unordered pair is judged once. COMA matches column names; with
       ``evidence_filter`` the shared values of every column pair are read
       too and the pair is dropped only when it has neither (`no_evidence`),
       otherwise the header schema gate decides.
    3. The pair selector agent sees both tables, the schema matches and (with
       ``value_evidence_pairs``) the column pairs sharing values, not the
       nominator or its score, and selects union / join / join-correlation
       tasks with their columns.
    4. Claims are executed: join-correlations always (with
       ``max_join_fanout``: on BLEND tokens, bounded by the fan-out ratio);
       joins with ``execute_joins``; unions with ``check_unions``.
    5. Candidates are stored with their evidence inline, the graph grows, and
       (frontier mode) partners with a candidate join the frontier.
With ``scorer`` the OrQA paper's Scorer also judges every pair, before any
gate (``discovery.scorer``): the 2x2 grid of nominator x judge.

Budget and table limit come from the workflow yaml (``tokens_budget``, None =
no limit; ``max_datasets_to_process``, or ``query_tables``). A run resumes
from its own outputs (``tasks_results``, ``proposed_tasks``) when they exist.

Evaluation logs: ``nominations`` (every query table's ranked partners),
``pair_outcomes`` (where each nominated pair ended: ``seen``: judged earlier
from the other table; ``no_metadata``, ``unreadable``, ``too_small_or_wide``,
``schema_error``; ``gate_rejected`` or ``no_evidence``; ``selector_failed``;
``selector_rejected``: empty lists; ``selected``, with proposals, stored
candidates and dropped claims per type; ``not_judged``: budget ran out),
``pair_scores`` (the Scorer's verdicts). A pair's verdict does not depend on
the other partners, so the run at the largest K gives every smaller K. A
resumed run may log a table or pair again: the last line counts. With
``pair_workers`` > 1 pairs are judged concurrently and every log is still
written in rank order.
"""

import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor, wait
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import polars as pl

from conf import OrQAConfig

from ..agent.agent import PairTaskSelectionAgent
from ..embedding_discovery.verification import (
    check_join_correlation,
    passes_schema_gate,
    schema_frame,
    verify_pair_schema,
)
from ..graph import matches_graph
from ..utils import (
    dataset_id_to_resource_id,
    load_dataset_info,
    load_normalized_datasets_metadata,
    pl_read_dataset,
)
from ..utils.frontier import Frontier
from ..utils.memory_guard import cgroup_limit_bytes, check_load
from ..utils.pipeline_logger import PipelineLogger
from .nominators import BlendNominator, SemanticNominator
from .tables import eligible_tables, fixed_query_tables, get_seed_datasets, queue_entry, raw_load_estimates, table_sizes

PRINT_PAD = 120
GB = 1 << 30


def save_list_to_jsonlines(path: Path, objects: list):
    with open(path, "a") as file:
        file.writelines([json.dumps(o) + "\n" for o in objects])


TASK_TYPES = ("U", "J", "JC")


def count_tasks(tasks: dict) -> dict:
    """The selector's proposals per task type, before any check."""
    return {
        "U": len(tasks.get("union_tasks") or []),
        "J": len(tasks.get("join_tasks") or []),
        "JC": len(tasks.get("join_correlation_tasks") or []),
    }


def nomination_line(dataset_id: str, nominator, nomination, cd, memory_excluded: Optional[int] = None) -> dict:
    """The nominations log's line for one query table: every partner with the
    nominator's score and rank (in the list cut at K exactly when rank <= K),
    and the nominator's details (BLEND: each seed column's hits)."""
    line = {
        "dataset": dataset_id,
        "method": nominator.name,
        "score_key": nominator.score_key,
        "top_k_neighbors": cd.top_k_neighbors,
        "top_k_results_per_task": cd.top_k_results_per_task,
        "searches": nomination.searches,
        "partners": [
            {"table": table_id, "score": score, "rank": nomination.ranks.get(table_id)}
            for table_id, score in nomination.partners
        ],
    }
    if nomination.details:
        line["details"] = nomination.details
    if memory_excluded is not None:
        line["memory_excluded"] = memory_excluded
    return line


def save_time_statistics(records: list, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        with open(path, "a", encoding="utf-8") as file:
            pl.DataFrame(records).write_csv(file, include_header=False, float_precision=3)
    else:
        pl.DataFrame(records).write_csv(path, float_precision=3)


def _read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def is_resumable(cfg: OrQAConfig) -> bool:
    """Whether the run has outputs to resume from."""
    cd = cfg.candidates_discovery
    return any(p.exists() and p.stat().st_size > 0 for p in (cd.tasks_results_path, cd.proposed_tasks_path))


def load_recovery_state(
    cfg: OrQAConfig,
) -> tuple[matches_graph.DatasetMatchesGraph, set, Frontier, set, int, int]:
    """Pipeline state from the run's own outputs: the graph (edges carry their
    metrics), the visited resource ids, the queue, the pairs already judged,
    tokens spent and tables done.

    A table counts as done once it has a candidate or a logged LLM call (a
    selector call on one of its pairs, or its seed proposal). A pair counts as
    judged once it has a candidate or a selector call; pairs the schema gate
    rejected are not logged and are gated again. The queue holds the partners
    not yet visited in the order they were first found (file order), as the
    uninterrupted run would have them.
    """
    cd = cfg.candidates_discovery
    all_candidates = _read_jsonl(cd.tasks_results_path)
    calls = _read_jsonl(cd.proposed_tasks_path)

    done = {c["Q"] for c in all_candidates} | {call["dataset"] for call in calls if call.get("dataset")}
    tokens_spent = sum((call.get("token_usage") or {}).get("total_tokens", 0) for call in calls)
    seen_pairs = {frozenset((c["Q"], c["R"])) for c in all_candidates}
    seen_pairs |= {frozenset(call["pair"]) for call in calls if len(call.get("pair") or ()) == 2}

    G = matches_graph.DatasetMatchesGraph()
    if all_candidates:
        print("Rebuilding graph from task results...")
        G.add_precomputed(all_candidates)
        G.save(cd.matches_graph_path)
        print(f"Graph rebuilt: {len(done)} tables done, {len(all_candidates)} edges.")

    queue = Frontier(
        queue_entry(r_id, cfg.datasets_path / f"{r_id}.{cfg.datasets_format}")
        for r_id in dict.fromkeys(c["R"] for c in all_candidates)
        if r_id not in done
    )
    visited = {dataset_id_to_resource_id(d) for d in done}
    return G, visited, queue, seen_pairs, tokens_spent, len(done)


def _materialize_candidates(
    q_id: str,
    r_id: str,
    tasks: dict,
    evidence: dict,
    nomination_metrics: dict,
    Q_df: pl.DataFrame,
    R_df: pl.DataFrame,
    cd_cfg,
    log: "PipelineLogger | None" = None,
    settings=None,
    dropped: Optional[list] = None,
    extra_metrics: Optional[dict] = None,
) -> list[dict]:
    """Turn the pair selector's tasks into verified candidate dicts.
    Join-correlations are always executed; joins with ``execute_joins``,
    unions with ``check_unions`` (else kept as selected). A dropped claim is
    appended to ``dropped`` with its reason."""
    from .evidence import check_join, check_join_correlation_tokens, check_union

    log = log or PipelineLogger()
    base_metrics = {
        "sm_macro_avg": evidence["sm_macro_avg"],
        "sm_micro_avg": evidence["sm_micro_avg"],
        "sm_n_matches": evidence["sm_n_matches"],
        "sm_time": evidence["sm_time"],
        **nomination_metrics,
        **(extra_metrics or {}),
    }
    matches = evidence["matches"]
    candidates = []

    for task in tasks.get("union_tasks", []):
        metrics = dict(base_metrics)
        if cd_cfg.check_unions:
            keep, reason, checked = check_union(
                Q_df, R_df, task["q_columns"], task["r_columns"], settings,
                cd_cfg.union_min_coverage, cd_cfg.union_copy_share,
            )
            if not keep:
                dropped.append({"task": "U", "reason": reason, "q_columns": task["q_columns"],
                                "r_columns": task["r_columns"], **checked})
                continue
            metrics.update(checked)
        candidates.append(
            {
                "Q": q_id,
                "R": r_id,
                "task": "U",
                "q_columns": task["q_columns"],
                "r_columns": task["r_columns"],
                # q_columns[i] pairs with r_columns[i]: the selector aligned them
                "aligned_columns": True,
                "matches": matches,
                "metrics": metrics,
            }
        )

    for task in tasks.get("join_tasks", []):
        metrics = dict(base_metrics)
        if cd_cfg.execute_joins:
            keep, reason, checked = check_join(
                Q_df, R_df, task["q_columns"], task["r_columns"], settings,
                cd_cfg.min_joined_rows_for_correlation, cd_cfg.max_join_fanout,
            )
            if not keep:
                dropped.append({"task": "J", "reason": reason, "q_columns": task["q_columns"],
                                "r_columns": task["r_columns"], **checked})
                continue
            metrics.update(checked)
        candidates.append(
            {
                "Q": q_id,
                "R": r_id,
                "task": "J",
                "q_columns": task["q_columns"],
                "r_columns": task["r_columns"],
                "matches": matches,
                "metrics": metrics,
            }
        )

    for task in tasks.get("join_correlation_tasks", []):
        checked = {}
        if cd_cfg.max_join_fanout is not None:
            correlation, reason, checked = check_join_correlation_tokens(
                Q_df, R_df, task["q_key"], task["r_key"], task["q_target"], task["r_target"], settings,
                threshold=cd_cfg.correlation_threshold,
                method=cd_cfg.correlation_method,
                min_rows=cd_cfg.min_joined_rows_for_correlation,
                max_correlation=cd_cfg.max_correlation,
                max_fanout=cd_cfg.max_join_fanout,
            )
            if correlation is None:
                dropped.append({"task": "JC", "reason": reason, **{k: task[k] for k in
                                ("q_key", "r_key", "q_target", "r_target")}, **checked})
        else:
            correlation = check_join_correlation(
                Q_df,
                R_df,
                task["q_key"],
                task["r_key"],
                task["q_target"],
                task["r_target"],
                threshold=cd_cfg.correlation_threshold,
                method=cd_cfg.correlation_method,
                min_joined_rows=cd_cfg.min_joined_rows_for_correlation,
                max_correlation=cd_cfg.max_correlation,
            )
        if correlation is None:
            log.jc_dropped(q_id, r_id, task["q_target"], task["r_target"])
            continue
        candidates.append(
            {
                "Q": q_id,
                "R": r_id,
                "task": "JC",
                "q_key": task["q_key"],
                "q_target": task["q_target"],
                "r_key": task["r_key"],
                "r_target": task["r_target"],
                "matches": matches,
                "metrics": {
                    **base_metrics,
                    "correlation": round(correlation, 3),
                    "correlation_method": cd_cfg.correlation_method,
                    **checked,
                },
            }
        )

    return candidates


def make_nominator(cfg: OrQAConfig, metadata: dict):
    method = cfg.candidates_discovery.method
    if method == "semantic":
        return SemanticNominator(cfg)
    if method == "blend":
        return BlendNominator(cfg, set(eligible_tables(cfg)), metadata)
    raise ValueError(f"Unknown discovery method: {method!r}")


def candidates_discovery(cfg: OrQAConfig):
    cd = cfg.candidates_discovery
    cd.seeds_datasets_path.parent.mkdir(parents=True, exist_ok=True)
    cfg.write_statistics_path.mkdir(parents=True, exist_ok=True)
    # generate-query-candidates reads it even when no pair produced a candidate.
    cd.tasks_results_path.touch()

    metadata = load_normalized_datasets_metadata(cfg.normalized_metadata_filepath)
    nominator = make_nominator(cfg, metadata)
    try:
        run(cfg, nominator, metadata)
    finally:
        nominator.close()


class MemoryBudget:
    """Bytes of partner tables loaded at once (pair workers): a partner waits
    until its estimated load fits; one larger than the whole budget runs
    alone."""

    def __init__(self, capacity: Optional[int]):
        self.capacity = capacity
        self.used = 0
        self._cond = threading.Condition()

    def acquire(self, n: int) -> int:
        if self.capacity is None:
            return 0
        n = max(0, min(n, self.capacity))
        with self._cond:
            while self.used and self.used + n > self.capacity:
                self._cond.wait()
            self.used += n
        return n

    def release(self, n: int) -> None:
        if self.capacity is None:
            return
        with self._cond:
            self.used -= n
            self._cond.notify_all()


@dataclass
class PairResult:
    stage: str
    extra: dict = field(default_factory=dict)
    candidates: list = field(default_factory=list)
    selection: Optional[dict] = None
    tokens: int = 0
    score: Optional[dict] = None
    enqueue: Optional[tuple] = None


def run(cfg: OrQAConfig, nominator, metadata: dict):
    cd = cfg.candidates_discovery
    stats_suffix = "_semantic" if cd.method == "semantic" else ""
    fixed = cd.query_tables is not None

    # ── Seeds and agent ──────────────────────────────────────────────────
    if fixed:
        seed_datasets = fixed_query_tables(cfg)
        processed_queries: list[str] = []
    else:
        seed_datasets = get_seed_datasets(cfg, allowed_ids=nominator.table_ids())
        with open(cd.seeds_datasets_path, "w") as file:
            json.dump([d[0] for d in seed_datasets], file)

    print("Loading LLM-agent")
    agent = PairTaskSelectionAgent(cfg.llm_config_path / "litellm.yaml")
    agents = threading.local()

    def thread_agent() -> PairTaskSelectionAgent:
        if cd.pair_workers <= 1:
            return agent
        mine = getattr(agents, "agent", None)
        if mine is None:
            mine = agents.agent = PairTaskSelectionAgent(cfg.llm_config_path / "litellm.yaml")
        return mine

    scorer = None
    if cd.scorer:
        from .scorer import PaperScorer

        scorer = PaperScorer(cfg)

    settings = None
    if cd.evidence_filter or cd.value_evidence_pairs or cd.execute_joins or cd.check_unions or cd.max_join_fanout is not None:
        from ..blend_index import CleanSettings

        settings = CleanSettings.from_config(cfg)
        from . import evidence

        # Spills go next to the BLEND index (on the data disk), never to the cwd.
        temp = (Path(cfg.blend_opts.duckdb_temp_directory) if cfg.blend_opts.duckdb_temp_directory
                else cfg.indexing.index_folder_path / "duckdb_tmp" / "evidence")
        temp.mkdir(parents=True, exist_ok=True)
        evidence.configure(str(temp))

    estimates: dict[str, int] = {}
    # Size rule: tables over max_table_load_gb, or unreadable, are neither
    # query tables nor partners. They are skipped in place (the seeded order
    # of the others does not move) and do not count toward query_tables.
    excluded: dict[str, str] = {}
    max_pair_bytes = None
    if cd.max_pair_load_gb is not None:
        max_pair_bytes = int(cd.max_pair_load_gb * GB)
        # Under a cap (scripts/run_guarded.py), a pair may hold a third of it:
        # pair_workers judge pairs concurrently next to the query table.
        cap = cgroup_limit_bytes()
        if cap is not None and cap // 3 < max_pair_bytes:
            max_pair_bytes = cap // 3
            print(f"Pair memory rule: {max_pair_bytes / GB:.1f} GB per pair (a third of the run's "
                  f"{cap / GB:.0f} GB cap, under max_pair_load_gb={cd.max_pair_load_gb}).")
    sizes = table_sizes(cfg)
    if max_pair_bytes is not None or sizes.max_bytes is not None:
        raw = raw_load_estimates(cfg, set(eligible_tables(cfg, verbose=False)) | set(nominator.table_ids()))
        estimates = {t: (e or 0) for t, e in raw.items()}
        excluded = {t: line for t, e in raw.items() if (line := sizes.describe(t, e)) is not None}
        if excluded:
            print(f"Size rule: {len(excluded)} table(s) left out of discovery "
                  f"(max_table_load_gb={cfg.max_table_load_gb}).")

    tokens_budget = cd.tokens_budget
    n_datasets_limit = cd.query_tables if fixed else cd.max_datasets_to_process

    # ── State initialisation (fresh or resumed) ──────────────────────────
    G = matches_graph.DatasetMatchesGraph()
    visited: set[str] = set()
    q = Frontier()
    seen_pairs: set[frozenset] = set()

    if is_resumable(cfg):
        print("Resuming from intermediate state...")
        G, visited, q, seen_pairs, tokens_spent, datasets_done = load_recovery_state(cfg)
        if tokens_budget is not None:
            tokens_budget -= tokens_spent
        n_datasets_limit -= datasets_done
        if fixed:
            q = Frontier()
            if cd.seeds_datasets_path.exists():
                processed_queries = json.loads(cd.seeds_datasets_path.read_text())
        print(
            f"  visited={len(visited)}, queued={len(q)}, "
            f"budget left={'no limit' if tokens_budget is None else tokens_budget}, datasets left={n_datasets_limit}"
        )

    # Per-dataset caches so a dataset serving many pairs is loaded once.
    info_cache: dict[str, tuple[dict, dict]] = {}
    info_lock = threading.Lock()

    def dataset_info(dataset_id: str, dataset_path: Path):
        with info_lock:
            if dataset_id in info_cache:
                return info_cache[dataset_id]
        info = load_dataset_info(
            dataset_path,
            cfg.polars_opts.read,
            cd.limit_to_n_columns,
            cd.sample_size,
            cfg.seed,
        )
        with info_lock:
            info_cache[dataset_id] = info
        return info

    def too_small_or_wide(info: dict) -> bool:
        return (
            info["num_rows"] < cd.min_dataset_height
            or info["num_columns"] == 0
            or info["num_columns_raw"] > cd.limit_to_n_columns
        )

    def out_of_budget() -> bool:
        return tokens_budget is not None and tokens_budget <= 0

    time_stat_records = []
    log = PipelineLogger()
    pool = ThreadPoolExecutor(max_workers=cd.pair_workers) if cd.pair_workers > 1 else None

    # ── Query tables ─────────────────────────────────────────────────────
    while seed_datasets or q:
        if seed_datasets:
            dataset_id, dataset_path, resource_name, resource_id = seed_datasets.pop()
        else:
            dataset_id, dataset_path, resource_name, resource_id = q.pop()

        if resource_id in visited:
            continue
        if out_of_budget() or n_datasets_limit <= 0:
            break

        if dataset_id in excluded:
            log.info(f"{excluded[dataset_id]}; skipping.")
            visited.add(resource_id)
            continue

        q_metadata = metadata.get(resource_id)
        if q_metadata is None:
            log.warning(f"Metadata not found for resource_id={resource_id}; skipping {dataset_id}.")
            visited.add(resource_id)
            continue

        try:
            q_info, q_typings = dataset_info(dataset_id, dataset_path)
        except Exception as exc:
            log.warning(f"Could not load dataset {dataset_id}: {exc}")
            visited.add(resource_id)
            continue

        if too_small_or_wide(q_info):
            log.info(f"Dataset {dataset_id} too small or too wide; skipping.")
            visited.add(resource_id)
            continue

        n_datasets_limit -= 1
        visited.add(resource_id)
        if fixed and dataset_id not in processed_queries:
            processed_queries.append(dataset_id)
        if fixed:
            with open(cd.seeds_datasets_path, "w") as file:
                json.dump(processed_queries, file)
        candidates: list[dict] = []
        pair_t = time.time()

        try:
            check_load(dataset_path)
            Q_df = pl_read_dataset(dataset_path, cfg.polars_opts.read)
        except Exception as exc:
            log.warning(f"Could not read dataset {dataset_id}: {exc}")
            continue

        # ── 1. Nomination: the only method-specific step ──────────────────
        memory_excluded = None
        if max_pair_bytes is not None or excluded:
            room = None if max_pair_bytes is None else max_pair_bytes - estimates.get(dataset_id, 0)
            pool_ids = nominator.table_ids()
            allowed = {
                t for t in pool_ids
                if t not in excluded and (room is None or estimates.get(t, 0) <= room)
            }
            memory_excluded = len(pool_ids) - len(allowed)
            nomination = nominator.nominate(dataset_id, dataset_path, Q_df, cd.top_k_neighbors, allowed=allowed)
        else:
            nomination = nominator.nominate(dataset_id, dataset_path, Q_df, cd.top_k_neighbors)
        if nomination.record:
            save_list_to_jsonlines(cd.proposed_tasks_path, [nomination.record])
        if nomination.token_usage and tokens_budget is not None:
            tokens_budget -= nomination.token_usage.get("total_tokens", 0)
        neighbors = nomination.partners
        if cd.nominations_path:
            save_list_to_jsonlines(
                cd.nominations_path, [nomination_line(dataset_id, nominator, nomination, cd, memory_excluded)]
            )
        log.discovery_dataset_start(dataset_id, len(neighbors))
        Q_valentine = schema_frame(Q_df, cd.limit_to_n_columns)

        q_tokens = None
        if cd.evidence_filter or cd.value_evidence_pairs:
            from .evidence import table_tokens

            q_tokens = table_tokens(Q_df, settings)

        budget = MemoryBudget(
            None if max_pair_bytes is None or pool is None else max(0, max_pair_bytes - estimates.get(dataset_id, 0))
        )

        def judge(r_id: str, score: float) -> PairResult:
            """Everything about one pair after nomination (runs in a worker
            when pair_workers > 1)."""
            r_path = cfg.datasets_path / f"{r_id}.{cfg.datasets_format}"
            r_metadata = metadata.get(dataset_id_to_resource_id(r_id))
            if r_metadata is None:
                return PairResult("no_metadata")

            try:
                r_info, r_typings = dataset_info(r_id, r_path)
            except Exception as exc:
                log.warning(f"Could not load neighbor {r_id}: {exc}")
                return PairResult("unreadable")
            if too_small_or_wide(r_info):
                return PairResult("too_small_or_wide")

            held = budget.acquire(estimates.get(r_id, 0))
            try:
                return judge_loaded(r_id, score, r_path, r_metadata, r_info, r_typings)
            finally:
                budget.release(held)

        def judge_loaded(r_id, score, r_path, r_metadata, r_info, r_typings) -> PairResult:
            # ── 2. Schema matching, evidence, gate (before any LLM tokens) ─
            try:
                check_load(r_path)
                R_df = pl_read_dataset(r_path, cfg.polars_opts.read)
                evidence = verify_pair_schema(
                    Q_valentine,
                    schema_frame(R_df, cd.limit_to_n_columns),
                    cd.sm_matcher,
                    cd.sm_matcher_kwargs,
                )
            except Exception as exc:
                log.warning(f"Schema matching failed for ({dataset_id}, {r_id}): {exc}")
                return PairResult("schema_error")

            result = PairResult("selected")
            if scorer is not None:
                try:
                    result.score = scorer.score(q_metadata, dataset_id, Q_df, r_metadata, r_id, R_df)
                except Exception as exc:  # noqa: BLE001 — a failed Scorer never stops the selector
                    log.warning(f"Scorer failed for ({dataset_id}, {r_id}): {exc}")
                    result.score = {"final": None, "kept": False, "error": f"{type(exc).__name__}: {exc}"[:300]}
                result.tokens += result.score.get("tokens") or 0

            gate = {
                "macro": round(evidence["sm_macro_avg"], 4),
                "micro": round(evidence["sm_micro_avg"], 4),
                "n_matches": evidence["sm_n_matches"],
            }
            names_pass = passes_schema_gate(evidence, cd.sm_macro_avg_threshold, cd.sm_micro_avg_threshold)
            pairs, r_tokens = None, None
            if q_tokens is not None:
                from .evidence import shared_pairs, table_tokens

                r_tokens = table_tokens(R_df, settings)
                pairs = shared_pairs(q_tokens, r_tokens)
            extra_metrics = {}
            if cd.evidence_filter:
                route = "both" if (pairs and names_pass) else "values" if pairs else "names" if names_pass else None
                if route is None:
                    result.stage, result.extra = "no_evidence", {"gate": gate, "shared_pairs": 0}
                    return result
                gate["route"] = route
                extra_metrics["evidence_route"] = route
            elif not names_pass:
                log.pair_rejected(
                    dataset_id, r_id, score,
                    evidence["sm_macro_avg"], evidence["sm_micro_avg"],
                    score_label=nominator.score_key,
                )
                result.stage, result.extra = "gate_rejected", {"gate": gate}
                return result
            if pairs is not None:
                gate["shared_pairs"] = len(pairs)
                gate["best_shared"] = pairs[0]["shared"] if pairs else 0

            # ── 3. Pair selector ──────────────────────────────────────────
            value_block = None
            if cd.value_evidence_pairs:
                from .evidence import render_value_evidence

                value_block = render_value_evidence(pairs, q_tokens, r_tokens, cd.value_evidence_pairs)
            selection = thread_agent().select_tasks(
                q_info,
                q_typings,
                q_metadata,
                r_info,
                r_typings,
                r_metadata,
                evidence["matches"],
                **({"value_evidence": value_block} if value_block is not None else {}),
            )
            if not selection or not selection.get("tasks"):
                tokens = ((selection or {}).get("token_usage") or {}).get("total_tokens")
                result.stage, result.extra = "selector_failed", {"gate": gate, "tokens": tokens}
                return result

            result.tokens += selection["token_usage"]["total_tokens"]
            result.selection = {"dataset": dataset_id, **selection}

            # ── 4. Checks, 5. candidates ──────────────────────────────────
            dropped: list = []
            pair_candidates = _materialize_candidates(
                dataset_id,
                r_id,
                selection["tasks"],
                evidence,
                {nominator.score_key: round(score, 6)},
                Q_df,
                R_df,
                cd,
                log,
                settings=settings,
                dropped=dropped,
                extra_metrics=extra_metrics,
            )
            result.candidates = pair_candidates
            for c in pair_candidates:
                log.pair_verified(
                    c["Q"], c["R"], c["task"], score,
                    evidence["sm_macro_avg"], evidence["sm_micro_avg"],
                    score_label=nominator.score_key,
                )
            proposed = count_tasks(selection["tasks"])
            result.stage = "selected" if any(proposed.values()) else "selector_rejected"
            result.extra = {
                "gate": gate,
                "tokens": selection["token_usage"]["total_tokens"],
                "proposed": proposed,
                "stored": {t: sum(c["task"] == t for c in pair_candidates) for t in TASK_TYPES},
            }
            if dropped:
                result.extra["dropped"] = dropped
            if pair_candidates:
                result.enqueue = queue_entry(r_id, r_path)
            return result

        # Where each nominated pair ended (pair_outcomes log). Every log of a
        # query table (selector calls included) is written when the table is
        # finished: a run stopped mid-table leaves none of it, and resuming
        # judges that table again from the start.
        outcomes: list[dict] = []
        scores: list[dict] = []
        selections: list[dict] = []

        def outcome(r_id: str, stage: str, **extra) -> None:
            outcomes.append({"Q": dataset_id, "R": r_id, "rank": nomination.ranks.get(r_id), "stage": stage, **extra})

        # Which pairs this table judges: in rank order, each unordered pair
        # once (a pair joins seen_pairs when its result is taken, below).
        plan: list[tuple[str, float, bool]] = []
        for r_id, score in neighbors:
            pair = frozenset((dataset_id, r_id))
            if len(pair) < 2:
                continue
            plan.append((r_id, score, pair not in seen_pairs))

        futures = {}
        if pool is not None:
            for r_id, score, new in plan:
                if new:
                    futures[r_id] = pool.submit(judge, r_id, score)

        for i, (r_id, score, new) in enumerate(plan):
            if not new:
                # judged from the other table: its verdict is that pair's outcome
                outcome(r_id, "seen")
                continue
            seen_pairs.add(frozenset((dataset_id, r_id)))
            result = futures[r_id].result() if pool is not None else judge(r_id, score)
            if result.score is not None:
                scores.append({"Q": dataset_id, "R": r_id, "rank": nomination.ranks.get(r_id), **result.score})
            if result.selection is not None:
                selections.append(result.selection)
            if tokens_budget is not None:
                tokens_budget -= result.tokens
            outcome(r_id, result.stage, **result.extra)
            candidates.extend(result.candidates)
            if result.enqueue is not None and not fixed:
                q.add(result.enqueue)

            if out_of_budget():
                log.warning("Token budget exhausted.")
                for r_rest, _, _ in plan[i + 1:]:
                    outcome(r_rest, "seen" if frozenset((dataset_id, r_rest)) in seen_pairs else "not_judged")
                for future in futures.values():
                    future.cancel()
                # Workers still running read this table's variables: let them end.
                wait([f for f in futures.values() if not f.cancelled()])
                break

        if selections:
            save_list_to_jsonlines(cd.proposed_tasks_path, selections)
        if cd.pair_outcomes_path and outcomes:
            save_list_to_jsonlines(cd.pair_outcomes_path, outcomes)
        if cd.pair_scores_path and scores:
            save_list_to_jsonlines(cd.pair_scores_path, scores)
        pair_t = time.time() - pair_t
        log.discovery_budget(tokens_budget, n_datasets_limit)

        if not candidates:
            continue

        graph_t = time.time()
        G.add_precomputed(candidates)
        G.save(cd.matches_graph_path)
        graph_t = time.time() - graph_t

        save_list_to_jsonlines(cd.tasks_results_path, candidates)

        time_stat_records.append(
            {
                "Q": dataset_id,
                "pair_processing_time": pair_t,
                "graph_increment_time": graph_t,
            }
        )
        save_time_statistics(
            time_stat_records,
            cfg.write_statistics_path / f"generation_time_stats{stats_suffix}.csv",
        )
        time_stat_records = []

    if pool is not None:
        pool.shutdown(wait=True)
    if scorer is not None:
        scorer.close()
    G.save(cd.matches_graph_path)
    print("\n" + " CANDIDATES DISCOVERY COMPLETED ".center(PRINT_PAD, "="))
