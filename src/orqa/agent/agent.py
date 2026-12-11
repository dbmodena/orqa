from __future__ import annotations

from pathlib import Path
from typing import Any, Optional, Union
from .. import utils
from ..utils import memory_guard
import json
import uuid
import logging
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
import pandas as pd
from ..queries.query_execution import QueryExecutor
from .validators.QueryValidator import QueryValidator, run_in_sandbox
from orqa.agent.codegen.generator import GenerationCoordinator
from orqa.agent.planning.alignment import alignment_warning
from orqa.agent.planning.grain import grain_facts
from orqa.retrieval.anchors import suggest_retrievable_keywords
from orqa.retrieval.gate import (
    RetrievalContract,
    build_contract,
)
from orqa.agent.task_proposer import PairTaskSelectorLLMClient, TaskProposerLLMClient
from orqa.agent.judges import LLMStatementJudge
from orqa.agent.judges import JudgePanel
from orqa.agent.planning.planner import (
    QueryPlanner,
    _question_copies_column_header,
    _question_leaks_implementation,
)
from orqa.agent.question import QuestionGeneratorAgent
from orqa.agent.question import (
    MAX_QUESTION_CORRECTIONS,
    MAX_QUESTION_REPLANS,
    QuestionStage,
    QuestionStageResult,
    QuestionStageSession,
    tiers_for,
    build_question_tables_context,
)
from orqa.agent.codegen.generator import LLMClientStatementGenerator
from orqa.agent.codegen.validator import LLMStatementValidator
from ..utils.table_analyzer import (
    TableAnalyzer,
    portal_metadata,
    prompt_metadata,
    render_table_facts,
    table_identities,
)
from ..utils.pipeline_logger import PipelineLogger
from ..utils.generation_trace import trace_event
from .prompting import (
    CandidatesDiscoveryPrompt,
    ColumnStatistics,
    DatasetDescription,
    LightDatasetDescription,
    PairTaskSelectionPrompt,
    JudgementResponseGenerationPrompt,
    PandasStatementGenerationPrompt,
    PlanJudgementPrompt,
    QuestionJudgePrompt,
    SingleTableJudgementResponseGenerationPrompt,
    SingleTablePandasPrompt,
    SingleTableSQLPrompt,
    SQLStatementGenerationPrompt,
)
from .prompting.prompts import render_column_statistics
from .prompting.profile_input import select_parquet_columns
from .prompting.statistics import matches_frame, stats_from_file
from .prompting.models import (
    ExecutionTrace,
    JudgeTrace,
    PandasQueryPlan,
    PlanningTrace,
    SkillTrace,
    SQLQueryPlan,
    TableTrace,
    TraceableQuery,
    TraceableQuerySet,
    UsageTrace,
    ValidationTrace,
)
import copy
import re


logger = logging.getLogger(__name__)

QueryPlan = Union[SQLQueryPlan, PandasQueryPlan]

# The two run modes the statement-generation orchestrator supports.
MULTI = "multi"
SINGLE = "single"

# Default bound on the number of concurrent judging calls (Requirement 15.1).
# Kept small so the LLM backend is not overwhelmed while still removing the
# serial one-at-a-time bottleneck. Configurable per JudgementResponseAgent.
JUDGE_CONCURRENCY = 6

# How many correction retries a rejected artifact gets before it is given up
# on: a query rejected by the code panel stays actionable (fed back to the
# validator's correction path with the judge's feedback) until it has been
# rejected more than this many times (the validator-judge loop runs
# 1 + MAX_QUERY_CORRECTIONS iterations so every retry can actually happen);
# a plan rejected by the plan panel is revised (QueryPlanner.revise_plan) and
# re-judged up to MAX_PLAN_CORRECTIONS times. 5 (was 3), validity over
# tokens: in experiments/structured_stability (2026-11-03) one code approval
# came on the 5th judge round and plan approvals needed up to 3 revisions
# with structural re-requests inside them; the former bound lost those.
MAX_QUERY_CORRECTIONS = 5
MAX_PLAN_CORRECTIONS = 5

# Output budget for every judge call (code panel, plan panel, single-judge
# fallback). Must leave headroom for REASONING models (gemini-2.5-flash,
# gpt-oss): their hidden thinking tokens count against max_tokens, and a judge
# that exhausts the cap while still thinking returns an empty or cut verdict
# with finish_reason "stop" (OCI) — the former 4096 was hit three times on a
# 6-table payload (completion tokens ran 1.5k–3.9k there). 32000 is the
# explicit budget every structured call now carries; JudgePanel escalates it
# further when a verdict is still cut (see LLMClientStructured).
JUDGE_MAX_TOKENS = 32000

# Keys on an executed-result record that are INTERNAL bookkeeping and must not
# reach the code judge's payload. `_original_query` is a full deep copy of the
# query (see _execute_queries) that the validator-to-judge loop reads to map
# verdicts back to their source — indispensable on the record, but rendering it
# into the payload sent the judge the same question/code/tables a second time.
# `client_id` is an opaque internal key the judge has no instruction to read.
_JUDGE_PAYLOAD_EXCLUDED = ("_original_query", "client_id", "alternative_results", "result_ties", "sort_keys")

# Minimum rows a prepared table must have for a statement-generation run to
# proceed. A table that comes out of ``prepare_dataset`` with (nearly) no rows
# cannot ground question generation, and every query validated against it
# fails spuriously ("Empty result", "x_train is empty", ...) — fail the
# entry fast and explicitly instead. Not tied to the candidates_discovery
# ``min_dataset_height`` (30 since 2026-11-20, the OrQA paper's minimum):
# this floor applies to every prepared table, discovered or not.
MIN_PREPARED_ROWS = 10


class CandidatesDiscoveryAgent:
    """Task proposer: proposes union/join/JC tasks for a SINGLE dataset,
    blind to partner tables. Used only to seed BLEND searches when
    ``blend.seed_with_proposer`` is true (off by default: the paper's
    every-informative-column seeding needs no LLM); the pair selector decides
    the tasks in every case."""

    def __init__(self, config_path: Path):
        self.config_path = config_path
        self.prompt = CandidatesDiscoveryPrompt()
        self._client = TaskProposerLLMClient(self.config_path)

    def propose_tasks(
        self,
        dataset_path: Path,
        dataset_format: str,
        metadata: dict,
        polars_opts: dict,
        min_dataset_height: int = 10,
        limit_to_n_columns: int = 20,
        sample_size: int = 5,
        seed: int = 0,
    ) -> dict | None:
        try:
            dataset_info, column_typings = utils.load_dataset_info(
                dataset_path,
                polars_opts,
                limit_to_n_columns,
                sample_size,
                seed,
            )

            # Skip tables that are unusable as a whole: too short, no
            # columns, or WIDER than limit_to_n_columns. A wide table is
            # dropped outright (not vertically sliced) so the agent only
            # ever works with integral tables — mirrors the up-front filter
            # the semantic pipeline applies in build_embedding_texts.
            if (
                dataset_info["num_rows"] < min_dataset_height
                or dataset_info["num_columns"] == 0
                or dataset_info["num_columns_raw"] > limit_to_n_columns
            ):
                return

            prompt_str = self.prompt.update(
                dataset_info["dataset_name"],
                dataset_info["num_rows"],
                dataset_info["num_columns"],
                prompt_metadata(metadata or {}),
                dataset_info["columns_details"],
                dataset_info["sample_data"],
            )

            result, tokens = self._client.complete(
                prompt_str,
                schema=dataset_info["columns"],
                column_typings=column_typings,
            )

            return {
                "dataset": dataset_info["dataset_name"],
                "tasks": result,
                "token_usage": tokens,
            }
        except FileNotFoundError as e:
            logger.error("Dataset not found: %s", e)
        except Exception as e:
            logger.error("Analysis failed: %s", e)
            raise e


class PairTaskSelectionAgent:
    """Selects discovery operations (union/join/join-correlation) for one
    concrete (Q, R) candidate pair, given both schemas and the schema-matching
    evidence gathered by the discovery pipeline."""

    def __init__(self, config_path: Path):
        self.config_path = config_path
        self.prompt = PairTaskSelectionPrompt()
        self._client = PairTaskSelectorLLMClient(self.config_path)

    @staticmethod
    def _describe(dataset_info: dict, metadata: dict) -> str:
        return DatasetDescription().update(
            dataset_info["dataset_name"],
            dataset_info["num_rows"],
            dataset_info["num_columns"],
            prompt_metadata(metadata or {}),
            dataset_info["columns_details"],
            dataset_info["sample_data"],
        )

    def select_tasks(
        self,
        q_info: dict,
        q_column_typings: dict,
        q_metadata: dict,
        r_info: dict,
        r_column_typings: dict,
        r_metadata: dict,
        valentine_matches: list,
        top_n_matches: int = 15,
        value_evidence: str = "",
    ) -> dict | None:
        try:
            prompt_str = self.prompt.update(
                self._describe(q_info, q_metadata),
                self._describe(r_info, r_metadata),
                valentine_matches[:top_n_matches],
                value_evidence,
            )

            result, tokens = self._client.complete(
                prompt_str,
                q_schema=q_info["columns"],
                r_schema=r_info["columns"],
                q_column_typings=q_column_typings,
                r_column_typings=r_column_typings,
            )

            return {
                "pair": [q_info["dataset_name"], r_info["dataset_name"]],
                "tasks": result,
                "token_usage": tokens,
            }
        except Exception as e:
            logger.error("Pair task selection failed: %s", e)
            raise e


class TableAnalysisAgent:
    """Standalone pre-generation table analysis stage.

    Runs BEFORE ``create_statements``: takes every table involved in the
    upcoming generation run (all cross-table candidate datasets plus the
    deterministically sampled single tables), analyses them in batches with
    :class:`TableAnalyzer`, and persists description + keywords in the shared
    analysis cache (``table id -> model -> {description, keywords}``).

    The generation pipeline's own analyzer then serves every table straight
    from that cache, so table-description generation is fully decoupled from
    ``StatementOrchestrator``: no description/keyword LLM call happens inside the
    generation loop (the in-loop analyzer only remains as a read-through
    fallback for a table this stage somehow missed).

    Tables already cached for the configured model are skipped WITHOUT even
    loading their CSV, so re-runs and sibling workflows over the same portal
    cost nothing.
    """

    def __init__(
        self,
        config_path: Path,
        cache_path: Path,
        languages: list | None = None,
        bad_tokens: list | None = None,
        max_cols: int = 10,
        sample_size: int = 5,
        max_rows: int | None = None,
        batch_size: int = 8,
        seed: int = 0,
        analyzer: TableAnalyzer | None = None,
    ):
        self._analyzer = analyzer or TableAnalyzer(
            config_path, cache_path=cache_path, seed=seed
        )
        self.languages = languages if languages is not None else ["English"]
        self.bad_tokens = bad_tokens or []
        self.max_cols = max_cols
        self.sample_size = sample_size
        self.max_rows = max_rows
        # Tables sent per batched analysis call — bounds the prompt size the
        # same way the generation pipeline's own per-run batches did.
        self.batch_size = max(1, int(batch_size))
        self.seed = seed
        self._log = PipelineLogger()

    def analyze_tables(
        self,
        dataset_paths: list,
        datasets_metadata: dict | None = None,
        involved_columns_by_dataset: dict[str, list] | None = None,
    ) -> dict:
        """Analyse (and cache) every distinct table in ``dataset_paths``.

        Args:
            dataset_paths: Paths of every table involved in the upcoming run;
                duplicates are fine (deduplicated by dataset name here).
            datasets_metadata: Mapping of dataset name -> normalized metadata,
                injected into the analysis prompt when available.
            involved_columns_by_dataset: Mapping of dataset name -> the
                join/union/correlation columns that table contributes to any
                candidate in this run (union across candidates). Forced into
                the analysis column budget (see ``utils.select_columns``)
                exactly as per-candidate generation does, so the description/
                keywords are built from the same columns the planner will
                actually work on — not just the first ``max_cols`` in file
                order.

        Returns:
            A summary dict: ``{"total", "cached", "analyzed", "failed"}``.
        """
        datasets_metadata = datasets_metadata or {}
        involved_columns_by_dataset = involved_columns_by_dataset or {}

        # Dedupe by dataset name (the cache's table id), preserving order.
        unique: dict[str, Path] = {}
        for p in dataset_paths:
            path = Path(p)
            unique.setdefault(path.stem, path)

        summary = {"total": len(unique), "cached": 0, "analyzed": 0, "failed": 0}

        # Partition first so cached tables never pay a CSV load.
        pending: list[tuple[str, Path]] = []
        for name, path in unique.items():
            if self._analyzer.is_cached(name):
                summary["cached"] += 1
            else:
                pending.append((name, path))

        self._log.analysis_start(summary["total"], summary["cached"], len(pending))

        total_batches = -(-len(pending) // self.batch_size) if pending else 0
        for batch_idx, start in enumerate(
            range(0, len(pending), self.batch_size), start=1
        ):
            chunk = pending[start : start + self.batch_size]
            self._log.analysis_batch(batch_idx, total_batches, [name for name, _ in chunk])
            dfs: list = []
            aliases: dict = {}
            metadata: list = []
            for name, path in chunk:
                try:
                    df, _info = utils.prepare_dataset(
                        path,
                        list(involved_columns_by_dataset.get(name, []) or []),
                        self.max_cols,
                        self.sample_size,
                        limit_to_n_rows=self.max_rows,
                        seed=self.seed,
                    )
                except Exception as exc:
                    self._log.table_analysis_failed(name, f"could not load: {exc}")
                    summary["failed"] += 1
                    continue
                aliases[f"Table_{len(dfs)}"] = name
                dfs.append(df)
                metadata.append(
                    datasets_metadata.get(utils.dataset_id_to_resource_id(name)) or {}
                )

            if not dfs:
                continue

            try:
                # analyze_batch writes each fresh (non-empty) analysis to the
                # cache itself; an analysis the model failed to produce comes
                # back as an empty default and is deliberately NOT cached, so
                # it stays retryable.
                analyses = self._analyzer.analyze_batch(
                    dfs, aliases, metadata, self.languages
                )
            except Exception as exc:
                self._log.error(
                    f"Batch analysis failed for {list(aliases.values())}: {exc}"
                )
                summary["failed"] += len(dfs)
                continue

            for entry in analyses:
                table_id = aliases.get(entry.get("alias"), entry.get("alias"))
                description = entry.get("table_description", "")
                keywords = entry.get("table_keywords", []) or []
                if description or keywords:
                    summary["analyzed"] += 1
                    self._log.table_analyzed(table_id, description, keywords)
                else:
                    summary["failed"] += 1
                    self._log.table_analysis_failed(
                        table_id, "model returned no description/keywords"
                    )

        self._log.analysis_summary(summary)
        return summary


def _execution_row_count(executed: Optional[dict]) -> Optional[int]:
    """Row count of an executed query's captured DataFrame.

    Returns ``None`` when unknown (no execution record, an error, or no
    captured frame) and an ``int`` otherwise — including ``0`` for a
    genuinely empty result. Module-level (not a method) so both
    ``JudgementResponseAgent.evaluate`` (the empty-result routing gate) and
    ``StatementOrchestrator`` (:meth:`_derive_execution_trace`'s final-trace
    classification, :meth:`_retry_empty_results`'s escalation gate) share
    the exact same definition of "empty": zero rows, never a falsy scalar
    (a `number` result of ``0`` or a `boolean` of ``False`` is still a
    1-row frame).
    """
    if not executed or executed.get("error"):
        return None
    df = executed.get("dataframe")
    if df is None:
        return None
    try:
        return int(len(df))
    except (TypeError, ValueError):
        return None


def _execute_head(executor: QueryExecutor, query: dict, kind: str, dataframes: dict, rows: int):
    """The first ``rows`` rows of a query's result: what the judge reads and
    the sandbox ships back (a small frame, not the whole result)."""
    frame = executor.execute_prepared(query, kind, dataframes)
    head = frame.head(rows)
    # The judge sees only these rows: keep how many the result really has.
    head.attrs["orqa_total_rows"] = int(len(frame))
    return head


def _execution_frames(aliases: dict, dfs: list, max_rows: Optional[int], executor: QueryExecutor) -> dict:
    """``{alias: frame}`` the generated code runs on: every row of each
    table, the columns the Phase-1 view showed.

    Without a row cap the Phase-1 frames ARE those tables (same read, same
    clean_columns, every row, the allow-listed columns) and are reused:
    reloading put a second copy of a 135M-row table next to the first and the
    run was OOM-killed (nyc uwyp-dntv, 2026-11-10). They also carry the load
    time the LakeGen time budget subtracts (df.attrs["orqa_load_seconds"]).
    Only a row-capped view sends execution back to the files.
    """
    if max_rows is None:
        return dict(zip(aliases, dfs))
    column_allow_list = {alias: list(view_df.columns) for alias, view_df in zip(aliases, dfs)}
    return {
        alias: df[[c for c in column_allow_list.get(alias, df.columns) if c in df.columns]]
        for alias, df in executor.load_tables(aliases).items()
    }


class JudgementResponseAgent:
    def __init__(
        self,
        config_path: Path,
        kind: str,
        executor,
        entry: dict,
        max_tokens: int = JUDGE_MAX_TOKENS,
        single_table: bool = False,
        judge_concurrency: int = JUDGE_CONCURRENCY,
        dataframes: dict | None = None,
        max_corrections: int = MAX_QUERY_CORRECTIONS,
        code_judge_count: Optional[int] = None,
    ):
        self.config_path = config_path
        self.single_table = single_table
        # Prompt factory (Requirement 15.3): each concurrent judging call builds
        # its OWN prompt instance rather than sharing one mutable prompt object,
        # so no mutable prompt/message state is shared across worker threads.
        self._prompt_factory = (
            SingleTableJudgementResponseGenerationPrompt
            if single_table
            else JudgementResponseGenerationPrompt
        )
        # Kept for backward compatibility with callers that read `self.prompt`.
        self.prompt = self._prompt_factory()
        self._client = LLMStatementJudge(config_path)
        # Majority-vote panel for code judging (judge_profiles.code in the
        # LLM yaml): N small models — different from the generation model, so
        # no judge grades its own family's output. Two independent layers
        # (see Judgment/JudgePanel._aggregate): plan_compliance_approval
        # (does the code correctly implement the plan) and
        # present_result_approval (is the executed result actually there and
        # meaningful) — each majority-aggregated on its own, so a query whose
        # code genuinely complies but whose result is empty is
        # distinguishable from one whose code is wrong (see evaluate()'s
        # empty-result routing below). Falls back to the single primary-model
        # judge (self._client) when the yaml has no code panel configured.
        self._code_panel = JudgePanel(
            config_path, "code", response_model="statement_judge", root_key="queries",
            vote_fields=["plan_compliance_approval", "present_result_approval"],
            judge_count=code_judge_count,
        )
        self.max_tokens = max_tokens
        self.executor = executor
        self.entry = entry
        self.kind = kind
        # Bound the worker pool (Requirement 15.1). Never below 1.
        self.judge_concurrency = max(1, int(judge_concurrency))
        # A rejected query stays correctable until it exceeds this many
        # rejections; after that it is reported as permanently rejected.
        self.max_corrections = max(0, int(max_corrections))
        self._rejection_counts: dict[str, int] = {}
        self._accumulated_feedback: dict[str, list[str]] = {}
        self.all_judgments_by_id: dict[str, dict] = {}
        # Judgments keyed by the opaque echoed client_id (Requirement 15.2).
        self.all_judgments_by_client_id: dict[str, dict] = {}
        # The SAME already-prepared {alias: DataFrame} the rest of the run
        # (analysis, planning, generation) was built from — e.g.
        # StatementOrchestrator's Phase-1 `dfs`. Injected so execution never reloads/re-derives its own
        # copy from disk: the schema the LLM saw and the schema code executes
        # against must be identical, or a column beyond what the LLM was shown
        # could silently pass execution while never having been visible during
        # generation (or vice versa). Falls back to loading from disk via
        # ``self.executor`` only if a caller genuinely doesn't have prepared
        # dataframes to inject (see ``_get_dataframes``).
        self._dataframes: dict | None = dataframes
        # Cache of the rendered judge instructions, so concurrent calls don't
        # re-read/re-format the same markdown on every call.
        self._judge_instructions_cache: dict = {}
        # Scope/breakdown facts per table alias (see
        # table_analyzer.render_table_facts), computed once per run and shown
        # next to each table's `reason`, which can repeat a scope the table
        # does not have.
        self._table_facts: dict = {}

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def evaluate(self, pending_queries: list) -> dict:
        # ── Guarantee every query has a unique, non-sentinel string id ──
        pending_queries = self._normalise_ids(pending_queries)

        executed, execution_failures = self._execute_queries(pending_queries)

        if not executed:
            return {
                "approved": [],
                "rejected": [],
                "permanently_rejected": [],
                "empty_result": [],
                "execution_failures": execution_failures,
                "feedback_messages": None,
                "structured_feedback": [],
                "all_done": False,
            }

        # ── Judge concurrently, keyed by the opaque client_id ──
        # (Requirement 15.1) Judging runs on a bounded worker pool instead of
        # serially, removing the one-at-a-time bottleneck.
        # (Requirement 15.2) Each judgment is mapped back to its query by the
        # query's client_id — never by positional/completion order, so results
        # that complete out-of-order are still attributed to the right query.
        # (Requirement 15.3) Every judging call rebuilds its own messages via a
        # fresh prompt instance; no mutable prompt/message state is shared.
        self.all_judgments_by_client_id = self._judge_all_concurrent(executed)

        # Re-key by the (normalised, unique) query id for downstream consumers
        # that still look judgments up by id.
        for er in executed:
            self.all_judgments_by_id[str(er["id"])] = (
                self.all_judgments_by_client_id.get(self._client_id_of(er), {})
            )

        approved = [
            er for er in executed
            if self.all_judgments_by_id.get(str(er["id"]), {}).get("approved", False)
        ]
        not_approved = [
            er for er in executed
            if not self.all_judgments_by_id.get(str(er["id"]), {}).get("approved", False)
        ]

        # A query whose code the panel majority found PLAN-COMPLIANT but whose
        # executed result is genuinely empty (0 rows) is a plan-level symptom
        # (an over-restrictive filter, a mismatched join), not a code bug —
        # the normal code-correction loop can never fix it, so it must never
        # consume a correction cycle. Pulled out here, before rejection
        # counting, and routed separately (see empty_result below); the
        # caller (StatementOrchestrator._validator_judge_loop) escalates it
        # to a one-shot plan-level retry instead of feeding it back as
        # `rejected` (see _retry_empty_results).
        empty_result_pending = [
            er for er in not_approved
            if self.all_judgments_by_id.get(str(er["id"]), {}).get("plan_compliance_approval")
            and not self.all_judgments_by_id.get(str(er["id"]), {}).get("present_result_approval")
            and _execution_row_count(er) == 0
        ]
        empty_result_ids = {str(er["id"]) for er in empty_result_pending}
        rejected = [er for er in not_approved if str(er["id"]) not in empty_result_ids]

        for er in rejected:
            qid = str(er["id"])
            self._rejection_counts[qid] = self._rejection_counts.get(qid, 0) + 1
            judgment = self.all_judgments_by_id.get(qid, {})
            feedback = (
                f"Feedback: {judgment.get('feedback', 'no feedback')}\n"
                f"Suggestions: {judgment.get('suggestions', 'none')}"
            )
            self._accumulated_feedback.setdefault(qid, []).append(feedback)

        still_actionable = [
            er for er in rejected
            if self._rejection_counts.get(str(er["id"]), 0) <= self.max_corrections
        ]
        permanently_rejected = [
            er for er in rejected
            if self._rejection_counts.get(str(er["id"]), 0) > self.max_corrections
        ]

        feedback_messages = self._build_feedback_messages(still_actionable, pending_queries)
        structured_feedback = self._build_structured_feedback(still_actionable, pending_queries)

        return {
            "approved": approved,
            "rejected": still_actionable,
            "permanently_rejected": permanently_rejected,
            "empty_result": empty_result_pending,
            "execution_failures": execution_failures,
            "feedback_messages": feedback_messages,
            "structured_feedback": structured_feedback,
            "all_done": not still_actionable and not empty_result_pending and not execution_failures,
        }

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _normalise_ids(queries: list) -> list:
        """
        Return a new list where every query dict has a unique, non-sentinel id.

        A query is considered id-less when:
          - the "id" key is absent
          - the value is None
          - the string representation is "" or "?"

        Such queries receive a fresh short UUID.  Any duplicate ids (two queries
        that happen to share the same value) also get a fresh id so they are
        never merged in downstream dicts.
        """
        seen_ids: set[str] = set()
        normalised: list[dict] = []
        for q in queries:
            q = dict(q)  # shallow copy — don't mutate the caller's objects
            qid = str(q.get("id", "")).strip()
            if not qid or qid == "?" or qid in seen_ids:
                qid = f"auto_{uuid.uuid4().hex[:8]}"
                q["id"] = qid
            seen_ids.add(qid)
            normalised.append(q)
        return normalised

    def _get_dataframes(self) -> dict:
        """Return the prepared ``{alias: DataFrame}`` used for every query and
        every validator-to-judge iteration in this run.

        Normally this is exactly the ``dataframes`` injected at construction —
        the same objects analysis/planning/generation already saw — so
        execution never reloads or re-derives its own copy from disk. Falls
        back to a one-time ``self.executor.load_tables(...)`` read, cached for
        the rest of the run, only if the caller genuinely didn't inject
        prepared dataframes (e.g. a legacy/test caller) — that fallback loads
        the full, uncapped table rather than the run's prepared schema, so it
        is not equivalent, just a safety net against a hard crash.
        """
        if self._dataframes is None:
            logger.warning(
                "JudgementResponseAgent: no prepared dataframes were injected; "
                "falling back to loading tables from disk for entry %r.",
                self.entry.get("tables", {}),
            )
            self._dataframes = self.executor.load_tables(self.entry.get("tables", {}))
        return self._dataframes

    def _table_facts_for(self, alias: Any, dataframes: dict) -> list:
        """Scope/breakdown facts of one table, computed once per alias."""
        if alias not in self._table_facts:
            df = dataframes.get(alias)
            self._table_facts[alias] = (
                render_table_facts(df).splitlines() if df is not None else []
            )
        return self._table_facts[alias]

    def _execute_queries(self, queries: list) -> tuple[list, list]:
        # Build a set of dataset names so we can guard against them leaking
        # into columns_involved or code as column references.
        alias_map: dict = self.entry.get("tables", {})   # {"Table_0": "dataset_name", …}
        dataset_names: set = set(alias_map.values())

        try:
            dataframes = self._get_dataframes()
        except Exception as exc:
            return [], [
                {"id": q.get("id", "?"), "error": str(exc), "query": copy.deepcopy(q)}
                for q in queries
            ]

        executed, failures = [], []
        for query in queries:
            qid = query.get("id", "?")

            # Deep-copy and sanitize before execution.
            # The correction LLM occasionally fixes columns_involved in JSON but
            # leaves the dataset name as a column reference in the code.
            # We apply alias replacement here as a last-resort safety net.
            sanitized = copy.deepcopy(query)

            # 1. Sanitize columns_involved: strip dataset names mistaken for columns.
            for table in sanitized.get("tables", []):
                cols = table.get("columns_involved") or []
                table["columns_involved"] = [c for c in cols if c not in dataset_names]

            # 2. Apply alias replacement to the code as a safety net.
            code = sanitized.get("code", "")
            if code and dataset_names:
                for table_name, dataset_name in alias_map.items():
                    code = code.replace(f'"{dataset_name}"', table_name)
                    code = code.replace(f"'{dataset_name}'", table_name)
                    code = re.sub(rf'\b{re.escape(dataset_name)}\b', table_name, code)
                sanitized["code"] = code

            # 3. Build the tables list for the executor/judge payload. Execution
            # itself only reads code (QueryExecutor.execute_prepared never
            # touches `tables`), so this list exists purely to give the code
            # judge context. `columns_involved` is dropped (not needed
            # there). `reason` (the plan's own, panel-judged justification —
            # see PlanJudgment.table_check) is deliberately KEPT: the code
            # judge reads it as CONTEXT for why each table is in the query
            # (grounding `requirements_check`/`response`), but table choice
            # itself is decided and judged once, during PLANNING — judge.md
            # explicitly forbids re-judging table choice, so seeing the
            # justification must never be read as an invitation to
            # re-litigate it.
            # Each table's `facts` (row count, scope, breakdowns) let the judge
            # check that a scope the question names is filtered on, rather
            # than taken from a `reason` that may overstate the table's scope.
            tables = copy.deepcopy(sanitized.get("tables", []))
            for table in tables:
                table.pop("columns_involved", None)
                table["facts"] = self._table_facts_for(table.get("name"), dataframes)

            try:
                # In a forked child, like the validator's run: code that copies
                # a 45 GB table (nyc taxi trips: `df = Table_0.copy()`) made
                # the run itself the OOM killer's victim when it ran in-process
                # (2026-11-10). Same time budget as the validator.
                df_result = run_in_sandbox(
                    _execute_head,
                    (self.executor, sanitized, self.kind, dataframes, 8),
                    timeout=QueryValidator._lakegen_timeout(list(dataframes.values())),
                )
                executed.append({
                    "id": qid,
                    # Preserve the opaque echoed client_id (task 8) so judging can
                    # map judgments back by client_id rather than position (15.2).
                    "client_id": query.get("client_id"),
                    "code": sanitized.get("code", ""),
                    "question": sanitized.get("question", ""),
                    "translated_question": sanitized.get("translated_question", ""),
                    "detected_language": sanitized.get("detected_language", ""),
                    "dataframe": df_result,
                    "tables": tables,
                    # FIX 2: Preserve the original unstripped query so subsequent
                    # validator iterations still have columns_involved intact.
                    "_original_query": copy.deepcopy(query),
                })
            except (Exception, SystemExit) as exc:
                # SystemExit too: kept from when judge-time execution ran the
                # generated code in-process, where a generated `raise
                # SystemExit` would have terminated the whole pipeline; the
                # sandbox reports it as a RuntimeError now.
                failures.append({
                    "id": qid,
                    "error": str(exc) or type(exc).__name__,
                    # FIX 2: Also deep-copy here so pending_queries rebuild in
                    # Step 2c always gets a fresh, unstripped original.
                    "query": copy.deepcopy(query),
                })
        return executed, failures

    def _build_feedback_messages(
        self, rejected_executed: list, pending_queries: list
    ) -> list:
        rejected_ids = {str(er["id"]) for er in rejected_executed}
        rejected_queries = [
            q for q in pending_queries if str(q.get("id")) in rejected_ids
        ]

        feedback_lines = [
            (
                f"- id={er['id']} (failed {self._rejection_counts.get(str(er['id']), 1)} time/s):\n"
                f"  History: {'; '.join(self._accumulated_feedback.get(str(er['id']), []))}"
            )
            for er in rejected_executed
        ]
        feedback_text = (
            "The following queries were rejected. Fix ONLY these queries and return them "
            "with the same IDs. Do NOT modify or return the approved queries.\n\n"
            "Rejected queries:\n" + "\n".join(feedback_lines)
        )
        return [
            {
                "role": "assistant",
                "content": json.dumps({"queries": rejected_queries}, indent=2),
            },
            {"role": "user", "content": feedback_text},
        ]

    def _build_structured_feedback(
        self, rejected_executed: list, pending_queries: list
    ) -> list:
        rejected_ids = {str(er["id"]) for er in rejected_executed}
        rejected_query_map = {
            str(q.get("id")): q
            for q in pending_queries
            if str(q.get("id")) in rejected_ids
        }
        feedback = []
        for er in rejected_executed:
            qid = str(er["id"])
            count = self._rejection_counts.get(qid, 1)
            history = "; ".join(self._accumulated_feedback.get(qid, []))

            # FIX 1: Pull the actual judgment fields from all_judgments_by_id
            # instead of only surfacing the pre-serialised accumulated history
            # string (which previously contained "no feedback" because it was
            # built before the judgment data was available).
            judgment = self.all_judgments_by_id.get(qid, {})
            # The current judgment was already appended to _accumulated_feedback
            # in evaluate() before this method is called.  Using history alone
            # (which already contains it) avoids printing the same feedback twice
            # — once as explicit fields and once inside "History:".
            history_entries = self._accumulated_feedback.get(qid, [])
            if history_entries:
                # Only show the most recent two entries to prevent unbounded growth.
                history_excerpt = "; ".join(history_entries[-2:])
                detailed_error = f"Failed {count} time(s). History: {history_excerpt}"
            else:
                detailed_error = (
                    f"Failed {count} time(s). "
                    f"Feedback: {judgment.get('feedback', 'no feedback')}. "
                    f"Suggestions: {judgment.get('suggestions', 'none')}."
                )

            feedback.append({
                "id": er["id"],
                "query": rejected_query_map.get(qid, {}),
                "error": detailed_error,
            })
        return feedback

    def _client_id_of(self, executed_result: dict) -> str:
        """Return the opaque client_id used to key a query's judgment.

        Falls back to the (already-normalised, unique) query id when a query has
        no ``client_id`` — e.g. legacy callers that never ran the task-8
        generator. Because ids are made unique by ``_normalise_ids``, this
        fallback still yields a stable, collision-free key (Requirement 15.2).
        """
        cid = executed_result.get("client_id")
        if cid is not None and str(cid).strip():
            return str(cid)
        return str(executed_result.get("id"))

    def _judge_all_concurrent(self, executed: list) -> dict:
        """Judge executed queries concurrently, returning ``{client_id: judgment}``.

        Requirement 15.1: judging runs on a bounded ``ThreadPoolExecutor`` whose
        worker count never exceeds ``self.judge_concurrency`` (nor the number of
        queries). Requirement 15.2: each future is tagged with its query's
        ``client_id`` up front, so the returned mapping is keyed by client_id and
        is unaffected by the order in which futures complete. Requirement 15.3:
        each task calls ``_judge_one``, which rebuilds its own prompt and message
        array — no mutable prompt/message state is shared across workers.
        """
        judgments_by_client_id: dict = {}
        if not executed:
            return judgments_by_client_id

        max_workers = max(1, min(self.judge_concurrency, len(executed)))
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            future_to_client_id: dict = {}
            for er in executed:
                client_id = self._client_id_of(er)
                future = pool.submit(self._judge_one, er)
                future_to_client_id[future] = client_id

            for future in as_completed(future_to_client_id):
                client_id = future_to_client_id[future]
                try:
                    judgments_by_client_id[client_id] = future.result()
                except Exception as exc:  # noqa: BLE001 — isolate per-query failures
                    logger.warning(
                        "Judging failed for client_id=%s: %s", client_id, exc
                    )
                    judgments_by_client_id[client_id] = {}
        return judgments_by_client_id

    def _judge_one(self, executed_result: dict) -> dict:
        """
        Judge a single executed query in isolation.

        The Judgment Pydantic model requires an integer ``id`` field. To avoid
        any mismatch between the LLM-assigned integer and the real query id
        (which may be an auto_* UUID string), we always send ``id=1`` to the
        LLM and extract ``queries[0]`` from the response, then store it under
        the real query's client_id in ``all_judgments_by_client_id``.

        A fresh :class:`Prompt` instance is built the first time this is
        called (Requirement 15.3: no *mutable* prompt object is ever shared
        across concurrent judging workers), and its rendered text is cached
        in ``_judge_instructions_cache`` so every subsequent call reuses the
        same prefix, same principle as the plan judge panel.

        Returns the judgment dict for the query, or an empty dict on failure.
        """
        # Temporarily override id to 1 so the LLM produces a valid integer id.
        # Internal bookkeeping keys are dropped rather than copied through —
        # see _JUDGE_PAYLOAD_EXCLUDED. They stay on `executed_result` itself,
        # which the validator-to-judge loop still reads.
        single = {
            k: v for k, v in executed_result.items()
            if k not in _JUDGE_PAYLOAD_EXCLUDED
        }
        single["id"] = 1
        # The dataframe is the result's first rows only: say how many it has,
        # so a long result is not judged incomplete for the rows not shown.
        frame = single.get("dataframe")
        if isinstance(frame, pd.DataFrame):
            total = frame.attrs.get("orqa_total_rows", len(frame))
            single["result_row_count"] = int(total)
            if total > len(frame):
                single["dataframe_note"] = (
                    f"dataframe shows the first {len(frame)} of the result's {total} rows"
                )
        # Shield the executed result's dataframe before it is embedded (via
        # repr, both below) into the judge payload — an oversized cell (e.g.
        # a full-precision WKT geometry) would otherwise blow up the prompt.
        # Pandas' own default repr already truncates long strings, but that
        # is an incidental side effect of a global display option, not a
        # guarantee; shield explicitly instead of relying on it.
        if isinstance(single.get("dataframe"), pd.DataFrame):
            single["dataframe"] = utils.shield_dataframe_for_prompt(single["dataframe"])

        if "instructions" not in self._judge_instructions_cache:
            self._judge_instructions_cache["instructions"] = self._prompt_factory().update()
        prompt_str = self._judge_instructions_cache["instructions"]

        # Panel path: N judges vote on this query in parallel; the returned
        # judgment is the majority verdict and carries every per-judge vote
        # under its "panel" key (surfaced downstream as `code_feedback`).
        # The payload is built exactly like LLMStatementJudge.complete's so
        # both paths show the judges the identical evaluation content.
        if self._code_panel.is_configured:
            # Deterministic, code-computed signal (see planning/alignment.py)
            # folded into the payload text itself — cheaper and more visible
            # to the judge than a separate field it has no instruction to
            # read.
            warning = alignment_warning(
                executed_result.get("tables", []), executed_result.get("code", "")
            )
            payload = (
                f"Queries:\n{[single]}\n\n"
                "Evaluate the queries above following the instructions and "
                f"return only the JSON verdict.{warning}"
            )
            judgment, _ = self._code_panel.evaluate(
                prompt_str, payload, max_tokens=self.max_tokens
            )
            return judgment

        result, _ = self._client.complete(
            prompt_str, data=[single], max_tokens=self.max_tokens
        )
        judgments = result.get("queries", [])
        return judgments[0] if judgments else {}



# ----------------------------------------------------------------------------
# Statement-generation orchestrator
# ----------------------------------------------------------------------------
# resolve_mode/_is_nonempty_match and StatementOrchestrator implement the
# five-phase, mode-aware statement-generation pipeline:
#
#     1. data preparation + cheap column statistics,
#     2. batched table analysis (ONE LLM call) + structured planning
#        (kind-aware: SQL plans never carry ML task types) + per-task-type
#        skill-injected code generation, and
#     3. the validator-to-judge loop (JudgementResponseAgent, above), then
#     4. final assembly.
#
# The generation prompt is built exactly ONCE after the per-dataset loop
# (rather than accumulated across it via a mutable prompt.update()/reset()
# pattern), and the mode divergence: single mode sets the judge
# single_table flag, while proposed_columns is included only in multi mode.

def _is_nonempty_match(match: Any) -> bool:
    """Return True when ``match`` represents a non-empty constraint.

    The ``match`` constraint may arrive in several shapes:

    - ``None``            -> empty
    - ``""``              -> empty (empty string)
    - ``[]`` / ``{}``     -> empty (empty collection)
    - ``"a=b"``           -> non-empty (non-empty string)
    - ``["a", "b"]``      -> non-empty (non-empty collection)

    Emptiness is defined by ordinary truthiness: ``None``, empty strings, and
    empty containers are all falsy in Python, while any populated string or
    container is truthy. This treats "any truthy non-empty match" as non-empty
    exactly as the design specifies.
    """
    return bool(match)


def resolve_mode(
    mode_hint: Optional[str],
    aliases: Any,
    match: Any,
) -> str:
    """Deterministically resolve the run mode.

    Implements the design pseudocode exactly and is a *total* function: it
    returns a defined mode (``"multi"`` or ``"single"``, or the caller-provided
    hint) for every possible combination of inputs.

    Args:
        mode_hint: An explicit mode override. When not ``None`` it is returned
            unchanged (the caller is trusted to pass a valid mode).
        aliases: The alias collection. May be a ``dict`` (alias -> name) or a
            ``list``; only ``len(aliases)`` is consulted, which works for both.
        match: The match/link constraint. May be ``None``, ``""``, a non-empty
            string, or a non-empty list. Any truthy non-empty value counts as a
            present constraint (see :func:`_is_nonempty_match`).

    Returns:
        The resolved mode string.
    """
    # 1. An explicit hint always wins.
    if mode_hint is not None:
        return mode_hint
    # 2. A non-empty match constraint implies a multi-table run.
    if _is_nonempty_match(match):
        return MULTI
    # 3. More than one alias implies a multi-table run.
    if len(aliases) > 1:
        return MULTI
    # 4. Otherwise (empty match + single alias) it is a single-table run.
    return SINGLE

class StatementOrchestrator:
    """Single, mode-aware statement-generation orchestrator.

    Owns the five-phase pipeline for both ``single`` and ``multi`` modes through
    a single private core, :meth:`_run`. The public adapter methods
    (:meth:`generate_statements` and :meth:`generate_statements_single`)
    preserve the two legacy positional signatures and map them onto ``_run``
    without swapping the match/metadata arguments. The mode-specific entry
    points ``StatementAgent`` / ``SingleStatementAgent``
    (``orqa.agent.agent`` / ``orqa.agent.agent``)
    subclass this orchestrator and each pin ``generate_statements`` to the
    positional signature ``statement_generation.py`` calls.

    All heavy collaborators are constructed in ``__init__`` but may be injected
    for testing: the :class:`QueryPlanner`, the :class:`TableAnalyzer`, the
    :class:`GenerationCoordinator`, the LLM generation client, and the
    :class:`LLMStatementValidator`.
    """

    # Collaborator defaults, so an instance built without ``__init__`` (a test
    # double) still has every attribute the question stage and the plan judge
    # read.
    _question_generator = None
    _question_judge = None
    _plan_panel = None
    _max_question_corrections = MAX_QUESTION_CORRECTIONS
    _max_question_replans = MAX_QUESTION_REPLANS
    _search_index = None

    def __init__(
        self,
        config_path: Path,
        kind: str,
        bad_tokens: list,
        # 1 initial judge pass + MAX_QUERY_CORRECTIONS correction rounds: a
        # rejected query gets up to 3 corrected re-submissions before the
        # loop gives up on it.
        max_judge_iterations: int = 1 + MAX_QUERY_CORRECTIONS,
        num_query_plans: int = 3,
        languages: Optional[list] = None,
        seed: int = 0,
        client: Optional[Any] = None,
        analyzer: Optional[TableAnalyzer] = None,
        planner: Optional[QueryPlanner] = None,
        generator: Optional[GenerationCoordinator] = None,
        validator: Optional[LLMStatementValidator] = None,
        analysis_cache_path: Optional[Path] = None,
        search_index: Optional[Any] = None,
        keyword_search_top_k_coefficient: float = 5.0,
        gate_unretrievable_groups: bool = False,
        retrieval_gate_enabled: bool = True,
        plan_judge_count: Optional[int] = None,
        code_judge_count: Optional[int] = None,
        retrieval_panel: Optional[Any] = None,
        retrieval_contract_min_agreement: int = 2,
        retrieval_contract_top_k_per_table: int = 10,
        retrieval_contract_max_top_k: int = 20,
        retrieval_contract_single_table_top_k: int = 1,
        max_question_corrections: int = MAX_QUESTION_CORRECTIONS,
        question_generator: Optional[Any] = None,
        max_question_replans: int = MAX_QUESTION_REPLANS,
    ):
        self.config_path = config_path
        self.kind = kind
        self.bad_tokens = bad_tokens
        # Reverse index (the portal's SolrDatasetIndex, or None when
        # the gate is off) the pre-planning keyword search runs on to find the
        # anchor a question is written from (see _run). The question stage's
        # own retrievability gate — orqa.retrieval.gate, via
        # gate.check_question_retrievability — votes the
        # question across the retrieval_panel below.
        # `retrieval_gate_enabled=False` (tasks.search.
        # retrieval_gate_enabled in the workflow yaml) is the master off
        # switch for the retrieval gate as a whole — it's implemented by
        # simply treating the index (and, below, the retrieval_panel) as
        # unset here, since both the pre-planning keyword-suggestion check
        # (in _run) and check_question_retrievability already no-op to an
        # automatic pass when their inputs are None, so nothing else needs
        # to branch on this.
        self._search_index = search_index if retrieval_gate_enabled else None
        # K for the pre-planning check on a multi-table group is adaptive,
        # not fixed: round(len(plan_tables) * this coefficient) (see
        # _adaptive_top_k), so a 3-table group is held to a wider net than a
        # 1-table one.
        self._keyword_search_top_k_coefficient = keyword_search_top_k_coefficient
        # Whether the pre-planning retrievability check (see _run) may
        # ABORT a table group as "unretrievable_group" when it can't find a
        # keyword combination that works (tasks.search.
        # gate_unretrievable_groups in the workflow yaml). False: the check
        # still runs and still hands the planner a verified anchor when one
        # is found — only the abort-on-failure half is gated.
        self._gate_unretrievable_groups = gate_unretrievable_groups
        # The retrievability CONTRACT (see
        # orqa.retrieval.gate): the
        # retrieval_panel is None exactly when the contract is unavailable
        # or disabled (tasks.search.retrieval_contract.enabled, or the
        # master retrieval_gate_enabled switch) — same "None means off"
        # convention as self._search_index above, so _run only needs to
        # check for None rather than a separate enabled flag.
        self._retrieval_panel = retrieval_panel if retrieval_gate_enabled else None
        self._retrieval_contract_min_agreement = retrieval_contract_min_agreement
        self._retrieval_contract_top_k_per_table = retrieval_contract_top_k_per_table
        self._retrieval_contract_max_top_k = retrieval_contract_max_top_k
        self._retrieval_contract_single_table_top_k = retrieval_contract_single_table_top_k
        # code_judge_count is only STORED here — the code panel itself is
        # built later, per-run, by JudgementResponseAgent (see _run's Phase
        # 3), so it's threaded through there rather than constructed here.
        # plan_judge_count is used immediately below.
        self._code_judge_count = code_judge_count
        self.max_judge_iterations = max_judge_iterations
        # How many independent query plans (each with its own question) are
        # requested per run. See ``QueryPlanner.plan_batch``.
        self.num_query_plans = max(1, int(num_query_plans))
        self.languages = languages if languages is not None else ["English"]
        # Workflow-wide seed: sample rows shown to the LLM are drawn with it,
        # so sibling workflows sharing a yaml seed see the same rows.
        self.seed = seed

        # LLM generation client + the components that reuse it.
        self._client = client or LLMClientStatementGenerator(config_path)
        # TableAnalyzer owns its own dedicated client (config_path) rather than
        # sharing self._client — see table_analyzer.py's module docstring for why.
        # ``analysis_cache_path`` points at the per-portal JSON cache of table
        # descriptions/keywords (table id -> model -> analysis), so a table
        # already analysed by the configured model is served from disk.
        self._analyzer = analyzer or TableAnalyzer(
            config_path, cache_path=analysis_cache_path, seed=seed
        )
        self._planner = planner or QueryPlanner(config_path, kind)
        self._generator = generator or GenerationCoordinator()
        self._validator = validator or LLMStatementValidator(config_path, kind)
        # Question generation and planning are decoupled. QuestionStage writes
        # each question from the verified retrieval keywords and approves it
        # — deterministic gate (leak check, then the retriever panel), then
        # the question judge panel — BEFORE any plan exists; the planner then
        # plans the frozen, approved question.
        self._max_question_corrections = max(0, int(max_question_corrections))
        self._max_question_replans = max(0, int(max_question_replans))
        self._question_generator = question_generator or QuestionGeneratorAgent(config_path)
        # Question judge panel (judge_profiles.plan in the LLM yaml): five
        # layers about the QUESTION alone — readability, topic linkage,
        # grounding, table necessity and difficulty (does it demand about as
        # much analysis as its slot's tier). Retrievability is measured by
        # the retriever panel, never voted by these judges.
        self._question_judge = JudgePanel(
            config_path,
            "plan",
            response_model="question_judge",
            vote_fields=[
                "readability_approval",
                "topic_linkage_approval",
                "grounding_approval",
                "table_necessity_approval",
                "difficulty_approval",
            ],
            judge_count=plan_judge_count,
        )
        # Plan judge panel (judge_profiles.plan in the LLM yaml): N small
        # models vote each structured plan BEFORE code generation, in four
        # independent layers — step alignment, table usage, result
        # coherence, metric-combination soundness — each majority-aggregated
        # on its own; the plan passes only when EVERY layer majority approves
        # (see JudgePanel._aggregate). The question is already settled and
        # frozen, so none of these layers judge it and no feedback ever asks
        # the planner to reword it. Unconfigured (older yamls) -> plans flow
        # through unjudged, as before.
        #
        # Layers deliberately not voted here: DIFFICULTY (judged on the
        # QUESTION by the question judge; nothing on the plan side estimates or
        # checks it) and CONVERGENCE (subsumed by result coherence: branches
        # left uncombined are exactly a declared result that fails to account
        # for every analysis).
        self._plan_panel = JudgePanel(
            config_path,
            "plan",
            response_model="plan_judge",
            vote_fields=[
                "plan_approval",
                "table_usage_approval",
                "expected_result_approval",
                "metric_combination_approval",
            ],
            judge_count=plan_judge_count,
        )

        self._log = PipelineLogger()

    def _portal_and_mode(self) -> bool:
        """True when the gate searches the way the portal does — AND matching,
        via the portal's own Solr core (``solr.index``) with
        ``keyword_match: all``. Under it
        no single keyword query surfaces a multi-table group, so multi-table
        anchors are per table and retrieval is voted per table."""
        view = self._search_index
        return bool(getattr(view, "restricts_candidates", False)) and getattr(view, "match", "any") == "all"

    @staticmethod
    def _build_plan_tables(aliases: dict, dfs: list, involved_cols: dict) -> list:
        """The per-table inputs of the keyword search: ``[{"alias",
        "resource_id", "columns", "link_columns"}, ...]``.

        ``columns`` is the schema already loaded during preparation: column
        names compete with title/tags/publisher as keyword candidates (see
        ``anchors._candidate_pools``), and are the only schema
        vocabulary available at all when CKAN normalized metadata has
        ``columns: []``. ``link_columns`` are the columns this group is
        joined/unioned on, from the upstream match constraint — prioritized as
        candidates, since they are the only vocabulary the whole group shares
        and what its question will actually be phrased around.
        """
        return [
            {
                "alias": alias,
                "resource_id": utils.dataset_id_to_resource_id(str(aliases.get(alias, alias))),
                "columns": [str(column) for column in dfs[idx].columns],
                "link_columns": [str(column) for column in involved_cols.get(alias, [])],
            }
            for idx, alias in enumerate(aliases)
        ]

    def _group_anchor(self, plan_tables: list, top_k: int) -> tuple[dict, int, dict]:
        """``suggest_retrievable_keywords`` for the whole group.

        Returns ``(suggestion, top_k_used, per_table)``. Normally one search
        over the group. Under portal AND matching a multi-table group has no
        query that surfaces every table (no record holds another table's
        vocabulary), so the group anchor is the union of each table's OWN
        verified anchor, each searched to ``single_table_top_k``; those
        per-table suggestions are returned so they are not searched twice.
        """
        if len(plan_tables) == 1:
            suggestion, k = self._suggest_single(plan_tables[0])
            return suggestion, k, {}
        if self._portal_and_mode() and len(plan_tables) > 1:
            searched = {t["alias"]: self._suggest_single(t) for t in plan_tables}
            per_table = {alias: suggestion for alias, (suggestion, _) in searched.items()}
            k = max(used for _, used in searched.values())
            missing = [alias for alias, part in per_table.items() if not part["achieved"]]
            merged = {
                "keywords": list(dict.fromkeys(
                    kw for part in per_table.values() for kw in part["keywords"]
                )),
                "achieved": not missing,
                "hit_count": len(plan_tables) - len(missing),
                "missing_tables": missing,
                "ranks": {
                    alias: part.get("ranks", {}).get(alias) for alias, part in per_table.items()
                },
                "iterations_used": sum(part["iterations_used"] for part in per_table.values()),
                "column_keywords": list(dict.fromkeys(
                    kw for part in per_table.values() for kw in part["column_keywords"]
                )),
            }
            ties = {
                alias: part["ties"][alias]
                for alias, part in per_table.items()
                if alias in part.get("ties", {})
            }
            if ties:
                merged["ties"] = ties
            return merged, k, per_table
        return suggest_retrievable_keywords(plan_tables, self._search_index, top_k), top_k, {}

    def _adaptive_top_k(self, plan_tables: list) -> int:
        """The retrievability target window for a plan touching these tables.

        Single-table plans target literal RANK 1, not a window — with only
        one target, "near the top" has no reason to settle for less, and a
        greedy search over a table's own real vocabulary reaching rank 1
        costs no more than reaching rank 9 (see anchors.py's
        module docstring on why this fitness search is correct by
        construction, not a heuristic estimate).

        Multi-table plans keep the coefficient-scaled window
        (``round(len(plan_tables) * keyword_search_top_k_coefficient)``):
        two or more tables cannot all occupy rank 1 of the SAME search
        simultaneously, so widening the window with table count is the
        actual generalization of "as high as possible" once more than one
        target is in play, not a looser standard.

        Shared by both the pre-planning suggestion (_run) and the plan
        judge's reactive keyword-searchability check (_judge_plans) so the
        two never compute a different target for the same plan.
        """
        if len(plan_tables) <= 1:
            # The contract's own single-table window (retrieval_contract.
            # single_table_top_k) — what the gate will actually accept. It used
            # to be a hard-coded 1 here, so with single_table_top_k: 10 the
            # anchor search demanded rank 1 (impossible when eleven datasets
            # share a title) for a table the gate was happy to take at rank 5.
            # See _suggest_single, which still prefers rank 1 when it exists.
            return self._retrieval_contract_single_table_top_k
        return max(1, round(len(plan_tables) * self._keyword_search_top_k_coefficient))

    def _suggest_single(self, table: dict) -> tuple[dict, int]:
        """One table's keyword anchor — the safest available.

        Rank 1 whenever some keyword combination reaches it (a greedy search
        over the table's own vocabulary costs no more for rank 1 than for a
        looser rank, so there is no reason to settle for less). Otherwise the
        contract's ``single_table_top_k`` window: near-identical tables can make
        rank 1 unreachable while the gate, which accepts that window, is
        perfectly satisfiable. Returns ``(suggestion, K it was searched to)``.
        """
        window = self._retrieval_contract_single_table_top_k
        best = suggest_retrievable_keywords([table], self._search_index, 1)
        if best["achieved"] or window <= 1:
            return best, 1
        return suggest_retrievable_keywords([table], self._search_index, window), window

    # ------------------------------------------------------------------
    # Backward-compatible adapter methods (task 11.4)
    # ------------------------------------------------------------------

    def generate_statements(
        self,
        dataset_paths,
        aliases,
        kind,
        match,
        involved_cols,
        metadatas,
        max_cols: int = 10,
        sample_size: int = 5,
    ):
        """Multi-table positional adapter (Requirements 2.1, 2.3).

        Preserves the exact legacy multi-table positional signature used by the
        ``statement_generation.py`` call site::

            generate_statements(dataset_paths, aliases, kind, match,
                                involved_cols, metadatas, max_cols, sample_size)

        The mapping onto :meth:`_run` is explicit and keyword-based so the fourth
        positional argument (``match``) reaches the match constraint and the
        sixth (``metadatas``) reaches ``metadata`` — the two are NOT swapped
        (Requirement 2.3).
        """
        return self._run(
            mode=MULTI,
            dataset_paths=dataset_paths,
            aliases=aliases,
            kind=kind,
            match=match,
            involved_cols=involved_cols,
            metadata=metadatas,
            max_cols=max_cols,
            sample_size=sample_size,
        )

    def generate_statements_single(
        self,
        dataset_path,
        alias,
        kind,
        metadata,
        max_cols: int = 10,
        sample_size: int = 5,
    ):
        """Single-table positional adapter (Requirements 2.2, 2.4).

        Preserves the exact legacy single-table positional signature::

            generate_statements_single(dataset_path, alias, kind, metadata,
                                        max_cols, sample_size)

        The mapping onto :meth:`_run` routes the fourth positional argument
        (``metadata``) to ``metadata`` and treats the match constraint as empty
        (Requirement 2.4). The lone dataset path is wrapped into a single-element
        list and ``involved_cols`` is seeded with the sole alias so the ``_run``
        data-prep loop resolves ``Table_0`` cleanly.
        """
        first_alias = list(alias.keys())[0] if alias else "Table_0"
        return self._run(
            mode=SINGLE,
            dataset_paths=[dataset_path],
            aliases=alias,
            kind=kind,
            match=None,
            involved_cols={first_alias: []},
            metadata=[metadata] if not isinstance(metadata, list) else metadata,
            max_cols=max_cols,
            sample_size=sample_size,
        )

    # ------------------------------------------------------------------
    # Private five-phase core (task 11.3)
    # ------------------------------------------------------------------

    def _run(self, *args, **kwargs):
        """One group, start to end (``_run_group``). However it ends, the
        components that live for the whole run drop the group's tables
        (``release_group_state``), so they are freed before the next group
        loads its own."""
        try:
            return self._run_group(*args, **kwargs)
        finally:
            self.release_group_state()

    def release_group_state(self) -> None:
        """Forget every reference to the group's tables held by a component
        that outlives the group (today: the planner's filter-check frames)."""
        forget = getattr(self._planner, "forget_frames", None)
        if callable(forget):
            forget()

    def _run_group(
        self,
        mode: Optional[str],
        dataset_paths,
        aliases: dict,
        kind: str,
        match,
        involved_cols: Optional[dict],
        metadata,
        max_cols: int = 10,
        sample_size: int = 5,
        max_rows: Optional[int] = None,
    ) -> dict | None:
        """Execute the unified five-phase pipeline for one generation run.

        Phases (design §1 ``_run`` pseudocode):

        1. **Data prep + statistics** — prepare each dataset and compute cheap
           per-table :class:`TableStats`.
        2. **Initial generation** — build the generation prompt ONCE after the
           dataset loop, run ONE batched table analysis, produce a structured
           plan, select skills, and generate queries under the ``client_id``
           contract.
        3. **Validator-to-judge loop** — validate/correct and judge queries,
           bounded by ``max_judge_iterations``.
        4. **Assembly** — build the result dict (single mode constrains tables to
           the one alias; multi mode includes ``proposed_columns``).

        Args:
            mode: Explicit mode hint (``"single"``/``"multi"``) or ``None`` to
                resolve deterministically from ``aliases``/``match``.
            dataset_paths: Ordered dataset paths (one per ``Table_i`` alias).
            aliases: Mapping of ``Table_i`` alias -> dataset name.
            kind: Generation kind (``"PANDAS"`` or ``"SQL"``).
            match: The relationship/link constraint (empty in single mode).
            involved_cols: Mapping of alias -> mandatory relationship columns.
            metadata: Per-table metadata (list aligned with aliases, or dict).
            max_cols: Column cap forwarded to ``prepare_dataset``.
            sample_size: Sample-row count forwarded to ``prepare_dataset``.

        Returns:
            The assembled result dict (same shape as the legacy agents; task 13.2
            upgrades this to a full ``TraceableQuerySet``).
        """
        mode = resolve_mode(mode, aliases, match)
        involved_cols = involved_cols or {}

        try:
            dataset_names = [Path(p).name for p in dataset_paths]
            self._log.section(
                f"{'Single' if mode == SINGLE else 'Multi'}-table generation — "
                f"{', '.join(dataset_names)}  [{kind}]"
            )

            # ── Phase 1: data preparation + column statistics ──────────────
            dfs: list = []
            infos: list = []
            stats: list = []
            columns_by_table: list = []
            total_columns = 0

            for idx, dataset_path in enumerate(dataset_paths):
                cols = involved_cols.get(f"Table_{idx}", [])
                # Refused before its file statistics (minutes on 100M+ rows)
                # when the table would not fit in the memory left.
                memory_guard.check_load(Path(dataset_path))
                # The largest parquet tables get their statistics from the
                # file before the frame is loaded: the two together did not
                # fit in memory (nyc taxi trips, 169M rows).
                file_stats = None
                if max_rows is None and stats_from_file(dataset_path):
                    file_stats = ColumnStatistics.compute_from_parquet(
                        dataset_path,
                        select_parquet_columns(dataset_path, max_cols, cols),
                        alias=f"Table_{idx}",
                        bad_tokens=self.bad_tokens,
                    )
                df, dataset_info = utils.prepare_dataset(
                    dataset_path,
                    cols,
                    max_cols,
                    sample_size,
                    limit_to_n_rows=max_rows,
                    seed=self.seed,
                )
                dfs.append(df)
                infos.append(dataset_info)
                # Cheap, LLM-free per-table statistics (Requirement 7): how each
                # column is stored (missing tokens, number/date text, extremes) and
                # the table's structure, for the planner's `clean` step and the code.
                # ``source``: a parquet table of 1M+ rows gets its frequency
                # tables through Arrow (same facts, 1.6x faster on 113M rows).
                if file_stats is not None and not matches_frame(file_stats, df):
                    logger.warning(
                        "Column statistics of %s from the file do not match its frame; computing them on the frame",
                        Path(dataset_path).name,
                    )
                    file_stats = None
                stats.append(
                    file_stats
                    if file_stats is not None
                    else ColumnStatistics.compute(
                        df,
                        alias=f"Table_{idx}",
                        bad_tokens=self.bad_tokens,
                        source=dataset_path,
                    )
                )
                del file_stats
                total_columns += len(df.columns)
                columns_by_table.append(
                    {
                        "table_alias": f"Table_{idx}",
                        "columns_provided": df.columns.tolist(),
                    }
                )

            avg_cols = total_columns / len(dataset_paths) if dataset_paths else 0

            # ── Insufficient-data guard ────────────────────────────────────
            # Runs before any LLM call: generating/validating against an
            # (almost) empty table only burns tokens on doomed queries.
            underfilled = [
                f"Table_{idx} ({Path(dataset_paths[idx]).stem}): "
                f"{len(df_)} row(s) after preparation"
                for idx, df_ in enumerate(dfs)
                if len(df_) < MIN_PREPARED_ROWS
            ]
            if underfilled:
                msg = (
                    "Insufficient data after preparation (minimum "
                    f"{MIN_PREPARED_ROWS} rows per table): "
                    + "; ".join(underfilled)
                )
                self._log.error(msg)
                return self._assemble_result(
                    mode=mode,
                    kind=kind,
                    all_approved_executed=[],
                    all_approved_query_dicts={},
                    judge=None,
                    original_ids=set(),
                    columns_by_table=columns_by_table,
                    all_tokens={
                        "prompt_tokens": 0,
                        "completion_tokens": 0,
                        "total_tokens": 0,
                    },
                    all_errors=[msg],
                    last_model="",
                    total_time=0.0,
                    avg_cols=avg_cols,
                    status_override="insufficient_rows",
                )

            # ── Pre-planning retrievability check ───────────────────────────
            # Runs before ANY LLM call (table analysis, planning): given the
            # exact table group this run is fixed to (see
            # orqa.retrieval.anchors), empirically search for
            # a keyword set that surfaces every one of these tables within
            # the adaptive top-K (see _adaptive_top_k) — not a guess, a
            # verified result from the real reverse index. Two outcomes:
            #   - Found: handed to the question stage as the proven-
            #     retrievable anchor its questions are written from (see
            #     QuestionGeneratorAgent), so the run starts correct instead
            #     of discovering retrievability by trial and error across
            #     correction rounds.
            #   - Not found within the bounded metadata-vocabulary search:
            #     proceed without an anchor, or abort when the workflow opts
            #     into gate_unretrievable_groups. Under hybrid retrieval this
            #     is not a proof about every possible natural-language synonym;
            #     it only describes the candidate combinations actually tried.
            retrievable_keywords: Optional[list[str]] = None
            # Per-table anchor searches already run while building the group
            # anchor (portal AND matching, multi-table) — reused below.
            per_table_suggestions: dict = {}
            if self._search_index is not None:
                plan_tables = self._build_plan_tables(aliases, dfs, involved_cols)
                adaptive_top_k = self._adaptive_top_k(plan_tables)
                suggestion, adaptive_top_k, per_table_suggestions = self._group_anchor(
                    plan_tables, adaptive_top_k
                )
                trace_event(
                    "anchor_search",
                    top_k=adaptive_top_k,
                    achieved=bool(suggestion.get("achieved")),
                    suggestion=suggestion,
                    per_table=per_table_suggestions or None,
                )
                if suggestion["achieved"]:
                    retrievable_keywords = suggestion["keywords"]
                    self._log.info(
                        "Pre-planning retrievability: verified keywords "
                        f"{suggestion['keywords']} surface every table "
                        f"within top {adaptive_top_k} at ranks "
                        f"{suggestion['ranks']}"
                        + "".join(
                            f" [{alias}: rank is a position inside a {n}-way score tie "
                            "— records identical in every searched field are ordered by "
                            "the index, not by relevance]"
                            for alias, n in (suggestion.get("ties") or {}).items()
                            if n > 1
                        )
                        + (
                            " (of which "
                            f"{', '.join(suggestion['column_keywords'])} came "
                            "from the tables' column schema rather than "
                            "title/tags/publisher)"
                            if suggestion["column_keywords"] else ""
                        ) + "."
                    )
                else:
                    msg = (
                        f"No tested keyword combination ({suggestion['iterations_used']} "
                        f"search rounds, forward then backward, over title/resource "
                        f"name/tags/publisher and the tables' own column names) "
                        f"surfaces {', '.join(suggestion['missing_tables'])} within "
                        f"top {adaptive_top_k} (best reached: "
                        f"{suggestion['ranks']}); no verified keyword anchor was "
                        "found within the bounded metadata-vocabulary search."
                    )
                    # Whether this actually ABORTS the group is a config
                    # choice (tasks.search.gate_unretrievable_groups).
                    # The bounded-search miss is always logged; only the
                    # decision to skip planning over it is gated. When not
                    # gated, planning proceeds WITHOUT a verified anchor
                    # (retrievable_keywords stays None).
                    if self._gate_unretrievable_groups:
                        self._log.error(
                            msg + " Aborting: this group is not retrievable within the "
                            "top K (gate_unretrievable_groups; always on for single tables)."
                        )
                        return self._assemble_result(
                            mode=mode,
                            kind=kind,
                            all_approved_executed=[],
                            all_approved_query_dicts={},
                            judge=None,
                            original_ids=set(),
                            columns_by_table=columns_by_table,
                            all_tokens={
                                "prompt_tokens": 0,
                                "completion_tokens": 0,
                                "total_tokens": 0,
                            },
                            all_errors=[msg],
                            last_model="",
                            total_time=0.0,
                            avg_cols=avg_cols,
                            status_override="unretrievable_group",
                        )
                    self._log.warning(
                        msg + " Proceeding without a verified keyword anchor "
                        "(gate_unretrievable_groups: false) — the reactive "
                        "keyword-searchability gate may still reject "
                        "individual plans later."
                    )

            # ── Retrieval contract ─────────────────────────────────────────
            # The window (K) and the majority a question is voted against —
            # see orqa.retrieval.gate. Built once per
            # table group, from the SAME plan_tables list above. Independent
            # of the keyword-suggestion anchor computed just above: that
            # anchor is the vocabulary a question is WRITTEN from (see
            # QuestionGeneratorAgent) — THIS contract is what actually gates
            # the question, deterministically, in the question stage
            # (gate.gate_question) before any plan exists.
            retrieval_contract: Optional[RetrievalContract] = None
            if self._retrieval_panel is not None and self._search_index is not None:
                retrieval_contract = build_contract(
                    plan_tables,
                    top_k_per_table=self._retrieval_contract_top_k_per_table,
                    max_top_k=self._retrieval_contract_max_top_k,
                    min_agreement=self._retrieval_contract_min_agreement,
                    single_table_top_k=self._retrieval_contract_single_table_top_k,
                )
                self._log.info(
                    "Retrieval contract: top_k=%d, min_agreement=%d"
                    % (retrieval_contract.top_k, retrieval_contract.min_agreement)
                )

            # ── Per-table single-table retrieval anchors (MULTI only) ──────
            # A pre-verified keyword combination that surfaces EACH table
            # ALONE at retrieval_contract_single_table_top_k, computed once
            # per run (pure local search over indexed vocabulary — no LLM
            # cost) from the SAME plan_tables list above, one single-element
            # search per table. Handed to the question stage as each table's
            # own anchor — table vocabulary only, independent of any specific
            # question's wording.
            single_table_anchors: dict[str, list[str]] = {}
            # Anchor terms a person would never type as written (see
            # anchors.is_speakable_term): the writer is told to say
            # what they mean, never to paste them.
            anchor_code_terms: dict[str, list[str]] = {}
            if mode == MULTI and self._search_index is not None:
                for t in plan_tables:
                    suggestion = per_table_suggestions.get(t["alias"]) or self._suggest_single(t)[0]
                    if suggestion["achieved"]:
                        single_table_anchors[t["alias"]] = suggestion["keywords"]
                        if suggestion.get("unspeakable_keywords"):
                            anchor_code_terms[t["alias"]] = list(suggestion["unspeakable_keywords"])
                    trace_event(
                        "table_anchors",
                        alias=t["alias"],
                        achieved=bool(suggestion.get("achieved")),
                        keywords=suggestion.get("keywords"),
                        ranks=suggestion.get("ranks"),
                        missing_tables=suggestion.get("missing_tables"),
                        unspeakable_keywords=suggestion.get("unspeakable_keywords"),
                    )
            elif self._search_index is not None and retrievable_keywords and len(aliases) == 1:
                codes = list((suggestion or {}).get("unspeakable_keywords") or [])
                if codes:
                    anchor_code_terms[next(iter(aliases))] = codes

            # ── Build the generation prompt ONCE after the loop ────────────
            # (Fixes the prompt-statefulness issue: descriptions are gathered
            # into local lists and formatted in a single call rather than
            # accumulated across the loop via mutable prompt state / reset().)
            metadata_list = self._normalize_metadata_list(metadata, len(infos))
            table_metadata = self._table_metadata_by_alias(metadata, aliases)
            base_prompt, table_schemas = self._build_generation_prompt(
                mode, kind, infos, aliases, match, dfs, metadata_list
            )

            # ── Phase 2a: batched table analysis (ONE LLM call) ────────────
            _t = time.perf_counter()
            analyses = self._analyzer.analyze_batch(
                dfs, aliases, metadata, self.languages
            )
            analysis_ms = (time.perf_counter() - _t) * 1000.0

            # Fold the table-analysis enrichment into the base prompt ONCE,
            # before the per-plan loop: it is identical for every plan in the
            # run, so keeping it in this shared prefix (instead of appending
            # it after each call's unique plan section, as the client used to)
            # lets the provider's prompt cache serve it on every generation
            # call after the first.
            base_prompt = self._client.enrich_prompt_with_table_analysis(
                base_prompt, analyses
            )

            # ── Phase 2a': question stage ──────────────────────────────────
            # Questions are written from the verified retrieval keywords and
            # approved — deterministic gate (leak check, then the retriever
            # panel), then the question judges — BEFORE a plan exists. Only
            # approved questions go on to planning, frozen; a run with none
            # approved stops here with its own status, having spent no
            # planning or code-generation tokens on it.
            _t = time.perf_counter()
            question_session = self._prepare_question_stage(
                mode=mode,
                analyses=analyses,
                aliases=aliases,
                match=match,
                involved_cols=involved_cols,
                stats=stats,
                dfs=dfs,
                table_metadata=table_metadata,
                retrieval_contract=retrieval_contract,
                retrievable_keywords=retrievable_keywords,
                single_table_anchors=single_table_anchors,
                anchor_code_terms=anchor_code_terms,
            )
            stage_result = question_session.run(tiers_for(self.num_query_plans))
            question_stage_ms = (time.perf_counter() - _t) * 1000.0
            question_usage = stage_result.usage
            question_feedback = stage_result.feedback
            if stage_result.abort_status:
                return self._assemble_result(
                    mode=mode,
                    kind=kind,
                    all_approved_executed=[],
                    all_approved_query_dicts={},
                    judge=None,
                    original_ids=set(),
                    columns_by_table=columns_by_table,
                    all_tokens=question_usage,
                    all_errors=[
                        "The question stage approved no question "
                        f"(status: {stage_result.abort_status})."
                    ],
                    last_model="",
                    total_time=0.0,
                    avg_cols=avg_cols,
                    timings_ms={"analysis": analysis_ms, "question_stage": question_stage_ms},
                    status_override=stage_result.abort_status,
                    question_feedback=question_feedback,
                )
            approved_questions = list(stage_result.approved)

            # ── Phase 2b: structured planning — one plan per question ──────
            # ``plan_batch`` plans every approved question in one LLM call.
            # The question and its keywords are pinned onto each plan (never
            # trusted to the model), so what the planner returns is steps,
            # per-table roles and the result declaration.
            _t = time.perf_counter()
            plans = self._planner.plan_batch(
                analyses,
                aliases,
                match,
                involved_cols,
                stats,
                self.languages,
                dfs=dfs,
                table_metadata=table_metadata,
                questions=self._questions_for_planning(approved_questions),
            )
            planning_ms = (time.perf_counter() - _t) * 1000.0
            self._trace_plans("initial", approved_questions, plans)

            # Log every produced plan (question, ordered steps) before the
            # judge loop touches them.
            for plan_item in plans:
                self._log.query_plan(plan_item.model_dump())

            all_tokens = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
            self._accumulate_tokens(all_tokens, question_usage)
            all_errors: list = []
            last_model = ""
            generation_ms = 0.0
            pending_queries: list = []

            # ── Phase 2b': plan judge loop (majority voting + correction) ──
            # Each plan is voted on by the configured small-model panel before
            # any code is generated for it. A rejected plan is revised by the
            # planner against the panel's feedback and re-judged, up to
            # MAX_PLAN_CORRECTIONS rounds; only then is it given up on. The
            # full attempt history is preserved under the run's
            # `plan_feedback`, so generation effort is only spent on plans the
            # panel approved.
            plan_feedback: list = []
            plan_judging_ms = 0.0
            plan_abort_status: Optional[str] = None
            # Every judged plan's own attempts, keyed by id(plan object) —
            # see _judge_plans's Returns doc. Threaded down to _assemble_result
            # so each approved/failed query can carry the SPECIFIC plan
            # judging history that produced it, alongside plan_by_client_id.
            plan_attempts_by_id: dict = {}
            if plans and self._plan_panel.is_configured:
                _t = time.perf_counter()
                plans, plan_feedback, panel_usage, plan_abort_status, plan_attempts_by_id = (
                    self._judge_plans(
                        plans, analyses, aliases, stats,
                        match=match, involved_cols=involved_cols, dfs=dfs,
                        table_metadata=table_metadata,
                    )
                )
                plan_judging_ms = (time.perf_counter() - _t) * 1000.0
                self._accumulate_tokens(all_tokens, panel_usage)

            # ── Phase 2b'': replan questions that ended without a plan ─────
            # A question the planner could not plan, or whose plan the judges
            # rejected after every correction, is sent back to the question
            # stage ONCE with the reason, rewritten under the same gates, and
            # planned again — instead of silently costing the run a question.
            replan_ms = 0.0
            if self._max_question_replans > 0:
                _t = time.perf_counter()
                (
                    plans, plan_feedback, plan_attempts_by_id, plan_abort_status, replan_usage,
                ) = self._replan_unplannable(
                    session=question_session,
                    approved=approved_questions,
                    plans=plans,
                    plan_feedback=plan_feedback,
                    plan_attempts_by_id=plan_attempts_by_id,
                    plan_abort_status=plan_abort_status,
                    question_feedback=question_feedback,
                    analyses=analyses, aliases=aliases, match=match,
                    involved_cols=involved_cols, stats=stats, dfs=dfs,
                    table_metadata=table_metadata,
                )
                replan_ms = (time.perf_counter() - _t) * 1000.0
                self._accumulate_tokens(all_tokens, replan_usage)
            # Per-query lookup so assembly (Phase 4) can attach the SPECIFIC
            # plan that produced each query, rather than one plan for the
            # whole run. Keyed by the opaque client_id the generator assigns
            # (survives the validator/judge loop and stays on the query dict
            # through to the approved result).
            plan_by_client_id: dict = {}

            for plan_idx, plan_item in enumerate(plans, start=1):
                # ── Phase 2c: code generation for this plan (client_id
                # contract). NOTE (seam for the full generator migration):
                # GenerationCoordinator augments ``base_prompt`` (via
                # build_generation_prompt) with this plan's steps/statistics,
                # enforces the client_id contract, then delegates the actual
                # completion to the legacy generation client. The client still performs its
                # own internal analysis/planning today; migrating generation
                # fully off that path is tracked separately and is out of
                # scope here. The unified pipeline performs the single batched
                # analysis and the multi-plan planning above.
                def _generate_fn(built_prompt: str, _plan=plan_item):
                    return self._client.complete(
                        built_prompt,
                        dfs,
                        aliases,
                        typology=kind,
                        involved_cols=involved_cols,
                        matches=match,
                        metadata=metadata,
                        languages=self.languages,
                        # Reuse THIS plan (not a fresh one) — skips the legacy
                        # client's own redundant query-planner LLM call, which
                        # would otherwise run once per plan in the batch and
                        # inject a second, competing plan into the prompt
                        # alongside the one GenerationCoordinator already added.
                        precomputed_plan=_plan.model_dump(),
                    )

                start = time.perf_counter()
                query_set, tokens, errors, model = self._generator.generate(
                    base_prompt,
                    _generate_fn,
                    plan=plan_item,
                    stats=stats,
                )
                generation_ms += (time.perf_counter() - start) * 1000.0

                self._accumulate_tokens(all_tokens, tokens)
                all_errors.extend(errors or [])
                last_model = model or last_model

                plan_queries = query_set.get("queries", []) or []
                trace_event(
                    "code_generated",
                    plan_index=plan_idx,
                    plans=len(plans),
                    question=getattr(plan_item, "question", ""),
                    model=model,
                    tokens=tokens,
                    errors=list(errors or []),
                    queries=[
                        {k: q.get(k) for k in ("id", "client_id", "question", "code")}
                        for q in plan_queries if isinstance(q, dict)
                    ],
                )
                if not plan_queries:
                    reason = "; ".join(errors) if errors else "no errors reported by the generation client"
                    self._log.warning(
                        f"Plan {plan_idx}/{len(plans)} (\"{plan_item.question}\") "
                        f"produced 0 queries — dropped silently otherwise. Reason: {reason}"
                    )
                for q in plan_queries:
                    client_id = q.get("client_id") if isinstance(q, dict) else None
                    if client_id:
                        plan_by_client_id[client_id] = plan_item
                pending_queries.extend(plan_queries)

            total_time = generation_ms / 1000.0

            # Per-phase timings accumulated across the run (Requirement 21.3).
            timings_ms: dict = {
                "analysis": analysis_ms,
                "question_stage": question_stage_ms,
                "replanning": replan_ms,
                "planning": planning_ms,
                "plan_judging": plan_judging_ms,
                "generation": generation_ms,
                "validation": 0.0,
                "judging": 0.0,
            }

            self._log.step1_generated(pending_queries)

            if not pending_queries:
                return self._assemble_result(
                    mode=mode,
                    kind=kind,
                    all_approved_executed=[],
                    all_approved_query_dicts={},
                    judge=None,
                    original_ids=set(),
                    columns_by_table=columns_by_table,
                    all_tokens=all_tokens,
                    all_errors=all_errors,
                    last_model=last_model,
                    total_time=total_time,
                    avg_cols=avg_cols,
                    plan=plans[0] if plans else None,
                    plan_by_client_id=plan_by_client_id,
                    plan_attempts_by_id=plan_attempts_by_id,
                    timings_ms=timings_ms,
                    plan_feedback=plan_feedback,
                    status_override=plan_abort_status,
                    question_feedback=question_feedback,
                )

            original_ids = {str(q.get("id")) for q in pending_queries}

            # ── Phase 3: validator-to-judge loop ───────────────────────────
            executor = QueryExecutor(
                datasets_path=Path(dataset_paths[0]).parent,
                extension=Path(dataset_paths[0]).suffix.lstrip("."),
            )
            entry = {"tables": aliases}
            # Code execution — static validation AND the code judge — runs
            # against every ROW of each table (only utils.clean_columns
            # applied), so an aggregate/join is never approved on a truncated
            # row slice and then found wrong at benchmark time.
            #
            # COLUMNS are clamped to the per-table allow list: exactly the
            # columns the Phase-1 view exposed to analysis / statistics /
            # planning / generation (``dfs[idx].columns`` — the involved
            # columns plus the file-order fill up to ``max_cols``). This is a
            # SUPERSET of each query's declared ``columns_involved``, so it
            # does not reintroduce the "execute on a columns_involved-sliced
            # frame" bug QueryExecutor's docstring warns about — a query may
            # still freely use any column it was shown. What it can no longer
            # do is reach a real-but-UNSHOWN column: a hallucinated / confused
            # name now lands as a KeyError -> correction instead of silently
            # resolving to unvetted data. Derived columns are created by the
            # generated code at runtime, not loaded, so they are unaffected.
            execution_dataframes = _execution_frames(aliases, dfs, max_rows, executor)
            prepared_dataframes = execution_dataframes
            execution_dfs = [execution_dataframes[a] for a in aliases]
            # Divergence: set the judge single_table flag in single mode (Req 1.5).
            judge = JudgementResponseAgent(
                self.config_path,
                kind,
                executor,
                entry,
                single_table=(mode == SINGLE),
                dataframes=prepared_dataframes,
                code_judge_count=self._code_judge_count,
            )

            (
                all_approved_executed,
                all_approved_query_dicts,
                loop_time,
                loop_timings,
                failed_queries,
                empty_result_pending,
            ) = self._validator_judge_loop(
                pending_queries=pending_queries,
                dfs=execution_dfs,
                aliases=aliases,
                table_schemas=table_schemas,
                # Rendered once per run so every correction prompt carries the
                # same bytes (a shared cacheable prefix across the concurrent
                # one-query correction calls).
                column_statistics=render_column_statistics(stats),
                judge=judge,
                all_tokens=all_tokens,
                all_errors=all_errors,
                plan_by_client_id=plan_by_client_id,
            )
            total_time += loop_time
            timings_ms["validation"] = loop_timings.get("validation", 0.0)
            timings_ms["judging"] = loop_timings.get("judging", 0.0)

            # ── Phase 3b: empty-result plan-level retry ────────────────────
            # A query the code panel found PLAN-COMPLIANT but that executed
            # to an EMPTY result (0 rows) is usually a plan-level symptom,
            # not a code bug — escalate it back to plan revision instead of
            # the normal code-correction loop. `empty_result_pending` is the
            # explicit, vote-driven signal from _validator_judge_loop
            # (plan_compliance_approval true, present_result_approval false);
            # _retry_empty_results also defensively re-scans
            # all_approved_executed for any 0-row result that still slipped
            # through as fully approved (belt-and-suspenders, see its
            # docstring). One retry per query; still empty (or the revised
            # plan can't be re-approved) -> permanently failed.
            all_approved_executed, all_approved_query_dicts, failed_queries = (
                self._retry_empty_results(
                    all_approved_executed, all_approved_query_dicts, failed_queries,
                    empty_result_pending,
                    plan_by_client_id, plan_feedback, plan_attempts_by_id,
                    analyses, aliases, stats, match, involved_cols, dfs,
                    base_prompt, kind,
                    metadata, judge, all_tokens, all_errors,
                )
            )

            # ── Phase 4: final assembly ────────────────────────────────────
            return self._assemble_result(
                mode=mode,
                kind=kind,
                all_approved_executed=all_approved_executed,
                all_approved_query_dicts=all_approved_query_dicts,
                judge=judge,
                original_ids=original_ids,
                columns_by_table=columns_by_table,
                all_tokens=all_tokens,
                all_errors=all_errors,
                last_model=last_model,
                total_time=total_time,
                avg_cols=avg_cols,
                plan=plans[0] if plans else None,
                plan_by_client_id=plan_by_client_id,
                plan_attempts_by_id=plan_attempts_by_id,
                timings_ms=timings_ms,
                failed_queries=failed_queries,
                plan_feedback=plan_feedback,
                question_feedback=question_feedback,
            )

        except FileNotFoundError as exc:
            logger.error("Dataset not found: %s", exc)
            raise
        except memory_guard.InsufficientMemoryError:
            raise  # the caller reports it in one line
        except Exception:
            logger.exception("Unified statement generation failed")
            raise

    # ------------------------------------------------------------------
    # Phase helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _normalize_metadata_list(metadata: Any, n: int) -> list:
        """Coerce ``metadata`` into a per-table list of length >= ``n``.

        Accepts a list (already per-table), ``None``, or a single mapping to be
        broadcast. Missing entries default to an empty dict so per-index access
        stays safe when building the prompt.
        """
        if metadata is None:
            return [{} for _ in range(n)]
        if isinstance(metadata, list):
            out = list(metadata)
        else:
            # A single metadata mapping (single-table run) — broadcast it.
            out = [metadata for _ in range(n)]
        if len(out) < n:
            out = out + [{} for _ in range(n - len(out))]
        return out

    def _table_metadata_by_alias(self, metadata: Any, aliases: dict) -> dict:
        """Each alias's portal metadata (see ``table_analyzer.portal_metadata``),
        shown next to the analyses to the planner and the plan judges."""
        metadata_list = self._normalize_metadata_list(metadata, len(aliases))
        return {
            alias: portal_metadata(entry or {})
            for alias, entry in zip(aliases, metadata_list)
        }

    def _build_generation_prompt(
        self,
        mode: str,
        kind: str,
        infos: list,
        aliases: dict,
        match,
        dfs: list,
        metadata_list: list,
    ) -> tuple[str, str]:
        """Build the base generation prompt exactly once, after the dataset loop.

        Rather than calling the legacy ``prompt.update()`` inside the per-dataset
        loop (which mutates and accumulates prompt state across iterations), this
        gathers each table's description blocks into local lists and formats the
        prompt in a single ``_update`` call. This removes the reliance on
        ``prompt.reset()`` and mutable accumulation flagged in the design.

        Returns:
            ``(base_prompt, table_schemas)`` where ``table_schemas`` is the light
            per-table schema block the validator consumes (matching the legacy
            ``_light_datasets_descriptions`` it was passed).
        """
        is_single = mode == SINGLE
        if kind == "PANDAS":
            prompt = SingleTablePandasPrompt() if is_single else PandasStatementGenerationPrompt()
        else:
            prompt = SingleTableSQLPrompt() if is_single else SQLStatementGenerationPrompt()

        full_blocks: list = []
        light_blocks: list = []

        for idx, info in enumerate(infos):
            df = dfs[idx]
            alias_key = f"Table_{idx}"
            columns_for_prompt = "".join(
                f"\n- {col} ({df[col].dtype})" for col in df.columns
            )
            # Projected, not raw: the whole portal record would carry ids,
            # URLs, timestamps, `format` and every empty field, plus a
            # `columns` list duplicating the Column Details this same
            # template prints right below it (see prompt_metadata).
            metadata_i = prompt_metadata(
                metadata_list[idx] if idx < len(metadata_list) else {}
            )

            full_blocks.append(
                DatasetDescription().update(
                    # The alias, not the file stem (the portal's dataset and
                    # resource ids): the queries refer to the table by alias.
                    alias_key,
                    info["num_rows"],
                    info["num_columns"],
                    metadata_i,
                    # The Column Statistics block appended to this prompt
                    # (build_generation_prompt) already gives every column's
                    # type, nulls and distinct count; repeating them here only
                    # costs tokens and can disagree with its typing.
                    "(dtypes, nulls and distinct counts: see ### Column Statistics below)",
                    info["sample_data"],
                )
            )
            # Single mode carries no match constraint in the light description.
            light_blocks.append(
                LightDatasetDescription().update(
                    alias_key,
                    columns_for_prompt,
                    info["sample_data"],
                    "" if is_single else match,
                )
            )

        # Assign the accumulated descriptions ONCE (no per-iteration mutation).
        # The prompt lists the alias NAMES only: the values of `aliases` are the
        # tables' file stems — the portal's dataset and resource ids — which say
        # nothing about the data, and the queries refer to a table by alias.
        prompt._datasets_descriptions = "".join(f"\n{b}" for b in full_blocks)
        prompt._light_datasets_descriptions = "".join(f"\n{b}" for b in light_blocks)

        if is_single:
            base_prompt = prompt._update(
                table=prompt._datasets_descriptions,
                languages=self.languages,
                alias=json.dumps(list(aliases), indent=2),
            )
        else:
            base_prompt = prompt._update(
                table=prompt._datasets_descriptions,
                matches=match,
                languages=self.languages,
                aliases=json.dumps(list(aliases), indent=2),
            )

        return base_prompt, prompt._light_datasets_descriptions

    # ------------------------------------------------------------------
    # Plan judge panel (majority voting)
    # ------------------------------------------------------------------

    def _run_question_stage(self, **kwargs) -> QuestionStageResult:
        """Write and approve this run's questions — see
        :meth:`_prepare_question_stage` for the arguments."""
        return self._prepare_question_stage(**kwargs).run(tiers_for(self.num_query_plans))

    def _prepare_question_stage(
        self,
        *,
        mode: str,
        analyses: list,
        aliases: dict,
        match: Any,
        involved_cols: Optional[dict],
        stats: list,
        dfs: list,
        table_metadata: Optional[dict],
        retrieval_contract: Optional[RetrievalContract],
        retrievable_keywords: Optional[list[str]],
        single_table_anchors: Optional[dict],
        anchor_code_terms: Optional[dict] = None,
    ) -> QuestionStageSession:
        """Build this run's question stage and everything it runs on — see
        ``QuestionStage``. The returned session both runs the stage and
        rewrites questions later (``_replan_unplannable``).

        The anchor each question is built from is the verified keyword search
        run before any LLM call (see ``suggest_retrievable_keywords``): for
        one table, the group anchor computed in ``_run``; for a multi-table
        group, one anchor PER TABLE (``single_table_anchors``). A multi-table question
        is then gated per table (a lexical gate with one keyword check per
        table — does the question contain words that find it within
        ``retrieval_contract_top_k_per_table``? — counted as ONE vote next to
        the semantic and hybrid retrievers, see ``gate.
        _question_terms_vote``) rather than as one search that must surface
        every table together — the searcher refines its query step by step,
        so what the question owes it is each table's vocabulary, not a single
        query that finds them all.
        """
        alias_list = list(aliases)
        multi = mode == MULTI and len(alias_list) > 1
        if multi:
            anchors = {
                alias: list((single_table_anchors or {}).get(alias) or [])
                for alias in alias_list
            }
            anchors = {alias: terms for alias, terms in anchors.items() if terms}
        else:
            anchors = (
                {alias_list[0]: list(retrievable_keywords)}
                if retrievable_keywords and alias_list else {}
            )
        # Each table's identity (dated span of its rows, file name, publisher,
        # distinguishing words) is computed once and shown to BOTH the writer
        # (TABLE IDENTITY block) and the judge (`identity` in the payload), so
        # the two read the same periods.
        identities = table_identities(list(aliases), list(dfs or []), table_metadata)
        context = self._planner.question_context(
            analyses, aliases, match, involved_cols, stats, self.languages,
            dfs=dfs, table_metadata=table_metadata, identities=identities,
        )
        tables_context = build_question_tables_context(
            aliases, analyses, table_metadata, stats, dfs, identities=identities
        )

        # Every header a question could copy: the columns the writer was shown
        # plus the loaded tables' own (the two can differ by the column budget).
        headers = list(dict.fromkeys(
            [str(c.column) for table in stats for c in table.columns]
            + [str(c) for df in (dfs or []) for c in getattr(df, "columns", [])]
        ))

        def leak_check(question: str) -> Optional[str]:
            return (
                _question_leaks_implementation(question)
                or _question_copies_column_header(question, headers)
            )

        stage = QuestionStage(
            self._question_generator,
            self._question_judge,
            QuestionJudgePrompt().update(),
            self._retrieval_panel,
            max_corrections=self._max_question_corrections,
            per_table_top_k=self._retrieval_contract_top_k_per_table if multi else None,
            leak_check=leak_check,
            judge_kwargs={"max_tokens": JUDGE_MAX_TOKENS},
            log=self._log,
        )
        return QuestionStageSession(
            stage=stage,
            context=context,
            tables_context=tables_context,
            anchors=anchors,
            contract=retrieval_contract,
            code_terms={a: t for a, t in (anchor_code_terms or {}).items() if a in anchors},
        )

    @staticmethod
    def _trace_plans(phase: str, questions: list, plans: list) -> None:
        """A ``plans`` trace event: the approved questions handed to the
        planner, the plans it returned, and the questions it returned no plan
        for (the planner dropping a question is a failure of its own)."""
        planned = {getattr(p, "question", "") for p in plans}
        trace_event(
            "plans",
            phase=phase,
            questions=[q.get("question") for q in questions],
            unplanned=[q.get("question") for q in questions if q.get("question") not in planned],
            plans=[p.model_dump() if hasattr(p, "model_dump") else p for p in plans],
        )

    @staticmethod
    def _questions_for_planning(approved: list) -> list[dict]:
        """What the planner is given for each approved question: its text, its
        keywords and its slot's tier. The tier — the difficulty the question
        judge held the question to — becomes the plan's ``difficulty`` (see
        ``QueryPlanner._pin_question``); nothing on the plan side estimates it."""
        return [
            {
                "question": q["question"],
                "question_keywords": q["question_keywords"],
                "difficulty": q["tier"],
            }
            for q in approved
        ]

    def _replan_unplannable(
        self,
        *,
        session: QuestionStageSession,
        approved: list,
        plans: list,
        plan_feedback: list,
        plan_attempts_by_id: dict,
        plan_abort_status: Optional[str],
        question_feedback: list,
        analyses: list,
        aliases: dict,
        match: Any,
        involved_cols: Optional[dict],
        stats: list,
        dfs: list,
        table_metadata: Optional[dict],
    ) -> tuple[list, list, dict, Optional[str], dict]:
        """Send approved questions that ended with no approved plan back to
        the question stage, then plan the rewrites.

        A question is *unplannable* when no surviving plan carries its text:
        the planner returned nothing for it, or its plan was rejected by the
        plan judges after every correction (a table it was meant to need
        judged unneeded, steps that never matched it, ...). Each such
        question is rewritten by ``QuestionStage.rewrite`` — same generator,
        same gates — from the reason, planned, judged, and merged in. Bounded
        by ``max_question_replans`` (default 1); a rewrite that fails its
        gates or planning again is dropped, as it would have been before.

        A run that would have ended as ``unjustifiable_group`` (every plan
        rejected for an unneeded table) is no longer aborted when a rewrite
        produces an approved plan.

        Returns ``(plans, plan_feedback, plan_attempts_by_id,
        plan_abort_status, usage)``; ``question_feedback`` is updated in
        place with a ``replans`` record on each slot that was rewritten.
        """
        usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
        plan_feedback = list(plan_feedback)
        plan_attempts_by_id = dict(plan_attempts_by_id)
        current = {q["slot"]: q for q in approved}

        for _ in range(self._max_question_replans):
            surviving = {getattr(p, "question", "") for p in plans}
            lost = [q for q in current.values() if q["question"] not in surviving]
            if not lost:
                break
            self._log.warning(
                f"{len(lost)} approved question(s) ended with no approved plan — "
                "rewriting once and planning again."
            )
            requests = [
                {
                    "slot": q["slot"],
                    "tier": q["tier"],
                    "anchors": q.get("anchors") or {},
                    "previous_question": q["question"],
                    "feedback": self._unplannable_feedback(q["question"], plan_feedback),
                }
                for q in lost
            ]
            trace_event("question_rewrite", requests=requests)
            rewritten = session.rewrite(requests)
            self._accumulate_tokens(usage, rewritten.usage)
            self._record_replans(question_feedback, requests, rewritten)
            if not rewritten.approved:
                break

            new_questions = self._questions_for_planning(rewritten.approved)
            new_plans = self._planner.plan_batch(
                analyses, aliases, match, involved_cols, stats, self.languages,
                dfs=dfs,
                table_metadata=table_metadata,
                questions=new_questions,
            )
            self._trace_plans("rewrite", rewritten.approved, new_plans)
            if new_plans and self._plan_panel.is_configured:
                new_plans, fb, panel_usage, _abort, attempts = self._judge_plans(
                    new_plans, analyses, aliases, stats,
                    match=match, involved_cols=involved_cols, dfs=dfs,
                    table_metadata=table_metadata,
                )
                plan_feedback.extend(fb)
                plan_attempts_by_id.update(attempts)
                self._accumulate_tokens(usage, panel_usage)
            for q in rewritten.approved:
                current[q["slot"]] = q
            plans = [*plans, *new_plans]
            if plans:
                plan_abort_status = None
        return plans, plan_feedback, plan_attempts_by_id, plan_abort_status, usage

    @staticmethod
    def _unplannable_feedback(question: str, plan_feedback: list) -> str:
        """Why ``question`` ended without a plan, as feedback for its rewrite."""
        entry = next(
            (e for e in reversed(plan_feedback) if e.get("question") == question), None
        )
        if entry is None:
            return (
                "The planner could not build a valid plan for this question from "
                "these tables. Ask for something the columns and sample rows can "
                "answer more directly, keeping every anchor term."
            )
        last = (entry.get("attempts") or [{}])[-1]
        parts = ["Its plan was rejected by the plan judges after every correction round."]
        if entry.get("rejected_for_unjustified_tables"):
            parts.append(
                "At least one table was judged NOT needed to answer it — reframe "
                "the question so every table is genuinely required."
            )
        if last.get("feedback"):
            parts.append(f"Last judge feedback: {last['feedback']}")
        if last.get("suggestions"):
            parts.append(f"Suggestions: {last['suggestions']}")
        return " ".join(parts)

    @staticmethod
    def _record_replans(question_feedback: list, requests: list, rewritten) -> None:
        """Attach each rewrite's outcome to the slot it replaced."""
        by_slot = {entry["slot"]: entry for entry in question_feedback}
        reasons = {r["slot"]: r["feedback"] for r in requests}
        for entry in rewritten.feedback:
            original = by_slot.get(entry["slot"])
            if original is None:
                continue
            original.setdefault("replans", []).append(
                {
                    "reason": reasons.get(entry["slot"], ""),
                    "approved": entry["approved"],
                    "question": entry["question"],
                    "anchors": entry["anchors"],
                    "attempts": entry["attempts"],
                }
            )

    def _judge_plans(
        self,
        plans: list,
        analyses: list,
        aliases: dict,
        stats: list,
        match: Any = None,
        involved_cols: Optional[dict] = None,
        dfs: Optional[list] = None,
        table_metadata: Optional[dict] = None,
    ) -> tuple[list, list, dict, Optional[str], dict]:
        """Plan judge loop: layered majority vote, then correct-and-re-judge.

        Every plan's question was written and approved by the question stage
        (see ``QuestionStage``) before the plan existed, and is FROZEN here:
        it is neither voted on nor re-measured for retrievability, and no
        feedback ever asks the planner to reword it. A rejection is fixed in
        the steps, a table's ``reason`` or the result declaration.

        Each plan is sent (with the table analyses and per-table columns as
        context) to every judge in ``judge_profiles.plan``. Every judge casts
        FOUR independent votes — ``plan_approval`` (the steps produce exactly
        what the question asks), ``table_usage_approval`` (every table's
        role is justified), ``expected_result_approval`` (the declared
        result is the natural conclusion of the steps and accounts for every
        analysis the plan performs) and ``metric_combination_approval`` —
        and each layer is majority-aggregated on its own; the plan passes
        only when EVERY layer majority approves (see
        ``JudgePanel._aggregate``). A rejected plan is NOT dropped
        immediately: the panel's aggregated feedback/suggestions are handed
        back to the planner (:meth:`QueryPlanner.revise_plan`), and the
        revised plan is re-judged — up to ``MAX_PLAN_CORRECTIONS`` correction
        rounds per plan. Only a plan still rejected after its last round is
        given up on.

        Every attempt (plan as judged, verdict, per-judge votes) is recorded
        under the run's ``plan_feedback`` so the whole correction history
        stays traceable.

        A run is normally never left with zero plans: if every plan exhausts
        its corrections, the one whose final round drew the most approve votes
        is kept (flagged ``kept_as_fallback``). There is one dead-end
        exception where zero plans are kept on purpose — TABLE-DRIVEN: when
        every plan's final table-usage layer was majority-rejected (the panel
        found a table no question can justify), no amount of code generation
        can succeed — the validator forces every table into the code while
        the judges reject the forced join — so the run aborts with
        ``abort_status = "unjustifiable_group"``.

        Returns:
            ``(approved_plans, plan_feedback, usage_total, abort_status,
            plan_attempts_by_id)`` where ``abort_status`` is ``None``
            normally and ``"unjustifiable_group"`` on the table-driven dead
            end above, and ``plan_attempts_by_id`` maps ``id(plan_object)``
            (for every plan object that ends up in ``approved_plans``,
            including the fallback-kept one) to that plan's own ``attempts``
            list — so a caller holding a plan object (e.g. via
            ``plan_by_client_id``) can look up exactly which judging rounds
            produced it, keyed by object identity rather than a positional
            index that shifts whenever a plan is dropped.
        """
        # Built once — identical for every plan/attempt in this run.
        plan_judge_instructions = PlanJudgementPrompt().update()
        # Scope/breakdown facts per table, also computed once: the analyses'
        # descriptions can claim a narrower scope than the table has.
        table_facts = {
            alias: render_table_facts(df).splitlines()
            for alias, df in zip(aliases, dfs or [])
        }

        usage_total = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
        plan_feedback: list = []
        approved_plans: list = []
        scored: list = []
        # Every plan's own attempts, keyed by id(plan object) — see Returns.
        plan_attempts_by_id: dict = {}
        # Whether each plan's FINAL rejection was table-driven (see docstring).
        table_driven_rejections: list = []

        for plan_idx, plan in enumerate(plans, start=1):
            current = plan
            attempts: list = []
            approved = False
            last_panel: dict = {}
            last_judgment: dict = {}

            for attempt in range(1 + MAX_PLAN_CORRECTIONS):
                self._log.plan_judge_attempt(
                    plan_idx, len(plans), attempt + 1, 1 + MAX_PLAN_CORRECTIONS,
                    getattr(current, "question", ""),
                )
                payload = self._build_plan_judge_payload(
                    current, analyses, aliases, stats, table_facts, table_metadata,
                )
                # max_tokens mirrors the code panel's cap: without it the plan
                # judges run on the provider's default, and a reasoning model
                # (gemini-2.5-flash) that thinks past that cap returns no
                # message at all (see JUDGE_MAX_TOKENS in agent.py).
                judgment, usage = self._plan_panel.evaluate(
                    plan_judge_instructions, payload, max_tokens=JUDGE_MAX_TOKENS
                )
                self._accumulate_tokens(usage_total, usage)

                last_panel = judgment.get("panel", {})
                last_judgment = judgment
                approved = bool(judgment.get("approved", False))
                # Named layers a human reviewer can see at a glance without
                # opening every judge's full check text (see
                # _summarize_judge_outcome).
                failed_layers = [
                    label
                    for field, label in (
                        ("plan_approval", "plan"),
                        ("table_usage_approval", "tables"),
                        ("expected_result_approval", "expected-result"),
                        ("metric_combination_approval", "combination"),
                    )
                    if judgment.get(field) is False
                ]
                attempts.append(
                    {
                        # Scannable first: what happened, in one line, before
                        # the full plan/panel detail below.
                        "attempt": attempt + 1,
                        "approved": approved,
                        "summary": self._summarize_judge_outcome(
                            "approved" if approved else "rejected",
                            last_panel, failed_layers=failed_layers,
                        ),
                        "question": getattr(current, "question", ""),
                        "feedback": judgment.get("feedback", ""),
                        "suggestions": judgment.get("suggestions", ""),
                        # Per-layer majority results (see JudgePanel vote_fields).
                        "plan_approval": judgment.get("plan_approval"),
                        "table_usage_approval": judgment.get("table_usage_approval"),
                        "expected_result_approval": judgment.get("expected_result_approval"),
                        "metric_combination_approval": judgment.get("metric_combination_approval"),
                        # The exact plan version judged THIS round — captured
                        # before any revision below reassigns `current`, so a
                        # rejected round's proposal is preserved even after
                        # the planner rewrites it for the next attempt.
                        "proposed_plan": (
                            current.model_dump() if hasattr(current, "model_dump")
                            else current
                        ),
                        "panel": last_panel,
                    }
                )
                trace_event("plan_judge_attempt", **{
                    "plan_index": plan_idx,
                    "plans": len(plans),
                    "max_attempts": 1 + MAX_PLAN_CORRECTIONS,
                    "failed_layers": failed_layers,
                    "unjustified_tables": judgment.get("unjustified_tables"),
                    **attempts[-1],
                })

                # Every judge's vote, feedback and suggestion for this attempt.
                self._log.panel_votes(last_panel, level=1)
                self._log.plan_verdict(approved, getattr(current, "question", ""))

                if approved or attempt >= MAX_PLAN_CORRECTIONS:
                    break

                # Hand the panel's feedback back to the planner for a
                # revision, with per-layer directives: each failed layer names
                # the exact artifact the planner must change, so the revision
                # doesn't churn the parts the panel already accepted.
                feedback_text = judgment.get("feedback", "")
                suggestions = judgment.get("suggestions", "")
                if suggestions:
                    feedback_text = f"{feedback_text}\nSuggestions: {suggestions}"
                # A failed table-usage layer has exactly one legal fix — what
                # the plan says about the table, never the table set (the
                # generated code is required to use every table) and never
                # the question (it is frozen).
                if judgment.get("table_usage_approval") is False:
                    flagged = ", ".join(judgment.get("unjustified_tables") or [])
                    feedback_text += (
                        "\nTable usage was rejected"
                        + (f" for: {flagged}" if flagged else "")
                        + ". The question is fixed: rewrite that "
                        "table's `reason` and the steps so its role "
                        "is concrete and the answer genuinely depends "
                        "on it — do NOT drop or ignore any table and "
                        "do NOT change the question."
                    )
                # A failed result layer means the declared result is not the
                # coherent conclusion of the steps — either the shape
                # contradicts the question/steps, or the steps compute
                # something the declaration never accounts for (the case the
                # retired convergence layer used to own).
                if judgment.get("expected_result_approval") is False:
                    feedback_text += (
                        "\nThe declared result was rejected. Either: (a) set "
                        "expected_result_type to the shape the question "
                        "actually asks for (number/boolean/text/list/table) "
                        "and make expected_result_description concretely "
                        "describe that result — the declared type is "
                        "mechanically enforced against the executed result "
                        "downstream, so it must be right; or (b) the steps "
                        "compute a result the declaration never accounts "
                        "for — every analysis the plan performs must land in "
                        "the declared result. Fix that by folding it in (a "
                        "join/union on a shared key, a correlation, a "
                        "comparison or ranking across the branches, or a "
                        "final step reporting on both together — no "
                        "mechanism is mandatory), by widening the "
                        "declaration to honestly cover both, or by dropping "
                        "the step that earns nothing. Never drop a branch, "
                        "and never reword the question instead of fixing the "
                        "steps or the declaration."
                    )
                # NOTE: there is deliberately no difficulty directive here:
                # difficulty is the slot's target, judged on the QUESTION, and
                # is pinned onto the plan (QueryPlanner._pin_question).
                # NOTE: no convergence directive here either. Branches left
                # uncombined ARE a declared result that fails to account for
                # every analysis, so the expected-result directive above
                # owns that case — see PlanJudgment's docstring.
                # A failed metric-combination layer means a step blends
                # figures from 2+ tables into one value in a way that
                # isn't dimensionally sound — the fix is in HOW the
                # figures combine (separate columns, or a ratio/rate),
                # never in dropping a table (that's table_usage's job).
                if judgment.get("metric_combination_approval") is False:
                    feedback_text += (
                        "\nMetric combination was rejected: a step sums or "
                        "otherwise arithmetically blends raw figures from "
                        "different tables that are on incommensurate units/"
                        "scales, or folds different time periods' figures "
                        "into one undifferentiated total. Report the "
                        "components as separate columns instead of summing "
                        "them, or replace the additive combination with a "
                        "dimensionally-sound rate/ratio/normalized index. "
                        "Comparing figures across time periods is fine when "
                        "that comparison is the point — only collapsing them "
                        "into one opaque sum is not."
                    )
                revised, rev_usage = self._planner.revise_plan(
                    current,
                    feedback_text,
                    analyses,
                    aliases,
                    match,
                    involved_cols,
                    stats,
                    self.languages,
                    dfs=dfs,
                    table_metadata=table_metadata,
                )
                self._accumulate_tokens(usage_total, rev_usage)
                if revised is None:
                    self._log.warning(
                        f"Plan {plan_idx}: revision failed structural validation "
                        "after every re-request — stopping the correction loop for this plan."
                    )
                    break
                self._log.plan_revised(
                    getattr(current, "question", ""),
                    getattr(revised, "question", ""),
                )
                self._log.query_plan(revised.model_dump())
                current = revised

            # Table-driven when the table-usage layer's MAJORITY failed on
            # the final attempt (authoritative, from the layered vote); the
            # votes-based fallback only covers a panel without vote_fields.
            if "table_usage_approval" in last_judgment:
                table_driven = (
                    not approved
                    and last_judgment.get("table_usage_approval") is False
                )
            else:
                table_driven = (
                    not approved and self._rejection_is_table_driven(last_panel)
                )
            table_driven_rejections.append(table_driven)

            entry = {
                "plan_index": plan_idx,
                "question": getattr(current, "question", ""),
                "approved": approved,
                "attempts": attempts,
            }
            if table_driven:
                entry["rejected_for_unjustified_tables"] = True
            plan_feedback.append(entry)
            trace_event(
                "plan_judge_result",
                plan_index=plan_idx,
                question=entry["question"],
                approved=approved,
                rounds=len(attempts),
                rejected_for_unjustified_tables=table_driven,
            )
            scored.append((last_panel.get("approve_votes", 0), current, entry))
            # Keyed by identity so it survives regardless of whether `current`
            # is later kept outright, kept as the fallback, or dropped.
            plan_attempts_by_id[id(current)] = attempts
            if approved:
                approved_plans.append(current)

        if not approved_plans and scored:
            if table_driven_rejections and all(table_driven_rejections):
                # Table-driven dead end: the panel says at least one table can
                # never be justified by a question over this group, and the
                # validator will force that table into every query anyway.
                # Generating code would only feed the doomed
                # validator-vs-judge loop — abort the entry explicitly.
                self._log.error(
                    "The plan panel rejected every plan for unjustified "
                    "tables after all corrections — the table group cannot "
                    "ground a question that needs all of its tables. "
                    "Aborting the entry as 'unjustifiable_group'."
                )
                return [], plan_feedback, usage_total, "unjustifiable_group", plan_attempts_by_id

            best_votes, best_plan, best_entry = max(scored, key=lambda t: t[0])
            best_entry["kept_as_fallback"] = True
            approved_plans = [best_plan]
            self._log.warning(
                "The plan panel rejected every plan after all corrections — "
                f"keeping the least-rejected one ({best_votes} approve vote/s) "
                f"so the run isn't empty: \"{best_entry['question']}\""
            )

        return approved_plans, plan_feedback, usage_total, None, plan_attempts_by_id

    @staticmethod
    def _rejection_is_table_driven(panel: dict) -> bool:
        """True when a majority of the panel's valid votes flagged at least
        one unjustified table — i.e. the plan failed because the table group
        itself cannot be justified by the question, not because of a fixable
        question/step flaw."""
        votes = [v for v in (panel.get("votes") or []) if "error" not in v]
        flagging = [v for v in votes if v.get("unjustified_tables")]
        return bool(votes) and len(flagging) * 2 > len(votes)

    @staticmethod
    def _summarize_judge_outcome(
        outcome: str,
        panel: Optional[dict] = None,
        failed_layers: Optional[list] = None,
        detail: str = "",
    ) -> str:
        """One-line, human-scannable summary of a judge/validation event.

        Combines the outcome with the panel's vote tally when one is
        available (e.g. "REJECTED — 1/3 judges approved") and, for a layered
        (plan) panel, which named layer(s) failed — so a reviewer can skim
        `attempt_history`/plan `attempts` top-to-bottom without opening every
        judge's full text first. Falls back to a short excerpt of `detail`
        when there's no panel to tally (a validation drop or an execution
        failure never reaches a judge).
        """
        label = outcome.replace("_", " ").upper()
        votes = (panel or {}).get("votes") or []
        if votes:
            total = len(votes)
            approve = (panel or {}).get("approve_votes", 0)
            tally = f"{approve}/{total} judges approved"
            if failed_layers:
                return f"{label} — {tally}; failed: {', '.join(failed_layers)}"
            return f"{label} — {tally}"
        short_detail = (detail or "").strip().splitlines()[0][:140] if detail else ""
        return f"{label} — {short_detail}" if short_detail else label

    @staticmethod
    def _build_plan_judge_payload(
        plan: Any,
        analyses: list,
        aliases: dict,
        stats: list,
        table_facts: Optional[dict] = None,
        table_metadata: Optional[dict] = None,
    ) -> str:
        """Serialize one plan plus its table context for the plan judges.

        The plan's question was approved upstream (see ``QuestionStage``) and
        cannot change, so the judges are told to judge only the plan and to
        put every fix in the plan.

        Context is intentionally compact (analyses + portal metadata + column
        names/dtypes + scope/breakdown facts, not full samples/statistics):
        plan panels run on
        small models, and the judged questions are feasibility and coherence,
        not value-level checks. The facts let them check that a scope the
        question names is the table's own or is filtered on by a step.
        """
        columns_by_alias = {
            table.alias: [f"{c.column} ({c.dtype})" for c in table.columns]
            for table in stats
        }
        # No difficulty in the payload: it is the slot's target, judged on the
        # QUESTION upstream, and nothing on the plan side estimates it.
        payload = {
            "plan": plan.model_dump() if hasattr(plan, "model_dump") else plan,
            "tables": {
                # Alias NAMES only — the map's values are the file stems
                # (the portal's dataset and resource ids), no information
                # for a judge.
                "aliases": list(aliases),
                "analyses": list(analyses),
                "metadata": table_metadata or {},
                "columns": columns_by_alias,
                "facts": table_facts or {},
                # What one row of each table is NOT: identifiers that repeat
                # across rows, so a count of rows is not a count of them
                # (checked against each count's declared `counts`).
                "grain": grain_facts(stats),
            },
        }
        return (
            "Plan to evaluate:\n"
            + json.dumps(payload, indent=2, ensure_ascii=False, default=str)
            + "\n\nThe plan's question was written and approved BEFORE planning "
            "and is FROZEN: put every fix in the steps, a table's `reason` or "
            "the result declaration — never in a reworded question."
            + "\n\nEvaluate the plan above following the instructions and "
            "return only the JSON verdict."
        )

    def _validator_judge_loop(
        self,
        pending_queries: list,
        dfs: list,
        aliases: dict,
        table_schemas: str,
        column_statistics: str,
        judge: JudgementResponseAgent,
        all_tokens: dict,
        all_errors: list,
        plan_by_client_id: Optional[dict] = None,
    ) -> tuple[list, dict, float, dict, list, list]:
        """Run the validator-to-judge loop.

        Mirrors the legacy agents' loop: it runs at most ``max_judge_iterations``
        times. Approved queries are accumulated across iterations.

        ``column_statistics`` is the run's rendered column-statistics block; every
        correction prompt carries it, so the corrector sees how a value that
        broke a cast or a filter is actually stored.

        ``plan_by_client_id`` (the same map built in Phase 2, keyed by the
        opaque ``client_id`` each query carries) is threaded into the validator
        so a query's originating skill (if any) can be re-injected into its
        correction prompt — otherwise a static-validation or judge-feedback
        correction cycle has no idea the query was ever bound to a skill and
        silently drops it (Requirement: correction mode must not lose skill
        context).

        Returns:
            ``(all_approved_executed, all_approved_query_dicts, elapsed_seconds,
            phase_times_ms, failed_queries, empty_result_pending)`` where
            ``phase_times_ms`` splits the
            wall-clock time into ``{"validation": ms, "judging": ms}`` for the
            per-phase timings recorded on each assembled query (Requirement 21.3),
            ``failed_queries`` is the list of queries that were NEVER approved
            by the time the loop ended — each a dict carrying the query's latest
            ``question``/``code``, a query-level ``status``
            (``validation_failed`` / ``judge_rejected`` /
            ``judge_rejected_permanent`` / ``execution_failure``) and the last
            error/feedback message observed for it, so failures stay traceable in
            the final saved JSON instead of being dropped silently, and
            ``empty_result_pending`` is the list of executed-result dicts the
            code panel found PLAN-COMPLIANT but whose result is genuinely
            empty (see ``JudgementResponseAgent.evaluate``'s
            ``empty_result`` bucket) — pulled out of the loop immediately
            (never re-fed as a normal code-correction retry, never counted
            against ``max_corrections``) for the caller to escalate via
            :meth:`_retry_empty_results`, exactly once per query.

        Both approved and failed query dicts additionally carry
        ``attempt_history``: the numbered trail of EVERY verdict the query
        received across the loop (validation drops, judge rejections, the
        final approval/rejection), each event as ``{attempt, outcome,
        summary, iteration, stage, detail, proposed_code, panel}`` — scannable
        fields first (``summary`` is a one-line human-readable digest, e.g.
        "REJECTED — 1/3 judges approved", built by
        ``_summarize_judge_outcome``), heavier detail after — so the saved
        JSON shows e.g. "attempt 1: judge rejected — <feedback>; attempt 2:
        approved", not just the last outcome; ``proposed_code`` is the exact
        code that earned THAT round's outcome (before whatever correction
        followed it); and ``panel`` on a judge event carries every judge's
        individual verdict for that round (same shape as the top-level
        ``code_feedback`` field), not only the blaming judges' flattened
        ``detail`` text.
        """
        all_approved_executed: list = []
        all_approved_query_dicts: dict = {}
        empty_result_pending: list = []
        elapsed = 0.0
        validation_ms = 0.0
        judging_ms = 0.0
        structured_judge_feedback: list | None = None

        # Latest failure state per query, keyed by client_id (falling back to
        # id). A query rejected on iteration 1 but approved on iteration 2 is
        # popped back out; whatever is still here when the loop ends is a
        # genuine, final failure.
        failures_by_key: dict = {}

        def _failure_key(q: dict) -> str:
            return str(q.get("client_id") or q.get("id"))

        def _record_failure(
            q: dict, status: str, error: str, panel: Optional[dict] = None
        ) -> None:
            failures_by_key[_failure_key(q)] = {
                "id": q.get("id"),
                "client_id": q.get("client_id", ""),
                "status": status,
                "question": q.get("question", ""),
                "code": q.get("code", ""),
                "error": error,
                # Per-judge record of the code panel vote that rejected this
                # query (empty for non-judge failures / single-judge fallback).
                "code_feedback": dict(panel or {}),
            }

        # Full per-query outcome trail across the loop iterations, keyed like
        # failures_by_key. Every validation drop and every judge verdict
        # appends one numbered event, so the saved JSON carries the whole
        # correction story ("attempt 1: rejected — <feedback>; attempt 2:
        # approved"), not just each query's final outcome. Each event also
        # carries the full structured judge panel (same shape as the
        # top-level `code_feedback` field — every judge's individual
        # approved/feedback/requirements_check/result_check/violated_criteria/
        # suggestions) when the event came from a judge verdict, not just the
        # `detail` one-liner — so a rejected-then-approved query's saved JSON
        # shows exactly what every judge said on every round, not only the
        # final one.
        history_by_key: dict = {}

        def _record_event(
            q: dict,
            iteration: int,
            stage: str,
            outcome: str,
            detail: str = "",
            panel: Optional[dict] = None,
        ) -> None:
            events = history_by_key.setdefault(_failure_key(q), [])
            events.append(
                {
                    # Scannable first: what happened, in one line, before the
                    # full code/panel detail below.
                    "attempt": len(events) + 1,
                    "outcome": outcome,
                    "summary": self._summarize_judge_outcome(
                        outcome, panel, detail=detail,
                    ),
                    "iteration": iteration + 1,
                    "stage": stage,
                    "detail": (detail or "").strip(),
                    # The exact code proposed/evaluated THIS round — `q` is
                    # always the query dict as it stood going into this
                    # round's validation or judge call, so this is the
                    # version that actually earned this round's outcome, not
                    # whatever correction produced afterward.
                    "proposed_code": q.get("code", ""),
                    "panel": dict(panel) if panel else {},
                }
            )
            trace_event("code_verdict", **{
                "query_id": q.get("id"),
                "client_id": q.get("client_id", ""),
                "question": q.get("question", ""),
                **events[-1],
            })

        for iteration in range(self.max_judge_iterations):
            self._log.step2_start(iteration + 1)

            # --- 2a. Validate + correct ---
            queries_before_validation = list(pending_queries)
            start = time.perf_counter()
            pending_queries, val_tokens, val_errors = self._validator.validate_and_correct(
                pending_queries,
                dfs,
                aliases,
                table_schemas=table_schemas,
                column_statistics=column_statistics,
                judge_feedback=structured_judge_feedback,
            )
            _val_dt = time.perf_counter() - start
            elapsed += _val_dt
            validation_ms += _val_dt * 1000.0

            self._log.validator_result(
                queries_before_validation, pending_queries, errors=val_errors
            )
            trace_event(
                "validator_round",
                iteration=iteration + 1,
                queries_in=[str(q.get("id")) for q in queries_before_validation],
                queries_out=[str(q.get("id")) for q in pending_queries],
                errors=list(val_errors or []),
                tokens=val_tokens,
            )
            self._accumulate_tokens(all_tokens, val_tokens)

            tagged_val_errors = [
                {**e, "query_ids": [str(q.get("id")) for q in queries_before_validation]}
                if isinstance(e, dict) and "query_ids" not in e
                else e
                for e in val_errors
            ]
            all_errors.extend(tagged_val_errors)

            # Queries the validator dropped (still failing static validation
            # after every correction cycle) never reach the judge — record them
            # as failures with the validator's drop message(s).
            surviving_keys = {_failure_key(q) for q in pending_queries}
            drop_messages = [
                e for e in (val_errors or [])
                if isinstance(e, str) and "Dropped query" in e
            ]
            # Queries dropped without correction (a result with too many
            # equally valid answers) carry their own status and error.
            terminal_drops = {
                str(e.get("query_id")): e for e in (val_errors or [])
                if isinstance(e, dict) and e.get("terminal_status")
            }
            for q in queries_before_validation:
                if _failure_key(q) not in surviving_keys:
                    terminal = terminal_drops.get(str(q.get("id")))
                    status = terminal["terminal_status"] if terminal else "validation_failed"
                    drop_error = (
                        (terminal or {}).get("error")
                        or "\n".join(drop_messages)
                        or "Dropped during static validation (no specific error captured)."
                    )
                    _record_failure(q, status, drop_error)
                    _record_event(
                        q, iteration, "validation", status, drop_error
                    )

            if not pending_queries:
                self._log.warning(
                    f"No queries after validation on iteration {iteration + 1} — stopping."
                )
                break

            # --- 2b. Judge ---
            _t = time.perf_counter()
            evaluation = judge.evaluate(pending_queries)
            _judge_dt = time.perf_counter() - _t
            elapsed += _judge_dt
            judging_ms += _judge_dt * 1000.0

            for er in evaluation["approved"]:
                qid = str(er["id"])
                orig = er.get("_original_query") or next(
                    (q for q in pending_queries if str(q.get("id")) == qid), {}
                )
                all_approved_query_dicts[qid] = orig
                # A query rejected/failed on an earlier iteration but approved
                # now is no longer a failure.
                failures_by_key.pop(_failure_key(orig), None)
                _record_event(
                    orig, iteration, "judge", "approved",
                    judge.all_judgments_by_id.get(qid, {}).get("feedback", ""),
                    panel=judge.all_judgments_by_id.get(qid, {}).get("panel"),
                )
                # The full trail (earlier rejections included) rides on the
                # approved query dict into the saved JSON.
                orig["attempt_history"] = history_by_key.get(_failure_key(orig), [])
                self._log.query_approved(er["id"], er.get("question", ""))
                self._log.panel_votes(
                    judge.all_judgments_by_id.get(qid, {}).get("panel", {}), level=2
                )

            for er in evaluation["rejected"]:
                j = judge.all_judgments_by_id.get(str(er["id"]), {})
                feedback = j.get("feedback", "")
                suggestions = j.get("suggestions", "")
                rejection_error = (
                    f"{feedback}"
                    + (f"\nSuggestions: {suggestions}" if suggestions else "")
                )
                _record_failure(
                    er.get("_original_query") or er,
                    "judge_rejected",
                    rejection_error,
                    panel=j.get("panel"),
                )
                _record_event(
                    er.get("_original_query") or er,
                    iteration, "judge", "rejected", rejection_error,
                    panel=j.get("panel"),
                )
                self._log.query_rejected(
                    er["id"],
                    er.get("question", ""),
                    feedback=feedback,
                    suggestions=suggestions,
                    attempt=judge._rejection_counts.get(str(er["id"]), 1),
                )
                self._log.panel_votes(j.get("panel", {}), level=2)

            for er in evaluation["permanently_rejected"]:
                qid = str(er["id"])
                history = "; ".join(judge._accumulated_feedback.get(qid, []))
                _record_failure(
                    er.get("_original_query") or er,
                    "judge_rejected_permanent",
                    f"Permanently rejected after "
                    f"{judge._rejection_counts.get(qid, 2)} attempt(s). "
                    f"History: {history}",
                    panel=judge.all_judgments_by_id.get(qid, {}).get("panel"),
                )
                _record_event(
                    er.get("_original_query") or er,
                    iteration, "judge", "permanently_rejected",
                    judge.all_judgments_by_id.get(qid, {}).get("feedback", "")
                    or history,
                    panel=judge.all_judgments_by_id.get(qid, {}).get("panel"),
                )
                self._log.query_permanent_reject(er["id"], er.get("question", ""))

            for f in evaluation["execution_failures"]:
                _record_failure(f["query"], "execution_failure", str(f["error"]))
                _record_event(
                    f["query"], iteration, "execution", "execution_failure",
                    str(f["error"]),
                )
                self._log.query_execution_failure(f["id"], f["error"])

            # PLAN-COMPLIANT code, genuinely empty result: pulled out of the
            # loop immediately — never fed back as a code-correction retry
            # (see evaluate()'s empty_result bucket) — for the caller to
            # escalate via _retry_empty_results, exactly once per query.
            for er in evaluation["empty_result"]:
                qid = str(er["id"])
                self._log.empty_result_escalation(qid, er.get("question", ""))
                _record_event(
                    er.get("_original_query") or er,
                    iteration, "judge", "empty_result",
                    judge.all_judgments_by_id.get(qid, {}).get("feedback", ""),
                    panel=judge.all_judgments_by_id.get(qid, {}).get("panel"),
                )
            empty_result_pending.extend(evaluation["empty_result"])

            self._log.judge_result(
                evaluation["approved"],
                evaluation["rejected"],
                evaluation["permanently_rejected"],
                evaluation["execution_failures"],
            )

            all_approved_executed.extend(evaluation["approved"])

            # --- 2c. Prepare next iteration ---
            structured_judge_feedback = evaluation.get("structured_feedback", [])

            pending_queries = [
                er.get("_original_query") or er for er in evaluation["rejected"]
            ]

            for er in evaluation["permanently_rejected"]:
                qid = str(er["id"])
                orig = er.get("_original_query") or next(
                    (q for q in pending_queries if str(q.get("id")) == qid), {}
                )
                pending_queries.append(orig)
                structured_judge_feedback.append(
                    {
                        "id": er["id"],
                        "query": orig,
                        "error": (
                            f"Permanently rejected after "
                            f"{judge._rejection_counts.get(qid, 2)} attempt(s). "
                            f"History: {'; '.join(judge._accumulated_feedback.get(qid, []))}"
                        ),
                    }
                )

            for f in evaluation["execution_failures"]:
                pending_queries.append(f["query"])
                structured_judge_feedback.append(
                    {
                        "id": f["id"],
                        "query": f["query"],
                        "error": f"Execution failed: {f['error']}",
                    }
                )

            if not pending_queries:
                self._log.iteration_done()
                break

        # Attach each failed query's full outcome trail (every earlier
        # validation drop / judge rejection, numbered), mirroring the
        # `attempt_history` approved queries carry.
        failed_queries_out: list = []
        for key, failure in failures_by_key.items():
            failure["attempt_history"] = history_by_key.get(key, [])
            failed_queries_out.append(failure)

        return (
            all_approved_executed,
            all_approved_query_dicts,
            elapsed,
            {"validation": validation_ms, "judging": judging_ms},
            failed_queries_out,
            empty_result_pending,
        )

    def _assemble_result(
        self,
        mode: str,
        kind: str,
        all_approved_executed: list,
        all_approved_query_dicts: dict,
        judge: Optional[JudgementResponseAgent],
        original_ids: set,
        columns_by_table: list,
        all_tokens: dict,
        all_errors: list,
        last_model: str,
        total_time: float,
        avg_cols: float,
        plan: Optional[QueryPlan] = None,
        plan_by_client_id: Optional[dict] = None,
        plan_attempts_by_id: Optional[dict] = None,
        timings_ms: Optional[dict] = None,
        failed_queries: Optional[list] = None,
        plan_feedback: Optional[list] = None,
        status_override: Optional[str] = None,
        question_feedback: Optional[list] = None,
    ) -> dict:
        """Assemble the final result dict.

        Query-level traceability: every approved query dict carries
        ``status: "success"``, and the queries that never made it out of the
        validator-judge loop are saved alongside them under
        ``result["failed_queries"]`` — each with its own ``status``
        (``validation_failed`` / ``judge_rejected`` / ``judge_rejected_permanent``
        / ``execution_failure``), the query's ``question`` and ``code``, and the
        last error/feedback message observed for it — instead of being dropped
        from the saved JSON.

        ``plan`` is the run-level fallback (e.g. the first plan, used only when
        a query's own ``client_id`` isn't found in ``plan_by_client_id`` below —
        this should not normally happen for approved queries, but keeps assembly
        total). ``plan_by_client_id`` carries the SPECIFIC plan that produced
        each query (several plans are generated per run, each potentially
        needing a different skill — see ``QueryPlanner.plan_batch``), so every
        assembled query's trace reflects the plan (and, via its ``task_types``,
        the skill(s)) that actually generated it rather than a single plan for
        the whole run. ``plan_attempts_by_id`` (see ``_judge_plans``'s Returns
        doc — keyed by ``id(plan_object)``) is looked up the same way, via
        ``query_plan``/``f_plan``, so every approved AND failed query also
        carries its own plan's full judging trail under
        ``plan_attempt_history`` — the plan-side analogue of ``attempt_history``
        — plus the FINAL plan itself (post-revision, the version that actually
        produced the query) under ``structured_plan``.

        Backward compatibility is preserved by keeping the exact legacy result
        shape — ``result["queries"]`` remains a list of flat query dicts carrying
        every field the pipeline caller (``statement_generation.py``) and existing
        consumers read (``question``, ``code``, ``tables``, ``response``,
        ``judge_feedback``, ``keyword_count``, ...), and the top-level keys
        (``token_usage``, ``errors``, ``model``, ``time_elapsed``, ``avg_cols``,
        ``executed_results``, ``proposed_columns`` in multi mode) are unchanged.

        The traceable output (Requirement 21) is added **additively** under the
        ``traceable`` key as a :class:`TraceableQuerySet` dump: each approved
        query is assembled into a :class:`TraceableQuery` grouped by planning /
        skill / validation / judging / execution / usage phases (21.1), retaining
        every legacy field (21.2), including the structured plan, the selected
        skill identity, and the per-phase timings (21.3), with a distinct
        non-negative integer id (21.4) and an execution status that is exactly
        one of ``success`` / ``execution_failure`` / ``empty`` / ``not_run``
        (21.5). This choice keeps the flat queries as the drop-in
        backward-compatible payload while exposing the superseding traceable view
        alongside it.

        Mode divergences honoured here:

        * multi mode includes ``proposed_columns`` (Requirement 1.3); single mode
          omits it.

        (Requirement 1.4 — single mode's assembled query carries exactly the
        single provided alias in ``tables`` — is guaranteed upstream now:
        ``QueryPlanner.validate_plan`` requires every plan's ``tables`` to
        cover every known alias exactly once, and every query's ``tables``
        is copied straight from its plan, so there is nothing left to
        reconcile here.)
        """
        judgments_by_id = judge.all_judgments_by_id if judge is not None else {}
        approved_query_ids = {str(er["id"]) for er in all_approved_executed}
        approved_executed_by_id = {str(er["id"]): er for er in all_approved_executed}
        timings_ms = dict(timings_ms or {})

        next_id = (
            max(
                (int(i) for i in original_ids if str(i).lstrip("-").isdigit()),
                default=0,
            )
            + 1
        )

        # Deterministic assembly order: sort ids so the integer-id assignment and
        # the resulting traceable set are stable across runs.
        def _sort_key(qid: str):
            s = str(qid)
            return (0, int(s)) if s.lstrip("-").isdigit() else (1, s)

        ordered_ids = sorted(
            (qid for qid in approved_query_ids if all_approved_query_dicts.get(qid)),
            key=_sort_key,
        )

        used_ids: set = set()
        approved_queries: list = []
        traceable_queries: list = []
        for qid in ordered_ids:
            q = all_approved_query_dicts.get(qid)
            if not q:
                continue
            q_copy = dict(q)

            # Enforce a distinct, non-negative integer id (Requirement 21.4),
            # preferring the post-normalisation id when it is already a clean
            # non-negative integer.
            er = approved_executed_by_id.get(qid)
            raw_id = er.get("id") if er else None
            clean_id: Optional[int] = None
            if isinstance(raw_id, bool):
                clean_id = None
            elif isinstance(raw_id, int) and raw_id >= 0:
                clean_id = raw_id
            elif (
                isinstance(raw_id, str)
                and raw_id.isdigit()
            ):
                clean_id = int(raw_id)
            if clean_id is None or clean_id in used_ids:
                while next_id in used_ids:
                    next_id += 1
                clean_id = next_id
                next_id += 1
            used_ids.add(clean_id)
            q_copy["id"] = clean_id

            judgment = judgments_by_id.get(qid, {})
            keyword_count = utils.count_keywords(q_copy.get("code"), kind)

            # This query's OWN plan (it may differ from every other query's,
            # since several plans are generated per run — see
            # ``QueryPlanner.plan_batch``). Fall back to the run-level default
            # only if the client_id somehow isn't in the map.
            client_id = q_copy.get("client_id")
            query_plan = (plan_by_client_id or {}).get(client_id, plan)
            skills_used = list(self._plan_task_types(query_plan))
            # This query's OWN plan's full judging history — every attempt
            # (question as judged, per-layer votes, per-judge panel), keyed
            # by the plan object's identity (see _judge_plans's Returns doc)
            # so it survives regardless of plan-list reshuffling.
            plan_attempt_history = (plan_attempts_by_id or {}).get(id(query_plan), [])
            # The FINAL structured plan (steps, tables, task_types, links) —
            # the approved (and possibly revised) version that actually
            # produced this query, not just its free-text `query_plan` summary.
            structured_plan = (
                query_plan.model_dump() if hasattr(query_plan, "model_dump")
                else query_plan
            )

            approved_queries.append(
                {
                    **q_copy,
                    "status": "success",
                    "response": judgment.get("response", ""),
                    "translated_response": judgment.get("translated_response", ""),
                    "judge_feedback": judgment.get("feedback", ""),
                    # Full per-judge record of the code panel's majority vote
                    # on this query (empty when the single-judge fallback ran).
                    "code_feedback": judgment.get("panel", {}),
                    # Full trail of the PLAN judge loop that approved the plan
                    # this query was generated from — same shape as
                    # attempt_history (attempt/approved/panel per round).
                    "plan_attempt_history": plan_attempt_history,
                    "structured_plan": structured_plan,
                    "keyword_count": keyword_count,
                    "skills_used": skills_used,
                    "query_result": self._serialize_query_output(er),
                }
            )

            # Requirement 21: assemble the fully-traceable, phase-grouped query.
            traceable_queries.append(
                self._build_traceable_query(
                    q_copy=q_copy,
                    judgment=judgment,
                    executed=er,
                    plan=query_plan,
                    timings_ms=timings_ms,
                    all_tokens=all_tokens,
                    last_model=last_model,
                    keyword_count=keyword_count,
                )
            )

        self._log.step3_summary(approved_queries, elapsed=total_time)

        # Failed queries stay in the saved JSON (query-level traceability):
        # enrich each failure record with the skill(s) its own plan injected,
        # and its plan's own judging history, so a skill-bound or
        # plan-judging-adjacent failure is recognisable as such.
        failed_out: list = []
        for f in failed_queries or []:
            f_plan = (plan_by_client_id or {}).get(f.get("client_id"), None)
            failed_out.append(
                {
                    **f,
                    "skills_used": list(self._plan_task_types(f_plan)),
                    "plan_attempt_history": (plan_attempts_by_id or {}).get(id(f_plan), []),
                    "structured_plan": (
                        f_plan.model_dump() if hasattr(f_plan, "model_dump") else f_plan
                    ),
                }
            )
        if failed_out:
            self._log.warning(
                f"{len(failed_out)} failing query/queries saved to the result "
                f"under 'failed_queries' for traceability."
            )

        traceable_set = TraceableQuerySet(queries=traceable_queries)

        result: dict = {
            "result": {
                "queries": approved_queries,
                "failed_queries": failed_out,
                # Per-plan majority-vote record of the plan judge panel
                # (empty when judge_profiles.plan is not configured).
                "plan_feedback": list(plan_feedback or []),
            },
            "traceable": traceable_set.model_dump(),
            "token_usage": all_tokens,
            "errors": all_errors,
            "model": last_model,
            "time_elapsed": total_time,
            "avg_cols": avg_cols,
            "executed_results": all_approved_executed,
            # Union of every ML task-type skill actually used across all
            # generated plans (not just one run-level plan) — see
            # plan_by_client_id above.
            "skills": self._summarize_skills_by_client_id(plan_by_client_id, plan),
        }
        # Per-slot record of the question stage — every attempt's question,
        # deterministic-gate verdict and judge votes. Absent from a run that
        # stopped before the question stage (e.g. insufficient rows).
        if question_feedback:
            result["result"]["question_feedback"] = list(question_feedback)
        # A structural, pre-generation failure (e.g. "insufficient_rows",
        # "unjustifiable_group") — _store_generation surfaces it as the
        # entry's _meta status instead of the generic "failure".
        if status_override:
            result["result"]["status"] = status_override
        # Divergence (Requirement 1.3): proposed_columns only in multi mode.
        if mode == MULTI:
            result["proposed_columns"] = columns_by_table
        return result

    # ------------------------------------------------------------------
    # Traceable assembly helpers (task 13.2)
    # ------------------------------------------------------------------

    def _build_traceable_query(
        self,
        q_copy: dict,
        judgment: dict,
        executed: Optional[dict],
        plan: Optional[QueryPlan],
        timings_ms: dict,
        all_tokens: dict,
        last_model: str,
        keyword_count: Any,
    ) -> TraceableQuery:
        """Assemble one approved query into a phase-grouped :class:`TraceableQuery`.

        Every legacy field is mapped into exactly one phase sub-object so no field
        is lost (Requirement 21.2): the question/keywords/translated variants,
        difficulty, topic, story, free-text query plan and per-table
        reason/columns/keywords go into :class:`PlanningTrace`; the judge's
        feedback/suggestions/violated criteria/result and requirements checks
        plus the response/translated response go into :class:`JudgeTrace`; the
        code, token usage and model go into the top-level fields and
        :class:`UsageTrace`. The structured plan, the injected skill identity
        (derived from the plan's ``task_types``) and the per-phase timings are
        attached too (Requirement 21.3), and the execution status is derived as
        exactly one of the four allowed literals (Requirement 21.5).
        """
        # ── Planning trace ────────────────────────────────────────────────
        tables = [
            TableTrace(
                name=t.get("name", ""),
                reason=t.get("reason", ""),
                columns_involved=list(t.get("columns_involved", []) or []),
                description=t.get("description", "") or "",
                keywords=list(t.get("keywords", []) or []),
                translated_keywords=list(t.get("translated_keywords", []) or []),
            )
            for t in (q_copy.get("tables") or [])
        ]

        planning = PlanningTrace(
            question=q_copy.get("question", "") or "",
            question_keywords=list(q_copy.get("question_keywords", []) or []),
            translated_question=q_copy.get("translated_question", "") or "",
            translated_question_keywords=list(
                q_copy.get("translated_question_keywords", []) or []
            ),
            difficulty=q_copy.get("difficulty", "") or "",
            topic=q_copy.get("topic", "") or "",
            story=q_copy.get("story", "") or "",
            detected_language=q_copy.get("detected_language", "") or "",
            query_plan=q_copy.get("query_plan", "") or "",
            structured_plan=plan if plan is not None else self._empty_plan(q_copy),
            tables=tables,
        )

        # ── Skill trace: the injected skill identity (if any) ─────────────
        skill = self._build_skill_trace(plan)

        # ── Validation trace ──────────────────────────────────────────────
        # Approved queries have passed validation; per-query static-correction
        # audit is not tracked separately at assembly, so the final code is
        # recorded with a passed outcome and an empty (never-dropped) error list.
        validation = ValidationTrace(
            passed=True,
            correction_cycles=0,
            static_errors=[],
            final_code=q_copy.get("code", "") or "",
        )

        # ── Judge trace ───────────────────────────────────────────────────
        judging = JudgeTrace(
            approved=bool(judgment.get("approved", True)),
            feedback=judgment.get("feedback", "") or "",
            suggestions=judgment.get("suggestions", "") or "",
            violated_criteria=[
                str(c) for c in (judgment.get("violated_criteria", []) or [])
            ],
            result_check=judgment.get("result_check", "") or "",
            requirements_check=judgment.get("requirements_check", "") or "",
            response=judgment.get("response", "") or "",
            translated_response=judgment.get("translated_response", "") or "",
        )

        # ── Execution trace (Requirement 21.5) ────────────────────────────
        execution = self._derive_execution_trace(executed)

        # ── Usage trace (Requirement 21.3 timings) ────────────────────────
        usage = UsageTrace(
            prompt_tokens=int(all_tokens.get("prompt_tokens", 0) or 0),
            completion_tokens=int(all_tokens.get("completion_tokens", 0) or 0),
            total_tokens=int(all_tokens.get("total_tokens", 0) or 0),
            model=last_model or "",
            timings_ms=dict(timings_ms or {}),
        )

        return TraceableQuery(
            id=int(q_copy.get("id", 0)),
            client_id=str(q_copy.get("client_id", "") or ""),
            code=q_copy.get("code", "") or "",
            keyword_count=self._coerce_keyword_count(keyword_count),
            planning=planning,
            skill=skill,
            validation=validation,
            judging=judging,
            execution=execution,
            usage=usage,
        )

    @staticmethod
    def _coerce_keyword_count(keyword_count: Any) -> int:
        """Reduce a keyword-count value to a single integer total.

        ``utils.count_keywords`` returns a ``dict[str, int]`` mapping each
        matched keyword to its number of occurrences, but the traceable model
        stores a single integer. Sum the occurrences when a mapping is given,
        otherwise fall back to a plain integer coercion.
        """
        if isinstance(keyword_count, dict):
            return sum(int(v or 0) for v in keyword_count.values())
        try:
            return int(keyword_count or 0)
        except (TypeError, ValueError):
            return 0

    @staticmethod
    def _plan_task_types(plan: Optional[QueryPlan]) -> list:
        """A plan's ``task_types``, or ``[]`` for a SQL plan / ``None`` plan.

        SQL plans have no ``task_types`` field at all (see
        ``prompting.models.SQLQueryPlan``), so this is a plain attribute read
        everywhere a plan's injected skill(s) matter, without every call site
        repeating the ``getattr(..., "task_types", None) or []`` fallback.
        """
        return getattr(plan, "task_types", None) or []

    @staticmethod
    def _summarize_skills(plan: Optional[QueryPlan]) -> list:
        """Summarise the task-type skill(s) injected for one plan.

        Returns a list of ``{"name": task_type}`` entries (empty for a SQL plan,
        or a Pandas plan with no ML steps — plain-Python generation).
        """
        task_types = StatementOrchestrator._plan_task_types(plan)
        return [{"name": task_type} for task_type in task_types]

    @staticmethod
    def _summarize_skills_by_client_id(
        plan_by_client_id: Optional[dict], fallback: Optional[QueryPlan] = None
    ) -> list:
        """Union of every distinct task-type skill injected across all plans in the run.

        Several plans are generated per run (``QueryPlanner.plan_batch``) and
        each can inject different skills (via its own ``task_types``), so the
        run-level ``skills`` summary must be the union across all of them
        (deduplicated by name) rather than a single plan's. Falls back to
        summarising ``fallback`` alone when the map is empty (e.g. no queries
        were ever generated).
        """
        seen: set = set()
        summary: list = []
        plans = list((plan_by_client_id or {}).values()) or (
            [fallback] if fallback is not None else []
        )
        for plan in plans:
            for entry in StatementOrchestrator._summarize_skills(plan):
                key = entry.get("name")
                if key not in seen:
                    seen.add(key)
                    summary.append(entry)
        return summary

    @staticmethod
    def _build_skill_trace(plan: Optional[QueryPlan]) -> SkillTrace:
        """Extract the injected skill identity into a :class:`SkillTrace`.

        When the plan's ``task_types`` is non-empty, the (comma-joined) task
        types are recorded as the query's injected skill(s); otherwise the
        trace records no skill (plain-Python generation, or a SQL plan).
        """
        task_types = StatementOrchestrator._plan_task_types(plan)
        if not task_types:
            return SkillTrace(skill_used=None, skill_version=None, reason="")
        return SkillTrace(
            skill_used=",".join(task_types),
            skill_version=None,
            reason=f"Injected skill markdown(s) for task type(s): {', '.join(task_types)}.",
        )

    @staticmethod
    def _serialize_query_output(executed: Optional[dict]) -> list:
        """Convert an approved query's executed result into JSON-safe records.

        ``executed["dataframe"]`` (set by ``JudgementResponseAgent._execute_queries``,
        already capped to ``.head(8)`` rows) is a pandas DataFrame — not directly
        JSON-serialisable, since NaN/NaT/Timestamp/numpy scalar values aren't
        native ``json.dump`` types. Round-tripping through ``DataFrame.to_json``
        (pandas' own encoder, which handles all of those) and back through
        ``json.loads`` yields plain Python objects safe for ``utils.save_json``.
        """
        if not executed:
            return []
        df = executed.get("dataframe")
        if df is None:
            return []
        try:
            safe = StatementOrchestrator._jsonify_dataframe(df)
            return json.loads(safe.to_json(orient="records", date_format="iso"))
        except Exception as exc:
            # Broad on purpose: pandas' ujson encoder raises OverflowError
            # ("Maximum recursion level reached") — not TypeError — on values
            # it cannot encode, and a serialisation failure must never abort a
            # run whose queries were already generated and approved.
            logger.warning("Failed to serialise query result to JSON: %s", exc)
            return []

    @staticmethod
    def _jsonify_dataframe(df: pd.DataFrame) -> pd.DataFrame:
        """Coerce columns pandas' ujson encoder cannot handle into strings.

        ``DataFrame.to_json`` handles datetimes/NaN/numpy scalars, but chokes
        on extension dtypes like ``period[M]`` (e.g. from ``.dt.to_period()``)
        or ``interval`` — and on arbitrary Python objects inside ``object``
        columns — with a misleading ``OverflowError: Maximum recursion level
        reached``. Convert those to their string form (``"2025-01"``) so the
        result survives serialisation instead of being dropped.
        """
        native = (str, int, float, bool)

        def _coerce(value: Any) -> Any:
            if value is None or isinstance(value, native):
                return value
            if value is pd.NaT or value is pd.NA:
                return None
            return str(value)

        safe = df.copy()
        # Positional access so duplicate column labels can't select a frame.
        for i in range(safe.shape[1]):
            col = safe.iloc[:, i]
            if isinstance(col.dtype, pd.CategoricalDtype):
                col = col.astype(object)
            if isinstance(col.dtype, (pd.PeriodDtype, pd.IntervalDtype)):
                # Via _coerce (not .astype(str)) so NaT becomes null, not "NaT".
                safe.isetitem(i, col.astype(object).map(_coerce))
            elif col.dtype == object:
                safe.isetitem(i, col.map(_coerce))
        return safe

    @staticmethod
    def _derive_execution_trace(executed: Optional[dict]) -> ExecutionTrace:
        """Derive the execution status of an approved query (Requirement 21.5).

        Approved queries reached judging, which executes them. The status is one
        of exactly four literals:

        * ``success`` — executed and returned at least one row,
        * ``empty`` — executed but returned zero rows,
        * ``execution_failure`` — execution raised (not expected for an approved
          query, but derivable defensively),
        * ``not_run`` — never executed (no execution record available).
        """
        if not executed:
            return ExecutionTrace(status="not_run")

        reliability = executed.get("reliability")

        if executed.get("error"):
            return ExecutionTrace(
                status="execution_failure", error=str(executed["error"]), reliability=reliability
            )

        row_count = _execution_row_count(executed)
        if row_count is None:
            # Approved but no captured frame — it did execute (judge ran it), so
            # treat as a successful run with an unknown row count.
            return ExecutionTrace(status="success", row_count=None, reliability=reliability)

        status = "success" if row_count > 0 else "empty"
        return ExecutionTrace(status=status, row_count=row_count, reliability=reliability)

    def _retry_empty_results(
        self,
        all_approved_executed: list,
        all_approved_query_dicts: dict,
        failed_queries: list,
        empty_result_pending: list,
        plan_by_client_id: dict,
        plan_feedback: list,
        plan_attempts_by_id: dict,
        analyses: list,
        aliases: dict,
        stats: list,
        match: Any,
        involved_cols: Optional[dict],
        dfs: list,
        base_prompt: str,
        kind: str,
        metadata: Any,
        judge: "JudgementResponseAgent",
        all_tokens: dict,
        all_errors: list,
    ) -> tuple[list, dict, list]:
        """Escalate a PLAN-COMPLIANT query whose executed result is empty
        (0 rows) back to PLAN-level revision, exactly once per query.

        Two sources feed this, merged into one ``still_empty`` list:
        ``empty_result_pending`` is the explicit, vote-driven signal from
        ``_validator_judge_loop`` (the code panel majority voted
        ``plan_compliance_approval`` true and ``present_result_approval``
        false — see ``Judgment``'s two independent layers) — the PRIMARY
        path, since it fires immediately on the iteration the code panel
        actually sees the empty result, without wasting any
        code-correction cycles first. The defensive re-scan of
        ``all_approved_executed`` catches the residual case where a
        query's OWN present-result vote was wrong (voted true despite 0
        actual rows) and it slipped through as fully ``approved`` anyway —
        belt-and-suspenders, so a genuinely empty result is never silently
        kept regardless of what the judge claimed.

        An empty result is usually a plan-level symptom (an over-restrictive
        filter combination, a mismatched join) rather than a code bug — so
        instead of the normal
        code-correction retry, this revises the PLAN (preserving its
        question and difficulty, via ``QueryPlanner.revise_plan``'s existing
        force-override), re-enters the FULL plan judge panel, regenerates
        code for the resulting plan (reusing the exact single-plan
        generation call Phase 2c already uses), and re-judges/re-executes
        it ONE more time via the same ``judge`` instance already in scope.
        Still empty (or rejected, or the plan can't be revised/re-approved
        at all) -> permanently failed with status ``"empty_result"``,
        recorded in ``failed_queries`` like any other terminal failure —
        never silently dropped.
        """
        approved_but_empty = [
            er for er in all_approved_executed
            if _execution_row_count(er) == 0
        ]
        pending_ids = {str(er.get("id")) for er in empty_result_pending}
        still_empty = list(empty_result_pending) + [
            er for er in approved_but_empty
            if str(er.get("id")) not in pending_ids
        ]
        if not still_empty:
            return all_approved_executed, all_approved_query_dicts, failed_queries

        empty_ids = {str(er.get("id")) for er in still_empty}
        kept = [
            er for er in all_approved_executed
            if str(er.get("id")) not in empty_ids
        ]

        def _fail(er: dict, error: str, history: Optional[list] = None) -> None:
            qid = str(er.get("id"))
            all_approved_query_dicts.pop(qid, None)
            self._log.empty_result_permanent_fail(qid, er.get("question", ""), error)
            failed_queries.append({
                "id": er.get("id"),
                "client_id": er.get("client_id", ""),
                "status": "empty_result",
                "question": er.get("question", ""),
                "code": er.get("code", ""),
                "error": error,
                "code_feedback": {},
                "attempt_history": history or [],
            })

        for er in still_empty:
            self._log.empty_result_escalation(str(er.get("id")), er.get("question", ""))
            client_id = er.get("client_id")
            plan = plan_by_client_id.get(client_id)

            # Round-1 CODE JUDGE attempt-history entry: the panel verdict
            # that flagged this query as plan-compliant-but-empty in the
            # first place. `judge` is the SAME JudgementResponseAgent
            # instance used by `_validator_judge_loop`, so its
            # `all_judgments_by_id` still carries that verdict here — but
            # `_validator_judge_loop`'s own `history_by_key` (which would
            # normally record it) is local to that call and never threaded
            # through to this method. Without rebuilding it here, a
            # recovered query's `attempt_history` stayed permanently empty
            # even after this method approved reworked code for it, so the
            # web UI's Code Judge Loop / Judge Responses sections showed
            # nothing at all for it, as if it had never been judged.
            empty_judgment = judge.all_judgments_by_id.get(str(er.get("id")), {})
            empty_panel = empty_judgment.get("panel")
            round_1 = {
                "attempt": 1,
                "outcome": "empty_result",
                "summary": self._summarize_judge_outcome("empty_result", empty_panel),
                "iteration": 0,
                "stage": "judge",
                "detail": empty_judgment.get("feedback", ""),
                "proposed_code": er.get("code", ""),
                "panel": dict(empty_panel) if empty_panel else {},
            }

            if plan is None:
                _fail(
                    er,
                    "Query result was empty, but its originating plan could "
                    "not be found for a plan-level retry.",
                    history=[round_1],
                )
                continue

            feedback = (
                "This plan's query executed successfully but returned an "
                "empty result. Revise the plan so it produces a non-empty "
                "result — loosen an over-restrictive filter, fix a "
                "mismatched join or predictor/target choice, or reconsider "
                "the steps — while still answering the same question."
            )
            table_metadata = self._table_metadata_by_alias(metadata, aliases)
            revised, usage = self._planner.revise_plan(
                plan, feedback, analyses, aliases, match, involved_cols, stats,
                self.languages, dfs=dfs,
                table_metadata=table_metadata,
            )
            self._accumulate_tokens(all_tokens, usage)
            if revised is None:
                _fail(
                    er,
                    "Empty result: the plan could not be revised (failed "
                    "structural validation after every re-request). One retry "
                    "already exhausted.",
                    history=[round_1],
                )
                continue

            (
                approved_plans, retry_plan_feedback, panel_usage,
                _abort_status, retry_attempts_by_id,
            ) = self._judge_plans(
                [revised], analyses, aliases, stats, match=match,
                involved_cols=involved_cols, dfs=dfs,
                table_metadata=table_metadata,
            )
            self._accumulate_tokens(all_tokens, panel_usage)
            # Tagged so the saved run distinguishes an ordinary planning-phase
            # judging round from this later, empty-result-driven escalation —
            # never affects the run-level status_override, which stays
            # scoped to the original planning phase's own abort conditions.
            for fb_entry in retry_plan_feedback:
                fb_entry["empty_result_retry"] = True
            plan_feedback.extend(retry_plan_feedback)
            plan_attempts_by_id.update(retry_attempts_by_id)

            if not approved_plans:
                _fail(
                    er,
                    "Empty result: the revised plan was rejected by the "
                    "plan judge panel. One retry already exhausted.",
                    history=[round_1],
                )
                continue

            new_plan = approved_plans[0]
            self._log.empty_result_code_regen(str(er.get("id")), er.get("question", ""))

            def _generate_fn(built_prompt: str, _plan=new_plan) -> Any:
                return self._client.complete(
                    built_prompt,
                    dfs,
                    aliases,
                    typology=kind,
                    involved_cols=involved_cols,
                    matches=match,
                    metadata=metadata,
                    languages=self.languages,
                    precomputed_plan=_plan.model_dump(),
                )

            query_set, tokens, errors, _model = self._generator.generate(
                base_prompt, _generate_fn, plan=new_plan, stats=stats,
            )
            self._accumulate_tokens(all_tokens, tokens)
            all_errors.extend(errors or [])

            new_queries = query_set.get("queries", []) or []
            if not new_queries:
                _fail(
                    er,
                    "Empty result: code regeneration from the revised plan "
                    "produced no query. One retry already exhausted.",
                    history=[round_1],
                )
                continue

            for q in new_queries:
                new_client_id = q.get("client_id") if isinstance(q, dict) else None
                if new_client_id:
                    plan_by_client_id[new_client_id] = new_plan

            result = judge.evaluate(new_queries)
            newly_approved = result.get("approved") or []

            # Surface the CODE JUDGE panel for this one-shot round exactly
            # like the main _validator_judge_loop does (query_approved /
            # query_rejected + panel_votes) — evaluate() itself never logs,
            # so without this the console goes straight from the PLAN JUDGE
            # verdict to the final recovered/exhausted line with no visible
            # trace of the code that was actually written and judged.
            approved_ids = {str(a.get("id")) for a in newly_approved}
            exec_failures_by_id = {
                str(f.get("id")): f for f in result.get("execution_failures", [])
            }
            for nq in new_queries:
                nqid = str(nq.get("id"))
                if nqid in exec_failures_by_id:
                    self._log.query_execution_failure(
                        nqid, exec_failures_by_id[nqid].get("error", "")
                    )
                    continue
                j = judge.all_judgments_by_id.get(nqid, {})
                if nqid in approved_ids:
                    self._log.query_approved(nqid, nq.get("question", ""))
                else:
                    self._log.query_rejected(
                        nqid, nq.get("question", ""),
                        feedback=j.get("feedback", ""),
                        suggestions=j.get("suggestions", ""),
                    )
                self._log.panel_votes(j.get("panel", {}), level=2)

            success = next(
                (
                    new_er for new_er in newly_approved
                    if _execution_row_count(new_er) != 0
                ),
                None,
            )

            if success is None:
                # Best-effort round-2 entry from whichever regenerated query
                # the judge actually ruled on, so even the give-up path keeps
                # a trace of the second code judge round instead of just
                # round_1 — same rationale as round_1 above.
                first_new = new_queries[0] if new_queries else {}
                first_new_id = str(first_new.get("id"))
                if first_new_id in exec_failures_by_id:
                    round_2_outcome = "execution_failure"
                elif first_new_id in approved_ids:
                    round_2_outcome = "empty_result"  # approved but still 0 rows
                else:
                    round_2_outcome = "rejected"
                round_2_judgment = judge.all_judgments_by_id.get(first_new_id, {})
                round_2_panel = round_2_judgment.get("panel")
                round_2 = {
                    "attempt": 2,
                    "outcome": round_2_outcome,
                    "summary": self._summarize_judge_outcome(
                        round_2_outcome, round_2_panel,
                        detail=exec_failures_by_id.get(first_new_id, {}).get("error", ""),
                    ),
                    "iteration": 0,
                    "stage": "judge",
                    "detail": round_2_judgment.get("feedback", "")
                    or exec_failures_by_id.get(first_new_id, {}).get("error", ""),
                    "proposed_code": first_new.get("code", ""),
                    "panel": dict(round_2_panel) if round_2_panel else {},
                }
                _fail(
                    er,
                    "Empty result: the retried plan's query was still empty "
                    "(or rejected) on regeneration. One retry already "
                    "exhausted.",
                    history=[round_1, round_2],
                )
                continue

            qid = str(success.get("id"))
            orig = success.get("_original_query") or next(
                (q for q in new_queries if str(q.get("id")) == qid), {}
            )
            success_judgment = judge.all_judgments_by_id.get(qid, {})
            success_panel = success_judgment.get("panel")
            round_2 = {
                "attempt": 2,
                "outcome": "approved",
                "summary": self._summarize_judge_outcome("approved", success_panel),
                "iteration": 0,
                "stage": "judge",
                "detail": success_judgment.get("feedback", ""),
                "proposed_code": orig.get("code", ""),
                "panel": dict(success_panel) if success_panel else {},
            }
            orig["attempt_history"] = [round_1, round_2]
            all_approved_query_dicts[qid] = orig
            kept.append(success)
            self._log.empty_result_recovered(qid, success.get("question", ""))

        return kept, all_approved_query_dicts, failed_queries

    def _empty_plan(self, q_copy: dict) -> QueryPlan:
        """Build a minimal schema-valid plan when none was threaded in.

        The traceable schema requires a ``structured_plan``; this defensive
        fallback (used only if assembly is ever called without a plan) records the
        query's question with no decomposition steps rather than dropping the
        field.
        """
        if self.kind == "PANDAS":
            return PandasQueryPlan(
                question=q_copy.get("question", "") or "",
                question_keywords=[],
                plan_keywords=[],
                steps=[],
                table_links=[],
            )
        return SQLQueryPlan(
            question=q_copy.get("question", "") or "",
            question_keywords=[],
            plan_keywords=[],
            steps=[],
            table_links=[],
        )

    @staticmethod
    def _accumulate_tokens(total: dict, partial: Any) -> None:
        """Add a usage dict into ``total`` in place (missing keys contribute 0)."""
        if not isinstance(partial, dict):
            return
        for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
            total[key] += partial.get(key, 0)


# ── Multi-table entry point ───────────────────────────────────────────────────
# Multi-table statement-generation agent.

class StatementAgent(StatementOrchestrator):
    """Multi-table entry point for the statement-generation orchestrator.

    Its ``generate_statements`` keeps the multi-table positional signature and
    delegates to the orchestrator's multi-table adapter (``_run(mode="multi", ...)``).
    """

    def generate_statements(
        self,
        dataset_paths,
        aliases,
        kind,
        match,
        involved_cols,
        metadatas,
        max_cols: int = 10,
        sample_size: int = 5,
    ):
        return self._run(
            mode=MULTI,
            dataset_paths=dataset_paths,
            aliases=aliases,
            kind=kind,
            match=match,
            involved_cols=involved_cols,
            metadata=metadatas,
            max_cols=max_cols,
            sample_size=sample_size,
        )


# ── Single-table entry point ──────────────────────────────────────────────────
# Single-table statement-generation agent.

class SingleStatementAgent(StatementOrchestrator):
    """Single-table entry point for the statement-generation orchestrator.

    IMPORTANT: the single-table call site invokes
    ``generate_statements(csv_path, aliases, kind, metadata, max_cols, sample_size)``,
    so this class's ``generate_statements`` MUST accept the SINGLE-table
    positional signature ``(dataset_path, alias, kind, metadata, ...)`` — NOT the
    multi-table one — and forward to the orchestrator's single-table adapter
    (``generate_statements_single`` -> ``_run(mode="single", ...)``).
    """

    def generate_statements(
        self,
        dataset_path,
        alias,
        kind,
        metadata,
        max_cols: int = 10,
        sample_size: int = 5,
    ):
        return self.generate_statements_single(
            dataset_path,
            alias,
            kind,
            metadata,
            max_cols=max_cols,
            sample_size=sample_size,
        )
