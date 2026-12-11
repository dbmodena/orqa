"""The OrQA paper's Scorer, as a second judge of nominated pairs.

Ported from the paper's code (commit f1328f2, ``orqa/agents/debate.py`` and
``scripts/orqa_3_evaluation.py``): ``scorer_solvers`` agents (3) score a pair
of tables 0-10 from the two tables' portal metadata and 5 sample rows; over
``scorer_rounds`` rounds (2) each agent then reads its ring neighbours'
answers (with 3 agents: the other two) and answers again; the final score is
the most common last answer, and the pair is kept at >= ``scorer_threshold``
(8). An answer without a readable score counts as -1, as in the paper.

What differs from the paper, on purpose or by necessity:
- one verdict per table pair (the paper scored each matched column pair, but
  its prompt showed no column: the scorer was column-blind);
- the model is the pipeline's (qwen3 on the dedicated endpoint), not
  Qwen2.5-7B;
- the prompt is filled from OrQA's normalized metadata: package = title,
  organisation = publisher (no separate title or description), jurisdiction
  = the portal, keywords and tags = tags (one field);
- ties between equally common last answers go to the lowest score (the
  paper's ``max(set(answers), key=answers.count)`` returns the first in set
  order, which for small non-negative integers is the lowest);
- the paper's agents also heard their own intermediate answer through the
  default topic (a quirk of its message routing); here each agent reads
  exactly its neighbours'.

No gate runs before the Scorer: it judges every pair left after eligibility
and the pair memory rule. Its verdicts go to ``pair_scores{_semantic}.json``.
"""

from __future__ import annotations

import collections
import hashlib
import random
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Optional

import polars as pl

from ..agent.llm_client.LLMClient import LLMClient
from ..agent.llm_client.messages import sanitize_messages
from ..utils import take_columns

ANSWER = re.compile(r"answer: (\d+)")


class ScorerLLM(LLMClient):
    """The pipeline's primary model, called with a message history."""

    def chat(self, messages: list[dict], max_tokens: int = 400) -> tuple[str, dict]:
        usage_total = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
        args = {
            "model": "primary",
            "messages": sanitize_messages(messages),
            **self._default_temperature_kwargs(self.config["model"]),
            "max_tokens": max_tokens if not self.primary_max_output_tokens else min(max_tokens, self.primary_max_output_tokens),
        }
        for attempt in range(self.max_retries):
            try:
                response = self._completion_with_backoff(args)
                usage = response["usage"]
                for key in usage_total:
                    usage_total[key] += usage.get(key, 0) or 0
                return response["choices"][0]["message"]["content"] or "", usage_total
            except Exception:  # noqa: BLE001 — a failed call is an unreadable answer (-1)
                if attempt < self.max_retries - 1:
                    time.sleep(self.retry_delay)
        return "", usage_total


def _system(min_score: int, max_score: int) -> str:
    return (
        "You are an helpful assistant in tabular data comprehension. "
        "Your task is to evaluate pairs of candidate tables for a SQL operation "
        "by providing a numerical score. If given, reason on other assistants observations. "
        "Limit your output to 50 words, "
        f"and your final answer should be a single integer number, between {min_score} and {max_score}. "
        "Respond with the form:\n"
        "Answer: <your numerical score here>\n"
        "Explanation: <your concise explanation>"
    )


def _rows_text(df: pl.DataFrame, n_rows: int, max_columns: int, seed: int) -> str:
    """``n_rows`` random rows (with replacement, as the paper) of the first
    ``max_columns`` columns, with the header."""
    if df.height == 0:
        return "(no rows)"
    from ..utils import FORMAT_LOCK

    sample = take_columns(df, df.columns[:max_columns]).sample(n=n_rows, with_replacement=True, seed=seed)
    frame = sample.to_pandas()
    # to_string(max_colwidth=...) sets pandas' process-wide display option for
    # the call: concurrent renders would truncate at each other's width.
    with FORMAT_LOCK:
        return frame.to_string(index=False, max_colwidth=60)


def _table_text(meta: dict, name: str, df: pl.DataFrame, portal: str, cfg_cd, seed: int, first: bool) -> str:
    notes = str(meta.get("description") or "")[: cfg_cd.scorer_notes_chars]
    publisher = meta.get("publisher") or ""
    rows = _rows_text(df, cfg_cd.scorer_sample_rows, cfg_cd.scorer_max_columns, seed)
    rows_label = "Example rows with schema:\n" if first else "Example rows: "
    return (
        f"The table '{meta.get('resource_name') or meta.get('title') or name}' belongs to the package "
        f"'{meta.get('title') or ''}'. "
        f"This package is published by the organisaztion '{publisher}', titled as '{publisher}' that is about "
        f"'{meta.get('responsible_entity') or ''}', under the jurisdiction '{portal}'. "
        f"The table description is: {notes}.\n"
        f"Keywords and tags about it are: {meta.get('tags') or ''}.\n"
        f"{rows_label}{rows}"
    )


def question(q_meta: dict, q_name: str, Q: pl.DataFrame, r_meta: dict, r_name: str, R: pl.DataFrame,
             portal: str, cfg_cd, seed: int) -> str:
    """The paper's question for one pair of tables."""
    return (
        "Consider the following information:\n"
        + _table_text(q_meta, q_name, Q, portal, cfg_cd, seed, first=True)
        + f"\n{'-' * 50}\n"
        + _table_text(r_meta, r_name, R, portal, cfg_cd, seed + 1, first=False)
        + f"\n{'-' * 50}\n"
        "Define a relationship quality score for the two tables. "
        "Focus on the meaningfulness of a potential operation between the given tables. "
    )


def parse_answer(text: str, min_score: int, max_score: int) -> int:
    m = ANSWER.search((text or "").lower())
    if not m:
        return -1
    answer = int(m.group(1))
    return answer if min_score <= answer <= max_score else -1


def final_answer(answers: list[int]) -> int:
    counts = collections.Counter(answers)
    best = max(counts.values())
    return min(a for a, c in counts.items() if c == best)


class PaperScorer:
    def __init__(self, cfg):
        self.cd = cfg.candidates_discovery
        self.config_path = cfg.llm_config_path / "litellm.yaml"
        self.portal = Path(cfg.write_path).name
        self.seed = cfg.seed
        self._local = threading.local()
        self._pool = ThreadPoolExecutor(max_workers=max(1, self.cd.scorer_solvers))

    def _llm(self) -> ScorerLLM:
        llm = getattr(self._local, "llm", None)
        if llm is None:
            llm = ScorerLLM(self.config_path)
            self._local.llm = llm
        return llm

    def _call(self, messages: list[dict]) -> tuple[str, dict]:
        return self._llm().chat(messages, max_tokens=self.cd.scorer_max_tokens)

    def score(self, q_meta: dict, q_name: str, Q: pl.DataFrame, r_meta: dict, r_name: str, R: pl.DataFrame) -> dict:
        cd = self.cd
        lo, hi = cd.scorer_min_score, cd.scorer_max_score
        seed = random.Random(f"{self.seed}:{q_name}:{r_name}").randrange(1 << 30)
        task = question(q_meta, q_name, Q, r_meta, r_name, R, self.portal, cd, seed)
        first = (
            f"Give a score for the following task:\n{task}\n"
            "Explain briefly your reasoning. Your final answer should be a single integer number, "
            f"between {lo} and {hi}, respond with the form:\n"
            "Answer: <your numberical score here>\n"
            "Explanation: <your concise explanation>"
        )
        n = max(1, cd.scorer_solvers)
        system = {"role": "system", "content": _system(lo, hi)}
        histories = [[system, {"role": "user", "content": first}] for _ in range(n)]
        answers: list[list[int]] = [[] for _ in range(n)]
        tokens = 0
        for round_no in range(max(1, cd.scorer_rounds)):
            results = list(self._pool.map(self._call, histories))
            contents = []
            for i, (text, usage) in enumerate(results):
                tokens += usage.get("total_tokens", 0)
                histories[i].append({"role": "assistant", "content": text})
                answers[i].append(parse_answer(text, lo, hi))
                contents.append(text)
            if round_no + 1 < cd.scorer_rounds:
                for i in range(n):
                    neighbours = sorted({(i - 1) % n, (i + 1) % n} - {i}) if n > 1 else []
                    prompt = "These are the evaluations from other agents:\n"
                    for j in neighbours:
                        prompt += f"One agent evaluation: {contents[j]}\n"
                    prompt += (
                        "Using the evaluations from other agents as additional information, "
                        "provide your score to the current table pairs. "
                        f"The original task is {task}. "
                    )
                    histories[i].append({"role": "user", "content": prompt})
        final = final_answer([a[-1] for a in answers])
        return {
            "final": final,
            "kept": final >= cd.scorer_threshold,
            "answers": answers,
            "tokens": tokens,
            # The question's fingerprint (sample rows included), to trace a rerun.
            "question_sha1": hashlib.sha1(task.encode()).hexdigest(),
        }

    def close(self) -> None:
        self._pool.shutdown(wait=False)
