"""Memory guards for runs on a shared machine without swap.

On 2026-11-16 the nyc statements run froze the whole machine for two hours:
the kernel's OOM killer acts only after the page cache is gone, and with no
swap the machine thrashes long before that. The run's own cgroup cap (85 GB)
never applied, because the other users already held 25-60 GB of the 125.
So the guards here measure what the MACHINE still has free, not only the cap:

- ``check_load``: before a table is read, its in-memory size is estimated
  from a decoded sample of rows; a table that would leave less than the
  floor free is refused (``InsufficientMemoryError``), and the group is
  skipped with no entry written, so a later run retries it.
- ``sandbox_should_stop``: the code sandbox's parent stops a child whose
  run takes the machine under the floor (``QueryValidator.run_in_sandbox``).
- ``start_watchdog``: a thread that, under a lower hard floor, kills the
  sandbox children and then, if memory is still short, ends the run itself:
  a stopped run resumes from its saved groups, a frozen machine stops everyone.
- ``release_unused``: Arrow's allocator (mimalloc) keeps freed memory for
  reuse; after a 44 GB table the run held ~40 GB it no longer used through
  the next groups. Released after every group and before every check.

Floors: ``ORQA_MEMORY_FLOOR_GB`` (default 8) and ``ORQA_MEMORY_HARD_FLOOR_GB``
(default 3).
"""
from __future__ import annotations

import gc
import json
import logging
import multiprocessing as mp
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

GB = 1024 ** 3


def _floor_from_env(name: str, default_gb: float) -> int:
    try:
        return int(float(os.environ.get(name, default_gb)) * GB)
    except ValueError:
        return int(default_gb * GB)


# Free memory the machine must keep: loads and sandboxed code stop above it.
FLOOR_BYTES = _floor_from_env("ORQA_MEMORY_FLOOR_GB", 8)
# Below this the run stops itself (after killing its sandbox children).
HARD_FLOOR_BYTES = _floor_from_env("ORQA_MEMORY_HARD_FLOOR_GB", 3)

# Peak while reading a table / the table's in-memory size: Arrow buffers and
# the pandas frame coexist during the conversion. Measured 1.54 on nyc
# 74wj-s5ij (69 / 44.8 GB) and 1.47 on 8h5j-fqxa (4.9 / 3.35 GB).
LOAD_PEAK_FACTOR = 1.6
# Rows decoded to estimate a parquet table's size per row (an instant read;
# 3.5 GB estimated vs 3.35 GB measured on 8h5j-fqxa, 42.0 vs 44.8 on 74wj-s5ij).
# The file's own metadata cannot say: dictionary-encoded text is 5x smaller
# in the file than decoded (8h5j-fqxa: 0.64 GB "uncompressed", 3.35 GB frame).
SAMPLE_ROWS = 20_000
# A CSV's frame per byte of file (text and numbers parsed from text).
CSV_FRAME_PER_FILE_BYTE = 2.0
# The sandbox stops a child only when the machine dropped this much since the
# child started: memory others took while it ran is not its doing.
SANDBOX_MIN_GROWTH_BYTES = 1 * GB
# Exit status of a run the watchdog stopped (run_portal.sh logs it).
WATCHDOG_EXIT_STATUS = 75
# A sandbox child's own memory cap (kernel-enforced, see child_cap_begin):
# at most this, at least SANDBOX_MIN_BYTES, else the free memory over the
# floor shared among the children running.
SANDBOX_MAX_BYTES = _floor_from_env("ORQA_SANDBOX_MAX_GB", 32)
SANDBOX_MIN_BYTES = 1 * GB
# Under the hard floor with this process small, others hold the memory: heavy
# work (loads, code runs) pauses up to this long before the run stops.
PAUSE_MAX_SECONDS = int(float(os.environ.get("ORQA_MEMORY_PAUSE_MINUTES", 30)) * 60)
# ... "small": under this share of the machine's memory.
OWN_RSS_STOP_SHARE = 0.25
# check_load waits this long for memory before refusing a table.
LOAD_WAIT_SECONDS = int(float(os.environ.get("ORQA_LOAD_WAIT_MINUTES", 10)) * 60)

MEMINFO = Path("/proc/meminfo")
PROC_SELF_CGROUP = Path("/proc/self/cgroup")
CGROUP_ROOT = Path("/sys/fs/cgroup")


class InsufficientMemoryError(MemoryError):
    """A table that would not fit in the memory the machine has free."""


def gb(n: Optional[float]) -> str:
    return "?" if n is None else f"{n / GB:.1f} GB"


def _machine_available() -> Optional[int]:
    try:
        with open(MEMINFO) as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
    except (OSError, ValueError, IndexError):
        pass
    return None


def _cgroup_headroom() -> Optional[int]:
    """The smallest ``memory.max`` minus usage over this process's cgroup and
    its ancestors (``None`` when none is capped). Page cache counts as usage
    in ``memory.current`` but is reclaimable, so ``file`` is subtracted."""
    try:
        line = next(l for l in PROC_SELF_CGROUP.read_text().splitlines() if l.startswith("0::"))
    except (OSError, StopIteration):
        return None
    node = CGROUP_ROOT / line.split("::", 1)[1].strip().lstrip("/")
    headroom: Optional[int] = None
    while True:
        try:
            limit = (node / "memory.max").read_text().strip()
            if limit != "max":
                used = int((node / "memory.current").read_text())
                for stat in (node / "memory.stat").read_text().splitlines():
                    key, _, value = stat.partition(" ")
                    if key == "file":
                        used -= int(value)
                        break
                room = int(limit) - used
                headroom = room if headroom is None else min(headroom, room)
        except (OSError, ValueError):
            pass
        if node == CGROUP_ROOT or node.parent == node:
            break
        node = node.parent
    return headroom


def cgroup_limit_bytes() -> Optional[int]:
    """The tightest ``memory.max`` over this process's cgroup and its
    ancestors (the run's cap), or ``None`` when none is set."""
    node = _own_cgroup()
    limit: Optional[int] = None
    while node is not None:
        try:
            value = (node / "memory.max").read_text().strip()
            if value != "max":
                limit = int(value) if limit is None else min(limit, int(value))
        except (OSError, ValueError):
            pass
        if node == CGROUP_ROOT or node.parent == node:
            break
        node = node.parent
    return limit


def available_bytes() -> Optional[int]:
    """What this run can still allocate: the machine's ``MemAvailable``, or
    its cgroup's headroom when that is lower (``None`` when neither is known)."""
    values = [v for v in (_machine_available(), _cgroup_headroom()) if v is not None]
    return min(values) if values else None


def release_unused() -> None:
    """Hand freed memory back to the system (Python garbage, Arrow's pool,
    glibc's free lists)."""
    gc.collect()
    try:
        import pyarrow as pa

        pa.default_memory_pool().release_unused()
    except Exception:  # noqa: BLE001 — best effort
        pass
    _malloc_trim()


def _malloc_trim() -> None:
    """glibc keeps freed heap memory for reuse; numpy and pandas buffers that
    are not Arrow's stay counted against the machine until trimmed."""
    try:
        import ctypes

        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:  # noqa: BLE001 — not glibc, or no libc: nothing to trim
        pass


def rss_bytes(pid: Optional[int] = None) -> Optional[int]:
    """Resident memory of ``pid`` (this process by default)."""
    try:
        with open(f"/proc/{pid or 'self'}/statm") as f:
            return int(f.read().split()[1]) * os.sysconf("SC_PAGE_SIZE")
    except (OSError, ValueError, IndexError):
        return None


def _machine_total() -> Optional[int]:
    try:
        with open(MEMINFO) as f:
            for line in f:
                if line.startswith("MemTotal:"):
                    return int(line.split()[1]) * 1024
    except (OSError, ValueError, IndexError):
        pass
    return None


_log_lock = threading.Lock()


def log_memory(event: str, **fields) -> None:
    """Append one JSON line to ``$ORQA_MEMORY_LOG`` (no file: no log): the
    event, free memory, this process's RSS and ``fields``. Thresholds are
    calibrated from these lines, not guessed."""
    path = os.environ.get("ORQA_MEMORY_LOG")
    if not path:
        return
    free, rss = available_bytes(), rss_bytes()
    line = {
        "t": round(time.time(), 1), "pid": os.getpid(), "event": event,
        "free_gb": None if free is None else round(free / GB, 2),
        "rss_gb": None if rss is None else round(rss / GB, 2),
        **fields,
    }
    try:
        with _log_lock, open(path, "a") as f:
            f.write(json.dumps(line, default=str) + "\n")
    except OSError:
        pass


def estimate_load_bytes(path: Path) -> Optional[int]:
    """Peak memory of reading ``path`` whole, or ``None`` when unknown."""
    path = Path(path)
    try:
        if path.suffix == ".parquet":
            import pyarrow.parquet as pq

            parquet = pq.ParquetFile(path)
            rows = parquet.metadata.num_rows
            if rows == 0:
                return 0
            batch = next(parquet.iter_batches(batch_size=SAMPLE_ROWS), None)
            if batch is None or batch.num_rows == 0:
                return None
            frame = batch.to_pandas()
            per_row = frame.memory_usage(deep=True).sum() / len(frame)
            return int(per_row * rows * LOAD_PEAK_FACTOR)
        if path.suffix == ".csv":
            return int(path.stat().st_size * CSV_FRAME_PER_FILE_BYTE * LOAD_PEAK_FACTOR)
    except Exception:  # noqa: BLE001 — an unreadable file fails in the reader
        return None
    return None


def check_load(path: Path) -> None:
    """Refuse to read ``path`` when it would leave the machine under the floor.

    Waits first: while the watchdog has paused heavy work, and then up to
    ``LOAD_WAIT_SECONDS`` for memory others hold to come back."""
    need = estimate_load_bytes(path)
    if not need:
        return
    wait_if_paused(f"loading {Path(path).name}")
    release_unused()
    free = available_bytes()
    waited = 0.0
    while free is not None and need > free - FLOOR_BYTES and waited < LOAD_WAIT_SECONDS:
        if waited == 0:
            logger.warning("[memory] %s needs ~%s, %s free: waiting up to %d min",
                           Path(path).name, gb(need), gb(free), LOAD_WAIT_SECONDS // 60)
        time.sleep(10)
        waited += 10
        release_unused()
        free = available_bytes()
    log_memory("load_check", table=Path(path).stem, need_gb=round(need / GB, 2), waited_s=waited)
    if free is not None and need > free - FLOOR_BYTES:
        raise InsufficientMemoryError(
            f"{Path(path).name} needs ~{gb(need)} to load and {gb(free)} is free "
            f"(the machine keeps {gb(FLOOR_BYTES)})"
        )


# ----------------------------------------------------------------------
# Size rule
# ----------------------------------------------------------------------
# Tables whose estimated load peak (``estimate_load_bytes``) is over this are
# left out of discovery and generation (user decision, 2026-11-28). The NYC
# giants (taxi trips, 311 requests: 45-95 GB) froze or stalled every run, and
# the study does not need them. 16: the largest table generation handled was
# 13.2 GB (nyc gsgx-6efw); the next sampled one is 53.4 GB; the other portals'
# largest table is under 2 GB. It excludes 27 of nyc's 2,673 tables.
# The workflow's top-level ``max_table_load_gb`` overrides it (null: no limit).
DEFAULT_MAX_TABLE_LOAD_GB = 16.0
# Why a table is left out.
TOO_LARGE = "too_large"
UNREADABLE = "unreadable"   # its first rows cannot be decoded
# Version of the estimates cache. Version 1 (a bare {id: [size, mtime, est]})
# stored an unreadable table as 0; its entries above 0 are kept, the rest
# re-estimated.
_ESTIMATES_VERSION = 2


class TableSizes:
    """Estimated load peak of table files and the size rule over them.

    Estimates are cached in ``cache_path`` (JSON, ``{"version": 2, "tables":
    {stem: [size, mtime, estimate]}}``) and recomputed when a file's size or
    mtime changes; ``None`` marks a table whose first rows cannot be decoded.
    Discovery's pair memory rule and generation share the one cache.
    """

    def __init__(self, cache_path: Optional[Path] = None,
                 max_gb: Optional[float] = DEFAULT_MAX_TABLE_LOAD_GB):
        self.cache_path = Path(cache_path) if cache_path is not None else None
        self.max_bytes = None if max_gb is None else int(max_gb * GB)
        self._lock = threading.Lock()
        self._cache = self._read()

    def _read(self) -> dict:
        if self.cache_path is None or not self.cache_path.exists():
            return {}
        try:
            data = json.loads(self.cache_path.read_text())
        except (OSError, ValueError):
            return {}
        if not isinstance(data, dict):
            return {}
        if data.get("version") == _ESTIMATES_VERSION:
            return dict(data.get("tables") or {})
        # Version 1: 0 meant empty OR unreadable; only positive values are kept.
        return {k: v for k, v in data.items()
                if isinstance(v, list) and len(v) == 3 and isinstance(v[2], int) and v[2] > 0}

    def _write(self) -> None:
        if self.cache_path is None:
            return
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.cache_path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"version": _ESTIMATES_VERSION, "tables": self._cache}))
        tmp.replace(self.cache_path)

    def estimates(self, files: dict, workers: int = 4) -> dict:
        """``{stem: bytes or None}`` for ``files`` (``{stem: path}``); ``None``:
        unreadable or missing."""
        out: dict = {}
        todo = []
        for stem, file in files.items():
            try:
                stat = Path(file).stat()
            except OSError:
                out[stem] = None
                continue
            key = [stat.st_size, int(stat.st_mtime)]
            with self._lock:
                entry = self._cache.get(stem)
            if entry and entry[:2] == key:
                out[stem] = entry[2]
            else:
                todo.append((stem, Path(file), key))
        if not todo:
            return out
        if len(todo) > 20:
            print(f"Estimating the load size of {len(todo)} tables (size rule, pair memory rule)...")

        def one(item):
            stem, file, key = item
            return stem, key, estimate_load_bytes(file)

        if workers > 1 and len(todo) > 1:
            with ThreadPoolExecutor(workers) as pool:
                done = list(pool.map(one, todo))
        else:
            done = [one(item) for item in todo]
        with self._lock:
            for stem, key, est in done:
                out[stem] = None if est is None else int(est)
                self._cache[stem] = key + [out[stem]]
            self._write()
        return out

    def reason(self, estimate: Optional[int]) -> Optional[str]:
        """``UNREADABLE``, ``TOO_LARGE`` or ``None`` (the table is usable)."""
        if estimate is None:
            return UNREADABLE
        if self.max_bytes is not None and estimate > self.max_bytes:
            return TOO_LARGE
        return None

    def describe(self, name: str, estimate: Optional[int]) -> Optional[str]:
        """One line saying why ``name`` is left out, or ``None``."""
        why = self.reason(estimate)
        if why == UNREADABLE:
            return f"{name} is left out: its first rows cannot be decoded (unreadable file)"
        if why == TOO_LARGE:
            return (f"{name} is left out: it needs ~{gb(estimate)} to load, over the "
                    f"{gb(self.max_bytes)} table limit (max_table_load_gb)")
        return None

    def exclusion(self, path) -> Optional[str]:
        """Why the table at ``path`` is left out (one line), or ``None``."""
        path = Path(path)
        return self.describe(path.stem, self.estimates({path.stem: path}, workers=1)[path.stem])

    def exclusions(self, paths, workers: int = 4) -> dict:
        """``{stem: line}`` for every table of ``paths`` that is left out."""
        files = {Path(p).stem: Path(p) for p in paths}
        out = {}
        for stem, est in self.estimates(files, workers=workers).items():
            line = self.describe(stem, est)
            if line is not None:
                out[stem] = line
        return out


def sandbox_should_stop(free_at_start: Optional[int]) -> Optional[int]:
    """The free memory to report when a sandbox child must stop, else ``None``:
    the machine is under the floor and dropped by at least
    ``SANDBOX_MIN_GROWTH_BYTES`` since the child started."""
    free = available_bytes()
    if free is None or free >= FLOOR_BYTES:
        return None
    if free_at_start is not None and free_at_start - free < SANDBOX_MIN_GROWTH_BYTES:
        return None
    return free


def sandbox_memory_feedback(free: Optional[int]) -> str:
    return (
        f"The code was stopped: it took the machine down to {gb(free)} of free memory. "
        "Likely cause: a copy of the whole table (df = Table_0.copy()), parsing or "
        "converting a whole text column, or a join/groupby with a huge intermediate.\n"
        "Fix: select the columns you need and filter rows first, then convert only "
        "those; never copy the whole table."
    )


# ----------------------------------------------------------------------
# A kernel-enforced memory cap per sandbox child
# ----------------------------------------------------------------------
# Polling (sandbox_should_stop, every 0.2 s) can be outrun: one conversion of
# a 169M-row column allocated gigabytes inside a tick (2026-11-17). Here each
# child gets its own cap that the kernel enforces at allocation time:
# - cgroup v2, when the run's scope was started with Delegate=yes
#   (scripts/run_guarded.py): this process moves into <scope>/main and each
#   child into <scope>/sb-<n> with memory.max = its allowance, no swap,
#   memory.oom.group = 1. Over the cap the kernel kills that child alone.
#   Pages the child shares with the parent stay charged to the parent.
# - otherwise RLIMIT_DATA in the child, when ORQA_SANDBOX_RLIMIT=1: new
#   allocations past the allowance raise MemoryError. Off by default:
#   allocators that reserve address space can fail early (see the tests).

_child_lock = threading.Lock()
_child_scope: Optional[Path] = None
_child_scope_checked = False
_child_seq = 0
_live_children = 0


def _own_cgroup() -> Optional[Path]:
    try:
        line = next(l for l in PROC_SELF_CGROUP.read_text().splitlines() if l.startswith("0::"))
    except (OSError, StopIteration):
        return None
    return CGROUP_ROOT / line.split("::", 1)[1].strip().lstrip("/")


def _unit_delegated(unit: str) -> bool:
    """Whether the user's systemd unit was started with Delegate=yes. Every
    unit under user@.service is writable by the user, delegated or not, and
    systemd manages the tree of a unit it was not told to delegate."""
    import subprocess

    try:
        out = subprocess.run(
            ["systemctl", "--user", "show", unit, "-p", "Delegate", "--value"],
            capture_output=True, text=True, timeout=10,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return False
    return out == "yes"


def setup_child_cgroups() -> Optional[Path]:
    """The delegated scope sandbox children are capped in, set up once per
    process; ``None`` when this run's cgroup is not delegated to the user."""
    global _child_scope, _child_scope_checked
    with _child_lock:
        if _child_scope_checked:
            return _child_scope
        _child_scope_checked = True
        own = _own_cgroup()
        if own is None:
            return None
        scope = own.parent if own.name == "main" else own
        try:
            if "memory" not in (scope / "cgroup.controllers").read_text().split():
                return None
        except OSError:
            return None
        if not (os.access(scope / "cgroup.procs", os.W_OK)
                and os.access(scope / "cgroup.subtree_control", os.W_OK)
                and _unit_delegated(scope.name)):
            return None
        main = scope / "main"
        try:
            main.mkdir(exist_ok=True)
            # cgroup v2: a group holding processes cannot give its children
            # controllers, so every process of the scope moves into main/.
            for pid in (scope / "cgroup.procs").read_text().split():
                try:
                    (main / "cgroup.procs").write_text(pid)
                except OSError:
                    pass
            if "memory" not in (scope / "cgroup.subtree_control").read_text().split():
                (scope / "cgroup.subtree_control").write_text("+memory")
        except OSError as exc:
            logger.warning("[memory] cannot set up per-child memory caps in %s: %s", scope, exc)
            return None
        _child_scope = scope
        logger.info("[memory] sandbox children get their own memory cap (cgroup %s)", scope)
        return scope


class ChildCap:
    """One sandbox child's memory allowance and, with delegation, its cgroup."""

    __slots__ = ("allowance", "cgroup", "rlimit", "started")

    def __init__(self, allowance: int, cgroup: Optional[Path], rlimit: bool):
        self.allowance = allowance
        self.cgroup = cgroup
        self.rlimit = rlimit
        self.started = time.monotonic()

    @property
    def mechanism(self) -> str:
        return "cgroup" if self.cgroup is not None else ("rlimit" if self.rlimit else "none")


def child_allowance(free: Optional[int], live: int) -> int:
    """The memory a new child may allocate: the free memory over the floor,
    shared among ``live`` children, within [SANDBOX_MIN_BYTES, SANDBOX_MAX_BYTES]."""
    if free is None:
        return SANDBOX_MAX_BYTES
    share = (free - FLOOR_BYTES) // max(1, live)
    return int(max(SANDBOX_MIN_BYTES, min(SANDBOX_MAX_BYTES, share)))


def child_cap_begin() -> ChildCap:
    """In the parent, before forking a sandbox child."""
    global _child_seq, _live_children
    scope = setup_child_cgroups()
    with _child_lock:
        _live_children += 1
        _child_seq += 1
        live, seq = _live_children, _child_seq
    allowance = child_allowance(available_bytes(), live)
    cgroup = None
    if scope is not None:
        cgroup = scope / f"sb-{os.getpid()}-{seq}"
        try:
            cgroup.mkdir()
            (cgroup / "memory.max").write_text(str(allowance))
            try:
                (cgroup / "memory.swap.max").write_text("0")
            except OSError:
                pass
            (cgroup / "memory.oom.group").write_text("1")
        except OSError as exc:
            logger.warning("[memory] cannot create %s: %s", cgroup, exc)
            try:
                cgroup.rmdir()
            except OSError:
                pass
            cgroup = None
    rlimit = cgroup is None and os.environ.get("ORQA_SANDBOX_RLIMIT") == "1"
    return ChildCap(allowance, cgroup, rlimit)


def _vm_data_bytes() -> Optional[int]:
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmData:"):
                    return int(line.split()[1]) * 1024
    except (OSError, ValueError, IndexError):
        pass
    return None


def child_cap_enter(cap: Optional[ChildCap]) -> None:
    """In the child, first thing after the fork: join its cgroup, or set its
    data limit."""
    if cap is None:
        return
    if cap.cgroup is not None:
        try:
            (cap.cgroup / "cgroup.procs").write_text(str(os.getpid()))
            return
        except OSError:
            pass
    if cap.rlimit:
        import resource

        data = _vm_data_bytes()
        if data is None:
            return
        _, hard = resource.getrlimit(resource.RLIMIT_DATA)
        limit = data + cap.allowance
        if hard != resource.RLIM_INFINITY:
            limit = min(limit, hard)
        try:
            resource.setrlimit(resource.RLIMIT_DATA, (limit, hard))
        except (ValueError, OSError):
            pass


def child_cap_end(cap: Optional[ChildCap], exit_code: Optional[int] = None) -> dict:
    """In the parent, once the child is gone: what it used, whether the cap
    stopped it, and the cgroup removed. Logged to the memory log."""
    global _live_children
    if cap is None:
        return {}
    with _child_lock:
        _live_children = max(0, _live_children - 1)
    info = {"mechanism": cap.mechanism, "allowance_gb": round(cap.allowance / GB, 2),
            "seconds": round(time.monotonic() - cap.started, 1), "exit": exit_code}
    if cap.cgroup is not None:
        try:
            info["peak_gb"] = round(int((cap.cgroup / "memory.peak").read_text()) / GB, 2)
        except (OSError, ValueError):
            pass
        try:
            for line in (cap.cgroup / "memory.events").read_text().splitlines():
                key, _, value = line.partition(" ")
                if key == "oom_kill":
                    info["oom_kill"] = int(value)
        except (OSError, ValueError):
            pass
        for _ in range(50):
            try:
                cap.cgroup.rmdir()
                break
            except OSError:
                time.sleep(0.1)   # the killed child may still be leaving
    info["capped"] = bool(info.get("oom_kill")) or (cap.rlimit and exit_code is not None and exit_code < 0)
    log_memory("sandbox_child", **info)
    return info


def child_cap_feedback(cap: ChildCap) -> str:
    """What the model is told when the cap stopped its code."""
    return (
        f"The code was stopped: it needed more than {gb(cap.allowance)} of new memory "
        "on top of the loaded tables (its memory cap). Likely cause: a copy of the whole "
        "table (df = Table_0.copy()), parsing or converting a whole text column, or a "
        "join/groupby with a huge intermediate.\n"
        "Fix: select the columns you need and filter rows first, then convert only "
        "those; never copy the whole table."
    )


# ----------------------------------------------------------------------
# Pause (instead of stopping the run when others hold the memory)
# ----------------------------------------------------------------------

_paused = threading.Event()


def wait_if_paused(what: str) -> None:
    """Block heavy work while the watchdog has paused it (at most
    PAUSE_MAX_SECONDS; the watchdog stops the run after that)."""
    if not _paused.is_set():
        return
    logger.warning("[memory] paused: %s waits for memory to come back", what)
    start = time.monotonic()
    while _paused.is_set() and time.monotonic() - start < PAUSE_MAX_SECONDS:
        time.sleep(1)


# ----------------------------------------------------------------------
# Watchdog
# ----------------------------------------------------------------------

_watchdog: Optional[threading.Thread] = None


def _stop_run(free: Optional[int]) -> None:
    message = (
        f"[memory] stopping the run: the machine has {gb(free)} free, under the "
        f"{gb(HARD_FLOOR_BYTES)} hard floor (ORQA_MEMORY_HARD_FLOOR_GB); "
        "saved groups are kept, a restart resumes after them."
    )
    logger.critical(message)
    for stream in (sys.stdout, sys.stderr):
        try:
            print(message, file=stream, flush=True)
        except Exception:  # noqa: BLE001
            pass
    os._exit(WATCHDOG_EXIT_STATUS)


_pause_started: Optional[float] = None


def watchdog_step(settle_seconds: float = 2.0) -> None:
    """One check. Under the hard floor: kill the sandbox children; still
    under it after ``settle_seconds`` and a release, stop the run when this
    process holds a large share of the machine (it is the cause), else pause
    heavy work (loads, code runs) until free memory is back over the floor,
    stopping the run only if that takes over PAUSE_MAX_SECONDS."""
    global _pause_started
    free = available_bytes()
    if free is None:
        return
    if _paused.is_set():
        if free < HARD_FLOOR_BYTES:
            for child in mp.active_children():
                child.kill()
        if free >= FLOOR_BYTES:
            logger.warning("[memory] %s free again: resuming after %.0f s paused",
                           gb(free), time.monotonic() - (_pause_started or time.monotonic()))
            log_memory("pause_end", paused_s=round(time.monotonic() - (_pause_started or 0), 1))
            _paused.clear()
            _pause_started = None
        elif free < HARD_FLOOR_BYTES and time.monotonic() - (_pause_started or 0) > PAUSE_MAX_SECONDS:
            _stop_run(free)
        return
    if free >= HARD_FLOOR_BYTES:
        return
    children = mp.active_children()
    for child in children:
        logger.warning("[memory] %s free: killing sandbox process %s", gb(free), child.pid)
        child.kill()
    if children:
        time.sleep(settle_seconds)
        free = available_bytes()
        if free is None or free >= HARD_FLOOR_BYTES:
            return
    release_unused()
    free = available_bytes()
    if free is None or free >= HARD_FLOOR_BYTES:
        return
    own, total = rss_bytes(), _machine_total()
    if own is not None and total is not None and own < OWN_RSS_STOP_SHARE * total:
        logger.warning("[memory] %s free and this run holds %s: others hold the memory; "
                       "pausing loads and code runs (up to %d min)", gb(free), gb(own),
                       PAUSE_MAX_SECONDS // 60)
        log_memory("pause_start", own_gb=round(own / GB, 2))
        _pause_started = time.monotonic()
        _paused.set()
        return
    _stop_run(free)


def start_watchdog(interval: float = 0.5) -> None:
    """Run ``watchdog_step`` every ``interval`` seconds in a daemon thread
    (once per process)."""
    global _watchdog
    if _watchdog is not None and _watchdog.is_alive():
        return

    def loop() -> None:
        while True:
            try:
                watchdog_step()
            except Exception:  # noqa: BLE001 — the watchdog never dies
                logger.exception("[memory] watchdog check failed")
            time.sleep(interval)

    _watchdog = threading.Thread(target=loop, name="orqa-memory-watchdog", daemon=True)
    _watchdog.start()
