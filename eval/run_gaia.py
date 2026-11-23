"""GAIA text leg driver: coco chat one turn per question, extractor-only scoring.

Runnable from the repo root on the eval node:
    uv run --with pyyaml,datasets python eval/run_gaia.py --run-id <id>
Dry-run helpers:
    python eval/run_gaia.py --print-ids     # compute + print the subset
Stdout carries progress; per-task artifacts land under
eval/results/<run-id>/gaia/<leg>/<task-id>/{workspace,data,result.json}.
"""

import argparse
import asyncio
import json
import os
import random
import shutil
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
EVAL_DIR = Path(__file__).resolve().parent
LEGS_FILE = EVAL_DIR / "legs.yaml"
RESULTS_ROOT = EVAL_DIR / "results"
sys.path.insert(0, str(EVAL_DIR / "scorer"))

from gaia_score import score  # noqa: E402  (eval/scorer is not a package)
#: One line: `coco chat` reads one turn per stdin line, so the question
#: travels as TASK.md in the task workspace and the prompt stays atomic.
PROMPT_TEMPLATE = (
    "Read TASK.md in the current directory and answer the question it asks. "
    "Output only the final answer."
)


def load_legs() -> dict:
    """Parse eval/legs.yaml; yaml is lazy so --help needs no dependencies."""
    import yaml

    return yaml.safe_load(LEGS_FILE.read_text())


def _load_gaia_rows(legs: dict) -> list[dict]:
    """GAIA validation rows from the local pre-download or the hub."""
    local = Path(legs["gaia"].get("local_path", ""))
    if local.is_dir():
        from datasets import load_from_disk

        return list(load_from_disk(str(local)))
    from datasets import load_dataset

    return list(load_dataset("gaia-benchmark/GAIA", "2023_all", split="validation"))

def gaia_subset(legs: dict) -> list[dict]:
    """The frozen subset, or the computed one with a loud freeze warning.

    ``ids: pending-first-download`` keeps smoke runs possible while forcing
    the first full run to paste the concrete ids back into legs.yaml.
    """
    gaia = legs["gaia"]
    frozen = gaia.get("ids")
    frozen = frozen if isinstance(frozen, list) and frozen else None
    if frozen is None:
        print(_PENDING_WARNING, file=sys.stderr)
    rows = _load_gaia_rows(legs)
    pool = [
        r
        for r in rows
        if r["task_id"] != "0-0-0-0-0"
        and not r["file_name"]
        and r["Final answer"]
    ]
    pool_ids = sorted(r["task_id"] for r in pool)
    wanted = set(frozen) if frozen else set(pool_ids)
    if wanted - set(pool_ids):
        raise SystemExit(
            f"{len(wanted - set(pool_ids))} frozen ids are missing from the "
            "text-only pool; the dataset changed under the frozen subset"
        )
    chosen = [r for r in rows if r["task_id"] in wanted]
    n = int(gaia.get("n", 30))
    if len(chosen) > n:
        chosen = random.Random(legs["seed"]).sample(chosen, n)
    return chosen

_PENDING_WARNING = (
    "WARNING: gaia ids are pending-first-download; the subset is computed "
    "live per the preregistered procedure. Freeze the ids into legs.yaml "
    "before any full run counts."
)


def leg_slug(kind: str, selection: str) -> str:
    """``coco`` + ``agw/mid-model`` becomes ``coco.agw-mid-model``."""
    return f"{kind}.{selection.replace('/', '-')}"


#: The exit code the core derives from the provider's status contract when a
#: turn is refused for rate limiting. A run that sees it cannot produce valid
#: data, so it stops instead of burning the rest of the queue. This is the
#: only quota signal: stderr carries tool output and answers too, so text
#: matching is not a contract.
QUOTA_EXIT = 75
#: A quota refusal is retried this many times per task before the task is
#: recorded as a failure; several consecutive task failures stop the run.
QUOTA_RETRIES = 2
QUOTA_TRIP_AFTER = 3

#: ``ERROR`` event categories that name a provider-side failure worth rerunning:
#: ``provider`` is the catch-all (timeouts, connection errors), ``server`` is an
#: upstream 5xx. Quota, billing and auth are decided once and never retried.
PROVIDER_RETRY_CATEGORIES = frozenset({"provider", "server"})
#: Last-resort markers when a cell has no trace: a nonzero exit plus one of
#: these in stdout/stderr is a provider failure. stdout/stderr also carry tool
#: output and answers, so this never applies when the trace exists.
PROVIDER_ERROR_MARKERS = (
    "connection error",
    "connection reset",
    "connection refused",
    "request timed out",
    "upstream connect error",
    "bad gateway",
    "service unavailable",
    "gateway timeout",
    "internal server error",
    "overloaded",
)
#: Backoff before the n-th provider retry, capped so a long outage settles.
PROVIDER_RETRY_BASE = 15.0
PROVIDER_RETRY_CAP = 120.0
#: Cell artifacts a provider retry must not inherit; the cell dir itself stays.
CELL_ARTIFACTS = (
    "workspace",
    "data",
    "config-home",
    "result.json",
    "session.jsonl",
    "events.jsonl",
)


def provider_retry_delay(attempt: int) -> float:
    """Seconds to wait before provider retry ``attempt`` (1-based)."""
    return min(PROVIDER_RETRY_BASE * attempt, PROVIDER_RETRY_CAP)


class ProviderRetryStats:
    """Run-wide provider-retry counters, for the run-level summary line."""

    def __init__(self) -> None:
        self.retries = 0
        self.exhausted = 0

    def summary(self) -> str:
        return f"provider retries: {self.retries}, exhausted cells: {self.exhausted}"


def _last_trace_error(trace_path: Path) -> dict | None:
    """The last ``ERROR`` event's detail in one trace, or ``None``."""
    try:
        lines = trace_path.read_text(errors="replace").splitlines()
    except OSError:
        return None
    detail = None
    for line in lines:
        if not line.strip():
            continue
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(event, dict) or event.get("kind") != "error":
            continue
        raw = event.get("detail")
        detail = dict(raw) if isinstance(raw, dict) else {}
    return detail


def _is_provider_failure(detail: dict | None) -> bool:
    """Whether an ``ERROR`` detail is a retryable provider failure."""
    if not detail:
        return False
    category = str(detail.get("category", "")).lower()
    return category in PROVIDER_RETRY_CATEGORIES


def _output_excerpt(stdout: str, stderr: str) -> str:
    """The last non-empty captured line, for the synthetic error text."""
    for text in (stderr, stdout):
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        if lines:
            return lines[-1][:500]
    return ""


def detect_provider_error(
    trace_path: str | Path | None,
    *,
    stderr: str = "",
    stdout: str = "",
    returncode: int = 0,
) -> dict | None:
    """The provider failure a finished cell carries, else ``None``.

    The trace is authoritative: a final ``ERROR`` event whose category is a
    provider failure (timeouts, connection errors, upstream 5xx) is the signal.
    Only when the trace is missing does a nonzero exit plus a provider marker
    in the captured output count.
    """
    path = Path(trace_path) if trace_path else None
    if path is not None and path.is_file():
        detail = _last_trace_error(path)
        return detail if _is_provider_failure(detail) else None
    if returncode != 0:
        haystack = f"{stdout}\n{stderr}".lower()
        marker = next((m for m in PROVIDER_ERROR_MARKERS if m in haystack), None)
        if marker is not None:
            return {
                "category": "provider",
                "text": f"provider error marker {marker!r}: "
                + _output_excerpt(stdout, stderr),
            }
    return None


def clean_cell(run_dir: Path, extra: tuple[str, ...] = ()) -> None:
    """Delete what a provider retry must not inherit; keep the cell directory.

    ``extra`` names driver-specific artifacts to delete with the shared set.
    The run directory and the shared image cache survive: a retry is the same
    leg and task, not a new run.
    """
    for name in (*CELL_ARTIFACTS, *extra):
        target = run_dir / name
        if target.is_dir():
            shutil.rmtree(target, ignore_errors=True)
        elif target.exists():
            target.unlink(missing_ok=True)
    run_dir.mkdir(parents=True, exist_ok=True)


class Abort:
    """Stop signal shared by every concurrent task.

    ``trip`` stops the whole run (provider quota: no leg can produce data).
    ``stop_leg`` stops one leg only (empty-output streak), so a broken model
    does not take the comparison leg's queue down with it.
    """

    def __init__(self) -> None:
        self.reason: str | None = None
        self._stopped: dict[str, str] = {}
        self.quota_failures = 0

    def quota_task_failed(self) -> None:
        """One task exhausted its quota retries. Rate-limit refusals are
        occasionally jitter, so the run only stops after several tasks in a
        row could not get through."""
        self.quota_failures += 1
        if self.quota_failures >= QUOTA_TRIP_AFTER:
            self.trip("provider quota")

    def trip(self, reason: str) -> None:
        if self.reason is None:
            self.reason = reason

    def stop_leg(self, leg: str, reason: str) -> None:
        self._stopped.setdefault(leg, reason)

    def stop_for(self, leg: str) -> str | None:
        """The not-run message for this leg's pending tasks, or ``None``."""
        if self.reason is not None:
            return f"run aborted: {self.reason}"
        reason = self._stopped.get(leg)
        return f"leg aborted: {reason}" if reason else None

    def summary(self) -> str | None:
        """A non-zero-exit reason when anything stopped, else ``None``."""
        if self.reason is not None:
            return self.reason
        if self._stopped:
            return "stopped legs: " + ", ".join(
                f"{leg} ({reason})" for leg, reason in self._stopped.items()
            )
        return None


class EmptyGate:
    """Per-leg guard: two consecutive empty outputs stop that leg.

    Completion order is the order the driver sees, which under concurrency is
    the only ordering it has; a non-empty or failed task resets the streak.
    """

    def __init__(self, abort: Abort, leg: str) -> None:
        self._abort = abort
        self._leg = leg
        self._streak = 0

    def record(self, empty: bool) -> None:
        self._streak = self._streak + 1 if empty else 0
        if self._streak >= 2:
            self._abort.stop_leg(self._leg, "empty output")
            print(
                f"[{self._leg}] two consecutive empty outputs; stopping the leg",
                file=sys.stderr,
            )

def _default_coco() -> Path:
    """The eval-node venv binary if provisioned, else the repo's own."""
    node = Path("/workspace/coco-eval-venv/bin/coco")
    return node if node.exists() else REPO_ROOT / ".venv/bin/coco"

def archive_session(data_home: Path, task_dir: Path) -> str | None:
    """Copy the newest session transcript from the task's data home.

    The coco leg runs with a per-task ``COCO_DATA_HOME`` so the session JSONL
    is persisted in isolation and archived next to the result.
    """
    sessions = data_home / "sessions"
    if not sessions.is_dir():
        return None
    jsonls = sorted(
        (p for p in sessions.glob("*.jsonl")
         if not p.name.endswith(".reasoning.jsonl")),
        key=lambda p: p.stat().st_mtime,
    )
    if not jsonls:
        return None
    target = task_dir / "session.jsonl"
    shutil.copy2(jsonls[-1], target)
    return str(target)


def transcript_response_meta(session_path: str | None) -> dict:
    """finish_reason/usage from the final assistant message, when recorded.

    coco's assistant messages carry these per-message fields going forward;
    older transcripts and failures leave them out -- .get everywhere, an
    empty dict means absent.
    """
    if not session_path:
        return {}
    try:
        lines = Path(session_path).read_text(errors="replace").splitlines()
    except OSError:
        return {}
    snapshot = None
    for line in reversed(lines):
        if line.strip():
            snapshot = line
            break
    if snapshot is None:
        return {}
    try:
        record = json.loads(snapshot)
    except json.JSONDecodeError:
        return {}
    messages = record.get("messages") if isinstance(record, dict) else None
    if not isinstance(messages, list):
        return {}
    for message in reversed(messages):
        if not isinstance(message, dict) or message.get("role") != "assistant":
            continue
        return {
            key: message[key]
            for key in ("finish_reason", "usage")
            if message.get(key) is not None
        }
    return {}


def task_config_home(cfg: dict, run_dir: Path) -> Path:
    """A per-task config home: the shared tree plus this run's trace path.

    The shared home holds the credentials and the eval profile, and both must
    stay identical across tasks, so the whole tree is copied and only
    ``config.yaml`` gains a section. The trace then lands beside the result
    instead of in the shared directory that concurrent tasks would race on.
    """
    import yaml

    shared = Path(cfg["config_home"])
    home = run_dir / "config-home"
    if shared.is_dir():
        shutil.copytree(shared, home, dirs_exist_ok=True)
    else:
        home.mkdir(parents=True, exist_ok=True)
    config_path = home / "config.yaml"
    config = {}
    if config_path.is_file():
        loaded = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        if isinstance(loaded, dict):
            config = loaded
    config["trace"] = {"path": str(run_dir / "events.jsonl")}
    config_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    return home


def _skip_task(
    row: dict, leg: str, selection: str, cfg: dict, message: str
) -> None:
    """Record a task the aborted run never pulled, so the gap is explicit."""
    task_id = str(row["task_id"])
    run_dir = RESULTS_ROOT / cfg["run_id"] / "gaia" / leg / task_id
    run_dir.mkdir(parents=True, exist_ok=True)
    result = {
        "run_id": cfg["run_id"],
        "benchmark": "gaia",
        "kind": "coco",
        "leg": leg,
        "model": selection,
        "task_id": task_id,
        "level": str(row.get("Level", "")),
        "question": row["Question"],
        "prompt": PROMPT_TEMPLATE,
        "prediction": "",
        "expected": str(row["Final answer"]),
        "score": False,
        "seconds": 0.0,
        "timeout": False,
        "error": message,
        "not_run": True,
        "session_jsonl": None,
        "trace_jsonl": None,
    }
    (run_dir / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=1))
    print(f"[{leg}] {task_id}: SKIPPED ({message})")


async def run_one(
    sem: asyncio.Semaphore,
    row: dict,
    leg: str,
    selection: str,
    cfg: dict,
    abort: Abort,
    gate: EmptyGate,
    stats: ProviderRetryStats,
) -> None:
    """One (question, leg): fresh coco chat turn, score, write artifacts.

    A quota signal in stderr, an empty reply with nothing else to explain it,
    or a run already aborted elsewhere turns this task into a stopped record
    instead of another provider call. A turn that ends in a provider ``ERROR``
    event is retried on a cleaned cell instead of being scored; once the
    retries are spent it lands as a not-run provider error.
    """
    async with sem:
        task_id = str(row["task_id"])
        stopped = abort.stop_for(leg)
        if stopped is not None:
            _skip_task(row, leg, selection, cfg, stopped)
            return
        run_dir = RESULTS_ROOT / cfg["run_id"] / "gaia" / leg / task_id
        run_dir.mkdir(parents=True, exist_ok=True)
        started = time.monotonic()
        retries = 0
        detail = None
        while True:
            workspace = run_dir / "workspace"
            workspace.mkdir(exist_ok=True)
            (workspace / "TASK.md").write_text(str(row["Question"]), encoding="utf-8")
            data_home = run_dir / "data"
            env = dict(os.environ)
            env["COCO_DATA_HOME"] = str(data_home)
            env["COCO_CONFIG_HOME"] = str(task_config_home(cfg, run_dir))
            prompt = PROMPT_TEMPLATE
            timeout_flag = False
            prediction = ""
            error = ""
            stderr_text = ""
            returncode = -1
            attempts = 0
            while True:
                try:
                    # --new: coco chat resumes the latest stored session by
                    # default, and a cell dir may already hold one from an
                    # earlier pass; a scored turn must start from nothing.
                    proc = await asyncio.create_subprocess_exec(
                        cfg["coco"], "chat", "-p", "agent", "--new", "--final-only",
                        "--model", selection,
                        stdout=asyncio.subprocess.PIPE,
                        stderr=asyncio.subprocess.PIPE,
                        stdin=asyncio.subprocess.PIPE,
                        cwd=str(run_dir / "workspace"),
                        env=env,
                    )
                    try:
                        out, err = await asyncio.wait_for(
                            proc.communicate(prompt.encode()), timeout=cfg["timeout"]
                        )
                        prediction = out.decode(errors="replace") if out else ""
                        stderr_text = err.decode(errors="replace") if err else ""
                        returncode = proc.returncode or 0
                        if returncode != 0:
                            error = stderr_text[-2000:]
                    except TimeoutError:
                        timeout_flag = True
                        proc.kill()
                        await proc.communicate()
                except FileNotFoundError:
                    error = f"coco binary not found: {cfg['coco']}"
                if returncode == QUOTA_EXIT and attempts < QUOTA_RETRIES:
                    # Occasional jitter: retry the same task on a fresh data home
                    # after a short backoff instead of giving the run up.
                    attempts += 1
                    await asyncio.sleep(15 * attempts)
                    shutil.rmtree(data_home, ignore_errors=True)
                    prediction = ""
                    stderr_text = ""
                    error = ""
                    returncode = -1
                    continue
                break
            detail = detect_provider_error(
                run_dir / "events.jsonl",
                stderr=stderr_text,
                stdout=prediction,
                returncode=returncode,
            )
            if returncode == QUOTA_EXIT:
                detail = None  # quota keeps its abort semantics
            if detail is not None and retries < cfg["provider_retries"]:
                # A provider failure is not a test result: clean the cell so
                # the retry cannot inherit a half-written workspace or trace.
                retries += 1
                stats.retries += 1
                clean_cell(run_dir)
                await asyncio.sleep(provider_retry_delay(retries))
                continue
            break
        seconds = time.monotonic() - started
        if detail is not None:
            stats.exhausted += 1
            _finish_provider_error(
                row, leg, selection, cfg, run_dir, data_home,
                detail, retries + 1, seconds,
            )
            return
        if returncode == QUOTA_EXIT:
            abort.quota_task_failed()
            error = error or stderr_text[-2000:] or "provider quota"
        elif (
            not timeout_flag
            and returncode == 0
            and not error
            and not prediction.strip()
        ):
            error = "empty output"
            gate.record(True)
        else:
            gate.record(False)
        await _finish_task(row, leg, selection, cfg, run_dir, data_home,
                           prediction, timeout_flag, error, seconds)


def _finish_provider_error(
    row, leg, selection, cfg, run_dir, data_home,
    detail, attempts, seconds,
) -> None:
    """Land the not-run record for a cell that never got past the provider.

    ``provider_error`` keeps it out of the scored-failure taxonomy; ``not_run``
    keeps a resumed run from treating it as completed.
    """
    session = archive_session(data_home, run_dir)
    text = str(detail.get("text", "")).strip() or "provider failure"
    result = {
        "run_id": cfg["run_id"],
        "benchmark": "gaia",
        "kind": "coco",
        "leg": leg,
        "model": selection,
        "task_id": str(row["task_id"]),
        "level": str(row.get("Level", "")),
        "question": row["Question"],
        "prompt": PROMPT_TEMPLATE,
        "prediction": "",
        "expected": str(row["Final answer"]),
        "score": False,
        "seconds": round(seconds, 1),
        "timeout": False,
        "error": f"provider error after {attempts} attempts: {text}",
        "provider_error": True,
        "not_run": True,
        "session_jsonl": session,
        "trace_jsonl": (
            str(run_dir / "events.jsonl")
            if (run_dir / "events.jsonl").is_file()
            else None
        ),
    }
    (run_dir / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=1))
    print(
        f"[{leg}] {result['task_id']}: PROVIDER-ERROR "
        f"(not scored, {attempts} attempts)"
    )




async def _finish_task(
    row, leg, selection, cfg, run_dir, data_home,
    prediction, timeout_flag, error, seconds,
) -> None:
    """Score, archive the transcript, land result.json."""
    expected = str(row["Final answer"])
    session = archive_session(data_home, run_dir)
    result = {
        "run_id": cfg["run_id"],
        "benchmark": "gaia",
        "kind": "coco",
        "leg": leg,
        "model": selection,
        "task_id": str(row["task_id"]),
        "level": str(row.get("Level", "")),
        "question": row["Question"],
        "prompt": PROMPT_TEMPLATE.format(question=row["Question"]),
        "prediction": prediction,
        "expected": expected,
        "score": bool(score(expected, prediction)),
        "seconds": round(seconds, 1),
        "timeout": timeout_flag,
        "error": error,
        "session_jsonl": session,
        "trace_jsonl": (
            str(run_dir / "events.jsonl")
            if (run_dir / "events.jsonl").is_file()
            else None
        ),
    }
    meta = transcript_response_meta(session)
    if meta:
        result["response_meta"] = meta
    (run_dir / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=1))
    print(
        f"[{leg}] {result['task_id']}: "
        f"{'PASS' if result['score'] else 'FAIL'} "
        f"({result['seconds']}s, timeout={timeout_flag})"
    )


def print_ids(legs: dict) -> None:
    """The freeze helper: compute the subset and print its ids."""
    rows = gaia_subset(legs)
    print(f"# {len(rows)} gaia task_ids, seed {legs['seed']}")
    for r in rows:
        print(str(r["task_id"]))


async def drive(cfg: dict) -> str | None:
    """Run every (leg, question) pair under one semaphore.

    Returns the abort reason when the run stopped early, else ``None``. Pending
    jobs see the shared ``Abort`` when their turn comes and land as not-run.
    """
    legs_cfg = load_legs()
    rows = gaia_subset(legs_cfg)
    if cfg["tasks"]:
        rows = [
            row
            for row in rows
            if any(str(row["task_id"]).startswith(w) for w in cfg["tasks"])
        ]
    if cfg["limit"]:
        rows = rows[: cfg["limit"]]
    sem = asyncio.Semaphore(cfg["concurrency"])
    abort = Abort()
    stats = ProviderRetryStats()
    jobs = []
    for kind, selections in legs_cfg["legs"].items():
        if kind != "coco":
            continue  # anchor legs belong to run_anchor.py
        if cfg.get("coco_legs") is not None:
            selections = cfg["coco_legs"]
        for selection in selections:
            leg = leg_slug(kind, selection)
            gate = EmptyGate(abort, leg)
            jobs += [
                run_one(sem, row, leg, selection, cfg, abort, gate, stats)
                for row in rows
            ]
    print(f"running {len(jobs)} coco-leg tasks (concurrency {cfg['concurrency']})")
    await asyncio.gather(*jobs)
    print(stats.summary())
    return abort.summary()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", default=time.strftime("%Y%m%dT%H%M%S"))
    parser.add_argument("--legs", default=None, help="comma-separated leg slugs to keep")
    parser.add_argument("--tasks", default=None, help="comma-separated task-id prefixes to keep")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--timeout", type=int, default=None, help="per-task seconds")
    parser.add_argument("--config-home", default="/workspace/eval/config-home")
    parser.add_argument("--concurrency", type=int, default=None)
    parser.add_argument(
        "--provider-retries",
        type=int,
        default=5,
        help="retries for a cell that ends in a provider error (default 5)",
    )
    parser.add_argument("--coco", default=str(_default_coco()))
    parser.add_argument("--print-ids", action="store_true")
    args = parser.parse_args()
    legs_cfg = load_legs()
    if args.print_ids:
        print_ids(legs_cfg)
        return
    timeout = args.timeout if args.timeout is not None else int(legs_cfg["timeout_seconds"])
    concurrency = (
        args.concurrency if args.concurrency is not None else int(legs_cfg["concurrency"])
    )
    if args.legs:
        keep = set(args.legs.split(","))
        for kind in ("coco",):
            for sel in list(legs_cfg["legs"].get(kind, [])):
                if leg_slug(kind, sel) not in keep:
                    legs_cfg["legs"][kind].remove(sel)
    abort = asyncio.run(
        drive(
            {
                "run_id": args.run_id,
                "tasks": [t.strip() for t in args.tasks.split(",") if t.strip()]
                if args.tasks
                else None,
                "limit": args.limit,
                "timeout": timeout,
                "config_home": args.config_home,
                "concurrency": concurrency,
                "provider_retries": args.provider_retries,
                "coco": args.coco,
                # The filtered selection list: drive() reloads legs.yaml, so
                # the --legs cut has to travel with the config.
                "coco_legs": list(legs_cfg["legs"].get("coco", [])),
            }
        )
    )
    if abort:
        print(f"run aborted: {abort}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
