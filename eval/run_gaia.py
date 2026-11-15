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
) -> None:
    """One (question, leg): fresh coco chat turn, score, write artifacts.

    A quota signal in stderr, an empty reply with nothing else to explain it,
    or a run already aborted elsewhere turns this task into a stopped record
    instead of another provider call.
    """
    async with sem:
        task_id = str(row["task_id"])
        stopped = abort.stop_for(leg)
        if stopped is not None:
            _skip_task(row, leg, selection, cfg, stopped)
            return
        run_dir = RESULTS_ROOT / cfg["run_id"] / "gaia" / leg / task_id
        run_dir.mkdir(parents=True, exist_ok=True)
        workspace = run_dir / "workspace"
        workspace.mkdir(exist_ok=True)
        (workspace / "TASK.md").write_text(str(row["Question"]), encoding="utf-8")
        data_home = run_dir / "data"
        env = dict(os.environ)
        env["COCO_DATA_HOME"] = str(data_home)
        env["COCO_CONFIG_HOME"] = str(task_config_home(cfg, run_dir))
        prompt = PROMPT_TEMPLATE
        started = time.monotonic()
        timeout_flag = False
        prediction = ""
        error = ""
        stderr_text = ""
        returncode = -1
        attempts = 0
        while True:
            try:
                proc = await asyncio.create_subprocess_exec(
                    cfg["coco"], "chat", "-p", "agent", "--final-only",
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
        seconds = time.monotonic() - started
        await _finish_task(row, leg, selection, cfg, run_dir, data_home,
                           prediction, timeout_flag, error, seconds)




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
    jobs = []
    for kind, selections in legs_cfg["legs"].items():
        if kind != "coco":
            continue  # anchor legs belong to run_anchor.py
        for selection in selections:
            leg = leg_slug(kind, selection)
            gate = EmptyGate(abort, leg)
            jobs += [
                run_one(sem, row, leg, selection, cfg, abort, gate) for row in rows
            ]
    print(f"running {len(jobs)} coco-leg tasks (concurrency {cfg['concurrency']})")
    await asyncio.gather(*jobs)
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
                "coco": args.coco,
            }
        )
    )
    if abort:
        print(f"run aborted: {abort}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
