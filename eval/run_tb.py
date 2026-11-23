"""terminal-bench code leg driver: coco + sandbox tools inside task containers.
Runnable from the repo root on the eval node:
    uv run --with pyyaml python eval/run_tb.py --run-id <id>
Per task and coco leg: docker build once (tag tb:<task>, cached across legs),
docker run, copy the task files, run the agent against the sandbox profile,
then run the task's own test script in the container; the test script's exit
code is the per-task pass/fail. Artifacts land under
eval/results/<run-id>/tb/<leg>/<task>/{workspace,data,result.json}.
"""
import argparse
import asyncio
import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path

EVAL_DIR = Path(__file__).resolve().parent
REPO_ROOT = Path(__file__).resolve().parents[1]
LEGS_FILE = EVAL_DIR / "legs.yaml"
RESULTS_ROOT = EVAL_DIR / "results"
PATCHES_DIR = EVAL_DIR / "tasks-patches"
sys.path.insert(0, str(EVAL_DIR))
sys.path.insert(0, str(EVAL_DIR / "scorer"))

from run_gaia import (  # noqa: E402  (eval drivers are flat)
    Abort,
    EmptyGate,
    ProviderRetryStats,
    archive_session,
    clean_cell,
    detect_provider_error,
    provider_retry_delay,
    QUOTA_EXIT,
    leg_slug,
    task_config_home,
    transcript_response_meta,
)

#: One line: `coco chat` reads one turn per stdin line, so the instruction
#: travels as /app/TASK.md and the prompt stays atomic.
PROMPT_TEMPLATE = (
    "Read /app/TASK.md with your read_file tool and complete the task it "
    "describes. Your tools run inside the task container with workdir /app. "
    "When done, reply with a one-line summary."
)


def load_legs() -> dict:
    """Parse eval/legs.yaml; yaml is lazy so --help needs no dependencies."""
    import yaml

    return yaml.safe_load(LEGS_FILE.read_text())


def _default_coco() -> Path:
    """The eval-node venv binary if provisioned, else the repo's own."""
    node = Path("/workspace/coco-eval-venv/bin/coco")
    return node if node.exists() else REPO_ROOT / ".venv/bin/coco"

def tb_tasks(legs: dict, tb_dir: Path, limit: int | None) -> list[dict]:
    """The frozen task list with instruction and test timeout from task.yaml."""
    ids = legs["terminal_bench"]["ids"]
    if isinstance(ids, str):
        raise SystemExit(
            "terminal-bench ids are not frozen in legs.yaml; freeze them first"
        )
    tasks = []
    for task_id in ids:
        task_dir = tb_dir / "tasks" / task_id
        task_yaml = task_dir / "task.yaml"
        if not task_dir.is_dir() or not task_yaml.is_file():
            raise SystemExit(f"task dir not found under {tb_dir}: {task_id}")
        data = yaml_read(task_yaml)
        tasks.append(
            {
                "id": task_id,
                "dir": task_dir,
                "instruction": str(data.get("instruction", "")).rstrip("\n"),
                "test_timeout": max(float(data.get("max_test_timeout_sec", 600.0)), 600.0),
            }
        )
    return tasks[:limit] if limit else tasks


def yaml_read(path: Path) -> dict:
    """One YAML file, parsed lazily."""
    import yaml

    return yaml.safe_load(path.read_text())


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def materialize_task(task: dict, run_id: str) -> dict:
    """The task directory with local patches overlaid, archived under the run.

    Tasks without a manifest entry run from the pinned clone untouched. A
    patched task is copied once per run -- both legs share the copy -- so the
    clone stays pristine and the exact inputs sit beside the results. The
    manifest's upstream hashes guard against the clone drifting under a patch.
    """
    manifest_path = PATCHES_DIR / "manifest.yaml"
    if not manifest_path.is_file():
        return task
    entry = (yaml_read(manifest_path).get("tasks") or {}).get(task["id"])
    if not entry:
        return task
    source = task["dir"]
    dest = RESULTS_ROOT / run_id / "tb-tasks" / task["id"]
    if not dest.is_dir():
        shutil.copytree(source, dest)
    for item in entry.get("replaced") or ():
        upstream = source / item["path"]
        expected = item.get("upstream_sha256")
        if expected and _sha256(upstream) != expected:
            raise SystemExit(
                f"task {task['id']}: upstream {item['path']} no longer matches "
                "the patch manifest; refresh eval/tasks-patches"
            )
        target = dest / item["path"]
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(PATCHES_DIR / item["replacement"], target)
    for rel in entry.get("added") or ():
        target = dest / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(PATCHES_DIR / task["id"] / rel, target)
    return {**task, "dir": dest}


async def _run(
    cmd: list[str],
    *,
    input_data: bytes | None = None,
    timeout: float | None = None,
) -> tuple[int, bytes, bytes]:
    """One subprocess, captured; a timeout kills and raises TimeoutError."""
    proc = await asyncio.create_subprocess_exec(
        *cmd,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        stdin=asyncio.subprocess.PIPE if input_data is not None else None,
    )
    try:
        out, err = await asyncio.wait_for(
            proc.communicate(
                input_data if input_data is not None else None
            ),
            timeout=timeout,
        )
    except TimeoutError:
        proc.kill()
        await proc.communicate()
        raise
    return proc.returncode or 0, out, err


async def docker_image_exists(tag: str) -> bool:
    rc, _out, _err = await _run(["docker", "image", "inspect", tag])
    return rc == 0


async def build_task_image(task: dict, tb_dir: Path) -> tuple[bool, str]:
    """``docker build -t tb:<task> <taskdir>``, skipped when the image exists."""
    tag = f"tb:{task['id']}"
    if await docker_image_exists(tag):
        return True, "cached"
    rc, _out, err = await _run(
        ["docker", "build", "-t", tag, str(task["dir"])],
        timeout=1800.0,
    )
    if rc != 0:
        return False, err.decode(errors="replace")[-2000:]
    return True, "built"


async def start_container(task: dict, run_id: str, leg: str) -> str:
    """``docker run -d -w /app sleep infinity``; the name is run/leg/task."""
    name = f"tb-{run_id}-{leg}-{task['id']}".replace("/", "-")
    rc, out, err = await _run(
        ["docker", "run", "-d", "--name", name,
         f"tb:{task['id']}", "sh", "-c", "sleep infinity"],
        timeout=120.0,
    )
    if rc != 0:
        raise RuntimeError(f"docker run failed: {err.decode(errors='replace')[-1000:]}")
    return out.decode().strip()


async def write_task_brief(task: dict, container: str) -> None:
    """The instruction into the container as /app/TASK.md, via stdin pipe."""
    rc, out, err = await _run(
        ["docker", "exec", "-i", container, "sh", "-c",
         "mkdir -p /app && cat > /app/TASK.md"],
        input_data=task["instruction"].encode(),
        timeout=60.0,
    )
    if rc != 0:
        raise RuntimeError(f"writing TASK.md failed: {err.decode(errors='replace')[-500:]}")


async def stop_container(name: str) -> None:
    await _run(["docker", "rm", "-f", name], timeout=60.0)



async def copy_task_files(task: dict, container: str) -> None:
    """Task files into /app; the solution never ships.

    The tests stay out of the container until scoring: the agent works in
    this same filesystem, and a visible /tests is a readable answer key.
    """
    rc, tar, err = await _run(
        ["tar", "-C", str(task["dir"]), "-cf", "-",
         "--exclude=./tests", "--exclude=./solution.sh", "--exclude=./solution.yaml",
         "--exclude=./Dockerfile", "--exclude=./docker-compose.yaml", "."],
        timeout=60.0,
    )
    if rc != 0:
        raise RuntimeError(f"tar failed: {err.decode(errors='replace')[-500:]}")
    rc, _out, err = await _run(
        ["docker", "exec", "-i", container, "sh", "-c",
         "mkdir -p /app && tar -xpf - -C /app"],
        input_data=tar,
        timeout=120.0,
    )
    if rc != 0:
        raise RuntimeError(
            f"copying task files failed: {err.decode(errors='replace')[-1000:]}"
        )
async def copy_tests(task: dict, container: str) -> None:
    """The test suite in, only when scoring is about to run."""
    rc, _out, err = await _run(
        ["docker", "cp", str(task["dir"] / "tests"), f"{container}:/tests"],
        timeout=60.0,
    )
    if rc != 0:
        raise RuntimeError(f"copying tests failed: {err.decode(errors='replace')[-500:]}")


async def run_agent(
    task: dict, container: str, selection: str, cfg: dict, run_dir: Path,
) -> dict:
    """One coco chat turn against the eval-code profile with sandbox env.

    Returns the reply plus what the quota and empty-output gates need: stderr
    and the exit code are kept even on success, because a provider error can
    end a turn with an empty stdout and no non-zero exit to key on.
    """
    data_home = run_dir / "data"
    workspace = run_dir / "workspace"
    workspace.mkdir(parents=True, exist_ok=True)
    data_home.mkdir(exist_ok=True)
    env = dict(os.environ)
    env["COCO_SANDBOX_CONTAINER"] = container
    env["COCO_DATA_HOME"] = str(data_home)
    env["COCO_CONFIG_HOME"] = str(task_config_home(cfg, run_dir))
    prompt = PROMPT_TEMPLATE.format(instruction=task["instruction"])
    # --new: coco chat resumes the latest stored session by default; a cell
    # dir can hold one from an earlier pass, and a scored turn must not.
    proc = await asyncio.create_subprocess_exec(
        cfg["coco"], "chat", "-p", "eval-code", "--new", "--final-only",
        "--model", selection,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        stdin=asyncio.subprocess.PIPE,
        cwd=str(workspace),
        env=env,
    )
    started = time.monotonic()
    timeout_flag = False
    prediction = ""
    error = ""
    stderr_text = ""
    returncode = -1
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
    return {
        "prediction": prediction,
        "timeout": timeout_flag,
        "seconds": time.monotonic() - started,
        "error": error,
        "returncode": returncode,
        "stderr": stderr_text,
    }


async def run_tests(task: dict, container: str) -> tuple[int, str, bool]:
    """The task's own test script; exit code 0 is the whole score.

    ``TEST_DIR=/tests`` is what the bundled ``run-tests.sh`` consumes; the
    timeout is the task's declared ``max_test_timeout_sec``. The third value
    flags a test-phase timeout so it can be told apart from a normal failure.
    """
    # The tests run from the image's own WORKDIR: astropy-style tasks expect
    # the repo root, bare tasks expect /app. The agent's tools stay at /app.
    rc2, wd, err2 = await _run(
        ["docker", "inspect", "--format", "{{.Config.WorkingDir}}",
         f"tb:{task['id']}"],
        timeout=30.0,
    )
    workdir = wd.decode().strip() or "/app"
    try:
        rc, out, err = await _run(
            ["docker", "exec", "-e", "TEST_DIR=/tests", "-w", workdir,
             container, "bash", "/app/run-tests.sh"],
            timeout=task["test_timeout"],
        )
    except TimeoutError:
        return -1, f"test phase timed out after {task['test_timeout']}s", True
    tail = (out + err).decode(errors="replace")[-4000:]
    return rc, tail, False


def _skip_task(
    task: dict, leg: str, selection: str, cfg: dict, message: str
) -> None:
    """Record a task the aborted run never pulled, so the gap is explicit."""
    run_dir = RESULTS_ROOT / cfg["run_id"] / "tb" / leg / task["id"]
    run_dir.mkdir(parents=True, exist_ok=True)
    result = {
        "run_id": cfg["run_id"], "benchmark": "tb", "kind": "coco",
        "leg": leg, "model": selection, "task_id": task["id"],
        "prediction": "", "score": False, "seconds": 0.0,
        "timeout": False, "error": message, "not_run": True,
        "test_exit_code": None, "test_phase_timed_out": None,
        "test_output_tail": "",
        "session_jsonl": None, "trace_jsonl": None,
    }
    _write_result(run_dir, result)
    print(f"[{leg}] {task['id']}: SKIPPED ({message})")


async def run_one(
    sem: asyncio.Semaphore,
    task: dict,
    leg: str,
    selection: str,
    cfg: dict,
    abort: Abort,
    gate: EmptyGate,
    stats: ProviderRetryStats,
) -> None:
    """Build once, run the agent, run the tests, land result.json, clean up.

    A resumed run trusts an existing result unless it was a not-run record; a
    quota signal stops the agent phase before the (pointless) test phase; two
    consecutive empty agent replies stop the leg. A provider ``ERROR`` retries
    the same task in a fresh container on a cleaned cell -- the image is
    reused, never rebuilt -- and lands as a not-run provider error once the
    retries are spent.
    """
    async with sem:
        run_dir = RESULTS_ROOT / cfg["run_id"] / "tb" / leg / task["id"]
        run_dir.mkdir(parents=True, exist_ok=True)
        existing = run_dir / "result.json"
        if existing.exists():
            try:
                done = json.loads(existing.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                done = {}
            if not (isinstance(done, dict) and done.get("not_run")):
                print(f"[{leg}] {task['id']}: SKIP (result exists)")
                return
        stopped = abort.stop_for(leg)
        if stopped is not None:
            _skip_task(task, leg, selection, cfg, stopped)
            return
        result = {
            "run_id": cfg["run_id"], "benchmark": "tb", "kind": "coco",
            "leg": leg, "model": selection, "task_id": task["id"],
            "prediction": "", "score": False, "seconds": 0.0,
            "timeout": False, "error": "", "test_exit_code": None,
            "test_phase_timed_out": False, "test_output_tail": "",
            "session_jsonl": None,
            "trace_jsonl": None,
        }
        ok, note = await build_task_image(task, cfg["tb_dir"])
        if not ok:
            result["error"] = f"build failed: {note}"
            _write_result(run_dir, result)
            print(f"[{leg}] {task['id']}: BUILD-FAILED")
            return
        container = ""
        retries = 0
        detail = None
        agent = None
        while True:
            try:
                container = await start_container(task, cfg["run_id"], leg)
                await copy_task_files(task, container)
                await write_task_brief(task, container)
                agent = await run_agent(task, container, selection, cfg, run_dir)
            except Exception as exc:  # one task must never take the run down
                result["error"] = f"{type(exc).__name__}: {exc}"[:2000]
                agent = None
                detail = None
                break
            detail = detect_provider_error(
                run_dir / "events.jsonl",
                stderr=agent["stderr"],
                stdout=agent["prediction"],
                returncode=agent["returncode"],
            )
            if agent.get("returncode") == QUOTA_EXIT:
                detail = None
            if detail is not None and retries < cfg["provider_retries"]:
                retries += 1
                stats.retries += 1
                await stop_container(container)
                container = ""
                clean_cell(run_dir)
                await asyncio.sleep(provider_retry_delay(retries))
                continue
            break
        try:
            if detail is not None:
                stats.exhausted += 1
                text = str(detail.get("text", "")).strip() or "provider failure"
                if agent is not None:
                    result["seconds"] = round(agent["seconds"], 1)
                result["score"] = False
                result["error"] = (
                    f"provider error after {retries + 1} attempts: {text}"
                )
                result["provider_error"] = True
                result["not_run"] = True
            elif agent is not None:
                result["prediction"] = agent["prediction"]
                result["timeout"] = agent["timeout"]
                result["seconds"] = round(agent["seconds"], 1)
                result["error"] = agent["error"]
                quota = agent.get("returncode") == QUOTA_EXIT
                if quota:
                    abort.quota_task_failed()
                    result["error"] = (
                        result["error"] or agent["stderr"][-2000:] or "provider quota"
                    )
                elif (
                    not result["timeout"]
                    and agent["returncode"] == 0
                    and not result["error"]
                    and not result["prediction"].strip()
                ):
                    result["error"] = "empty output"
                    gate.record(True)
                else:
                    gate.record(False)
                result["session_jsonl"] = archive_session(run_dir / "data", run_dir)
                meta = transcript_response_meta(result["session_jsonl"])
                if meta:
                    result["response_meta"] = meta
                if not quota:
                    await copy_tests(task, container)
                    test_rc, test_tail, test_timed_out = await run_tests(
                        task, container
                    )
                    result["test_exit_code"] = test_rc
                    result["test_phase_timed_out"] = test_timed_out
                    result["test_output_tail"] = test_tail
                    result["score"] = test_rc == 0
        except Exception as exc:  # one task must never take the run down
            result["error"] = f"{type(exc).__name__}: {exc}"[:2000]
        finally:
            trace = run_dir / "events.jsonl"
            result["trace_jsonl"] = str(trace) if trace.is_file() else None
            if container:
                await stop_container(container)
        _write_result(run_dir, result)
        print(
            f"[{leg}] {task['id']}: "
            f"{'PASS' if result['score'] else 'FAIL'} "
            f"(exit={result['test_exit_code']}, {result['seconds']}s)"
        )


def _write_result(run_dir: Path, result: dict) -> None:
    (run_dir / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=1))


async def drive(cfg: dict, legs_cfg: dict) -> str | None:
    """Every (coco leg, tb task) pair under one semaphore.

    Returns the abort reason when the run stopped early, else ``None``; pending
    jobs see the shared ``Abort`` when their turn comes and land as not-run.
    """
    tasks = tb_tasks(legs_cfg, cfg["tb_dir"], cfg["limit"])
    tasks = [materialize_task(task, cfg["run_id"]) for task in tasks]
    sem = asyncio.Semaphore(cfg["concurrency"])
    abort = Abort()
    stats = ProviderRetryStats()
    jobs = []
    for selection in legs_cfg["legs"].get("coco", []):
        leg = leg_slug("coco", selection)
        gate = EmptyGate(abort, leg)
        jobs += [
            run_one(sem, task, leg, selection, cfg, abort, gate, stats)
            for task in tasks
        ]
    print(f"running {len(jobs)} tb tasks (concurrency {cfg['concurrency']})")
    await asyncio.gather(*jobs)
    print(stats.summary())
    return abort.summary()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", default=time.strftime("%Y%m%dT%H%M%S"))
    parser.add_argument("--legs", default=None, help="comma-separated leg slugs")
    parser.add_argument("--tasks", default=None, help="comma-separated task ids to keep")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--timeout", type=int, default=None, help="per-task seconds")
    parser.add_argument("--config-home", default="/workspace/eval/config-home")
    parser.add_argument("--concurrency", type=int, default=None)
    parser.add_argument(
        "--provider-retries",
        type=int,
        default=5,
        help="retries for a task that ends in a provider error (default 5)",
    )
    parser.add_argument("--coco", default=str(_default_coco()))
    parser.add_argument("--tb-dir", default="/workspace/tb")
    args = parser.parse_args()
    legs_cfg = load_legs()
    if args.legs:
        keep = set(args.legs.split(","))
        for sel in list(legs_cfg["legs"].get("coco", [])):
            if leg_slug("coco", sel) not in keep:
                legs_cfg["legs"]["coco"].remove(sel)
    if args.tasks:
        keep = set(args.tasks.split(","))
        legs_cfg["terminal_bench"]["ids"] = [
            i for i in legs_cfg["terminal_bench"]["ids"] if i in keep
        ]
    abort = asyncio.run(
        drive(
            {
                "run_id": args.run_id,
                "limit": args.limit,
                "timeout": (
                    args.timeout if args.timeout is not None
                    else int(legs_cfg["timeout_seconds"])
                ),
                "config_home": args.config_home,
                "concurrency": (
                    args.concurrency if args.concurrency is not None
                    else int(legs_cfg["concurrency"])
                ),
                "provider_retries": args.provider_retries,
                "coco": args.coco,
                "tb_dir": Path(args.tb_dir),
            },
            legs_cfg,
        )
    )
    if abort:
        print(f"run aborted: {abort}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
