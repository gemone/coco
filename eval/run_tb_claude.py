"""terminal-bench Claude Code leg: the native CLI agent inside task containers.

Same frozen task list, local patches, scorer and artifact layout as run_tb.py;
only the agent under test differs. The eval node's Claude Code binary is
bind-mounted read-only per task (245 MB, never copied), and the gateway
credential is piped on stdin so it never reaches argv or disk:
    uv run --with pyyaml python eval/run_tb_claude.py --run-id <id>

The leg is reported separately from the coco legs: it measures Claude Code's
own tool surface (Bash/Read/Write/Edit/Glob/Grep/WebFetch/WebSearch) against
the same model on the same tasks, not the coco framework.
"""
import argparse
import asyncio
import json
import re
import sys
import time
from pathlib import Path

EVAL_DIR = Path(__file__).resolve().parent
RESULTS_ROOT = EVAL_DIR / "results"
sys.path.insert(0, str(EVAL_DIR / "scorer"))
sys.path.insert(0, str(EVAL_DIR))

from run_anchor import load_endpoint  # noqa: E402  (eval drivers are flat)
from run_gaia import (  # noqa: E402
    ProviderRetryStats,
    clean_cell,
    detect_provider_error,
    provider_retry_delay,
)
from run_tb import (  # noqa: E402
    _run,
    _write_result,
    build_task_image,
    copy_task_files,
    copy_tests,
    load_legs,
    materialize_task,
    run_tests,
    stop_container,
    tb_tasks,
    write_task_brief,
)


def _slug(model: str) -> str:
    """A result-path-safe slug for one gateway alias."""
    return re.sub(r"[^A-Za-z0-9._-]+", "-", model).strip("-")


#: The gateway alias the Claude Code leg asks for. The ``[1m]`` suffix is the
#: gateway's long-context variant of the same mid model the coco legs use.
DEFAULT_MODEL = "mid-model[1m]"
#: The default leg slug carries the full alias slug, so ``mid-model`` and
#: ``mid-model[1m]`` never share result cells.
DEFAULT_LEG = f"claude-code.agw-{_slug(DEFAULT_MODEL)}"
#: The explicit allowed tool set. Never ``--dangerously-skip-permissions``.
ALLOWED_TOOLS = "Bash Read Write Edit Glob Grep WebFetch WebSearch"
#: The instruction suffix pre-registered in eval/README.md's tb template.
PROMPT_SUFFIX = (
    "Your tools run inside the task container (workdir /app). "
    "Complete the task, then reply with a one-line summary."
)
#: Claude Code's non-interactive home inside the task container.
CLAUDE_HOME = "/tmp/cc-home"
#: The harness runs the frozen subset from the eval node's TB checkout.
TB_DIR = Path("/workspace/tb")
#: How much agent stdout lands in result.json; the full text is archived.
PREDICTION_TAIL = 4000


def leg_name(model: str) -> str:
    """The result-cell leg for one gateway alias."""
    if model == DEFAULT_MODEL:
        return DEFAULT_LEG
    return f"claude-code.agw-{_slug(model)}"


def _container_name(run_id: str, leg: str, task_id: str) -> str:
    raw = f"tb-{run_id}-{leg}-{task_id}"
    return re.sub(r"[^A-Za-z0-9_.-]+", "-", raw)


def _gateway_base(url: str) -> str:
    """The Anthropic-compatible base URL: the gateway root without ``/v1``."""
    return re.sub(r"/v1$", "", url.rstrip("/"))


async def start_container_ro(
    task: dict, run_id: str, leg: str, claude: str
) -> str:
    """``start_container`` plus the read-only Claude Code binary mount.

    The 245 MB binary is mounted per task, never copied into an image or the
    task files, so every cell sees the same executable.
    """
    name = _container_name(run_id, leg, task["id"])
    rc, out, err = await _run(
        ["docker", "run", "-d", "--name", name,
         "-v", f"{claude}:/usr/local/bin/claude:ro",
         f"tb:{task['id']}", "sh", "-c", "sleep infinity"],
        timeout=120.0,
    )
    if rc != 0:
        raise RuntimeError(f"docker run failed: {err.decode(errors='replace')[-1000:]}")
    return out.decode().strip()


def _agent_script() -> str:
    """The in-container command: token from stdin, then one non-interactive turn.

    ``printf`` builds the model-visible prompt as TASK.md plus the
    pre-registered suffix; a literal ``\\n\\n`` in a shell double-quoted string
    would reach the model as backslashes, so the real newlines come from
    printf.
    """
    return (
        "IFS= read -r ANTHROPIC_AUTH_TOKEN || true\n"
        "export ANTHROPIC_AUTH_TOKEN\n"
        f"mkdir -p {CLAUDE_HOME}\n"
        'PROMPT="$(cat /app/TASK.md)"\n'
        'PROMPT="$(printf \'%s\\n\\n%s\' "$PROMPT" '
        f"'{PROMPT_SUFFIX}')\"\n"
        'exec claude -p "$PROMPT" --output-format text '
        f"--allowedTools {ALLOWED_TOOLS}"
    )


async def _kill_agent(container: str) -> None:
    """Terminate the in-container agent after a timeout; keep the container.

    ``docker exec`` client death does not reap the process on the container
    side, and the test phase still needs the container. ``/proc/<pid>/comm``
    avoids matching the wrapper shell that mentions ``claude`` in its argv.
    """
    script = (
        'for p in /proc/[0-9]*; do '
        '[ "$(cat "$p/comm" 2>/dev/null)" = claude ] && '
        'kill -9 "${p##*/}" 2>/dev/null; done; true'
    )
    await _run(["docker", "exec", container, "sh", "-c", script], timeout=30.0)


async def run_agent(
    task: dict, container: str, model: str, cfg: dict, run_dir: Path
) -> dict:
    """One non-interactive Claude Code turn inside the task container.

    The credential travels on stdin only, exported inside the shell. Env vars
    point the binary at the eval gateway and isolate its home. The full stdout
    and stderr are archived beside the result; the caller scores the task with
    the task's own tests, not with the prose reply.
    """
    env_args = [
        "-e", f"ANTHROPIC_BASE_URL={cfg['base_url']}",
        "-e", f"ANTHROPIC_MODEL={model}",
        "-e", "API_TIMEOUT_MS=300000",
        "-e", "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1",
        "-e", f"HOME={CLAUDE_HOME}",
        "-e", f"CLAUDE_CONFIG_DIR={CLAUDE_HOME}",
    ]
    proc = await asyncio.create_subprocess_exec(
        "docker", "exec", "-i", "-w", "/app", *env_args,
        container, "sh", "-c", _agent_script(),
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        stdin=asyncio.subprocess.PIPE,
    )
    started = time.monotonic()
    timeout_flag = False
    stdout = ""
    stderr = ""
    returncode = -1
    try:
        out, err = await asyncio.wait_for(
            proc.communicate((cfg["key"] + "\n").encode()), timeout=cfg["timeout"]
        )
        stdout = out.decode(errors="replace") if out else ""
        stderr = err.decode(errors="replace") if err else ""
        returncode = proc.returncode or 0
    except TimeoutError:
        timeout_flag = True
        proc.kill()
        await proc.communicate()
        await _kill_agent(container)
    (run_dir / "agent_output.txt").write_text(stdout)
    (run_dir / "agent_stderr.txt").write_text(stderr)
    return {
        "prediction": stdout,
        "stderr": stderr,
        "returncode": returncode,
        "timeout": timeout_flag,
        "seconds": time.monotonic() - started,
    }


async def archive_transcript(container: str, run_dir: Path) -> str | None:
    """Copy Claude Code's session JSONL out of the container, if one exists.

    The CLI writes ``$CLAUDE_CONFIG_DIR/projects/-app/<uuid>.jsonl``; it is
    the leg's execution evidence and the source of the tool-call check.
    """
    rc, out, _err = await _run(
        ["docker", "exec", container, "sh", "-c",
         f"ls -t {CLAUDE_HOME}/projects/-app/*.jsonl 2>/dev/null | head -1"],
        timeout=30.0,
    )
    path = out.decode(errors="replace").strip()
    if rc != 0 or not path:
        return None
    rc, content, _err = await _run(
        ["docker", "exec", container, "cat", path], timeout=60.0
    )
    if rc != 0 or not content:
        return None
    target = run_dir / "session.jsonl"
    target.write_bytes(content)
    return str(target)


def transcript_has_tool_use(session_path: str | None) -> bool:
    """Whether any assistant message in the transcript carries a tool_use block."""
    if not session_path:
        return False
    try:
        lines = Path(session_path).read_text(errors="replace").splitlines()
    except OSError:
        return False
    for line in lines:
        if '"tool_use"' not in line:
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        message = record.get("message") if isinstance(record, dict) else None
        content = message.get("content") if isinstance(message, dict) else None
        if isinstance(content, list) and any(
            isinstance(block, dict) and block.get("type") == "tool_use"
            for block in content
        ):
            return True
    return False


def provider_detail(agent: dict, tool_used: bool) -> dict | None:
    """The provider failure a finished turn carries, else ``None``.

    A timeout is a scored result, not a provider retry. A nonzero exit with a
    provider marker is the usual signal; a turn that produced neither a final
    reply nor a tool call never reached the model, so it is retried too.
    """
    if agent["timeout"]:
        return None
    detail = detect_provider_error(
        None,
        stderr=agent["stderr"],
        stdout=agent["prediction"],
        returncode=agent["returncode"],
    )
    if detail is not None:
        return detail
    if not agent["prediction"].strip() and not tool_used:
        return {
            "category": "provider",
            "text": "empty output without a tool call",
        }
    return None


def _base_result(
    cfg: dict, leg: str, task: dict, model: str
) -> dict:
    return {
        "run_id": cfg["run_id"], "benchmark": "tb", "kind": "claude-code",
        "leg": leg, "model": model, "task_id": task["id"],
        "prediction": "", "score": False, "seconds": 0.0,
        "timeout": False, "error": "", "test_exit_code": None,
        "test_phase_timed_out": False, "test_output_tail": "",
        "agent_output": None, "agent_output_head": "",
        "session_jsonl": None,
    }


class Tally:
    """Run-level counts for the final summary line."""

    def __init__(self) -> None:
        self.passed = 0
        self.failed = 0
        self.skipped = 0
        self.not_run = 0

    def summary(self) -> str:
        scored = self.passed + self.failed
        return (
            f"pass {self.passed}/{scored} scored tasks "
            f"(skipped {self.skipped}, not run {self.not_run})"
        )


async def run_one(
    sem: asyncio.Semaphore,
    task: dict,
    leg: str,
    model: str,
    cfg: dict,
    stats: ProviderRetryStats,
    tally: Tally,
) -> None:
    """Build, run one Claude Code turn, score with the task tests, land artifacts.

    A resumed run trusts an existing result unless it was a not-run record.
    Provider-shaped failures (markers on a nonzero exit, or no reply and no
    tool call) retry the same task in a fresh container on a cleaned cell; the
    image is reused. Spent retries land as a not-run provider error.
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
                tally.skipped += 1
                print(f"[{leg}] {task['id']}: SKIP (result exists)")
                return
        result = _base_result(cfg, leg, task, model)
        ok, note = await build_task_image(task, cfg["tb_dir"])
        if not ok:
            result["error"] = f"build failed: {note}"
            _write_result(run_dir, result)
            tally.failed += 1
            print(f"[{leg}] {task['id']}: BUILD-FAILED")
            return
        container = ""
        retries = 0
        detail = None
        agent = None
        while True:
            try:
                container = await start_container_ro(
                    task, cfg["run_id"], leg, cfg["claude"]
                )
                await copy_task_files(task, container)
                await write_task_brief(task, container)
                agent = await run_agent(task, container, model, cfg, run_dir)
                session = await archive_transcript(container, run_dir)
                tool_used = transcript_has_tool_use(session)
            except Exception as exc:  # one task must never take the run down
                result["error"] = f"{type(exc).__name__}: {exc}"[:2000]
                agent = None
                detail = None
                break
            detail = provider_detail(agent, tool_used)
            if detail is not None and retries < cfg["provider_retries"]:
                retries += 1
                stats.retries += 1
                await stop_container(container)
                container = ""
                clean_cell(run_dir, ("agent_output.txt", "agent_stderr.txt"))
                await asyncio.sleep(provider_retry_delay(retries))
                continue
            break
        try:
            if detail is not None:
                stats.exhausted += 1
                text = str(detail.get("text", "")).strip() or "provider failure"
                if agent is not None:
                    result["seconds"] = round(agent["seconds"], 1)
                result["error"] = (
                    f"provider error after {retries + 1} attempts: {text}"
                )
                result["provider_error"] = True
                result["not_run"] = True
                tally.not_run += 1
            elif agent is not None:
                result["prediction"] = agent["prediction"][-PREDICTION_TAIL:]
                result["agent_output"] = str(run_dir / "agent_output.txt")
                result["agent_output_head"] = agent["prediction"][:2000]
                result["timeout"] = agent["timeout"]
                result["seconds"] = round(agent["seconds"], 1)
                result["error"] = (
                    agent["stderr"][-2000:] if agent["returncode"] != 0 else ""
                )
                result["session_jsonl"] = (
                    str(run_dir / "session.jsonl")
                    if (run_dir / "session.jsonl").is_file() else None
                )
                await copy_tests(task, container)
                test_rc, test_tail, test_timed_out = await run_tests(task, container)
                result["test_exit_code"] = test_rc
                result["test_phase_timed_out"] = test_timed_out
                result["test_output_tail"] = test_tail
                result["score"] = test_rc == 0
                tally.passed += 1 if result["score"] else 0
                tally.failed += 0 if result["score"] else 1
        except Exception as exc:  # one task must never take the run down
            result["error"] = f"{type(exc).__name__}: {exc}"[:2000]
            tally.failed += 1
        finally:
            if container:
                await stop_container(container)
        _write_result(run_dir, result)
        print(
            f"[{leg}] {task['id']}: "
            f"{'PASS' if result['score'] else 'FAIL'} "
            f"(exit={result['test_exit_code']}, {result['seconds']}s, "
            f"timeout={result['timeout']})"
        )


async def drive(cfg: dict, legs_cfg: dict) -> None:
    """Every (Claude Code leg, tb task) pair under one semaphore."""
    tasks = tb_tasks(legs_cfg, cfg["tb_dir"], cfg["limit"])
    tasks = [materialize_task(task, cfg["run_id"]) for task in tasks]
    leg = leg_name(cfg["model"])
    sem = asyncio.Semaphore(cfg["concurrency"])
    stats = ProviderRetryStats()
    tally = Tally()
    jobs = [
        run_one(sem, task, leg, cfg["model"], cfg, stats, tally)
        for task in tasks
    ]
    print(f"running {len(jobs)} tb tasks on {leg} (concurrency {cfg['concurrency']})")
    await asyncio.gather(*jobs)
    print(tally.summary())
    print(stats.summary())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", default=time.strftime("%Y%m%dT%H%M%S"))
    parser.add_argument("--tasks", default=None, help="comma-separated task ids to keep")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--timeout", type=int, default=None, help="per-task seconds")
    parser.add_argument("--config-home", default="/workspace/eval/config-home")
    parser.add_argument("--claude", default="/root/claude")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--concurrency", type=int, default=None)
    parser.add_argument(
        "--provider-retries",
        type=int,
        default=3,
        help="retries for a task that ends in a provider error (default 3)",
    )
    args = parser.parse_args()
    legs_cfg = load_legs()
    if args.tasks:
        keep = set(args.tasks.split(","))
        legs_cfg["terminal_bench"]["ids"] = [
            i for i in legs_cfg["terminal_bench"]["ids"] if i in keep
        ]
    endpoint = load_endpoint(legs_cfg, args.config_home)
    asyncio.run(
        drive(
            {
                "run_id": args.run_id,
                "limit": args.limit,
                "timeout": (
                    args.timeout if args.timeout is not None
                    else int(legs_cfg["timeout_seconds"])
                ),
                "concurrency": (
                    args.concurrency if args.concurrency is not None
                    else 1
                ),
                "provider_retries": args.provider_retries,
                "model": args.model,
                "claude": args.claude,
                "base_url": _gateway_base(endpoint["url"]),
                "key": endpoint["key"],
                "tb_dir": TB_DIR,
            },
            legs_cfg,
        )
    )


if __name__ == "__main__":
    main()
