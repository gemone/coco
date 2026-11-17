"""Anchor leg driver: the bare OpenAI-compatible endpoint on the same questions.

The anchor never counts as coco's score; it exists to attribute gains to the
framework instead of the model. Same subset, same scorer, same timeout, same
prompt template as run_gaia.py, one httpx POST per question:
    uv run --with pyyaml,httpx python eval/run_anchor.py --run-id <id>
"""

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path

EVAL_DIR = Path(__file__).resolve().parent
LEGS_FILE = EVAL_DIR / "legs.yaml"
RESULTS_ROOT = EVAL_DIR / "results"
sys.path.insert(0, str(EVAL_DIR / "scorer"))
sys.path.insert(0, str(EVAL_DIR))

from gaia_score import score  # noqa: E402  (eval/scorer is not a package)
from run_gaia import Abort, gaia_subset, leg_slug  # noqa: E402

PROMPT_TEMPLATE = (
    "{question}\n"
    "Output only the final answer."
)


def load_legs() -> dict:
    """Parse eval/legs.yaml; yaml is lazy so --help needs no dependencies."""
    import yaml

    return yaml.safe_load(LEGS_FILE.read_text())


def load_endpoint(legs: dict, config_home: str) -> dict:
    """url, api key and model ids for the anchor, from coco's own files.

    config.yaml names the provider section (``anchor_provider`` in legs.yaml);
    credentials.yaml holds the key under the section's ``secret`` name. Parsed
    directly with pyyaml -- the driver shares coco's config files, not its
    loader.
    """
    import yaml

    root = Path(config_home)
    config = yaml.safe_load((root / "config.yaml").read_text())
    provider = legs["anchor_provider"]
    section = config["provider"][provider]
    models = {name: str(spec["id"]) for name, spec in section["model"].items()}
    # The secret name resolves through coco's own store: the file holds
    # encrypted values, so the plaintext comes from the same decrypt path
    # the core uses at resolve time.
    import os

    os.environ.setdefault("COCO_CONFIG_HOME", str(root))
    from coco.core.credentials import load as load_creds
    from coco.core.crypto import decrypt, is_encrypted, load_or_create_keyfile
    from coco.core.paths import keyfile

    value = load_creds()[section["secret"]]
    if is_encrypted(value):
        value = decrypt(value, load_or_create_keyfile(keyfile()))
    return {
        "url": str(section["url"]).rstrip("/"),
        "key": str(value),
        "models": models,
    }


def _skip_task(
    row: dict, leg: str, selection: str, cfg: dict, message: str
) -> None:
    """Record a question the aborted anchor run never pulled."""
    task_id = str(row["task_id"])
    run_dir = RESULTS_ROOT / cfg["run_id"] / "gaia" / leg / task_id
    run_dir.mkdir(parents=True, exist_ok=True)
    result = {
        "run_id": cfg["run_id"],
        "benchmark": "gaia",
        "kind": "anchor",
        "leg": leg,
        "model": selection,
        "task_id": task_id,
        "level": str(row.get("Level", "")),
        "question": row["Question"],
        "prompt": PROMPT_TEMPLATE.format(question=row["Question"]),
        "prediction": "",
        "expected": str(row["Final answer"]),
        "score": False,
        "seconds": 0.0,
        "timeout": False,
        "error": message,
        "not_run": True,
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
) -> None:
    """One (question, anchor leg): direct POST, score, write artifacts.

    A 429 (or a quota-shaped error) is the run's stop signal: the endpoint
    cannot answer the rest of the queue either.
    """
    import httpx

    async with sem:
        task_id = str(row["task_id"])
        stopped = abort.stop_for(leg)
        if stopped is not None:
            _skip_task(row, leg, selection, cfg, stopped)
            return
        run_dir = RESULTS_ROOT / cfg["run_id"] / "gaia" / leg / task_id
        run_dir.mkdir(parents=True, exist_ok=True)
        prompt = PROMPT_TEMPLATE.format(question=row["Question"])
        started = time.monotonic()
        timeout_flag = False
        prediction = ""
        error = ""
        quota = False
        response_meta: dict = {}
        try:
            messages = []
            if cfg.get("system"):
                messages.append({"role": "system", "content": cfg["system"]})
            messages.append({"role": "user", "content": prompt})
            async with httpx.AsyncClient(timeout=cfg["timeout"]) as client:
                out = await client.post(
                    f"{cfg['url']}/chat/completions",
                    headers={"Authorization": f"Bearer {cfg['key']}"},
                    json={
                        "model": cfg["model_id"],
                        "messages": messages,
                    },
                )
            quota = out.status_code == 429
            out.raise_for_status()
            payload = out.json()
            choice = (payload.get("choices") or [{}])[0]
            message = choice.get("message") or {}
            content = message.get("content")
            prediction = str(content or "")
            if not content and message.get("reasoning_content"):
                response_meta["finish_reason_hint"] = "reasoning-only"
            response_meta.update(
                (k, v)
                for k, v in (
                    ("finish_reason", choice.get("finish_reason")),
                    ("usage", payload.get("usage")),
                    ("model", payload.get("model")),
                    ("created", payload.get("created")),
                )
                if v is not None
            )
        except Exception as exc:  # noqa: BLE001 - the error is the datum
            error = repr(exc)[:2000]
            response = getattr(exc, "response", None)
            quota = quota or getattr(response, "status_code", None) == 429
        if quota:
            abort.quota_task_failed()
            error = error or "provider quota"
        seconds = time.monotonic() - started
        expected = str(row["Final answer"])
        result = {
            "run_id": cfg["run_id"],
            "benchmark": "gaia",
            "kind": "anchor",
            "leg": leg,
            "model": selection,
            "task_id": task_id,
            "level": str(row.get("Level", "")),
            "question": row["Question"],
            "prompt": prompt,
            "prediction": prediction,
            "expected": expected,
            "score": bool(score(expected, prediction)),
            "seconds": round(seconds, 1),
            "timeout": timeout_flag,
            "error": error,
        }
        if response_meta:
            result["response_meta"] = response_meta
        (run_dir / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=1))
        print(
            f"[{leg}] {task_id}: {'PASS' if result['score'] else 'FAIL'} "
            f"({result['seconds']}s, timeout={timeout_flag})"
        )


async def drive(cfg: dict, legs_cfg: dict) -> str | None:
    """Run every (anchor leg, question) pair under one semaphore.

    Returns the abort reason when the endpoint's quota ran out, else ``None``;
    pending jobs see the shared ``Abort`` and land as not-run.
    """
    rows = gaia_subset(legs_cfg)
    if cfg.get("tasks"):
        rows = [
            r for r in rows
            if any(str(r["task_id"]).startswith(p) for p in cfg["tasks"])
        ]
    if cfg["limit"]:
        rows = rows[: cfg["limit"]]
    endpoint = load_endpoint(legs_cfg, cfg["config_home"])
    sem = asyncio.Semaphore(cfg["concurrency"])
    abort = Abort()
    jobs = []
    for selection in legs_cfg["legs"].get("anchor", []):
        leg = leg_slug("anchor", selection)
        provider_name, _, model_name = selection.partition("/")
        model_id = endpoint["models"].get(model_name, model_name)
        leg_cfg = dict(cfg, model_id=model_id, url=endpoint["url"], key=endpoint["key"])
        jobs += [run_one(sem, row, leg, selection, leg_cfg, abort) for row in rows]
    print(f"running {len(jobs)} anchor-leg tasks (concurrency {cfg['concurrency']})")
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
    parser.add_argument(
        "--system",
        default=None,
        help="system message sent before the task prompt on every request",
    )
    args = parser.parse_args()
    legs_cfg = load_legs()
    if args.legs:
        keep = set(args.legs.split(","))
        for sel in list(legs_cfg["legs"].get("anchor", [])):
            if leg_slug("anchor", sel) not in keep:
                legs_cfg["legs"]["anchor"].remove(sel)
    abort = asyncio.run(
        drive(
            {
                "run_id": args.run_id,
                "tasks": [p.strip() for p in args.tasks.split(",")] if args.tasks else None,
                "limit": args.limit,
                "timeout": (
                    args.timeout if args.timeout is not None
                    else int(legs_cfg["timeout_seconds"])
                ),
                "config_home": args.config_home,
                "system": args.system,
                "concurrency": (
                    args.concurrency if args.concurrency is not None
                    else int(legs_cfg["concurrency"])
                ),
            },
            legs_cfg,
        )
    )
    if abort:
        print(f"run aborted: {abort}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
