"""Eval-node preflight: prove the environment before a run burns provider quota.

Mandatory first step after any ``uv sync`` -- a workspace sync has silently
removed the editable ``coco-sandbox-tools`` before, and a quota-exhausted
provider only surfaces as empty replies deep into a run:

    uv run --with pyyaml,httpx python eval/preflight.py

Three checks, each fatal with a distinct message:

1. ``coco explain -p <profile>`` solves for the profiles the drivers assemble.
2. ``coco-sandbox-tools`` is installed in the coco venv (``uv pip show``).
3. one 1-token completion per configured model answers without 429/quota.
"""

import argparse
import os
import subprocess
import sys
from pathlib import Path

EVAL_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(EVAL_DIR))

from run_anchor import load_endpoint, load_legs  # noqa: E402  (eval drivers are flat)
from run_gaia import _default_coco, quota_signal  # noqa: E402  (eval drivers are flat)

#: Profiles the drivers assemble: GAIA's ``coco chat`` default and tb's own.
PROFILES = "agent,eval-code"


def check_profiles(coco: str, profiles: list[str], config_home: str) -> list[str]:
    """Every profile must solve; ``coco explain`` exits non-zero when it cannot."""
    env = dict(os.environ, COCO_CONFIG_HOME=config_home)
    failures = []
    for profile in profiles:
        try:
            proc = subprocess.run(  # noqa: S603 - fixed command, no shell
                [coco, "explain", "-p", profile],
                env=env, capture_output=True, text=True, check=False,
            )
        except OSError as exc:
            return [f"coco binary {coco!r} is not runnable: {exc}"]
        if proc.returncode != 0:
            failures.append(
                f"profile {profile!r} does not solve: {(proc.stderr or proc.stdout).strip()}"
            )
    return failures


def check_sandbox(coco: str) -> list[str]:
    """``uv pip show`` through the venv that owns this ``coco`` binary."""
    python = Path(coco).with_name("python")
    interpreter = str(python) if python.is_file() else sys.executable
    try:
        proc = subprocess.run(  # noqa: S603 - fixed command, no shell
            ["uv", "pip", "show", "--python", interpreter, "coco-sandbox-tools"],
            capture_output=True, text=True, check=False,
        )
    except OSError as exc:
        return [f"uv is not runnable: {exc}"]
    if proc.returncode != 0:
        return [
            "coco-sandbox-tools is not installed in "
            f"{interpreter} (reinstall: uv pip install --python {interpreter} "
            "-e eval/sandbox-tools)"
        ]
    return []


def check_models(legs: dict, config_home: str) -> list[str]:
    """A 1-token completion per configured model; 429 or quota text fails."""
    import httpx

    endpoint = load_endpoint(legs, config_home)
    selections = legs["legs"].get("coco", []) + legs["legs"].get("anchor", [])
    names = sorted({selection.partition("/")[2] for selection in selections})
    failures = []
    for name in names:
        model_id = endpoint["models"].get(name, name)
        try:
            out = httpx.post(
                f"{endpoint['url']}/chat/completions",
                headers={"Authorization": f"Bearer {endpoint['key']}"},
                json={
                    "model": model_id,
                    "messages": [{"role": "user", "content": "ping"}],
                    "max_tokens": 1,
                },
                timeout=60.0,
            )
        except Exception as exc:  # noqa: BLE001 - the failure is the datum
            failures.append(f"model {name!r} probe failed: {exc!r}")
            continue
        if out.status_code == 429 or quota_signal(out.text):
            failures.append(
                f"model {name!r} has no quota: HTTP {out.status_code} {out.text[:300]}"
            )
        elif out.status_code >= 400:
            failures.append(
                f"model {name!r} probe failed: HTTP {out.status_code} {out.text[:300]}"
            )
    return failures


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--coco", default=str(_default_coco()))
    parser.add_argument("--config-home", default="/workspace/eval/config-home")
    parser.add_argument("--profiles", default=PROFILES, help="comma-separated profile names")
    args = parser.parse_args()
    profiles = [p.strip() for p in args.profiles.split(",") if p.strip()]
    failures = check_profiles(args.coco, profiles, args.config_home)
    failures += check_sandbox(args.coco)
    failures += check_models(load_legs(), args.config_home)
    for failure in failures:
        print(f"preflight: {failure}", file=sys.stderr)
    if failures:
        sys.exit(1)
    print(
        f"preflight ok: profiles {', '.join(profiles)}, coco-sandbox-tools present, "
        "every configured model answers a 1-token probe"
    )


if __name__ == "__main__":
    main()
