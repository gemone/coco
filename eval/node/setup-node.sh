#!/usr/bin/env bash
# One-shot eval-node bootstrap. Run from the repo root on the host:
#     sudo rc-service incus start        # host prerequisite (OpenRC)
#     bash eval/node/setup-node.sh
# The script launches the eval-node container, mounts the host repo at
# /workspace/coco, and runs the inner setup inside; every step skips itself
# when already done, so reruns are safe.
set -euo pipefail

CONTAINER=eval-node
REPO_HOST=${REPO_HOST:-$(pwd)}
INNER_ENV="CONFIG_SRC=${CONFIG_SRC:-$HOME/.config/coco}"

# --- host phase --------------------------------------------------------------
if [[ $(systemd-detect-virt -c 2>/dev/null || true) != lxc ]]; then
  if ! incus list "$CONTAINER" 2>/dev/null | grep -q "$CONTAINER"; then
    incus launch images:ubuntu/24.04 "$CONTAINER" -c security.nesting=true
  fi
  # Wait for the agent inside; the disk device is added after launch.
  for _ in $(seq 1 60); do
    incus exec "$CONTAINER" -- true 2>/dev/null && break
    sleep 2
  done
  if ! incus config device list "$CONTAINER" | grep -q "coco"; then
    incus config device add "$CONTAINER" coco disk source="$REPO_HOST" path=/workspace/coco
  else
    # Keep the mount pointed at the current repo path on reruns.
    incus config device set "$CONTAINER" coco source="$REPO_HOST"
    incus config device set "$CONTAINER" coco path=/workspace/coco
  fi
  incus exec "$CONTAINER" -- env "$INNER_ENV" bash -s < "$0"
  exit 0
fi

# --- inner phase (inside the container) --------------------------------------
export PATH="$HOME/.local/bin:$PATH"

if ! command -v docker >/dev/null 2>&1; then
  apt-get update && apt-get install -y docker.io git
fi
if ! command -v git >/dev/null 2>&1; then
  apt-get install -y git
fi
if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
fi
command -v docker >/dev/null 2>&1 || { echo "docker missing; see setup"; exit 1; }

# The workspace venv, outside the mounted repo so the host's own .venv is
# never clobbered by container-built binaries.
VENV=/workspace/coco-eval-venv
if [ ! -x "$VENV/bin/coco" ]; then
  cd /workspace/coco
  UV_PROJECT_ENVIRONMENT="$VENV" uv sync
  uv pip install --python "$VENV/bin/python" -e eval/sandbox-tools
else
  echo "venv already provisioned; skipping uv sync"
fi

# The shared eval config home, outside the repo tree.
CONFIG_HOME=/workspace/eval/config-home
mkdir -p "$CONFIG_HOME/profiles"
if [ ! -f "$CONFIG_HOME/profiles/eval-code.yaml" ]; then
  printf 'plugins: [sandbox, agent-loop, sessions, clock, context, agent-commands, trace, work-guard]\n' \
    > "$CONFIG_HOME/profiles/eval-code.yaml"
fi
for f in config.yaml credentials.yaml; do
  if [ ! -f "$CONFIG_HOME/$f" ] && [ -f "$CONFIG_SRC/$f" ]; then
    cp "$CONFIG_SRC/$f" "$CONFIG_HOME/$f"
  elif [ ! -f "$CONFIG_HOME/$f" ]; then
    echo "NOTE: $CONFIG_SRC/$f not found; stage it (e.g. incus file push) and rerun."
  fi
done

# terminal-bench 0.1.1 task set at the registry-pinned dataset commit.
if [ ! -d /workspace/tb/tasks ]; then
  git clone https://github.com/laude-institute/terminal-bench /workspace/tb
  git -C /workspace/tb checkout 91e10457b5410f16c44364da1a34cb6de8c488a5
fi

# GAIA validation pre-download. GATED: needs HF_TOKEN in the environment.
# Non-fatal: rerun with HF_TOKEN set after the first pass.
if [ ! -d /workspace/gaia ]; then
  cd /workspace/coco
  if ! HF_TOKEN="${HF_TOKEN:-}" uv run --with datasets python - <<'PY'
import os
from datasets import load_dataset
token = os.environ.get("HF_TOKEN", "").strip()
if not token:
    raise SystemExit("HF_TOKEN not set; skipping GAIA pre-download (rerun with it)")
ds = load_dataset("gaia-benchmark/GAIA", split="validation", token=token)
ds.save_to_disk("/workspace/gaia")
print("saved", len(ds), "rows")
PY
  then echo "GAIA pre-download skipped; rerun setup with HF_TOKEN set."
  fi
fi

# Preflight is mandatory before any run. It needs a complete config home, so a
# fresh node only gets the reminder; after credentials are staged it must pass.
if [ -f "$CONFIG_HOME/config.yaml" ] && [ -f "$CONFIG_HOME/credentials.yaml" ]; then
  cd /workspace/coco
  UV_PROJECT_ENVIRONMENT="$VENV" uv run --with pyyaml,httpx python eval/preflight.py
else
  echo "NOTE: stage config.yaml/credentials.yaml, then run the mandatory preflight:"
  echo "  uv run --with pyyaml,httpx python eval/preflight.py"
fi
echo "eval-node setup complete"
