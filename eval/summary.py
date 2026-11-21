"""Walk eval/results/<run-id>/ and emit summary.md next to it.

Stdlib only:
    python eval/summary.py <run-id>
Legs are discovered from the result tree; benchmarks (gaia, tb) are grouped
separately; anchors are reported as their own columns, never merged into
coco's rate.
"""

import json
import sys
from collections import defaultdict
from pathlib import Path

RESULTS_ROOT = Path(__file__).resolve().parent / "results"


def collect(run_id: str) -> dict[str, dict[str, dict[str, dict]]]:
    """results[benchmark][leg][task_id] -> result dict."""
    root = RESULTS_ROOT / run_id
    if not root.is_dir():
        raise SystemExit(f"no results for run {run_id!r} under {RESULTS_ROOT}")
    found: dict = defaultdict(lambda: defaultdict(dict))
    for path in sorted(root.glob("*/*/*/result.json")):
        data = json.loads(path.read_text())
        bench = data.get("benchmark", path.parents[2].name)
        leg = data.get("leg", path.parents[1].name)
        task = data.get("task_id", path.parent.name)
        found[bench][leg][task] = data
    return found


def render(bench: str, legs: dict) -> str:
    """One benchmark's section: rates, matrix, failure taxonomy."""
    if not legs:
        return ""
    all_tasks = sorted({t for leg in legs.values() for t in leg})
    cols = sorted(legs)
    rows = ["| task | " + " | ".join(cols) + " |",
            "|---" * (len(cols) + 1) + "|"]
    for task in all_tasks:
        cells = []
        for c in cols:
            r = legs[c].get(task)
            if r is None:
                cells.append("—")
                continue
            mark = "Y" if r.get("score") else "n"
            note = ""
            if r.get("timeout"):
                note = "T"
            elif r.get("error"):
                note = "E"
            cells.append(mark + note)
        rows.append(f"| {task} | " + " | ".join(cells) + " |")
    taxonomy = defaultdict(int)
    for leg in legs.values():
        for r in leg.values():
            if r.get("score"):
                taxonomy["pass"] += 1
            elif r.get("provider_error"):
                taxonomy["provider error (not scored)"] += 1
            elif r.get("timeout"):
                taxonomy["agent timeout"] += 1
            elif r.get("test_phase_timed_out"):
                taxonomy["test phase timeout"] += 1
            elif r.get("error"):
                taxonomy["error"] += 1
            elif not r.get("prediction", "").strip():
                taxonomy["empty prediction"] += 1
            else:
                taxonomy["scored, wrong"] += 1
    rates = []
    error_counts = []
    for c in cols:
        total = len(legs[c])
        passed = sum(1 for r in legs[c].values() if r.get("score"))
        rates.append(f"{passed}/{total} ({passed / total:.0%})" if total else "0/0")
        error_counts.append(sum(1 for r in legs[c].values() if r.get("error")))
    head = ["### " + bench, "",
            "| leg | pass | error |", "|---|---|---|"]
    head += [f"| {c} | {r} | {e} |" for c, r, e in zip(cols, rates, error_counts)]
    head += ["", "Failure taxonomy:", ""]
    head += [f"- {k}: {v}" for k, v in sorted(taxonomy.items())]
    return "\n".join(head + [""] + rows + [""])


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    found = collect(sys.argv[1])
    out = [f"# summary {sys.argv[1]}", ""]
    for bench in ("gaia", "tb"):
        if bench in found:
            out.append(render(bench, found[bench]))
    target = RESULTS_ROOT / sys.argv[1] / "summary.md"
    target.write_text("\n".join(out))
    print(f"wrote {target}")


if __name__ == "__main__":
    main()
