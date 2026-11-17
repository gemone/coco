"""Backfill ``test_phase_timed_out`` on existing tb result records.

Older runs predate the field; a test-phase timeout is still recoverable from
the pair ``test_exit_code == -1`` and a ``test_output_tail`` that starts with
``"test phase timed out"``. Only that one key is added, and only when absent,
so a second run is a no-op.

Stdlib only:
    python eval/backfill_test_phase_timeout.py
    python eval/backfill_test_phase_timeout.py --results-root eval/results --dry-run
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

MARKER = "test phase timed out"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results-root", default="eval/results",
        help="root holding the per-run result trees (default: eval/results)",
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="report what would change without writing anything",
    )
    args = parser.parse_args()

    root = Path(args.results_root)
    counts: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for path in sorted(root.glob("*/tb/*/*/result.json")):
        run = path.relative_to(root).parts[0]
        counts[run][1] += 1
        data = json.loads(path.read_text(encoding="utf-8"))
        if "test_phase_timed_out" in data:
            continue
        data["test_phase_timed_out"] = (
            data.get("test_exit_code") == -1
            and str(data.get("test_output_tail")).startswith(MARKER)
        )
        counts[run][0] += 1
        if not args.dry_run:
            path.write_text(
                json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8"
            )

    for run in sorted(counts):
        updated, total = counts[run]
        print(f"{run}: {updated}/{total} updated")


if __name__ == "__main__":
    main()
