"""Compare two retrieval-eval runs question-by-question.

Reads `eval/results/<run_id>_retrieval.json` for two runs alongside
`eval/data/financebench.json` and prints a markdown diff highlighting:
  - rescued: baseline fail → experiment pass at the given k
  - regressed: baseline pass → experiment fail at the given k
  - both fail / both pass counts

Usage:
    python -m scripts.compare_retrieval <baseline_run_id> <experiment_run_id>
or:
    python scripts/compare_retrieval.py <baseline> <experiment>
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

K = "pass_at_10"  # primary comparison metric; we also report 5 and 20


def _load_run(run_id: str, results_dir: Path) -> list[dict]:
    path = results_dir / f"{run_id}_retrieval.json"
    if not path.exists():
        sys.exit(f"Missing retrieval JSON: {path}")
    return json.loads(path.read_text())


def _summary(results: list[dict]) -> dict[str, float]:
    n = len(results) or 1
    return {
        "pass_at_5": sum(1 for r in results if r.get("pass_at_5")) / n,
        "pass_at_10": sum(1 for r in results if r.get("pass_at_10")) / n,
        "pass_at_20": sum(1 for r in results if r.get("pass_at_20")) / n,
    }


def _label(item: dict) -> str:
    company = item.get("company", "?")
    q = item.get("question", "")
    if len(q) > 90:
        q = q[:87] + "..."
    return f"{company}: {q}"


def main() -> None:
    if len(sys.argv) != 3:
        sys.exit("usage: compare_retrieval.py <baseline_run_id> <experiment_run_id>")

    baseline_id, experiment_id = sys.argv[1], sys.argv[2]
    backend = Path(__file__).resolve().parent.parent
    results_dir = backend / "eval" / "results"
    dataset_path = backend / "eval" / "data" / "financebench.json"

    dataset = json.loads(dataset_path.read_text())
    baseline = _load_run(baseline_id, results_dir)
    experiment = _load_run(experiment_id, results_dir)

    if not (len(baseline) == len(experiment) == len(dataset)):
        print(
            f"Warning: length mismatch — baseline={len(baseline)}, "
            f"experiment={len(experiment)}, dataset={len(dataset)}"
        )

    n = min(len(baseline), len(experiment), len(dataset))

    rescued: list[tuple[int, dict]] = []
    regressed: list[tuple[int, dict]] = []
    both_fail: list[tuple[int, dict]] = []
    both_pass = 0

    for i in range(n):
        b = baseline[i].get(K, False)
        e = experiment[i].get(K, False)
        item = dataset[i]
        if b and e:
            both_pass += 1
        elif not b and e:
            rescued.append((i, item))
        elif b and not e:
            regressed.append((i, item))
        else:
            both_fail.append((i, item))

    print(f"# Retrieval Comparison: `{baseline_id}` vs `{experiment_id}`\n")

    base_sum = _summary(baseline)
    exp_sum = _summary(experiment)
    print("## Summary\n")
    print("| Metric | Baseline | Experiment | Delta |")
    print("|---|---|---|---|")
    for k in ("pass_at_5", "pass_at_10", "pass_at_20"):
        b = base_sum[k]
        e = exp_sum[k]
        print(f"| {k} | {b:.4f} | {e:.4f} | {e - b:+.4f} |")
    print()
    print(f"- Total questions: {n}")
    print(f"- Both pass @10: {both_pass}")
    print(f"- Rescued (baseline fail → experiment pass) @10: {len(rescued)}")
    print(f"- Regressed (baseline pass → experiment fail) @10: {len(regressed)}")
    print(f"- Both fail @10: {len(both_fail)}")
    print()

    def _print_section(title: str, rows: list[tuple[int, dict]]) -> None:
        if not rows:
            return
        print(f"## {title} ({len(rows)})\n")
        print("| # | Question |")
        print("|---|---|")
        for idx, item in rows:
            print(f"| {idx} | {_label(item)} |")
        print()

    _print_section("Rescued by experiment (pass@10)", rescued)
    _print_section("Regressed in experiment (pass@10)", regressed)
    _print_section("Both fail (pass@10)", both_fail)


if __name__ == "__main__":
    main()
