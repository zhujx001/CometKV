#!/usr/bin/env python3
"""Re-extract answers from predictions.jsonl and report pass@k per dataset directory.

Usage: python benchmark/reasoning/eval.py RUN_DIR [RUN_DIR ...] [--k 8]
Each RUN_DIR holds predictions.jsonl written by benchmark/reasoning/pred.py.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from benchmark.reasoning.answers import extract_answer, score_questions  # noqa: E402


def rescore(predictions: Path, k: int) -> dict:
    with predictions.open(encoding="utf-8") as handle:
        originals = [json.loads(line) for line in handle if line.strip()]
    records = []
    for row in originals:
        kind = "gpqa" if str(row["id"]).startswith("gpqa") else "aime"
        answer = extract_answer(row["pred"], kind)
        records.append({**row, "answer": answer, "correct": answer == row["expected"]})
    summary = score_questions(records, k=k)
    summary["changed_answers"] = sum(a["answer"] != b.get("answer") for a, b in zip(records, originals))
    return summary


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run_dirs", nargs="+", type=Path)
    p.add_argument("--k", type=int, default=8)
    args = p.parse_args(argv)
    for run_dir in args.run_dirs:
        summary = rescore(run_dir / "predictions.jsonl", args.k)
        (run_dir / "result.json").write_text(json.dumps(summary, indent=2) + "\n")
        print(f"{run_dir}: {json.dumps(summary)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
