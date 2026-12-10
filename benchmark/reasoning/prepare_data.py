#!/usr/bin/env python3
"""Prepare the reasoning sets: AIME 2026 (all 30 problems) and a deterministic GPQA Diamond subset.

GPQA Diamond is gated on HuggingFace (Idavidrein/gpqa): accept its terms and log in
(`huggingface-cli login`), or pass a local copy with --gpqa_csv. Its authors ask that the
questions are not republished in plain text, so the prepared files are not distributed with
this repository. The subset draws --gpqa_count questions with random.Random(seed) and shuffles
each question's options with random.Random(seed + source_index), as in the paper (seed 42, 30).
Both sources are pinned to the revisions used for the paper.

Usage: python benchmark/reasoning/prepare_data.py --output_dir $DATA_ROOT/reasoning
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import random
import urllib.request
from pathlib import Path

# Pinned revisions: the dataset files used for the paper. MathArena revised two AIME 2026 statements
# (problems 9 and 12) in a later upload, so an unpinned download no longer reproduces the paper.
AIME26_REVISION = "d2de22f3c656b4f56cf8981212186377d1e23bc3"
AIME26_URL = "https://huggingface.co/datasets/MathArena/aime_2026/resolve/{revision}/data/train-00000-of-00001.parquet"
GPQA_REVISION = "83022cefff930aea54f654c0b282e74b9eeda5c6"


def aime_rows(raw: list[dict], kind: str = "aime26") -> list[dict]:
    rows = []
    for index, row in enumerate(raw):
        question = row.get("problem", row.get("question", row.get("Problem")))
        answer = row.get("answer", row.get("Answer"))
        if question is None or answer is None:
            raise ValueError(f"Unrecognized {kind} schema: {list(row)}")
        rows.append({"id": f"{kind}-{index}", "question": question, "answer": str(answer)})
    return rows


def gpqa_rows(raw: list[dict], seed: int, count: int) -> list[dict]:
    if len(raw) < count:
        raise ValueError(f"GPQA Diamond has only {len(raw)} rows")
    rows = []
    for index in sorted(random.Random(seed).sample(range(len(raw)), count)):
        row = raw[index]
        answers = [row["Correct Answer"], row["Incorrect Answer 1"], row["Incorrect Answer 2"], row["Incorrect Answer 3"]]
        order = list(range(4))
        random.Random(seed + index).shuffle(order)
        rows.append({
            "id": f"gpqa-diamond-{index}",
            "source_index": index,
            "question": row["Question"],
            "choices": [answers[i] for i in order],
            "answer": chr(65 + order.index(0)),
        })
    return rows


def write_jsonl(path: Path, rows: list[dict]) -> str:
    temp = path.with_suffix(".tmp")
    temp.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    temp.replace(path)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_aime26(parquet: Path | None, revision: str = AIME26_REVISION) -> tuple[list[dict], str]:
    import pyarrow.parquet as pq

    if parquet is not None:
        blob, source = parquet.read_bytes(), str(parquet)
    else:
        url = AIME26_URL.format(revision=revision)
        with urllib.request.urlopen(url, timeout=60) as response:
            blob, source = response.read(), url
    return pq.read_table(io.BytesIO(blob)).to_pylist(), source


def load_gpqa(csv_path: Path | None, revision: str = GPQA_REVISION) -> tuple[list[dict], str]:
    if csv_path is None:
        from huggingface_hub import get_token, hf_hub_download

        csv_path = Path(hf_hub_download(repo_id="Idavidrein/gpqa", filename="gpqa_diamond.csv",
                                        repo_type="dataset", revision=revision, token=get_token()))
    return list(csv.DictReader(io.StringIO(csv_path.read_bytes().decode("utf-8-sig")))), str(csv_path)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--output_dir", type=Path, required=True)
    p.add_argument("--aime26_parquet", type=Path, default=None, help="Local copy of the MathArena parquet")
    p.add_argument("--gpqa_csv", type=Path, default=None, help="Local copy of gpqa_diamond.csv")
    p.add_argument("--aime26_revision", default=AIME26_REVISION, help="MathArena/aime_2026 commit")
    p.add_argument("--gpqa_revision", default=GPQA_REVISION, help="Idavidrein/gpqa commit")
    p.add_argument("--gpqa_seed", type=int, default=42)
    p.add_argument("--gpqa_count", type=int, default=30)
    p.add_argument("--datasets", nargs="+", choices=["aime26", "gpqa"], default=["aime26", "gpqa"])
    args = p.parse_args(argv)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    report = {}
    if "aime26" in args.datasets:
        raw, source = load_aime26(args.aime26_parquet, args.aime26_revision)
        digest = write_jsonl(args.output_dir / "aime26.jsonl", aime_rows(raw))
        report["aime26"] = {"rows": len(raw), "source": source, "sha256": digest}
    if "gpqa" in args.datasets:
        raw, source = load_gpqa(args.gpqa_csv, args.gpqa_revision)
        name = f"gpqa_diamond_seed{args.gpqa_seed}_n{args.gpqa_count}.jsonl"
        digest = write_jsonl(args.output_dir / name, gpqa_rows(raw, args.gpqa_seed, args.gpqa_count))
        report["gpqa"] = {"rows": args.gpqa_count, "source_rows": len(raw), "seed": args.gpqa_seed,
                          "source": source, "sha256": digest}
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
