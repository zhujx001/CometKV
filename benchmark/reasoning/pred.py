#!/usr/bin/env python3
"""Long reasoning (AIME 2026 / GPQA Diamond): sample k completions per question and score pass@k.

Index timing (CometKV):
  native (default, --index_start_length 0): the prompt is indexed at prefill and every
    --index_update_interval (128) generated tokens are sealed into a new signature block with
    their own statistics. Generated tokens are never re-encoded and the index is never rebuilt.
  paper protocol (--index_start_length 1024 --index_update_interval 1024): the setting shared by
    all methods in the paper (from RetroInfer): full attention until the prompt plus generated
    tokens reach 1024, one exact re-prefill of those tokens into CometKV, then 1024-token blocks.

Prompts, per-question seeds, sampling (T=0.6, top-p 0.95, top-k 0), EOS handling and scoring
match the evaluation behind the paper's pass@8 numbers.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
for path in (PROJECT_ROOT, PROJECT_ROOT / "library" / "cometkv"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from benchmark.reasoning.answers import extract_answer, score_questions  # noqa: E402

DATASET_FILES = {"aime26": "aime26.jsonl", "gpqa": "gpqa_diamond_seed42_n30.jsonl"}
AIME_SUFFIX = "\nPlease reason carefully and put your final integer answer in \\boxed{}."
GPQA_SUFFIX = "\nPlease put the letter of your final answer in \\boxed{}."


def dataset_kind(dataset: str) -> str:
    return "gpqa" if dataset.startswith("gpqa") else "aime"


def build_question(row: dict, kind: str) -> str:
    question = row["question"]
    if kind == "gpqa":
        question += "\n\n" + "\n".join(f"{chr(65 + i)}. {x}" for i, x in enumerate(row["choices"]))
        return question + GPQA_SUFFIX
    return question + AIME_SUFFIX


def expected_answer(row: dict, kind: str) -> str:
    answer = str(row["answer"]).strip()
    return answer if kind == "gpqa" else str(int(answer))


def batch_seed(base_seed: int, question_id, start: int) -> int:
    """Stable across Python hash seeds, shards and resumes."""
    return base_seed + int(hashlib.sha256(str(question_id).encode()).hexdigest()[:8], 16) % 1000000 + start


def seed_all(seed: int) -> None:
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def trim_at_eos(rows: list[list[int]], eos_ids: set[int]) -> list[list[int]]:
    return [row[: next((i + 1 for i, token in enumerate(row) if token in eos_ids), len(row))] for row in rows]


def finish_reason(tokens: list[int], eos_ids: set[int], max_new_tokens: int) -> str:
    if tokens and tokens[-1] in eos_ids:
        return "eos"
    return "length" if len(tokens) == max_new_tokens else "unknown"


def load_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def append_jsonl(path: Path, records: list[dict]) -> None:
    with path.open("a", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


class ReasoningGenerator:
    """Sampled generation for one batch of identical prompts, in native or paper-protocol timing."""

    def __init__(self, llm, model_path: str, args: argparse.Namespace, eos_ids: set[int]):
        self.llm, self.model_path, self.args, self.eos_ids = llm, model_path, args, eos_ids
        self.last_stats: dict = {}

    def _config(self, length: int, attention: str) -> dict:
        from config import generate_config

        return generate_config(
            self.model_path, length, attention,
            retrieval_budget=self.args.retrieval_budget,
            cometkv_static_pattern_start=4,
            cometkv_static_pattern_end=32,
            cometkv_exclude_preserved_from_budget=True,
            cometkv_min_retrieval_topk=0,
            cometkv_legacy_v1=getattr(self.args, "legacy_v1", False),
        )

    def _generate(self, ids, count: int, attention: str, graph: bool) -> list[list[int]]:
        import torch

        ids = ids.to(self.llm.layers[0].device)
        rows = self.llm.generate(
            attention_type=attention,
            inputs_ids=ids,
            attention_masks=torch.ones_like(ids),
            max_new_length=count,
            attn_config=self._config(ids.shape[1], attention),
            do_sample=True,
            temperature=self.args.temperature,
            top_p=self.args.top_p,
            top_k=self.args.top_k,
            ignore_eos=False,
            eos_token_ids=sorted(self.eos_ids),
            prefill_bsz=1,
            use_cuda_graph=bool(graph) and attention == "CometKV",
            profile_timing=True,
        )
        return trim_at_eos(rows, self.eos_ids)

    def __call__(self, ids, max_new_tokens: int) -> list[list[int]]:
        import torch

        attention, threshold = self.args.attn_type, int(self.args.index_start_length)
        started = time.perf_counter()
        if attention != "CometKV" or ids.shape[1] >= threshold:
            rows = self._generate(ids, max_new_tokens, attention, self.args.use_cuda_graph)
            self.last_stats = {"mode": "native" if attention == "CometKV" and threshold <= 0 else "single_pass",
                               "wall_s": time.perf_counter() - started,
                               "latency": dict(getattr(self.llm, "generate_latency_stats", {}) or {})}
            return rows
        prefix_count = min(threshold - ids.shape[1], max_new_tokens)
        rows = self._generate(ids, prefix_count, "Full_Flash_Attn", False)
        unfinished = [
            i for i, row in enumerate(rows)
            if len(row) == prefix_count and (not row or row[-1] not in self.eos_ids)
        ]
        if prefix_count < max_new_tokens and unfinished:
            combined = torch.cat(
                [ids[unfinished].cpu(), torch.tensor([rows[i] for i in unfinished], dtype=ids.dtype)], dim=1
            )
            suffix = self._generate(combined, max_new_tokens - prefix_count, "CometKV", self.args.use_cuda_graph)
            for i, row in zip(unfinished, suffix):
                rows[i].extend(row)
        self.last_stats = {"mode": "dense_prefix_then_index", "index_start_length": threshold,
                           "wall_s": time.perf_counter() - started}
        return rows


def load_reasoning_tokenizer(model_path: str):
    """Load tokenizer.json directly (no architecture-specific conversion), as for the paper runs."""
    from transformers import PreTrainedTokenizerFast

    tokenizer = PreTrainedTokenizerFast.from_pretrained(model_path)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    return tokenizer


def encode_chat(tokenizer, question: str):
    prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": question}], tokenize=False, add_generation_prompt=True
    )
    return tokenizer(prompt, return_tensors="pt", add_special_tokens=False).input_ids


def eos_token_ids(tokenizer, model_config) -> set[int]:
    def flatten(value):
        if value is None:
            return []
        if isinstance(value, (list, tuple)):
            return [x for item in value for x in flatten(item)]
        return [int(value)]

    return set(flatten(tokenizer.eos_token_id) + flatten(getattr(model_config, "eos_token_id", None)))


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model_path", required=True)
    p.add_argument("--dataset", choices=sorted(DATASET_FILES), default="aime26")
    p.add_argument("--data_path", type=Path, default=None,
                   help="JSONL prepared by benchmark/reasoning/prepare_data.py (default: $DATA_ROOT/reasoning/<dataset file>)")
    p.add_argument("--output_dir", type=Path, required=True)
    p.add_argument("--attn_type", choices=["CometKV", "Full_Flash_Attn"], default="CometKV")
    p.add_argument("--retrieval_budget", type=float, default=0.02)
    p.add_argument("--index_start_length", type=int, default=0,
                   help="0 = native CometKV indexing from the prompt; 1024 = paper protocol (dense until 1024)")
    p.add_argument("--index_update_interval", type=int, default=128,
                   help="Generated tokens per sealed signature block (paper protocol: 1024)")
    p.add_argument("--samples", type=int, default=8, help="Completions per question (pass@k uses k = samples)")
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--max_new_tokens", type=int, default=32768)
    p.add_argument("--max_length", type=int, default=65536, help="Model position capacity (prompt + output)")
    p.add_argument("--temperature", type=float, default=0.6)
    p.add_argument("--top_p", type=float, default=0.95)
    p.add_argument("--top_k", type=int, default=0)
    p.add_argument("--seed", type=int, default=2025)
    p.add_argument("--max_questions", type=int, default=-1)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--shards", type=int, default=1)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--use_cuda_graph", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--legacy_v1", action="store_true", default=False,
                   help="Disable CometKV v2 optimizations and fall back to legacy v1.")
    args = p.parse_args(argv)
    if args.data_path is None:
        data_root = Path(os.environ.get("DATA_ROOT", PROJECT_ROOT / "data"))
        args.data_path = data_root / "reasoning" / DATASET_FILES[args.dataset]
    if not 0 <= args.shard < args.shards:
        raise SystemExit("--shard must be in [0, --shards)")
    if args.index_update_interval <= 0:
        raise SystemExit("--index_update_interval must be positive")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    # Read by the CometKV cache at construction (window-slide / block size).
    os.environ["COMETKV_INDEX_UPDATE_INTERVAL"] = str(args.index_update_interval)
    import torch
    from model_hub import load_model

    kind = dataset_kind(args.dataset)
    rows = load_jsonl(args.data_path)
    if args.max_questions > 0:
        rows = rows[: args.max_questions]
    rows = [row for index, row in enumerate(rows) if index % args.shards == args.shard]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    target = args.output_dir / "predictions.jsonl"
    records = load_jsonl(target) if target.exists() else []
    done = {(str(r["id"]), r["sample_id"]) for r in records}
    settings = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}
    (args.output_dir / "run_config.json").write_text(json.dumps(settings, indent=2) + "\n")

    tokenizer = load_reasoning_tokenizer(args.model_path)
    llm = load_model(args.model_path, args.max_length, torch.bfloat16, args.device, tokenizer=tokenizer)
    eos_ids = eos_token_ids(tokenizer, llm.config)
    generator = ReasoningGenerator(llm, args.model_path, args, eos_ids)

    for row in rows:
        ids = encode_chat(tokenizer, build_question(row, kind))
        for start in range(0, args.samples, args.batch_size):
            sample_ids = [i for i in range(start, min(args.samples, start + args.batch_size))
                          if (str(row["id"]), i) not in done]
            if not sample_ids:
                continue
            seed = batch_seed(args.seed, row["id"], start)
            seed_all(seed)
            print(f"REASONING_START id={row['id']} samples={sample_ids} input_tokens={ids.shape[1]}", flush=True)
            generated = generator(ids.repeat(len(sample_ids), 1), args.max_new_tokens)
            expected = expected_answer(row, kind)
            batch = []
            for sample_id, tokens in zip(sample_ids, generated):
                text = tokenizer.decode(tokens, skip_special_tokens=True)
                answer = extract_answer(text, kind)
                batch.append({
                    "id": row["id"], "sample_id": sample_id, "seed": seed, "pred": text,
                    "answer": answer, "expected": expected, "correct": answer == expected,
                    "input_tokens": int(ids.shape[1]), "output_tokens": len(tokens),
                    "finish_reason": finish_reason(tokens, eos_ids, args.max_new_tokens),
                    "stats": generator.last_stats,
                })
            append_jsonl(target, batch)
            records.extend(batch)
            print(f"REASONING_DONE id={row['id']} output_tokens={[r['output_tokens'] for r in batch]} "
                  f"answers={[r['answer'] for r in batch]} total_predictions={len(records)}", flush=True)

    summary = score_questions(records, k=args.samples)
    summary.update(dataset=args.dataset, shard=args.shard, shards=args.shards,
                   attn_type=args.attn_type, index_start_length=args.index_start_length,
                   index_update_interval=args.index_update_interval)
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
