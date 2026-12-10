"""CPU tests for the reasoning entry point: prompts, seeds, index timing, scoring, data prep."""
import json
import sys
from argparse import Namespace
from pathlib import Path

import pytest
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from benchmark.reasoning import eval as reasoning_eval  # noqa: E402
from benchmark.reasoning import pred  # noqa: E402
from benchmark.reasoning.answers import extract_answer, pass_at_k, score_questions  # noqa: E402
from benchmark.reasoning.prepare_data import aime_rows, gpqa_rows  # noqa: E402

EOS = 9


def test_answer_extraction_matches_the_paper_scorer():
    assert extract_answer("We computed 123, then 456.", "aime") == ""
    assert extract_answer("First \\boxed{12}; finally \\boxed{007}", "aime") == "7"
    assert extract_answer("\\boxed{1001}", "aime") == ""
    assert extract_answer("Answer: B", "gpqa") == "B"
    assert extract_answer("Option B could be right.", "gpqa") == ""


def test_pass_at_k_and_question_average():
    with pytest.raises(ValueError):
        pass_at_k(1, 7)
    assert pass_at_k(1, 8) == 1
    assert pass_at_k(0, 8) == 0
    rows = [{"id": q, "sample_id": s, "correct": q == "a"} for q in "ab" for s in range(8)]
    assert score_questions(rows)["score"] == 50


def test_prompts_match_the_paper_protocol():
    assert pred.build_question({"question": "Q?"}, "aime") == (
        "Q?\nPlease reason carefully and put your final integer answer in \\boxed{}."
    )
    row = {"question": "Q?", "choices": ["w", "x", "y", "z"]}
    assert pred.build_question(row, "gpqa") == (
        "Q?\n\nA. w\nB. x\nC. y\nD. z\nPlease put the letter of your final answer in \\boxed{}."
    )
    assert pred.expected_answer({"answer": " 007 "}, "aime") == "7"
    assert pred.dataset_kind("gpqa") == "gpqa" and pred.dataset_kind("aime26") == "aime"


def test_batch_seeds_reproduce_the_recorded_paper_runs():
    # Seeds recorded in the paper's R1-Llama-8B predictions.
    assert pred.batch_seed(2025, "aime26-0", 0) == 750059
    assert pred.batch_seed(2025, "aime26-1", 0) == 5709
    assert pred.batch_seed(2025, "gpqa-diamond-7", 0) == 847722
    assert pred.batch_seed(2025, "gpqa-diamond-7", 4) == 847726


def test_trim_at_eos_and_finish_reason():
    assert pred.trim_at_eos([[1, 9, 3], [1, 2]], {EOS}) == [[1, 9], [1, 2]]
    assert pred.finish_reason([1, 9], {EOS}, 4) == "eos"
    assert pred.finish_reason([1, 2, 3, 4], {EOS}, 4) == "length"


class FakeLLM:
    def __init__(self, outputs):
        self.outputs, self.calls = list(outputs), []
        self.layers = [Namespace(device="cpu")]
        self.generate_latency_stats = {}

    def generate(self, **kwargs):
        self.calls.append(kwargs)
        return self.outputs.pop(0)


def make_generator(llm, **overrides):
    args = Namespace(attn_type="CometKV", index_start_length=0, use_cuda_graph=True, retrieval_budget=0.02,
                     temperature=0.6, top_p=0.95, top_k=0)
    vars(args).update(overrides)
    generator = pred.ReasoningGenerator(llm, "model", args, {EOS})
    generator._config = lambda length, attention: {"length": length, "attention": attention}
    return generator


def test_native_mode_generates_once_from_the_prompt_with_cuda_graph():
    llm = FakeLLM([[[11, 9, 0], [12, 13, 14]]])
    rows = make_generator(llm)(torch.ones((2, 3), dtype=torch.int64), 3)
    assert rows == [[11, 9], [12, 13, 14]]
    (call,) = llm.calls
    assert call["attention_type"] == "CometKV" and call["use_cuda_graph"] is True
    assert call["max_new_length"] == 3 and call["do_sample"] is True and call["ignore_eos"] is False
    assert (call["temperature"], call["top_p"], call["top_k"]) == (0.6, 0.95, 0)
    assert call["attn_config"] == {"length": 3, "attention": "CometKV"}


def test_paper_protocol_dense_prefix_then_exact_reprefill():
    llm = FakeLLM([[[9], [11, 12], [13, 14]], [[15, 9], [16, 9]]])
    generator = make_generator(llm, index_start_length=4)
    rows = generator(torch.ones((3, 2), dtype=torch.int64), 4)
    assert rows == [[9], [11, 12, 15, 9], [13, 14, 16, 9]]
    prefix, suffix = llm.calls
    assert prefix["attention_type"] == "Full_Flash_Attn" and prefix["use_cuda_graph"] is False
    assert prefix["max_new_length"] == 2
    assert suffix["attention_type"] == "CometKV" and suffix["max_new_length"] == 2
    assert suffix["inputs_ids"].tolist() == [[1, 1, 11, 12], [1, 1, 13, 14]]
    assert generator.last_stats["mode"] == "dense_prefix_then_index"


def test_full_attention_baseline_never_uses_cuda_graph():
    llm = FakeLLM([[[5, 9]]])
    make_generator(llm, attn_type="Full_Flash_Attn", index_start_length=1024)(torch.ones((1, 2), dtype=torch.int64), 2)
    (call,) = llm.calls
    assert call["attention_type"] == "Full_Flash_Attn" and call["use_cuda_graph"] is False


def test_parse_args_defaults_to_native_paper_sampling(tmp_path, monkeypatch):
    monkeypatch.setenv("DATA_ROOT", str(tmp_path))
    args = pred.parse_args(["--model_path", "m", "--output_dir", str(tmp_path / "out"), "--dataset", "gpqa"])
    assert args.index_start_length == 0 and args.index_update_interval == 128
    assert (args.samples, args.batch_size, args.max_new_tokens, args.seed) == (8, 8, 32768, 2025)
    assert args.use_cuda_graph is True and args.attn_type == "CometKV"
    assert args.data_path == tmp_path / "reasoning" / "gpqa_diamond_seed42_n30.jsonl"


def test_gpqa_subset_is_deterministic_and_keeps_the_correct_option():
    raw = [{"Question": f"q{i}", "Correct Answer": f"right{i}", "Incorrect Answer 1": "a",
            "Incorrect Answer 2": "b", "Incorrect Answer 3": "c"} for i in range(20)]
    first, second = gpqa_rows(raw, 42, 5), gpqa_rows(raw, 42, 5)
    assert first == second and len(first) == 5
    assert [r["source_index"] for r in first] == sorted(r["source_index"] for r in first)
    for row in first:
        assert row["choices"][ord(row["answer"]) - 65] == f"right{row['source_index']}"
        assert row["id"] == f"gpqa-diamond-{row['source_index']}"


def test_aime_rows_keep_problem_order_and_ids():
    rows = aime_rows([{"problem": "p0", "answer": 7}, {"problem": "p1", "answer": "12"}])
    assert rows == [{"id": "aime26-0", "question": "p0", "answer": "7"},
                    {"id": "aime26-1", "question": "p1", "answer": "12"}]


def test_eval_rescore_reports_pass_at_k(tmp_path):
    rows = [{"id": "aime26-0", "sample_id": s, "pred": "\\boxed{7}" if s == 0 else "no", "answer": "",
             "expected": "7"} for s in range(8)]
    (tmp_path / "predictions.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    summary = reasoning_eval.rescore(tmp_path / "predictions.jsonl", 8)
    assert summary["score"] == 100 and summary["changed_answers"] == 1
