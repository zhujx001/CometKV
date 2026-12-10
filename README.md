# CometKV (v2)

## Overview

CometKV accelerates long-context LLM decoding on a single GPU by keeping the retrieval portion of the KV cache in pinned host memory and fetching only a small working set over CUDA Unified Virtual Addressing (UVA). A compact quantized signature selects the top-$H_t$ head tokens, while an unbiased, duplicate-free importance-sampled tail estimates the remaining long-tail attention mass under a strict total retrieval budget $H_t + m_t \equiv K_t$.

**CometKV v2** is now enabled by default (`CometKVOptConfig`) and upgrades the v1 engine (`v1.0` tag) across representation, scoring hardware efficiency, statistical estimation, and budget fairness:

1. **18-Byte SoA 128-bit RaBitQ Signatures (`use_soa_128bit_rabitq=True`)**: Stores full 128 sign bits (`uint32[4]`) in a coalesced Struct-of-Arrays (SoA) layout plus 2-byte per-token metadata (exact longitudinal projection calibration $\tilde{r}_i$ and centered offset $b_i$), paired with query-centered scoring and block-frozen statistics (`stats_mode="block"`).
2. **Transposed BF16 Tensor Core Scorer (`use_tc_bf16_scorer=True`, `group_mean`)**: Unpacks 1-bit signs into BF16 registers in two instructions (zero lookup table) and executes transposed `mma.m16n8k16` Tensor Core tiles ($16 \text{ keys} \times 8 \text{ GQA heads}$) with fused epilogue pool statistics and coarse prefiltering (`use_epilogue_prefilter=True`) feeding an exact 6-kernel Radix Top-K selector.
3. **Unbiased Window HT-OLS Tempering (`proposal_mode="ht_ols"`, `ols_window_agg=True`, `ols_exact_denom=True`)**: Estimates the variance-optimal tempering slope $\lambda_{\text{OLS}}^*$ online from exact tail logits accumulated across the $J=8$-layer reuse window using an exact tail-pool variance denominator $\operatorname{Var}_{T_{\ell_0}}(\hat{\ell}^{(\ell_0)})$ — completely calibration-free.
4. **Defensive Support & Truncated-IS Cushion (`defensive_eps=0.1`, `tail_clip_delta=4.0`)**: Mixes a 10% full-pool uniform defensive floor so non-overlapping tokens $H_{\ell_0} \setminus H_\ell$ maintain strictly positive inclusion probabilities across reuse windows, with $\delta=4.0$ log-weight clipping to prevent heavy-tail variance spikes.
5. **Zero-Duplicate Systematic PPS (`sampler_mode="systematic_pps"`)**: Water-filled without-replacement PPS sampling eliminates duplicate tail draws and host deduplication overhead, streamed asynchronously over a secondary CUDA tail stream into a shared-memory hash-set merge kernel.
6. **Strict Iso-Budget Split (`strict_capped_quarter_tail=True`)**: Allocates $m_t = \min(256, \lfloor K_t / 4 \rfloor)$ and $H_t = K_t - m_t$ so total retrieved tokens per layer equal $K_t$ strictly (with `sink=4`, `recent=32` outside the retrieval budget), served by a dynamic $W=8$ set-associative GPU token cache (`COMETKV_TOKEN_CACHE_MULT=4.0` up to available VRAM headroom).

To run or benchmark the legacy v1 baseline (`16B` AoS signatures, fixed $\beta=2.0$, multinomial sampling, out-of-budget tail `sample_size=256`), pass `--legacy_v1` on any CLI entrypoint or set `COMETKV_OPT_ENABLE=0`.

---

## Backends

| `attn_type` | Retrieval KV | Selection and purpose |
|---|---|---|
| `CometKV` | Pinned CPU memory gathered via UVA | **v2 default**: 18B SoA 128-bit RaBitQ, BF16 Tensor Core scorer, Radix Top-K, `HT_OLS_win` + Systematic PPS tail, and 8-way GPU token cache |
| `CometKV_GPU` | GPU memory | Identical selection/sampling algorithm without host-transfer latency (controlled speed & ablation comparisons) |
| `Full_Flash_Attn` | Dense GPU KV | Exact full-attention baseline |
| `Exact_TopK` | Dense GPU KV | Exact query-key Top-K oracle baseline (eager decode; Llama/Mistral) |

`CometKV` and `CometKV_GPU` require equal-length, unpadded prompts within a batch (`batch_size=1` or padded-free identical prompt lengths).

---

## Install & Build

Python 3.10 and a CUDA 12.x toolkit matching your PyTorch CUDA build are recommended.

```bash
conda create -n cometkv python=3.10 -y
conda activate cometkv
conda install -y mkl
python -m pip install pip==25.0

python -m pip install -r requirements.txt
python -m pip install -r requirements-cu128.txt

export CUDA_HOME=/path/to/your/cuda-12.x
export PATH="$CUDA_HOME/bin:$PATH"

cd library/cometkv
python -m pip install --no-build-isolation .
cd ../..
```

For gated HuggingFace models (`meta-llama/...`, `mistralai/...`), authenticate via `huggingface-cli login` (or `HF_TOKEN`), or point `--model_name` / `config/paths.json` to a local checkpoint directory.

---

## Quick Start

Model and dataset bindings live in `config/paths.json` (override with `COMETKV_PATH_CONFIG=/path/to/paths.json`, or pass `--model_name` directly).

```bash
conda activate cometkv
export PYTHONPATH="$PWD:$PWD/library/cometkv${PYTHONPATH:+:$PYTHONPATH}"
export COMETKV_EVENT_PROFILE=0

# Default CometKV v2 (2% strict iso-budget, CUDA Graph enabled)
python -u simple_test.py \
  --model_name /path/to/Llama-3.1-8B-Instruct \
  --attn_type CometKV \
  --retrieval_budget 0.02 \
  --use_cuda_graph \
  --profile_timing
```

Useful variants:
- `--attn_type Full_Flash_Attn` or `--attn_type CometKV_GPU`
- `--legacy_v1` (or `COMETKV_OPT_ENABLE=0`) to run the legacy v1 baseline
- `COMETKV_SAMPLE_SIZE=0` to disable the sampled tail (pure Top-$K_t$ head retrieval with 18B RaBitQ + BF16 TC)

---

## Data Preparation & Benchmarks

`scripts/prepare_data.sh` downloads LongBench, fetches RULER source corpora, and prepares synthetic RULER tasks idempotently:

```bash
# Prepare LongBench + 13 RULER tasks x 32K/64K/96K (50 samples each)
DATA_ROOT=/path/to/data bash scripts/prepare_data.sh

# Prepare RULER subset only
PREPARE_LONGBENCH=0 TASKS="fwe niah_single_1 vt" RULER_LENGTHS="32768" \
  DATA_ROOT=/path/to/data bash scripts/prepare_data.sh
```

Run the benchmark suites (add `DRY_RUN=1` to inspect generated commands):

```bash
# LongBench (16-task paper set)
DATA_ROOT=/path/to/data bash scripts/run_longbench.sh

# RULER (32K / 64K / 96K)
DATA_ROOT=/path/to/data bash scripts/run_ruler.sh

# Long-CoT Reasoning (DeepSeek-R1-Distill AIME 2026 & GPQA Diamond, pass@8)
python benchmark/reasoning/prepare_data.py --output_dir /path/to/data/reasoning
DATA_ROOT=/path/to/data MODEL_NAME=r1-llama INDEX_MODE=paper bash scripts/run_reasoning.sh

# Decode latency / TPOT vs sequence length & batch throughput sweeps
bash scripts/run_fwe_latency.sh
bash scripts/run_fwe_batch_throughput.sh
bash throughput_eval/run.sh
```

Wrapper environment variables: `MODEL_NAME` (`llama-3.1` | `qwen` | `qwen-32b` | `mistral` | `r1-llama` | `r1-qwen`), `MODEL_PATH`, `ATTN_TYPE` (`CometKV`), `BUDGET` (`0.02`), `GPU_ID` (`0`), `CONDA_ENV` (`cometkv`), `DATA_ROOT`, `COMETKV_OPT_ENABLE` (`1` default; `0` for legacy v1).

---

## Locked Default Configuration (`CometKVOptConfig`)

| Setting | Default (`v2`) | Description |
|---|---:|---|
| `--retrieval_budget` | `0.02` | Total retrieval fraction $K_t = \lfloor \text{budget} \times L_{\text{cand}} \rfloor$ |
| `--cometkv_static_pattern_start` / `_end` | `4` / `32` | Always-visible sink / recent window sizes (excluded from retrieval budget) |
| `COMETKV_OPT_ENABLE` | `1` (default ON) | Set to `0` (or pass `--legacy_v1`) to restore legacy `v1.0` defaults |
| `use_soa_128bit_rabitq` | `True` | 18B SoA 128-bit RaBitQ signatures + $\tilde{r}_i, b_i$ + query centering |
| `use_tc_bf16_scorer` / `gqa_scoring_mode` | `True` / `group_mean` | Transposed BF16 `mma.m16n8k16` Tensor Core scorer + fused epilogue stats |
| `use_epilogue_prefilter` | `True` | Coarse epilogue threshold filter before exact Radix Top-K |
| `proposal_mode` / `ols_window_agg` / `ols_exact_denom` | `ht_ols` / `True` / `True` | Unbiased $J=8$-window `HT_OLS_win` with exact tail-pool variance denominator |
| `sampler_mode` / `defensive_eps` / `tail_clip_delta` | `systematic_pps` / `0.1` / `4.0` | Duplicate-free Systematic PPS, 10% uniform floor, 4-nat IS clip |
| `strict_capped_quarter_tail` | `True` | Strict iso-budget $m_t = \min(256, \lfloor K_t / 4 \rfloor)$, $H_t = K_t - m_t$ |
| `COMETKV_TOKEN_CACHE_WAYS` / `_MULT` | `8` / `4.0` | 8-way set-associative GPU token cache sized dynamically up to $4K_t$ |

Individual module ablations can be toggled via `COMETKV_OPT_*` environment variables (see `cache_hub/cometkv_opt_config.py`).

---

## Supported Models

Built-in templates and `config/paths.json` entries cover:
- `meta-llama/Llama-3.1-8B-Instruct`
- `gradientai/Llama-3-8B-Instruct-Gradient-1048k`
- `Qwen/Qwen2.5-7B-Instruct`
- `Qwen/Qwen2.5-32B-Instruct`
- `mistralai/Mistral-7B-Instruct-v0.2`
- `deepseek-ai/DeepSeek-R1-Distill-Llama-8B`
- `deepseek-ai/DeepSeek-R1-Distill-Qwen-7B`

---

## Tests

Run repository & benchmark unit tests:

```bash
python -m pytest -q \
  test/test_paths.py \
  test/test_optional_backend_imports.py \
  test/test_environment_metadata.py \
  benchmark/longbench \
  benchmark/ruler \
  benchmark/reasoning/test_reasoning_local.py \
  scripts/test_run_cometkv_benchmarks.py
```

After compiling the CUDA extension, run the CometKV v2 and kernel regression suites:

```bash
python -m pytest -q library/cometkv/test/test_cometkv_v2_opt.py
python -m pytest -q library/cometkv/test/test_cometkv_*.py
```

---

## License

Apache License 2.0 — see [LICENSE](LICENSE). The RULER data-generation utilities under `benchmark/ruler/data/` derive from NVIDIA [RULER](https://github.com/NVIDIA/RULER) (Apache-2.0); LongBench evaluation utilities derive from [THUDM/LongBench](https://github.com/THUDM/LongBench) (MIT).
