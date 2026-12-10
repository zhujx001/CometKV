"""Deterministic unit tests for CometKV v2 Modules A-F (#1-#7 + #9).

Covers Specification Section 7 items 1-6 (kernel accuracy & latency, metric warping
identity & RoPE commutativity, unbiased HT-EMA nu^2 & lambda* bounds, Systematic PPS
uniqueness & unbiasedness, Ratio CV numerator/denominator synchrony, fixed-budget
H_t + m_t == K_t invariant, m_t == 0 safety, CUDA graph replay, and elastic offload).
"""

from __future__ import annotations

import math
import statistics
import time

import numpy as np
import pytest
import torch
import torch.nn.functional as F

if not torch.cuda.is_available():
    pytest.skip("CometKV v2 tests require a CUDA GPU.", allow_module_level=True)

from cache_hub.cometkv_cache import cometkv_cache
from cache_hub.cometkv_opt_config import (
    CometKVOptConfig,
    apply_rope_pair_symmetry,
    compute_metric_warping_diag,
)
from cache_hub import cometkv_v2_ops as v2_ops
from cometkv import (
    exact_topk_prefilter_into,
    grouped_signature_score_into,
    sampled_tail_attention_merge,
    tc_bf16_raw_dot_into,
    tc_bf16_signature_score_into,
)

DEVICE = "cuda:0"
DTYPE = torch.bfloat16


# ===========================================================================
# Unit Test 1: Tensor Core 1-bit -> BF16 Kernel Accuracy & Latency (Module A + B)
# ===========================================================================

@pytest.mark.parametrize("k_dim", [128, 256])
@pytest.mark.parametrize("g", [1, 4, 7, 8])
@pytest.mark.parametrize("seq_len", [4096, 98304])
def test_1_tc_bf16_raw_dot_accuracy(k_dim, g, seq_len):
    """Compare custom mma.m16n8k16.bf16 kernel against PyTorch FP32 unpacked reference."""
    torch.manual_seed(42 + k_dim + g * 10 + seq_len)
    rows = 2 if seq_len == 98304 else 4

    # Realistic unit-RMS query projections (like q / sqrt(d) or BF16 projected queries)
    q_fp32 = torch.randn((rows, g, k_dim), dtype=torch.float32, device=DEVICE) / math.sqrt(k_dim)
    q_bf16 = q_fp32.to(torch.bfloat16).contiguous()

    # Random 1-bit sign vectors packed with A.1 convention: 0 -> +1.0, 1 -> -1.0
    sign_bits = torch.randint(
        0, 2**31 - 1, (rows, seq_len, k_dim // 32), dtype=torch.int32, device=DEVICE
    ).to(torch.uint32)
    # Also exercise bit 31 (MSB) being 1!
    msb = torch.randint(0, 2, (rows, seq_len, k_dim // 32), dtype=torch.int64, device=DEVICE) << 31
    sign_bits = (sign_bits.to(torch.int64) | msb).to(torch.uint32).contiguous()

    out_tc = torch.empty((rows, g, seq_len), dtype=torch.float32, device=DEVICE)
    tc_bf16_raw_dot_into(q_bf16, sign_bits, out_tc)

    # PyTorch FP32 unpacked reference (chunked for 98304 to bound memory)
    ref = torch.empty_like(out_tc)
    chunk = 16384
    for cs in range(0, seq_len, chunk):
        ce = min(seq_len, cs + chunk)
        k_unpacked = v2_ops.unpack_sign_bits_u32_to_float(sign_bits[:, cs:ce, :])  # [rows, C, k_dim]
        ref[:, :, cs:ce] = torch.einsum("rgd,rtd->rgt", q_fp32, k_unpacked)

    max_abs_err = (out_tc - ref).abs().max().item()
    cos_sim = F.cosine_similarity(out_tc.flatten(), ref.flatten(), dim=0).item()
    assert max_abs_err < 2e-2, f"k_dim={k_dim} G={g} L={seq_len}: max_abs_err={max_abs_err}"
    assert cos_sim > 0.9999, f"k_dim={k_dim} G={g} L={seq_len}: cos_sim={cos_sim}"


@pytest.mark.parametrize("agg_mode", [0, 1, 2])
@pytest.mark.parametrize("g", [1, 4, 7, 8])
def test_1b_tc_bf16_fused_scorer_epilogue_and_prefilter(agg_mode, g):
    """Verify full fused TC scorer (dequant + GQA agg + pool stats + prefilter Top-K) vs FP32 oracle."""
    if agg_mode == 0 and g != 1:
        pytest.skip("group_mean uses G=1")
    torch.manual_seed(101 + agg_mode * 10 + g)
    rows, tokens, k_dim, blocks = 4, 4111, 128, 3  # non-multiple-of-16 length!
    start, end = 4, 4079
    prompt_len = 3800
    block_size, overlap = 128, 32

    # Build real SoA signatures via Module A encoder
    keys = torch.randn((rows, tokens, k_dim), dtype=torch.float32, device=DEVICE)
    mu_k = keys.mean(dim=1, keepdim=True)
    mu_q = torch.randn((rows, k_dim), dtype=torch.float32, device=DEVICE) * 0.5
    orth, _ = torch.linalg.qr(torch.randn((k_dim, k_dim), device=DEVICE))
    enc = v2_ops.encode_soa_128bit_rabitq(keys - mu_k, orth, mu_q_tilde=mu_q)

    r_lo = enc["r_lo"].unsqueeze(1).expand(rows, blocks).contiguous()
    r_step = enc["r_step"].unsqueeze(1).expand(rows, blocks).contiguous()
    b_lo = enc["b_lo"].unsqueeze(1).expand(rows, blocks).contiguous()
    b_step = enc["b_step"].unsqueeze(1).expand(rows, blocks).contiguous()
    boff = torch.randn((rows, g, blocks), dtype=torch.float32, device=DEVICE) * 0.3

    q_fp32 = torch.randn((rows, g, k_dim), dtype=torch.float32, device=DEVICE) / math.sqrt(k_dim)
    q_bf16 = q_fp32.to(torch.bfloat16).contiguous()

    scores = torch.full((rows, tokens), float("-inf"), dtype=torch.float32, device=DEVICE)
    head_logits = torch.full((rows, g, tokens), float("-inf"), dtype=torch.float32, device=DEVICE)
    pool_sum_l = torch.zeros((rows,), dtype=torch.float32, device=DEVICE)
    pool_sum_l2 = torch.zeros((rows,), dtype=torch.float32, device=DEVICE)
    pool_max_ord = torch.zeros((rows,), dtype=torch.int32, device=DEVICE)
    pool_count = torch.zeros((rows,), dtype=torch.int32, device=DEVICE)
    pool_stats = torch.zeros((rows, 4), dtype=torch.float32, device=DEVICE)
    pf_thresh = torch.full((rows,), float("-inf"), dtype=torch.float32, device=DEVICE)
    pf_ids = torch.empty((rows, 2048), dtype=torch.int32, device=DEVICE)
    pf_cnt = torch.zeros((rows,), dtype=torch.int32, device=DEVICE)

    rsqrt_d = 1.0 / math.sqrt(k_dim)
    tc_bf16_signature_score_into(
        q_bf16, enc["sign_bits"], enc["meta"],
        r_lo, r_step, b_lo, b_step, boff,
        scores, head_logits,
        pool_sum_l, pool_sum_l2, pool_max_ord, pool_count, pool_stats,
        pf_thresh, pf_ids, pf_cnt,
        start, end, prompt_len, block_size, overlap, rsqrt_d, agg_mode,
    )

    # PyTorch FP32 reference
    signs = v2_ops.unpack_sign_bits_u32_to_float(enc["sign_bits"][:, start:end, :])
    dots = torch.einsum("rgd,rtd->rgt", q_fp32, signs)
    tok_ids = torch.arange(start, end, device=DEVICE)
    ep = torch.where(tok_ids < prompt_len, torch.zeros_like(tok_ids), 1 + (tok_ids - prompt_len + overlap) // block_size).clamp(0, blocks - 1)
    r_val = torch.exp(r_lo[:, ep] + enc["meta"][:, start:end, 0].float() * r_step[:, ep])
    b_val = b_lo[:, ep] + enc["meta"][:, start:end, 1].float() * b_step[:, ep]
    l_ref = (dots * r_val.unsqueeze(1) + b_val.unsqueeze(1) + boff[:, :, ep]) * rsqrt_d
    if agg_mode == 0:
        ref_sc = l_ref[:, 0, :]
    elif agg_mode == 1:
        ref_sc = l_ref.amax(dim=1)
    else:
        ref_sc = torch.logsumexp(l_ref, dim=1) - math.log(g)

    got = scores[:, start:end]
    assert (got - ref_sc).abs().max().item() < 2e-2
    assert F.cosine_similarity(got.flatten(), ref_sc.flatten(), dim=0).item() > 0.9999
    assert (head_logits[:, :, start:end] - l_ref).abs().max().item() < 2e-2

    # Check fused full-pool stats (mean, var, max, count)
    torch.testing.assert_close(pool_stats[:, 0], got.mean(dim=1), atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(pool_stats[:, 1], got.var(dim=1, unbiased=False), atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(pool_stats[:, 2], got.amax(dim=1), atol=1e-5, rtol=1e-5)
    assert (pool_stats[:, 3] == float(end - start)).all()

    # Check Epilogue prefilter Top-K (pass 1: fallback since thresh=-inf overflows pf_cap=2048;
    # pass 2: fast prefiltered path using updated pf_thresh!)
    k = 128
    out_idx = torch.full((rows, k), -1, dtype=torch.int32, device=DEVICE)
    hist = torch.empty((rows, (tokens + 1023) // 1024, 288), dtype=torch.int32, device=DEVICE)
    cands = torch.empty((rows, tokens), dtype=torch.int32, device=DEVICE)
    state = torch.empty((rows, 7), dtype=torch.int32, device=DEVICE)
    expected = torch.topk(scores, k, dim=1).indices.sort(dim=1).values.to(torch.int32)

    # Pass 1 (overflow fallback -> updates pf_thresh)
    assert (pf_cnt > 2048).all()
    exact_topk_prefilter_into(
        scores, out_idx, hist, cands, state, pf_ids, pf_cnt, pool_stats, pf_thresh, k, start, end, 1.5
    )
    assert torch.equal(out_idx, expected)
    assert torch.isfinite(pf_thresh).all()

    # Pass 2 (re-score with updated pf_thresh -> triggers compact fast path!)
    tc_bf16_signature_score_into(
        q_bf16, enc["sign_bits"], enc["meta"],
        r_lo, r_step, b_lo, b_step, boff,
        scores, None,
        pool_sum_l, pool_sum_l2, pool_max_ord, pool_count, pool_stats,
        pf_thresh, pf_ids, pf_cnt,
        start, end, prompt_len, block_size, overlap, rsqrt_d, agg_mode,
    )
    assert (pf_cnt >= k).all() and (pf_cnt <= 2048).all(), f"Expected compact prefilter pool, got {pf_cnt.tolist()}"
    out_idx.fill_(-1)
    exact_topk_prefilter_into(
        scores, out_idx, hist, cands, state, pf_ids, pf_cnt, pool_stats, pf_thresh, k, start, end, 1.5
    )
    assert torch.equal(out_idx, expected)


def test_1c_tc_vs_v1_cuda_core_latency_benchmark():
    """Print latency comparison (ms) of custom TC BF16 scorer vs v1 CUDA Core scorer at L=98304."""
    torch.manual_seed(7)
    rows, tokens, g, k_dim, blocks = 8, 98304, 4, 128, 2
    start, end, prompt_len = 4, tokens - 32, tokens - 32

    # v2 SoA inputs
    q_bf16 = torch.randn((rows, g, k_dim), dtype=torch.bfloat16, device=DEVICE)
    sign_bits = torch.randint(0, 2**30, (rows, tokens, k_dim // 32), dtype=torch.int32, device=DEVICE).to(torch.uint32)
    meta = torch.randint(0, 256, (rows, tokens, 2), dtype=torch.uint8, device=DEVICE)
    r_lo = torch.zeros((rows, blocks), dtype=torch.float32, device=DEVICE)
    r_step = torch.full_like(r_lo, 0.01)
    b_lo = torch.zeros_like(r_lo)
    b_step = torch.full_like(r_lo, 0.01)
    boff = torch.zeros((rows, g, blocks), dtype=torch.float32, device=DEVICE)
    scores_v2 = torch.full((rows, tokens), float("-inf"), dtype=torch.float32, device=DEVICE)
    p_s = torch.zeros((rows,), dtype=torch.float32, device=DEVICE)
    p_s2 = torch.zeros((rows,), dtype=torch.float32, device=DEVICE)
    p_m = torch.zeros((rows,), dtype=torch.int32, device=DEVICE)
    p_c = torch.zeros((rows,), dtype=torch.int32, device=DEVICE)
    p_st = torch.zeros((rows, 4), dtype=torch.float32, device=DEVICE)

    # v1 CUDA Core inputs (per-head G=4 mean_prob / scalar & group_mean G=1 lookup)
    keys_v1 = torch.randint(0, 256, (rows, tokens, 16), dtype=torch.uint8, device=DEVICE)
    starts = torch.tensor([[start, 0]] * rows, dtype=torch.int32, device=DEVICE)
    ends = torch.tensor([[end, 0]] * rows, dtype=torch.int32, device=DEVICE)
    q_v1_g4 = torch.randn((rows, g, 128), dtype=torch.float32, device=DEVICE)
    qt_v1_g4 = q_v1_g4[..., :112].sum(-1).contiguous()
    q_v1_g1 = q_v1_g4[:, :1, :].contiguous()
    qt_v1_g1 = qt_v1_g4[:, :1].contiguous()
    hl_v1 = torch.full((rows, g, tokens), float("-inf"), dtype=torch.float32, device=DEVICE)
    clse = torch.empty((rows, g, (tokens + 255) // 256), dtype=torch.float32, device=DEVICE)
    hlse = torch.empty((rows, g), dtype=torch.float32, device=DEVICE)
    scores_v1 = torch.full((rows, tokens), float("-inf"), dtype=torch.float32, device=DEVICE)

    def _bench(fn, warmup=20, iters=100):
        for _ in range(warmup):
            fn()
        torch.cuda.synchronize()
        times = []
        for _ in range(5):
            s = torch.cuda.Event(enable_timing=True)
            e = torch.cuda.Event(enable_timing=True)
            s.record()
            for _ in range(iters):
                fn()
            e.record()
            e.synchronize()
            times.append(s.elapsed_time(e) / iters)
        return statistics.median(times)

    t_v2_g4 = _bench(lambda: tc_bf16_signature_score_into(
        q_bf16, sign_bits, meta, r_lo, r_step, b_lo, b_step, boff,
        scores_v2, None, p_s, p_s2, p_m, p_c, p_st, None, None, None,
        start, end, prompt_len, 128, 32, 1.0 / math.sqrt(k_dim), 1,
    ))
    t_v1_g4_scalar = _bench(lambda: grouped_signature_score_into(
        q_v1_g4, qt_v1_g4, keys_v1, starts, ends, r_lo, r_step, boff,
        hl_v1, clse, hlse, scores_v1, 112, end - start, prompt_len, end, 128, 32, 0.01, 0.1, True, False,
    ))
    t_v1_g1_lut = _bench(lambda: grouped_signature_score_into(
        q_v1_g1, qt_v1_g1, keys_v1, starts, ends, r_lo, r_step, boff[:, :1, :].contiguous(),
        hl_v1[:, :1, :].contiguous(), clse[:, :1, :].contiguous(), hlse[:, :1].contiguous(),
        scores_v1, 112, end - start, prompt_len, end, 128, 32, 1.0, 8.0, False, True,
    ))
    print(
        f"\n[Benchmark L=98304, rows=8, K=128] "
        f"v2 TC BF16 (G=4 per_head_max + stats): {t_v2_g4:.4f} ms | "
        f"v1 CUDA Core (G=4 mean_prob scalar): {t_v1_g4_scalar:.4f} ms "
        f"({t_v1_g4_scalar / t_v2_g4:.2f}x speedup) | "
        f"v1 CUDA Core (G=1 q_sum LUT): {t_v1_g1_lut:.4f} ms "
        f"({t_v1_g1_lut / t_v2_g4:.2f}x)"
    )
    assert t_v2_g4 > 0.0


# ===========================================================================
# Unit Test 2: Metric Warping Identity & RoPE Commutativity (Module A.3)
# ===========================================================================

def _apply_rope_ref(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, layout: str) -> torch.Tensor:
    """Reference RoPE rotation for rotate_half (j, j+d/2) and interleaved (2j, 2j+1)."""
    d = x.size(-1)
    half = d // 2
    if layout == "rotate_half":
        x1, x2 = x[..., :half], x[..., half:]
        return torch.cat((x1 * cos - x2 * sin, x2 * cos + x1 * sin), dim=-1)
    x_even, x_odd = x[..., 0::2], x[..., 1::2]
    out = torch.empty_like(x)
    out[..., 0::2] = x_even * cos - x_odd * sin
    out[..., 1::2] = x_odd * cos + x_even * sin
    return out


@pytest.mark.parametrize("layout", ["rotate_half", "interleaved"])
def test_2_metric_warping_identity_and_rope_commutativity(layout):
    """Verify <d^-1 dq, d dk> == <dq, dk> (< 1e-5) and D * RoPE(x) == RoPE(D * x)."""
    torch.manual_seed(2026)
    kv_heads, n_tok, dim = 4, 256, 128
    # Construct anisotropic per-channel variances (unit-RMS scale like post-RoPE LLM Q/K)
    q_scale = torch.linspace(0.2, 3.0, dim, device=DEVICE) / math.sqrt(dim)
    k_scale = torch.linspace(3.0, 0.2, dim, device=DEVICE)
    dq = torch.randn((kv_heads, n_tok, dim), device=DEVICE) * q_scale
    dk = torch.randn((kv_heads, n_tok, dim), device=DEVICE) * k_scale

    d_star = compute_metric_warping_diag(dq, dk, rope_layout=layout)
    assert d_star.min().item() >= 0.25 - 1e-6 and d_star.max().item() <= 4.0 + 1e-6
    assert (d_star - 1.0).abs().max().item() > 0.2, "d* should be non-trivial"

    # 1. Exact inner-product preservation: <d^-1 dq, d dk> == <dq, dk>
    d_inv = 1.0 / d_star
    ip_orig = (dq * dk).sum(dim=-1)
    ip_warped = ((dq * d_inv.unsqueeze(1)) * (dk * d_star.unsqueeze(1))).sum(dim=-1)
    max_ip_err = (ip_warped - ip_orig).abs().max().item()
    assert max_ip_err < 1e-5, f"Inner product mismatch: {max_ip_err}"

    # 2. Strict commutativity with RoPE: D @ RoPE(x) == RoPE(D @ x)
    theta = torch.randn((1, n_tok, dim // 2), device=DEVICE) * 10.0
    cos, sin = theta.cos(), theta.sin()
    lhs = _apply_rope_ref(dk, cos, sin, layout) * d_star.unsqueeze(1)
    rhs = _apply_rope_ref(dk * d_star.unsqueeze(1), cos, sin, layout)
    max_comm_err = (lhs - rhs).abs().max().item()
    assert max_comm_err < 1e-5, f"RoPE commutativity error ({layout}): {max_comm_err}"

    # 3. Also verify commutativity with FlashInfer's actual RoPE kernel for rotate_half (is_neox=True)
    if layout == "rotate_half":
        import flashinfer
        pos = torch.arange(n_tok, dtype=torch.int32, device=DEVICE)
        inv_freq = 1.0 / (10000.0 ** (torch.arange(0, dim, 2, device=DEVICE, dtype=torch.float32) / dim))
        freqs = torch.outer(pos.float(), inv_freq)
        cos_sin = torch.cat((freqs.cos(), freqs.sin()), dim=-1).contiguous()
        x0 = torch.randn((n_tok, kv_heads, dim), dtype=torch.float32, device=DEVICE)
        d_vec = d_star.unsqueeze(0)  # [1, kv_heads, dim]

        q1 = x0.clone().to(DTYPE).reshape(n_tok, -1)
        k1 = x0.clone().to(DTYPE).reshape(n_tok, -1)
        flashinfer.rope.apply_rope_with_cos_sin_cache_inplace(pos, q1, k1, dim, cos_sin, True)
        fi_lhs = k1.reshape(n_tok, kv_heads, dim).float() * d_vec

        q2 = (x0 * d_vec).to(DTYPE).reshape(n_tok, -1)
        k2 = (x0 * d_vec).to(DTYPE).reshape(n_tok, -1)
        flashinfer.rope.apply_rope_with_cos_sin_cache_inplace(pos, q2, k2, dim, cos_sin, True)
        fi_rhs = k2.reshape(n_tok, kv_heads, dim).float()
        # BF16 rounding tolerance
        assert F.cosine_similarity(fi_lhs.flatten(), fi_rhs.flatten(), dim=0).item() > 0.9999


# ===========================================================================
# Unit Test 3: Unbiased nu_HT^2 Convergence & lambda* Boundary Tests (Module C)
# ===========================================================================

def test_3_unbiased_nu_ht_and_lambda_boundaries():
    """Verify HT estimator converges to true nu^2 (< 5% error) and lambda* bounds have no NaN."""
    torch.manual_seed(12345)
    rows, n_tail, m = 4, 4096, 128
    sigma_l = 2.0
    true_nu2 = 0.85

    # Construct fixed non-uniform tail proposal p_j (must be strictly positive, sum to 1)
    base_logits = torch.randn((rows, n_tail), device=DEVICE) * sigma_l
    p = F.softmax(0.4 * base_logits, dim=-1) * 0.9 + 0.1 / n_tail

    # Run 100 independent HT draws on synthetic (l, l_hat = l + eta), eta ~ N(0, true_nu2)
    est_accum = torch.zeros((rows,), dtype=torch.float64, device=DEVICE)
    n_steps = 100
    for step in range(n_steps):
        l_true = torch.randn((rows, n_tail), device=DEVICE) * sigma_l
        eta = torch.randn((rows, n_tail), device=DEVICE) * math.sqrt(true_nu2)
        l_hat = l_true + eta
        u = torch.rand((rows,), device=DEVICE)
        draws, p_sel = v2_ops.systematic_pps_sample(p, m, u, start=0, end=n_tail)
        surr_s = torch.gather(l_hat, 1, draws.long())
        exact_s = torch.gather(l_true, 1, draws.long())
        nu_ht = v2_ops.ht_ema_nu2_estimate(surr_s, exact_s, p_sel, m, n_tail)
        est_accum += nu_ht.to(torch.float64)

    mean_est = (est_accum / n_steps).mean().item()
    rel_err = abs(mean_est - true_nu2) / true_nu2
    print(f"\n[Test 3] true_nu2={true_nu2:.4f}, 100-step HT mean={mean_est:.4f}, rel_err={rel_err*100:.2f}%")
    assert rel_err < 0.05, f"HT nu^2 convergence error too large: {rel_err}"

    # Boundary tests for lambda*
    s2 = torch.tensor([0.0, 1e-9, 1.0, 4.0, 100.0], device=DEVICE)
    # 1. nu^2 = 0 -> lambda* = 1.0 (for non-degenerate sigma^2 > 0)
    lam_zero_nu = v2_ops.compute_tempered_lambda(s2[2:], torch.zeros_like(s2[2:]), lambda_min=0.0)
    assert torch.isfinite(lam_zero_nu).all()
    torch.testing.assert_close(lam_zero_nu, torch.ones_like(lam_zero_nu), atol=1e-5, rtol=1e-5)

    # 2. nu^2 >> sigma^2 -> lambda* -> 0 (or lambda_min), no NaN even at sigma^2 = 0
    lam_huge_nu = v2_ops.compute_tempered_lambda(s2, torch.full_like(s2, 1e6), lambda_min=0.0)
    assert torch.isfinite(lam_huge_nu).all()
    assert (lam_huge_nu == 0.0).all()

    lam_min_floor = v2_ops.compute_tempered_lambda(s2, torch.full_like(s2, 1e6), lambda_min=0.15)
    assert torch.isfinite(lam_min_floor).all()
    torch.testing.assert_close(lam_min_floor, torch.full_like(s2, 0.15))


# ===========================================================================
# Unit Test 4: Systematic PPS Uniqueness & Unbiasedness (Module D.1)
# ===========================================================================

def test_4_systematic_pps_uniqueness_and_unbiasedness():
    """Verify zero duplicates (even with extreme m*p_j >> 1) and 1000-trial MC unbiasedness."""
    torch.manual_seed(777)
    rows, n_tail, m = 4, 512, 32

    # Case A: Extreme sharp distribution where top 5 tokens have m*p_j >> 1!
    p_sharp = torch.full((rows, n_tail), 1e-4, dtype=torch.float32, device=DEVICE)
    p_sharp[:, 0] = 0.45   # m * p_0 = 14.4 >> 1
    p_sharp[:, 1] = 0.25   # m * p_1 = 8.0 >> 1
    p_sharp[:, 2] = 0.12   # m * p_2 = 3.84 >> 1
    p_sharp[:, 3] = 0.06   # m * p_3 = 1.92 > 1
    p_sharp[:, 4] = 0.04   # m * p_4 = 1.28 > 1
    p_sharp = p_sharp / p_sharp.sum(dim=1, keepdim=True)

    # Case B: Smooth distribution where m*p_j < 1 everywhere
    logits_smooth = torch.randn((rows, n_tail), device=DEVICE) * 0.5
    p_smooth = F.softmax(logits_smooth, dim=-1)

    y_vals = torch.randn((rows, n_tail), device=DEVICE) * 3.0 + 1.5
    true_sum = y_vals.sum(dim=1)

    for name, probs in [("sharp_capped", p_sharp), ("smooth_uncapped", p_smooth)]:
        ws = v2_ops.allocate_pps_workspace(rows, n_tail, DEVICE)
        mc_sum = torch.zeros((rows,), dtype=torch.float64, device=DEVICE)
        n_trials = 1000
        for t in range(n_trials):
            u = torch.rand((rows,), device=DEVICE)
            draws, p_sel = v2_ops.systematic_pps_sample(probs, m, u, start=0, end=n_tail, workspace=ws)
            # Check strict uniqueness on first 20 trials + sharp check on every trial
            if t < 20 or name == "sharp_capped":
                for r in range(rows):
                    row_d = draws[r].tolist()
                    assert all(0 <= idx < n_tail for idx in row_d), f"{name}: invalid index in {row_d}"
                    assert len(set(row_d)) == m, f"{name}: DUPLICATE DRAW DETECTED in {row_d}"
                # Also assert post-capped m * p_sel <= 1 + eps
                assert (m * p_sel <= 1.0 + 1e-4).all(), f"{name}: m*p_sel exceeded 1!"
                if name == "sharp_capped":
                    # Top 5 tokens have m*p_j > 1 so they MUST be selected deterministically every trial
                    for r in range(rows):
                        s = set(draws[r].tolist())
                        for must_id in range(5):
                            assert must_id in s, f"Capped certainty token {must_id} missed!"

            y_drawn = torch.gather(y_vals, 1, draws.long())
            ht_est = (y_drawn / (float(m) * p_sel).clamp_min(1e-30)).sum(dim=1)
            mc_sum += ht_est.to(torch.float64)

        mc_mean = (mc_sum / n_trials).float()
        rel_err = ((mc_mean - true_sum).abs() / true_sum.abs().clamp_min(1.0)).max().item()
        print(f"\n[Test 4 - {name}] max rel error over 1000 MC trials: {rel_err*100:.2f}%")
        assert rel_err < 0.03, f"{name}: HT MC bias too high: {rel_err}"

    # Edge case: m_per_row containing 0 and nnz < m
    m_mixed = torch.tensor([0, 8, 32, 32], dtype=torch.int32, device=DEVICE)
    p_sparse = p_smooth.clone()
    p_sparse[3, 10:] = 0.0  # only 10 positive tokens while m = 32
    u = torch.rand((rows,), device=DEVICE)
    draws, p_sel = v2_ops.systematic_pps_sample(p_sparse, m_mixed, u, start=0, end=n_tail, m_max=32)
    assert (draws[0] == -1).all() and (p_sel[0] == 0.0).all()
    assert len(set(draws[1, :8].tolist())) == 8 and (draws[1, 8:] == -1).all()
    assert sorted(draws[3, :10].tolist()) == list(range(10)) and (draws[3, 10:] == -1).all()


# ===========================================================================
# Unit Test 5: Ratio CV Numerator & Denominator Synchrony (Module D.2)
# ===========================================================================

def test_5_ratio_cv_numerator_denominator_synchrony():
    """Verify constant tail value v_j == v_0 preserves direction strictly for ANY gamma."""
    torch.manual_seed(555)
    rows, group, m, dim = 2, 4, 64, 128
    q = torch.randn((rows, group, dim), dtype=DTYPE, device=DEVICE)
    tail_k = torch.randn((rows, m, dim), dtype=DTYPE, device=DEVICE)

    # Constant tail value vector v_0 per row (orthogonal to main output o_main for sharp direction test)
    v0 = F.normalize(torch.randn((rows, 1, dim), dtype=torch.float32, device=DEVICE), dim=-1)
    tail_v = v0.expand(rows, m, dim).to(DTYPE).contiguous()
    v0_bf16 = tail_v[:, 0:1, :].float()  # exact BF16 representation of v0

    # Construct main output orthogonal to v0 so head/tail mixing ratio is cleanly observable
    o_raw = torch.randn((rows, group, dim), dtype=torch.float32, device=DEVICE)
    o_orth = o_raw - (o_raw * v0_bf16).sum(dim=-1, keepdim=True) * v0_bf16
    o_main_init = F.normalize(o_orth, dim=-1).to(DTYPE).contiguous()
    lse_main = torch.full((rows, group), 2.5, dtype=torch.float32, device=DEVICE)
    corr = torch.full((rows, m), -math.log(m), dtype=torch.float32, device=DEVICE)

    # Compute exact unscaled tail LSE (gamma = 1.0)
    exact_tail_logits = (q.float() @ tail_k.float().transpose(1, 2)) / math.sqrt(dim) + corr.unsqueeze(1)
    lse_tail_base = torch.logsumexp(exact_tail_logits, dim=-1)  # [rows, group]

    for gamma_val in (0.5, 0.75, 1.0, 1.5, 2.0):
        out = o_main_init.clone()
        log_gamma = torch.full((rows,), math.log(gamma_val), dtype=torch.float32, device=DEVICE)
        sampled_tail_attention_merge(
            q, tail_k, tail_v, corr, out, lse_main,
            1.0 / math.sqrt(dim), 0.0,
            None, None, -1, log_gamma, None,
        )
        # Expected exact synchronous scaling of BOTH numerator and denominator by gamma:
        #   w_main = exp(lse_main) / (exp(lse_main) + gamma * exp(lse_tail))
        #   w_tail = gamma * exp(lse_tail) / (exp(lse_main) + gamma * exp(lse_tail))
        #   out    = w_main * o_main + w_tail * v0
        mmax = torch.maximum(lse_main, lse_tail_base + math.log(gamma_val))
        a = torch.exp(lse_main - mmax)
        b = torch.exp(lse_tail_base + math.log(gamma_val) - mmax)
        w_main = (a / (a + b)).unsqueeze(-1)
        w_tail = (b / (a + b)).unsqueeze(-1)
        expected = w_main * o_main_init.float() + w_tail * v0_bf16
        torch.testing.assert_close(out.float(), expected, atol=8e-3, rtol=8e-3)

        # Verify tail component extracted by subtracting w_main * o_main points strictly along v0
        extracted_tail = out.float() - w_main * o_main_init.float()
        cos_dir = F.cosine_similarity(extracted_tail, v0_bf16.expand_as(extracted_tail), dim=-1)
        assert (cos_dir > 0.999).all(), f"gamma={gamma_val}: tail direction distorted! cos={cos_dir}"

    # Also verify fused CUDA Ratio CV kernel matches Python reference to < 1e-4
    from cometkv import fused_ratio_cv_log_gamma_into
    rows_cv, tokens_cv, kh_cv, m_cv = 4, 4096, 128, 64
    start_cv, end_cv = 4, 4064
    sc = torch.randn((rows_cv, tokens_cv), dtype=torch.float32, device=DEVICE) * 1.5
    l_max = sc[:, start_cv:end_cv].amax(dim=1)
    heads = torch.topk(sc[:, start_cv:end_cv], kh_cv, dim=1).indices.to(torch.int32) + start_cv
    draws = torch.randint(start_cv, end_cv, (rows_cv, m_cv), dtype=torch.int32, device=DEVICE)
    probs = torch.full((rows_cv, m_cv), 1.0 / (end_cv - start_cv), dtype=torch.float32, device=DEVICE)
    ref_lg = v2_ops.compute_ratio_cv_log_gamma(
        sc, draws, probs, m_cv, heads, kh_cv, start_cv, end_cv, gamma_clip=(0.5, 2.0), l_max=l_max
    )
    z_all = torch.zeros((rows_cv,), dtype=torch.float32, device=DEVICE)
    got_lg = torch.zeros((rows_cv,), dtype=torch.float32, device=DEVICE)
    fused_ratio_cv_log_gamma_into(
        sc, l_max, z_all, draws, probs, None, heads, got_lg, kh_cv, start_cv, end_cv, 0.5, 2.0, True
    )
    torch.testing.assert_close(got_lg, ref_lg, atol=1e-4, rtol=1e-4)


# ===========================================================================
# Unit Test 6a: Fixed Budget Invariant (H_t + m_t == K_t), m_t == 0 Safety,
#               Full v2 Pipeline + CUDA Graph, and Elastic Watermark Switch
# ===========================================================================

def _build_v2_cache(prompt=1024, generation=160, layers=4, kv_heads=4, num_heads=16,
                    opt_config: CometKVOptConfig | None = None, budget=0.1, **extra):
    cfg = opt_config if opt_config is not None else CometKVOptConfig()
    cache = cometkv_cache(
        valid_start=np.zeros(1, dtype=np.int32),
        layer_num=layers,
        batch_size=1,
        max_length=prompt + generation,
        num_key_value_heads=kv_heads,
        num_heads=num_heads,
        head_dim=128,
        dtype=DTYPE,
        layer_mapping={str(l): DEVICE for l in range(layers)},
        max_new_length=generation,
        static_pattern_start=4,
        static_pattern_end=32,
        retrieval_budget=budget,
        sig_bits=128,
        sig_topk=0,
        sig_chunk_size=16384,
        sig_seed=1234,
        sig_mode="random_orth",
        sig_token_cache_size=256,
        prefill_bsz=1,
        num_gpus=1,
        model_size=8,
        sig_min_retrieval_topk=16,
        opt_config=cfg,
        **extra,
    )
    torch.manual_seed(999)
    for l in range(layers):
        q = torch.randn((1, prompt, num_heads, 128), dtype=DTYPE, device=DEVICE)
        k = torch.randn((1, prompt, kv_heads, 128), dtype=DTYPE, device=DEVICE)
        v = torch.randn((1, prompt, kv_heads, 128), dtype=DTYPE, device=DEVICE)
        cache.prefill_update_kv_cache(q, k, v, l, 0)
    cache.prepare_cache()
    torch.cuda.synchronize()
    return cache


def test_6a_fixed_budget_invariant_and_m_zero_safety():
    """Assert H_t + m_t == K_t across all layers/heads including m_t == 0 skip path & CUDA Graph."""
    # 1. Full v2 pipeline with adaptive split (both m > 0 and forced m == 0 cases)
    opt = CometKVOptConfig(
        use_soa_128bit_rabitq=True,
        use_metric_warping=False,
        use_tc_bf16_scorer=True,
        gqa_scoring_mode="per_head_max",
        use_epilogue_prefilter=True,
        proposal_mode="tempered",
        nu_estimator="ht_ema",
        sampler_mode="systematic_pps",
        use_ratio_cv=True,
        adaptive_split=True,
        split_candidates=(0, 32, 64, 128, 256),
    )
    cache = _build_v2_cache(prompt=2048, generation=32, layers=4, kv_heads=4, num_heads=16,
                            opt_config=opt, budget=0.1)
    # K_t = int(0.1 * 2048) = 204
    expected_kt = cache.active_sparse_len_host
    assert expected_kt == 204

    for step in range(4):
        for l in range(4):
            q = torch.randn((1, 1, 16, 128), dtype=DTYPE, device=DEVICE)
            k = torch.randn((1, 1, 4, 128), dtype=DTYPE, device=DEVICE)
            v = torch.randn((1, 1, 4, 128), dtype=DTYPE, device=DEVICE)
            cache.decode_update_kv_cache(k, v, l)
            out = cache.sparse_attention(q, l)
            assert torch.isfinite(out).all(), f"NaN/Inf at step={step} layer={l}"
            h_lens = cache.last_split_head_lens[l]
            m_lens = cache.last_split_tail_lens[l]
            kt = cache.last_split_total_k[l]
            assert kt == expected_kt
            assert (h_lens + m_lens == kt).all(), (
                f"Budget invariant violated at layer={l}: H={h_lens.tolist()}, m={m_lens.tolist()}, K={kt}"
            )

    # 2. Explicitly verify m_t == 0 path does not crash and preserves exact H_t == K_t
    opt_zero = CometKVOptConfig(**{**opt.to_dict(), "split_candidates": (0,)})
    cache_z = _build_v2_cache(prompt=1024, generation=16, layers=2, kv_heads=2, num_heads=8,
                              opt_config=opt_zero, budget=0.1)
    for l in range(2):
        q = torch.randn((1, 1, 8, 128), dtype=DTYPE, device=DEVICE)
        k = torch.randn((1, 1, 2, 128), dtype=DTYPE, device=DEVICE)
        v = torch.randn((1, 1, 2, 128), dtype=DTYPE, device=DEVICE)
        cache_z.decode_update_kv_cache(k, v, l)
        out = cache_z.sparse_attention(q, l)
        assert torch.isfinite(out).all()
        assert (cache_z.last_split_tail_lens[l] == 0).all()
        assert (cache_z.last_split_head_lens[l] == cache_z.last_split_total_k[l]).all()

    # 3. Verify CUDA Graph capture + replay with full v2 config
    cache_cg = _build_v2_cache(prompt=2048, generation=32, layers=2, kv_heads=4, num_heads=16,
                               opt_config=opt, budget=0.1)
    cache_cg.use_cuda_graph = True
    for l in range(2):
        cache_cg._ensure_cg_concat_buffers(l)
        if cache_cg.active_sample_len_host > 0:
            cache_cg._sample_state_for(l, DEVICE)
    qs = [torch.randn((1, 1, 16, 128), dtype=DTYPE, device=DEVICE) for _ in range(2)]
    ks = [torch.randn((1, 1, 4, 128), dtype=DTYPE, device=DEVICE) for _ in range(2)]
    vs = [torch.randn((1, 1, 4, 128), dtype=DTYPE, device=DEVICE) for _ in range(2)]
    cache_cg.cg_set_step_inputs()
    warm = torch.cuda.Stream()
    warm.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(warm):
        for _ in range(3):
            for l in range(2):
                cache_cg.decode_update_kv_cache(ks[l], vs[l], l)
                cache_cg.sparse_attention(qs[l], l)
    torch.cuda.current_stream().wait_stream(warm)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for l in range(2):
            cache_cg.decode_update_kv_cache(ks[l], vs[l], l)
            out_cg = cache_cg.sparse_attention(qs[l], l)
    for _ in range(3):
        cache_cg.cg_set_step_inputs()
        for l in range(2):
            qs[l].normal_()
        g.replay()
        cache_cg.cg_advance_host_step()
        assert torch.isfinite(out_cg).all()


def test_6b_module_f_elastic_offload_watermark_transition():
    """Verify Module F: below watermark runs dense GPU FlashAttention, crossing watermark spills once."""
    prompt, gen, layers, kv_heads, num_heads, dim = 256, 32, 2, 2, 8, 128
    # bytes per token = 2 layers * 2 kv_heads * 2 (K+V) * 128 * 2B = 2048 B/token
    # Prompt 256 tokens = 524,288 B. Set watermark at 260 tokens = 532,480 B!
    watermark = 260 * (layers * kv_heads * 2 * dim * 2)
    opt = CometKVOptConfig(
        elastic_offload=True,
        gpu_kv_watermark_bytes=watermark,
    )
    cache = _build_v2_cache(prompt=prompt, generation=gen, layers=layers, kv_heads=kv_heads,
                            num_heads=num_heads, opt_config=opt, budget=0.1)
    assert cache._elastic_dense_mode is True
    assert cache.cpu_kv_cache is None
    assert cache.soa_sign_bits is None

    # Steps 0..3 stay <= 260 tokens -> remain in dense GPU FlashAttention mode
    for step in range(4):
        for l in range(layers):
            q = torch.randn((1, 1, num_heads, dim), dtype=DTYPE, device=DEVICE)
            k = torch.randn((1, 1, kv_heads, dim), dtype=DTYPE, device=DEVICE)
            v = torch.randn((1, 1, kv_heads, dim), dtype=DTYPE, device=DEVICE)
            cache.decode_update_kv_cache(k, v, l)
            out = cache.sparse_attention(q, l)
            assert torch.isfinite(out).all()
    assert cache._elastic_dense_mode is True

    # Step 4 (token 261) crosses watermark -> triggers one-time spill & switches to CometKV offload!
    for l in range(layers):
        q = torch.randn((1, 1, num_heads, dim), dtype=DTYPE, device=DEVICE)
        k = torch.randn((1, 1, kv_heads, dim), dtype=DTYPE, device=DEVICE)
        v = torch.randn((1, 1, kv_heads, dim), dtype=DTYPE, device=DEVICE)
        cache.decode_update_kv_cache(k, v, l)
        out = cache.sparse_attention(q, l)
        assert torch.isfinite(out).all()
    assert cache._elastic_dense_mode is False
    assert cache._elastic_spilled is True
    assert cache.cpu_kv_cache is not None
    assert cache.soa_sign_bits is not None
    assert cache._elastic_gpu_k is None  # dense GPU pool freed!


def test_7_fused_v2_kernels_exact_equivalence():
    """Verify fused CUDA HT-EMA (with q_mu0 shift), Module E split+trim, and per-row prefilter Top-K."""
    from cometkv import (
        choose_adaptive_split_and_trim_into,
        compute_z_all_into,
        exact_topk_prefilter_into,
        ht_ema_nu2_update_into,
    )

    torch.manual_seed(777)
    rows, G, tokens, m = 4, 4, 4096, 64
    start, end = 4, 4064

    # 1. Fused HT-EMA with q_mu0 shift compensation (both G-head and group_mean surr_G=1)
    surr_g = torch.randn((rows, G, tokens), device=DEVICE) * 2.0
    q_mu0 = torch.randn((rows, G), device=DEVICE) * 10.0  # large constant key-mean shift!
    draws = torch.randint(start, end, (rows, m), dtype=torch.int32, device=DEVICE)
    probs = torch.full((rows, m), 1.0 / (end - start), dtype=torch.float32, device=DEVICE)
    noise = torch.randn((rows, G, m), device=DEVICE) * 1.2
    gathered_surr = torch.gather(surr_g, 2, draws.long().unsqueeze(1).expand(rows, G, m))
    exact_tail = gathered_surr + noise + q_mu0.unsqueeze(2)  # exact uncentered = surr + noise + q_mu0
    exact_tail[:, :, :8] = float("-inf")  # simulate 8 head-masked slots!
    sigma2 = torch.full((rows,), 6.0, device=DEVICE)
    prev_nu2 = torch.full((rows,), 1.5, device=DEVICE)

    ref_nu2 = v2_ops.ht_ema_nu2_update(
        prev_nu2=prev_nu2.clone(),
        surr_tail_logits=gathered_surr,
        exact_tail_logits=exact_tail - q_mu0.unsqueeze(2),
        tail_probs=probs,
        m_per_row=m,
        tail_pool_size=end - start - 128,
        sigma2=sigma2,
        alpha=0.1,
        valid_mask=torch.isfinite(exact_tail[:, 0, :]),
    )
    got_nu2 = prev_nu2.clone()
    ht_ema_nu2_update_into(
        got_nu2, surr_g, exact_tail, q_mu0, draws, probs, None, None, sigma2,
        start, end, float(end - start - 128), 0.1,
    )
    torch.testing.assert_close(got_nu2, ref_nu2, atol=1e-4, rtol=1e-4)

    # 2. Fused Module E tempered split + trim vs Python choose_adaptive_split
    k = 256
    scores = torch.randn((rows, tokens), device=DEVICE) * 1.5
    # Row 0: ultra-sharp head (should trigger M_T(0) <= sharp_tau => m* = 0!)
    scores[0, 100:120] += 18.0
    # Row 1: flat diffuse head (should pick larger m* > 0!)
    scores[1] *= 0.25
    l_max = scores[:, start:end].amax(dim=1)
    lam = torch.tensor([0.85, 0.70, 0.75, 0.60], device=DEVICE)
    nu2 = torch.tensor([1.0, 2.5, 1.8, 2.0], device=DEVICE)
    z_all_t = torch.zeros((rows,), device=DEVICE)
    compute_z_all_into(scores, l_max, z_all_t, start, end, lam)

    sel_init = torch.topk(scores[:, start:end], k, dim=1).indices.to(torch.int32) + start
    sel_init = sel_init.sort(dim=1).values.contiguous()
    top_sc_desc = torch.gather(scores, 1, sel_init.long()).sort(dim=1, descending=True).values
    ref_h, ref_m = v2_ops.choose_adaptive_split(
        top_sc_desc, z_all_t, l_max, lam, nu2, k,
        split_candidates=(0, 32, 64, 128), kappa=1.0, sharp_tau=0.25, risk_tol=0.015, tempered_mass=True,
    )
    assert int(ref_m[0].item()) == 0, f"Sharp head should select m*=0, got {ref_m[0].item()}"
    assert int(ref_m[1].item()) > 0, f"Diffuse head should select m*>0, got {ref_m[1].item()}"

    cands_t = torch.tensor([0, 32, 64, 128], dtype=torch.int32, device=DEVICE)
    got_h = torch.zeros((rows,), dtype=torch.int32, device=DEVICE)
    got_m = torch.zeros((rows,), dtype=torch.int32, device=DEVICE)
    sel_cuda = sel_init.clone()
    choose_adaptive_split_and_trim_into(
        scores, sel_cuda, z_all_t, l_max, lam, nu2, cands_t, got_h, got_m, k, 1.0, 0.25, 0.015
    )
    assert torch.equal(got_h, ref_h) and torch.equal(got_m, ref_m), f"Split mismatch: got {got_m} vs ref {ref_m}"
    assert bool((got_h + got_m == k).all().item())
    for r in range(rows):
        hr = int(got_h[r].item())
        kept = sel_cuda[r, :hr]
        assert (kept >= start).all() and (kept < end).all()
        assert bool((kept[1:] > kept[:-1]).all().item()), "Kept tokens not strictly ascending!"
        if hr < k:
            assert (sel_cuda[r, hr:] == -1).all()

    # 3. Per-row exact_topk_prefilter_into(..., k_per_row) matches exact torch.topk per row
    out_idx = torch.full((rows, k), -1, dtype=torch.int32, device=DEVICE)
    hist = torch.empty((rows, (tokens + 1023) // 1024, 288), dtype=torch.int32, device=DEVICE)
    cands_ws = torch.empty_like(scores, dtype=torch.int32)
    state_ws = torch.empty((rows, 7), dtype=torch.int32, device=DEVICE)
    pf_ids = torch.empty((rows, 1024), dtype=torch.int32, device=DEVICE)
    pf_cnt = torch.zeros((rows,), dtype=torch.int32, device=DEVICE)  # forces exact full-range fallback path
    exact_topk_prefilter_into(
        scores, out_idx, hist, cands_ws, state_ws, pf_ids, pf_cnt, None, None,
        k, start, end, 0.5, got_h,
    )
    for r in range(rows):
        hr = int(got_h[r].item())
        exp = (torch.topk(scores[r, start:end], hr).indices + start).sort().values.to(torch.int32)
        assert torch.equal(out_idx[r, :hr], exp), f"Row {r} per-row TopK mismatch!"
        if hr < k:
            assert (out_idx[r, hr:] == -1).all()


def test_8_locked_defaults_ht_ols_and_cross_head_realloc():
    """Verify locked clean v2 defaults, CUDA HT-OLS (l_0 & J-layer window) equivalence, and same-mean cross-head realloc."""
    from cometkv import ht_ols_accumulate_into

    # 1. Locked clean defaults in CometKVOptConfig
    dflt = CometKVOptConfig()
    assert dflt.use_soa_128bit_rabitq is True
    assert dflt.use_metric_warping is False
    assert dflt.use_tc_bf16_scorer is True
    assert dflt.gqa_scoring_mode == "group_mean"
    assert dflt.use_epilogue_prefilter is True
    assert dflt.proposal_mode == "ht_ols"
    assert dflt.ols_window_agg is True
    assert dflt.ols_exact_denom is True
    assert dflt.sampler_mode == "systematic_pps"
    assert dflt.use_ratio_cv is False
    assert dflt.adaptive_split is False
    assert dflt.cross_head_realloc is False
    assert dflt.strict_capped_quarter_tail is True

    # Verify default strict m = min(256, K_t // 4) & H + m == K_t in cometkv_cache
    c_def = _build_v2_cache(prompt=2048, generation=16, layers=4, kv_heads=4, num_heads=16,
                            opt_config=dflt, budget=0.1, sample_size=None)
    # K_t = int(0.1 * 2048) = 204 => m = min(256, 204 // 4) = 51, H = 153
    assert c_def.active_sample_len_host == 51
    assert c_def.active_sparse_len_host == 153
    assert c_def.active_sparse_len_host + c_def.active_sample_len_host == 204

    # 2. Exact numerical equivalence of CUDA ht_ols_accumulate_into across J=4 window layers vs FP64 PyTorch ref!
    torch.manual_seed(2026)
    rows, G, tokens, m = 4, 4, 4096, 64
    start, end = 4, 4064
    surr = torch.randn((rows, tokens), device=DEVICE) * 2.5
    draws = torch.randint(start, end, (rows, m), dtype=torch.int32, device=DEVICE)
    # Non-uniform PPS inclusion probabilities to test true HT weighting!
    raw_p = torch.rand((rows, m), device=DEVICE) * 0.9 + 0.1
    probs = (raw_p / raw_p.sum(dim=1, keepdim=True) * 0.05).contiguous()
    surr_tail_ref = torch.gather(surr, 1, draws.long())

    # Simulate 4 layers with decaying cross-layer slopes (0.9, 0.6, 0.3, 0.1) + arbitrary per-head shifts!
    exact_list = []
    slopes = [0.9, 0.6, 0.3, 0.1]
    for sl in slopes:
        shift = torch.randn((rows, G, 1), device=DEVICE) * 15.0  # huge shift must cancel identically!
        ex = sl * surr_tail_ref.unsqueeze(1) + shift + torch.randn((rows, G, m), device=DEVICE) * 0.8
        ex[:, :, :5] = float("-inf")  # head-masked slots!
        exact_list.append(ex.contiguous())

    ref_cov, ref_var, ref_lam = v2_ops.ht_ols_slope_reference(surr_tail_ref, exact_list, probs, m, lambda_min=0.0)

    win_surr_tail = torch.full((rows, m), float("-inf"), device=DEVICE)
    win_cov_acc = torch.zeros((rows,), device=DEVICE)
    win_var_acc = torch.zeros((rows,), device=DEVICE)
    win_cnt_buf = torch.zeros((rows,), dtype=torch.int32, device=DEVICE)
    ols_cov_ema = torch.zeros((rows,), device=DEVICE)
    ols_var_ema = torch.zeros((rows,), device=DEVICE)
    ols_lam = torch.ones((rows,), device=DEVICE)

    for j, ex in enumerate(exact_list):
        ht_ols_accumulate_into(
            surr if j == 0 else None,
            win_surr_tail, ex, draws, probs, None,
            win_cov_acc, win_var_acc, win_cnt_buf,
            ols_cov_ema, ols_var_ema, ols_lam,
            start, end, j == 0, j == len(exact_list) - 1, 0.2, 0.0,
        )
    torch.testing.assert_close(ols_cov_ema, ref_cov, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(ols_var_ema, ref_var, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(ols_lam, ref_lam, atol=1e-4, rtol=1e-4)
    # Mean slope across [0.9, 0.6, 0.3, 0.1] is ~0.475!
    assert (ols_lam > 0.25).all() and (ols_lam < 0.70).all(), f"Unexpected OLS window slope: {ols_lam.tolist()}"

    # 2b. Task 0B: Exact tail-pool variance denominator Var_{T_{l0}}(l_hat^{(l0)}) bit-accuracy check!
    kh_ex = 128
    cand = surr[:, start:end]
    head_rel = torch.topk(cand, kh_ex, dim=-1).indices
    head_idx_ex = (head_rel + start).to(torch.int32).contiguous()
    pool_stats_ex = torch.stack([
        cand.mean(dim=1),
        cand.var(dim=1, unbiased=False),
        cand.amax(dim=1),
        torch.full((rows,), float(end - start), device=DEVICE),
    ], dim=-1).contiguous()
    tail_mask_ref = torch.ones((rows, end - start), dtype=torch.bool, device=DEVICE)
    tail_mask_ref.scatter_(1, head_rel, False)
    exact_var_ref = torch.tensor(
        [cand[r][tail_mask_ref[r]].double().var(unbiased=False).item() for r in range(rows)],
        dtype=torch.float32, device=DEVICE,
    )
    ref_cov_ex, ref_var_ex, ref_lam_ex = v2_ops.ht_ols_slope_reference(
        surr_tail_ref, exact_list, probs, m, lambda_min=0.0, exact_tail_var=exact_var_ref
    )
    ols_cov_ex = torch.zeros((rows,), device=DEVICE)
    ols_var_ex = torch.zeros((rows,), device=DEVICE)
    ols_lam_ex = torch.ones((rows,), device=DEVICE)
    for j, ex in enumerate(exact_list):
        ht_ols_accumulate_into(
            surr if j == 0 else None,
            win_surr_tail, ex, draws, probs, None,
            win_cov_acc, win_var_acc, win_cnt_buf,
            ols_cov_ex, ols_var_ex, ols_lam_ex,
            start, end, j == 0, j == len(exact_list) - 1, 0.2, 0.0,
            pool_stats_ex if j == 0 else None,
            head_idx_ex if j == 0 else None,
            kh_ex if j == 0 else 0,
            True,
        )
    torch.testing.assert_close(ols_cov_ex, ref_cov_ex, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(ols_var_ex, exact_var_ref, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(ols_lam_ex, ref_lam_ex, atol=1e-4, rtol=1e-4)

    # 3. End-to-end ht_ols (window_agg=True) + CUDA Graph replay safety!
    opt_ols = CometKVOptConfig(
        proposal_mode="ht_ols", ols_window_agg=True, ols_ema_alpha=0.2, sample_stride_override=4,
    )
    c_ols = _build_v2_cache(prompt=2048, generation=16, layers=4, kv_heads=4, num_heads=16,
                            opt_config=opt_ols, budget=0.1, sample_size=None)
    for step in range(3):
        for l in range(4):
            q = torch.randn((1, 1, 16, 128), dtype=DTYPE, device=DEVICE)
            k = torch.randn((1, 1, 4, 128), dtype=DTYPE, device=DEVICE)
            v = torch.randn((1, 1, 4, 128), dtype=DTYPE, device=DEVICE)
            c_ols.decode_update_kv_cache(k, v, l)
            out = c_ols.sparse_attention(q, l)
            assert torch.isfinite(out).all()
    assert (c_ols.ols_var_ema[0] > 0.0).all()
    assert ((c_ols.ols_lambda_state[0] >= 0.0) & (c_ols.ols_lambda_state[0] <= 1.0)).all()

    # 4. Same-mean cross-head reallocation preserves exact sum_h m_h == kv_head * m_bar & H_h + m_h == K_t
    mt_test = torch.tensor([0.01, 0.02, 0.05, 0.10, 0.25, 0.35, 0.45, 0.60], device=DEVICE)
    h_r, m_r = v2_ops.compute_cross_head_realloc_split(mt_test, batch_size=1, kv_head=8, total_budget_k=960, m_bar=240, m_cap=480, gamma=0.75)
    assert int(m_r.sum().item()) == 8 * 240
    assert bool((h_r + m_r == 960).all().item())
    assert int(m_r[0].item()) < int(m_r[-1].item())

    opt_realloc = CometKVOptConfig(proposal_mode="ht_ols", ols_window_agg=True, cross_head_realloc=True)
    c_re = _build_v2_cache(prompt=2048, generation=16, layers=4, kv_heads=4, num_heads=16,
                           opt_config=opt_realloc, budget=0.1, sample_size=None)
    for step in range(3):
        for l in range(4):
            q = torch.randn((1, 1, 16, 128), dtype=DTYPE, device=DEVICE)
            k = torch.randn((1, 1, 4, 128), dtype=DTYPE, device=DEVICE)
            v = torch.randn((1, 1, 4, 128), dtype=DTYPE, device=DEVICE)
            c_re.decode_update_kv_cache(k, v, l)
            out = c_re.sparse_attention(q, l)
            assert torch.isfinite(out).all()
            assert int(c_re.last_split_tail_lens[l].sum().item()) == 4 * 51
            assert bool((c_re.last_split_head_lens[l] + c_re.last_split_tail_lens[l] == 204).all().item())
