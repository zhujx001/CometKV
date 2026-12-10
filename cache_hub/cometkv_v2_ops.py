"""Algorithmic primitives for CometKV v2 Modules A, C, D, and E.

Kept cleanly modular so each component can be unit-tested independently and
invoked from cometkv_cache with CUDA-graph-safe preallocated buffers.
"""

from __future__ import annotations

import math
from typing import Sequence

import torch


# ---------------------------------------------------------------------------
# Module A (#5, #9): 128-bit SoA RaBitQ encoding + longitudinal r_tilde + b_i
# ---------------------------------------------------------------------------

def pack_sign_bits_u32(proj: torch.Tensor) -> torch.Tensor:
    """Pack sign bits of projected vectors into uint32 words with IEEE-754 sign convention.

    Convention (Module A.1):
        bit_u = 1[(P k'_i)_u < 0] in {0, 1}
        0 -> +1.0 (BF16 0x3F80), 1 -> -1.0 (BF16 0xBF80)

    Args:
        proj: [..., K_DIM] float tensor where K_DIM is divisible by 32.
    Returns:
        uint32[..., K_DIM // 32] contiguous tensor.
    """
    k_dim = proj.size(-1)
    if k_dim % 32 != 0:
        raise ValueError(f"K_DIM must be a multiple of 32, got {k_dim}")
    # Negative -> 1, nonnegative -> 0
    neg_bits = (proj < 0).to(torch.int32)
    words = neg_bits.view(*proj.shape[:-1], k_dim // 32, 32)
    shifts = torch.arange(32, dtype=torch.int32, device=proj.device)
    # Bit 31 in int32 bitwise_left_shift sets the sign bit; bitwise_or across 32 bits
    # or sum in int64 then cast/view to uint32 avoids signed overflow issues.
    shifts_i64 = shifts.to(torch.int64)
    packed_i64 = (words.to(torch.int64) << shifts_i64).sum(dim=-1)
    return packed_i64.to(torch.uint32).contiguous()


def unpack_sign_bits_u32_to_float(sign_bits: torch.Tensor) -> torch.Tensor:
    """Reference FP32 unpacker for sign_bits uint32[..., K_DIM // 32] -> float32[..., K_DIM] in {-1, +1}."""
    raw_i64 = sign_bits.to(torch.int64)
    shifts = torch.arange(32, dtype=torch.int64, device=sign_bits.device)
    bits = (raw_i64.unsqueeze(-1) >> shifts) & 1
    # bit == 0 -> +1.0, bit == 1 -> -1.0
    vals = 1.0 - 2.0 * bits.to(torch.float32)
    return vals.reshape(*sign_bits.shape[:-1], sign_bits.size(-1) * 32)


def encode_soa_128bit_rabitq(
    centered_keys: torch.Tensor,      # [rows, T, K_DIM] fp32 (k_i - mu_e)
    proj_t: torch.Tensor,             # [K_DIM, K_DIM] fp32 (P^T)
    mu_q_tilde: torch.Tensor | None = None,   # [rows, K_DIM] fp32 (shared per-KV-head mean query)
    metric_diag: torch.Tensor | None = None,  # [rows, K_DIM] fp32 (optional d* for #9)
    norm_margin: float = 0.0,
    chunk_size: int = 16384,
) -> dict[str, torch.Tensor]:
    """Encode centered keys into SoA 128-bit sign_bits + 2-byte meta (r_tilde, b_i) + block stats.

    Longitudinal calibration (Module A.2):
        k_w = d * k'_i   (or k'_i if metric_diag is None)
        u_i = P k_w
        r_tilde_i = ||k_w||_2^2 / (||u_i||_1 + 1e-8)
    Query centering compensation (invariant under metric warping):
        b_i = <mu_q_tilde, k'_i>
    """
    rows, seq_len, k_dim = centered_keys.shape
    device = centered_keys.device
    n_words = k_dim // 32

    sign_bits = torch.empty((rows, seq_len, n_words), dtype=torch.uint32, device=device)
    r_tilde = torch.empty((rows, seq_len), dtype=torch.float32, device=device)
    b_vals = torch.zeros((rows, seq_len), dtype=torch.float32, device=device)
    res_norm_sq_sum = torch.zeros((rows,), dtype=torch.float64, device=device)

    for cs in range(0, seq_len, chunk_size):
        ce = min(seq_len, cs + chunk_size)
        kc = centered_keys[:, cs:ce, :].float()
        res_norm_sq_sum += kc.pow(2).sum(dim=-1).to(torch.float64).sum(dim=1)
        if mu_q_tilde is not None:
            b_vals[:, cs:ce] = torch.einsum("rtd,rd->rt", kc, mu_q_tilde)
        kw = kc * metric_diag.unsqueeze(1) if metric_diag is not None else kc
        u = torch.matmul(kw, proj_t)  # [rows, chunk, K_DIM]
        sign_bits[:, cs:ce, :] = pack_sign_bits_u32(u)
        kw_norm_sq = kw.pow(2).sum(dim=-1)
        u_l1 = u.abs().sum(dim=-1)
        r_tilde[:, cs:ce] = kw_norm_sq / (u_l1 + 1e-8)

    mean_res_norm_sq = (res_norm_sq_sum / max(seq_len, 1)).to(torch.float32)

    # Log-quantize r_tilde -> uint8 (meta[..., 0])
    log_r = r_tilde.clamp_min(1e-8).log()
    r_lo = log_r.min(dim=1).values
    r_hi = log_r.max(dim=1).values
    if norm_margin > 0.0:
        span = (r_hi - r_lo).clamp_min(1e-6)
        r_lo = r_lo - norm_margin * span
        r_hi = r_hi + norm_margin * span
    r_step = ((r_hi - r_lo) / 255.0).clamp_min(1e-8)
    r_code = torch.round((log_r - r_lo.unsqueeze(1)) / r_step.unsqueeze(1)).clamp(0, 255).to(torch.uint8)

    # Linear-quantize b_i -> uint8 (meta[..., 1])
    b_lo = b_vals.min(dim=1).values
    b_hi = b_vals.max(dim=1).values
    b_step = ((b_hi - b_lo) / 255.0).clamp_min(1e-8)
    b_code = torch.round((b_vals - b_lo.unsqueeze(1)) / b_step.unsqueeze(1)).clamp(0, 255).to(torch.uint8)

    meta = torch.stack((r_code, b_code), dim=-1).contiguous()  # [rows, seq_len, 2] uint8
    return {
        "sign_bits": sign_bits,
        "meta": meta,
        "r_lo": r_lo,
        "r_step": r_step,
        "b_lo": b_lo,
        "b_step": b_step,
        "mean_res_norm_sq": mean_res_norm_sq,
    }


# ---------------------------------------------------------------------------
# Module C (#1, #2): Analytical & HT-EMA nu^2 estimator + closed-form lambda*
# ---------------------------------------------------------------------------

def analytical_nu2_init(
    delta_q_norm_sq: torch.Tensor,   # [rows] or [rows, group] fp32
    mean_res_norm_sq: torch.Tensor,  # [rows] fp32
    head_dim: int,
) -> torch.Tensor:
    """Analytical initialization for surrogate logit noise variance nu_0^2.

    nu_0^2 = ((pi/2 - 1) / (d_h * d_h)) * ||delta_q||_2^2 * mean(||k'||_2^2)
    """
    coeff = (math.pi * 0.5 - 1.0) / float(head_dim * head_dim)
    if delta_q_norm_sq.dim() == 2 and mean_res_norm_sq.dim() == 1:
        return coeff * delta_q_norm_sq.float() * mean_res_norm_sq.float().unsqueeze(1)
    return coeff * delta_q_norm_sq.float() * mean_res_norm_sq.float()


def compute_tempered_lambda(
    sigma2: torch.Tensor,       # [...] fp32 full-pool surrogate logit variance
    nu2: torch.Tensor,          # [...] fp32 estimated noise variance
    lambda_min: float = 0.0,
) -> torch.Tensor:
    """Closed-form optimal tempering coefficient lambda* (Module C.2).

    lambda* = clip(max(0, sigma^2 - nu^2) / (sigma^2 + 1e-6), lambda_min, 1.0)
    """
    s2 = sigma2.float().clamp_min(0.0)
    n2 = nu2.float().clamp_min(0.0)
    lam = (s2 - n2).clamp_min(0.0) / (s2 + 1e-6)
    return lam.clamp(min=float(lambda_min), max=1.0)


def ht_ema_nu2_estimate(
    surr_tail_logits: torch.Tensor,   # [rows, m] or [rows, group, m] fp32
    exact_tail_logits: torch.Tensor,  # [rows, m] or [rows, group, m] fp32
    tail_probs: torch.Tensor,         # [rows, m] fp32 (p_{j_r})
    m_per_row: torch.Tensor | int,    # [rows] int32 or scalar int
    tail_pool_size: torch.Tensor | int,  # [rows] int32/fp32 or scalar int (|T_t|)
    valid_mask: torch.Tensor | None = None,  # [rows, m] bool (excludes head & padding)
) -> torch.Tensor:
    """Single-step Horvitz-Thompson unbiased surrogate noise variance estimate nu_HT^2.

    Uses ONLY sampled tail tokens (never head tokens) to avoid selection bias:
        nu_HT^2 = (1 / |T_t|) * sum_{r=1}^m [ avg_g((l_hat_{g, j_r} - l_{g, j_r})^2) / (m * p_{j_r}) ]
    """
    if surr_tail_logits.dim() == 3:
        sq_err = (surr_tail_logits.float() - exact_tail_logits.float()).pow(2).mean(dim=1)  # [rows, m]
    else:
        sq_err = (surr_tail_logits.float() - exact_tail_logits.float()).pow(2)  # [rows, m]

    p = tail_probs.float()
    if valid_mask is None:
        valid = torch.isfinite(sq_err) & (p > 0.0)
    else:
        valid = valid_mask & torch.isfinite(sq_err) & (p > 0.0)

    if isinstance(m_per_row, int):
        m_f = torch.full((sq_err.size(0), 1), float(max(m_per_row, 1)), dtype=torch.float32, device=sq_err.device)
        m_pos = m_per_row > 0
    else:
        m_f = m_per_row.float().clamp_min(1.0).unsqueeze(1)
        m_pos = (m_per_row > 0)

    if isinstance(tail_pool_size, int):
        t_f = torch.full((sq_err.size(0),), float(max(tail_pool_size, 1)), dtype=torch.float32, device=sq_err.device)
    else:
        t_f = tail_pool_size.float().clamp_min(1.0)

    denom = (m_f * p).clamp_min(1e-30)
    contrib = torch.where(valid, sq_err / denom, torch.zeros_like(sq_err))
    nu_ht = contrib.sum(dim=1) / t_f
    if torch.is_tensor(m_pos):
        nu_ht = torch.where(m_pos, nu_ht, torch.zeros_like(nu_ht))
    elif not m_pos:
        nu_ht = torch.zeros_like(nu_ht)
    return nu_ht


def ht_ema_nu2_update(
    prev_nu2: torch.Tensor,           # [rows] fp32 (updated out-of-place or returned)
    surr_tail_logits: torch.Tensor,   # [rows, m] or [rows, group, m] fp32
    exact_tail_logits: torch.Tensor,  # [rows, m] or [rows, group, m] fp32
    tail_probs: torch.Tensor,         # [rows, m] fp32
    m_per_row: torch.Tensor | int,
    tail_pool_size: torch.Tensor | int,
    sigma2: torch.Tensor,             # [rows] fp32
    alpha: float = 0.1,
    valid_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Unbiased HT-EMA update with [0, 10 * sigma^2] stability clip."""
    nu_ht = ht_ema_nu2_estimate(
        surr_tail_logits, exact_tail_logits, tail_probs, m_per_row, tail_pool_size, valid_mask=valid_mask
    )
    upper = (10.0 * sigma2.float().clamp_min(1e-6))
    nu_ht_clipped = torch.minimum(nu_ht.clamp_min(0.0), upper)
    has_samples = (m_per_row > 0) if torch.is_tensor(m_per_row) else (m_per_row > 0)
    updated = (1.0 - float(alpha)) * prev_nu2.float() + float(alpha) * nu_ht_clipped
    if torch.is_tensor(has_samples):
        return torch.where(has_samples, updated, prev_nu2.float())
    return updated if has_samples else prev_nu2.float()


# ---------------------------------------------------------------------------
# Module D (#3): Systematic PPS wrapper + Synchronous-scaling Ratio CV
# ---------------------------------------------------------------------------

def allocate_pps_workspace(
    rows: int,
    max_tokens: int,
    device: torch.device | str,
    max_group: int = 8,
) -> dict[str, torch.Tensor]:
    n_chunks = max(1, (max_tokens + 63) // 64)
    n_prop_blks = max(1, (max_tokens + 1023) // 1024)
    return {
        "chunk_sums": torch.empty((rows, n_chunks), dtype=torch.float64, device=device),
        "chunk_maxs": torch.empty((rows, n_chunks), dtype=torch.float32, device=device),
        "chunk_nnz": torch.empty((rows, n_chunks), dtype=torch.int32, device=device),
        "chunk_cdf": torch.empty((rows, n_chunks), dtype=torch.float64, device=device),
        "state_alpha": torch.empty((rows,), dtype=torch.float64, device=device),
        "state_norm": torch.empty((rows,), dtype=torch.float64, device=device),
        "state_flags": torch.empty((rows,), dtype=torch.int32, device=device),
        "state_prev_capped": torch.empty((rows,), dtype=torch.int32, device=device),
        "row_capped_cnt": torch.empty((rows,), dtype=torch.int32, device=device),
        "row_uncapped_sum": torch.empty((rows,), dtype=torch.float64, device=device),
        "head_flags": torch.zeros((rows, max_tokens), dtype=torch.uint8, device=device),
        "prop_blk_max": torch.empty((rows, max_group, n_prop_blks), dtype=torch.float32, device=device),
        "prop_blk_z": torch.empty((rows, max_group, n_prop_blks), dtype=torch.float32, device=device),
        "prop_head_max": torch.empty((rows, max_group), dtype=torch.float32, device=device),
        "prop_head_inv_z": torch.empty((rows, max_group), dtype=torch.float32, device=device),
    }


def systematic_pps_sample(
    weights: torch.Tensor,          # [rows, tokens] fp32 nonnegative
    m_per_row: torch.Tensor | int,  # [rows] int32 or int
    u_rand: torch.Tensor,           # [rows] fp32 in [0, 1)
    start: int = 0,
    end: int | None = None,
    m_max: int | None = None,
    out_indices: torch.Tensor | None = None,
    out_probs: torch.Tensor | None = None,
    workspace: dict[str, torch.Tensor] | None = None,
    out_corr: torch.Tensor | None = None,
    skip_chunk_stats: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """GPU Systematic PPS without-replacement sampler (strictly unique, exact water-filling cap)."""
    from cometkv import systematic_pps_sample_into

    rows, tokens = weights.shape
    device = weights.device
    if end is None:
        end = tokens
    if isinstance(m_per_row, int):
        if m_max is None:
            m_max = m_per_row
        m_tensor = torch.full((rows,), m_per_row, dtype=torch.int32, device=device)
    else:
        m_tensor = m_per_row.to(device=device, dtype=torch.int32).contiguous()
        if m_max is None:
            m_max = int(m_tensor.max().item()) if rows > 0 else 0

    if out_indices is None:
        out_indices = torch.full((rows, m_max), -1, dtype=torch.int32, device=device)
    if out_probs is None:
        out_probs = torch.zeros((rows, m_max), dtype=torch.float32, device=device)
    if m_max == 0 or rows == 0:
        return out_indices, out_probs

    n_chunks = max(1, (end - start + 63) // 64)
    if workspace is None or workspace["chunk_sums"].size(0) != rows or workspace["chunk_sums"].size(1) < n_chunks:
        workspace = allocate_pps_workspace(rows, max(tokens, end - start), device)

    systematic_pps_sample_into(
        weights.contiguous(),
        m_tensor,
        u_rand.to(device=device, dtype=torch.float32).contiguous(),
        out_indices,
        out_probs,
        int(start),
        int(end),
        workspace["chunk_sums"],
        workspace["chunk_maxs"],
        workspace["chunk_nnz"],
        workspace["chunk_cdf"],
        workspace["state_alpha"],
        workspace["state_norm"],
        workspace["state_flags"],
        workspace["state_prev_capped"],
        workspace["row_capped_cnt"],
        workspace["row_uncapped_sum"],
        out_corr,
        bool(skip_chunk_stats),
    )
    return out_indices, out_probs


def compute_ratio_cv_log_gamma(
    scores: torch.Tensor,                 # [rows, tokens] fp32 (current layer's surrogate logits)
    sample_indices: torch.Tensor,         # [rows, m_max] int32 (-1 = padding)
    sample_probs: torch.Tensor,           # [rows, m_max] fp32 (p_{j_r} from resampling layer)
    m_per_row: torch.Tensor | int,        # [rows] int32 or int
    head_indices: torch.Tensor,           # [rows, head_cap] int32 (-1 = padding)
    head_len: int,
    start: int,
    end: int,
    gamma_clip: tuple[float, float] = (0.5, 2.0),
    l_max: torch.Tensor | None = None,    # [rows] fp32 optional precomputed max
    out_log_gamma: torch.Tensor | None = None,
) -> torch.Tensor:
    """Zero-I/O Ratio Control Variate calibration factor log(gamma) (Module D.2).

    Computes for each row:
        Z_T      = sum_{j in T_t} exp(l_hat_j - l_max)
        Z_T_hat  = sum_{r: j_r in T_t} exp(l_hat_{j_r} - l_max) / (m * p_{j_r})
        gamma    = clip(Z_T / (Z_T_hat + 1e-12), gamma_min, gamma_max)
    Handles cross-layer reuse cleanly by excluding the CURRENT layer's head from both
    Z_T and Z_T_hat while using the resampling layer's probabilities p_{j_r}.
    """
    rows = scores.size(0)
    device = scores.device
    cand = scores[:, start:end]  # [rows, L_cand]
    if l_max is None:
        lm = cand.amax(dim=1)  # [rows]
    else:
        lm = l_max.float()
    lm_col = lm.unsqueeze(1)
    # Full candidate surrogate mass
    z_all = torch.exp((cand - lm_col).clamp(min=-80.0, max=0.0)).sum(dim=1)

    # Subtract current layer's head mass to get exact Z_T over T_t = C_t \ H_t
    if head_len > 0:
        h_idx = head_indices[:, :head_len].long()
        h_valid = (h_idx >= start) & (h_idx < end)
        h_safe = h_idx.clamp(min=start, max=max(start, end - 1))
        h_sc = torch.gather(scores, 1, h_safe)
        z_head = torch.where(
            h_valid,
            torch.exp((h_sc - lm_col).clamp(min=-80.0, max=0.0)),
            torch.zeros_like(h_sc),
        ).sum(dim=1)
        z_tail = (z_all - z_head).clamp_min(0.0)
    else:
        h_idx = None
        z_tail = z_all

    # HT surrogate estimate over sampled tail tokens NOT in current layer's head
    s_idx = sample_indices.long()
    s_valid = (s_idx >= start) & (s_idx < end) & (sample_probs > 0.0)
    if head_len > 0:
        # Exclude samples landing in current layer's head (matches merge kernel masking)
        in_head = (s_idx.unsqueeze(2) == h_idx.unsqueeze(1)).any(dim=2)
        s_valid = s_valid & ~in_head
    s_safe = s_idx.clamp(min=start, max=max(start, end - 1))
    s_sc = torch.gather(scores, 1, s_safe)
    s_w = torch.exp((s_sc - lm_col).clamp(min=-80.0, max=0.0))

    if isinstance(m_per_row, int):
        m_f = torch.full((rows, 1), float(max(m_per_row, 1)), dtype=torch.float32, device=device)
        row_has_m = torch.full((rows,), m_per_row > 0, dtype=torch.bool, device=device)
    else:
        m_f = m_per_row.float().clamp_min(1.0).unsqueeze(1)
        row_has_m = m_per_row > 0

    denom = (m_f * sample_probs.float()).clamp_min(1e-30)
    z_tail_hat = torch.where(s_valid, s_w / denom, torch.zeros_like(s_w)).sum(dim=1)
    has_valid_sample = row_has_m & (s_valid.any(dim=1)) & (z_tail_hat > 1e-12) & (z_tail > 0.0)

    lo, hi = float(gamma_clip[0]), float(gamma_clip[1])
    gamma = (z_tail / (z_tail_hat + 1e-12)).clamp(min=lo, max=hi)
    log_gamma = torch.where(has_valid_sample, torch.log(gamma), torch.zeros_like(gamma))
    if out_log_gamma is not None:
        out_log_gamma.copy_(log_gamma)
        return out_log_gamma
    return log_gamma


# ---------------------------------------------------------------------------
# Module E (#4): Fixed Total Budget H_h* + m_h* == K_t 1D Risk Search
# ---------------------------------------------------------------------------

def choose_adaptive_split(
    top_scores_desc: torch.Tensor,        # [rows, K_t] fp32 sorted descending
    z_all: torch.Tensor,                  # [rows] fp32 = sum_{i in C_t} exp(lam * (l_hat_i - l_max))
    l_max: torch.Tensor,                  # [rows] fp32 = max_{i in C_t} l_hat_i
    lambda_star: torch.Tensor,            # [rows] fp32
    nu2: torch.Tensor,                    # [rows] fp32
    total_budget_k: int,                  # K_t
    split_candidates: Sequence[int] = (0, 32, 64, 128, 256),
    kappa: float = 1.0,
    sharp_tau: float = 0.25,
    risk_tol: float = 0.015,
    tempered_mass: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fixed-budget (H_h* + m_h* == K_t) 1D adaptive head/tail split (Module E #4).

    Uses tempered tail mass M_T^(lambda*)(m) (when tempered_mass=True, using weights
    exp(lambda* * (l_hat - l_max)) matching z_all):
        M_T(m) = max(0, 1 - S[K_t - m] / Z_all^(lambda*))
        R(0)   = M_T(0)^2
        R(m)   = (M_T(m)^2 / m) * (exp(lambda* * nu^2) - 1 + kappa)   for m > 0

    Selection rules (eliminates degenerate m* = max(candidates) collapse):
        1. Sharp-head early exit: if M_T(0) <= sharp_tau -> m* = 0 (H* = K_t).
        2. Error-threshold smallest-m: choose the SMALLEST feasible m in split_candidates
           (m <= K_t // 2) with R(m) <= risk_tol; if none meets risk_tol, fall back to
           argmin_m R(m).
    Returns:
        (H_per_row [rows] int32, m_per_row [rows] int32) with H + m == K_t strictly.
    """
    rows = top_scores_desc.size(0)
    device = top_scores_desc.device
    K = int(total_budget_k)
    if K <= 0:
        zeros = torch.zeros((rows,), dtype=torch.int32, device=device)
        return zeros, zeros

    valid_cands = sorted({int(m) for m in split_candidates if 0 <= int(m) <= K // 2})
    if not valid_cands:
        valid_cands = [0]

    lam_col = lambda_star.float().clamp(min=0.0, max=1.0).unsqueeze(1) if tempered_mass else 1.0
    diff = (top_scores_desc[:, :K].float() - l_max.float().unsqueeze(1)) * lam_col
    w_top = torch.exp(diff.clamp(min=-80.0, max=0.0))
    prefix = torch.zeros((rows, K + 1), dtype=torch.float32, device=device)
    prefix[:, 1:] = torch.cumsum(w_top, dim=1)
    z_safe = z_all.float().clamp_min(1e-30)

    noise_factor = torch.exp((lambda_star.float() * nu2.float()).clamp(min=0.0, max=20.0)) - 1.0 + float(kappa)

    # Rule 1: Sharp-head early exit (M_T(0) <= sharp_tau => m* = 0)
    mt0 = (1.0 - prefix[:, K] / z_safe).clamp_min(0.0)
    is_sharp = mt0 <= float(sharp_tau)

    # Evaluate candidates in ascending order of m:
    # Track both smallest m meeting risk_tol AND argmin R(m) fallback.
    best_argmin_risk = torch.full((rows,), float("inf"), dtype=torch.float32, device=device)
    best_argmin_m = torch.full((rows,), valid_cands[0], dtype=torch.int32, device=device)
    found_tol = torch.zeros((rows,), dtype=torch.bool, device=device)
    tol_m = torch.full((rows,), valid_cands[-1], dtype=torch.int32, device=device)

    for m in valid_cands:
        h = K - m
        tail_mass = (1.0 - prefix[:, h] / z_safe).clamp_min(0.0)
        if m == 0:
            risk = tail_mass * tail_mass
        else:
            risk = (tail_mass * tail_mass / float(m)) * noise_factor

        better = risk < best_argmin_risk
        best_argmin_risk = torch.where(better, risk, best_argmin_risk)
        best_argmin_m = torch.where(better, torch.full_like(best_argmin_m, m), best_argmin_m)

        if risk_tol > 0.0:
            meets = (~found_tol) & (risk <= float(risk_tol))
            tol_m = torch.where(meets, torch.full_like(tol_m, m), tol_m)
            found_tol = found_tol | meets

    chosen_m = torch.where(found_tol, tol_m, best_argmin_m)
    chosen_m = torch.where(is_sharp, torch.zeros_like(chosen_m), chosen_m)
    chosen_h = torch.full((rows,), K, dtype=torch.int32, device=device) - chosen_m
    return chosen_h, chosen_m


def ht_ols_slope_reference(
    surr_tail: torch.Tensor,          # [rows, m] fp32 (layer l_0 surrogate logits at drawn tail slots)
    exact_tail_list: list[torch.Tensor],  # list of [rows, G, m] fp32 exact tail logits across window layers
    sample_probs: torch.Tensor,       # [rows, m] fp32
    m_per_row: int | torch.Tensor,
    lambda_min: float = 0.0,
    exact_tail_var: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact PyTorch FP64 reference for Hajek-normalized HT-OLS tail regression slope lambda_OLS*.

    Returns (cov_mean [rows], var_mean [rows], lambda_ols [rows]).
    """
    rows, m_max = surr_tail.shape
    device = surr_tail.device
    cov_acc = torch.zeros((rows,), dtype=torch.float64, device=device)
    var_acc = torch.zeros((rows,), dtype=torch.float64, device=device)
    cnt = torch.zeros((rows,), dtype=torch.float64, device=device)

    for exact_tail in exact_tail_list:
        for r_idx in range(rows):
            m_r = int(m_per_row[r_idx].item()) if torch.is_tensor(m_per_row) else int(m_per_row)
            if m_r < 2:
                continue
            x = surr_tail[r_idx, :m_r].double()
            y_all = exact_tail[r_idx, :, :m_r].double()
            pr = sample_probs[r_idx, :m_r].double()
            valid = (pr > 0.0) & torch.isfinite(x) & torch.isfinite(y_all).all(dim=0)
            if int(valid.sum().item()) < 2:
                continue
            xv = x[valid]
            yv = y_all[:, valid].mean(dim=0)
            wv = 1.0 / (float(m_r) * pr[valid]).clamp_min(1e-30)
            W = wv.sum()
            mx = (wv * xv).sum() / W
            my = (wv * yv).sum() / W
            cov_l = (wv * (xv - mx) * (yv - my)).sum() / W
            var_l = (wv * (xv - mx).pow(2)).sum() / W
            cov_acc[r_idx] += cov_l
            var_acc[r_idx] += var_l
            cnt[r_idx] += 1.0

    cov_mean = torch.where(cnt > 0, cov_acc / cnt.clamp_min(1.0), torch.zeros_like(cov_acc)).float()
    if exact_tail_var is not None:
        var_mean = exact_tail_var.to(device=device, dtype=torch.float32)
    else:
        var_mean = torch.where(cnt > 0, var_acc / cnt.clamp_min(1.0), torch.zeros_like(var_acc)).float()
    lam = (cov_mean / var_mean.clamp_min(1e-6)).clamp(min=float(lambda_min), max=1.0)
    return cov_mean, var_mean, lam


def compute_cross_head_realloc_split(
    mt_true_ema: torch.Tensor,        # [batch_size * kv_head] fp32 (<0 means uninitialized)
    batch_size: int,
    kv_head: int,
    total_budget_k: int,
    m_bar: int,
    m_cap: int,
    gamma: float = 0.75,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Same-mean cross-head budget reallocation: avg_h(m_h) == m_bar and H_h + m_h == K_t strictly.

    Distributes total layer tail quota (kv_head * m_bar) across KV heads proportionally to
    (max(mt_true_ema_h, 0.005))^gamma, capped to [0, min(m_cap, K_t // 2)], with exact
    water-filling & integer residual balancing so sum_h m_h == kv_head * m_bar exactly.
    """
    device = mt_true_ema.device
    rows = batch_size * kv_head
    K = int(total_budget_k)
    eff_cap = max(0, min(int(m_cap), K // 2))
    eff_bar = max(0, min(int(m_bar), eff_cap))
    if K <= 0 or eff_bar <= 0 or kv_head <= 1:
        m_out = torch.full((rows,), eff_bar, dtype=torch.int32, device=device)
        return torch.full((rows,), K - eff_bar, dtype=torch.int32, device=device), m_out

    mt_cpu = mt_true_ema.detach().float().view(batch_size, kv_head).cpu().tolist()
    m_list = []
    for b in range(batch_size):
        row_mt = mt_cpu[b]
        if any(v < 0.0 for v in row_mt):
            m_list.extend([eff_bar] * kv_head)
            continue
        target_sum = eff_bar * kv_head
        weights = [(max(v, 0.005)) ** float(gamma) for v in row_mt]
        # Water-filling continuous allocation in [0, eff_cap] summing to target_sum
        alloc = [0.0] * kv_head
        fixed = [False] * kv_head
        rem = float(target_sum)
        for _ in range(kv_head):
            w_free = sum(weights[h] for h in range(kv_head) if not fixed[h])
            if w_free <= 0.0:
                n_free = sum(1 for h in range(kv_head) if not fixed[h])
                for h in range(kv_head):
                    if not fixed[h]:
                        alloc[h] = min(float(eff_cap), rem / max(n_free, 1))
                break
            any_capped = False
            for h in range(kv_head):
                if not fixed[h]:
                    val = rem * (weights[h] / w_free)
                    if val >= eff_cap:
                        alloc[h] = float(eff_cap)
                        fixed[h] = True
                        rem -= float(eff_cap)
                        any_capped = True
                    else:
                        alloc[h] = val
            if not any_capped:
                break
        ints = [max(0, min(eff_cap, int(round(a)))) for a in alloc]
        diff = target_sum - sum(ints)
        # Exact integer balancing by largest fractional remainder (or weight)
        order = sorted(range(kv_head), key=lambda h: (alloc[h] - ints[h], weights[h]), reverse=(diff > 0))
        step_dir = 1 if diff > 0 else -1
        for h in order:
            if diff == 0:
                break
            if 0 <= ints[h] + step_dir <= eff_cap:
                ints[h] += step_dir
                diff -= step_dir
        m_list.extend(ints)

    m_out = torch.tensor(m_list, dtype=torch.int32, device=device)
    h_out = torch.full((rows,), K, dtype=torch.int32, device=device) - m_out
    return h_out, m_out
