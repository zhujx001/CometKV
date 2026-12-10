"""Feature-flag configuration and metric-warping helpers for CometKV v2 optimizations."""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass, fields
from typing import Any, Mapping

import torch


@dataclass
class CometKVOptConfig:
    # Module A: 索引与几何 (#5, #9)
    use_soa_128bit_rabitq: bool = True     # #5: SoA 128-bit 符号 + 逐键纵向校准 r_tilde
    use_metric_warping: bool = False       # #9: 默认关闭 (Exp 4b 裁定保持 100% calibration-free)
    rope_layout: str = "rotate_half"       # "rotate_half" (j, j+d/2) 或 "interleaved" (2j, 2j+1)

    # Module B: Tensor Core 打分与逐头聚合 (#6, #5b)
    use_tc_bf16_scorer: bool = True        # #6: 1-bit -> BF16 寄存器解包 + 转置 mma.m16n8k16 核
    gqa_scoring_mode: str = "group_mean"   # Exp 1/4a 锁定默认 "group_mean" ("per_head_max" | "per_head_lse" 仅消融)
    use_epilogue_prefilter: bool = True    # Epilogue 粗阈值过滤加速 Top-K

    # Module C: 代理噪声建模与回火提议 (#1, #2)
    proposal_mode: str = "ht_ols"          # "fixed_beta"(v1) | "fixed_lambda" | "tempered"(lambda*) | "ht_ols"(窗口无偏lambda_OLS*)
    fixed_beta: float = 2.0                # fixed_beta 模式下 lambda = fixed_beta / sigma
    fixed_lambda: float = 1.0              # fixed_lambda 模式下直接使用常数 lambda (0.0=均匀, 1.0=未回火SSA)
    nu_estimator: str = "ht_ema"           # "analytical" | "ht_ema" (仅 proposal_mode=="tempered" 时使用)
    nu_per_head_exact: bool = True         # group_mean 下用逐 Q 头精确残差捕获 nu_sign^2 + nu_GQA^2
    sigma2_trim_top_frac: float = 0.0      # >0 时剔除 Top-p 离群分数计算主体方差 sigma_bulk^2
    nu_ema_alpha: float = 0.1              # HT 残差平滑系数
    ols_window_agg: bool = True            # ht_ols 模式: True=聚合窗口全 J 层精确 Logit (默认); False=仅重采样层 l_0
    ols_ema_alpha: float = 0.2             # ht_ols 协方差/方差充分统计量 EMA 平滑系数
    ols_exact_denom: bool = True           # Task 0B: 使用全尾池精确方差 Var_{T_{l0}}(l_hat^{(l0)}) 替代抽样 Var_HT
    sample_stride_override: int = 0        # >0 时覆盖跨层重采样步长 J (用于 J in {1,4,8,16} 消融)
    lambda_min: float = 0.0                # 回火系数下界
    defensive_eps: float = 0.1             # 防御性均匀混合项 epsilon
    tail_clip_delta: float = 4.0           # 长尾轻量截断安全垫

    # Module D: 采样器与控制变量 (#3)
    sampler_mode: str = "systematic_pps"   # "multinomial"(v1) | "systematic_pps"
    use_ratio_cv: bool = False             # Exp 1 裁定默认关闭 Ratio CV
    ratio_cv_tempered: bool = False        # Ratio CV 代理权重是否使用回火 exp(lambda* * l_hat)
    cv_gamma_clip: tuple = (0.5, 2.0)      # Ratio CV 校准因子安全裁剪区间

    # Module E: 固定总预算头尾切分 (#4)
    adaptive_split: bool = False           # Exp 2 裁定默认关闭自适应切分，采用严格 m = min(256, K_t // 4)
    strict_capped_quarter_tail: bool = True  # 默认严格同预算 H_t + m_t == K_t, m_t = min(256, K_t // 4)
    cross_head_realloc: bool = False       # 可选: 同均值跨头重分配 (保持 avg_h(m_h) == min(256, K_t // 4), H_h + m_h == K_t)
    cross_head_realloc_gamma: float = 0.75 # 同均值跨头重分配幂次: m_h ∝ (M_T^{true} + 0.005)^gamma
    cross_head_realloc_max_mult: float = 2.0  # 单头最大尾部配额倍率 (相对 m_bar)
    split_candidates: tuple = (0, 32, 64, 128, 256)
    split_val_kappa: float = 1.0           # Value 离散度默认常数 kappa
    split_sharp_tau: float = 0.05          # 尖锐头早停阈值: M_T(0) <= tau_sharp => m*=0
    split_risk_tol: float = 0.005          # 误差容忍阈值: 选满足 R(m) <= split_risk_tol 的最小 m (即 RMSE <= sqrt(tol))
    split_use_true_mt: bool = False        # True: 使用上一步精确 BF16 尾质量 EMA M_T^{true} 替代代理质量
    split_true_mt_alpha: float = 0.25      # 精确 BF16 尾质量 EMA 平滑系数
    split_m_cap_frac: float = 0.25         # 尾部采样上限比例 (0.25 => K_t//4)

    # Module F: 弹性显存部署开关 (#7)
    elastic_offload: bool = False          # 默认 False (保证纯稀疏模式独立运行)
    gpu_kv_watermark_bytes: int = 0        # >0 且 elastic_offload=True 时启用水位切换

    # Optional offline calibration asset path for #9 (metric warping)
    metric_warping_path: str = ""

    def __post_init__(self) -> None:
        self.rope_layout = str(self.rope_layout).lower()
        if self.rope_layout not in ("rotate_half", "interleaved"):
            raise ValueError(f"Unsupported rope_layout: {self.rope_layout}")

        self.gqa_scoring_mode = str(self.gqa_scoring_mode).lower()
        if self.gqa_scoring_mode not in ("group_mean", "per_head_max", "per_head_lse"):
            raise ValueError(f"Unsupported gqa_scoring_mode: {self.gqa_scoring_mode}")

        self.proposal_mode = str(self.proposal_mode).lower()
        if self.proposal_mode not in ("fixed_beta", "fixed_lambda", "tempered", "ht_ols"):
            raise ValueError(f"Unsupported proposal_mode: {self.proposal_mode}")
        self.fixed_beta = float(self.fixed_beta)
        self.fixed_lambda = float(self.fixed_lambda)
        self.sigma2_trim_top_frac = float(self.sigma2_trim_top_frac)
        self.ols_window_agg = bool(self.ols_window_agg)
        self.ols_ema_alpha = float(self.ols_ema_alpha)
        self.ols_exact_denom = bool(self.ols_exact_denom)
        if not 0.0 < self.ols_ema_alpha <= 1.0:
            raise ValueError(f"ols_ema_alpha must be in (0, 1], got {self.ols_ema_alpha}")
        self.sample_stride_override = int(self.sample_stride_override)
        if self.sample_stride_override < 0:
            raise ValueError(f"sample_stride_override must be >= 0, got {self.sample_stride_override}")
        self.strict_capped_quarter_tail = bool(self.strict_capped_quarter_tail)
        self.cross_head_realloc = bool(self.cross_head_realloc)
        self.cross_head_realloc_gamma = float(self.cross_head_realloc_gamma)
        self.cross_head_realloc_max_mult = float(self.cross_head_realloc_max_mult)
        self.split_true_mt_alpha = float(self.split_true_mt_alpha)
        self.split_m_cap_frac = float(self.split_m_cap_frac)

        self.nu_estimator = str(self.nu_estimator).lower()
        if self.nu_estimator not in ("analytical", "ht_ema"):
            raise ValueError(f"Unsupported nu_estimator: {self.nu_estimator}")

        self.sampler_mode = str(self.sampler_mode).lower()
        if self.sampler_mode not in ("multinomial", "systematic_pps"):
            raise ValueError(f"Unsupported sampler_mode: {self.sampler_mode}")

        self.nu_ema_alpha = float(self.nu_ema_alpha)
        if not 0.0 < self.nu_ema_alpha <= 1.0:
            raise ValueError(f"nu_ema_alpha must be in (0, 1], got {self.nu_ema_alpha}")

        self.lambda_min = float(self.lambda_min)
        if not 0.0 <= self.lambda_min <= 1.0:
            raise ValueError(f"lambda_min must be in [0, 1], got {self.lambda_min}")

        self.defensive_eps = float(self.defensive_eps)
        if not 0.0 < self.defensive_eps <= 1.0:
            raise ValueError(f"defensive_eps must be in (0, 1], got {self.defensive_eps}")

        self.tail_clip_delta = float(self.tail_clip_delta)
        if self.tail_clip_delta < 0.0:
            raise ValueError(f"tail_clip_delta must be >= 0, got {self.tail_clip_delta}")

        lo, hi = float(self.cv_gamma_clip[0]), float(self.cv_gamma_clip[1])
        if not (0.0 < lo <= hi):
            raise ValueError(f"cv_gamma_clip must satisfy 0 < lo <= hi, got {(lo, hi)}")
        self.cv_gamma_clip = (lo, hi)

        cands = tuple(sorted({int(c) for c in self.split_candidates}))
        if not cands or cands[0] < 0:
            raise ValueError(f"split_candidates must contain nonnegative integers, got {self.split_candidates}")
        self.split_candidates = cands

        self.split_val_kappa = float(self.split_val_kappa)
        if self.split_val_kappa < 0.0:
            raise ValueError(f"split_val_kappa must be >= 0, got {self.split_val_kappa}")

        self.gpu_kv_watermark_bytes = int(self.gpu_kv_watermark_bytes)
        if self.gpu_kv_watermark_bytes < 0:
            raise ValueError("gpu_kv_watermark_bytes must be >= 0")

    @classmethod
    def v1_baseline(cls) -> "CometKVOptConfig":
        """All v2 optimizations disabled (exact v1 baseline behavior)."""
        return cls(
            use_soa_128bit_rabitq=False,
            use_metric_warping=False,
            rope_layout="rotate_half",
            use_tc_bf16_scorer=False,
            gqa_scoring_mode="group_mean",
            use_epilogue_prefilter=False,
            proposal_mode="fixed_beta",
            nu_estimator="analytical",
            sampler_mode="multinomial",
            use_ratio_cv=False,
            adaptive_split=False,
            strict_capped_quarter_tail=False,
            cross_head_realloc=False,
            elastic_offload=False,
            gpu_kv_watermark_bytes=0,
        )

    def any_v2_enabled(self) -> bool:
        return bool(
            self.use_soa_128bit_rabitq
            or self.use_metric_warping
            or self.use_tc_bf16_scorer
            or self.gqa_scoring_mode != "group_mean"
            or self.use_epilogue_prefilter
            or self.proposal_mode != "fixed_beta"
            or abs(self.fixed_beta - 2.0) > 1e-6
            or self.sampler_mode != "multinomial"
            or self.use_ratio_cv
            or self.adaptive_split
            or self.cross_head_realloc
            or (self.elastic_offload and self.gpu_kv_watermark_bytes > 0)
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | "CometKVOptConfig" | None) -> "CometKVOptConfig":
        if data is None:
            return cls.v1_baseline()
        if isinstance(data, cls):
            return data
        valid_names = {f.name for f in fields(cls)}
        kwargs = {k: v for k, v in data.items() if k in valid_names}
        return cls(**kwargs)

    @classmethod
    def from_env(cls, base: "CometKVOptConfig" | None = None) -> "CometKVOptConfig":
        """Build a CometKVOptConfig with COMETKV_OPT_* environment overrides."""
        env_enable = os.environ.get("COMETKV_OPT_ENABLE")
        if base is None:
            if env_enable is not None and env_enable.strip().lower() in ("0", "false", "no", "off"):
                cfg = cls.v1_baseline()
            else:
                cfg = cls()
        else:
            cfg = cls(**base.to_dict())

        def _parse_bool(val: str) -> bool:
            return val.strip().lower() in ("1", "true", "yes", "on")

        def _get(name: str):
            return os.environ.get(f"COMETKV_OPT_{name}")

        mapping = {
            "USE_SOA_128BIT_RABITQ": ("use_soa_128bit_rabitq", _parse_bool),
            "USE_METRIC_WARPING": ("use_metric_warping", _parse_bool),
            "ROPE_LAYOUT": ("rope_layout", str),
            "USE_TC_BF16_SCORER": ("use_tc_bf16_scorer", _parse_bool),
            "GQA_SCORING_MODE": ("gqa_scoring_mode", str),
            "USE_EPILOGUE_PREFILTER": ("use_epilogue_prefilter", _parse_bool),
            "PROPOSAL_MODE": ("proposal_mode", str),
            "NU_ESTIMATOR": ("nu_estimator", str),
            "NU_EMA_ALPHA": ("nu_ema_alpha", float),
            "LAMBDA_MIN": ("lambda_min", float),
            "DEFENSIVE_EPS": ("defensive_eps", float),
            "TAIL_CLIP_DELTA": ("tail_clip_delta", float),
            "SAMPLER_MODE": ("sampler_mode", str),
            "USE_RATIO_CV": ("use_ratio_cv", _parse_bool),
            "CV_GAMMA_CLIP": (
                "cv_gamma_clip",
                lambda s: tuple(float(x.strip()) for x in s.split(",")),
            ),
            "ADAPTIVE_SPLIT": ("adaptive_split", _parse_bool),
            "SPLIT_CANDIDATES": (
                "split_candidates",
                lambda s: tuple(int(x.strip()) for x in s.split(",") if x.strip()),
            ),
            "SPLIT_VAL_KAPPA": ("split_val_kappa", float),
            "SPLIT_SHARP_TAU": ("split_sharp_tau", float),
            "SPLIT_RISK_TOL": ("split_risk_tol", float),
            "ELASTIC_OFFLOAD": ("elastic_offload", _parse_bool),
            "GPU_KV_WATERMARK_BYTES": ("gpu_kv_watermark_bytes", int),
            "METRIC_WARPING_PATH": ("metric_warping_path", str),
        }
        kwargs = cfg.to_dict()
        for env_key, (attr, parser) in mapping.items():
            raw = _get(env_key)
            if raw is not None:
                kwargs[attr] = parser(raw)
        return cls(**kwargs)


# ---------------------------------------------------------------------------
# Module A.3 helpers: RoPE-equivariant closed-form diagonal metric warping (#9)
# ---------------------------------------------------------------------------

def apply_rope_pair_symmetry(diag: torch.Tensor, rope_layout: str = "rotate_half") -> torch.Tensor:
    """Enforce equal diagonal entries within every RoPE 2D rotation pair.

    Args:
        diag: [..., head_dim] float tensor (head_dim must be even).
        rope_layout: "rotate_half" pairs (j, j + d/2); "interleaved" pairs (2j, 2j + 1).
    """
    dim = diag.size(-1)
    if dim % 2 != 0:
        raise ValueError(f"head_dim must be even for RoPE pair symmetry, got {dim}")
    half = dim // 2
    layout = str(rope_layout).lower()
    out = diag.clone()
    if layout == "rotate_half":
        pair_val = 0.5 * (diag[..., :half] + diag[..., half:])
        out[..., :half] = pair_val
        out[..., half:] = pair_val
    elif layout == "interleaved":
        pair_val = 0.5 * (diag[..., 0::2] + diag[..., 1::2])
        out[..., 0::2] = pair_val
        out[..., 1::2] = pair_val
    else:
        raise ValueError(f"Unsupported rope_layout: {rope_layout}")
    return out


def compute_metric_warping_diag(
    delta_q: torch.Tensor,
    delta_k: torch.Tensor,
    rope_layout: str = "rotate_half",
    clip_range: tuple[float, float] = (0.25, 4.0),
    eps: float = 1e-8,
) -> torch.Tensor:
    """Closed-form RoPE-equivariant diagonal metric warping vector d*.

    Computes per-RoPE-pair centered squared norms:
        a_j = E[||delta_q_{pair j}||_2^2],  b_j = E[||delta_k_{pair j}||_2^2]
        d_j* = clip(((a_j + eps) / (b_j + eps)) ** 0.25, lo, hi)
    with exact pair equality enforced for the configured rope_layout.

    Args:
        delta_q: [..., N_q, head_dim] centered query vectors (batch/head leading dims broadcastable).
        delta_k: [..., N_k, head_dim] centered key vectors.
        rope_layout: "rotate_half" or "interleaved".
    Returns:
        d_star: [..., head_dim] fp32 tensor with exact RoPE pair symmetry.
    """
    dq2 = delta_q.float().pow(2)
    dk2 = delta_k.float().pow(2)
    dim = dq2.size(-1)
    if dim % 2 != 0:
        raise ValueError(f"head_dim must be even, got {dim}")
    half = dim // 2
    layout = str(rope_layout).lower()
    if layout == "rotate_half":
        a_pair = (dq2[..., :half] + dq2[..., half:]).mean(dim=-2)
        b_pair = (dk2[..., :half] + dk2[..., half:]).mean(dim=-2)
        d_pair = ((a_pair + eps) / (b_pair + eps)).pow(0.25).clamp(clip_range[0], clip_range[1])
        return torch.cat((d_pair, d_pair), dim=-1).contiguous()
    if layout == "interleaved":
        a_pair = (dq2[..., 0::2] + dq2[..., 1::2]).mean(dim=-2)
        b_pair = (dk2[..., 0::2] + dk2[..., 1::2]).mean(dim=-2)
        d_pair = ((a_pair + eps) / (b_pair + eps)).pow(0.25).clamp(clip_range[0], clip_range[1])
        out = torch.empty(*d_pair.shape[:-1], dim, dtype=torch.float32, device=d_pair.device)
        out[..., 0::2] = d_pair
        out[..., 1::2] = d_pair
        return out.contiguous()
    raise ValueError(f"Unsupported rope_layout: {rope_layout}")
