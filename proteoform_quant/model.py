"""model.py — 似然、EM 估计与核心映射函数.

统一均值映射：p(θ) = A·φ(θ), φ(θ)=Wθ/(1ᵀWθ)
噪声模型：Multinomial / Poisson / NB(μ, κ)
"""

import numpy as np
from scipy.linalg import null_space
from scipy.special import gammaln


def tangent_basis(T: int) -> np.ndarray:
    """切空间基矩阵 B (T×(T-1)): Bᵀ1=0, BᵀB=I."""
    return null_space(np.ones((1, T)))


def phi(theta: np.ndarray, w: np.ndarray) -> np.ndarray:
    """长度归一化映射 φ(θ) = Wθ / (1ᵀWθ)."""
    s = float(w @ theta)
    if s <= 0:
        # 退化情形，返回均匀分布避免 NaN
        return w / max(w.sum(), 1.0)
    return w * theta / s


def jac_phi(theta: np.ndarray, w: np.ndarray) -> np.ndarray:
    """J_φ(θ) = (s·W − Wθ·1ᵀW) / s²，返回 T×T."""
    s = float(w @ theta)
    if s <= 0:
        return np.zeros((len(theta), len(theta)))
    W = np.diag(w)
    return (s * W - np.outer(w * theta, w)) / s**2


def class_probs(theta: np.ndarray, A: np.ndarray, w: np.ndarray) -> np.ndarray:
    """p(θ) = A·φ(θ)，自动归一化。"""
    p = A @ phi(theta, w)
    total = p.sum()
    if total > 0:
        p = p / total
    return np.maximum(p, 0.0)


def _proportional_init(Y: np.ndarray, N_raw: np.ndarray, w: np.ndarray) -> np.ndarray:
    """用 proportional 方法产生 EM 初始化 θ。"""
    from .baselines import proportional
    theta = proportional(Y, N_raw, w)
    return np.maximum(theta, 1e-300)


def expected_counts(Y: np.ndarray, N_raw: np.ndarray, theta: np.ndarray) -> np.ndarray:
    """EM 的期望分配计数 c_t = Σ_m Y_m · n_mt θ_t / Σ_u n_mu θ_u.

    即 E-step 的后验分配在收敛点的取值，用作 Dirichlet 后验近似的伪计数。
    """
    fw = N_raw * theta  # M×T
    denom = fw.sum(axis=1)
    denom[denom == 0] = 1.0
    z = Y[:, None] * fw / denom[:, None]
    return z.sum(axis=0)


def em_fit(
    Y: np.ndarray,
    N_raw: np.ndarray,
    w: np.ndarray,
    tol: float = 1e-12,
    max_iter: int = 10000,
    init_theta: np.ndarray = None,
    init: str = "uniform",
    alpha: float = 1.0,
    damping: float = 0.0,
    min_abund: float = 1e-12,
) -> np.ndarray:
    """等价类 EM 估计 θ̂（带 Dirichlet 先验 α 与阻尼更新）.

    E-step: z_mt = Y_m · (n_mt θ_t) / Σ_u(n_mu θ_u)
    M-step: θ_t ∝ (Σ_m z_mt + α·w_t·min_abund) / w_t

    参数:
      init: "uniform" | "proportional"
      alpha: Dirichlet 伪计数强度，α=1 等价于加 min_abund 先验
      damping: 0 表示完全用新值，1 表示保持旧值；推荐 0.0–0.5
      min_abund: 最小丰度下限，防止 θ 塌陷到 0
    """
    T = N_raw.shape[1]
    if init_theta is not None:
        theta = init_theta.copy()
    elif init == "proportional":
        theta = _proportional_init(Y, N_raw, w)
    else:
        theta = np.full(T, 1.0 / T)
    theta = np.maximum(theta, min_abund)
    theta /= theta.sum()

    for _ in range(max_iter):
        fw = N_raw * theta  # M×T: n_mt·θ_t
        denom = fw.sum(axis=1, keepdims=True)
        denom[denom == 0] = 1.0
        z = Y[:, None] * fw / denom  # 后验分配
        c = z.sum(axis=0)            # proteoform 期望计数
        # 加 Dirichlet 伪计数：每个 isoform 加 α * min_abund * w_t
        new = (c + alpha * min_abund * w) / np.maximum(w, 1e-300)
        new = np.maximum(new, min_abund)
        new /= new.sum()
        # 阻尼更新
        if damping > 0:
            new = (1 - damping) * new + damping * theta
            new = np.maximum(new, min_abund)
            new /= new.sum()
        if np.max(np.abs(new - theta)) < tol:
            theta = new
            break
        theta = new
    return theta


def intensity_to_counts(Y: np.ndarray, scale_div: float = 100.0):
    """把连续强度按基因内正强度中位数缩放为计数，保留相对比例。"""
    Y_arr = np.asarray(Y, dtype=float)
    pos = Y_arr[Y_arr > 0]
    if len(pos) > 0:
        scale = max(float(np.median(pos)) / scale_div, 1e-12)
    else:
        scale = 1.0
    return np.round(Y_arr / scale).astype(int), scale


def nb_loglikelihood(
    Y: np.ndarray,
    theta: np.ndarray,
    A: np.ndarray,
    w: np.ndarray,
    scale: float,
    kappa: float,
) -> float:
    """NB 负对数似然（响应 = 等价类强度，均值 = scale·A·φ(θ)).

    NB 方差 = μ + μ²/κ。
    """
    mu = scale * A @ phi(theta, w)
    mu = np.maximum(mu, 1e-300)
    r = kappa
    ll = (
        gammaln(Y + r).sum()
        - len(Y) * gammaln(r)
        - gammaln(Y + 1).sum()
        + r * np.log(kappa / (kappa + mu)).sum()
        + (Y * np.log(mu / (kappa + mu))).sum()
    )
    return -float(ll)
