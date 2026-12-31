"""uncertainty.py — 协方差、标准误、截断 Wald 区间与 Delta 方法."""

import numpy as np
from scipy.stats import norm, beta as beta_dist, t as t_dist


def _sigmoid(x):
    """数值稳定的 sigmoid，避免 exp 溢出."""
    out = np.empty_like(np.asarray(x), dtype=float)
    x = np.asarray(x, dtype=float)
    pos = x >= 0
    neg = ~pos
    out[pos] = 1.0 / (1.0 + np.exp(-x[pos]))
    exp_x = np.exp(x[neg])
    out[neg] = exp_x / (1.0 + exp_x)
    return out


def overdispersion_factor(Y: np.ndarray, theta_hat: np.ndarray, A: np.ndarray, w: np.ndarray) -> float:
    """Pearson 过离散因子 φ̂ = X²/dof，用于校正多项式模型未包含的额外噪声.

    X² = Σ_m (Y_m − N·p_m)²/(N·p_m)，dof = M − T（M 个等价类，合计约束 −1，
    T−1 个自由参数）。φ̂<1 时取 1（不做欠离散收缩）。
    实验技术噪声（CV、缺失机制）使真实方差 > 多项式方差，所有解析区间
    与多项式 bootstrap 都会系统性欠覆盖；协方差乘以 φ̂ 是最小侵入的校正。
    dof < 1 时无法估计，返回 1.0。
    """
    from .model import class_probs

    N = float(Y.sum())
    if N <= 0:
        return 1.0
    p = class_probs(theta_hat, A, w)
    mu = N * p
    mask = mu > 1e-12
    M = int(mask.sum())
    dof = M - len(theta_hat)
    if dof < 1:
        return 1.0
    chi2 = float(((Y[mask] - mu[mask]) ** 2 / mu[mask]).sum())
    return max(1.0, chi2 / dof)


def _ci_quantile(gamma: float, dof: float = None) -> float:
    """区间半宽乘子: 默认正态; 给 dof 时用 t 分布（拟似然标准做法,
    与 Pearson 过离散校正配套, 修正小样本/少等价类时的区间偏窄; dof<1 时按 1 处理）。"""
    if dof is None:
        return float(norm.ppf(1 - gamma / 2))
    return float(t_dist.ppf(1 - gamma / 2, max(float(dof), 1.0)))


def covariance_ci(theta_hat: np.ndarray, info: dict, gamma: float = 0.10, overdisp: float = 1.0, dof: float = None):
    """基于限制 Fisher 信息计算协方差、SE 和截断 Wald 区间。

    Σ̂_θ = overdisp · B (BᵀFB)⁺ Bᵀ
    overdisp 为过离散因子（见 overdispersion_factor），默认 1.0 不校正。
    dof 提供时用 t 分位数代替正态（小样本修正）。
    """
    theta_hat = np.asarray(theta_hat, dtype=float)
    T = len(theta_hat)
    B = info["B"]
    F_tan = info["F_tan"]
    if T <= 1 or F_tan.size == 0:
        cov = np.zeros((T, T), dtype=float)
        se = np.zeros(T, dtype=float)
        lo = np.clip(theta_hat, 0.0, 1.0)
        hi = np.clip(theta_hat, 0.0, 1.0)
        return cov, se, lo, hi
    if np.allclose(F_tan, 0.0):
        cov = np.full((T, T), np.nan, dtype=float)
        se = np.full(T, np.nan, dtype=float)
        return cov, se, np.zeros(T, dtype=float), np.ones(T, dtype=float)

    cov = overdisp * (B @ np.linalg.pinv(F_tan, rcond=1e-12) @ B.T)
    se = np.sqrt(np.maximum(np.diag(cov), 0.0))
    z = _ci_quantile(gamma, dof)
    lo = np.clip(theta_hat - z * se, 0.0, 1.0)
    hi = np.clip(theta_hat + z * se, 0.0, 1.0)
    return cov, se, lo, hi


def logit_delta_ci(theta_hat: np.ndarray, info: dict, gamma: float = 0.10, overdisp: float = 1.0, dof: float = None):
    """对每一维先做 logit 变换，再用 Delta 方法求 SE，最后 sigmoid 反变换.

    动机: Wald 区间在单纯形边界（θ≈0 或 1）被截断，导致覆盖率塌陷。
    logit 变换把 [0,1] 拉伸到 ℝ，避免边界截断；反变换后的区间自动落在 (0,1)。
    注意：各维度独立变换，忽略相关结构，适合改善边界处的边际覆盖率。
    """
    theta_hat = np.asarray(theta_hat, dtype=float)
    T = len(theta_hat)
    B = info["B"]
    F_tan = info["F_tan"]
    if T <= 1 or F_tan.size == 0:
        return np.zeros(T, dtype=float), np.clip(theta_hat, 0.0, 1.0), np.clip(theta_hat, 0.0, 1.0)
    if np.allclose(F_tan, 0.0):
        return np.full(T, np.nan, dtype=float), np.zeros(T, dtype=float), np.ones(T, dtype=float)

    cov = overdisp * (B @ np.linalg.pinv(F_tan, rcond=1e-12) @ B.T)
    z = _ci_quantile(gamma, dof)

    lo = np.zeros(T)
    hi = np.zeros(T)
    se_logit = np.zeros(T)

    for i in range(T):
        p = np.clip(theta_hat[i], 1e-12, 1.0 - 1e-12)
        # g(p) = logit(p); dg/dp = 1/p + 1/(1-p)
        grad = np.zeros(T)
        grad[i] = 1.0 / p + 1.0 / (1.0 - p)
        var_g = float(grad @ cov @ grad)
        se_logit[i] = np.sqrt(max(var_g, 0.0))
        logit_p = np.log(p / (1.0 - p))
        lo[i] = _sigmoid(logit_p - z * se_logit[i])
        hi[i] = _sigmoid(logit_p + z * se_logit[i])

    # 保证 lo <= hi
    lo, hi = np.minimum(lo, hi), np.maximum(lo, hi)
    return se_logit, lo, hi


def log_delta_ci(theta_hat: np.ndarray, info: dict, gamma: float = 0.10, overdisp: float = 1.0, dof: float = None):
    """对每一维做 log 变换后用 Delta 方法，再 exp 反变换.

    g(θ) = log(θ)，dg/dθ = 1/θ；区间 exp(log θ̂ ± z·SE_log)。
    与 logit 版相比在低丰度端拉伸更温和，θ̂→0 时下界趋近 0 而非硬截断。
    """
    theta_hat = np.asarray(theta_hat, dtype=float)
    T = len(theta_hat)
    B = info["B"]
    F_tan = info["F_tan"]
    if T <= 1 or F_tan.size == 0:
        return np.zeros(T, dtype=float), np.clip(theta_hat, 0.0, 1.0), np.clip(theta_hat, 0.0, 1.0)
    if np.allclose(F_tan, 0.0):
        return np.full(T, np.nan, dtype=float), np.zeros(T, dtype=float), np.ones(T, dtype=float)

    cov = overdisp * (B @ np.linalg.pinv(F_tan, rcond=1e-12) @ B.T)
    z = _ci_quantile(gamma, dof)

    lo = np.zeros(T)
    hi = np.zeros(T)
    se_log = np.zeros(T)
    for i in range(T):
        p = np.clip(theta_hat[i], 1e-12, 1.0)
        grad = np.zeros(T)
        grad[i] = 1.0 / p
        var_g = float(grad @ cov @ grad)
        se_log[i] = np.sqrt(max(var_g, 0.0))
        lo[i] = p * np.exp(-z * se_log[i])
        hi[i] = min(p * np.exp(z * se_log[i]), 1.0)
    lo, hi = np.minimum(lo, hi), np.maximum(lo, hi)
    return se_log, lo, hi


def beta_dirichlet_ci(
    Y: np.ndarray,
    N_raw: np.ndarray,
    w: np.ndarray,
    theta_hat: np.ndarray,
    gamma: float = 0.10,
    prior: float = 0.5,
    info: dict = None,
    overdisp: float = 1.0,
):
    """Dirichlet 后验的边际 Beta credible 区间.

    用 EM 收敛点的期望分配计数 c_t（含共享肽段的分数分配）作伪计数：
    θ | Y ≈ Dirichlet(c + a)，边际 θ_t ~ Beta(c_t + a, Σ_{u≠t}(c_u + a))，
    取中心化 credible 区间。

    prior: 每个分量的 Dirichlet 先验伪计数，默认 0.5（Jeffreys 先验）。

    注意：直接用分数计数 c_t 会把"分配已知"的完全数据后验当成真实后验，
    忽略共享肽段的分配不确定度，区间严重偏窄（实测覆盖率 ~0.16）。
    因此当传入 info（identifiability_metrics 的输出）时，逐分量做矩匹配：
    保持后验均值 μ_t 不变，将 Beta 方差抬升到 max(完全数据方差, Fisher
    方差 × overdisp)，即有效样本量 ν_t = μ_t(1−μ_t)/v_t − 1。这样区间
    保留 [0,1] 支撑与边界不对称性，同时继承观测信息阵给出的诚实宽度。
    """
    from .model import expected_counts

    theta_hat = np.asarray(theta_hat, dtype=float)
    T = len(theta_hat)
    if T <= 1:
        val = np.clip(theta_hat, 0.0, 1.0)
        return np.zeros(T, dtype=float), val, val

    c = expected_counts(Y, N_raw, theta_hat)
    post = c + prior
    A0 = float(post.sum())

    mu = np.clip(post / A0, 1e-9, 1.0 - 1e-9)
    if info is not None and info["F_tan"].size > 0 and not np.allclose(info["F_tan"], 0.0):
        cov = overdisp * (info["B"] @ np.linalg.pinv(info["F_tan"], rcond=1e-12) @ info["B"].T)
        v_fisher = np.maximum(np.diag(cov), 0.0)
        v_beta = mu * (1.0 - mu) / (A0 + 1.0)
        v = np.maximum(v_beta, v_fisher)
        # 矩匹配: Beta(a,b), mean=mu, var=v → a+b = mu(1-mu)/v - 1
        nu = np.maximum(mu * (1.0 - mu) / np.maximum(v, 1e-300) - 1.0, 2.0 * prior)
        a_par = np.maximum(mu * nu, 1e-3)
        b_par = np.maximum((1.0 - mu) * nu, 1e-3)
    else:
        a_par = np.maximum(post, 1e-3)
        b_par = np.maximum(A0 - post, 1e-3)

    lo = np.zeros(T)
    hi = np.zeros(T)
    se = np.zeros(T)
    for t in range(T):
        lo[t] = beta_dist.ppf(gamma / 2, a_par[t], b_par[t])
        hi[t] = beta_dist.ppf(1 - gamma / 2, a_par[t], b_par[t])
        ab = a_par[t] + b_par[t]
        se[t] = np.sqrt(a_par[t] * b_par[t] / (ab * ab * (ab + 1.0)))
    return se, lo, hi


def delta_method_variance(theta_hat: np.ndarray, cov: np.ndarray, grad_g: np.ndarray) -> float:
    """对任意可微函数 g(θ) 用 Delta 方法估计方差：Var(g(θ̂)) ≈ ∇gᵀ Σ̂ ∇g."""
    return float(grad_g @ cov @ grad_g)


def log2fc_variance(theta_a: float, theta_b: float, cov: np.ndarray, idx_a: int, idx_b: int) -> float:
    """log2(θ_a / θ_b) 的 Delta 方法方差。

    g(θ) = log2(θ_a/θ_b) = log(θ_a/θ_b) / log(2)
    ∇g: 在 a 处 = 1/(θ_a log 2)，在 b 处 = -1/(θ_b log 2)，其余为 0。
    """
    log2e = 1.0 / np.log(2)
    grad = np.zeros(len(cov))
    if theta_a > 1e-300:
        grad[idx_a] = log2e / theta_a
    if theta_b > 1e-300:
        grad[idx_b] = -log2e / theta_b
    return delta_method_variance(None, cov, grad)


def bootstrap_ci(
    Y: np.ndarray,
    N_raw: np.ndarray,
    w: np.ndarray,
    theta_init: np.ndarray,
    gamma: float = 0.10,
    n_boot: int = 100,
    rng: np.random.Generator = None,
    em_kwargs: dict = None,
):
    """非参数 bootstrap percentile 置信区间。

    对等价类强度 Y 进行有放回重采样，每次重跑 EM，最后取 θ 各维度的
    (γ/2, 1-γ/2) 分位数作为区间端点。

    参数:
      theta_init: 原始 EM 估计，用作 bootstrap 样本的初始化
      n_boot: bootstrap 次数（默认 100，建议 ≥200 用于最终报告）
      em_kwargs: 传给 em_fit 的关键字参数（如 init、alpha、min_abund）
    """
    from .model import em_fit

    if rng is None:
        rng = np.random.default_rng()
    if em_kwargs is None:
        em_kwargs = {"init": "proportional", "alpha": 2.0, "min_abund": 1e-4}

    M = len(Y)
    T = len(theta_init)
    thetas = np.zeros((n_boot, T))

    for b in range(n_boot):
        idx = rng.choice(M, size=M, replace=True)
        Y_b = Y[idx]
        theta_b = em_fit(Y_b, N_raw, w, init_theta=theta_init, **em_kwargs)
        thetas[b] = theta_b

    lo = np.percentile(thetas, 100 * gamma / 2, axis=0)
    hi = np.percentile(thetas, 100 * (1 - gamma / 2), axis=0)
    se = np.std(thetas, axis=0)
    return se, lo, hi


def parametric_bootstrap_ci(
    Y: np.ndarray,
    N_raw: np.ndarray,
    w: np.ndarray,
    A: np.ndarray,
    theta_init: np.ndarray,
    gamma: float = 0.10,
    n_boot: int = 100,
    rng: np.random.Generator = None,
    em_kwargs: dict = None,
    overdisp: float = 1.0,
    method: str = "percentile",
):
    """参数 bootstrap 置信区间。

    假设 Multinomial 模型正确：从拟合模型 p(θ̂) 重新生成计数，每次重跑 EM。
    对边界 θ≈0 更友好，覆盖率通常优于 Wald / logit Delta 方法。

    method:
      - "percentile": 原始 percentile 区间（θ 尺度）。
      - "bc_logit":  logit 尺度偏差校正——bootstrap 分布含 EM 先验/收缩导致的
        内部偏差，shift = median(logit θ̂_b) − logit θ̂，区间端点为
        sigmoid(quantile(logit θ̂_b) − shift)。保留 bootstrap 的散布与边界
        不对称性，同时把分布重新锚定在 θ̂ 上。
      - "both":      一次采样同时返回两种区间，
        返回 (se, lo, hi, lo_bc, hi_bc)。

    overdisp > 1 时用 Dirichlet-Multinomial 重采样注入过离散：
    浓度 ψ = (N − φ)/(φ − 1)，使 Var(Y_m) ≈ φ·N·p_m(1−p_m)，
    与 overdispersion_factor 的 Pearson 校正口径一致；ψ 非法时退化为多项式。
    """
    from .model import em_fit, class_probs, intensity_to_counts

    if rng is None:
        rng = np.random.default_rng()
    if em_kwargs is None:
        em_kwargs = {"init": "proportional", "alpha": 2.0, "min_abund": 1e-4}

    Y_arr = np.asarray(Y, dtype=float)
    T = len(theta_init)
    y_sum = float(Y_arr.sum())
    if y_sum <= 0:
        se = np.full(T, np.nan, dtype=float)
        lo = np.zeros(T, dtype=float)
        hi = np.ones(T, dtype=float)
        if method == "both":
            return se, lo, hi, lo.copy(), hi.copy()
        return se, lo, hi
    if y_sum < 1.0:
        Y_counts, _ = intensity_to_counts(Y_arr)
        N = max(int(Y_counts.sum()), 1)
    else:
        N = int(round(y_sum))
    p_hat = class_probs(theta_init, A, w)

    psi = None
    if overdisp > 1.0:
        psi = (N - overdisp) / (overdisp - 1.0)
        if not np.isfinite(psi) or psi <= 1e-6:
            psi = None

    thetas = np.zeros((n_boot, T))
    for b in range(n_boot):
        if psi is not None:
            g = rng.dirichlet(np.maximum(psi * p_hat, 1e-12))
            Y_b = rng.multinomial(N, g / g.sum()).astype(float)
        else:
            Y_b = rng.multinomial(N, p_hat).astype(float)
        theta_b = em_fit(Y_b, N_raw, w, init_theta=theta_init, **em_kwargs)
        thetas[b] = theta_b

    eps = 1e-12
    l_boot = np.log(np.clip(thetas, eps, 1 - eps) / np.clip(1 - thetas, eps, 1))
    l_hat = np.log(np.clip(theta_init, eps, 1 - eps) / np.clip(1 - theta_init, eps, 1))
    shift = np.median(l_boot, axis=0) - l_hat
    lo_bc = _sigmoid(np.percentile(l_boot, 100 * gamma / 2, axis=0) - shift)
    hi_bc = _sigmoid(np.percentile(l_boot, 100 * (1 - gamma / 2), axis=0) - shift)
    lo_bc, hi_bc = np.minimum(lo_bc, hi_bc), np.maximum(lo_bc, hi_bc)
    lo = np.percentile(thetas, 100 * gamma / 2, axis=0)
    hi = np.percentile(thetas, 100 * (1 - gamma / 2), axis=0)
    se = np.std(thetas, axis=0)
    if method == "bc_logit":
        return se, lo_bc, hi_bc
    if method == "both":
        return se, lo, hi, lo_bc, hi_bc
    return se, lo, hi
