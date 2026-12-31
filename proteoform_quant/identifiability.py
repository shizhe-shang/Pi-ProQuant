"""identifiability.py — 结构可识别性与实用可识别性指标.

核心量：
- J_tan = A · J_φ(θ) · B
- F_tan = BᵀF(θ)B
- σ_min(J_tan), λ_min(F_tan), 条件数
"""

import numpy as np

from .model import jac_phi, class_probs, tangent_basis


def identifiability_metrics(theta: np.ndarray, A: np.ndarray, w: np.ndarray, N: float):
    """返回可识别性与信息指标字典。"""
    theta = np.asarray(theta, dtype=float)
    A = np.asarray(A, dtype=float)
    w = np.asarray(w, dtype=float)
    T = len(theta)
    M = A.shape[0] if A.ndim == 2 else 0
    B = tangent_basis(T)
    p = class_probs(theta, A, w)

    if T <= 1:
        has_obs = M > 0 and T == 1 and bool(np.any(w > 0))
        return {
            "sigma_min": 1.0 if has_obs else 0.0,
            "cond_J": 1.0 if has_obs else 1e300,
            "lambda_min": 0.0,
            "cond_F": 1.0 if has_obs else 1e300,
            "singular_values": np.array([], dtype=float),
            "n_tangent": 0,
            "F_tan": np.zeros((0, 0), dtype=float),
            "B": B,
            "J_tan": np.zeros((M, 0), dtype=float),
            "p": p,
        }

    J_tan = A @ jac_phi(theta, w) @ B
    sv_raw = np.linalg.svd(J_tan, compute_uv=False) if J_tan.size > 0 else np.array([], dtype=float)
    n_tan = T - 1
    if len(sv_raw) < n_tan:
        sv = np.pad(sv_raw, (0, n_tan - len(sv_raw)), constant_values=0.0)
    else:
        sv = sv_raw[:n_tan]

    Jp = A @ jac_phi(theta, w)
    if M > 0:
        F = float(N) * Jp.T @ np.diag(1.0 / np.maximum(p, 1e-300)) @ Jp
        F_tan = B.T @ F @ B
    else:
        F_tan = np.zeros((n_tan, n_tan), dtype=float)
    ev = np.linalg.eigvalsh(F_tan)[::-1]

    sigma_min = float(sv[-1])
    cond_J = float(min(sv[0] / max(sigma_min, 1e-300), 1e300)) if sv[0] > 0 else 1e300
    lambda_min = float(ev[-1])
    cond_F = float(min(ev[0] / max(lambda_min, 1e-300), 1e300)) if ev[0] > 0 else 1e300

    return {
        "sigma_min": sigma_min,
        "cond_J": cond_J,
        "lambda_min": lambda_min,
        "cond_F": cond_F,
        "singular_values": sv,
        "n_tangent": n_tan,
        "F_tan": F_tan,
        "B": B,
        "J_tan": J_tan,
        "p": p,
    }


def is_identifiable(metrics: dict, sigma_min_threshold: float = 1e-10) -> bool:
    """根据受限 Jacobian 奇异值秩条件判断是否局部结构可识别（需 T-1 个奇异值大于阈值）。"""
    if "singular_values" in metrics and "n_tangent" in metrics:
        n_tan = int(metrics["n_tangent"])
        if n_tan == 0:
            return bool(metrics["sigma_min"] > sigma_min_threshold)
        sv = np.asarray(metrics["singular_values"], dtype=float)
        return int(np.sum(sv > sigma_min_threshold)) == n_tan
    return bool(metrics["sigma_min"] > sigma_min_threshold)


def is_practically_identifiable(metrics: dict, N: float, threshold_per_N: float = 1e-3) -> bool:
    """根据 λ_min(F_tan)/N 判断是否实用可识别。"""
    if metrics.get("n_tangent", 1) == 0:
        return is_identifiable(metrics) and N > 0
    return metrics["lambda_min"] / max(N, 1.0) > threshold_per_N
