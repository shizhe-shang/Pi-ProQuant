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
    T = len(theta)
    B = tangent_basis(T)
    J_tan = A @ jac_phi(theta, w) @ B
    sv = np.linalg.svd(J_tan, compute_uv=False)

    p = class_probs(theta, A, w)
    Jp = A @ jac_phi(theta, w)
    F = N * Jp.T @ np.diag(1.0 / np.maximum(p, 1e-300)) @ Jp
    F_tan = B.T @ F @ B
    ev = np.linalg.eigvalsh(F_tan)[::-1]

    return {
        "sigma_min": float(sv[-1]),
        "cond_J": float(min(sv[0] / max(sv[-1], 1e-300), 1e300)),
        "lambda_min": float(ev[-1]),
        "cond_F": float(min(ev[0] / max(ev[-1], 1e-300), 1e300)),
        "F_tan": F_tan,
        "B": B,
        "J_tan": J_tan,
        "p": p,
    }


def is_identifiable(metrics: dict, sigma_min_threshold: float = 1e-10) -> bool:
    """根据 σ_min(J_tan) 判断是否局部结构可识别。"""
    return metrics["sigma_min"] > sigma_min_threshold


def is_practically_identifiable(metrics: dict, N: float, threshold_per_N: float = 1e-3) -> bool:
    """根据 λ_min(F_tan)/N 判断是否实用可识别。"""
    return metrics["lambda_min"] / max(N, 1.0) > threshold_per_N
