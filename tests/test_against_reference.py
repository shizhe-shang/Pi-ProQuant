#!/usr/bin/env python3
"""test_against_reference.py — 验证 proteoform_quant 包与参考实现对拍."""

import numpy as np
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from proteoform_quant import (
    build_equivalence,
    EquivalenceConfig,
    em_fit,
    identifiability_metrics,
    covariance_ci,
)


def test_reference_case():
    """复现 quant_em_reference.py 的 3-proteoform 演示."""
    rng = np.random.default_rng(42)

    # 与参考实现完全相同的 N_raw
    N_raw = np.array([
        [8, 0, 0], [0, 8, 0], [0, 0, 8],
        [3, 3, 0], [0, 3, 3],
        [2, 2, 2],
    ], dtype=float)
    w = N_raw.sum(axis=0)
    A = N_raw / w
    theta_true = np.array([0.50, 0.35, 0.15])
    N = 100_000

    isoforms = ["P1", "P2", "P3"]
    peptides = ["u1", "u2", "u3", "s12", "s23", "s123"]
    peptide_to_isoforms = {
        "u1": ["P1"], "u2": ["P2"], "u3": ["P3"],
        "s12": ["P1", "P2"], "s23": ["P2", "P3"],
        "s123": ["P1", "P2", "P3"],
    }

    # 对拍测试使用与参考实现完全相同的 N_raw/w
    # 生成模拟观测
    p = A @ (w * theta_true / (w @ theta_true))
    Y = rng.multinomial(N, p / p.sum())

    # EM 估计（使用参考实现的 N_raw/w）
    theta_hat = em_fit(Y, N_raw, w)
    print("theta_true:", theta_true)
    print("theta_hat: ", np.round(theta_hat, 4))
    rmse = float(np.sqrt(np.mean((theta_hat - theta_true)**2)))
    print(f"RMSE: {rmse:.6f}")

    # 与参考实现对拍
    # 参考实现：theta_hat = [0.4975, 0.3525, 0.15]
    ref_theta_hat = np.array([0.4975, 0.3525, 0.15])
    assert np.allclose(theta_hat, ref_theta_hat, atol=1e-3), (
        f"theta_hat {theta_hat} differs from reference {ref_theta_hat}"
    )
    assert rmse < 0.01, f"RMSE too large: {rmse}"

    # 不确定度
    info = identifiability_metrics(theta_hat, A, w, N)
    _, se, lo, hi = covariance_ci(theta_hat, info, gamma=0.10)
    print(f"sigma_min: {info['sigma_min']:.4f}")
    print(f"90% CI: [{lo}, {hi}]")
    print(f"SE: {se}")

    # 覆盖率验证
    reps = 300
    cover = np.zeros(3)
    rmse_list = []
    for _ in range(reps):
        Yr = rng.multinomial(N, p / p.sum())
        thr = em_fit(Yr, N_raw, w)
        infor = identifiability_metrics(thr, A, w, N)
        _, _, lor, hir = covariance_ci(thr, infor, gamma=0.10)
        cover += (lor <= theta_true) & (theta_true <= hir)
        rmse_list.append(float(np.sqrt(np.mean((thr - theta_true)**2))))

    print(f"\nCoverage: {np.round(cover / reps, 3)} (nominal 0.90)")
    print(f"Mean RMSE: {np.mean(rmse_list):.6f}")

    # 退化构造
    N_deg = np.array([[8, 8, 0], [3, 3, 0], [0, 0, 10]], dtype=float)
    w_deg = N_deg.sum(axis=0)
    A_deg = N_deg / w_deg
    info_deg = identifiability_metrics(np.array([0.4, 0.4, 0.2]), A_deg, w_deg, N)
    print(f"\nDegenerate sigma_min: {info_deg['sigma_min']:.2e}")
    assert info_deg['sigma_min'] < 1e-10, "Degenerate case should have sigma_min ~ 0"

    print("\n[PASS] All checks passed.")


if __name__ == "__main__":
    test_reference_case()
