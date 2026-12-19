"""evaluate.py — 评估指标：RMSE、MAE、覆盖率、校准图."""

import math
from typing import Dict, List

import numpy as np


def rmse(estimates: np.ndarray, truth: np.ndarray) -> float:
    """log2 尺度 RMSE（估计与真值都已为比例 θ）."""
    mask = (estimates > 0) & (truth > 0)
    if not mask.any():
        return float("nan")
    errors = np.log2(estimates[mask]) - np.log2(truth[mask])
    return float(np.sqrt(np.mean(errors**2)))


def mae(estimates: np.ndarray, truth: np.ndarray) -> float:
    mask = (estimates > 0) & (truth > 0)
    if not mask.any():
        return float("nan")
    errors = np.abs(np.log2(estimates[mask]) - np.log2(truth[mask]))
    return float(np.mean(errors))


def max_abs_log2_error(estimates: np.ndarray, truth: np.ndarray) -> float:
    mask = (estimates > 0) & (truth > 0)
    if not mask.any():
        return float("nan")
    errors = np.abs(np.log2(estimates[mask]) - np.log2(truth[mask]))
    return float(np.max(errors))


def coverage(theta_hat: np.ndarray, lo: np.ndarray, hi: np.ndarray, theta_true: np.ndarray) -> float:
    """计算 θ 各维度上真实值落在 CI 内的比例."""
    covered = (lo <= theta_true) & (theta_true <= hi)
    # 忽略 NaN
    valid = ~(np.isnan(theta_hat) | np.isnan(lo) | np.isnan(hi) | np.isnan(theta_true))
    if not valid.any():
        return float("nan")
    return float(np.mean(covered[valid]))


def summarize(
    results: List[Dict],
    key_est: str = "em_like",
) -> Dict:
    """汇总多基因结果.

    results: list of dict，每个 dict 至少含 `truth`、`estimate`、`method` 等
    key_est: 要汇总的方法名
    """
    records = [r for r in results if r.get("method") == key_est]
    if not records:
        return {}

    rmse_vals = [r["rmse"] for r in records if not math.isnan(r.get("rmse", float("nan")))]
    mae_vals = [r["mae"] for r in records if not math.isnan(r.get("mae", float("nan")))]
    cov_vals = [r["coverage"] for r in records if not math.isnan(r.get("coverage", float("nan")))]

    return {
        "n": len(records),
        "rmse_mean": float(np.mean(rmse_vals)) if rmse_vals else float("nan"),
        "rmse_median": float(np.median(rmse_vals)) if rmse_vals else float("nan"),
        "mae_mean": float(np.mean(mae_vals)) if mae_vals else float("nan"),
        "mae_median": float(np.median(mae_vals)) if mae_vals else float("nan"),
        "coverage_mean": float(np.mean(cov_vals)) if cov_vals else float("nan"),
    }
