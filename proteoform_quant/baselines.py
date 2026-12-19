"""baselines.py — unique-only 与 proportional 基线方法."""

import numpy as np


def unique_only(Y: np.ndarray, N_raw: np.ndarray, w: np.ndarray) -> np.ndarray:
    """仅使用独特肽段等价类估计 θ。

    对 unique 等价类（只映射到一个 isoform），直接按该类强度 / w_t 归一化。
    """
    T = N_raw.shape[1]
    c = np.zeros(T)
    for m in range(len(Y)):
        # 检查是否 unique：只有一列非零
        non_zero = np.where(N_raw[m, :] > 0)[0]
        if len(non_zero) == 1:
            t = non_zero[0]
            c[t] += Y[m]
    theta = np.zeros(T)
    for t in range(T):
        if w[t] > 0:
            theta[t] = c[t] / w[t]
    total = theta.sum()
    if total > 0:
        theta /= total
    else:
        theta = np.ones(T) / T
    return theta


def proportional(Y: np.ndarray, N_raw: np.ndarray, w: np.ndarray) -> np.ndarray:
    """共享肽段按 unique 肽段估计比例分配；无 unique 时均分。"""
    theta_unique = unique_only(Y, N_raw, w)
    prop = theta_unique.copy()
    if prop.sum() == 0:
        prop = np.ones(len(prop)) / len(prop)

    T = N_raw.shape[1]
    c = np.zeros(T)
    for m in range(len(Y)):
        containing = np.where(N_raw[m, :] > 0)[0]
        if len(containing) == 0:
            continue
        prop_sum = prop[containing].sum()
        if prop_sum == 0:
            share = Y[m] / len(containing)
            for t in containing:
                c[t] += share
        else:
            for t in containing:
                c[t] += Y[m] * prop[t] / prop_sum
    theta = np.zeros(T)
    for t in range(T):
        if w[t] > 0:
            theta[t] = c[t] / w[t]
    total = theta.sum()
    if total > 0:
        theta /= total
    else:
        theta = np.ones(T) / T
    return theta
