"""equivalence.py — 肽段→等价类聚合，构建 N_raw 矩阵与 w.

一个基因（或 protein_group）内，把映射到相同 proteoform 集合的肽段归为一个
等价类。输出：
- peptides: 等价类代表的 stripped peptide 序列列表
- N_raw: M×T 矩阵，N_raw[m,t] = 等价类 m 中属于 proteoform t 的肽段数
- w: T 维向量，w[t] = proteoform t 的可观测肽段总数
- A: M×T 聚合矩阵，A = N_raw / w（按列）
- isoforms: proteoform ID 列表
"""

from dataclasses import dataclass
from typing import Dict, List, Mapping, Tuple

import numpy as np


@dataclass
class EquivalenceConfig:
    """等价类构建参数。A 矩阵构建参数必须集中在此，并随结果落盘。"""

    min_len: int = 7
    max_len: int = 35
    max_missed: int = 1
    enzyme_regex: str = r"(?<=[KR])"
    weight_by_detectability: bool = False  # 若 True，w 按可检测性加权

    def to_dict(self):
        return {
            "min_len": self.min_len,
            "max_len": self.max_len,
            "max_missed": self.max_missed,
            "enzyme_regex": self.enzyme_regex,
            "weight_by_detectability": self.weight_by_detectability,
        }


def build_equivalence(
    peptide_to_isoforms: Dict[str, List[str]],
    isoforms: List[str],
    config: EquivalenceConfig = None,
) -> Tuple[List[str], np.ndarray, np.ndarray, np.ndarray, List[str]]:
    """为单个基因/蛋白组构建等价类。

    参数:
      peptide_to_isoforms: dict, peptide -> list of isoform IDs
      isoforms: 该基因所有候选 isoform ID 列表，决定 T 与列顺序
      config: 等价类构建配置（目前仅用于记录，酶切已在 peptide_map 阶段完成）

    返回:
      peptides: M 个等价类代表的肽段序列（取类内字典序最小）
      N_raw: M×T 矩阵
      w: T 维向量
      A: M×T 聚合矩阵
      isoforms: 列顺序对应的 isoform ID 列表
    """
    if config is None:
        config = EquivalenceConfig()

    iso_to_idx = {iso: i for i, iso in enumerate(isoforms)}
    T = len(isoforms)

    # 按基因内去重后的 isoform 集合分等价类
    classes = {}
    for pep, isos in peptide_to_isoforms.items():
        key = tuple(sorted({iso for iso in isos if iso in iso_to_idx}))
        if not key:
            continue
        if key not in classes:
            classes[key] = {"peptides": [], "iso_set": set(key)}
        classes[key]["peptides"].append(pep)

    M = len(classes)
    N_raw = np.zeros((M, T), dtype=float)
    peptides = []

    for idx, (iso_tuple, info) in enumerate(sorted(classes.items())):
        representative = min(info["peptides"])
        peptides.append(representative)
        for iso in iso_tuple:
            # N_raw[m,t] = 该等价类中属于 t 的肽段数
            N_raw[idx, iso_to_idx[iso]] = len(info["peptides"])

    w = N_raw.sum(axis=0)
    # 避免除零
    w_safe = np.where(w > 0, w, 1.0)
    A = N_raw / w_safe[None, :]

    return peptides, N_raw, w, A, isoforms


def aggregate_class_intensities(
    peptide_to_isoforms: Mapping[str, List[str]],
    peptide_intensities: Mapping[str, float],
    isoforms: List[str],
    N_raw: np.ndarray,
) -> np.ndarray:
    """将等价类内全部肽段的强度求和，对齐 N_raw 的行顺序。"""
    iso_set = set(isoforms)
    sig_totals: Dict[Tuple[str, ...], float] = {}
    for pep, isos in peptide_to_isoforms.items():
        key = tuple(sorted({iso for iso in isos if iso in iso_set}))
        if not key:
            continue
        sig_totals[key] = sig_totals.get(key, 0.0) + float(peptide_intensities.get(pep, 0.0))

    Y = np.zeros(N_raw.shape[0], dtype=float)
    for m in range(N_raw.shape[0]):
        key = tuple(sorted(isoforms[t] for t in np.flatnonzero(N_raw[m])))
        Y[m] = sig_totals.get(key, 0.0)
    return Y
