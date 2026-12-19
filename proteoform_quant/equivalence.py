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
from typing import Dict, List, Tuple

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


def _peptide_signature(peptide_to_isoforms: Dict[str, Tuple[str, ...]]) -> str:
    """把肽段→isoform 集合映射的 isoform 集合排序后用 ; 连接，作为等价类 key."""
    return ";".join(sorted(peptide_to_isoforms.keys()))


def build_equivalence(
    peptide_to_isoforms: Dict[str, List[str]],
    isoforms: List[str],
    config: EquivalenceConfig = None,
) -> Tuple[List[str], np.ndarray, np.ndarray, np.ndarray, List[str]]:
    """为单个基因/蛋白组构建等价类。

    参数:
      peptide_to_isoforms: dict, peptide -> list of isoform IDs（已去重）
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

    # 按 isoform 集合分等价类
    classes = {}
    for pep, isos in peptide_to_isoforms.items():
        key = tuple(sorted(isos))
        if key not in classes:
            classes[key] = {"peptides": [], "iso_set": set(isos)}
        classes[key]["peptides"].append(pep)

    M = len(classes)
    N_raw = np.zeros((M, T), dtype=float)
    peptides = []

    for idx, (iso_tuple, info) in enumerate(sorted(classes.items())):
        representative = min(info["peptides"])
        peptides.append(representative)
        for iso in iso_tuple:
            if iso in iso_to_idx:
                # N_raw[m,t] = 该等价类中属于 t 的肽段数
                N_raw[idx, iso_to_idx[iso]] = len(info["peptides"])

    w = N_raw.sum(axis=0)
    # 避免除零
    w_safe = np.where(w > 0, w, 1.0)
    A = N_raw / w_safe[None, :]

    return peptides, N_raw, w, A, isoforms
