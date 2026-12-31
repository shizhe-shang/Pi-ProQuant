"""simulate.py — 模拟数据生成器.

输入: peptide_map.tsv
输出: 模拟肽段强度矩阵与真实异构体丰度
"""

import csv
import math
import random
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from .equivalence import build_equivalence, EquivalenceConfig
from .model import class_probs


def load_peptide_map(path: Path):
    """加载 peptide_map.tsv，返回 dict: gene -> peptide -> list of isoform IDs."""
    gene_peptide_isoforms = defaultdict(lambda: defaultdict(set))
    with open(path, "r", encoding="utf-8") as fh:
        reader = csv.reader(fh, delimiter="\t")
        next(reader)
        for row in reader:
            if len(row) < 3:
                continue
            peptide = row[0]
            gene = row[1]
            if not gene or ";" in gene:
                # 跨基因共享肽段在旧版单行格式下无法拆分到各基因的 accession，跳过以免构造伪基因
                continue
            accs = [a for a in row[2].split(";") if a]
            for acc in accs:
                gene_peptide_isoforms[gene][peptide].add(acc)
    # 转回普通 dict
    return {g: {p: sorted(isos) for p, isos in peps.items()} for g, peps in gene_peptide_isoforms.items()}


def has_shared_peptides(peptide_to_isoforms: Dict[str, List[str]]) -> bool:
    """检查一个基因内是否存在共享肽段（映射到多个 isoform 的肽段）."""
    for isos in peptide_to_isoforms.values():
        if len(isos) > 1:
            return True
    return False


def count_shared_peptides(peptide_to_isoforms: Dict[str, List[str]]) -> int:
    return sum(1 for isos in peptide_to_isoforms.values() if len(isos) > 1)


def select_genes_with_shared(
    gene_peptide_isoforms: Dict[str, Dict[str, List[str]]],
    min_isoforms: int = 2,
    max_isoforms: int = 6,
    min_shared: int = 1,
    require_unique_per_isoform: bool = True,
    human_only: bool = True,
    n_genes: int = 200,
    rng: np.random.Generator = None,
) -> List[Tuple[str, Dict[str, List[str]], List[str]]]:
    """筛选满足条件的基因并随机采样.

    参数:
      require_unique_per_isoform: 是否要求每个 isoform 至少有一个 unique peptide
      human_only: 是否只选择 gene 名全为大写的人类基因

    返回: list of (gene, peptide_to_isoforms, isoforms)
    """
    if rng is None:
        rng = np.random.default_rng()
    candidates = []
    for gene, pep_to_isos in gene_peptide_isoforms.items():
        if human_only and not gene.isupper():
            continue
        isoforms = sorted(set(iso for isos in pep_to_isos.values() for iso in isos))
        if not (min_isoforms <= len(isoforms) <= max_isoforms):
            continue
        if not has_shared_peptides(pep_to_isos):
            continue
        if count_shared_peptides(pep_to_isos) < min_shared:
            continue
        if require_unique_per_isoform:
            iso_unique = {iso: False for iso in isoforms}
            for isos in pep_to_isos.values():
                if len(isos) == 1:
                    iso_unique[isos[0]] = True
            if not all(iso_unique.values()):
                continue
        candidates.append((gene, pep_to_isos, isoforms))

    if len(candidates) < n_genes:
        print(f"[warn] 只有 {len(candidates)} 个基因满足条件，少于 {n_genes}")
        n_genes = len(candidates)

    if n_genes >= len(candidates):
        return candidates
    indices = rng.choice(len(candidates), size=n_genes, replace=False)
    return [candidates[i] for i in indices]


def generate_truth(
    isoforms: List[str],
    scenario: str,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray]:
    """为一个基因生成真实异构体丰度 θ。

    scenario 选项:
    - one_const_one_diff: 一个恒定，另一个在两条件间变化
    - opposite: 两个反向变化（gene 总量不变）
    - same_direction: 同向等比变化
    - low_abundance: 一个低丰度 isoform 变化
    """
    T = len(isoforms)
    theta_A = np.zeros(T)
    theta_B = np.zeros(T)

    if scenario == "one_const_one_diff":
        # isoform 0 恒定占 60%，isoform 1 从 30% 变到 10%，其余均分
        theta_A[0] = 0.60
        theta_A[1] = 0.30
        theta_B[0] = 0.60
        theta_B[1] = 0.10
        if T > 2:
            rest_A = max(0.0, 1.0 - theta_A[:2].sum())
            rest_B = max(0.0, 1.0 - theta_B[:2].sum())
            theta_A[2:] = rest_A / (T - 2)
            theta_B[2:] = rest_B / (T - 2)

    elif scenario == "opposite":
        # isoform 0 与 isoform 1 反向变化，总量不变
        theta_A[0] = 0.50
        theta_A[1] = 0.30
        theta_B[0] = 0.30
        theta_B[1] = 0.50
        if T > 2:
            rest = (1.0 - 0.80) / (T - 2)
            theta_A[2:] = rest
            theta_B[2:] = rest

    elif scenario == "same_direction":
        # 同向等比变化：所有 isoform 同时乘以相同倍数再归一化
        base = np.ones(T)
        base = base / base.sum()
        theta_A = base
        theta_B = base * rng.uniform(0.5, 2.0, size=T)
        theta_B /= theta_B.sum()

    elif scenario == "low_abundance":
        # isoform 0 占 90%，isoform 1 低丰度 2% 变到 8%
        theta_A[0] = 0.90
        theta_A[1] = 0.02
        theta_B[0] = 0.90
        theta_B[1] = 0.08
        if T > 2:
            rest_A = max(0.0, 1.0 - theta_A[:2].sum())
            rest_B = max(0.0, 1.0 - theta_B[:2].sum())
            theta_A[2:] = rest_A / (T - 2)
            theta_B[2:] = rest_B / (T - 2)

    else:
        # 随机 Dirichlet
        theta_A = rng.dirichlet(np.ones(T))
        theta_B = rng.dirichlet(np.ones(T))

    # 抖动避免完全相等
    theta_A += 1e-6
    theta_A /= theta_A.sum()
    theta_B += 1e-6
    theta_B /= theta_B.sum()

    return theta_A, theta_B


def simulate_peptide_intensities(
    N_raw: np.ndarray,
    w: np.ndarray,
    theta: np.ndarray,
    N_total: int,
    cv: float,
    missing_rate: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """生成一个条件下等价类的肽段强度。

    模型: 先按 Multinomial(N_total, A·φ(θ)) 生成分配到等价类的计数，
    再对每类加 log-normal 噪声，最后按 missing_rate 随机置零。
    """
    A = N_raw / np.maximum(w, 1.0)[None, :]
    p = class_probs(theta, A, w)
    p = np.maximum(p, 0.0)
    p /= p.sum()
    Y = rng.multinomial(N_total, p).astype(float)

    # 加 log-normal 噪声
    if cv > 0:
        sigma = math.sqrt(math.log(1 + cv**2))
        noise = rng.lognormal(mean=-sigma**2 / 2, sigma=sigma, size=len(Y))
        Y *= noise

    # 缺失：按 missing_rate 随机将低丰度等价类置零，模拟 MNAR
    if missing_rate > 0:
        # 缺失概率与 log 强度负相关
        probs = missing_rate * (1.0 / (1.0 + np.exp(2.0 * (np.log1p(Y) - np.median(np.log1p(Y))))))
        missing = rng.random(len(Y)) < probs
        Y[missing] = 0.0

    return Y
