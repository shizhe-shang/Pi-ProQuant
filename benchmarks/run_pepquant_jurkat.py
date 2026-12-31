#!/usr/bin/env python3
"""在 IsoBayes 自带 Jurkat 示例数据（Chymotrypsin 子集）上运行 PepQuant EM。

输入口径与 IsoBayes 保持一致：
- 肽段集合 = AllPeptides.psmtsv 中 Target 行（Base Sequence -> Protein Accession 的 EC）。
- 肽段强度 = AllQuantifiedPeptides.tsv 6 个 Intensity_ 馏分列 rowSums；
  未匹配到强度的序列置 0（同 IsoBayes build_intensity.R）。
- PepQuant 仅使用 Y>0 的肽段（Y=0 肽段对 EM 无信息）。
- 基因筛选与 HYE 主实验一致：>=2 个观测到肽段的 isoform、>=1 共享肽段、>=1 unique 肽段。
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from proteoform_quant import (
    EquivalenceConfig,
    aggregate_class_intensities,
    build_equivalence,
    covariance_ci,
    em_fit,
    identifiability_metrics,
    intensity_to_counts,
    overdispersion_factor,
)

EXT = Path(__file__).parent / "isobayes_repo" / "inst" / "extdata"
OUT = Path(__file__).parent / "pepquant_jurkat_output"
OUT.mkdir(exist_ok=True)

t0 = time.time()

# 1. psmtsv: Base Sequence -> isoform 集合（Target only）
psm = pd.read_csv(EXT / "AllPeptides.psmtsv", sep="\t")
psm = psm[psm["Decoy/Contaminant/Target"] == "T"]
n_dup = psm["Base Sequence"].duplicated().sum()
seq2isos = (
    psm.groupby("Base Sequence")["Protein Accession"]
    .first()  # 同一序列的 EC 注释应一致；若有重复行取第一条（下方报告重复数）
    .to_dict()
)

# 2. 强度：6 馏分求和（与 IsoBayes build_intensity.R 一致）
inten = pd.read_csv(EXT / "AllQuantifiedPeptides.tsv", sep="\t")
icol = [c for c in inten.columns if c.startswith("Intensity_")]
seq2y = dict(zip(inten["Base Sequence"], inten[icol].sum(axis=1)))

# 3. isoform -> gene
mmap = pd.read_csv(EXT / "map_iso_gene.csv", header=None, names=["isoform", "gene"])
iso2gene = dict(zip(mmap["isoform"], mmap["gene"]))

# 4. 组装每基因的肽段字典（仅 Y>0）
genes = {}
n_unmapped = 0
for seq, acc in seq2isos.items():
    y = seq2y.get(seq, 0.0)
    if y <= 0:
        continue
    by_gene = {}
    for a in str(acc).split("|"):
        if a in iso2gene:
            by_gene.setdefault(iso2gene[a], []).append(a)
    if not by_gene:
        n_unmapped += 1
        continue
    for gene, isos in by_gene.items():
        genes.setdefault(gene, {})[seq] = {"isos": sorted(set(isos)), "y": y}

# 5. 基因筛选：>=2 isoform、>=1 共享、>=1 unique（与 HYE 一致）
rows = []
stats = {"genes_total": len(genes), "genes_selected": 0, "n_dup_psm_rows": int(n_dup),
         "peptides_unmapped": n_unmapped}
for gene, pepdict in sorted(genes.items()):
    iso_set = sorted({i for v in pepdict.values() for i in v["isos"]})
    if len(iso_set) < 2:
        continue
    n_shared = sum(1 for v in pepdict.values() if len(v["isos"]) > 1)
    n_unique = sum(1 for v in pepdict.values() if len(v["isos"]) == 1)
    if n_shared == 0 or n_unique == 0:
        continue
    stats["genes_selected"] += 1

    pep_to_isos = {p: v["isos"] for p, v in pepdict.items()}
    peptides, N_raw, w, A, isoforms = build_equivalence(
        pep_to_isos, iso_set, EquivalenceConfig()
    )
    Y = aggregate_class_intensities(
        pep_to_isos, {p: v["y"] for p, v in pepdict.items()}, isoforms, N_raw
    )
    Y_counts, _ = intensity_to_counts(Y)

    theta = em_fit(Y_counts, N_raw, w, init="proportional", alpha=2.0, min_abund=1e-4)
    info = identifiability_metrics(theta, A, w, Y_counts.sum())
    phi_hat = overdispersion_factor(Y_counts, theta, A, w)
    dof = max(len(Y_counts) - len(isoforms), 1)
    _, _, lo95, hi95 = covariance_ci(theta, info, gamma=0.05, overdisp=phi_hat, dof=dof)
    identifiable = bool(info["sigma_min"] > 1e-10)
    for i, iso in enumerate(isoforms):
        rows.append({
            "gene": gene, "isoform": iso, "theta": theta[i],
            "lo95": lo95[i], "hi95": hi95[i],
            "sigma_min": info["sigma_min"], "identifiable": identifiable,
            "n_peptides": len(pepdict), "n_shared": n_shared,
            "Y_total": float(Y.sum()),
        })

runtime = time.time() - t0
df = pd.DataFrame(rows)
df.to_csv(OUT / "pepquant_jurkat_abundance.tsv", sep="\t", index=False)
with open(OUT / "runtime.txt", "w") as fh:
    fh.write(f"runtime_seconds: {runtime:.1f}\n")

print(f"psmtsv Target 行: {len(psm)}（重复序列行 {n_dup}）；未映射肽段: {n_unmapped}")
print(f"基因总数: {stats['genes_total']}；入选（>=2 iso, >=1 共享, >=1 unique）: {stats['genes_selected']}")
print(f"输出 isoform 记录: {len(df)}；可识别基因: {df.groupby('gene')['identifiable'].first().sum()}/{stats['genes_selected']}")
print(f"PepQuant 运行时间: {runtime:.1f}s -> {OUT}")
