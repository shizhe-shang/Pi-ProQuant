#!/usr/bin/env python3
"""在 IsoBayes figshare 完整数据（Jurkat / WTC-11 全蛋白酶合并）上运行 PepQuant EM。

输入：external_tools/figshare_full_input/{cell}_pooled_peptides.tsv（由 prepare_figshare_full.py 生成）
口径与既有 Jurkat/HCC 分析一致：
- 仅用 Y>0 肽段；基因筛选：>=2 个观测到肽段的 isoform、>=1 共享肽段、>=1 unique 肽段。
- EM（Dirichlet alpha=2, min_abund=1e-4）+ 可识别性 + Wald 95% CI（Pearson 过离散 + t 修正）。

输出：external_tools/pepquant_figshare_output/pepquant_{cell}_abundance.tsv、runtime_{cell}.txt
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

INP = Path(__file__).parent / "figshare_full_input"
OUT = Path(__file__).parent / "pepquant_figshare_output"
OUT.mkdir(exist_ok=True)


def run_cell(cell: str):
    t0 = time.time()
    pep = pd.read_csv(INP / f"{cell}_pooled_peptides.tsv", sep="\t")
    mmap = pd.read_csv(INP / f"{cell}_map_iso_gene.csv", header=None, names=["isoform", "gene"])
    iso2gene = dict(zip(mmap["isoform"], mmap["gene"]))

    # 组装每基因的肽段字典（仅 Y>0）
    genes = {}
    for seq, ec, y in pep[["sequence", "EC", "Y"]].itertuples(index=False):
        if y <= 0:
            continue
        by_gene = {}
        for a in str(ec).split("|"):
            if a in iso2gene:
                by_gene.setdefault(iso2gene[a], []).append(a)
        for gene, isos in by_gene.items():
            genes.setdefault(gene, {})[seq] = {"isos": sorted(set(isos)), "y": y}

    rows = []
    n_sel = 0
    for gene, pepdict in sorted(genes.items()):
        iso_set = sorted({i for v in pepdict.values() for i in v["isos"]})
        if len(iso_set) < 2:
            continue
        n_shared = sum(1 for v in pepdict.values() if len(v["isos"]) > 1)
        n_unique = sum(1 for v in pepdict.values() if len(v["isos"]) == 1)
        if n_shared == 0 or n_unique == 0:
            continue
        n_sel += 1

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
    df.to_csv(OUT / f"pepquant_{cell}_abundance.tsv", sep="\t", index=False)
    with open(OUT / f"runtime_{cell}.txt", "w") as fh:
        fh.write(f"runtime_seconds: {runtime:.1f}\n")
    n_ident = int(df.groupby("gene")["identifiable"].first().sum())
    print(f"[{cell}] 基因总数: {len(genes)}；入选: {n_sel}；isoform 记录: {len(df)}；"
          f"可识别: {n_ident}/{n_sel}；运行 {runtime:.1f}s", flush=True)


if __name__ == "__main__":
    for cell in ["jurkat", "wtc11"]:
        run_cell(cell)
    print(f"输出 -> {OUT}")
