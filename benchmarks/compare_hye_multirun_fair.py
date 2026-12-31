#!/usr/bin/env python3
"""E1 对比：多 run HYE 半合成上 PepQuant vs IsoBayes 三种设置（base / +PEP / +完美TPM先验）。

口径与既有 HYE 对比（compare_with_isobayes.py / results_hye*）一致：
- MAE/RMSE 用 proteoform_quant.evaluate 的 log2 尺度定义（掩膜 est>0 且 truth>0）；
- 逐基因计算后取中位数；95% CI 覆盖率 = truth 落在区间内的 isoform 比例。
- PepQuant 在同一 sim_hye_multirun 肽段矩阵上重跑 EM + Wald 95% CI（过离散+t 修正）。

输出：external_tools/comparison_results/hye_multirun_fair_comparison.json
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from proteoform_quant import (
    EquivalenceConfig,
    build_equivalence,
    covariance_ci,
    em_fit,
    identifiability_metrics,
    intensity_to_counts,
    overdispersion_factor,
    mae as pq_mae,
    rmse as pq_rmse,
)

ET = Path(__file__).parent
OUT = ET / "comparison_results"


def run_pepquant_multirun():
    """PepQuant EM + Wald 95% CI on sim_hye_multirun peptide matrix.

    注意：等价类结构（N_raw/w）必须用完整 peptide_map_human.tsv 重建（与
    run_hye_multirun.py 一致），sim 矩阵只提供逐类强度——若只用矩阵中的
    代表肽段，w 全为 1，结果会与主实验不一致。
    """
    t0 = time.time()
    sim = pd.read_csv(ROOT / "sim_hye_multirun" / "sim_peptide_matrix.csv", sep="\t")
    sel_genes = set(sim["gene"].unique())
    # 类签名 -> 模拟强度（列 B）
    gene_class_y = {}
    for gene, sub in sim.groupby("gene"):
        gene_class_y[gene] = {}
        for _, r in sub.iterrows():
            key = tuple(sorted(r["isoforms"].split(";")))
            gene_class_y[gene][key] = gene_class_y[gene].get(key, 0.0) + float(r["B"])

    # 与 run_hye_multirun.py 完全一致地重建等价类结构：
    # 仅纳入 4 个 run 中观测到强度的人源肽段（peptide_intensity 键集合过滤 peptide_map）
    sys.path.insert(0, str(ROOT / "scripts"))
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "run_hye_multirun", ROOT / "scripts" / "run_hye_multirun.py")
    rhm = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rhm)
    peptide_intensity = rhm.load_hye_human_peptide_intensities(rhm.PEPTIDE_SUMMARIES)

    pep_map_path = ROOT / "matrices" / "peptide_map_human.tsv"
    if not pep_map_path.exists():
        pep_map_path = ROOT / "matrices" / "peptide_map.tsv"
    gene_pep_isos = {g: {} for g in sel_genes}
    with open(pep_map_path) as fh:
        fh.readline()
        for line in fh:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 3:
                continue
            pep, gene = parts[0], parts[1]
            if not gene or ";" in gene:
                continue
            accs = [a for a in parts[2].split(";") if a]
            if gene in sel_genes and pep in peptide_intensity and accs:
                gene_pep_isos[gene][pep] = accs

    rows = []
    for gene in sorted(sel_genes):
        pep_to_isos = gene_pep_isos[gene]
        iso_set = sorted({i for v in pep_to_isos.values() for i in v})
        if len(iso_set) < 2:
            continue
        peptides, N_raw, w, A, isoforms = build_equivalence(pep_to_isos, iso_set, EquivalenceConfig())
        Y = np.zeros(len(peptides))
        for m in range(len(peptides)):
            key = tuple(sorted([i for i, nz in zip(isoforms, N_raw[m]) if nz > 0]))
            Y[m] = gene_class_y[gene].get(key, 0.0)
        Y_counts, _ = intensity_to_counts(Y)

        theta = em_fit(Y_counts, N_raw, w, init="proportional", alpha=2.0, min_abund=1e-4)
        info = identifiability_metrics(theta, A, w, Y_counts.sum())
        phi_hat = overdispersion_factor(Y_counts, theta, A, w)
        dof = max(len(Y_counts) - len(isoforms), 1)
        _, _, lo95, hi95 = covariance_ci(theta, info, gamma=0.05, overdisp=phi_hat, dof=dof)
        for i, iso in enumerate(isoforms):
            rows.append({"gene": gene, "isoform": iso, "theta": theta[i],
                         "lo95": lo95[i], "hi95": hi95[i],
                         "identifiable": bool(info["sigma_min"] > 1e-10)})
    runtime = time.time() - t0
    return pd.DataFrame(rows), runtime


def method_metrics(df, est_col, lo_col=None, hi_col=None):
    """逐基因 log2 MAE/RMSE 中位 + pooled 95% CI 覆盖率（与既有 HYE 口径一致）。"""
    maes, rmses = [], []
    for gene, g in df.groupby("gene"):
        m = pq_mae(g[est_col].values, g["truth"].values)
        r = pq_rmse(g[est_col].values, g["truth"].values)
        if not np.isnan(m):
            maes.append(m)
        if not np.isnan(r):
            rmses.append(r)
    out = {
        "median_per_gene_log2_mae": float(np.median(maes)),
        "median_per_gene_log2_rmse": float(np.median(rmses)),
        "n_genes_eval": len(maes),
    }
    if lo_col is not None:
        out["coverage_95"] = float(((df[lo_col] <= df["truth"]) & (df["truth"] <= df[hi_col])).mean())
    return out


def main():
    truth = pd.read_csv(ROOT / "sim_hye_multirun" / "sim_truth.tsv", sep="\t")
    truth = truth[["gene", "isoform", "theta_B"]].rename(columns={"theta_B": "truth"})

    pq, pq_runtime = run_pepquant_multirun()
    m = pq.merge(truth, on=["gene", "isoform"], how="inner")

    res = {"n_genes": int(m["gene"].nunique()), "n_isoforms": int(len(m))}
    res["pepquant"] = method_metrics(m, "theta", "lo95", "hi95")
    res["pepquant"]["runtime_s"] = round(pq_runtime, 1)

    ib_dir = ET / "isobayes_hye_multirun_output"
    for setting in ["base", "pep", "tpm"]:
        ib = pd.read_csv(ib_dir / f"isobayes_hye_{setting}_normalized_isoform_results.tsv", sep="\t")
        ib = ib.rename(columns={"Gene": "gene", "Isoform": "isoform"})
        mm = m.merge(ib[["gene", "isoform", "Pi_norm", "Pi_norm_CI_LB", "Pi_norm_CI_UB"]],
                     on=["gene", "isoform"], how="inner")
        d = method_metrics(mm, "Pi_norm", "Pi_norm_CI_LB", "Pi_norm_CI_UB")
        d["n_common_isoforms"] = int(len(mm))
        d["runtime_s"] = float((ib_dir / f"runtime_{setting}.txt").read_text().split(":")[1].strip())
        res[f"isobayes_{setting}"] = d

    with open(OUT / "hye_multirun_fair_comparison.json", "w") as fh:
        json.dump(res, fh, indent=2, ensure_ascii=False)
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
