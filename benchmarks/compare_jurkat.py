#!/usr/bin/env python3
"""Jurkat 数据集上 PepQuant vs IsoBayes（含/不含 TPM 先验）对比指标。

对比维度：
1. 共同 (gene, isoform) 上 PepQuant theta vs IsoBayes Pi_norm 的 Pearson/Spearman 相关与 log2 差异。
2. 两方法估计与 kallisto TPM（基因内归一化）的一致性。
3. IsoBayes Prob_present 与 PepQuant 可识别性标记的关系。
4. 95% 区间重叠率。
5. 运行时间。
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ET = Path(__file__).parent
OUT = ET / "comparison_results"
OUT.mkdir(exist_ok=True)

pq = pd.read_csv(ET / "pepquant_jurkat_output" / "pepquant_jurkat_abundance.tsv", sep="\t")
ib_no = pd.read_csv(ET / "isobayes_jurkat_output" / "isobayes_jurkat_notpm_normalized_isoform_results.tsv", sep="\t")
ib_tp = pd.read_csv(ET / "isobayes_jurkat_output" / "isobayes_jurkat_withtpm_normalized_isoform_results.tsv", sep="\t")
ib_no_full = pd.read_csv(ET / "isobayes_jurkat_output" / "isobayes_jurkat_notpm_isoform_results.tsv", sep="\t")
tpm = pd.read_csv(ET / "isobayes_repo" / "inst" / "extdata" / "jurkat_isoform_kallisto.tsv", sep="\t")

def prep_ib(df, val, lo, hi):
    d = df.rename(columns={"Gene": "gene", "Isoform": "isoform",
                           val: "pi", lo: "ib_lo", hi: "ib_hi"})
    return d[["gene", "isoform", "pi", "ib_lo", "ib_hi"]]

m = pq.merge(prep_ib(ib_no, "Pi_norm", "Pi_norm_CI_LB", "Pi_norm_CI_UB"),
             on=["gene", "isoform"], how="inner")
m = m.merge(prep_ib(ib_tp, "Pi_norm", "Pi_norm_CI_LB", "Pi_norm_CI_UB"),
            on=["gene", "isoform"], how="inner", suffixes=("", "_tpm"))
m = m.merge(ib_no_full[["Gene", "Isoform", "Prob_present"]]
            .rename(columns={"Gene": "gene", "Isoform": "isoform"}),
            on=["gene", "isoform"], how="left")

# TPM 基因内归一化
t = tpm.copy()
t["tpm_norm"] = t["tpm"] / t.groupby("gene")["tpm"].transform("sum")
m = m.merge(t[["isoname", "tpm_norm"]].rename(columns={"isoname": "isoform"}),
            on="isoform", how="left")

res = {
    "n_genes_pepquant": int(pq["gene"].nunique()),
    "n_isoforms_pepquant": int(len(pq)),
    "n_common_isoforms": int(len(m)),
    "n_common_genes": int(m["gene"].nunique()),
}

eps = 1e-6
for tag, col in [("isobayes_notpm", "pi"), ("isobayes_withtpm", "pi_tpm")]:
    x, y = m["theta"].values, m[col].values
    res[tag] = {
        "pearson_r": float(stats.pearsonr(x, y)[0]),
        "spearman_r": float(stats.spearmanr(x, y)[0]),
        "median_abs_log2_diff": float(np.median(np.abs(np.log2((x + eps) / (y + eps))))),
    }
    # per-gene Spearman（>=3 isoform 的基因）
    per_gene = []
    for g, sub in m.groupby("gene"):
        if len(sub) >= 3:
            per_gene.append(stats.spearmanr(sub["theta"], sub[col])[0])
    res[tag]["median_per_gene_spearman"] = float(np.nanmedian(per_gene)) if per_gene else None
    res[tag]["n_genes_spearman"] = len(per_gene)
    # 丰度过滤子集（max(theta, pi) > 0.05）
    ab = m[(m["theta"] > 0.05) | (m[col] > 0.05)]
    res[tag]["abundant_subset"] = {
        "n_isoforms": int(len(ab)),
        "pearson_r": float(stats.pearsonr(ab["theta"], ab[col])[0]),
        "spearman_r": float(stats.spearmanr(ab["theta"], ab[col])[0]),
        "median_abs_log2_diff": float(np.median(np.abs(np.log2((ab["theta"] + eps) / (ab[col] + eps))))),
    }

# 与 TPM 的一致性（有 TPM 的 isoform 子集）
sub = m.dropna(subset=["tpm_norm"])
res["tpm_reference"] = {
    "n_isoforms_with_tpm": int(len(sub)),
    "pepquant_spearman": float(stats.spearmanr(sub["theta"], sub["tpm_norm"])[0]),
    "isobayes_notpm_spearman": float(stats.spearmanr(sub["pi"], sub["tpm_norm"])[0]),
    "isobayes_withtpm_spearman": float(stats.spearmanr(sub["pi_tpm"], sub["tpm_norm"])[0]),
    "pepquant_pearson": float(stats.pearsonr(sub["theta"], sub["tpm_norm"])[0]),
    "isobayes_notpm_pearson": float(stats.pearsonr(sub["pi"], sub["tpm_norm"])[0]),
    "isobayes_withtpm_pearson": float(stats.pearsonr(sub["pi_tpm"], sub["tpm_norm"])[0]),
}

# 95% CI 重叠率（PepQuant Wald 95% vs IsoBayes 95% HPD）
overlap = ((m["lo95"] <= m["ib_hi"]) & (m["ib_lo"] <= m["hi95"])).mean()
res["ci_overlap_rate_notpm"] = float(overlap)

# Prob_present vs 可识别性
res["prob_present_by_identifiable"] = {
    "identifiable_median_prob": float(m.loc[m["identifiable"], "Prob_present"].median()),
    "nonidentifiable_median_prob": float(m.loc[~m["identifiable"], "Prob_present"].median()),
}

# 运行时间
rt_ib = (ET / "isobayes_jurkat_output" / "runtime_notpm.txt").read_text().split(":")[1].strip()
rt_ib_tpm = (ET / "isobayes_jurkat_output" / "runtime_withtpm.txt").read_text().split(":")[1].strip()
rt_pq = (ET / "pepquant_jurkat_output" / "runtime.txt").read_text().split(":")[1].strip()
res["runtime_seconds"] = {"pepquant": float(rt_pq), "isobayes_notpm": float(rt_ib),
                          "isobayes_withtpm": float(rt_ib_tpm)}

m.to_csv(OUT / "jurkat_pepquant_vs_isobayes_per_isoform.tsv", sep="\t", index=False)
with open(OUT / "jurkat_pepquant_vs_isobayes.json", "w") as fh:
    json.dump(res, fh, indent=2, ensure_ascii=False)

print(json.dumps(res, indent=2, ensure_ascii=False))
