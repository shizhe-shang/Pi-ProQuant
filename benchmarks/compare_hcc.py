#!/usr/bin/env python3
"""HCC Label_free 数据集三方对比：PepQuant vs IsoBayes vs SEPepQuant。

1. PepQuant vs IsoBayes：共同 (gene, isoform) 上 theta vs Pi_norm 的相关、log2 差、CI 重叠、运行时间。
2. SEPepQuant：SEPEP 类别计数（idx 后缀 _C1.._C5）；单基因 SEPEP 的基因总量 vs PepQuant 基因总量的 log2 相关。
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ET = Path(__file__).parent
OUT = ET / "comparison_results"
OUT.mkdir(exist_ok=True)

pq = pd.read_csv(ET / "pepquant_hcc_output" / "pepquant_hcc_abundance.tsv", sep="\t")
ib = pd.read_csv(ET / "isobayes_hcc_output" / "isobayes_hcc_normalized_isoform_results.tsv", sep="\t")
ib = ib.rename(columns={"Gene": "gene", "Isoform": "isoform", "Pi_norm": "pi",
                        "Pi_norm_CI_LB": "ib_lo", "Pi_norm_CI_UB": "ib_hi"})

m = pq.merge(ib[["gene", "isoform", "pi", "ib_lo", "ib_hi"]],
             on=["gene", "isoform"], how="inner")

res = {
    "n_genes_pepquant": int(pq["gene"].nunique()),
    "n_isoforms_pepquant": int(len(pq)),
    "n_common_isoforms": int(len(m)),
    "n_common_genes": int(m["gene"].nunique()),
}

eps = 1e-6
x, y = m["theta"].values, m["pi"].values
res["pepquant_vs_isobayes"] = {
    "pearson_r": float(stats.pearsonr(x, y)[0]),
    "spearman_r": float(stats.spearmanr(x, y)[0]),
    "median_abs_log2_diff": float(np.median(np.abs(np.log2((x + eps) / (y + eps))))),
}
per_gene = [stats.spearmanr(sub["theta"], sub["pi"])[0]
            for _, sub in m.groupby("gene") if len(sub) >= 3]
res["pepquant_vs_isobayes"]["median_per_gene_spearman"] = float(np.nanmedian(per_gene))
res["pepquant_vs_isobayes"]["n_genes_spearman"] = len(per_gene)
# 丰度过滤子集（max(theta, pi) > 0.05），避免边界近零估计主导 log2 差
ab = m[(m["theta"] > 0.05) | (m["pi"] > 0.05)]
res["pepquant_vs_isobayes_abundant"] = {
    "n_isoforms": int(len(ab)),
    "pearson_r": float(stats.pearsonr(ab["theta"], ab["pi"])[0]),
    "spearman_r": float(stats.spearmanr(ab["theta"], ab["pi"])[0]),
    "median_abs_log2_diff": float(np.median(np.abs(np.log2((ab["theta"] + eps) / (ab["pi"] + eps))))),
}
res["ci_overlap_rate"] = float(((m["lo95"] <= m["ib_hi"]) & (m["ib_lo"] <= m["hi95"])).mean())

rt_ib = float((ET / "isobayes_hcc_output" / "runtime.txt").read_text().split(":")[1].strip())
rt_pq = float((ET / "pepquant_hcc_output" / "runtime.txt").read_text().split(":")[1].strip())
res["runtime_seconds"] = {"pepquant": rt_pq, "isobayes": rt_ib}

# ---------- SEPepQuant ----------
sq = pd.read_csv(ET / "sepepquant_hcc_output" / "sepep_quant_matrix.txt", sep="\t")
sq["class"] = sq["idx"].str.extract(r"_(C\d)$")
class_counts = sq["class"].value_counts().to_dict()
res["sepepquant"] = {"n_sepep": int(len(sq)),
                     "class_counts": {k: int(v) for k, v in sorted(class_counts.items())}}

# 单基因 SEPEP 的基因总量 vs PepQuant 基因总量（肽段强度和，3 样本合计）
sq["gene"] = sq["idx"].str.replace(r"_SEPEP\.\d+_C\d$", "", regex=True)
single = sq[sq["class"].isin(["C1", "C2", "C3", "C4"])].copy()
icol = [c for c in sq.columns if c.endswith("_SEPEP_Intensity")]
single["sepep_total"] = single[icol].sum(axis=1)
sepep_gene = single.groupby("gene")["sepep_total"].sum()
pq_gene = pq.groupby("gene")["Y_total"].first()
common = sepep_gene.index.intersection(pq_gene.index)
common = common[(sepep_gene[common] > 0) & (pq_gene[common] > 0)]
lg_sepep = np.log2(sepep_gene[common])
lg_pq = np.log2(pq_gene[common])
res["gene_total_comparison"] = {
    "n_common_genes": int(len(common)),
    "log2_pearson_r": float(stats.pearsonr(lg_pq, lg_sepep)[0]),
    "median_abs_log2_diff": float(np.median(np.abs(lg_pq - lg_sepep))),
}

m.to_csv(OUT / "hcc_lf_pepquant_vs_isobayes_per_isoform.tsv", sep="\t", index=False)
with open(OUT / "hcc_lf_comparison.json", "w") as fh:
    json.dump(res, fh, indent=2, ensure_ascii=False)
print(json.dumps(res, indent=2, ensure_ascii=False))
