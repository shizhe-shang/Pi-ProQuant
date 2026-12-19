#!/usr/bin/env python3
"""figshare 完整数据（Jurkat / WTC-11 全蛋白酶合并）上 PepQuant vs IsoBayes 对比指标。

与 compare_jurkat.py 相同的维度：
1. 共同 (gene, isoform) 上 PepQuant theta vs IsoBayes Pi_norm 的 Pearson/Spearman 与 log2 差异。
2. 与 TPM（基因内归一化）的一致性（jurkat: mrna_isoform.tsv；wtc11: 生成的 wtc11_tpm.tsv）。
3. IsoBayes Prob_present vs PepQuant 可识别性。
4. 95% CI 重叠率。
5. 运行时间。

输出：comparison_results/figshare_{cell}_pepquant_vs_isobayes.json + per_isoform.tsv
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ET = Path(__file__).parent
OUT = ET / "comparison_results"
OUT.mkdir(exist_ok=True)


def compare_cell(cell: str):
    pq = pd.read_csv(ET / "pepquant_figshare_output" / f"pepquant_{cell}_abundance.tsv", sep="\t")
    ib_dir = ET / "isobayes_figshare_output"
    ib_no = pd.read_csv(ib_dir / f"isobayes_{cell}_notpm_normalized_isoform_results.tsv", sep="\t")
    ib_tp = pd.read_csv(ib_dir / f"isobayes_{cell}_withtpm_normalized_isoform_results.tsv", sep="\t")
    ib_no_full = pd.read_csv(ib_dir / f"isobayes_{cell}_notpm_isoform_results.tsv", sep="\t")
    tpm = pd.read_csv(ET / "figshare_full_input" / f"{cell}_tpm.tsv", sep="\t")
    mmap = pd.read_csv(ET / "figshare_full_input" / f"{cell}_map_iso_gene.csv",
                       header=None, names=["isoform", "gene"])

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

    # TPM 基因内归一化（isoname -> gene 用同一映射）
    t = tpm.merge(mmap, left_on="isoname", right_on="isoform", how="inner")
    t["tpm_norm"] = t["tpm"] / t.groupby("gene")["tpm"].transform("sum")
    m = m.merge(t[["isoform", "tpm_norm"]], on="isoform", how="left")

    res = {
        "cell": cell,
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
        per_gene = []
        for g, sub in m.groupby("gene"):
            if len(sub) >= 3:
                per_gene.append(stats.spearmanr(sub["theta"], sub[col])[0])
        res[tag]["median_per_gene_spearman"] = float(np.nanmedian(per_gene)) if per_gene else None
        res[tag]["n_genes_spearman"] = len(per_gene)
        ab = m[(m["theta"] > 0.05) | (m[col] > 0.05)]
        res[tag]["abundant_subset"] = {
            "n_isoforms": int(len(ab)),
            "pearson_r": float(stats.pearsonr(ab["theta"], ab[col])[0]),
            "spearman_r": float(stats.spearmanr(ab["theta"], ab[col])[0]),
            "median_abs_log2_diff": float(np.median(np.abs(np.log2((ab["theta"] + eps) / (ab[col] + eps))))),
        }

    sub = m.dropna(subset=["tpm_norm"])
    sub = sub[np.isfinite(sub["tpm_norm"])]
    if len(sub) > 10:
        res["tpm_reference"] = {
            "n_isoforms_with_tpm": int(len(sub)),
            "pepquant_spearman": float(stats.spearmanr(sub["theta"], sub["tpm_norm"])[0]),
            "isobayes_notpm_spearman": float(stats.spearmanr(sub["pi"], sub["tpm_norm"])[0]),
            "isobayes_withtpm_spearman": float(stats.spearmanr(sub["pi_tpm"], sub["tpm_norm"])[0]),
        }

    overlap = ((m["lo95"] <= m["ib_hi"]) & (m["ib_lo"] <= m["hi95"])).mean()
    res["ci_overlap_rate_notpm"] = float(overlap)

    res["prob_present_by_identifiable"] = {
        "identifiable_median_prob": float(m.loc[m["identifiable"], "Prob_present"].median()),
        "nonidentifiable_median_prob": float(m.loc[~m["identifiable"], "Prob_present"].median()),
    }

    rt_ib = (ib_dir / f"runtime_{cell}_notpm.txt").read_text().split(":")[1].strip()
    rt_ib_tpm = (ib_dir / f"runtime_{cell}_withtpm.txt").read_text().split(":")[1].strip()
    rt_pq = (ET / "pepquant_figshare_output" / f"runtime_{cell}.txt").read_text().split(":")[1].strip()
    res["runtime_seconds"] = {"pepquant": float(rt_pq), "isobayes_notpm": float(rt_ib),
                              "isobayes_withtpm": float(rt_ib_tpm)}

    m.to_csv(OUT / f"figshare_{cell}_pepquant_vs_isobayes_per_isoform.tsv", sep="\t", index=False)
    with open(OUT / f"figshare_{cell}_pepquant_vs_isobayes.json", "w") as fh:
        json.dump(res, fh, indent=2, ensure_ascii=False)
    print(json.dumps(res, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    for cell in ["jurkat", "wtc11"]:
        compare_cell(cell)
