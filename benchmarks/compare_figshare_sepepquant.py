#!/usr/bin/env python3
"""figshare 数据 SEPepQuant vs PepQuant 基因总量对比（同 compare_hcc.py 口径）。

单基因 SEPEP（C1-C4）强度按基因求和 vs PepQuant 入选基因的肽段强度总量（Y_total）。
用法：python compare_figshare_sepepquant.py jurkat [wtc11]
输出：comparison_results/figshare_{cell}_sepepquant.json
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ET = Path(__file__).parent
OUT = ET / "comparison_results"
OUT.mkdir(exist_ok=True)


def compare(cell: str):
    sq = pd.read_csv(ET / f"sepepquant_{cell}_full_output" / "sepep_quant_matrix.txt", sep="\t")
    pq = pd.read_csv(ET / "pepquant_figshare_output" / f"pepquant_{cell}_abundance.tsv", sep="\t")

    sq["class"] = sq["idx"].str.extract(r"_(C\d)$")
    class_counts = sq["class"].value_counts().to_dict()
    res = {"cell": cell, "n_sepep": int(len(sq)),
           "class_counts": {k: int(v) for k, v in sorted(class_counts.items())}}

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
    with open(OUT / f"figshare_{cell}_sepepquant.json", "w") as fh:
        json.dump(res, fh, indent=2, ensure_ascii=False)
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    for cell in sys.argv[1:]:
        compare(cell)
