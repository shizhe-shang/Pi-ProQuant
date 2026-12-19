#!/usr/bin/env python3
"""E6 对比：TMT 数据上 PepQuant vs IsoBayes vs SEPepQuant。

1. PepQuant vs IsoBayes：入选基因共同 isoform 上 theta vs Pi_norm（同 HCC 口径）。
2. PepQuant vs SEPepQuant 基因总量：TMT 为比值定量，
   PepQuant 侧用逐通道 log2(基因通道总量/Mix 参考通道)（gene_channel_ratios.tsv），
   SEPepQuant 侧用 sepep_matrix_raw.txt 中单基因 SEPEP（C1-C4）的逐通道 log2 ratio 中位数；
   逐通道 Pearson 相关后汇总（pooled + 中位数）。
输出：comparison_results/tmt_comparison.json
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ET = Path(__file__).parent
OUT = ET / "comparison_results"
OUT.mkdir(exist_ok=True)


def main():
    pq = pd.read_csv(ET / "pepquant_tmt_output" / "pepquant_tmt_abundance.tsv", sep="\t")
    ib = pd.read_csv(ET / "isobayes_tmt_output" / "isobayes_tmt_normalized_isoform_results.tsv",
                     sep="\t").rename(columns={"Gene": "gene", "Isoform": "isoform",
                                               "Pi_norm": "pi"})
    m = pq.merge(ib[["gene", "isoform", "pi"]], on=["gene", "isoform"], how="inner")
    res = {
        "n_genes_pepquant": int(pq["gene"].nunique()),
        "n_isoforms_pepquant": int(len(pq)),
        "n_common_isoforms": int(len(m)),
        "n_common_genes": int(m["gene"].nunique()),
        "pepquant_vs_isobayes": {
            "pearson_r": float(stats.pearsonr(m["theta"], m["pi"])[0]),
            "spearman_r": float(stats.spearmanr(m["theta"], m["pi"])[0]),
            "median_abs_log2_diff": float(np.median(np.abs(np.log2((m["theta"] + 1e-6) / (m["pi"] + 1e-6))))),
        },
    }
    rt_pq = float((ET / "pepquant_tmt_output" / "runtime.txt").read_text().split(":")[1])
    rt_ib = float((ET / "isobayes_tmt_output" / "runtime.txt").read_text().split(":")[1])
    res["runtime_seconds"] = {"pepquant": rt_pq, "isobayes": rt_ib}

    # SEPepQuant：单基因 SEPEP 逐通道 log2 ratio 中位数
    sq = pd.read_csv(ET / "sepepquant_tmt_output" / "sepep_matrix_raw.txt", sep="\t")
    sq["class"] = sq["idx"].str.extract(r"_(C\d)$")
    sq["gene"] = sq["idx"].str.replace(r"_SEPEP\.\d+_C\d$", "", regex=True)
    single = sq[sq["class"].isin(["C1", "C2", "C3", "C4"])]
    res["sepepquant"] = {
        "n_sepep": int(len(sq)),
        "class_counts": {k: int(v) for k, v in
                         sorted(sq["class"].value_counts().to_dict().items())},
    }

    # plex 推断：TMT 3 个 plex 的通道在矩阵里依次排列（plex1: 列 2-12 等）。
    # 用 PepQuant gene_channel_ratios 的 (plex, channel) 与 SEPepQuant 列名匹配：
    # SEPepQuant 列名 = 通道名，重复通道带 .1/.2 后缀对应 plex 2/3。
    chan_df = pd.read_csv(ET / "pepquant_tmt_output" / "gene_channel_ratios.tsv", sep="\t")
    plexes = sorted(chan_df["plex"].unique())
    sq_cols = [c for c in sq.columns if c not in ("idx", "class", "gene")]

    # 建立 (plex, channel) -> SEPepQuant 列名 映射：
    # 各 plex 使用不同 TMT 标签（plex1: 112-128, plex2: 131-148, plex3: 161-188），
    # 直接按列名匹配；同名（如 131N 参考通道出现在多 plex）时 R 读表会加 .1/.2 后缀。
    chan_per_plex = {p: sorted(chan_df[chan_df["plex"] == p]["channel"].unique())
                     for p in plexes}
    col_map = {}
    used = set()
    for pi, plex in enumerate(plexes):
        for c in chan_per_plex[plex]:
            for cand in ([c, f"{c}.{pi}"] if pi > 0 else [c]):
                if cand in sq_cols and cand not in used:
                    col_map[(plex, c)] = cand
                    used.add(cand)
                    break

    # SEPepQuant 基因级：单基因 SEPEP 逐列中位数
    sq_gene = single.groupby("gene")[sq_cols].median()

    cors = []
    pooled_pq, pooled_sq = [], []
    for (plex, c), col in col_map.items():
        sub = chan_df[(chan_df["plex"] == plex) & (chan_df["channel"] == c)]
        j = sub.merge(sq_gene[[col]].rename(columns={col: "sepep_log2ratio"}),
                      left_on="gene", right_index=True, how="inner")
        j = j[np.isfinite(j["log2_ratio"]) & np.isfinite(j["sepep_log2ratio"])]
        if len(j) > 50:
            cors.append({"plex": plex, "channel": c, "n_genes": int(len(j)),
                         "pearson_r": float(stats.pearsonr(j["log2_ratio"], j["sepep_log2ratio"])[0])})
            pooled_pq.append(j["log2_ratio"].values)
            pooled_sq.append(j["sepep_log2ratio"].values)
    res["gene_total_comparison"] = {
        "per_channel": cors,
        "median_pearson_r": float(np.median([c["pearson_r"] for c in cors])) if cors else None,
        "pooled_pearson_r": float(stats.pearsonr(np.concatenate(pooled_pq),
                                                 np.concatenate(pooled_sq))[0]) if cors else None,
    }

    with open(OUT / "tmt_comparison.json", "w") as fh:
        json.dump(res, fh, indent=2, ensure_ascii=False)
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
