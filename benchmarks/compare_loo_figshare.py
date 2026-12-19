#!/usr/bin/env python3
"""LOO 准真值验证对比：留出蛋白酶 Only{X} 中的 unique 肽段作为 isoform 存在性证据，
评估 PepQuant（theta）与 IsoBayes（Prob_present）在 No{X} 数据上的存在性预测。

准真值定义：
- Only{X} 中 EC 仅含单个 accession 且 Y>0 的肽段 = 该 isoform 的 unique 证据 -> present。
- 评估基因：No{X} PepQuant 入选基因（>=2 isoform、>=1 共享、>=1 unique）
  且在 Only{X} 中至少有 1 个 isoform 有 unique 证据。
- 对每个评估基因的每个候选 isoform：truth = 是否有 Only{X} unique 证据。
  （无证据不等于真缺失，故指标以 AUC/恢复率为主，解读时注意。）

指标：AUC(theta)、AUC(Prob_present)、恢复率（present 中 theta>=0.05 / Prob>0.5 比例）、
确认率（theta>=0.05 / Prob>0.5 中 truth-present 比例）、theta vs Pi_norm 一致性。

输出：comparison_results/loo_validation.json + loo_validation_per_run.tsv
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ET = Path(__file__).parent
sys.path.insert(0, str(ET))
from prepare_figshare_full import ENZYMES, build_gene_map, read_folder  # noqa: E402

OUT = ET / "comparison_results"
OUT.mkdir(exist_ok=True)


def auc(score, label):
    order = np.argsort(score)
    r = stats.rankdata(score)
    n1 = int(label.sum())
    n0 = len(label) - n1
    if n1 == 0 or n0 == 0:
        return np.nan
    return float((r[label == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def run_one(cell: str, enz: str, pb2gene: dict, iso2gene: dict):
    tag = f"{cell}_No{enz}"
    # 准真值：Only{enz} 中 unique 肽段（EC 单 accession, Y>0）
    seq2ec, seq2y, _ = read_folder(cell, f"Only{enz}", pb2gene, {})
    truth_iso = set()
    for seq, ec in seq2ec.items():
        if seq2y.get(seq, 0.0) <= 0:
            continue
        accs = ec.split("|")
        if len(accs) == 1 and accs[0] in iso2gene:
            truth_iso.add(accs[0])

    pq = pd.read_csv(ET / "pepquant_loo_output" / f"{tag}_abundance.tsv", sep="\t")
    ib = pd.read_csv(ET / "isobayes_loo_output" / f"isobayes_{tag}_isoform_results.tsv", sep="\t")
    ib = ib.rename(columns={"Gene": "gene", "Isoform": "isoform"})
    ibn = pd.read_csv(ET / "isobayes_loo_output" / f"isobayes_{tag}_normalized_isoform_results.tsv", sep="\t")
    ibn = ibn.rename(columns={"Gene": "gene", "Isoform": "isoform"})
    ib = ib.merge(ibn[["gene", "isoform", "Pi_norm"]], on=["gene", "isoform"], how="left")

    # 评估基因：PepQuant 入选 ∩ 该基因在 Only{enz} 有 >=1 个 truth-present isoform
    gene2truth = {}
    for iso in truth_iso:
        g = iso2gene.get(iso)
        if g is not None:
            gene2truth.setdefault(g, set()).add(iso)
    sel_genes = set(pq["gene"].unique()) & set(gene2truth.keys())

    m = pq[pq["gene"].isin(sel_genes)].merge(
        ib[["gene", "isoform", "Prob_present", "Pi_norm"]], on=["gene", "isoform"], how="inner")
    m["truth"] = m["isoform"].isin(truth_iso).astype(int)
    m = m[m["gene"].map(m.groupby("gene")["truth"].sum()) > 0]

    res = {
        "run": tag,
        "n_genes": int(m["gene"].nunique()),
        "n_isoforms": int(len(m)),
        "n_truth_present": int(m["truth"].sum()),
        "auc_theta": auc(m["theta"].values, m["truth"].values),
        "auc_prob_present": auc(m["Prob_present"].values, m["truth"].values),
        "recall_theta_ge_0.05": float((m.loc[m["truth"] == 1, "theta"] >= 0.05).mean()),
        "recall_prob_gt_0.5": float((m.loc[m["truth"] == 1, "Prob_present"] > 0.5).mean()),
        "precision_theta_ge_0.05": float(m.loc[m["theta"] >= 0.05, "truth"].mean())
        if (m["theta"] >= 0.05).any() else np.nan,
        "precision_prob_gt_0.5": float(m.loc[m["Prob_present"] > 0.5, "truth"].mean())
        if (m["Prob_present"] > 0.5).any() else np.nan,
        "median_theta_present": float(m.loc[m["truth"] == 1, "theta"].median()),
        "median_theta_absent": float(m.loc[m["truth"] == 0, "theta"].median()),
        "median_prob_present_present": float(m.loc[m["truth"] == 1, "Prob_present"].median()),
        "median_prob_present_absent": float(m.loc[m["truth"] == 0, "Prob_present"].median()),
        "theta_vs_pi_spearman": float(stats.spearmanr(m["theta"], m["Pi_norm"])[0]),
    }
    print(json.dumps(res, ensure_ascii=False), flush=True)
    return res


def main():
    all_res = []
    for cell, enzymes in ENZYMES.items():
        pb2gene = build_gene_map(cell)
        mmap = pd.read_csv(ET / "figshare_full_input" / f"{cell}_map_iso_gene.csv",
                           header=None, names=["isoform", "gene"])
        iso2gene = dict(zip(mmap["isoform"], mmap["gene"]))
        for enz in enzymes:
            all_res.append(run_one(cell, enz, pb2gene, iso2gene))

    df = pd.DataFrame(all_res)
    df.to_csv(OUT / "loo_validation_per_run.tsv", sep="\t", index=False)
    summary = {
        "n_runs": len(df),
        "median_auc_theta": float(df["auc_theta"].median()),
        "median_auc_prob_present": float(df["auc_prob_present"].median()),
        "median_recall_theta": float(df["recall_theta_ge_0.05"].median()),
        "median_recall_prob": float(df["recall_prob_gt_0.5"].median()),
        "median_precision_theta": float(df["precision_theta_ge_0.05"].median()),
        "median_precision_prob": float(df["precision_prob_gt_0.5"].median()),
        "median_theta_vs_pi_spearman": float(df["theta_vs_pi_spearman"].median()),
        "auc_theta_wins": int((df["auc_theta"] > df["auc_prob_present"]).sum()),
        "per_run": all_res,
    }
    with open(OUT / "loo_validation.json", "w") as fh:
        json.dump(summary, fh, indent=2, ensure_ascii=False)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
