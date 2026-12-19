#!/usr/bin/env python3
"""E2 主图：LOO 准真值验证的 truth-vs-estimate 散点 + 覆盖率/MAE 汇总。

图（results/figures/loo_enzyme_validation.png）：
  (a) PepQuant θ̂ vs θ_ref（留出酶 unique 参照），pooled 10 组；
  (b) IsoBayes π̂ vs θ_ref；
  (c) 各 LOO 组的逐基因 log2 MAE 对比（PepQuant vs IsoBayes）；
  (d) 95% CI 对 θ_ref 的覆盖率对比。
同时输出 docs/loo_enzyme_report.md 摘要（本脚本只产图与 pooled 表，报告为手工整理）。
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ET = Path(__file__).parent
ROOT = ET.parent
sys.path.insert(0, str(ET))
from prepare_figshare_full import ENZYMES, build_gene_map, read_folder  # noqa: E402

RES = ROOT / "results"
FIG = RES / "figures"
FIG.mkdir(parents=True, exist_ok=True)


def collect(cell, enz, pb2gene, iso2gene):
    tag = f"{cell}_No{enz}"
    seq2ec, seq2y, _ = read_folder(cell, f"Only{enz}", pb2gene, {})
    gene_unique = {}
    for seq, ec in seq2ec.items():
        y = seq2y.get(seq, 0.0)
        if y <= 0:
            continue
        accs = ec.split("|")
        if len(accs) == 1 and accs[0] in iso2gene:
            g = iso2gene[accs[0]]
            gene_unique.setdefault(g, {})
            gene_unique[g][accs[0]] = gene_unique[g].get(accs[0], 0.0) + y

    pq = pd.read_csv(ET / "pepquant_loo_output" / f"{tag}_abundance.tsv", sep="\t")
    ib = pd.read_csv(ET / "isobayes_loo_output" / f"isobayes_{tag}_normalized_isoform_results.tsv",
                     sep="\t").rename(columns={"Gene": "gene", "Isoform": "isoform"})
    eval_genes = set(pq["gene"].unique()) & {
        g for g, d in gene_unique.items() if len(d) >= 2}
    m = pq[pq["gene"].isin(eval_genes)].merge(
        ib[["gene", "isoform", "Pi_norm", "Pi_norm_CI_LB", "Pi_norm_CI_UB"]],
        on=["gene", "isoform"], how="inner")
    m["u"] = m.apply(lambda r: gene_unique.get(r["gene"], {}).get(r["isoform"], 0.0), axis=1)
    m = m[m.groupby("gene")["u"].transform("sum") > 0]
    m["theta_ref"] = m["u"] / m.groupby("gene")["u"].transform("sum")
    return m


def main():
    frames = []
    for cell, enzymes in ENZYMES.items():
        pb2gene = build_gene_map(cell)
        mmap = pd.read_csv(ET / "figshare_full_input" / f"{cell}_map_iso_gene.csv",
                           header=None, names=["isoform", "gene"])
        iso2gene = dict(zip(mmap["isoform"], mmap["gene"]))
        for enz in enzymes:
            frames.append(collect(cell, enz, pb2gene, iso2gene))
    m = pd.concat(frames, ignore_index=True)
    m.to_csv(RES / "loo_quant_pooled.tsv", sep="\t", index=False)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 4, figsize=(20, 4.8))
    eps = 1e-4
    for ax, col, name in [(axes[0], "theta", "PepQuant"), (axes[1], "Pi_norm", "IsoBayes")]:
        ax.scatter(m["theta_ref"] + eps, m[col] + eps, s=3, alpha=0.15)
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.plot([eps, 1], [eps, 1], "r--", lw=1)
        ax.set_xlabel("θ_ref (held-out enzyme unique peptides)")
        ax.set_ylabel(f"{name} estimate (other enzymes)")
        ax.set_title(f"(a) {name} vs LOO reference" if col == "theta"
                     else f"(b) {name} vs LOO reference")

    summ = json.load(open(ET / "comparison_results" / "loo_quant_validation.json"))
    per_run = pd.DataFrame(summ["per_run"])
    pq_mae = per_run["pepquant"].apply(lambda d: d["median_per_gene_log2_mae_vs_ref"])
    ib_mae = per_run["isobayes"].apply(lambda d: d["median_per_gene_log2_mae_vs_ref"])
    axes[2].scatter(pq_mae, ib_mae, s=40, color="tab:blue")
    lim = (0, max(pq_mae.max(), ib_mae.max()) * 1.1)
    axes[2].plot(lim, lim, "r--", lw=1)
    axes[2].set_xlabel("PepQuant median per-gene log2 MAE vs ref")
    axes[2].set_ylabel("IsoBayes median per-gene log2 MAE vs ref")
    axes[2].set_title("(c) per-run MAE (10 LOO combos)")
    axes[2].set_xlim(lim); axes[2].set_ylim(lim)

    pq_cov = per_run["pepquant"].apply(lambda d: d["ci95_covers_ref"])
    ib_cov = per_run["isobayes"].apply(lambda d: d["ci95_covers_ref"])
    x = np.arange(len(per_run))
    axes[3].bar(x - 0.2, pq_cov, 0.4, label="PepQuant")
    axes[3].bar(x + 0.2, ib_cov, 0.4, label="IsoBayes")
    axes[3].set_xticks(x)
    axes[3].set_xticklabels(per_run["run"], rotation=60, ha="right", fontsize=7)
    axes[3].set_ylabel("95% CI coverage of θ_ref")
    axes[3].axhline(0.95, color="gray", ls="--", lw=1)
    axes[3].legend()
    axes[3].set_title("(d) CI coverage vs LOO reference")

    fig.tight_layout()
    fig.savefig(FIG / "loo_enzyme_validation.png", dpi=150)
    print(f"图 -> {FIG / 'loo_enzyme_validation.png'}")


if __name__ == "__main__":
    main()
