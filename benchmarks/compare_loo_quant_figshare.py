#!/usr/bin/env python3
"""E2 定量版：LOO 留出酶的 unique 肽段独立估计 θ_ref，与 No{X} 上的 θ̂ 比较。

原理（IsoBayes 论文 leave-one-enzyme-out 方案的定量扩展）：
- 参照估计 θ_ref：Only{X} 中仅映射到单 accession 的 unique 肽段，基因内按强度归一化
  （θ_ref_i = u_i / Σ_j u_j；无 unique 肽段的 isoform u_i=0）。
- 测试估计：No{X}（其余全部酶合并）上 PepQuant θ̂ 与 IsoBayes π̂（已有 LOO 输出）。
- 评估基因：No{X} 入选基因 ∩ Only{X} 中 ≥2 个 isoform 有 unique 证据
  （保证 θ_ref 是真正的多 isoform 分布而非单点退化）。
- 指标：逐基因 log2 MAE（est>0 & ref>0 掩膜，与 HYE 口径一致）、Spearman、
  95% CI 对 θ_ref 的覆盖率（PepQuant Wald vs IsoBayes HPD）。

注意：θ_ref 本身是 unique-only 估计，受 unique 肽段覆盖度偏差影响，属"准真值参照"，
两方法的相对比较公平，绝对 MAE 会高于半合成基准。

输出：comparison_results/loo_quant_validation.json + loo_quant_per_run.tsv
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ET = Path(__file__).parent
ROOT = ET.parent
sys.path.insert(0, str(ROOT / "Bottom-up Quant"))
sys.path.insert(0, str(ET))
from proteoform_quant import mae as pq_mae  # noqa: E402
from prepare_figshare_full import ENZYMES, build_gene_map, read_folder  # noqa: E402

OUT = ET / "comparison_results"


def run_one(cell: str, enz: str, pb2gene: dict, iso2gene: dict):
    tag = f"{cell}_No{enz}"
    # θ_ref：Only{enz} unique 肽段强度
    seq2ec, seq2y, _ = read_folder(cell, f"Only{enz}", pb2gene, {})
    gene_unique = {}  # gene -> {iso: u_i}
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

    # 评估基因：No{X} 入选 ∩ Only{X} ≥2 isoform 有 unique 证据
    eval_genes = set(pq["gene"].unique()) & {
        g for g, d in gene_unique.items() if len(d) >= 2}

    m = pq[pq["gene"].isin(eval_genes)].merge(
        ib[["gene", "isoform", "Pi_norm", "Pi_norm_CI_LB", "Pi_norm_CI_UB"]],
        on=["gene", "isoform"], how="inner")

    # θ_ref 并入
    m["u"] = m.apply(lambda r: gene_unique.get(r["gene"], {}).get(r["isoform"], 0.0), axis=1)
    gsum = m.groupby("gene")["u"].transform("sum")
    m = m[gsum > 0]
    m["theta_ref"] = m["u"] / m.groupby("gene")["u"].transform("sum")

    res = {"run": tag, "n_genes": int(m["gene"].nunique()), "n_isoforms": int(len(m))}
    for name, est, lo, hi in [("pepquant", "theta", "lo95", "hi95"),
                              ("isobayes", "Pi_norm", "Pi_norm_CI_LB", "Pi_norm_CI_UB")]:
        maes, sp = [], []
        for gene, g in m.groupby("gene"):
            v = pq_mae(g[est].values, g["theta_ref"].values)
            if not np.isnan(v):
                maes.append(v)
            if len(g) >= 3:
                sp.append(stats.spearmanr(g[est], g["theta_ref"])[0])
        res[name] = {
            "median_per_gene_log2_mae_vs_ref": float(np.median(maes)),
            "median_per_gene_spearman": float(np.nanmedian(sp)) if sp else None,
            "n_genes_spearman": len(sp),
            "ci95_covers_ref": float(((m[lo] <= m["theta_ref"]) & (m["theta_ref"] <= m[hi])).mean()),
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
    df.to_csv(OUT / "loo_quant_per_run.tsv", sep="\t", index=False)
    summary = {
        "n_runs": len(df),
        "pepquant_median_mae": float(df["pepquant"].apply(lambda d: d["median_per_gene_log2_mae_vs_ref"]).median()),
        "isobayes_median_mae": float(df["isobayes"].apply(lambda d: d["median_per_gene_log2_mae_vs_ref"]).median()),
        "pepquant_median_spearman": float(df["pepquant"].apply(lambda d: d["median_per_gene_spearman"]).median()),
        "isobayes_median_spearman": float(df["isobayes"].apply(lambda d: d["median_per_gene_spearman"]).median()),
        "pepquant_median_ci95_coverage": float(df["pepquant"].apply(lambda d: d["ci95_covers_ref"]).median()),
        "isobayes_median_ci95_coverage": float(df["isobayes"].apply(lambda d: d["ci95_covers_ref"]).median()),
        "pepquant_mae_wins": int((df["pepquant"].apply(lambda d: d["median_per_gene_log2_mae_vs_ref"])
                                  < df["isobayes"].apply(lambda d: d["median_per_gene_log2_mae_vs_ref"])).sum()),
        "per_run": all_res,
    }
    with open(OUT / "loo_quant_validation.json", "w") as fh:
        json.dump(summary, fh, indent=2, ensure_ascii=False)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
