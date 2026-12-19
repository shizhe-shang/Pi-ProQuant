#!/usr/bin/env python3
"""run_v2_sweep.py — E3: v2 纯模拟框架的参数敏感性扫描。

以默认配置（scale 除数 100、α=2、缺失率 0.10、T 2-5、N_total=1000）为中心做单参数扫描：
  scale_div : 50, 100, 200, 500   （计数化 scale = 基因内中位强度 / 除数）
  alpha     : 1, 2, 5, 10         （EM Dirichlet 先验）
  missing   : 0.0, 0.10, 0.20, 0.30（MNAR 缺失率）
  T         : 2, 3, 5, 8          （每基因 isoform 数，精确匹配选基因）
  N_total   : 250, 1000, 4000, 16000（测序深度 ×0.25/×1/×4/×16）

每个参数水平 20 个随机种子，基因集合与真值 theta 在同一扫描内固定（种子 42 采样），
仅模拟噪声随种子变化，隔离参数效应。

指标：EM / unique_only / proportional 的逐基因 log2 MAE 中位、95% CI 覆盖率
（Wald + Pearson 过离散 + t）、可识别率。

输出：results_v2_sweep/sweep_results.tsv、results_v2_sweep/sweep_summary.json、
      results_v2_sweep/figures/*.png（5 张 trend 图）
"""
import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))
from proteoform_quant import (
    build_equivalence,
    EquivalenceConfig,
    em_fit,
    unique_only,
    proportional,
    identifiability_metrics,
    covariance_ci,
    overdispersion_factor,
    load_peptide_map,
    select_genes_with_shared,
    generate_truth,
    simulate_peptide_intensities,
    mae,
    coverage,
)

OUT_DIR = Path("./results_v2_sweep")
FIG_DIR = OUT_DIR / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)

N_GENES = 100
N_SEEDS = 20
CV = 0.15
DEFAULT = {"scale_div": 100, "alpha": 2.0, "missing": 0.10, "T": None, "N_total": 1000}
SWEEPS = {
    "scale_div": [50, 100, 200, 500],
    "alpha": [1.0, 2.0, 5.0, 10.0],
    "missing": [0.0, 0.10, 0.20, 0.30],
    "T": [2, 3, 5, 8],
    "N_total": [250, 1000, 4000, 16000],
}
SCENARIOS = ["one_const_one_diff", "opposite", "same_direction", "low_abundance"]


def prepare_gene_pools(gene_peptide_isoforms):
    """每个 T 水平一个固定基因池（含 theta 真值），T=None 时用默认 2-5。"""
    pools = {}
    for T_key in [None, 2, 3, 5, 8]:
        rng_sel = np.random.default_rng(42)
        if T_key is None:
            kw = dict(min_isoforms=2, max_isoforms=5)
        else:
            kw = dict(min_isoforms=T_key, max_isoforms=T_key)
        sampled = select_genes_with_shared(
            gene_peptide_isoforms, min_shared=1, require_unique_per_isoform=True,
            human_only=True, n_genes=N_GENES, rng=rng_sel, **kw)
        # 固定 scenario 与 theta（种子 42）
        rng_truth = np.random.default_rng(42)
        genes = []
        config = EquivalenceConfig()
        for gene, pep_to_isos, isoforms in sampled:
            scenario = rng_truth.choice(SCENARIOS)
            theta_A, theta_B = generate_truth(isoforms, scenario, rng_truth)
            peptides, N_raw, w, A, isoforms_out = build_equivalence(
                pep_to_isos, isoforms, config)
            genes.append({
                "gene": gene, "scenario": scenario, "theta": theta_B,
                "peptides": peptides, "N_raw": N_raw, "w": w, "A": A,
                "isoforms": isoforms_out,
            })
        pools[T_key] = genes
        print(f"  基因池 T={T_key}: {len(genes)} 个基因", flush=True)
    return pools


def run_config(genes, cfg, seed):
    """单配置单种子：模拟 + 三方法拟合 + CI，返回逐基因指标列表。"""
    rng = np.random.default_rng(seed)
    out = []
    for g in genes:
        Y = simulate_peptide_intensities(
            g["N_raw"], g["w"], g["theta"], N_total=cfg["N_total"],
            cv=CV, missing_rate=cfg["missing"], rng=rng)
        pos = Y[Y > 0]
        if len(pos) == 0:
            continue
        scale = max(np.median(pos), 1.0) / cfg["scale_div"]
        Y_counts = np.round(Y / scale).astype(int)

        T = len(g["isoforms"])
        theta_em = em_fit(Y_counts, g["N_raw"], g["w"], init="proportional",
                          alpha=cfg["alpha"], min_abund=1e-4)
        theta_uq = unique_only(Y_counts, g["N_raw"], g["w"])
        if np.any(np.isnan(theta_uq)):
            theta_uq = np.full(T, 1.0 / T)
        theta_prop = proportional(Y_counts, g["N_raw"], g["w"])

        info = identifiability_metrics(theta_em, g["A"], g["w"], Y_counts.sum())
        phi_hat = overdispersion_factor(Y_counts, theta_em, g["A"], g["w"])
        dof = max(len(Y_counts) - T, 1)
        _, _, lo95, hi95 = covariance_ci(theta_em, info, gamma=0.05,
                                         overdisp=phi_hat, dof=dof)
        out.append({
            "gene": g["gene"],
            "mae_em": mae(theta_em, g["theta"]),
            "mae_unique": mae(theta_uq, g["theta"]),
            "mae_prop": mae(theta_prop, g["theta"]),
            "cov95": coverage(theta_em, lo95, hi95, g["theta"]),
            "identifiable": bool(info["sigma_min"] > 1e-10),
            "lambda_min_over_n": float(info["lambda_min"] / max(Y_counts.sum(), 1)),
        })
    return out


def main():
    t0 = time.time()
    print("[1/3] 加载 peptide_map 并构建基因池...", flush=True)
    gene_peptide_isoforms = load_peptide_map(Path("./matrices/peptide_map.tsv"))
    pools = prepare_gene_pools(gene_peptide_isoforms)

    print("[2/3] 参数扫描...", flush=True)
    records = []
    for param, levels in SWEEPS.items():
        for lv in levels:
            cfg = dict(DEFAULT)
            cfg[param] = lv
            genes = pools[cfg["T"]]
            for seed in range(N_SEEDS):
                for r in run_config(genes, cfg, seed=1000 + seed):
                    records.append({
                        "param": param, "level": lv, "seed": seed, **r,
                    })
            print(f"  {param}={lv} 完成", flush=True)

    print("[3/3] 汇总与绘图...", flush=True)
    import csv
    with open(OUT_DIR / "sweep_results.tsv", "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(records[0].keys()), delimiter="\t")
        writer.writeheader()
        writer.writerows(records)

    # 汇总：每 (param, level) 在 20 种子上的中位
    summary = defaultdict(dict)
    for param in SWEEPS:
        for lv in SWEEPS[param]:
            sel = [r for r in records if r["param"] == param and r["level"] == lv]
            # 先逐种子汇总再取种子间中位/区间
            per_seed = defaultdict(list)
            for r in sel:
                per_seed[r["seed"]].append(r)
            seed_stats = []
            for seed, rs in per_seed.items():
                seed_stats.append({
                    "mae_em": float(np.nanmedian([x["mae_em"] for x in rs])),
                    "mae_unique": float(np.nanmedian([x["mae_unique"] for x in rs])),
                    "mae_prop": float(np.nanmedian([x["mae_prop"] for x in rs])),
                    "cov95": float(np.nanmean([x["cov95"] for x in rs])),
                    "identifiable": float(np.mean([x["identifiable"] for x in rs])),
                })
            for key in ["mae_em", "mae_unique", "mae_prop", "cov95", "identifiable"]:
                vals = [s[key] for s in seed_stats]
                summary[f"{param}={lv}"][key + "_median"] = float(np.median(vals))
                summary[f"{param}={lv}"][key + "_q25"] = float(np.percentile(vals, 25))
                summary[f"{param}={lv}"][key + "_q75"] = float(np.percentile(vals, 75))

    summary["runtime_seconds"] = round(time.time() - t0, 1)
    summary["n_genes_per_pool"] = {str(k): len(v) for k, v in pools.items()}
    summary["n_seeds"] = N_SEEDS
    with open(OUT_DIR / "sweep_summary.json", "w") as fh:
        json.dump(summary, fh, indent=2, ensure_ascii=False)

    # trend 图：每参数一张（MAE 与覆盖率 vs 水平）
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    labels = {"scale_div": "count scale divisor (median/X)", "alpha": "Dirichlet prior alpha",
              "missing": "MNAR missing rate", "T": "isoforms per gene (T)",
              "N_total": "sequencing depth N_total"}
    for param, levels in SWEEPS.items():
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        x = range(len(levels))
        for method, key, color in [("EM", "mae_em", "tab:blue"),
                                   ("unique_only", "mae_unique", "tab:orange"),
                                   ("proportional", "mae_prop", "tab:green")]:
            med = [summary[f"{param}={lv}"][key + "_median"] for lv in levels]
            q25 = [summary[f"{param}={lv}"][key + "_q25"] for lv in levels]
            q75 = [summary[f"{param}={lv}"][key + "_q75"] for lv in levels]
            axes[0].plot(x, med, marker="o", label=method, color=color)
            axes[0].fill_between(x, q25, q75, alpha=0.2, color=color)
        axes[0].set_xticks(list(x)); axes[0].set_xticklabels([str(l) for l in levels])
        axes[0].set_xlabel(labels[param]); axes[0].set_ylabel("median per-gene log2 MAE")
        axes[0].legend(); axes[0].set_title(f"{param} sweep: accuracy")
        med = [summary[f"{param}={lv}"]["cov95_median"] for lv in levels]
        q25 = [summary[f"{param}={lv}"]["cov95_q25"] for lv in levels]
        q75 = [summary[f"{param}={lv}"]["cov95_q75"] for lv in levels]
        axes[1].plot(x, med, marker="o", color="tab:blue")
        axes[1].fill_between(x, q25, q75, alpha=0.2, color="tab:blue")
        axes[1].axhspan(0.85, 0.95, color="gray", alpha=0.2, label="target band [0.85,0.95]")
        axes[1].set_xticks(list(x)); axes[1].set_xticklabels([str(l) for l in levels])
        axes[1].set_xlabel(labels[param]); axes[1].set_ylabel("95% CI coverage")
        axes[1].legend(); axes[1].set_title(f"{param} sweep: coverage")
        fig.tight_layout()
        fig.savefig(FIG_DIR / f"sweep_{param}.png", dpi=150)
        plt.close(fig)

    print(f"完成，耗时 {summary['runtime_seconds']}s -> {OUT_DIR}")


if __name__ == "__main__":
    main()
