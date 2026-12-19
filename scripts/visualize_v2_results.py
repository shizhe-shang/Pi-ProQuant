#!/usr/bin/env python3
"""visualize_v2_results.py — 为 v2 模拟结果生成可视化图表."""

import csv
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RESULTS_DIR = Path("./results_v2")
FIGURES_DIR = RESULTS_DIR / "figures"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)


def load_method_comparison():
    rows = []
    with open(RESULTS_DIR / "method_comparison.tsv", "r", encoding="utf-8") as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        for row in reader:
            row["rmse"] = float(row["rmse"])
            row["mae"] = float(row["mae"])
            row["has_unique"] = int(row["has_unique"])
            row["n_unique"] = int(row["n_unique"])
            row["n_shared"] = int(row["n_shared"])
            rows.append(row)
    return pd.DataFrame(rows)


def load_abundance():
    rows = []
    with open(RESULTS_DIR / "proteoform_abundance.tsv", "r", encoding="utf-8") as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        for row in reader:
            rows.append({
                "gene": row["gene"],
                "isoform": row["isoform"],
                "em_like": float(row["em_like"]),
                "unique_only": float(row["unique_only"]),
                "proportional": float(row["proportional"]),
            })
    return pd.DataFrame(rows)


def load_truth():
    rows = []
    with open(Path("./sim_v2") / "sim_truth.tsv", "r", encoding="utf-8") as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        for row in reader:
            rows.append({
                "gene": row["gene"],
                "isoform": row["isoform"],
                "truth": float(row["theta_B"]),
                "scenario": row["scenario"],
            })
    return pd.DataFrame(rows)


def plot_method_comparison_box(df):
    methods = ["em_like", "unique_only", "proportional"]
    fig, ax = plt.subplots(figsize=(8, 5))
    data = [df[df["method"] == m]["mae"].dropna().values for m in methods]
    bp = ax.boxplot(data, labels=methods, patch_artist=True, showfliers=False)
    colors = ["#1f77b4", "#2ca02c", "#ff7f0e"]
    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.5)
    ax.set_ylabel("MAE (|log2 error|)")
    ax.set_title("Method MAE Comparison (v2 simulation, shared peptides)")
    ax.set_ylim(0, max([d.max() for d in data if len(d)]) * 1.1)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "01_method_mae_boxplot_v2.png", dpi=150)
    plt.close(fig)
    print(f"[done] {FIGURES_DIR / '01_method_mae_boxplot_v2.png'}")


def plot_scenario_comparison(df):
    scenarios = sorted(df["scenario"].unique())
    methods = ["em_like", "unique_only", "proportional"]
    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(scenarios))
    width = 0.25
    for i, method in enumerate(methods):
        medians = []
        for scenario in scenarios:
            vals = df[(df["method"] == method) & (df["scenario"] == scenario)]["mae"].dropna()
            medians.append(vals.median() if len(vals) else 0)
        ax.bar(x + i * width, medians, width, label=method, alpha=0.8)
    ax.set_xticks(x + width)
    ax.set_xticklabels(scenarios, rotation=15, ha="right")
    ax.set_ylabel("Median MAE")
    ax.set_title("Median MAE by Scenario and Method (v2)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "02_scenario_mae_bar_v2.png", dpi=150)
    plt.close(fig)
    print(f"[done] {FIGURES_DIR / '02_scenario_mae_bar_v2.png'}")


def plot_shared_peptide_effect(df):
    fig, ax = plt.subplots(figsize=(8, 5))
    for method in ["em_like", "proportional"]:
        sub = df[df["method"] == method]
        grouped = sub.groupby("n_shared")["mae"].median().reset_index()
        grouped = grouped[grouped["n_shared"] > 0]
        ax.plot(grouped["n_shared"], grouped["mae"], marker="o", label=method, alpha=0.8)
    ax.set_xlabel("Number of Shared Peptides")
    ax.set_ylabel("Median MAE")
    ax.set_title("Effect of Shared Peptide Count (v2)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "03_shared_peptide_effect_v2.png", dpi=150)
    plt.close(fig)
    print(f"[done] {FIGURES_DIR / '03_shared_peptide_effect_v2.png'}")


def plot_win_rates(df):
    by_gene = df.groupby("gene")
    wins = {m: 0 for m in ["em_like", "unique_only", "proportional"]}
    ties = 0
    for _, group in by_gene:
        valid = group.dropna(subset=["mae"])
        if valid.empty:
            continue
        min_mae = valid["mae"].min()
        winners = valid[valid["mae"] == min_mae]["method"].tolist()
        if len(winners) == 1:
            wins[winners[0]] += 1
        else:
            ties += 1

    fig, ax = plt.subplots(figsize=(6, 5))
    labels = list(wins.keys()) + ["tie"]
    values = list(wins.values()) + [ties]
    colors = ["#1f77b4", "#2ca02c", "#ff7f0e", "#d62728"]
    ax.pie(values, labels=labels, autopct="%1.1f%%", colors=colors, startangle=90)
    ax.set_title("Win Rate by Method (per gene, v2)")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "04_method_win_rate_v2.png", dpi=150)
    plt.close(fig)
    print(f"[done] {FIGURES_DIR / '04_method_win_rate_v2.png'}")


def plot_truth_vs_estimate(df_truth, df_abundance):
    """散点图：真实值 vs EM 估计值（log2 尺度）."""
    merged = df_truth.merge(df_abundance, on=["gene", "isoform"])
    merged = merged[merged["em_like"] > 0]
    log2_truth = np.log2(merged["truth"])
    log2_est = np.log2(merged["em_like"])

    fig, ax = plt.subplots(figsize=(7, 7))
    ax.scatter(log2_truth, log2_est, alpha=0.3, s=10)
    ax.plot([log2_truth.min(), log2_truth.max()], [log2_truth.min(), log2_truth.max()], "r--", alpha=0.5)
    ax.set_xlabel("log2(true θ)")
    ax.set_ylabel("log2(estimated θ)")
    ax.set_title("EM Estimate vs Truth (v2)")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "05_truth_vs_estimate_v2.png", dpi=150)
    plt.close(fig)
    print(f"[done] {FIGURES_DIR / '05_truth_vs_estimate_v2.png'}")


def plot_coverage_distribution():
    rows = []
    with open(RESULTS_DIR / "proteoform_uncertainty.tsv", "r", encoding="utf-8") as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        for row in reader:
            rows.append(row)

    # 按基因合并，计算覆盖率
    # 需要 truth
    truth_df = load_truth()
    abund_df = load_abundance()
    merged = truth_df.merge(abund_df, on=["gene", "isoform"])
    uncertainty_df = pd.DataFrame(rows)
    uncertainty_df["lo_90"] = uncertainty_df["lo_90"].astype(float)
    uncertainty_df["hi_90"] = uncertainty_df["hi_90"].astype(float)
    uncertainty_df["se"] = uncertainty_df["se"].astype(float)
    merged = merged.merge(uncertainty_df, on=["gene", "isoform"])

    by_gene = merged.groupby("gene")
    coverages = []
    for gene, group in by_gene:
        covered = ((group["lo_90"] <= group["truth"]) & (group["truth"] <= group["hi_90"])).sum()
        coverages.append(covered / len(group))

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(coverages, bins=20, alpha=0.7, edgecolor="black")
    ax.axvline(0.9, color="r", linestyle="--", label="nominal 0.90")
    ax.set_xlabel("Per-gene 90% CI coverage")
    ax.set_ylabel("Number of genes")
    ax.set_title("Coverage Distribution (v2)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "06_coverage_distribution_v2.png", dpi=150)
    plt.close(fig)
    print(f"[done] {FIGURES_DIR / '06_coverage_distribution_v2.png'}")


def main():
    df = load_method_comparison()
    df_truth = load_truth()
    df_abundance = load_abundance()

    plot_method_comparison_box(df)
    plot_scenario_comparison(df)
    plot_shared_peptide_effect(df)
    plot_win_rates(df)
    plot_truth_vs_estimate(df_truth, df_abundance)
    plot_coverage_distribution()

    print(f"\n[done] 所有 v2 图表已保存到 {FIGURES_DIR}")


if __name__ == "__main__":
    main()
