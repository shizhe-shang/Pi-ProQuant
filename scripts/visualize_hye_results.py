#!/usr/bin/env python3
"""visualize_hye_results.py — 为 HYE 半合成异构体定量结果生成可视化图表."""

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RESULTS_DIR = Path("./results_hye")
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
    with open(Path("./sim_hye") / "sim_truth.tsv", "r", encoding="utf-8") as fh:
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
    ax.set_title("Method MAE Comparison (HYE semi-synthetic)")
    ax.set_ylim(0, max([d.max() for d in data if len(d)]) * 1.1)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "01_method_mae_boxplot_hye.png", dpi=150)
    plt.close(fig)
    print(f"[done] {FIGURES_DIR / '01_method_mae_boxplot_hye.png'}")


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
    ax.set_title("Median MAE by Scenario and Method (HYE)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "02_scenario_mae_bar_hye.png", dpi=150)
    plt.close(fig)
    print(f"[done] {FIGURES_DIR / '02_scenario_mae_bar_hye.png'}")


def plot_shared_peptide_effect(df):
    fig, ax = plt.subplots(figsize=(8, 5))
    for method in ["em_like", "proportional"]:
        sub = df[df["method"] == method]
        grouped = sub.groupby("n_shared")["mae"].median().reset_index()
        grouped = grouped[grouped["n_shared"] > 0]
        ax.plot(grouped["n_shared"], grouped["mae"], marker="o", label=method, alpha=0.8)
    ax.set_xlabel("Number of Shared Peptides")
    ax.set_ylabel("Median MAE")
    ax.set_title("Effect of Shared Peptide Count (HYE)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "03_shared_peptide_effect_hye.png", dpi=150)
    plt.close(fig)
    print(f"[done] {FIGURES_DIR / '03_shared_peptide_effect_hye.png'}")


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
    ax.set_title("Win Rate by Method (per gene, HYE)")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "04_method_win_rate_hye.png", dpi=150)
    plt.close(fig)
    print(f"[done] {FIGURES_DIR / '04_method_win_rate_hye.png'}")


def plot_truth_vs_estimate(df_truth, df_abundance):
    merged = df_truth.merge(df_abundance, on=["gene", "isoform"])
    merged = merged[merged["em_like"] > 0]
    log2_truth = np.log2(merged["truth"])
    log2_est = np.log2(merged["em_like"])

    fig, ax = plt.subplots(figsize=(7, 7))
    ax.scatter(log2_truth, log2_est, alpha=0.3, s=10)
    ax.plot([log2_truth.min(), log2_truth.max()], [log2_truth.min(), log2_truth.max()], "r--", alpha=0.5)
    ax.set_xlabel("log2(true θ)")
    ax.set_ylabel("log2(estimated θ)")
    ax.set_title("EM Estimate vs Truth (HYE semi-synthetic)")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "05_truth_vs_estimate_hye.png", dpi=150)
    plt.close(fig)
    print(f"[done] {FIGURES_DIR / '05_truth_vs_estimate_hye.png'}")


def plot_coverage_distribution():
    # 读取 coverage_comparison.tsv
    rows = []
    with open(RESULTS_DIR / "coverage_comparison.tsv", "r", encoding="utf-8") as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        for row in reader:
            rows.append({k: (v if k == "gene" else float(v)) for k, v in row.items()})
    df = pd.DataFrame(rows)

    fig, ax = plt.subplots(figsize=(9, 5))
    methods = ["coverage_wald", "coverage_logit", "coverage_log", "coverage_beta", "coverage_boot", "coverage_bclogit"]
    labels = ["Wald+φ̂+t", "logit Delta+φ̂+t", "log Delta+φ̂+t", "beta/Dirichlet", "parametric bootstrap", "bc_logit bootstrap"]
    colors = ["#1f77b4", "#2ca02c", "#8c564b", "#9467bd", "#ff7f0e", "#7f7f7f"]
    for method, label, color in zip(methods, labels, colors):
        ax.hist(df[method], bins=np.arange(0, 1.05, 0.05), alpha=0.5, edgecolor="black", label=f"{label} (mean={df[method].mean():.2f})", color=color)
    ax.axvline(0.9, color="r", linestyle="--", label="nominal 0.90")
    ax.set_xlabel("Per-gene 90% CI coverage")
    ax.set_ylabel("Number of genes")
    ax.set_title("Coverage Distribution by CI Method (HYE semi-synthetic)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "06_coverage_distribution_hye.png", dpi=150)
    plt.close(fig)
    print(f"[done] {FIGURES_DIR / '06_coverage_distribution_hye.png'}")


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

    plot_pytorch_comparison()
    print(f"\n[done] 所有 HYE 图表已保存到 {FIGURES_DIR}")


def plot_pytorch_comparison():
    """PyTorch Multinomial / NB 与 EM 的 MAE 对比."""
    rows = []
    with open(RESULTS_DIR / "pytorch_comparison.tsv", "r", encoding="utf-8") as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        for row in reader:
            rows.append({
                "gene": row["gene"],
                "em": float(row["mae_em"]),
                "multi": float(row["mae_multi"]),
                "nb": float(row["mae_nb"]),
            })
    df = pd.DataFrame(rows)

    fig, ax = plt.subplots(figsize=(8, 5))
    methods = ["em", "multi", "nb"]
    labels = ["EM", "PyTorch Multinomial", "PyTorch NB (κ=1000)"]
    data = [df[m].dropna().values for m in methods]
    bp = ax.boxplot(data, labels=labels, patch_artist=True, showfliers=False)
    colors = ["#1f77b4", "#2ca02c", "#ff7f0e"]
    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.5)
    ax.set_ylabel("MAE (|log2 error|)")
    ax.set_title("PyTorch Model MAE Comparison (HYE semi-synthetic)")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "07_pytorch_comparison_hye.png", dpi=150)
    plt.close(fig)
    print(f"[done] {FIGURES_DIR / '07_pytorch_comparison_hye.png'}")


if __name__ == "__main__":
    main()
