#!/usr/bin/env python3
"""visualize_hye_multirun.py — 为多 run HYE 半合成结果生成可视化."""

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RESULTS_DIR = Path("./results_hye_multirun")
FIGURES_DIR = RESULTS_DIR / "figures"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)


def load_method_comparison():
    rows = []
    with open(RESULTS_DIR / "method_comparison.tsv", "r", encoding="utf-8") as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        for row in reader:
            rows.append({
                "gene": row["gene"],
                "em": float(row["mae_em"]),
                "multi": float(row["mae_multi"]),
                "unique": float(row["mae_unique"]),
                "prop": float(row["mae_prop"]),
            })
    return pd.DataFrame(rows)


def plot_method_comparison_box(df):
    methods = ["em", "multi", "unique", "prop"]
    labels = ["EM", "PyTorch Multinomial", "unique_only", "proportional"]
    fig, ax = plt.subplots(figsize=(9, 5))
    data = [df[m].dropna().values for m in methods]
    bp = ax.boxplot(data, labels=labels, patch_artist=True, showfliers=False)
    colors = ["#1f77b4", "#2ca02c", "#ff7f0e", "#d62728"]
    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.5)
    ax.set_ylabel("MAE (|log2 error|)")
    ax.set_title("Method MAE Comparison (HYE multi-run semi-synthetic)")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "01_method_mae_boxplot_multirun.png", dpi=150)
    plt.close(fig)
    print(f"[done] {FIGURES_DIR / '01_method_mae_boxplot_multirun.png'}")


def plot_win_rates(df):
    wins = {m: 0 for m in ["em", "multi", "unique", "prop"]}
    ties = 0
    for _, row in df.iterrows():
        vals = {m: row[m] for m in wins}
        valid = {k: v for k, v in vals.items() if not np.isnan(v)}
        if not valid:
            continue
        min_v = min(valid.values())
        winners = [k for k, v in valid.items() if v == min_v]
        if len(winners) == 1:
            wins[winners[0]] += 1
        else:
            ties += 1

    fig, ax = plt.subplots(figsize=(6, 5))
    labels = list(wins.keys()) + ["tie"]
    values = list(wins.values()) + [ties]
    colors = ["#1f77b4", "#2ca02c", "#ff7f0e", "#d62728", "#9467bd"]
    ax.pie(values, labels=labels, autopct="%1.1f%%", colors=colors, startangle=90)
    ax.set_title("Win Rate by Method (per gene, HYE multi-run)")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "02_method_win_rate_multirun.png", dpi=150)
    plt.close(fig)
    print(f"[done] {FIGURES_DIR / '02_method_win_rate_multirun.png'}")


def main():
    df = load_method_comparison()
    plot_method_comparison_box(df)
    plot_win_rates(df)
    print(f"\n[done] 所有多 run 图表已保存到 {FIGURES_DIR}")


if __name__ == "__main__":
    main()
