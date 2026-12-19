#!/usr/bin/env python3
"""run_hye_pytorch.py — 用 PyTorch 可微分模型（NB / Multinomial）重新拟合 HYE 半合成数据.

输入:
  - sim_hye/gene_model_inputs.pkl（由 run_hye_semisynthetic.py 生成，含 N_raw/w/A/Y_B/theta_B）
输出:
  - results_hye/pytorch_comparison.tsv
  - results_hye/metrics.json（追加 pytorch_* 字段）
  - results_hye/figures/07_pytorch_comparison_hye.png
"""

import csv
import json
import math
import pickle
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))
from proteoform_quant import (
    em_fit,
    ProteoformNBTorch,
    ProteoformMultinomialTorch,
    rmse,
    mae,
)

RESULTS_DIR = Path("./results_hye")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR = RESULTS_DIR / "figures"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)


def main():
    with open(Path("./sim_hye") / "gene_model_inputs.pkl", "rb") as fh:
        gene_model_inputs = pickle.load(fh)

    print(f"[info] 加载 {len(gene_model_inputs)} 个基因模型输入，开始 PyTorch 拟合...")

    rows = []
    for g in gene_model_inputs:
        gene = g["gene"]
        N_raw = g["N_raw"]
        w = g["w"]
        A = g["A"]
        Y_B_counts = g["Y_B_counts"]
        theta_true = g["theta_B"]
        T = len(theta_true)

        # EM 基线（与主脚本完全一致）
        theta_em = em_fit(Y_B_counts, N_raw, w, init="proportional", alpha=2.0, min_abund=1e-4)

        # Multinomial Torch
        try:
            model_multi = ProteoformMultinomialTorch(T, init_theta=theta_em.copy())
            res_multi = model_multi.fit(Y_B_counts, A, w, lr=0.05, max_iter=3000, tol=1e-9)
            theta_multi = res_multi["theta_hat"]
        except Exception as e:
            print(f"[warn] {gene} MultinomialTorch failed: {e}")
            theta_multi = np.full(T, np.nan)

        # NB Torch (kappa=1000，接近 Poisson/Multinomial，作为可微分 NB 基线)
        try:
            model_nb = ProteoformNBTorch(T, init_theta=theta_em.copy(), fix_kappa=1000.0)
            res_nb = model_nb.fit(
                Y_B_counts, A, w, alpha=2.0, min_abund=1e-4,
                lr=0.01, max_iter=3000, tol=1e-9
            )
            theta_nb = res_nb["theta_hat"]
        except Exception as e:
            print(f"[warn] {gene} NBTorch failed: {e}")
            theta_nb = np.full(T, np.nan)

        rows.append({
            "gene": gene,
            "rmse_em": rmse(theta_em, theta_true),
            "mae_em": mae(theta_em, theta_true),
            "rmse_multi": rmse(theta_multi, theta_true),
            "mae_multi": mae(theta_multi, theta_true),
            "rmse_nb": rmse(theta_nb, theta_true),
            "mae_nb": mae(theta_nb, theta_true),
        })

    # 保存
    with open(RESULTS_DIR / "pytorch_comparison.tsv", "w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=[
            "gene", "rmse_em", "mae_em", "rmse_multi", "mae_multi", "rmse_nb", "mae_nb"
        ], delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)

    # 汇总
    methods = ["em", "multi", "nb"]
    metrics = {}
    for m in methods:
        rmse_vals = [r[f"rmse_{m}"] for r in rows if not math.isnan(r[f"rmse_{m}"])]
        mae_vals = [r[f"mae_{m}"] for r in rows if not math.isnan(r[f"mae_{m}"])]
        metrics[f"pytorch_{m}"] = {
            "n_genes": len(rows),
            "rmse_mean": float(np.mean(rmse_vals)),
            "rmse_median": float(np.median(rmse_vals)),
            "mae_mean": float(np.mean(mae_vals)),
            "mae_median": float(np.median(mae_vals)),
        }

    # 追加到 metrics.json
    metrics_path = RESULTS_DIR / "metrics.json"
    existing = {}
    if metrics_path.exists():
        with open(metrics_path) as f:
            existing = json.load(f)
    existing.update(metrics)
    with open(metrics_path, "w") as f:
        json.dump(existing, f, indent=2)

    print("\n===== PyTorch 模型汇总 =====")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
