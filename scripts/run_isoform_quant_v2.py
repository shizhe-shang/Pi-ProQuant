#!/usr/bin/env python3
"""run_isoform_quant_v2.py — 基于新建模框架生成高共享肽段模拟数据并训练/验证 EM.

输出:
  - sim_v2/sim_truth.tsv
  - sim_v2/sim_peptide_matrix.csv
  - results_v2/proteoform_abundance.tsv
  - results_v2/proteoform_uncertainty.tsv
  - results_v2/proteoform_identifiability.tsv
  - results_v2/metrics.json
  - results_v2/method_comparison.tsv
"""

import csv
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
    logit_delta_ci,
    log_delta_ci,
    beta_dirichlet_ci,
    parametric_bootstrap_ci,
    overdispersion_factor,
    load_peptide_map,
    select_genes_with_shared,
    generate_truth,
    simulate_peptide_intensities,
    rmse,
    mae,
    coverage,
)

SIM_DIR = Path("./sim_v2")
SIM_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR = Path("./results_v2")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

N_GENES = 200
N_TOTAL = 1000
CV = 0.15
MISSING_RATE = 0.10
SEED = 42
N_BOOT = 200  # TODO_SUBMISSION 1.3 要求 B>=200
SCENARIOS = ["one_const_one_diff", "opposite", "same_direction", "low_abundance"]


def gene_has_unique_peptide(peptide_to_isoforms, isoforms):
    """检查基因是否有 unique peptide."""
    for pep, isos in peptide_to_isoforms.items():
        if len(isos) == 1:
            return True
    return False


def main():
    rng = np.random.default_rng(SEED)
    boot_seconds = [0.0]
    boot_rng = np.random.default_rng(SEED + 1)  # bootstrap 专用，独立于数据生成
    config = EquivalenceConfig()

    # 1. 加载 peptide_map 并筛选有共享肽段的基因
    print("[1/4] 加载 peptide_map.tsv 并筛选有共享肽段的基因...")
    gene_peptide_isoforms = load_peptide_map(Path("./matrices/peptide_map.tsv"))
    sampled = select_genes_with_shared(
        gene_peptide_isoforms,
        min_isoforms=2,
        max_isoforms=5,
        min_shared=1,
        require_unique_per_isoform=True,
        human_only=True,
        n_genes=N_GENES,
        rng=rng,
    )
    print(f"      选中 {len(sampled)} 个有共享肽段的基因")

    # 2. 为每个基因构建等价类并生成模拟数据
    print("[2/4] 生成模拟肽段强度与真实丰度...")
    truth_rows = []
    peptide_matrix_rows = []
    peptide_header = None

    per_gene_results = defaultdict(list)

    for gene, pep_to_isos, isoforms in sampled:
        scenario = rng.choice(SCENARIOS)
        theta_A, theta_B = generate_truth(isoforms, scenario, rng)

        peptides, N_raw, w, A, isoforms_out = build_equivalence(pep_to_isos, isoforms, config)
        T = len(isoforms)

        Y_A = simulate_peptide_intensities(N_raw, w, theta_A, N_total=N_TOTAL, cv=CV, missing_rate=MISSING_RATE, rng=rng)
        Y_B = simulate_peptide_intensities(N_raw, w, theta_B, N_total=N_TOTAL, cv=CV, missing_rate=MISSING_RATE, rng=rng)

        has_unique = gene_has_unique_peptide(pep_to_isos, isoforms)
        n_shared = sum(1 for pep, isos in pep_to_isos.items() if len(isos) > 1)
        n_unique = sum(1 for pep, isos in pep_to_isos.items() if len(isos) == 1)

        # 保存 truth
        for i, iso in enumerate(isoforms):
            truth_rows.append({
                "gene": gene,
                "isoform": iso,
                "scenario": scenario,
                "theta_A": theta_A[i],
                "theta_B": theta_B[i],
                "has_unique": int(has_unique),
                "n_unique": n_unique,
                "n_shared": n_shared,
            })

        # 保存肽段矩阵
        for m, pep in enumerate(peptides):
            row = {"peptide": pep, "gene": gene, "isoforms": ";".join(sorted(pep_to_isos[pep]))}
            row["A"] = Y_A[m]
            row["B"] = Y_B[m]
            peptide_matrix_rows.append(row)
            if peptide_header is None:
                peptide_header = list(row.keys())

        # 3. 估计 condition B
        # 先计数化强度
        def intensity_to_counts(Y):
            scale = max(np.median(Y[Y > 0]), 1.0) / 100.0 if np.any(Y > 0) else 1.0
            return np.round(Y / scale).astype(int), scale

        Y_B_counts, scale = intensity_to_counts(Y_B)

        # EM（使用 proportional 初始化与 Dirichlet 先验，防止低丰度塌陷）
        theta_em = em_fit(Y_B_counts, N_raw, w, init="proportional", alpha=2.0, min_abund=1e-4)
        info = identifiability_metrics(theta_em, A, w, Y_B_counts.sum())
        phi_hat = overdispersion_factor(Y_B_counts, theta_em, A, w)
        dof_ci = max(len(Y_B_counts) - T, 1)  # 拟似然自由度: 等价类数 - 自由参数数
        _, se_em, lo_wald, hi_wald = covariance_ci(theta_em, info, gamma=0.10, overdisp=phi_hat, dof=dof_ci)
        _, lo_logit, hi_logit = logit_delta_ci(theta_em, info, gamma=0.10, overdisp=phi_hat, dof=dof_ci)
        _, lo_log, hi_log = log_delta_ci(theta_em, info, gamma=0.10, overdisp=phi_hat, dof=dof_ci)
        _, lo_beta, hi_beta = beta_dirichlet_ci(Y_B_counts, N_raw, w, theta_em, gamma=0.10, info=info, overdisp=phi_hat)
        _t0 = time.perf_counter()
        _, lo_boot, hi_boot, lo_bclogit, hi_bclogit = parametric_bootstrap_ci(
            Y_B_counts, N_raw, w, A, theta_em, gamma=0.10, n_boot=N_BOOT, rng=boot_rng,
            em_kwargs={"init": "proportional", "alpha": 2.0, "min_abund": 1e-4},
            overdisp=phi_hat, method="both"
        )
        boot_seconds[0] += time.perf_counter() - _t0

        # unique_only
        theta_uq = unique_only(Y_B_counts, N_raw, w)
        if np.any(np.isnan(theta_uq)):
            theta_uq = np.full(T, 1.0 / T)

        # proportional
        theta_prop = proportional(Y_B_counts, N_raw, w)

        for i, iso in enumerate(isoforms):
            per_gene_results[gene].append({
                "gene": gene,
                "isoform": iso,
                "scenario": scenario,
                "truth": theta_B[i],
                "em_like": theta_em[i],
                "unique_only": theta_uq[i],
                "proportional": theta_prop[i],
                "se_em": se_em[i],
                "lo_wald": lo_wald[i],
                "hi_wald": hi_wald[i],
                "lo_logit": lo_logit[i],
                "hi_logit": hi_logit[i],
                "lo_log": lo_log[i],
                "hi_log": hi_log[i],
                "lo_beta": lo_beta[i],
                "hi_beta": hi_beta[i],
                "lo_boot": lo_boot[i],
                "hi_boot": hi_boot[i],
                "lo_bclogit": lo_bclogit[i],
                "hi_bclogit": hi_bclogit[i],
                "sigma_min": info["sigma_min"],
                "lambda_min": info["lambda_min"],
                "cond_F": info["cond_F"],
                "phi_overdisp": phi_hat,
                "dof_ci": dof_ci,
                "has_unique": has_unique,
                "n_unique": n_unique,
                "n_shared": n_shared,
            })

    # 保存 truth
    with open(SIM_DIR / "sim_truth.tsv", "w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=[
            "gene", "isoform", "scenario", "theta_A", "theta_B", "has_unique", "n_unique", "n_shared"
        ], delimiter="\t")
        writer.writeheader()
        writer.writerows(truth_rows)

    # 保存肽段矩阵
    with open(SIM_DIR / "sim_peptide_matrix.csv", "w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=peptide_header, delimiter="\t")
        writer.writeheader()
        writer.writerows(peptide_matrix_rows)

    print(f"      truth rows: {len(truth_rows)}, peptide matrix rows: {len(peptide_matrix_rows)}")

    # 3. 评估
    print("[3/4] 评估各方法...")
    method_comparison = []
    abundance_rows = []
    uncertainty_rows = []
    identifiability_rows = []

    for gene, records in per_gene_results.items():
        scenario = records[0]["scenario"]
        has_unique = records[0]["has_unique"]
        n_shared = records[0]["n_shared"]
        n_unique = records[0]["n_unique"]

        truth = np.array([r["truth"] for r in records])
        for method in ["em_like", "unique_only", "proportional"]:
            est = np.array([r[method] for r in records])
            method_comparison.append({
                "gene": gene,
                "scenario": scenario,
                "method": method,
                "rmse": rmse(est, truth),
                "mae": mae(est, truth),
                "max_abs_log2_error": max([abs(math.log2(est[i]/truth[i])) if est[i] > 0 and truth[i] > 0 else float('nan') for i in range(len(truth))]),
                "has_unique": int(has_unique),
                "n_unique": n_unique,
                "n_shared": n_shared,
            })

        # 保存 EM 估计
        for r in records:
            abundance_rows.append({
                "gene": r["gene"],
                "isoform": r["isoform"],
                "condition": "B",
                "em_like": r["em_like"],
                "unique_only": r["unique_only"],
                "proportional": r["proportional"],
            })
            uncertainty_rows.append({
                "gene": r["gene"],
                "isoform": r["isoform"],
                "se": r["se_em"],
                "lo_90": r["lo_logit"],
                "hi_90": r["hi_logit"],
                "lo_wald": r["lo_wald"],
                "hi_wald": r["hi_wald"],
                "lo_logit": r["lo_logit"],
                "hi_logit": r["hi_logit"],
                "lo_log": r["lo_log"],
                "hi_log": r["hi_log"],
                "lo_beta": r["lo_beta"],
                "hi_beta": r["hi_beta"],
                "lo_boot": r["lo_boot"],
                "hi_boot": r["hi_boot"],
                "lo_bclogit": r["lo_bclogit"],
                "hi_bclogit": r["hi_bclogit"],
            })

        identifiability_rows.append({
            "gene": gene,
            "sigma_min": records[0]["sigma_min"],
            "lambda_min": records[0]["lambda_min"],
            "cond_F": records[0]["cond_F"],
            "phi_overdisp": records[0]["phi_overdisp"],
            "identifiable": int(records[0]["sigma_min"] > 1e-10),
        })

    # 覆盖率（按基因），分别计算 Wald、logit、log、beta、bootstrap
    coverage_records = []
    for gene, records in per_gene_results.items():
        truth = np.array([r["truth"] for r in records])
        est = np.array([r["em_like"] for r in records])
        entry = {"gene": gene}
        for method in ["wald", "logit", "log", "beta", "boot", "bclogit"]:
            lo = np.array([r[f"lo_{method}"] for r in records])
            hi = np.array([r[f"hi_{method}"] for r in records])
            entry[f"coverage_{method}"] = coverage(est, lo, hi, truth)
        coverage_records.append(entry)

    # 分层（边界 vs 内部）的 pooled 覆盖率：跨所有 isoform 计算
    stratified = {m: {"boundary": [], "interior": []} for m in ["wald", "logit", "log", "beta", "boot", "bclogit"]}
    for gene, records in per_gene_results.items():
        for r in records:
            layer = "boundary" if (r["truth"] < 0.05 or r["truth"] > 0.95) else "interior"
            for m in ["wald", "logit", "log", "beta", "boot", "bclogit"]:
                lo, hi = r[f"lo_{m}"], r[f"hi_{m}"]
                if math.isnan(lo) or math.isnan(hi):
                    continue
                stratified[m][layer].append(1.0 if lo <= r["truth"] <= hi else 0.0)

    # 保存文件
    with open(RESULTS_DIR / "proteoform_abundance.tsv", "w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["gene", "isoform", "condition", "em_like", "unique_only", "proportional"], delimiter="\t")
        writer.writeheader()
        writer.writerows(abundance_rows)

    with open(RESULTS_DIR / "proteoform_uncertainty.tsv", "w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["gene", "isoform", "se", "lo_90", "hi_90", "lo_wald", "hi_wald", "lo_logit", "hi_logit", "lo_log", "hi_log", "lo_beta", "hi_beta", "lo_boot", "hi_boot", "lo_bclogit", "hi_bclogit"], delimiter="\t")
        writer.writeheader()
        writer.writerows(uncertainty_rows)

    with open(RESULTS_DIR / "proteoform_identifiability.tsv", "w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["gene", "sigma_min", "lambda_min", "cond_F", "phi_overdisp", "identifiable"], delimiter="\t")
        writer.writeheader()
        writer.writerows(identifiability_rows)

    with open(RESULTS_DIR / "method_comparison.tsv", "w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=[
            "gene", "scenario", "method", "rmse", "mae", "max_abs_log2_error", "has_unique", "n_unique", "n_shared"
        ], delimiter="\t")
        writer.writeheader()
        writer.writerows(method_comparison)

    with open(RESULTS_DIR / "coverage_comparison.tsv", "w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["gene", "coverage_wald", "coverage_logit", "coverage_log", "coverage_beta", "coverage_boot", "coverage_bclogit"], delimiter="\t")
        writer.writeheader()
        writer.writerows(coverage_records)

    # 汇总指标
    print("[4/4] 汇总指标...")
    by_method = defaultdict(list)
    for row in method_comparison:
        by_method[row["method"]].append(row)

    metrics = {}
    for method in ["em_like", "unique_only", "proportional"]:
        rows = by_method[method]
        metrics[method] = {
            "n_genes": len(set(r["gene"] for r in rows)),
            "rmse_mean": float(np.mean([r["rmse"] for r in rows if not math.isnan(r["rmse"])])),
            "rmse_median": float(np.median([r["rmse"] for r in rows if not math.isnan(r["rmse"])])),
            "mae_mean": float(np.mean([r["mae"] for r in rows if not math.isnan(r["mae"])])),
            "mae_median": float(np.median([r["mae"] for r in rows if not math.isnan(r["mae"])])),
        }

    # 按是否含 unique 分层
    for method in ["em_like", "unique_only", "proportional"]:
        rows_unique = [r for r in by_method[method] if r["has_unique"]]
        rows_no_unique = [r for r in by_method[method] if not r["has_unique"]]
        metrics[f"{method}_unique"] = {
            "rmse_median": float(np.median([r["rmse"] for r in rows_unique if not math.isnan(r["rmse"])])),
            "mae_median": float(np.median([r["mae"] for r in rows_unique if not math.isnan(r["mae"])])),
        }
        metrics[f"{method}_no_unique"] = {
            "rmse_median": float(np.median([r["rmse"] for r in rows_no_unique if not math.isnan(r["rmse"])])),
            "mae_median": float(np.median([r["mae"] for r in rows_no_unique if not math.isnan(r["mae"])])),
        }

    # 覆盖率：按基因 mean/median + 分层 pooled
    for method in ["wald", "logit", "log", "beta", "boot", "bclogit"]:
        key = f"coverage_{method}"
        valid = [r[key] for r in coverage_records if not math.isnan(r[key])]
        metrics[key] = {
            "mean": float(np.mean(valid)),
            "median": float(np.median(valid)),
            "n": len(valid),
        }
    metrics["coverage_pooled"] = {}
    for m in ["wald", "logit", "log", "beta", "boot", "bclogit"]:
        metrics["coverage_pooled"][m] = {}
        for layer in ["boundary", "interior"]:
            hits = stratified[m][layer]
            metrics["coverage_pooled"][m][layer] = {
                "coverage": float(np.mean(hits)) if hits else float("nan"),
                "n": len(hits),
            }
        all_hits = stratified[m]["boundary"] + stratified[m]["interior"]
        metrics["coverage_pooled"][m]["all"] = {
            "coverage": float(np.mean(all_hits)) if all_hits else float("nan"),
            "n": len(all_hits),
        }

    # 可识别性
    identifiable = [r["identifiable"] for r in identifiability_rows]
    metrics["identifiability"] = {
        "n_genes": len(identifiability_rows),
        "n_identifiable": int(sum(identifiable)),
        "frac_identifiable": float(sum(identifiable) / len(identifiability_rows)),
    }

    phis = [r["phi_overdisp"] for r in identifiability_rows]
    metrics["overdispersion"] = {
        "mean": float(np.mean(phis)),
        "median": float(np.median(phis)),
        "max": float(np.max(phis)),
        "frac_gt_1.5": float(sum(1 for p in phis if p > 1.5) / len(phis)),
    }

    metrics["runtime"] = {
        "bootstrap_seconds_total": round(boot_seconds[0], 1),
        "bootstrap_B": N_BOOT,
    }

    with open(RESULTS_DIR / "metrics.json", "w", encoding="utf-8") as fh:
        json.dump(metrics, fh, indent=2)

    print("\n===== 汇总结果 =====")
    print(json.dumps(metrics, indent=2))
    print(f"\n输出文件:")
    print(f"  {SIM_DIR / 'sim_truth.tsv'}")
    print(f"  {SIM_DIR / 'sim_peptide_matrix.csv'}")
    print(f"  {RESULTS_DIR / 'proteoform_abundance.tsv'}")
    print(f"  {RESULTS_DIR / 'proteoform_uncertainty.tsv'}")
    print(f"  {RESULTS_DIR / 'proteoform_identifiability.tsv'}")
    print(f"  {RESULTS_DIR / 'method_comparison.tsv'}")
    print(f"  {RESULTS_DIR / 'metrics.json'}")


if __name__ == "__main__":
    main()
