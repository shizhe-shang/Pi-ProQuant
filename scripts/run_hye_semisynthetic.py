#!/usr/bin/env python3
"""run_hye_semisynthetic.py — 用 PXD002952 HYE 真实肽段强度构建半合成异构体数据并验证 EM.

输入:
  - data_full/PXD002952/DIAumpire_5600_32_PeptideSummary.tsv (HYE 真实肽段强度)
  - matrices/peptide_map_human.tsv (人源 isoform 肽段映射)
输出:
  - sim_hye/sim_truth.tsv
  - sim_hye/sim_peptide_matrix.csv
  - results_hye/proteoform_abundance.tsv
  - results_hye/proteoform_uncertainty.tsv
  - results_hye/proteoform_identifiability.tsv
  - results_hye/method_comparison.tsv
  - results_hye/metrics.json
  - results_hye/figures/
"""

import csv
import json
import math
import pickle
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
    select_genes_with_shared,
    generate_truth,
    rmse,
    mae,
    coverage,
)

SIM_DIR = Path("./sim_hye")
SIM_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR = Path("./results_hye")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR = RESULTS_DIR / "figures"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

HYE_TSV = Path("./data_full/PXD002952/DIAumpire_5600_32_PeptideSummary.tsv")
PEPTIDE_MAP = Path("./matrices/peptide_map_human.tsv")

N_GENES = 200
CV = 0.15
MISSING_RATE = 0.10
SEED = 20260812
N_BOOT = 200  # bootstrap 次数（TODO_SUBMISSION 1.3：B≥200）
SCENARIOS = ["one_const_one_diff", "opposite", "same_direction", "low_abundance"]


def load_hye_human_peptide_intensities(path: Path):
    """加载 HYE PeptideSummary，返回 peptide -> 平均 MS1 强度."""
    peptide_intensity = {}
    with open(path, "r", encoding="utf-8") as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        ms1_cols = [c for c in reader.fieldnames if "_MS1" in c]
        if not ms1_cols:
            raise ValueError("未找到 MS1 强度列")
        for row in reader:
            protein = row.get("Protein", "")
            if not protein or "HUMAN" not in protein.upper():
                continue
            seq = row.get("Sequence", "")
            if not seq:
                continue
            vals = []
            for c in ms1_cols:
                v = row.get(c, "")
                if v and float(v) > 0:
                    vals.append(float(v))
            if vals:
                peptide_intensity[seq] = sum(vals) / len(vals)
    return peptide_intensity, ms1_cols


def build_hye_gene_map(peptide_map_path: Path, peptide_intensity: dict):
    """从 peptide_map 与 HYE 肽段强度构建基因级映射。

    返回:
      gene_peptide_isoforms: dict gene -> peptide -> [isoforms]
      gene_intensity: dict gene -> peptide -> intensity
    """
    gene_peptide_isoforms = defaultdict(lambda: defaultdict(set))
    gene_intensity = defaultdict(dict)
    with open(peptide_map_path, "r", encoding="utf-8") as fh:
        reader = csv.reader(fh, delimiter="\t")
        next(reader)
        for row in reader:
            peptide = row[0]
            gene = row[1]
            accs = row[2].split(";")
            if peptide in peptide_intensity:
                gene_peptide_isoforms[gene][peptide].update(accs)
                gene_intensity[gene][peptide] = peptide_intensity[peptide]
    # 转为 list
    gene_peptide_isoforms = {
        g: {p: list(isos) for p, isos in peps.items()}
        for g, peps in gene_peptide_isoforms.items()
    }
    return gene_peptide_isoforms, gene_intensity


def simulate_from_hye(
    N_raw: np.ndarray,
    w: np.ndarray,
    theta: np.ndarray,
    hye_class_intensities: np.ndarray,
    cv: float,
    missing_rate: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """用 HYE 真实类别强度作为 gene_total 尺度，生成半合成强度。

    模型: gene_total = sum(HYE_class); 期望 Y_m = gene_total * p_m(theta);
    再加 log-normal 噪声与 MNAR 缺失.
    """
    from proteoform_quant.model import class_probs

    A = N_raw / np.maximum(w, 1.0)[None, :]
    p = class_probs(theta, A, w)
    p = np.maximum(p, 0.0)
    p /= p.sum()
    gene_total = hye_class_intensities.sum()
    Y = gene_total * p

    # log-normal 噪声
    if cv > 0:
        sigma = math.sqrt(math.log(1 + cv**2))
        noise = rng.lognormal(mean=-sigma**2 / 2, sigma=sigma, size=len(Y))
        Y *= noise

    # MNAR 缺失
    if missing_rate > 0:
        probs = missing_rate * (1.0 / (1.0 + np.exp(2.0 * (np.log1p(Y) - np.median(np.log1p(Y))))))
        missing = rng.random(len(Y)) < probs
        Y[missing] = 0.0

    return Y


def intensity_to_counts(Y: np.ndarray) -> tuple:
    """把连续强度转为整数计数，保留相对比例。"""
    scale = max(np.median(Y[Y > 0]), 1.0) / 100.0 if np.any(Y > 0) else 1.0
    return np.round(Y / scale).astype(int), scale


def gene_has_unique_peptide(peptide_to_isoforms, isoforms):
    for isos in peptide_to_isoforms.values():
        if len(isos) == 1:
            return True
    return False


def main():
    rng = np.random.default_rng(SEED)
    boot_seconds = [0.0]
    boot_rng = np.random.default_rng(SEED + 100000)  # 独立的 bootstrap RNG
    config = EquivalenceConfig()

    # 1. 加载 HYE 真实人源肽段强度
    print("[1/5] 加载 HYE 真实肽段强度...")
    peptide_intensity, ms1_cols = load_hye_human_peptide_intensities(HYE_TSV)
    print(f"      HYE 人源肽段数: {len(peptide_intensity)}, MS1 列: {ms1_cols}")

    # 2. 与 peptide_map_human 取交集并按基因分组
    print("[2/5] 与 peptide_map_human.tsv 构建基因级映射...")
    gene_peptide_isoforms, gene_intensity = build_hye_gene_map(PEPTIDE_MAP, peptide_intensity)
    print(f"      HYE 覆盖基因数: {len(gene_peptide_isoforms)}")

    # 3. 筛选有共享肽段且至少有一个 unique 肽段的基因
    print("[3/5] 筛选有共享肽段且至少含一个 unique 肽段的基因...")
    candidates = []
    for gene, pep_to_isos in gene_peptide_isoforms.items():
        isoforms = sorted(set(iso for isos in pep_to_isos.values() for iso in isos))
        if not (2 <= len(isoforms) <= 5):
            continue
        n_shared = sum(1 for isos in pep_to_isos.values() if len(isos) > 1)
        if n_shared < 1:
            continue
        has_unique = any(len(isos) == 1 for isos in pep_to_isos.values())
        if not has_unique:
            continue
        candidates.append((gene, pep_to_isos, isoforms))

    n_genes = min(N_GENES, len(candidates))
    if n_genes < N_GENES:
        print(f"[warn] 只有 {len(candidates)} 个基因满足条件，使用 {n_genes} 个")
    indices = rng.choice(len(candidates), size=n_genes, replace=False)
    sampled = [candidates[i] for i in indices]
    print(f"      选中 {len(sampled)} 个基因")

    # 4. 生成半合成数据并估计
    print("[4/5] 生成半合成强度并运行 EM...")
    truth_rows = []
    peptide_matrix_rows = []
    peptide_header = None
    per_gene_results = defaultdict(list)
    gene_model_inputs = []

    for gene, pep_to_isos, isoforms in sampled:
        scenario = rng.choice(SCENARIOS)
        theta_A, theta_B = generate_truth(isoforms, scenario, rng)

        peptides, N_raw, w, A, isoforms_out = build_equivalence(pep_to_isos, isoforms, config)
        T = len(isoforms)

        # HYE 类别强度：等价类内所有肽段强度求和
        class_key_to_idx = {}
        for i, pep in enumerate(peptides):
            key = tuple(sorted(pep_to_isos[pep]))
            class_key_to_idx[key] = i
        class_intensity = np.zeros(len(peptides))
        for p, isos in pep_to_isos.items():
            key = tuple(sorted(isos))
            idx = class_key_to_idx[key]
            class_intensity[idx] += gene_intensity[gene].get(p, 0.0)

        # 过滤 gene_total 为 0 的基因
        if class_intensity.sum() <= 0:
            continue

        Y_A = simulate_from_hye(N_raw, w, theta_A, class_intensity, CV, MISSING_RATE, rng)
        Y_B = simulate_from_hye(N_raw, w, theta_B, class_intensity, CV, MISSING_RATE, rng)

        has_unique = gene_has_unique_peptide(pep_to_isos, isoforms)
        n_shared = sum(1 for isos in pep_to_isos.values() if len(isos) > 1)
        n_unique = sum(1 for isos in pep_to_isos.values() if len(isos) == 1)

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
                "gene_total_hye": float(class_intensity.sum()),
            })

        # 保存肽段矩阵
        for m, pep in enumerate(peptides):
            row = {"peptide": pep, "gene": gene, "isoforms": ";".join(sorted(pep_to_isos[pep]))}
            row["A"] = Y_A[m]
            row["B"] = Y_B[m]
            row["hye_class_intensity"] = class_intensity[m]
            peptide_matrix_rows.append(row)
            if peptide_header is None:
                peptide_header = list(row.keys())

        # 估计 condition B
        Y_B_counts, scale = intensity_to_counts(Y_B)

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

        theta_uq = unique_only(Y_B_counts, N_raw, w)
        if np.any(np.isnan(theta_uq)):
            theta_uq = np.full(T, 1.0 / T)

        theta_prop = proportional(Y_B_counts, N_raw, w)

        # 保存模型输入，供 PyTorch 等下游直接加载
        gene_model_inputs.append({
            "gene": gene,
            "isoforms": isoforms,
            "scenario": scenario,
            "N_raw": N_raw,
            "w": w,
            "A": A,
            "Y_B": Y_B,
            "Y_B_counts": Y_B_counts,
            "theta_A": theta_A,
            "theta_B": theta_B,
            "theta_em": theta_em,
            "peptides": peptides,
        })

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

    # 保存 truth 与肽段矩阵
    with open(SIM_DIR / "sim_truth.tsv", "w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=[
            "gene", "isoform", "scenario", "theta_A", "theta_B", "has_unique", "n_unique", "n_shared", "gene_total_hye"
        ], delimiter="\t")
        writer.writeheader()
        writer.writerows(truth_rows)

    with open(SIM_DIR / "sim_peptide_matrix.csv", "w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=peptide_header, delimiter="\t")
        writer.writeheader()
        writer.writerows(peptide_matrix_rows)

    with open(SIM_DIR / "gene_model_inputs.pkl", "wb") as fh:
        pickle.dump(gene_model_inputs, fh)

    print(f"      truth rows: {len(truth_rows)}, peptide matrix rows: {len(peptide_matrix_rows)}, model inputs: {len(gene_model_inputs)}")

    # 5. 评估
    print("[5/5] 评估与保存...")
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

    # 保存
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

    for method in ["wald", "logit", "log", "beta", "boot", "bclogit"]:
        key = f"coverage_{method}"
        valid = [r[key] for r in coverage_records if not math.isnan(r[key])]
        metrics[key] = {
            "mean": float(np.mean(valid)),
            "median": float(np.median(valid)),
            "n": len(valid),
        }

    # 按真值分层的 pooled 覆盖率（跨所有 isoform，TODO 1.5 验收口径）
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

    print("\n===== HYE 半合成实验汇总 =====")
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
