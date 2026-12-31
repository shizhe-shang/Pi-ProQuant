#!/usr/bin/env python3
"""run_hye_multirun.py — 用多个 HYE PeptideSummary run 的平均强度构建半合成数据.

输入:
  - data_full/PXD002952/DIAumpire_*_PeptideSummary.tsv（4 个 run）
  - matrices/peptide_map_human.tsv
  - sim_hye/gene_model_inputs.pkl（复用 run_hye_semisynthetic.py 选中的基因与真实 theta）
输出:
  - sim_hye_multirun/sim_peptide_matrix.csv
  - sim_hye_multirun/sim_truth.tsv
  - results_hye_multirun/（EM 估计、对比指标）
"""

import csv
import json
import math
import pickle
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))
from proteoform_quant import (
    build_equivalence,
    EquivalenceConfig,
    em_fit,
    intensity_to_counts,
    unique_only,
    proportional,
    ProteoformMultinomialTorch,
    rmse,
    mae,
)

SIM_DIR = Path("./sim_hye_multirun")
SIM_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR = Path("./results_hye_multirun")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

PEPTIDE_SUMMARIES = [
    Path("./data_full/PXD002952/DIAumpire_5600_32_PeptideSummary.tsv"),
    Path("./data_full/PXD002952/DIAumpire_HYE124_TTOF5600_32fix_PeptideSummary_201604130917.tsv"),
    Path("./data_full/PXD002952/DIAumpire_5600_64_PeptideSummary.tsv"),
    Path("./data_full/PXD002952/DIAumpire_HYE124_TTOF5600_64var_PeptideSummary_201604130927.tsv"),
]
_PEPTIDE_MAP_HUMAN = Path("./matrices/peptide_map_human.tsv")
PEPTIDE_MAP = _PEPTIDE_MAP_HUMAN if _PEPTIDE_MAP_HUMAN.exists() else Path("./matrices/peptide_map.tsv")


def load_hye_human_peptide_intensities(paths):
    """加载多个 HYE PeptideSummary，返回 peptide -> 跨 run 平均 MS1 强度."""
    peptide_intensities = defaultdict(list)
    for p in paths:
        with open(p, "r", encoding="utf-8") as fh:
            reader = csv.DictReader(fh, delimiter="\t")
            ms1_cols = [c for c in reader.fieldnames if "_MS1" in c]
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
                    peptide_intensities[seq].append(sum(vals) / len(vals))
    # 取平均
    return {seq: sum(vals) / len(vals) for seq, vals in peptide_intensities.items() if vals}


def simulate_from_hye(
    N_raw, w, theta, hye_class_intensities, cv, missing_rate, rng
):
    from proteoform_quant.model import class_probs
    A = N_raw / np.maximum(w, 1.0)[None, :]
    p = class_probs(theta, A, w)
    p = np.maximum(p, 0.0)
    p /= p.sum()
    gene_total = hye_class_intensities.sum()
    Y = gene_total * p
    if cv > 0:
        sigma = math.sqrt(math.log(1 + cv**2))
        noise = rng.lognormal(mean=-sigma**2 / 2, sigma=sigma, size=len(Y))
        Y *= noise
    if missing_rate > 0:
        probs = missing_rate * (1.0 / (1.0 + np.exp(2.0 * (np.log1p(Y) - np.median(np.log1p(Y))))))
        missing = rng.random(len(Y)) < probs
        Y[missing] = 0.0
    return Y


def main():
    rng = np.random.default_rng(20260812)
    config = EquivalenceConfig()

    # 加载多 run HYE 强度和原有基因模型输入
    print("[1/4] 加载多 run HYE 肽段强度...")
    peptide_intensity = load_hye_human_peptide_intensities(PEPTIDE_SUMMARIES)
    print(f"      跨 {len(PEPTIDE_SUMMARIES)} 个 run，共 {len(peptide_intensity)} 条人源肽段")

    print("[2/4] 加载原有基因模型输入...")
    with open(Path("./sim_hye") / "gene_model_inputs.pkl", "rb") as fh:
        gene_model_inputs = pickle.load(fh)
    print(f"      复用 {len(gene_model_inputs)} 个基因")

    # 构建多 run 肽段映射
    gene_peptide_isoforms = defaultdict(lambda: defaultdict(set))
    gene_intensity = defaultdict(dict)
    with open(PEPTIDE_MAP, "r", encoding="utf-8") as fh:
        reader = csv.reader(fh, delimiter="\t")
        next(reader)
        for row in reader:
            if len(row) < 3:
                continue
            peptide, gene = row[0], row[1]
            if not gene or ";" in gene:
                continue
            accs = [a for a in row[2].split(";") if a]
            if peptide in peptide_intensity and accs:
                gene_peptide_isoforms[gene][peptide].update(accs)
                gene_intensity[gene][peptide] = peptide_intensity[peptide]
    gene_peptide_isoforms = {
        g: {p: list(isos) for p, isos in peps.items()}
        for g, peps in gene_peptide_isoforms.items()
    }

    # 只保留原有基因
    selected_genes = {g["gene"] for g in gene_model_inputs}
    truth_rows = []
    peptide_matrix_rows = []
    peptide_header = None
    rows = []

    print("[3/4] 生成多 run 半合成数据并拟合...")
    for g in gene_model_inputs:
        gene = g["gene"]
        isoforms = g["isoforms"]
        theta_B = g["theta_B"]
        T = len(isoforms)

        # 从多 run 映射重建等价类（可能比原有更多肽段）
        pep_to_isos = gene_peptide_isoforms.get(gene, {})
        if not pep_to_isos:
            continue
        # 取与原有相同的 isoform 集合
        isoforms = sorted(set(iso for isos in pep_to_isos.values() for iso in isos))
        if len(isoforms) != T:
            continue

        peptides, N_raw, w, A, _ = build_equivalence(pep_to_isos, isoforms, config)

        class_key_to_idx = {}
        for i, pep in enumerate(peptides):
            key = tuple(sorted(pep_to_isos[pep]))
            class_key_to_idx[key] = i
        class_intensity = np.zeros(len(peptides))
        for p, isos in pep_to_isos.items():
            key = tuple(sorted(isos))
            idx = class_key_to_idx[key]
            class_intensity[idx] += gene_intensity[gene].get(p, 0.0)

        if class_intensity.sum() <= 0:
            continue

        Y_B = simulate_from_hye(N_raw, w, theta_B, class_intensity, 0.15, 0.10, rng)
        Y_B_counts, _ = intensity_to_counts(Y_B)

        # 保存 truth
        for i, iso in enumerate(isoforms):
            truth_rows.append({
                "gene": gene,
                "isoform": iso,
                "scenario": g["scenario"],
                "theta_B": theta_B[i],
                "gene_total_hye": float(class_intensity.sum()),
            })

        # 保存肽段矩阵
        for m, pep in enumerate(peptides):
            row = {"peptide": pep, "gene": gene, "isoforms": ";".join(sorted(pep_to_isos[pep]))}
            row["B"] = Y_B[m]
            row["hye_class_intensity"] = class_intensity[m]
            peptide_matrix_rows.append(row)
            if peptide_header is None:
                peptide_header = list(row.keys())

        # 拟合
        theta_em = em_fit(Y_B_counts, N_raw, w, init="proportional", alpha=2.0, min_abund=1e-4)
        theta_uq = unique_only(Y_B_counts, N_raw, w)
        if np.any(np.isnan(theta_uq)):
            theta_uq = np.full(T, 1.0 / T)
        theta_prop = proportional(Y_B_counts, N_raw, w)

        # Multinomial Torch
        try:
            model_multi = ProteoformMultinomialTorch(T, init_theta=theta_em.copy())
            res_multi = model_multi.fit(Y_B_counts, A, w, lr=0.05, max_iter=3000, tol=1e-9)
            theta_multi = res_multi["theta_hat"]
        except Exception as e:
            print(f"[warn] {gene} MultinomialTorch failed: {e}")
            theta_multi = np.full(T, np.nan)

        rows.append({
            "gene": gene,
            "rmse_em": rmse(theta_em, theta_B),
            "mae_em": mae(theta_em, theta_B),
            "rmse_multi": rmse(theta_multi, theta_B),
            "mae_multi": mae(theta_multi, theta_B),
            "rmse_unique": rmse(theta_uq, theta_B),
            "mae_unique": mae(theta_uq, theta_B),
            "rmse_prop": rmse(theta_prop, theta_B),
            "mae_prop": mae(theta_prop, theta_B),
        })

    # 保存
    with open(SIM_DIR / "sim_truth.tsv", "w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["gene", "isoform", "scenario", "theta_B", "gene_total_hye"], delimiter="\t")
        writer.writeheader()
        writer.writerows(truth_rows)

    with open(SIM_DIR / "sim_peptide_matrix.csv", "w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=peptide_header, delimiter="\t")
        writer.writeheader()
        writer.writerows(peptide_matrix_rows)

    with open(RESULTS_DIR / "method_comparison.tsv", "w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=[
            "gene", "rmse_em", "mae_em", "rmse_multi", "mae_multi",
            "rmse_unique", "mae_unique", "rmse_prop", "mae_prop"
        ], delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)

    metrics = {}
    for method in ["em", "multi", "unique", "prop"]:
        rmse_vals = [r[f"rmse_{method}"] for r in rows if not math.isnan(r[f"rmse_{method}"])]
        mae_vals = [r[f"mae_{method}"] for r in rows if not math.isnan(r[f"mae_{method}"])]
        metrics[method] = {
            "n_genes": len(rows),
            "rmse_mean": float(np.mean(rmse_vals)),
            "rmse_median": float(np.median(rmse_vals)),
            "mae_mean": float(np.mean(mae_vals)),
            "mae_median": float(np.median(mae_vals)),
        }

    with open(RESULTS_DIR / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    print("\n===== 多 run HYE 半合成实验汇总 =====")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
