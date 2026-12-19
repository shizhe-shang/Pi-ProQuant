#!/usr/bin/env python3
"""汇总 PepQuant 与 SEPepQuant 在 HYE 半合成数据上的对比指标."""
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parent.parent
TRUTH = ROOT / "sim_hye" / "sim_truth.tsv"
PEPQUANT_95CI = Path(__file__).parent / "comparison_results" / "pepquant_95ci.tsv"
SEPEP_OUT = Path(__file__).parent / "sepepquant_hye_output"
SEPEP_QUANT = SEPEP_OUT / "sepep_quant_matrix.txt"
SEPEP_MAP = SEPEP_OUT / "sepep_mapping_table.txt"
OUT_DIR = Path(__file__).parent / "comparison_results"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def load_truth():
    gene_total = {}
    iso_truth = defaultdict(dict)
    with open(TRUTH, "r", encoding="utf-8") as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            gene = r["gene"]
            iso = r["isoform"]
            gene_total[gene] = float(r["gene_total_hye"])
            iso_truth[gene][iso] = float(r["theta_B"])
    return gene_total, iso_truth


def load_pepquant():
    est = {}
    with open(PEPQUANT_95CI, "r", encoding="utf-8") as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            est[(r["gene"], r["isoform"])] = float(r["theta_em"])
    return est


def load_sepepquant():
    """返回 SEPEP -> 强度 以及 SEPEP -> 基因/类别/蛋白列表 的映射."""
    sepep_info = {}
    with open(SEPEP_MAP, "r", encoding="utf-8") as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            label = r["SEPEP_label"]
            sepep_info[label] = {
                "gene": r["sorted_gene_list"],
                "class": label.split("_")[-1],
                "n_mapped_protein": int(r["number_of_mapped_protein"]),
                "n_mapped_gene": int(r["number_of_mapped_gene"]),
                "protein_number_of_gene": int(r["protein_number_of_gene"]),
                "proteins": r["sorted_protein_list"],
            }
    quant = {}
    with open(SEPEP_QUANT, "r", encoding="utf-8") as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        # 列名：idx, sample_B_SEPEP_Intensity, sample_B_SEPEP_Spectral_Count
        int_col = [c for c in reader.fieldnames if "SEPEP_Intensity" in c][0]
        for r in reader:
            quant[r["idx"]] = float(r[int_col])
    return sepep_info, quant


def main():
    gene_total, iso_truth = load_truth()
    pepquant_est = load_pepquant()
    sepep_info, sepep_quant = load_sepepquant()

    # 按基因汇总 SEPEP 强度
    sepep_gene_total = defaultdict(float)
    sepep_class_counts = defaultdict(int)
    for label, info in sepep_info.items():
        gene = info["gene"]
        sepep_gene_total[gene] += sepep_quant.get(label, 0.0)
        sepep_class_counts[info["class"]] += 1

    # 按基因汇总 PepQuant 强度（theta_em * gene_total）
    pepquant_gene_total = defaultdict(float)
    for (gene, iso), theta in pepquant_est.items():
        pepquant_gene_total[gene] += theta * gene_total.get(gene, 0.0)

    # 共同基因
    common_genes = sorted(set(sepep_gene_total.keys()) & set(pepquant_gene_total.keys()) & set(gene_total.keys()))

    # 基因 total 强度的 log2 相关与 MAE
    truth_arr = np.array([gene_total[g] for g in common_genes])
    pepquant_arr = np.array([pepquant_gene_total[g] for g in common_genes])
    sepep_arr = np.array([sepep_gene_total[g] for g in common_genes])

    def log2_mae(a, b):
        return float(np.mean(np.abs(np.log2(a) - np.log2(b))))

    def pearson(a, b):
        return float(np.corrcoef(np.log2(a), np.log2(b))[0, 1])

    summary = {
        "n_genes_overlap": len(common_genes),
        "n_sepeps": len(sepep_info),
        "n_isoforms_pepquant": len(pepquant_est),
        "sepep_class_counts": dict(sepep_class_counts),
        "n_genes_with_single_isoform_sepep": sum(
            1 for g in common_genes
            for label, info in sepep_info.items()
            if info["gene"] == g and info["class"] in ("C1", "C2")
        ),
        "gene_total_log2_mae_pepquant_vs_truth": log2_mae(pepquant_arr, truth_arr),
        "gene_total_log2_mae_sepepquant_vs_truth": log2_mae(sepep_arr, truth_arr),
        "gene_total_pearson_pepquant_vs_truth": pearson(pepquant_arr, truth_arr),
        "gene_total_pearson_sepepquant_vs_truth": pearson(sepep_arr, truth_arr),
        "gene_total_log2_mae_pepquant_vs_sepepquant": log2_mae(pepquant_arr, sepep_arr),
    }

    # 对于 C1/C2 的 SEPEP，可将其视为单 isoform 定量，计算与 truth/PepQuant 的相对比例误差
    single_iso_sepeps = []
    for label, info in sepep_info.items():
        if info["class"] not in ("C1", "C2"):
            continue
        gene = info["gene"]
        if gene not in gene_total or gene not in pepquant_gene_total:
            continue
        total = sepep_gene_total[gene]
        if total <= 0:
            continue
        # C1/C2 的 SEPEP 对应单个蛋白（可能带 NA 占位符），提取非 NA 的 accession
        proteins = [p for p in info["proteins"].split(",") if p and p != "NA"]
        if len(proteins) != 1:
            continue
        iso = proteins[0]
        theta_sepep = sepep_quant.get(label, 0.0) / total
        theta_truth = iso_truth.get(gene, {}).get(iso, None)
        theta_pepquant = pepquant_est.get((gene, iso), None)
        if theta_truth is None or theta_pepquant is None:
            continue
        single_iso_sepeps.append({
            "gene": gene,
            "isoform": iso,
            "sepep_label": label,
            "sepep_theta": theta_sepep,
            "truth_theta": theta_truth,
            "pepquant_theta": theta_pepquant,
        })

    if single_iso_sepeps:
        truth_t = np.array([r["truth_theta"] for r in single_iso_sepeps])
        pep_t = np.array([r["pepquant_theta"] for r in single_iso_sepeps])
        sep_t = np.array([r["sepep_theta"] for r in single_iso_sepeps])
        summary["n_single_isoform_sepeps"] = len(single_iso_sepeps)
        summary["single_iso_mae_pepquant_vs_truth"] = log2_mae(pep_t, truth_t)
        summary["single_iso_mae_sepepquant_vs_truth"] = log2_mae(sep_t, truth_t)
        summary["single_iso_pearson_pepquant_vs_truth"] = pearson(pep_t, truth_t)
        summary["single_iso_pearson_sepepquant_vs_truth"] = pearson(sep_t, truth_t)
    else:
        summary["n_single_isoform_sepeps"] = 0

    with open(OUT_DIR / "sepepquant_pepquant_comparison.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)

    with open(OUT_DIR / "sepepquant_single_isoform.tsv", "w", encoding="utf-8", newline="") as fh:
        if single_iso_sepeps:
            writer = csv.DictWriter(fh, fieldnames=single_iso_sepeps[0].keys(), delimiter="\t")
            writer.writeheader()
            writer.writerows(single_iso_sepeps)

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
