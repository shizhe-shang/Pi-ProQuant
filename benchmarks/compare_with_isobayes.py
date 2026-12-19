#!/usr/bin/env python3
"""汇总 PepQuant 与 IsoBayes 在 HYE 半合成数据上的对比指标."""
import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parent.parent
PEP_RESULT = ROOT / "results_hye"
TRUTH = ROOT / "sim_hye" / "sim_truth.tsv"
ISO_OUT = Path(__file__).parent / "isobayes_hye_output" / "isobayes_hye_isoform_abundance.tsv"
OUT_DIR = Path(__file__).parent / "comparison_results"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def load_truth():
    rows = []
    with open(TRUTH, "r", encoding="utf-8") as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            if r["theta_B"]:
                rows.append({
                    "gene": r["gene"],
                    "isoform": r["isoform"],
                    "theta_B": float(r["theta_B"]),
                })
    return rows


PEP_CI = Path(__file__).parent / "comparison_results" / "pepquant_95ci.tsv"


def load_pepquant():
    abundance = {}
    ci = {}
    with open(PEP_CI, "r", encoding="utf-8") as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            abundance[(r["gene"], r["isoform"])] = float(r["theta_em"])
            ci[(r["gene"], r["isoform"])] = {
                "lo_95": float(r["lo_wald_95"]),
                "hi_95": float(r["hi_wald_95"]),
            }
    return abundance, ci


def load_isobayes():
    est = {}
    ci = {}
    with open(ISO_OUT, "r", encoding="utf-8") as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        cols = reader.fieldnames
        # 兼容列名
        iso_col = next((c for c in cols if c.lower() == "isoform"), None)
        gene_col = next((c for c in cols if c.lower() == "gene"), None)
        pi_col = next((c for c in cols if c.lower() == "pi_norm"), None)
        lo_col = next((c for c in cols if "pi_norm_ci_lb" in c.lower()), None)
        hi_col = next((c for c in cols if "pi_norm_ci_ub" in c.lower()), None)
        if not all([iso_col, gene_col, pi_col, lo_col, hi_col]):
            print("IsoBayes 输出列不匹配:", cols)
            sys.exit(1)
        for r in reader:
            est[(r[gene_col], r[iso_col])] = float(r[pi_col])
            ci[(r[gene_col], r[iso_col])] = {"lo_95": float(r[lo_col]), "hi_95": float(r[hi_col])}
    return est, ci


def mae(est, truth):
    return float(np.mean(np.abs(np.log2(est) - np.log2(truth))))


def rmse(est, truth):
    return float(np.sqrt(np.mean((np.log2(est) - np.log2(truth)) ** 2)))


def coverage(est, lo, hi, truth):
    return float(np.mean((lo <= truth) & (truth <= hi)))


def main():
    truth = load_truth()
    pep_est, pep_ci = load_pepquant()
    if not ISO_OUT.exists():
        print(f"IsoBayes 结果尚未生成: {ISO_OUT}")
        sys.exit(0)
    iso_est, iso_ci = load_isobayes()

    matched = []
    for t in truth:
        key = (t["gene"], t["isoform"])
        if key not in pep_est or key not in iso_est:
            continue
        theta = t["theta_B"]
        if theta <= 0 or pep_est[key] <= 0 or iso_est[key] <= 0:
            continue
        matched.append({
            "gene": key[0],
            "isoform": key[1],
            "truth": theta,
            "pepquant": pep_est[key],
            "isobayes": iso_est[key],
            "pepquant_lo95": pep_ci[key]["lo_95"],
            "pepquant_hi95": pep_ci[key]["hi_95"],
            "isobayes_lo95": iso_ci[key]["lo_95"],
            "isobayes_hi95": iso_ci[key]["hi_95"],
        })

    print(f"匹配到 {len(matched)} 个 isoform（truth > 0 且两方法均估计 > 0）")
    if not matched:
        return

    # 全局 pooled 指标
    truth_arr = np.array([r["truth"] for r in matched])
    pep_arr = np.array([r["pepquant"] for r in matched])
    iso_arr = np.array([r["isobayes"] for r in matched])

    summary = {
        "n_isoforms": len(matched),
        "n_genes": len(set(r["gene"] for r in matched)),
        "pepquant_mae_pooled": mae(pep_arr, truth_arr),
        "pepquant_rmse_pooled": rmse(pep_arr, truth_arr),
        "isobayes_mae_pooled": mae(iso_arr, truth_arr),
        "isobayes_rmse_pooled": rmse(iso_arr, truth_arr),
        "pepquant_coverage_95": coverage(
            pep_arr,
            np.array([r["pepquant_lo95"] for r in matched]),
            np.array([r["pepquant_hi95"] for r in matched]),
            truth_arr,
        ),
        "isobayes_coverage_95": coverage(
            iso_arr,
            np.array([r["isobayes_lo95"] for r in matched]),
            np.array([r["isobayes_hi95"] for r in matched]),
            truth_arr,
        ),
    }

    # 按基因中位数指标
    by_gene = defaultdict(list)
    for r in matched:
        by_gene[r["gene"]].append(r)

    per_gene = []
    for gene, rows in by_gene.items():
        truth_g = np.array([r["truth"] for r in rows])
        pep_g = np.array([r["pepquant"] for r in rows])
        iso_g = np.array([r["isobayes"] for r in rows])
        per_gene.append({
            "gene": gene,
            "n_iso": len(rows),
            "pepquant_mae": mae(pep_g, truth_g),
            "isobayes_mae": mae(iso_g, truth_g),
            "pepquant_rmse": rmse(pep_g, truth_g),
            "isobayes_rmse": rmse(iso_g, truth_g),
            "pepquant_coverage": coverage(
                pep_g,
                np.array([r["pepquant_lo95"] for r in rows]),
                np.array([r["pepquant_hi95"] for r in rows]),
                truth_g,
            ),
            "isobayes_coverage": coverage(
                iso_g,
                np.array([r["isobayes_lo95"] for r in rows]),
                np.array([r["isobayes_hi95"] for r in rows]),
                truth_g,
            ),
        })

    summary["pepquant_mae_median_by_gene"] = float(np.median([r["pepquant_mae"] for r in per_gene]))
    summary["isobayes_mae_median_by_gene"] = float(np.median([r["isobayes_mae"] for r in per_gene]))
    summary["pepquant_rmse_median_by_gene"] = float(np.median([r["pepquant_rmse"] for r in per_gene]))
    summary["isobayes_rmse_median_by_gene"] = float(np.median([r["isobayes_rmse"] for r in per_gene]))
    summary["pepquant_coverage_median_by_gene"] = float(np.median([r["pepquant_coverage"] for r in per_gene if not math.isnan(r["pepquant_coverage"])]))
    summary["isobayes_coverage_median_by_gene"] = float(np.median([r["isobayes_coverage"] for r in per_gene if not math.isnan(r["isobayes_coverage"])]))

    with open(OUT_DIR / "isobayes_pepquant_comparison.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)

    with open(OUT_DIR / "isobayes_pepquant_per_gene.tsv", "w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=per_gene[0].keys(), delimiter="\t")
        writer.writeheader()
        writer.writerows(per_gene)

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
