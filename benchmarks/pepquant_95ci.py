#!/usr/bin/env python3
"""从 gene_model_inputs.pkl 为 PepQuant 重新计算 95% CI，便于与 IsoBayes 95% CI 公平比较."""
import csv
import pickle
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "Bottom-up Quant"))

from proteoform_quant import (
    identifiability_metrics,
    covariance_ci,
    logit_delta_ci,
    overdispersion_factor,
)

PKL = ROOT / "sim_hye" / "gene_model_inputs.pkl"
OUT = Path(__file__).parent / "comparison_results" / "pepquant_95ci.tsv"
OUT.parent.mkdir(parents=True, exist_ok=True)

with open(PKL, "rb") as fh:
    gene_inputs = pickle.load(fh)

rows = []
for rec in gene_inputs:
    gene = rec["gene"]
    isoforms = rec["isoforms"]
    N_raw = rec["N_raw"]
    w = rec["w"]
    A = rec["A"]
    Y_B_counts = rec["Y_B_counts"]
    theta_em = rec["theta_em"]
    info = identifiability_metrics(theta_em, A, w, Y_B_counts.sum())
    phi_hat = overdispersion_factor(Y_B_counts, theta_em, A, w)
    dof = max(len(Y_B_counts) - len(isoforms), 1)
    _, _, lo_wald_95, hi_wald_95 = covariance_ci(theta_em, info, gamma=0.05, overdisp=phi_hat, dof=dof)
    _, lo_logit_95, hi_logit_95 = logit_delta_ci(theta_em, info, gamma=0.05, overdisp=phi_hat, dof=dof)
    for i, iso in enumerate(isoforms):
        rows.append({
            "gene": gene,
            "isoform": iso,
            "theta_em": theta_em[i],
            "lo_wald_95": lo_wald_95[i],
            "hi_wald_95": hi_wald_95[i],
            "lo_logit_95": lo_logit_95[i],
            "hi_logit_95": hi_logit_95[i],
        })

with open(OUT, "w", encoding="utf-8", newline="") as fh:
    writer = csv.DictWriter(fh, fieldnames=rows[0].keys(), delimiter="\t")
    writer.writeheader()
    writer.writerows(rows)

print(f"PepQuant 95% CI 已写入: {OUT} ({len(rows)} isoforms)")
