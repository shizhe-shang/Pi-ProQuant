#!/usr/bin/env python3
"""LOO 验证：在 figshare 数据的 No{enzyme}（留一蛋白酶合并）上运行 PepQuant。

输出：external_tools/pepquant_loo_output/{cell}_No{enzyme}_abundance.tsv
口径与 run_pepquant_figshare.py 一致（Y>0、>=2 isoform、>=1 共享、>=1 unique）。
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from proteoform_quant import (
    EquivalenceConfig,
    aggregate_class_intensities,
    build_equivalence,
    covariance_ci,
    em_fit,
    identifiability_metrics,
    intensity_to_counts,
    overdispersion_factor,
)
from prepare_figshare_full import ENZYMES, DATA, build_gene_map, acc2gene, read_folder

INP = Path(__file__).parent / "figshare_full_input"

OUT = Path(__file__).parent / "pepquant_loo_output"
OUT.mkdir(exist_ok=True)


def run_one(cell: str, folder: str, pb2gene: dict, iso2gene: dict):
    t0 = time.time()
    seq2ec, seq2y, _ = read_folder(cell, folder, pb2gene, {})

    genes = {}
    for seq, ec in seq2ec.items():
        y = seq2y.get(seq, 0.0)
        if y <= 0:
            continue
        by_gene = {}
        for a in ec.split("|"):
            if a in iso2gene:
                by_gene.setdefault(iso2gene[a], []).append(a)
        for gene, isos in by_gene.items():
            genes.setdefault(gene, {})[seq] = {"isos": sorted(set(isos)), "y": y}

    rows = []
    n_sel = 0
    for gene, pepdict in sorted(genes.items()):
        iso_set = sorted({i for v in pepdict.values() for i in v["isos"]})
        if len(iso_set) < 2:
            continue
        n_shared = sum(1 for v in pepdict.values() if len(v["isos"]) > 1)
        n_unique = sum(1 for v in pepdict.values() if len(v["isos"]) == 1)
        if n_shared == 0 or n_unique == 0:
            continue
        n_sel += 1

        pep_to_isos = {p: v["isos"] for p, v in pepdict.items()}
        peptides, N_raw, w, A, isoforms = build_equivalence(
            pep_to_isos, iso_set, EquivalenceConfig()
        )
        Y = aggregate_class_intensities(
            pep_to_isos, {p: v["y"] for p, v in pepdict.items()}, isoforms, N_raw
        )
        Y_counts, _ = intensity_to_counts(Y)

        theta = em_fit(Y_counts, N_raw, w, init="proportional", alpha=2.0, min_abund=1e-4)
        info = identifiability_metrics(theta, A, w, Y_counts.sum())
        phi_hat = overdispersion_factor(Y_counts, theta, A, w)
        dof = max(len(Y_counts) - len(isoforms), 1)
        _, _, lo95, hi95 = covariance_ci(theta, info, gamma=0.05, overdisp=phi_hat, dof=dof)
        identifiable = bool(info["sigma_min"] > 1e-10)
        for i, iso in enumerate(isoforms):
            rows.append({
                "gene": gene, "isoform": iso, "theta": theta[i],
                "lo95": lo95[i], "hi95": hi95[i],
                "sigma_min": info["sigma_min"], "identifiable": identifiable,
                "n_peptides": len(pepdict), "n_shared": n_shared,
                "Y_total": float(Y.sum()),
            })

    runtime = time.time() - t0
    df = pd.DataFrame(rows)
    tag = f"{cell}_{folder}"
    df.to_csv(OUT / f"{tag}_abundance.tsv", sep="\t", index=False)
    print(f"[{tag}] 入选基因 {n_sel}，isoform 记录 {len(df)}，运行 {runtime:.1f}s", flush=True)


if __name__ == "__main__":
    for cell, enzymes in ENZYMES.items():
        pb2gene = build_gene_map(cell)
        mmap = pd.read_csv(INP / f"{cell}_map_iso_gene.csv", header=None, names=["isoform", "gene"])
        iso2gene = dict(zip(mmap["isoform"], mmap["gene"]))
        for enz in enzymes:
            run_one(cell, f"No{enz}", pb2gene, iso2gene)
    print(f"输出 -> {OUT}")
