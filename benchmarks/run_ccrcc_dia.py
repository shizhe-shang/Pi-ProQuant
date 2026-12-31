"""Compare bottom-up Pi-ProQuant and published SEPepQuant on CPTAC ccRCC DIA."""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

from proteoform_quant import (
    EquivalenceConfig,
    build_equivalence,
    em_fit,
    identifiability_metrics,
    intensity_to_counts,
)


def compare_singleton_groups(fractions, reference, samples, output):
    mapping = pd.read_csv(reference / "sepep_mapping_table.txt", sep="\t")
    mapping = mapping.loc[mapping.number_of_mapped_protein.eq(1) & mapping.number_of_mapped_gene.eq(1)]
    intensities = pd.read_csv(reference / "sepep_matrix_raw_log2.txt", sep="\t")
    singleton = mapping.merge(intensities, left_on="SEPEP_label", right_on="idx", validate="one_to_one")
    singleton = singleton.rename(columns={"sorted_gene_list": "gene", "sorted_protein_list": "isoform"})
    singleton = singleton.loc[~singleton.duplicated(["gene", "isoform"], keep=False)]
    comparison = []
    for sample in samples:
        name = sample.split("\\")[-1]
        fitted = fractions.loc[fractions["sample"].eq(name)]
        paired = fitted.merge(singleton[["gene", "isoform", sample]], on=["gene", "isoform"], how="left")
        paired = paired.loc[np.isfinite(paired[sample].to_numpy())]
        complete = paired.groupby("gene").size().eq(fitted.groupby("gene").size().reindex(
            paired["gene"].unique()).sort_index())
        paired = paired.loc[paired.gene.isin(complete[complete].index)].copy()
        if paired.empty:
            continue
        relative = paired[sample] - paired.groupby("gene")[sample].transform("max")
        signal = np.exp2(relative)
        paired["singleton_fraction"] = signal / signal.groupby(paired.gene).transform("sum")
        comparison.append((name, paired.gene.nunique(), len(paired),
                           spearmanr(paired.fraction, paired.singleton_fraction).statistic,
                           (paired.fraction - paired.singleton_fraction).abs().median()))
    pd.DataFrame(comparison, columns=["sample", "complete_genes", "isoforms", "spearman_r",
                                      "median_absolute_fraction_difference"]
                 ).to_csv(output / "singleton_comparison.tsv", sep="\t", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sepepquant_repository", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    repo = args.sepepquant_repository
    source = repo / "testing_data/DIA_NN/processed-report.pr_matrix.tsv"
    reference = repo / "testing_data_output/DIA_NN"
    table = pd.read_csv(source, sep="\t")
    samples = [column for column in table if column.endswith(".raw")]
    table = table.loc[table.number_of_mapped_gene.eq(1)].copy()
    table = table.dropna(subset=["Stripped.Sequence", "sorted_gene_list", "sorted_protein_list"])
    mapping_count = table.groupby("Stripped.Sequence")[["sorted_gene_list", "sorted_protein_list"]].nunique()
    consistent = mapping_count.index[mapping_count.eq(1).all(axis=1)]
    matrix = table.loc[table["Stripped.Sequence"].isin(consistent)].groupby(
        ["sorted_gene_list", "Stripped.Sequence", "sorted_protein_list"])[samples].sum(min_count=1)
    gene_totals = matrix.groupby(level=0).sum(min_count=1)
    competitor = pd.read_csv(reference / "gene_matrix_raw_log2.txt", sep="\t", index_col=0)
    matched = []
    for sample in samples:
        ours = np.log2(gene_totals[sample].where(gene_totals[sample] > 0))
        pair = pd.concat([ours.rename("pi"), competitor[sample].rename("sepep")], axis=1, join="inner")
        pair = pair.replace([np.inf, -np.inf], np.nan).dropna()
        centered_error = pair.pi - pair.sepep
        matched.append((sample.split("\\")[-1], len(pair), pearsonr(pair.pi, pair.sepep).statistic,
                        spearmanr(pair.pi, pair.sepep).statistic,
                        (centered_error - centered_error.median()).abs().median()))

    records, QC = [], []
    for sample in samples:
        for gene, rows in matrix[sample].dropna().groupby(level=0, sort=False):
            rows = rows[rows > 0]
            if rows.empty:
                continue
            values = {pep: (tuple(proteins.split(",")), value) for (_, pep, proteins), value in rows.items()}
            isoforms = sorted({protein for proteins, _ in values.values() for protein in proteins})
            if len(isoforms) < 2:
                continue
            peptide_sizes = {len(proteins) for proteins, _ in values.values()}
            if 1 not in peptide_sizes or max(peptide_sizes) == 1:
                continue
            _, memberships, weights, design, forms = build_equivalence(
                {p: proteins for p, (proteins, _) in values.items()}, isoforms, EquivalenceConfig())
            signals = defaultdict(float)
            for proteins, value in values.values():
                signals[frozenset(proteins)] += value
            y = np.array([signals[frozenset(forms[i] for i in np.flatnonzero(row))]
                          for row in memberships])
            name = sample.split("\\")[-1]
            # Common-support classes are normalized within each candidate column.
            # A rank-deficient design cannot identify the fractions after profiling the total.
            if np.linalg.matrix_rank(design) < len(forms):
                QC.append((name, gene, len(forms), len(values), False, 0.0))
                continue
            y_counts, _ = intensity_to_counts(y)
            if y_counts.sum() <= 0:
                QC.append((name, gene, len(forms), len(values), False, 0.0))
                continue
            theta = em_fit(y_counts, memberships, weights, init="proportional", alpha=2.0, min_abund=1e-4)
            info = identifiability_metrics(theta, design, weights, y_counts.sum())
            identifiable = bool(info["sigma_min"] > 1e-10)
            QC.append((name, gene, len(forms), len(values), identifiable, info["sigma_min"]))
            if identifiable:
                records.extend((name, gene, form, fraction) for form, fraction in zip(forms, theta))

    args.output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(matched, columns=["sample", "common_genes", "pearson_r", "spearman_r", "centered_log2_mae_median"]
                 ).to_csv(args.output / "gene_comparison.tsv", sep="\t", index=False)
    pd.DataFrame(QC, columns=["sample", "gene", "isoforms", "peptides", "identifiable", "sigma_min"]
                 ).to_csv(args.output / "identifiability.tsv", sep="\t", index=False)
    fractions = pd.DataFrame(records, columns=["sample", "gene", "isoform", "fraction"])
    fractions.to_csv(args.output / "isoform_fractions.tsv", sep="\t", index=False)
    compare_singleton_groups(fractions, reference, samples, args.output)


if __name__ == "__main__":
    main()
