#!/usr/bin/env python3
"""check_shared_peptides.py — 检查真实数据中多 accession 蛋白组内的 shared/unique 肽段分布."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path


def load_peptide_map(path):
    """返回 peptide -> set of accessions."""
    pep_to_iso = defaultdict(set)
    with open(path, "r", encoding="utf-8") as fh:
        reader = csv.reader(fh, delimiter="\t")
        next(reader)
        for row in reader:
            peptide = row[0]
            accession = row[2]
            pep_to_iso[peptide].add(accession)
    return pep_to_iso


def load_groups(path):
    """返回 dict: group_id -> set of isoform accessions."""
    groups = {}
    with open(path, "r", encoding="utf-8") as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        for row in reader:
            group_id = row["protein_group"]
            if group_id not in groups:
                accessions = [a.strip() for a in group_id.split(";") if a.strip()]
                groups[group_id] = set(accessions)
    return groups


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="results/real_isoform_abundance.tsv")
    parser.add_argument("--map", default="matrices/peptide_map.tsv")
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    pep_to_iso = load_peptide_map(args.map)
    groups = load_groups(args.input)

    n_groups_with_shared = 0
    total = 0
    print("protein_group\tn_isoforms\tn_unique_peptides\tn_shared_peptides")
    for group_id, isos in groups.items():
        unique_peps = set()
        shared_peps = set()
        for pep, iso_set in pep_to_iso.items():
            overlap = iso_set & isos
            if len(overlap) > 1:
                shared_peps.add(pep)
            elif len(overlap) == 1:
                unique_peps.add(pep)
        total += 1
        if shared_peps:
            n_groups_with_shared += 1
        if args.limit <= 0 or total <= args.limit:
            print(f"{group_id}\t{len(isos)}\t{len(unique_peps)}\t{len(shared_peps)}")
        if args.limit > 0 and total >= args.limit:
            break

    print(f"\nTotal groups: {total}")
    print(f"Groups with shared peptides: {n_groups_with_shared} ({n_groups_with_shared/total*100:.1f}%)")


if __name__ == "__main__":
    main()
