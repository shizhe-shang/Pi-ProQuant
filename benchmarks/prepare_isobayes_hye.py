#!/usr/bin/env python3
"""从 HYE 半合成 sim_peptide_matrix.csv 生成 IsoBayes 输入 TSV 与 isoform→gene 映射."""
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent
CSV = ROOT / "sim_hye" / "sim_peptide_matrix.csv"
OUT_DIR = Path(__file__).parent / "isobayes_hye_input"
OUT_DIR.mkdir(parents=True, exist_ok=True)

if not CSV.exists():
    raise FileNotFoundError(f"缺少文件: {CSV}")

iso_to_gene = {}
rows = []
with open(CSV, "r", encoding="utf-8") as fh:
    reader = csv.DictReader(fh, delimiter="\t")
    for r in reader:
        y = float(r["B"])
        if y <= 0:
            continue
        gene = r["gene"]
        isos = r["isoforms"].split(";")
        ec = "|".join(isos)
        seq = r["peptide"]
        rows.append((y, ec, seq))
        for iso in isos:
            iso_to_gene[iso] = gene

tsv_path = OUT_DIR / "isobayes_hye.tsv"
with open(tsv_path, "w", encoding="utf-8", newline="") as fh:
    writer = csv.writer(fh, delimiter="\t", lineterminator="\n")
    writer.writerow(["Y", "EC", "sequence"])
    writer.writerows(rows)

map_path = OUT_DIR / "map_iso_gene_hye.csv"
with open(map_path, "w", encoding="utf-8", newline="") as fh:
    writer = csv.writer(fh, lineterminator="\n")
    # IsoBayes 的 map_iso_gene 文件不需要表头
    for iso, gene in sorted(iso_to_gene.items()):
        writer.writerow([iso, gene])

print(f"IsoBayes input: {tsv_path} ({len(rows)} peptides)")
print(f"isoform-gene map: {map_path} ({len(iso_to_gene)} isoforms)")
