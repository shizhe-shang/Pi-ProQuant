#!/usr/bin/env python3
"""E1: 从多 run HYE 半合成数据生成 IsoBayes 公平（有利）设置的输入。

输入：sim_hye_multirun/sim_peptide_matrix.csv（4 run 平均强度）+ sim_truth.tsv（真值 theta_B）
输出：external_tools/isobayes_hye_multirun_input/
  - isobayes_hye.tsv: Y / EC / sequence / PEP（PEP=1e-4，模拟肽段均为真阳性，PEP 层开启但无错误可学）
  - map_iso_gene_hye.csv: isoform,gene（无表头）
  - tpm_perfect.tsv: isoname,tpm（由真值 theta_B 构造的"完美 TPM"，仅供诊断性上界参照）
"""
import csv
from pathlib import Path

ROOT = Path(__file__).parent.parent
CSV = ROOT / "sim_hye_multirun" / "sim_peptide_matrix.csv"
TRUTH = ROOT / "sim_hye_multirun" / "sim_truth.tsv"
OUT_DIR = Path(__file__).parent / "isobayes_hye_multirun_input"
OUT_DIR.mkdir(parents=True, exist_ok=True)

iso_to_gene = {}
rows = []
with open(CSV, "r", encoding="utf-8") as fh:
    reader = csv.DictReader(fh, delimiter="\t")
    for r in reader:
        y = float(r["B"])
        if y <= 0:
            continue
        isos = r["isoforms"].split(";")
        ec = "|".join(isos)
        rows.append((y, ec, r["peptide"], 1e-4))
        for iso in isos:
            iso_to_gene[iso] = r["gene"]

with open(OUT_DIR / "isobayes_hye.tsv", "w", encoding="utf-8", newline="") as fh:
    writer = csv.writer(fh, delimiter="\t", lineterminator="\n")
    writer.writerow(["Y", "EC", "sequence", "PEP"])
    writer.writerows(rows)

with open(OUT_DIR / "map_iso_gene_hye.csv", "w", encoding="utf-8", newline="") as fh:
    writer = csv.writer(fh, delimiter="\t", lineterminator="\n")
    for iso, gene in sorted(iso_to_gene.items()):
        writer.writerow([iso, gene])

# 完美 TPM 先验（真值 theta * 100；IsoBayes 内部按基因归一化）
tpm_rows = []
with open(TRUTH, "r", encoding="utf-8") as fh:
    reader = csv.DictReader(fh, delimiter="\t")
    for r in reader:
        tpm_rows.append((r["isoform"], float(r["theta_B"]) * 100.0))

with open(OUT_DIR / "tpm_perfect.tsv", "w", encoding="utf-8", newline="") as fh:
    writer = csv.writer(fh, delimiter="\t", lineterminator="\n")
    writer.writerow(["isoname", "tpm"])
    writer.writerows(tpm_rows)

print(f"IsoBayes 多run输入: {len(rows)} peptides, {len(iso_to_gene)} isoforms, TPM {len(tpm_rows)} 行 -> {OUT_DIR}")
