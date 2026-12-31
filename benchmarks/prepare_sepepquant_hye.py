#!/usr/bin/env python3
"""从 HYE 半合成 sim_peptide_matrix.csv 生成 SEPepQuant 的 label-free 输入."""
import csv
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CSV = ROOT / "sim_hye" / "sim_peptide_matrix.csv"
_PEP_MAP_HUMAN = ROOT / "matrices" / "peptide_map_human.tsv"
PEP_MAP = _PEP_MAP_HUMAN if _PEP_MAP_HUMAN.exists() else ROOT / "matrices" / "peptide_map.tsv"
FASTA_IN = ROOT / "data_full" / "fasta" / "uniprot_human_isoform.fasta"
OUT_DIR = Path(__file__).parent / "sepepquant_hye_input"
OUT_DIR.mkdir(parents=True, exist_ok=True)
SAMPLE_DIR = OUT_DIR / "sample_B"
SAMPLE_DIR.mkdir(parents=True, exist_ok=True)

# accession -> gene 映射
acc_to_gene = {}
with open(PEP_MAP, "r", encoding="utf-8") as fh:
    reader = csv.reader(fh, delimiter="\t")
    next(reader)
    for row in reader:
        if len(row) < 3:
            continue
        gene = row[1]
        if not gene or ";" in gene:
            continue
        for acc in row[2].split(";"):
            if acc:
                acc_to_gene[acc] = gene

# 从 sim_peptide_matrix 生成 peptide.tsv
with open(CSV, "r", encoding="utf-8") as fh:
    reader = csv.DictReader(fh, delimiter="\t")
    peptide_rows = []
    used_isoforms = set()
    for r in reader:
        seq = r["peptide"]
        gene = r["gene"]
        isos = r["isoforms"].split(";")
        intensity = float(r["B"])
        # 只用 B 条件中测到的肽段
        if intensity <= 0:
            continue
        protein = ",".join(isos)
        peptide_rows.append({
            "Peptide": seq,
            "Protein": protein,
            "Mapped Proteins": "",
            "Gene": gene,
            "Mapped Genes": "",
            "Intensity": intensity,
            "Spectral Count": 1,
            "Probability": 0.99,
        })
        used_isoforms.update(isos)

tsv_path = SAMPLE_DIR / "peptide.tsv"
with open(tsv_path, "w", encoding="utf-8", newline="") as fh:
    writer = csv.DictWriter(fh, fieldnames=["Peptide", "Protein", "Mapped Proteins", "Gene", "Mapped Genes", "Intensity", "Spectral Count", "Probability"], delimiter="\t", lineterminator="\n")
    writer.writeheader()
    writer.writerows(peptide_rows)

print(f"SEPepQuant peptide.tsv: {tsv_path} ({len(peptide_rows)} peptides)")

# 构造最小 FASTA，仅包含用到的 isoform，且 header 格式为 >sp|ACCESSION|GENE
fasta_out = OUT_DIR / "hye_isoform_database.fa"
selected_accessions = {acc.split("-")[0] if "-" in acc else acc for acc in used_isoforms}
# 同时保留带 - 的 isoform ID，因为 fasta header 中的 accession 可能包含 -；这里我们先读入所有 header，匹配任一 used_isoforms
with open(FASTA_IN, "r", encoding="utf-8") as fin, open(fasta_out, "w", encoding="utf-8") as fout:
    keep = False
    header_acc = None
    seq_lines = []
    for line in fin:
        line = line.strip()
        if not line:
            continue
        if line.startswith(">"):
            # 先写上一个
            if keep and header_acc and seq_lines:
                gene = acc_to_gene.get(header_acc, "")
                if gene:
                    fout.write(f">sp|{header_acc}|{gene}\n")
                    fout.write("\n".join(seq_lines) + "\n")
            # 解析新 header
            parts = line[1:].split("|")
            if len(parts) >= 2 and parts[1] in used_isoforms:
                header_acc = parts[1]
                keep = True
            else:
                header_acc = None
                keep = False
            seq_lines = []
        else:
            if keep:
                seq_lines.append(line)
    # 最后一个
    if keep and header_acc and seq_lines:
        gene = acc_to_gene.get(header_acc, "")
        if gene:
            fout.write(f">sp|{header_acc}|{gene}\n")
            fout.write("\n".join(seq_lines) + "\n")

print(f"SEPepQuant 数据库: {fasta_out}")
