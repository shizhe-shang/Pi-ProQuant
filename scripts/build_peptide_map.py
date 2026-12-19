#!/usr/bin/env python3
"""build_peptide_map.py — 从 FASTA 数据库 in-silico 酶切，构建 peptide -> protein/isoform 映射表.

输入: UniProt FASTA (canonical + isoform)，可多个文件合并。
输出: `matrices/peptide_map.tsv`，列:
    peptide | gene | proteoform_ids | is_unique | species

酶切规则: 胰酶 (K/R 后切)，允许 0-1 个漏切，肽长 7-35。
"""

import argparse
import csv
import re
from collections import defaultdict
from pathlib import Path

RESULTS_DIR = Path("./results")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
MATRICES_DIR = Path("./matrices")
MATRICES_DIR.mkdir(parents=True, exist_ok=True)

# 胰酶酶切位点：K 或 R 后切
CLEAVAGE_SITES = re.compile(r"(?<=[KR])")


def parse_fasta(path):
    """解析 FASTA 文件，返回 (header, sequence) 迭代器。"""
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        header = None
        seq_parts = []
        for line in fh:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if header is not None:
                    yield header, "".join(seq_parts)
                header = line[1:].strip()
                seq_parts = []
            else:
                seq_parts.append(line)
        if header is not None:
            yield header, "".join(seq_parts)


def extract_uniprot_accession(header):
    """从 UniProt FASTA header 提取第一个 accession。"""
    # 例如：>sp|P31946|1433B_HUMAN ... 或 >sp|P31946-2|1433B_HUMAN ...
    parts = header.split()
    if not parts:
        return None
    first = parts[0]
    fields = first.split("|")
    if len(fields) >= 2:
        return fields[1]
    return first.split()[0]


def extract_gene_name(header):
    """从 UniProt FASTA header 提取 GN= 基因名；不存在时返回 accession。"""
    m = re.search(r"GN=(\S+)", header)
    if m:
        return m.group(1)
    return extract_uniprot_accession(header)


def trypsin_digest(sequence, min_len=7, max_len=35, max_missed=1):
    """对序列做 in-silico 胰酶酶切，允许最多 max_missed 个漏切。"""
    sequence = sequence.strip().upper()
    # 在 K/R 后切割，保留切割位点在前一段
    sites = [0]
    for m in CLEAVAGE_SITES.finditer(sequence):
        sites.append(m.end())
    if sites[-1] != len(sequence):
        sites.append(len(sequence))

    peptides = set()
    n = len(sites)
    for i in range(n - 1):
        for j in range(i + 1, min(i + 2 + max_missed, n)):
            pep = sequence[sites[i]:sites[j]]
            if min_len <= len(pep) <= max_len:
                peptides.add(pep)
    return peptides


def build_peptide_map(fasta_paths, output_path, min_len=7, max_len=35, max_missed=1):
    """构建肽段到蛋白/异构体的映射表。"""
    # peptide -> list of (gene, accession)
    peptide_to_sources = defaultdict(list)

    for fasta_path in fasta_paths:
        print(f"[info] 解析 FASTA: {fasta_path}")
        for header, seq in parse_fasta(fasta_path):
            acc = extract_uniprot_accession(header)
            gene = extract_gene_name(header)
            if not acc or not seq:
                continue
            peptides = trypsin_digest(seq, min_len, max_len, max_missed)
            for pep in peptides:
                peptide_to_sources[pep].append((gene, acc))

    print(f"[info] 唯一肽段数: {len(peptide_to_sources)}")

    # 按 gene 分组，判断 is_unique
    gene_groups = defaultdict(lambda: {"peptides": set(), "accessions": set()})
    for pep, sources in peptide_to_sources.items():
        for gene, acc in sources:
            gene_groups[gene]["peptides"].add(pep)
            gene_groups[gene]["accessions"].add(acc)

    with open(output_path, "w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh, delimiter="\t")
        writer.writerow(["peptide", "gene", "proteoform_ids", "is_unique", "species"])
        for pep, sources in sorted(peptide_to_sources.items()):
            genes = sorted(set(g for g, _ in sources))
            accs = sorted(set(a for _, a in sources))
            # 当肽段只映射到一个 gene 且该 gene 内只对应一个 accession 时，视为 unique
            is_unique = len(genes) == 1 and len(accs) == 1
            # species 简化为从 accession 推断或留空；这里留空，后续可补充
            writer.writerow([
                pep,
                ";".join(genes),
                ";".join(accs),
                "1" if is_unique else "0",
                "",
            ])

    print(f"[done] 肽段映射表已写入: {output_path}")


def main():
    parser = argparse.ArgumentParser(description="从 FASTA 构建肽段-蛋白映射表")
    parser.add_argument(
        "fasta",
        nargs="+",
        help="输入 FASTA 文件路径（可多个）",
    )
    parser.add_argument(
        "--output",
        default="./matrices/peptide_map.tsv",
        help="输出 peptide_map.tsv 路径 (默认: ./matrices/peptide_map.tsv)",
    )
    parser.add_argument(
        "--min-len",
        type=int,
        default=7,
        help="最小肽长 (默认 7)",
    )
    parser.add_argument(
        "--max-len",
        type=int,
        default=35,
        help="最大肽长 (默认 35)",
    )
    parser.add_argument(
        "--max-missed",
        type=int,
        default=1,
        help="最大漏切数 (默认 1)",
    )
    args = parser.parse_args()

    build_peptide_map(
        args.fasta,
        args.output,
        args.min_len,
        args.max_len,
        args.max_missed,
    )


if __name__ == "__main__":
    main()
