#!/usr/bin/env python3
"""convert_peptide_matrix.py — 把常见肽段定量矩阵转换为本工具的标准输入格式.

标准格式（TSV）::

    peptide    proteins              sample_1    sample_2    ...
    PEPTIDER   P12345;P12345-2       12345.6     23456.7     ...

支持的输入预设：generic（标准宽表）/ maxquant（peptides.txt）/ diaumpire（PeptideSummary）。
给定 --peptide-map 时，额外输出每基因 shared/unique 肽段统计，用于确认数据集中
存在含共享肽段的基因（本工具定量问题的前提）。

用法:
  python3 convert_peptide_matrix.py 输入矩阵 -o 输出.tsv [--format maxquant] \
      [--peptide-map matrices/peptide_map_human.tsv] [--gene-stats 基因统计.tsv]
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from proteoform_quant import load_peptide_matrix, attach_peptide_map


def main():
    ap = argparse.ArgumentParser(description="肽段定量矩阵格式转换")
    ap.add_argument("input", help="输入矩阵（TSV/CSV）")
    ap.add_argument("-o", "--output", required=True, help="输出的标准格式 TSV")
    ap.add_argument("--format", default="auto",
                    choices=["auto", "generic", "maxquant", "diaumpire"],
                    help="输入格式预设（默认 auto 依次尝试）")
    ap.add_argument("--peptide-col", default=None, help="手动指定肽段列名")
    ap.add_argument("--protein-col", default=None, help="手动指定蛋白列名")
    ap.add_argument("--peptide-map", default=None,
                    help="肽段→isoform 映射 TSV（提供时输出基因级统计）")
    ap.add_argument("--gene-stats", default=None, help="基因级统计输出路径（默认 <输出>.gene_stats.tsv）")
    args = ap.parse_args()

    df = load_peptide_matrix(args.input, fmt=args.format,
                             peptide_col=args.peptide_col, protein_col=args.protein_col)
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, sep="\t", index=False)
    n_samples = len(df.columns) - 2
    print(f"[ok] {args.input} -> {out_path}: {len(df)} 条肽段 × {n_samples} 个样本")

    if args.peptide_map:
        stats = attach_peptide_map(df, args.peptide_map)
        stats_path = Path(args.gene_stats) if args.gene_stats else out_path.with_suffix(".gene_stats.tsv")
        stats.to_csv(stats_path, sep="\t", index=False)
        usable = stats[(stats["n_isoforms"] >= 2) & (stats["n_shared"] >= 1) & (stats["n_unique"] >= 1)]
        print(f"[ok] 基因统计 -> {stats_path}: 共 {len(stats)} 个基因；"
              f"其中 {len(usable)} 个满足定量条件（≥2 isoform、≥1 共享肽段、≥1 unique 肽段）")
        if len(usable) == 0:
            print("[warn] 没有满足条件的基因——该数据集无法做共享肽段分配，"
                  "请检查肽段映射或更换含 isoform 注释的数据集")


if __name__ == "__main__":
    main()
