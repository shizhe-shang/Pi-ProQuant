#!/usr/bin/env python3
"""为 SEPepQuant 生成 figshare 完整数据（Jurkat / WTC-11 全蛋白酶合并）的伪装 FragPipe LF 输入。

做法同 HYE（prepare_sepepquant_hye.py）：
- 每细胞系一个样本文件夹 pooled/peptide.tsv（Peptide/Protein/Mapped Proteins/Gene/Mapped Genes/
  Intensity/Spectral Count/Probability）。
- fasta 改写为 philosopher/UniProt 风格 header：>sp|ACC|GENE（SEPepQuant 从第 3 段解析基因名）。
  jurkat: >OR4F5-202 OS= GN=OR4F5  →  >sp|OR4F5-202|OR4F5
  wtc11:  >H3C3-201               →  >sp|H3C3-201|H3C3 ；>PB.511.1 → >sp|PB.511.1|<orf_refined gene>
  序列不变，仅改 header，保证与搜库数据库等价。
- 输入肽段为合并后 Y>0 的序列（与 PepQuant/IsoBayes 定量口径一致）。

输出：external_tools/sepepquant_figshare_input/{cell}/pooled/peptide.tsv
      external_tools/sepepquant_figshare_input/{cell}_philosopher.fa
"""
import re
from pathlib import Path

import pandas as pd

ET = Path(__file__).parent
DATA = ET.parent / "downloads" / "isobayes_figshare" / "Data"
INP = ET / "figshare_full_input"
OUT = ET / "sepepquant_figshare_input"
OUT.mkdir(exist_ok=True)

# wtc11 PB.* -> gene
orf = pd.read_csv(DATA / "wtc11" / "wtc11_orf_refined.tsv", sep="\t",
                  usecols=["base_acc", "gene"])
PB2GENE = dict(zip(orf["base_acc"], orf["gene"]))


def acc2gene(acc: str, cell: str):
    # 注意：基因名不能为 "NA"/空串（下游 R read.table(row.names=1) 会把 "NA" 读成缺失值），
    # 未映射的 PB.* accession 回退为 accession 本身。
    if acc.startswith("PB."):
        return PB2GENE.get(acc) or acc
    m = re.match(r"^(.+)-\d+$", acc)
    return m.group(1) if m else acc


def rewrite_fasta(cell: str):
    fa_in = DATA / cell / "isoform.fasta"
    fa_out = OUT / f"{cell}_philosopher.fa"
    n = 0
    with open(fa_in) as fin, open(fa_out, "w") as fout:
        for line in fin:
            if line.startswith(">"):
                acc = line[1:].split()[0]
                gene = acc2gene(acc, cell)
                fout.write(f">sp|{acc}|{gene}\n")
                n += 1
            else:
                fout.write(line)
    print(f"[{cell}] fasta 改写: {n} 条 -> {fa_out}", flush=True)


def write_peptide_tsv(cell: str):
    pep = pd.read_csv(INP / f"{cell}_pooled_peptides.tsv", sep="\t")
    pep = pep[pep["Y"] > 0]
    sample_dir = OUT / cell / "pooled"
    sample_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for seq, ec, y in pep[["sequence", "EC", "Y"]].itertuples(index=False):
        accs = str(ec).split("|")
        genes = sorted({acc2gene(a, cell) for a in accs})
        rows.append({
            "Peptide": seq,
            "Protein": ",".join(accs),
            "Mapped Proteins": "",
            "Gene": ",".join(genes),
            "Mapped Genes": "",
            "Intensity": y,
            "Spectral Count": 1,
            "Probability": 0.99,
        })
    df = pd.DataFrame(rows)
    df.to_csv(sample_dir / "peptide.tsv", sep="\t", index=False)
    print(f"[{cell}] peptide.tsv: {len(df)} 行 -> {sample_dir}", flush=True)


if __name__ == "__main__":
    for cell in ["jurkat", "wtc11"]:
        rewrite_fasta(cell)
        write_peptide_tsv(cell)
