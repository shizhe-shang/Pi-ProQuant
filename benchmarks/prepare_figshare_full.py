#!/usr/bin/env python3
"""从 IsoBayes figshare 完整数据（Data.zip, DOI 10.6084/m9.figshare.24433576）
构建 Jurkat / WTC-11 两细胞系的全蛋白酶合并（pooled）输入矩阵。

数据布局（Data/）：
- jurkat/{OnlyArgC,OnlyAspN,OnlyChym,OnlyGluC,OnlyLysC,OnlyTrypsin}/  单蛋白酶 MetaMorpheus 输出
- wtc11/{OnlyAspN,OnlyChym,OnlyLysC,OnlyTrypsin}/                     单蛋白酶 MetaMorpheus 输出
- {cell}/No<enzyme>/  作者预留的留一蛋白酶合并输出（LOO 验证用，本脚本不处理）

合并口径（与既有 Jurkat extdata 流程一致）：
- 肽段集合 = 各 Only* 文件夹 AllPeptides.psmtsv 的 Target 行，按 Base Sequence 去重；
  EC = Protein Accession（| 分隔 isoform），跨蛋白酶冲突时取并集并计数报告。
- 强度 Y = AllQuantifiedPeptides.tsv 各 Intensity_* 馏分列行和，再跨蛋白酶求和；
  无强度记录的序列 Y=0（同 IsoBayes build_intensity.R）。
- PEP = 同一序列跨蛋白酶的最小 PEP（供 IsoBayes PEP 层）。
- isoform→gene：jurkat 直接去掉 -2xx 后缀；wtc11 的 PB.* accession 经
  wtc11_orf_refined.tsv(base_acc→gene) 映射，GENE-2xx 同样去后缀。

输出（external_tools/figshare_full_input/）：
- {cell}_pooled_peptides.tsv   sequence / EC(|) / Y / PEP   （PepQuant 与 IsoBayes 同源输入）
- {cell}_map_iso_gene.csv      isoform,gene（无表头，同 extdata map_iso_gene.csv 格式）
- {cell}_tpm.tsv               isoname,tpm（jurkat 直接用 mrna_isoform.tsv；
                               wtc11 按 get_mrna_isoform_wtc11.R 逻辑生成）
- prep_stats.json              中间统计
"""
import json
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).parent.parent / "downloads" / "isobayes_figshare" / "Data"
OUT = Path(__file__).parent / "figshare_full_input"
OUT.mkdir(exist_ok=True)

ENZYMES = {
    "jurkat": ["ArgC", "AspN", "Chym", "GluC", "LysC", "Trypsin"],
    "wtc11": ["AspN", "Chym", "LysC", "Trypsin"],
}

PSM_COLS = ["Base Sequence", "Protein Accession", "Decoy/Contaminant/Target", "PEP"]


def build_gene_map(cell: str) -> dict:
    """isoform accession -> gene symbol"""
    if cell == "jurkat":
        return {}  # jurkat 全部 GENE-2xx 命名，直接去后缀即可
    # wtc11: PB.* accession 需要显式映射
    orf = pd.read_csv(DATA / "wtc11" / "wtc11_orf_refined.tsv", sep="\t",
                      usecols=["base_acc", "gene"])
    return dict(zip(orf["base_acc"], orf["gene"]))


def acc2gene(acc: str, cell: str, pb2gene: dict):
    if acc.startswith("PB."):
        return pb2gene.get(acc)
    m = re.match(r"^(.+)-\d+$", acc)
    return m.group(1) if m else None


def read_folder(cell: str, folder: str, pb2gene: dict, stats: dict):
    """读一个 Only*/No* 文件夹，返回 {seq: (ec_str, Y, pep_min)}"""
    fdir = DATA / cell / folder
    psm = pd.read_csv(fdir / "AllPeptides.psmtsv", sep="\t", usecols=PSM_COLS,
                      dtype={"Base Sequence": "string", "Protein Accession": "string"})
    psm = psm[psm["Decoy/Contaminant/Target"] == "T"]
    psm = psm.dropna(subset=["Protein Accession"])
    # 同一序列多馏分行：EC 取首条（跨行一致性在合并阶段校验），PEP 取最小
    psm = psm.sort_values("PEP")
    psm = psm.drop_duplicates("Base Sequence", keep="first")
    seq2ec = dict(zip(psm["Base Sequence"], psm["Protein Accession"]))
    seq2pep = dict(zip(psm["Base Sequence"], psm["PEP"]))

    inten = pd.read_csv(fdir / "AllQuantifiedPeptides.tsv", sep="\t")
    icol = [c for c in inten.columns if c.startswith("Intensity_")]
    seq2y = dict(zip(inten["Base Sequence"], inten[icol].sum(axis=1)))

    stats[f"{cell}/{folder}"] = {
        "psm_target_rows": int(len(psm)),
        "quantified_sequences": int(len(seq2y)),
    }
    return seq2ec, seq2y, seq2pep


def main():
    t0 = time.time()
    stats = {}

    for cell, enzymes in ENZYMES.items():
        pb2gene = build_gene_map(cell)
        pooled_ec, pooled_y, pooled_pep = {}, {}, {}
        ec_conflicts = 0
        for enz in enzymes:
            seq2ec, seq2y, seq2pep = read_folder(cell, f"Only{enz}", pb2gene, stats)
            for seq, ec in seq2ec.items():
                if seq in pooled_ec:
                    if pooled_ec[seq] != ec:
                        # 跨蛋白酶 EC 冲突：取并集
                        merged = sorted(set(pooled_ec[seq].split("|")) | set(ec.split("|")))
                        pooled_ec[seq] = "|".join(merged)
                        ec_conflicts += 1
                    pooled_pep[seq] = min(pooled_pep[seq], seq2pep.get(seq, np.nan))
                else:
                    pooled_ec[seq] = ec
                    pooled_pep[seq] = seq2pep.get(seq, np.nan)
            for seq, y in seq2y.items():
                pooled_y[seq] = pooled_y.get(seq, 0.0) + float(y)
            print(f"  [{cell}] Only{enz} 完成: {len(seq2ec)} 序列", flush=True)

        # 组装输出表
        rows = []
        iso_gene = {}
        n_unmapped = 0
        for seq, ec in pooled_ec.items():
            accs = [a for a in ec.split("|") if a]
            genes = {acc2gene(a, cell, pb2gene) for a in accs}
            genes.discard(None)
            if not genes:
                n_unmapped += 1
                continue
            for a in accs:
                g = acc2gene(a, cell, pb2gene)
                if g is not None:
                    iso_gene[a] = g
            rows.append({
                "sequence": seq,
                "EC": "|".join(sorted(accs)),
                "Y": pooled_y.get(seq, 0.0),
                "PEP": pooled_pep.get(seq, np.nan),
            })
        df = pd.DataFrame(rows)
        df.to_csv(OUT / f"{cell}_pooled_peptides.tsv", sep="\t", index=False)

        pd.DataFrame(sorted(iso_gene.items())).to_csv(
            OUT / f"{cell}_map_iso_gene.csv", index=False, header=False)
        stats[cell] = {
            "n_sequences": int(len(df)),
            "n_sequences_y_pos": int((df["Y"] > 0).sum()),
            "n_isoforms": int(len(iso_gene)),
            "n_genes": int(len(set(iso_gene.values()))),
            "n_unmapped_sequences": n_unmapped,
            "ec_conflicts_merged": ec_conflicts,
        }
        print(f"[{cell}] 合并完成: {stats[cell]}", flush=True)

    # TPM: jurkat 直接用 mrna_isoform.tsv（gene/isoname/tpm）
    tpm_j = pd.read_csv(DATA / "jurkat" / "mrna_isoform.tsv", sep="\t")
    tpm_j[["isoname", "tpm"]].to_csv(OUT / "jurkat_tpm.tsv", sep="\t", index=False)

    # TPM: wtc11 按 get_mrna_isoform_wtc11.R 逻辑生成
    mrna = pd.read_csv(DATA / "wtc11" / "wtc11_orf_refined.tsv", sep="\t",
                       usecols=["base_acc", "CPM"])
    conv = pd.read_csv(DATA / "accession_map_gencode_uniprot_pacbio.tsv", sep="\t",
                       usecols=["pacbio_acc", "gencode_acc"])
    m = mrna.merge(conv, left_on="base_acc", right_on="pacbio_acc")
    m = m[["base_acc", "CPM", "gencode_acc"]]
    sub = m[m["gencode_acc"] != ""][["gencode_acc", "CPM"]]
    sub.columns = ["base_acc", "CPM"]
    out = pd.concat([m[["base_acc", "CPM"]], sub])
    out.columns = ["isoname", "tpm"]
    out.to_csv(OUT / "wtc11_tpm.tsv", sep="\t", index=False)
    print(f"TPM 行数: jurkat={len(tpm_j)}, wtc11={len(out)}", flush=True)

    stats["runtime_seconds"] = round(time.time() - t0, 1)
    with open(OUT / "prep_stats.json", "w") as fh:
        json.dump(stats, fh, indent=2, ensure_ascii=False)
    print(f"总耗时 {stats['runtime_seconds']}s -> {OUT}")


if __name__ == "__main__":
    main()
