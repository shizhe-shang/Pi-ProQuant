#!/usr/bin/env python3
"""E6: SEPepQuant iPSC/HCC TMT 示例数据上运行 PepQuant 并生成 IsoBayes 输入。

口径与 run_pepquant_hcc.py 一致（同一 RefSeq fasta、同一基因筛选）。
差异点（TMT 特有）：
- 肽段定量 = 各 plex 样本通道（T*/P*/131N）强度求和，参考通道 MixMIX1 不计入；
- 同时输出逐通道基因总量与 Mix 通道基因总量（供与 SEPepQuant 的 log2 ratio 矩阵对比）。

输出：
- pepquant_tmt_output/pepquant_tmt_abundance.tsv、runtime.txt、prep_stats.json
- pepquant_tmt_output/gene_channel_ratios.tsv（gene × plex 的 log2 通道/Mix 比值）
- isobayes_tmt_input/isobayes_tmt.tsv + map_iso_gene_tmt.csv
"""
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "Bottom-up Quant"))

from proteoform_quant import (
    EquivalenceConfig,
    build_equivalence,
    covariance_ci,
    em_fit,
    identifiability_metrics,
    overdispersion_factor,
)

REPO = ROOT / "downloads" / "SEPepQuant_repo"
FASTA = REPO / "protein_database" / "GRCh38_latest_protein_NP_YP_XP.changeHeaderFormatUniprot.maxquant_contaminants.fa"
DATA = REPO / "testing_data" / "TMT"
ET = Path(__file__).parent
OUT = ET / "pepquant_tmt_output"
IB_IN = ET / "isobayes_tmt_input"
OUT.mkdir(exist_ok=True)
IB_IN.mkdir(exist_ok=True)

PLEXES = ["liver01_Proteome", "liver02_Proteome", "liver03_Proteome"]
REF_COL = "MixMIX1"


def bare_acc(full_id: str) -> str:
    parts = full_id.split("|")
    if len(parts) >= 2:
        return parts[1]
    return full_id


def main():
    # 1. fasta: accession -> gene
    acc2gene = {}
    with open(FASTA) as fh:
        for line in fh:
            if not line.startswith(">"):
                continue
            fid = line[1:].split()[0]
            if fid.startswith("rev_") or fid.startswith("Cont|"):
                continue
            parts = fid.split("|")
            if len(parts) >= 3:
                acc2gene[parts[1]] = parts[2]
    print(f"fasta target accession 数: {len(acc2gene)}")

    # 2. 解析 3 个 plex 的 peptide.tsv
    pep_chan = {}       # peptide -> {(plex, channel): intensity}
    pep_accs = {}       # peptide -> accession 集合
    pep_mix = {}        # peptide -> {plex: mix intensity}
    for plex in PLEXES:
        df = pd.read_csv(DATA / plex / "peptide.tsv", sep="\t", dtype=str)
        chan_cols = [c for c in df.columns
                     if re.match(r"^(T|P)\d+$|^131N$", c)]
        ref_col = next((c for c in df.columns if c.startswith("Mix")), REF_COL)
        for _, r in df.iterrows():
            accs = set()
            for col in ("Protein", "Mapped Proteins"):
                v = r.get(col)
                if isinstance(v, str) and v.strip():
                    for tok in v.split(","):
                        tok = tok.strip()
                        if tok and not tok.startswith("rev_") and not tok.startswith("Cont|"):
                            accs.add(bare_acc(tok))
            accs = {a for a in accs if a in acc2gene}
            if not accs:
                continue
            seq = r["Peptide"]
            pep_accs.setdefault(seq, accs)
            for c in chan_cols:
                v = pd.to_numeric(r.get(c), errors="coerce")
                if v and v > 0:
                    pep_chan.setdefault(seq, {})[(plex, c)] = \
                        pep_chan.setdefault(seq, {}).get((plex, c), 0.0) + float(v)
            v = pd.to_numeric(r.get(ref_col), errors="coerce")
            if v and v > 0:
                pep_mix.setdefault(seq, {})[plex] = float(v)
    print(f"肽段数（有定量、过滤后）: {len(pep_chan)}")

    # 3. 肽段 -> 基因（强度 = 全样本通道求和）
    gene_peps = {}
    for seq, chanvals in pep_chan.items():
        accs = pep_accs[seq]
        y = sum(chanvals.values())
        by_gene = {}
        for a in accs:
            by_gene.setdefault(acc2gene[a], []).append(a)
        for g, alist in by_gene.items():
            gene_peps.setdefault(g, {})[seq] = {"accs": sorted(set(alist)), "y": y}

    # 4. 筛选 + EM + CI（同 HCC）
    t0 = time.time()
    rows = []
    ib_rows = []
    acc2sel_gene = {}
    stats = {"genes_with_peps": len(gene_peps), "genes_selected": 0}
    sel_gene_set = set()
    for gene, pepdict in sorted(gene_peps.items()):
        acc_set = sorted({a for v in pepdict.values() for a in v["accs"]})
        if len(acc_set) < 2:
            continue
        n_shared = sum(1 for v in pepdict.values() if len(v["accs"]) > 1)
        n_unique = sum(1 for v in pepdict.values() if len(v["accs"]) == 1)
        if n_shared == 0 or n_unique == 0:
            continue
        stats["genes_selected"] += 1
        sel_gene_set.add(gene)

        pep_to_isos = {p: v["accs"] for p, v in pepdict.items()}
        peptides, N_raw, w, A, isoforms = build_equivalence(
            pep_to_isos, acc_set, EquivalenceConfig()
        )
        sig2y = {}
        for p, v in pepdict.items():
            key = ";".join(v["accs"])
            sig2y[key] = sig2y.get(key, 0.0) + v["y"]
        Y = np.array([
            sig2y[";".join(sorted([i for i, nz in zip(isoforms, N_raw[m]) if nz > 0]))]
            for m in range(len(peptides))
        ])
        theta = em_fit(Y, N_raw, w, init="proportional", alpha=2.0, min_abund=1e-4)
        info = identifiability_metrics(theta, A, w, Y.sum())
        phi_hat = overdispersion_factor(Y, theta, A, w)
        dof = max(len(Y) - len(isoforms), 1)
        _, _, lo95, hi95 = covariance_ci(theta, info, gamma=0.05, overdisp=phi_hat, dof=dof)
        identifiable = bool(info["sigma_min"] > 1e-10)
        for i, iso in enumerate(isoforms):
            acc2sel_gene[iso] = gene
            rows.append({
                "gene": gene, "isoform": iso, "theta": theta[i],
                "lo95": lo95[i], "hi95": hi95[i],
                "sigma_min": info["sigma_min"], "identifiable": identifiable,
                "n_peptides": len(pepdict), "n_isoforms": len(acc_set),
                "Y_total": float(Y.sum()),
            })
        for p, v in pepdict.items():
            ib_rows.append((v["y"], "|".join(v["accs"]), f"{p}__{gene}"))
    runtime = time.time() - t0

    pd.DataFrame(rows).to_csv(OUT / "pepquant_tmt_abundance.tsv", sep="\t", index=False)
    with open(OUT / "runtime.txt", "w") as fh:
        fh.write(f"runtime_seconds: {runtime:.1f}\n")
    pd.DataFrame(ib_rows, columns=["Y", "EC", "sequence"]).to_csv(
        IB_IN / "isobayes_tmt.tsv", sep="\t", index=False)
    with open(IB_IN / "map_iso_gene_tmt.csv", "w") as fh:
        for iso in sorted(acc2sel_gene):
            fh.write(f"{iso},{acc2sel_gene[iso]}\n")

    # 5. 逐通道基因总量（含 Mix），供 SEPepQuant log2-ratio 口径对比
    gene_chan = {}
    for seq, chanvals in pep_chan.items():
        genes = {acc2gene[a] for a in pep_accs[seq]}
        if len(genes) != 1:  # 只用单基因肽段（与 SEPepQuant 单基因 SEPEP 口径一致）
            continue
        g = genes.pop()
        for (plex, c), v in chanvals.items():
            gene_chan[(g, plex, c)] = gene_chan.get((g, plex, c), 0.0) + v
        for plex, v in pep_mix.get(seq, {}).items():
            gene_chan[(g, plex, REF_COL)] = gene_chan.get((g, plex, REF_COL), 0.0) + v
    ratio_rows = []
    for (g, plex, c), v in sorted(gene_chan.items()):
        mix = gene_chan.get((g, plex, REF_COL))
        if c == REF_COL or not mix or mix <= 0:
            continue
        ratio_rows.append({"gene": g, "plex": plex, "channel": c,
                           "log2_ratio": float(np.log2(v / mix))})
    pd.DataFrame(ratio_rows).to_csv(OUT / "gene_channel_ratios.tsv", sep="\t", index=False)

    with open(OUT / "prep_stats.json", "w") as fh:
        json.dump({**stats, "runtime_seconds": runtime,
                   "n_isoform_records": len(rows),
                   "n_peptides_quantified": len(pep_chan)}, fh, indent=2)
    ident = sum(1 for r in rows if r["identifiable"])
    n_ident_genes = len({r["gene"] for r in rows if r["identifiable"]})
    print(f"入选基因: {stats['genes_selected']}；isoform 记录: {len(rows)}；"
          f"可识别基因: {n_ident_genes}；PepQuant 运行: {runtime:.1f}s")


if __name__ == "__main__":
    main()
