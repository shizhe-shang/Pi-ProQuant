#!/usr/bin/env python3
"""HCC Label_free（SEPepQuant testing_data）上运行 PepQuant，并生成 IsoBayes 输入。

该数据配套数据库含 RefSeq isoform 条目（同一基因多个 NP_/XP_ accession，
如 A2M 有 NP_000005.3 + NP_001334352.2 等），因此按**基因**组织比较单元：
肽段 → 基因内 accession 集合 → EM 分配，与 HYE/Jurkat 分析口径一致。

步骤：
1. 从 fasta header 解析 accession → gene 映射（sp|ACC|GENE 取第 3 段；Cont| 取 Gene_Symbol=）。
2. 解析 3 个 FragPipe peptide.tsv，肽段蛋白集合 = Protein + Mapped Proteins（去掉 decoy/contaminant）。
3. 基因筛选：>=2 个观测到肽段的 accession、>=1 基因内共享肽段、>=1 基因内 unique 肽段。
4. 每基因运行 PepQuant EM（3 样本强度求和）+ 可识别性 + Wald 95% CI。
5. 输出 IsoBayes 输入（Y/EC/sequence + map_iso_gene，仅入选基因的肽段；EC 用裸 accession）。
"""
import json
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
DATA = REPO / "testing_data" / "Label_free"
ET = Path(__file__).parent
OUT = ET / "pepquant_hcc_output"
IB_IN = ET / "isobayes_hcc_input"
OUT.mkdir(exist_ok=True)
IB_IN.mkdir(exist_ok=True)

SAMPLES = ["L001_T", "L003_T", "L004_T"]


def bare_acc(full_id: str) -> str:
    """sp|NP_000005.3|A2M -> NP_000005.3；Cont|A2A4G1 -> A2A4G1。"""
    parts = full_id.split("|")
    if len(parts) >= 2:
        return parts[1]
    return full_id


# ---------- 1. fasta: accession -> gene（仅 target 蛋白，跳过 rev_/Cont） ----------
acc2gene = {}
with open(FASTA) as fh:
    for line in fh:
        if not line.startswith(">"):
            continue
        header = line[1:].rstrip("\n")
        fid = header.split()[0]
        if fid.startswith("rev_"):
            continue
        if fid.startswith("Cont|"):
            continue  # 污染物不参与异构体分配
        parts = fid.split("|")
        if len(parts) >= 3:
            acc2gene[parts[1]] = parts[2]
print(f"fasta target accession 数: {len(acc2gene)}")

# ---------- 2. 解析 peptide.tsv ----------
frames = []
for s in SAMPLES:
    df = pd.read_csv(DATA / s / "peptide.tsv", sep="\t", dtype=str)
    df["Intensity"] = pd.to_numeric(df["Intensity"], errors="coerce").fillna(0.0)
    df = df[df["Intensity"] > 0]
    recs = []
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
        if accs:
            recs.append((r["Peptide"], tuple(sorted(accs)), r["Intensity"]))
    frames.append(pd.DataFrame(recs, columns=["peptide", "accs", "intensity"]))
pep = pd.concat(frames, ignore_index=True)
pep_agg = pep.groupby("peptide").agg(
    accs=("accs", "first"), total_intensity=("intensity", "sum")
).reset_index()
print(f"肽段数（合并样本、过滤后）: {len(pep_agg)}")

# 肽段 -> gene -> 基因内 accession 集合
gene_peps = {}
for _, r in pep_agg.iterrows():
    by_gene = {}
    for a in r["accs"]:
        by_gene.setdefault(acc2gene[a], []).append(a)
    for g, alist in by_gene.items():
        gene_peps.setdefault(g, {})[r["peptide"]] = {
            "accs": sorted(set(alist)), "y": r["total_intensity"],
        }

# ---------- 3/4. 筛选并运行 PepQuant ----------
t0 = time.time()
rows = []
ib_rows = []
acc2sel_gene = {}
stats = {"genes_with_peps": len(gene_peps), "genes_selected": 0}
for gene, pepdict in sorted(gene_peps.items()):
    acc_set = sorted({a for v in pepdict.values() for a in v["accs"]})
    if len(acc_set) < 2:
        continue
    n_shared = sum(1 for v in pepdict.values() if len(v["accs"]) > 1)
    n_unique = sum(1 for v in pepdict.values() if len(v["accs"]) == 1)
    if n_shared == 0 or n_unique == 0:
        continue
    stats["genes_selected"] += 1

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
df = pd.DataFrame(rows)
df.to_csv(OUT / "pepquant_hcc_abundance.tsv", sep="\t", index=False)
with open(OUT / "runtime.txt", "w") as fh:
    fh.write(f"runtime_seconds: {runtime:.1f}\n")

pd.DataFrame(ib_rows, columns=["Y", "EC", "sequence"]).to_csv(
    IB_IN / "isobayes_hcc.tsv", sep="\t", index=False)
with open(IB_IN / "map_iso_gene_hcc.csv", "w") as fh:
    for iso in sorted(acc2sel_gene):
        fh.write(f"{iso},{acc2sel_gene[iso]}\n")

with open(OUT / "prep_stats.json", "w") as fh:
    json.dump({**stats, "runtime_seconds": runtime,
               "n_isoform_records": len(df)}, fh, indent=2)

ident = int(df.groupby("gene")["identifiable"].first().sum()) if len(df) else 0
print(f"有肽段基因: {stats['genes_with_peps']}；入选基因: {stats['genes_selected']}；"
      f"isoform 记录: {len(df)}；可识别基因: {ident}")
print(f"PepQuant 运行时间: {runtime:.1f}s -> {OUT}")
print(f"IsoBayes 输入: {IB_IN}（{len(ib_rows)} 条）")
