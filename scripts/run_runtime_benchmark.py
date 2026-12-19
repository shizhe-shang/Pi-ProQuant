#!/usr/bin/env python3
"""E5: 全蛋白质组规模运行基准（HCC LF 全量肽段矩阵，不做入选过滤）。

- 全量：所有有肽段的基因（单 accession 基因直接 theta=1，多 accession 基因跑 EM + 可识别性 + Wald CI）。
- 记录总运行时间、峰值内存（resource.getrusage）。
- Scaling：随机抽样 1k/2k/4k/全量基因，各测 3 次拟合线性/对数曲线。

输出：results/runtime_benchmark.json、results/runtime_benchmark_scaling.png
"""
import json
import sys
import time
import resource
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent.parent  # 仓库根目录
sys.path.insert(0, str(ROOT / "Bottom-up Quant"))

from proteoform_quant import (
    EquivalenceConfig,
    build_equivalence,
    covariance_ci,
    em_fit,
    identifiability_metrics,
    overdispersion_factor,
)

# 复用 HCC 数据加载（与 run_pepquant_hcc.py 相同的口径，但不筛基因）
sys.path.insert(0, str(ROOT / "external_tools"))
import importlib.util
spec = importlib.util.spec_from_file_location(
    "hcc", ROOT / "external_tools" / "run_pepquant_hcc.py")


def load_hcc_all_genes():
    """加载 HCC 全量肽段->基因->accession 结构（不做入选筛选）。"""
    import csv
    from collections import defaultdict
    REPO = ROOT / "downloads" / "SEPepQuant_repo"
    FASTA = REPO / "protein_database" / "GRCh38_latest_protein_NP_YP_XP.changeHeaderFormatUniprot.maxquant_contaminants.fa"
    DATA = REPO / "testing_data" / "Label_free"

    def bare_acc(fid):
        parts = fid.split("|")
        return parts[1] if len(parts) >= 2 else fid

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

    pep_acc_int = defaultdict(lambda: [set(), 0.0])
    for s in ["L001_T", "L003_T", "L004_T"]:
        df = pd.read_csv(DATA / s / "peptide.tsv", sep="\t", dtype=str)
        df["Intensity"] = pd.to_numeric(df["Intensity"], errors="coerce").fillna(0.0)
        df = df[df["Intensity"] > 0]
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
                pep_acc_int[r["Peptide"]][0].update(accs)
                pep_acc_int[r["Peptide"]][1] += r["Intensity"]

    gene_peps = defaultdict(dict)
    for seq, (accs, y) in pep_acc_int.items():
        by_gene = defaultdict(list)
        for a in accs:
            by_gene[acc2gene[a]].append(a)
        for g, alist in by_gene.items():
            gene_peps[g][seq] = {"accs": sorted(set(alist)), "y": y}
    return dict(gene_peps)


def fit_gene(pepdict, with_ci=True):
    acc_set = sorted({a for v in pepdict.values() for a in v["accs"]})
    if len(acc_set) < 2:
        return  # 单 accession：theta=1，无需 EM
    pep_to_isos = {p: v["accs"] for p, v in pepdict.items()}
    peptides, N_raw, w, A, isoforms = build_equivalence(
        pep_to_isos, acc_set, EquivalenceConfig())
    sig2y = {}
    for p, v in pepdict.items():
        key = ";".join(v["accs"])
        sig2y[key] = sig2y.get(key, 0.0) + v["y"]
    Y = np.array([sig2y.get(";".join(sorted([i for i, nz in zip(isoforms, N_raw[m]) if nz > 0])), 0.0)
                  for m in range(len(peptides))])
    theta = em_fit(Y, N_raw, w, init="proportional", alpha=2.0, min_abund=1e-4)
    if with_ci:
        info = identifiability_metrics(theta, A, w, Y.sum())
        phi_hat = overdispersion_factor(Y, theta, A, w)
        dof = max(len(Y) - len(isoforms), 1)
        covariance_ci(theta, info, gamma=0.05, overdisp=phi_hat, dof=dof)


def timed_run(gene_peps, genes, n_repeat=1):
    times = []
    for _ in range(n_repeat):
        t0 = time.perf_counter()
        for g in genes:
            fit_gene(gene_peps[g])
        times.append(time.perf_counter() - t0)
    return min(times)


def main():
    print("[1/2] 加载 HCC 全量数据...", flush=True)
    gene_peps = load_hcc_all_genes()
    all_genes = sorted(gene_peps.keys())
    n_multi = sum(1 for g in all_genes
                  if len({a for v in gene_peps[g].values() for a in v["accs"]}) >= 2)
    print(f"  基因总数: {len(all_genes)}（多 accession: {n_multi}）", flush=True)

    print("[2/2] 运行基准...", flush=True)
    rng = np.random.default_rng(42)
    scaling = []
    for n in [1000, 2000, 4000, len(all_genes)]:
        n = min(n, len(all_genes))
        sub = list(rng.choice(all_genes, size=n, replace=False))
        rep = 3 if n <= 4000 else 3
        t = timed_run(gene_peps, sub, n_repeat=rep)
        peak_gb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**2
        scaling.append({"n_genes": n, "seconds": round(t, 2), "peak_mem_gb": round(peak_gb, 2)})
        print(f"  {n} 基因: {t:.1f}s, 峰值内存 {peak_gb:.2f} GB", flush=True)

    # 线性拟合 seconds ~ n_genes
    x = np.array([s["n_genes"] for s in scaling])
    y = np.array([s["seconds"] for s in scaling])
    slope, intercept = np.polyfit(x, y, 1)

    res = {
        "dataset": "HCC LF 全量（无入选过滤）",
        "n_genes_total": len(all_genes),
        "n_multi_accession_genes": n_multi,
        "scaling": scaling,
        "linear_fit": {"slope_s_per_gene": float(slope), "intercept_s": float(intercept),
                       "note": "seconds = slope * n_genes + intercept"},
    }
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    with open(out / "runtime_benchmark.json", "w") as fh:
        json.dump(res, fh, indent=2, ensure_ascii=False)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(5.5, 4))
    ax.scatter(x, y, s=40, color="tab:blue")
    ax.plot(x, slope * x + intercept, "r--",
            label=f"linear fit: {slope*1000:.1f} ms/gene + {intercept:.1f} s")
    ax.set_xlabel("number of genes"); ax.set_ylabel("runtime (s)")
    ax.set_title("PepQuant runtime scaling (HCC full proteome)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "runtime_benchmark_scaling.png", dpi=150)
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
