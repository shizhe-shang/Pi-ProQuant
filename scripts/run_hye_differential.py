#!/usr/bin/env python3
"""run_hye_differential.py — E4: 两条件差异分析（Δθ / isoform switch）。

设计：
- 基于多 run HYE 框架（run_hye_multirun.py 的基因与等价类结构，136 基因）。
- 条件 A 真值 = 原 theta_B；条件 B = 在最丰富的一对 isoform 间转移质量 d，
  d ∈ {0, 0.1, 0.25, 0.5} 按基因轮转分配（d=0 为阴性对照）。
- 每条件 4 个独立 run（cv=0.15，缺失率 0.10，独立种子）；合并 4 run 计数后
  EM + Wald 95% CI；Δθ̂ = θ̂_B − θ̂_A，SE_Δ = sqrt(SE_A² + SE_B²)（方差相加）。
- 评估：Δθ 估计精度（按 |Δθ| 分层）、CI 覆盖率、差异检出 TPR/FPR（CI 不含 0 为阳性）。

输出：results_hye_multirun/differential_results.tsv、differential_summary.json、
      figures/differential_scatter.png、differential_tpr_fpr.png
"""
import csv
import json
import math
import zlib
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))
import importlib.util
spec = importlib.util.spec_from_file_location(
    "run_hye_multirun", str(Path(__file__).parent / "run_hye_multirun.py"))
rhm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rhm)

from proteoform_quant import (
    build_equivalence,
    EquivalenceConfig,
    em_fit,
    identifiability_metrics,
    covariance_ci,
    overdispersion_factor,
)

RESULTS_DIR = Path("./results_hye_multirun")
FIG_DIR = RESULTS_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

N_RUNS = 4
DELTA_LEVELS = [0.0, 0.1, 0.25, 0.5]
CV = 0.15
MISSING = 0.10


def perturb_theta(theta, delta, rng):
    """在最丰富的一对 isoform 间转移质量 delta。"""
    if delta <= 0:
        return theta.copy()
    order = np.argsort(theta)[::-1]
    i, j = order[0], order[1]
    new = theta.copy()
    d = min(delta, theta[i] - 0.01)
    if d <= 0:
        return new
    new[i] -= d
    new[j] += d
    return new / new.sum()


def main():
    t0 = time.time()
    config = EquivalenceConfig()

    print("[1/4] 加载多 run HYE 强度与基因结构...", flush=True)
    peptide_intensity = rhm.load_hye_human_peptide_intensities(rhm.PEPTIDE_SUMMARIES)
    import pickle
    with open(Path("./sim_hye") / "gene_model_inputs.pkl", "rb") as fh:
        gene_model_inputs = pickle.load(fh)

    gene_peptide_isoforms = defaultdict(lambda: defaultdict(set))
    gene_intensity = defaultdict(dict)
    with open(rhm.PEPTIDE_MAP, "r", encoding="utf-8") as fh:
        reader = csv.reader(fh, delimiter="\t")
        next(reader)
        for row in reader:
            peptide, gene, accs = row[0], row[1], row[2].split(";")
            if peptide in peptide_intensity:
                gene_peptide_isoforms[gene][peptide].update(accs)
                gene_intensity[gene][peptide] = peptide_intensity[peptide]
    gene_peptide_isoforms = {
        g: {p: list(isos) for p, isos in peps.items()}
        for g, peps in gene_peptide_isoforms.items()
    }

    print("[2/4] 构造两条件真值并模拟（每条件 4 run）...", flush=True)
    records = []
    rng_assign = np.random.default_rng(20260826)
    genes_sorted = sorted(gene_model_inputs, key=lambda g: g["gene"])
    for gi, g in enumerate(genes_sorted):
        gene = g["gene"]
        theta_A = np.array(g["theta_B"], dtype=float)
        T = len(g["isoforms"])
        delta = DELTA_LEVELS[gi % len(DELTA_LEVELS)]
        pep_to_isos = gene_peptide_isoforms.get(gene, {})
        if not pep_to_isos:
            continue
        isoforms = sorted(set(iso for isos in pep_to_isos.values() for iso in isos))
        if len(isoforms) != T:
            continue
        peptides, N_raw, w, A, _ = build_equivalence(pep_to_isos, isoforms, config)

        class_key_to_idx = {}
        for i, pep in enumerate(peptides):
            class_key_to_idx[tuple(sorted(pep_to_isos[pep]))] = i
        class_intensity = np.zeros(len(peptides))
        for p, isos in pep_to_isos.items():
            class_intensity[class_key_to_idx[tuple(sorted(isos))]] += \
                gene_intensity[gene].get(p, 0.0)
        if class_intensity.sum() <= 0:
            continue

        theta_B_true = perturb_theta(theta_A, delta, rng_assign)
        # 记录每个 isoform 的真值 Δθ
        idx_map = {iso: k for k, iso in enumerate(g["isoforms"])}

        cond_fit = {}
        for cond, theta_true in [("A", theta_A), ("B", theta_B_true)]:
            # 每 run 独立估计；条件均值 + 跨 run 经验方差（捕捉 run 级噪声，
            # 池化计数的 Multinomial SE 会低估它，导致 Δθ CI 过窄、FPR 膨胀）
            run_thetas, run_ses = [], []
            for run in range(N_RUNS):
                # 注意：不能用内建 hash()（字符串哈希逐进程随机，不可复现）
                rng = np.random.default_rng(
                    zlib.crc32(f"{gene}|{cond}|{run}".encode()))
                Y = rhm.simulate_from_hye(N_raw, w, theta_true, class_intensity,
                                          CV, MISSING, rng)
                scale = max(np.median(Y[Y > 0]), 1.0) / 100.0 if np.any(Y > 0) else 1.0
                Y_counts = np.round(Y / scale).astype(int)
                th = em_fit(Y_counts, N_raw, w, init="proportional",
                            alpha=2.0, min_abund=1e-4)
                info = identifiability_metrics(th, A, w, Y_counts.sum())
                phi_hat = overdispersion_factor(Y_counts, th, A, w)
                dof = max(len(Y_counts) - T, 1)
                _, se, _, _ = covariance_ci(th, info, gamma=0.05,
                                            overdisp=phi_hat, dof=dof)
                run_thetas.append(th)
                run_ses.append(se)
            R = len(run_thetas)
            run_thetas = np.array(run_thetas)      # R × T
            run_ses = np.array(run_ses)
            theta_bar = run_thetas.mean(axis=0)
            # 跨 run 经验 SE 与 run 内 Fisher SE 取大（防零方差退化）
            se_emp = run_thetas.std(axis=0, ddof=1) / math.sqrt(R)
            se_within = run_ses.mean(axis=0) / math.sqrt(R)
            se_cond = np.maximum(se_emp, se_within)
            cond_fit[cond] = {"theta": theta_bar, "se": se_cond}

        t_crit = 2.447  # t_{0.975, df=6}（两条件各 4 run）
        for i, iso in enumerate(isoforms):
            k = idx_map[iso]
            dtheta_true = theta_B_true[k] - theta_A[k]
            thA, thB = cond_fit["A"]["theta"][i], cond_fit["B"]["theta"][i]
            seA, seB = cond_fit["A"]["se"][i], cond_fit["B"]["se"][i]
            dtheta_hat = thB - thA
            se_d = math.sqrt(seA**2 + seB**2)
            lo_d = dtheta_hat - t_crit * se_d
            hi_d = dtheta_hat + t_crit * se_d
            records.append({
                "gene": gene, "isoform": iso, "delta_level": delta,
                "dtheta_true": dtheta_true, "dtheta_hat": dtheta_hat,
                "se_d": se_d, "lo95": lo_d, "hi95": hi_d,
                "covered": float(lo_d <= dtheta_true <= hi_d),
                "called": float(not (lo_d <= 0 <= hi_d)),
            })

    print("[3/4] 汇总评估...", flush=True)
    fields = list(records[0].keys())
    with open(RESULTS_DIR / "differential_results.tsv", "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields, delimiter="\t")
        writer.writeheader()
        writer.writerows(records)

    summary = {"n_isoform_records": len(records),
               "n_genes": len(set(r["gene"] for r in records)),
               "runtime_seconds": round(time.time() - t0, 1)}
    by_level = {}
    for lv in DELTA_LEVELS:
        sel = [r for r in records if abs(r["delta_level"] - lv) < 1e-9]
        changed = [r for r in sel if abs(r["dtheta_true"]) > 1e-9]
        unchanged = [r for r in sel if abs(r["dtheta_true"]) <= 1e-9]
        by_level[str(lv)] = {
            "n_records": len(sel),
            "median_abs_error": float(np.median([abs(r["dtheta_hat"] - r["dtheta_true"]) for r in sel])),
            "coverage_95": float(np.mean([r["covered"] for r in sel])),
            "tpr": float(np.mean([r["called"] for r in changed])) if changed else None,
            "fpr": float(np.mean([r["called"] for r in unchanged])) if unchanged else None,
        }
    summary["by_delta_level"] = by_level
    # 总体验收口径：|Δθ|>=0.25 的 TPR 与 Δθ=0 的 FPR
    big = [r for r in records if r["delta_level"] >= 0.25 and abs(r["dtheta_true"]) > 1e-9]
    null = [r for r in records if r["delta_level"] == 0.0]
    summary["acceptance"] = {
        "tpr_abs_dtheta_ge_0.25": float(np.mean([r["called"] for r in big])),
        "fpr_delta_0": float(np.mean([r["called"] for r in null])),
        "coverage_overall": float(np.mean([r["covered"] for r in records])),
    }
    # 基因级检出（基因内任一 isoform CI 不含 0 即判差异）——E4 验收口径
    import pandas as pd
    df_rec = pd.DataFrame(records)
    det = df_rec.groupby(["gene", "delta_level"])["called"].max().reset_index()
    summary["acceptance_gene_level"] = {
        "tpr_abs_dtheta_ge_0.25": float(det.loc[det["delta_level"] >= 0.25, "called"].mean()),
        "tpr_per_level": {str(lv): float(det.loc[det["delta_level"] == lv, "called"].mean())
                          for lv in DELTA_LEVELS[1:]},
        "fpr_delta_0": float(det.loc[det["delta_level"] == 0.0, "called"].mean()),
    }
    with open(RESULTS_DIR / "differential_summary.json", "w") as fh:
        json.dump(summary, fh, indent=2, ensure_ascii=False)
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)

    print("[4/4] 绘图...", flush=True)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(5.5, 5))
    dt = [r["dtheta_true"] for r in records]
    dh = [r["dtheta_hat"] for r in records]
    ax.scatter(dt, dh, s=8, alpha=0.4)
    lim = max(abs(min(dt + dh)), max(dt + dh)) * 1.05
    ax.plot([-lim, lim], [-lim, lim], "r--", lw=1)
    ax.set_xlabel("true Δθ (condition B − A)")
    ax.set_ylabel("estimated Δθ̂")
    ax.set_title("HYE two-condition differential (4 runs per condition)")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "differential_scatter.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4))
    labels, tprs = [], []
    for lv in DELTA_LEVELS[1:]:
        changed = [r for r in records
                   if abs(r["delta_level"] - lv) < 1e-9 and abs(r["dtheta_true"]) > 1e-9]
        labels.append(f"|Δθ|={lv}")
        tprs.append(np.mean([r["called"] for r in changed]) if changed else 0)
    labels.append("Δθ=0 (FPR)")
    tprs.append(summary["acceptance"]["fpr_delta_0"])
    ax.bar(labels, tprs, color=["tab:blue"] * 3 + ["tab:red"])
    ax.axhline(0.8, color="gray", ls="--", lw=1)
    ax.axhline(0.05, color="red", ls="--", lw=1)
    ax.set_ylabel("TPR / FPR"); ax.set_title("Differential detection by CI-excludes-0")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "differential_tpr_fpr.png", dpi=150)
    plt.close(fig)
    print(f"完成 -> {RESULTS_DIR}")


if __name__ == "__main__":
    main()
