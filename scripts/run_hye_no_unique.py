#!/usr/bin/env python3
"""run_hye_no_unique.py — 验证"仅含共享肽段（无 unique）"基因的 EM 行为.

背景: 主实验 run_hye_semisynthetic.py 按设计排除了无 unique 肽段的基因（约 764 个），
skills/报告中"EM 大量失效"的说法缺乏落盘证据。本脚本对这些基因完整复现
半合成流程（生成真值 → 模拟强度 → EM/基线估计 → 可识别性），把结论变成可复查的交付物。

输出: results_hye_no_unique/
  - method_comparison.tsv   每基因每方法 RMSE/MAE + 可识别性指标
  - metrics.json            汇总（可识别率、各方法中位 MAE）
  - summary_no_unique.md    简要报告
"""

import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))
sys.path.insert(0, str(Path(__file__).parent))
from proteoform_quant import (
    build_equivalence,
    EquivalenceConfig,
    em_fit,
    unique_only,
    proportional,
    identifiability_metrics,
    generate_truth,
    rmse,
    mae,
)
from run_hye_semisynthetic import (
    load_hye_human_peptide_intensities,
    build_hye_gene_map,
    simulate_from_hye,
    intensity_to_counts,
    HYE_TSV,
    PEPTIDE_MAP,
    CV,
    MISSING_RATE,
    SCENARIOS,
)

RESULTS_DIR = Path("./results_hye_no_unique")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

SEED = 20260812


def main():
    rng = np.random.default_rng(SEED)
    config = EquivalenceConfig()

    print("[1/4] 加载 HYE 肽段强度与映射...")
    peptide_intensity, _ = load_hye_human_peptide_intensities(HYE_TSV)
    gene_peptide_isoforms, gene_intensity = build_hye_gene_map(PEPTIDE_MAP, peptide_intensity)

    print("[2/4] 筛选: 2-5 isoform、≥1 共享肽段、0 个 unique 肽段...")
    candidates = []
    for gene, pep_to_isos in gene_peptide_isoforms.items():
        isoforms = sorted(set(iso for isos in pep_to_isos.values() for iso in isos))
        if not (2 <= len(isoforms) <= 5):
            continue
        n_shared = sum(1 for isos in pep_to_isos.values() if len(isos) > 1)
        has_unique = any(len(isos) == 1 for isos in pep_to_isos.values())
        if n_shared >= 1 and not has_unique:
            candidates.append((gene, pep_to_isos, isoforms))
    print(f"      满足条件的无 unique 基因数: {len(candidates)}")

    print("[3/4] 生成半合成数据并运行 EM / 基线...")
    rows = []
    skipped_zero = 0
    for gene, pep_to_isos, isoforms in candidates:
        scenario = rng.choice(SCENARIOS)
        theta_A, theta_B = generate_truth(isoforms, scenario, rng)
        peptides, N_raw, w, A, _ = build_equivalence(pep_to_isos, isoforms, config)

        class_key_to_idx = {}
        for i, pep in enumerate(peptides):
            class_key_to_idx[tuple(sorted(pep_to_isos[pep]))] = i
        class_intensity = np.zeros(len(peptides))
        for p, isos in pep_to_isos.items():
            class_intensity[class_key_to_idx[tuple(sorted(isos))]] += gene_intensity[gene].get(p, 0.0)
        if class_intensity.sum() <= 0:
            skipped_zero += 1
            continue

        Y_B = simulate_from_hye(N_raw, w, theta_B, class_intensity, CV, MISSING_RATE, rng)
        Y_B_counts, _ = intensity_to_counts(Y_B)

        theta_em = em_fit(Y_B_counts, N_raw, w, init="proportional", alpha=2.0, min_abund=1e-4)
        info = identifiability_metrics(theta_em, A, w, Y_B_counts.sum())
        theta_uq = unique_only(Y_B_counts, N_raw, w)  # 无 unique 时退化为均匀
        theta_prop = proportional(Y_B_counts, N_raw, w)

        rows.append({
            "gene": gene,
            "scenario": scenario,
            "n_isoforms": len(isoforms),
            "n_classes": N_raw.shape[0],
            "rank_A": int(np.linalg.matrix_rank(A)),
            "sigma_min": info["sigma_min"],
            "identifiable": int(info["sigma_min"] > 1e-10),
            "rmse_em": rmse(theta_em, theta_B),
            "mae_em": mae(theta_em, theta_B),
            "rmse_prop": rmse(theta_prop, theta_B),
            "mae_prop": mae(theta_prop, theta_B),
            "mae_uniform": mae(theta_uq, theta_B),
        })
    print(f"      评估基因数: {len(rows)}（跳过 gene_total=0: {skipped_zero}）")

    print("[4/4] 汇总与保存...")
    with open(RESULTS_DIR / "method_comparison.tsv", "w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)

    def med(key):
        vals = [r[key] for r in rows if not math.isnan(r[key])]
        return float(np.median(vals)) if vals else float("nan")

    metrics = {
        "n_genes": len(rows),
        "n_identifiable": int(sum(r["identifiable"] for r in rows)),
        "frac_identifiable": float(np.mean([r["identifiable"] for r in rows])),
        "rank_A_dist": {str(k): int(v) for k, v in zip(*np.unique([r["rank_A"] for r in rows], return_counts=True))},
        "em": {"mae_median": med("mae_em"), "rmse_median": med("rmse_em")},
        "proportional": {"mae_median": med("mae_prop"), "rmse_median": med("rmse_prop")},
        "uniform_fallback": {"mae_median": med("mae_uniform")},
        # 分层：可识别 vs 不可识别基因上 EM 的表现
        "em_identifiable_subset": {
            "n": int(sum(r["identifiable"] for r in rows)),
            "mae_median": float(np.median([r["mae_em"] for r in rows if r["identifiable"] and not math.isnan(r["mae_em"])])) if any(r["identifiable"] for r in rows) else float("nan"),
        },
        "em_nonidentifiable_subset": {
            "n": int(sum(1 - r["identifiable"] for r in rows)),
            "mae_median": float(np.median([r["mae_em"] for r in rows if not r["identifiable"] and not math.isnan(r["mae_em"])])) if any(not r["identifiable"] for r in rows) else float("nan"),
        },
    }
    with open(RESULTS_DIR / "metrics.json", "w", encoding="utf-8") as fh:
        json.dump(metrics, fh, indent=2)

    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
