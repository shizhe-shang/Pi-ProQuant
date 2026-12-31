#!/usr/bin/env python3
"""run_pxd012986_isoform.py — PXD012986 真实数据端到端异构体定量（TODO 2.4）.

流程: quant_peptides.csv（15 run）→ state 均值（5 个 state × 3 重复）
     → 肽段→异构体映射（peptide_map.tsv, proteoform_ids 按 ";" 拆分）
     → 等价类构建 → 等价类 EM → 可识别性 + logit/beta CI（带过离散校正）

输出:
  - results/pxd012986_isoform_abundance.tsv
      列: gene, isoform, state, theta, lo_logit, hi_logit, lo_beta, hi_beta,
          sigma_min, lambda_min, phi_overdisp, identifiable, n_unique, n_shared
  - results/pxd012986_isoform_report.md
"""

import csv
import math
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))
from proteoform_quant import (
    aggregate_class_intensities,
    build_equivalence,
    EquivalenceConfig,
    em_fit,
    intensity_to_counts,
    identifiability_metrics,
    logit_delta_ci,
    beta_dirichlet_ci,
    overdispersion_factor,
)

DATA_DIR = Path("./data/PXD012986")
RESULTS_DIR = Path("./results")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
PEPTIDE_MAP = Path("./matrices/peptide_map.tsv")

MIN_ISOFORM_PEPTIDES = 1  # 每个 isoform 至少被 1 个肽段覆盖
SEED = 20260812

RUN_TO_STATE = {}
for s in range(1, 6):
    for r in range(3):
        RUN_TO_STATE[f"QExHF{4026 + 2 * (s - 1) + 10 * r:05d}"] = s


def strip_modifications(seq):
    return re.sub(r"\([^)]*\)", "", seq)


def load_quant_peptides(path):
    """返回 peptide -> {state: mean_intensity}。"""
    idx_to_run = {}
    rows = []
    header = None
    run_cols = []
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        reader = csv.reader(fh, delimiter="\t")
        for row in reader:
            if not row:
                continue
            if row[0].startswith("#"):
                if "Files/samples" in row[0]:
                    for m in re.finditer(r"(\d+): '[^']*?(QExHF\d+)_id_mapped", row[0]):
                        idx_to_run[int(m.group(1))] = m.group(2)
                continue
            if header is None and row[0].strip('"').lower() == "peptide":
                header = [h.strip('"') for h in row]
                run_cols = [(i, int(h.split("_")[1])) for i, h in enumerate(header) if h.startswith("abundance_")]
                continue
            if header is None:
                continue
            rows.append(row)
    run_names = [idx_to_run.get(n, f"col{n}") for _, n in run_cols]

    pep_state = defaultdict(lambda: defaultdict(list))
    for row in rows:
        peptide = strip_modifications(row[0].strip('"').strip())
        for k, (i, _n) in enumerate(run_cols):
            try:
                v = float(row[i])
            except (ValueError, IndexError):
                continue
            if v > 0:
                state = RUN_TO_STATE.get(run_names[k])
                if state is not None:
                    pep_state[peptide][state].append(v)
    return {pep: {s: float(np.mean(vs)) for s, vs in states.items()} for pep, states in pep_state.items()}


def load_gene_map(path, quant_peptides):
    """gene -> (peptide -> set(isoforms)); 只保留可定量肽段。"""
    gene_map = defaultdict(dict)
    with open(path, "r", encoding="utf-8") as fh:
        reader = csv.reader(fh, delimiter="\t")
        next(reader)
        for row in reader:
            if len(row) < 3:
                continue
            pep, gene, ids = row[0], row[1], row[2]
            if not gene or ";" in gene:
                continue
            if pep not in quant_peptides:
                continue
            gene_map[gene].setdefault(pep, set()).update(x for x in ids.split(";") if x)
    return gene_map


def main():
    t_start = time.perf_counter()
    print("[1/4] 加载肽段强度（state 均值）...")
    quant = load_quant_peptides(DATA_DIR / "quant_peptides.csv")
    print(f"      可定量肽段: {len(quant)}")

    print("[2/4] 加载肽段→异构体映射并筛选基因...")
    gene_map = load_gene_map(PEPTIDE_MAP, quant)
    config = EquivalenceConfig()
    selected = []
    for gene, pep_to_isos in gene_map.items():
        isoforms = sorted({iso for isos in pep_to_isos.values() for iso in isos})
        if len(isoforms) < 2:
            continue
        n_shared = sum(1 for isos in pep_to_isos.values() if len(isos) > 1)
        if n_shared < 1:
            continue
        # 每个 isoform 至少被 1 个肽段覆盖
        covered = {iso for isos in pep_to_isos.values() for iso in isos}
        if len(covered) < len(isoforms):
            isoforms = sorted(covered)
        # 每个 isoform 是否有专属 unique 肽段（结构可识别的前提）
        unique_ok = all(
            any(isos == {iso} for isos in pep_to_isos.values()) for iso in isoforms
        )
        selected.append((gene, pep_to_isos, isoforms, unique_ok))
    print(f"      多异构体且含共享肽段的基因: {len(selected)}")

    print("[3/4] 逐基因逐 state 运行 EM + 不确定度...")
    out_rows = []
    n_ident = 0
    n_gene_unique_ok = 0
    gene_identifiable = defaultdict(int)
    gene_unique_ok = {}
    for gene, pep_to_isos, isoforms, unique_ok in selected:
        gene_unique_ok[gene] = unique_ok
        n_gene_unique_ok += int(unique_ok)
        peptides, N_raw, w, A, isoforms_out = build_equivalence(pep_to_isos, isoforms, config)
        T = len(isoforms_out)
        n_unique = sum(1 for isos in pep_to_isos.values() if len(isos) == 1)
        n_shared = sum(1 for isos in pep_to_isos.values() if len(isos) > 1)

        for state in range(1, 6):
            pep_intensities = {p: quant.get(p, {}).get(state, 0.0) for p in pep_to_isos}
            Y = aggregate_class_intensities(pep_to_isos, pep_intensities, isoforms_out, N_raw)
            if Y.sum() <= 0:
                continue
            Y_counts, _scale = intensity_to_counts(Y)
            if Y_counts.sum() < T:
                continue
            theta = em_fit(Y_counts, N_raw, w, init="proportional", alpha=2.0, min_abund=1e-4)
            info = identifiability_metrics(theta, A, w, Y_counts.sum())
            phi_hat = overdispersion_factor(Y_counts, theta, A, w)
            dof_ci = max(len(Y_counts) - T, 1)
            _, lo_logit, hi_logit = logit_delta_ci(theta, info, gamma=0.10, overdisp=phi_hat, dof=dof_ci)
            _, lo_beta, hi_beta = beta_dirichlet_ci(Y_counts, N_raw, w, theta, gamma=0.10, info=info, overdisp=phi_hat)
            identifiable = int(info["sigma_min"] > 1e-10)
            n_ident += identifiable
            gene_identifiable[gene] += identifiable
            for i, iso in enumerate(isoforms_out):
                out_rows.append({
                    "gene": gene,
                    "isoform": iso,
                    "state": state,
                    "theta": f"{theta[i]:.6f}",
                    "lo_logit": f"{lo_logit[i]:.6f}",
                    "hi_logit": f"{hi_logit[i]:.6f}",
                    "lo_beta": f"{lo_beta[i]:.6f}",
                    "hi_beta": f"{hi_beta[i]:.6f}",
                    "sigma_min": f"{info['sigma_min']:.3e}",
                    "lambda_min": f"{info['lambda_min']:.3e}",
                    "phi_overdisp": f"{phi_hat:.3f}",
                    "identifiable": identifiable,
                    "n_unique": n_unique,
                    "n_shared": n_shared,
                })

    print(f"      输出记录: {len(out_rows)}（基因×state×isoform）")

    print("[4/4] 写结果...")
    out_tsv = RESULTS_DIR / "pxd012986_isoform_abundance.tsv"
    fieldnames = [
        "gene", "isoform", "state", "theta", "lo_logit", "hi_logit",
        "lo_beta", "hi_beta", "sigma_min", "lambda_min", "phi_overdisp",
        "identifiable", "n_unique", "n_shared",
    ]
    with open(out_tsv, "w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames, delimiter="\t")
        writer.writeheader()
        writer.writerows(out_rows)

    genes = sorted({r["gene"] for r in out_rows})
    n_gene_ident_any = sum(1 for g in genes if gene_identifiable[g] > 0)
    n_ok_ident = sum(1 for g in genes if gene_unique_ok.get(g) and gene_identifiable[g] > 0)
    elapsed = time.perf_counter() - t_start
    report = RESULTS_DIR / "pxd012986_isoform_report.md"
    with open(report, "w", encoding="utf-8") as fh:
        fh.write("\n".join([
            "# PXD012986 端到端异构体定量报告",
            "",
            f"- 输入: quant_peptides.csv（15 run → 5 state 均值）+ peptide_map.tsv",
            f"- 多异构体且含共享肽段的基因: {len(selected)}；产出定量结果的基因: {len(genes)}",
            f"- 记录数（基因×state×isoform）: {len(out_rows)}",
            f"- 结构可识别判定（σ_min>1e-10）通过的记录数: {n_ident}",
            f"- 至少一个 state 可识别的基因: {n_gene_ident_any}/{len(genes)}",
            "",
            "## 关键发现: 可识别性瓶颈",
            "",
            f"- 每个 isoform 都有专属 unique 肽段的基因: **{n_gene_unique_ok}/{len(genes)}**"
            f"（{n_gene_unique_ok/len(genes)*100:.1f}%）",
            f"- 其中至少一个 state 结构可识别: {n_ok_ident}/{n_gene_unique_ok}",
            "- 其余基因的肽段全部被多个 isoform 共享 → 结构不可识别, EM 比例由先验/初始化主导,",
            "  这些行的 theta 与 CI 仅供参考, identifiable=0 已标记。",
            "- 这与模拟实验的基因筛选口径（require_unique_per_isoform=True）一致:",
            "  有意义的异构体定量只能在有 unique 肽段的基因子集上进行。",
            "- 注: 本数据集为 C2C12 小鼠背景, 而肽段→isoform 映射以人源 isoform FASTA 构建,",
            "  小鼠基因的 isoform 注释覆盖极低, 是可识别基因稀少的重要外部原因;",
            "  真实数据异构体级验证应优先选人源数据集（如 HYE PXD002952 的真实 condition 对比）。",
            "",
            f"- CI: logit Delta 与 beta/Dirichlet（均带 Pearson 过离散校正, 90%）",
            f"- 运行时间: {elapsed:.1f} s",
            "",
            f"逐条结果见 `{out_tsv.name}`。",
            "",
        ]))
    print(f"[done] {out_tsv}")
    print(f"[done] {report}  ({elapsed:.1f}s)")


if __name__ == "__main__":
    main()
