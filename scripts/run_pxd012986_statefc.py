#!/usr/bin/env python3
"""run_pxd012986_statefc.py — PXD012986 蛋白水平 state 间 log2FC 对照实验.

诊断（results/pxd012986_bias_diagnosis.md）已证明绝对强度尺度不匹配,
本脚本改为比较跨 condition 的比值（尺度因子在比值中抵消）:

  - 我方定量: 蛋白组 = clean 肽段（只映射到组内 accession）强度之和, 逐 run
  - 对照:     OpenMS 蛋白组矩阵（01-DDA-protein_FDR-sparse_proteins.csv）
  - 指标:     state s vs state 1 的 log2FC, 两边逐组逐 state 求差

验收（TODO 2.2）: log2FC 差的中位绝对偏差 ≤ 0.3。

输出:
  - results/pxd012986_statefc_comparison.tsv: 逐组逐 state 的两边 log2FC
  - results/pxd012986_statefc_report.md
"""

import csv
import math
import re
import statistics
from collections import defaultdict
from pathlib import Path

DATA_DIR = Path("./data/PXD012986")
RESULTS_DIR = Path("./results")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
PEPTIDE_MAP = Path("./matrices/peptide_map.tsv")

# assay_information.txt: state s, replicate r -> QExHF04026 + 2*(s-1) + 10*(r-1)
RUN_TO_STATE = {}
for s in range(1, 6):
    for r in range(3):
        RUN_TO_STATE[f"QExHF{4026 + 2 * (s - 1) + 10 * r:05d}"] = s


def strip_modifications(seq):
    return re.sub(r"\([^)]*\)", "", seq)


def load_quant_peptides(path):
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
    data = {}
    for row in rows:
        peptide = strip_modifications(row[0].strip('"').strip())
        for k, (i, _n) in enumerate(run_cols):
            try:
                v = float(row[i])
            except (ValueError, IndexError):
                continue
            if v > 0:
                data.setdefault(peptide, {})[run_names[k]] = data.get(peptide, {}).get(run_names[k], 0.0) + v
    return data


def load_protein_matrix(path):
    data = {}
    group_accs = {}
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        reader = csv.reader(fh, delimiter=",")
        header = next(reader)
        run_cols = [h.strip('"') for h in header if h.startswith("QExHF")]
        run_idx = {h: header.index(h) for h in run_cols}
        for row in reader:
            if not row:
                continue
            group_id = row[0].strip('"')
            group_accs[group_id] = {a.strip() for a in group_id.split(";") if a.strip()}
            vals = {}
            for run in run_cols:
                try:
                    vals[run] = float(row[run_idx[run]])
                except (ValueError, IndexError):
                    vals[run] = 0.0
            data[group_id] = vals
    return data, run_cols, group_accs


def load_peptide_map(path):
    mapping = defaultdict(set)
    with open(path, "r", encoding="utf-8") as fh:
        reader = csv.reader(fh, delimiter="\t")
        next(reader)
        for row in reader:
            if len(row) >= 3:
                for acc in row[2].split(";"):
                    if acc:
                        mapping[row[0]].add(acc)
    return mapping


def state_means(per_run):
    """{run: val} -> {state: mean}（仅 >0 的 run 参与平均）。"""
    by_state = defaultdict(list)
    for run, v in per_run.items():
        s = RUN_TO_STATE.get(run)
        if s is not None and v > 0:
            by_state[s].append(v)
    return {s: statistics.mean(vs) for s, vs in by_state.items() if vs}


def main():
    print("[1/3] 加载数据...")
    quant_data = load_quant_peptides(DATA_DIR / "quant_peptides.csv")
    openms_data, openms_runs, group_accs = load_protein_matrix(DATA_DIR / "01-DDA-protein_FDR-sparse_proteins.csv")
    pep_map = load_peptide_map(PEPTIDE_MAP)

    acc_peptides = defaultdict(set)
    for pep, accs in pep_map.items():
        if pep in quant_data:
            for acc in accs:
                acc_peptides[acc].add(pep)

    print("[2/3] 逐组计算 state 均值与 log2FC...")
    rows = []
    for group_id, accs in group_accs.items():
        peps = set()
        for acc in accs:
            peps.update(acc_peptides.get(acc, set()))
        clean = [p for p in peps if pep_map[p] <= accs]
        if not clean:
            continue

        ours_run = {}
        for run in openms_runs:
            ours_run[run] = sum(quant_data[p].get(run, 0.0) for p in clean)
        ours_state = state_means(ours_run)
        openms_state = state_means(openms_data[group_id])
        if 1 not in ours_state or 1 not in openms_state:
            continue
        for s in range(2, 6):
            if s not in ours_state or s not in openms_state:
                continue
            fc_ours = math.log2(ours_state[s] / ours_state[1])
            fc_openms = math.log2(openms_state[s] / openms_state[1])
            rows.append({
                "group": group_id,
                "n_acc": len(accs),
                "n_clean_pep": len(clean),
                "state": s,
                "log2fc_ours": fc_ours,
                "log2fc_openms": fc_openms,
                "diff": fc_ours - fc_openms,
            })

    print(f"      组×state 记录: {len(rows)}")
    out_tsv = RESULTS_DIR / "pxd012986_statefc_comparison.tsv"
    fieldnames = ["group", "n_acc", "n_clean_pep", "state", "log2fc_ours", "log2fc_openms", "diff"]
    with open(out_tsv, "w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)

    print("[3/3] 汇总...")
    diffs = [r["diff"] for r in rows]
    abs_diffs = [abs(d) for d in diffs]
    by_state = defaultdict(list)
    for r in rows:
        by_state[r["state"]].append(r["diff"])
    single = [r["diff"] for r in rows if r["n_acc"] == 1]
    multi = [r["diff"] for r in rows if r["n_acc"] > 1]

    def st(vals):
        if not vals:
            return {"n": 0, "median": float("nan"), "median_abs": float("nan"), "sd": float("nan")}
        return {
            "n": len(vals),
            "median": statistics.median(vals),
            "median_abs": statistics.median([abs(v) for v in vals]),
            "sd": statistics.stdev(vals) if len(vals) > 1 else float("nan"),
        }

    lines = [
        "# PXD012986 蛋白水平 state 间 log2FC 对照",
        "",
        "口径: 我方 = clean 肽段逐 run 求和 → state 均值 → log2FC(state/state1); 对照 = OpenMS 蛋白组矩阵同口径。",
        "绝对尺度因子在比值中抵消, 规避了 pxd012986_bias_diagnosis.md 揭示的尺度不匹配问题。",
        "",
        "## 总体",
        "",
        f"- 组×state 记录数: {len(rows)}（覆盖 {len(set(r['group'] for r in rows))} 个蛋白组）",
        f"- log2FC 差（我方 − OpenMS）中位数: **{st(diffs)['median']:.3f}**",
        f"- |log2FC 差| 中位数: **{st(diffs)['median_abs']:.3f}**（验收 ≤ 0.3）",
        f"- log2FC 差 SD: {st(diffs)['sd']:.3f}",
        "",
        "## 分层",
        "",
        f"- 单 accession 组: n={st(single)['n']}, 中位差 {st(single)['median']:.3f}, |差|中位 {st(single)['median_abs']:.3f}",
        f"- 多 accession 组: n={st(multi)['n']}, 中位差 {st(multi)['median']:.3f}, |差|中位 {st(multi)['median_abs']:.3f}",
        "",
        "## 逐 state",
        "",
        "| State | n | 中位差 | |差|中位 |",
        "|---|---|---|---|",
    ]
    for s in sorted(by_state):
        v = st(by_state[s])
        lines.append(f"| {s} vs 1 | {v['n']} | {v['median']:.3f} | {v['median_abs']:.3f} |")
    lines.append("")

    report = RESULTS_DIR / "pxd012986_statefc_report.md"
    with open(report, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines))
    print(f"[done] {out_tsv}")
    print(f"[done] {report}")
    print(f"      |log2FC diff| 中位数 = {st(diffs)['median_abs']:.3f}")


if __name__ == "__main__":
    main()
