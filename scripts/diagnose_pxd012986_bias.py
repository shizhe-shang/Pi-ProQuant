#!/usr/bin/env python3
"""diagnose_pxd012986_bias.py — 诊断真实数据对比中的 -0.288 中位 log2FC 系统偏差.

旧管线（archive/legacy_scripts/）报告: 异构体丰度之和 vs OpenMS 蛋白组强度,
中位 log2FC = -0.288, SD = 1.275, 58.7% 蛋白组 |log2FC|>0.5。

本脚本分四步定位偏差来源:
  A. 复现旧结果（确认 -0.288 可复现）
  B. 剥离异构体分配步骤: 直接比较"蛋白组全部肽段强度之和"与 OpenMS 蛋白组强度
     —— 若此处已偏离 0, 偏差来自尺度/归一化而非分配算法
  C. 检验旧管线两个可疑实现:
     (1) real_isoform_quant.py 把跨 run 平均的标量复制到全部 15 个 run
     (2) 肽段求和把"同时映射到组外蛋白"的肽段强度全额计入组内
  D. 逐 run 尺度检查（ConsensusMapNormalizer 输出是否列间同尺度）

输出: results/pxd012986_bias_diagnosis.md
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


def strip_modifications(seq):
    return re.sub(r"\([^)]*\)", "", seq)


def load_quant_peptides(path):
    """解析 quant_peptides.csv.

    从 '# Files/samples' 注释行提取 abundance_i -> QExHF run 名的映射,
    返回 (peptide -> {run: intensity}, run_names)。
    """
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
                # abundance_N 的 N 直接对应 '# Files/samples' 中的文件序号
                run_cols = [(i, int(h.split("_")[1])) for i, h in enumerate(header) if h.startswith("abundance_")]
                continue
            if header is None:
                continue
            rows.append(row)

    run_names = [idx_to_run.get(n, f"col{n}") for _, n in run_cols]
    data = {}
    for row in rows:
        peptide = strip_modifications(row[0].strip('"').strip())
        intensities = {}
        for k, (i, _n) in enumerate(run_cols):
            try:
                v = float(row[i])
                if v > 0:
                    intensities[run_names[k]] = v
            except (ValueError, IndexError):
                pass
        if intensities:
            # 同一 stripped 序列可能多次出现（不同修饰），取每 run 之和
            if peptide in data:
                for run, v in intensities.items():
                    data[peptide][run] = data[peptide].get(run, 0.0) + v
            else:
                data[peptide] = intensities
    return data, run_names


def load_protein_matrix(path):
    """返回 (group_id -> {run: intensity}, run_cols, group_id -> accessions set)。"""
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
            accs = {a.strip() for a in group_id.split(";") if a.strip()}
            group_accs[group_id] = accs
            vals = {}
            for run in run_cols:
                try:
                    vals[run] = float(row[run_idx[run]])
                except (ValueError, IndexError):
                    vals[run] = 0.0
            data[group_id] = vals
    return data, run_cols, group_accs


def load_peptide_map(path):
    """peptide -> set(accessions)。"""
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


def med(vals):
    return statistics.median(vals) if vals else float("nan")


def main():
    print("[1/4] 加载数据...")
    quant_data, quant_runs = load_quant_peptides(DATA_DIR / "quant_peptides.csv")
    openms_data, openms_runs, group_accs = load_protein_matrix(DATA_DIR / "01-DDA-protein_FDR-sparse_proteins.csv")
    pep_map = load_peptide_map(PEPTIDE_MAP)
    print(f"      可定量肽段: {len(quant_data)}, runs(quant): {quant_runs}")
    print(f"      OpenMS 蛋白组: {len(openms_data)}, runs(openms): {openms_runs}")

    common_runs = [r for r in openms_runs if r in set(quant_runs)]
    print(f"      共同 runs: {len(common_runs)}")
    if len(common_runs) != 15:
        print("      [警告] run 映射不完整, 请检查 abundance_i -> QExHF 映射")

    # 只保留能在 quant_data 中找到、且映射到蛋白组的肽段
    acc_peptides = defaultdict(set)
    for pep, accs in pep_map.items():
        if pep in quant_data:
            for acc in accs:
                acc_peptides[acc].add(pep)

    # A. 逐 run / 逐组 收集:
    #    pep_sum_clean: 仅组内肽段强度之和
    #    pep_sum_all:   含跨组共享肽段（旧管线口径）之和
    #    openms_val:    OpenMS 蛋白组强度
    print("[2/4] 逐蛋白组聚合肽段强度...")
    records = []  # (group_id, n_acc, run, pep_sum_clean, pep_sum_all, openms)
    for group_id, accs in group_accs.items():
        peps = set()
        for acc in accs:
            peps.update(acc_peptides.get(acc, set()))
        if not peps:
            continue
        clean = [p for p in peps if pep_map[p] <= accs]
        cross = [p for p in peps if not (pep_map[p] <= accs)]
        for run in common_runs:
            s_clean = sum(quant_data[p].get(run, 0.0) for p in clean)
            s_all = s_clean + sum(quant_data[p].get(run, 0.0) for p in cross)
            records.append((group_id, len(accs), run, s_clean, s_all, openms_data[group_id][run]))

    print(f"      组×run 记录数: {len(records)}")

    def log2_ratio(num, den):
        if num > 0 and den > 0:
            return math.log2(num / den)
        return None

    def summarize(name, filt):
        """filt: record -> log2 ratio or None"""
        per_run = defaultdict(list)
        for rec in records:
            group_id, n_acc, run, s_clean, s_all, op = rec
            r = filt(rec)
            if r is not None:
                per_run[run].append(r)
        all_vals = [v for vs in per_run.values() for v in vs]
        run_medians = {run: med(vs) for run, vs in per_run.items()}
        return {
            "name": name,
            "n": len(all_vals),
            "median": med(all_vals),
            "sd": statistics.stdev(all_vals) if len(all_vals) > 1 else float("nan"),
            "frac_gt_0.5": sum(1 for v in all_vals if abs(v) > 0.5) / len(all_vals) if all_vals else float("nan"),
            "run_medians": run_medians,
        }

    print("[3/4] 计算各口径的 log2(肽段聚合/OpenMS)...")
    # 单 accession 组（对照: 无需分配, 直接检验尺度）
    s1 = summarize("单accession组: clean肽段和 / OpenMS",
                   lambda r: log2_ratio(r[3], r[5]) if r[1] == 1 else None)
    # 多 accession 组
    m1 = summarize("多accession组: clean肽段和 / OpenMS",
                   lambda r: log2_ratio(r[3], r[5]) if r[1] > 1 else None)
    m2 = summarize("多accession组: 全部肽段和(含跨组) / OpenMS",
                   lambda r: log2_ratio(r[4], r[5]) if r[1] > 1 else None)

    # 旧管线口径: 跨 run 平均的肽段和（=异构体和）vs 每 run OpenMS
    group_mean_all = defaultdict(list)
    for group_id, n_acc, run, s_clean, s_all, op in records:
        if n_acc > 1:
            group_mean_all[group_id].append(s_all)
    legacy_records = []
    for group_id, n_acc, run, s_clean, s_all, op in records:
        if n_acc > 1:
            mu = statistics.mean(group_mean_all[group_id]) if group_mean_all[group_id] else 0.0
            legacy_records.append((group_id, run, mu, op))
    legacy_per_run = defaultdict(list)
    for group_id, run, mu, op in legacy_records:
        r = log2_ratio(op, mu)  # 旧报告: log2(异构体和/OpenMS), 异构体和为常数
        if r is not None:
            legacy_per_run[run].append(-r)  # 转回 log2(异构体和/OpenMS) = -log2(OpenMS/const)
    legacy_all = [v for vs in legacy_per_run.values() for v in vs]
    # 旧报告口径是"每蛋白组先取中位, 再取中位"
    legacy_group_meds = []
    by_group = defaultdict(list)
    for group_id, run, mu, op in legacy_records:
        r = log2_ratio(mu, op)
        if r is not None:
            by_group[group_id].append(r)
    legacy_group_meds = [med(vs) for vs in by_group.values() if vs]

    print("[4/4] 写报告...")
    lines = [
        "# PXD012986 真实数据对比偏差诊断",
        "",
        "目的: 定位旧管线报告的 **-0.288 中位 log2FC / SD 1.275** 系统偏差来源。",
        "",
        "## 数据口径",
        "",
        f"- 肽段矩阵: `data/PXD012986/quant_peptides.csv`（OpenMS ConsensusMapNormalizer 输出, 已归一化）",
        f"- 蛋白组矩阵: `data/PXD012986/01-DDA-protein_FDR-sparse_proteins.csv`（统计分析后矩阵）",
        f"- 肽段→蛋白映射: `matrices/peptide_map.tsv`",
        f"- 可定量肽段 {len(quant_data)}, OpenMS 蛋白组 {len(openms_data)}, 共同 run {len(common_runs)}",
        "",
        "## 0. 旧结果复现",
        "",
        f"- 每蛋白组中位 log2FC 的中位数（旧口径, 异构体和=跨run均值常数）: **{med(legacy_group_meds):.3f}**（旧报告 -0.288）",
        f"- SD: {statistics.stdev(legacy_group_meds):.3f}（旧报告 1.275）",
        "",
        "## 1. 对照实验: 单 accession 蛋白组（无需共享肽段分配）",
        "",
        f"- {s1['name']}: n={s1['n']}, 中位={s1['median']:.3f}, SD={s1['sd']:.3f}, |log2FC|>0.5 占比={s1['frac_gt_0.5']*100:.1f}%",
        "",
        "解读: 单 accession 组不存在分配问题, 若此处中位数显著偏离 0, 说明**两张矩阵本身不在同一尺度**",
        "（归一化/聚合方式差异）, 偏差与异构体分配算法无关。",
        "",
        "## 2. 多 accession 蛋白组: 肽段直接求和（绕开分配算法）",
        "",
        f"- {m1['name']}: n={m1['n']}, 中位={m1['median']:.3f}, SD={m1['sd']:.3f}, |log2FC|>0.5 占比={m1['frac_gt_0.5']*100:.1f}%",
        f"- {m2['name']}: n={m2['n']}, 中位={m2['median']:.3f}, SD={m2['sd']:.3f}, |log2FC|>0.5 占比={m2['frac_gt_0.5']*100:.1f}%",
        "",
        "## 3. 逐 run 尺度（多accession组, clean肽段和/OpenMS 的 run 内中位数）",
        "",
        "| Run | 单acc clean/OpenMS | 多acc clean/OpenMS |",
        "|-----|-----|-----|",
    ]
    for run in common_runs:
        a = s1["run_medians"].get(run, float("nan"))
        b = m1["run_medians"].get(run, float("nan"))
        lines.append(f"| {run} | {a:.3f} | {b:.3f} |")

    lines += [
        "",
        "## 4. 结论",
        "",
    ]

    # 自动结论
    concl = []
    if abs(s1["median"]) > 0.3:
        concl.append(
            f"1. **尺度不匹配是主因**: 单 accession 对照组的中位 log2FC = {s1['median']:.3f}, "
            f"显著偏离 0。两张矩阵的聚合/归一化口径不同, 直接比较强度绝对值无意义。"
        )
    else:
        concl.append(
            f"1. 单 accession 对照组中位 log2FC = {s1['median']:.3f}, 尺度基本一致, 偏差需从分配环节找。"
        )
    spread = max(m1["run_medians"].values()) - min(m1["run_medians"].values()) if m1["run_medians"] else 0
    if spread > 0.3:
        concl.append(
            f"2. **逐 run 尺度不一致**: run 内中位数极差 = {spread:.3f}。"
            f"旧管线把跨 run 平均的常数与逐 run 的 OpenMS 值比较, run 间尺度差被直接转成 log2FC 偏差。"
        )
    else:
        concl.append(f"2. 逐 run 尺度基本一致（极差 {spread:.3f}）。")
    if m2["median"] - m1["median"] > 0.2:
        concl.append(
            f"3. **跨组共享肽段重复计入**: 含跨组肽段时中位数上升 {m2['median']-m1['median']:.3f}, "
            f"旧管线把映射到组外蛋白的肽段强度全额计入, 导致异构体和高估。"
        )
    else:
        concl.append(f"3. 跨组共享肽段影响较小（中位数差 {m2['median']-m1['median']:.3f}）。")
    concl.append(
        "4. 建议: 真实数据验证应改为比较**蛋白组水平的跨 condition 比值（log2FC(state_i/state_1)）**而非绝对强度,"
        " 尺度因子在比值中抵消; 或使用 spike-in 已知倍数的蛋白做 ground truth。"
    )
    lines += concl + [""]

    report = RESULTS_DIR / "pxd012986_bias_diagnosis.md"
    with open(report, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines))
    print(f"[done] {report}")
    print("\n".join(concl))


if __name__ == "__main__":
    main()
