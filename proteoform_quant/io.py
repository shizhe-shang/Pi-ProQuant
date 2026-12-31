"""io.py — 标准肽段定量矩阵的读取与格式转换.

标准输入格式（wide 肽段矩阵，TSV/CSV 均可）::

    peptide    proteins              sample_1    sample_2    ...
    PEPTIDER   P12345;P12345-2       12345.6     23456.7     ...

- 必须有一列肽段序列与一列蛋白归属（同一肽段多蛋白用 ; 分隔）；
- 其余列全部视为样本强度列（数值）；缺失/0 按未检出处理。

内置预设：
- ``generic``   ：上述标准格式（列名大小写不敏感，见 *_COL_CANDIDATES）
- ``maxquant``  ：MaxQuant/FragPipe peptides.txt（Sequence + Proteins + "Intensity <run>" 列）
- ``diaumpire`` ：DIAumpire PeptideSummary（Sequence + Protein + "*_MS1" 列）
"""

from pathlib import Path

import pandas as pd

PEPTIDE_COL_CANDIDATES = ["peptide", "sequence", "stripped.sequence", "peptide sequence"]
PROTEIN_COL_CANDIDATES = ["proteins", "protein", "protein.ids", "protein id", "leading proteins"]

PRESETS = {
    "generic": {"peptide": PEPTIDE_COL_CANDIDATES, "protein": PROTEIN_COL_CANDIDATES,
                "intensity_prefix": None, "intensity_suffix": None},
    "maxquant": {"peptide": ["sequence"], "protein": ["proteins"],
                 "intensity_prefix": "intensity ", "intensity_suffix": None},
    "diaumpire": {"peptide": ["sequence"], "protein": ["protein"],
                  "intensity_prefix": None, "intensity_suffix": "_ms1"},
}


def _detect_delimiter(path: Path) -> str:
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        first = fh.readline()
    return "\t" if first.count("\t") >= first.count(",") else ","


def _find_col(columns, candidates, what: str) -> str:
    lower = {c.lower().strip().strip('"'): c for c in columns}
    for cand in candidates:
        if cand in lower:
            return lower[cand]
    raise ValueError(f"未找到{what}列（候选名: {candidates}）；现有列: {list(columns)[:10]}...")


def load_peptide_matrix(
    path,
    fmt: str = "auto",
    peptide_col: str = None,
    protein_col: str = None,
    delimiter: str = None,
) -> pd.DataFrame:
    """读取肽段定量矩阵并归一化为标准格式.

    参数:
      path: 矩阵文件路径（TSV/CSV）
      fmt: "auto" | "generic" | "maxquant" | "diaumpire"；auto 依次尝试各预设
      peptide_col / protein_col: 手动指定列名（优先级高于预设）
      delimiter: 手动指定分隔符；None 时自动检测

    返回:
      DataFrame，列为 [peptide, proteins, <样本列...>]；强度为 float，未检出为 0.0。
    """
    path = Path(path)
    if delimiter is None:
        delimiter = _detect_delimiter(path)
    raw = pd.read_csv(path, sep=delimiter, dtype=str)
    raw.columns = [c.strip().strip('"') for c in raw.columns]

    if fmt != "auto" and fmt not in PRESETS:
        raise ValueError(f"未知格式: {fmt}")

    presets_to_try = ["diaumpire", "maxquant", "generic"] if fmt == "auto" else [fmt]
    last_err = None
    for name in presets_to_try:
        p = PRESETS[name]
        try:
            pep_col = peptide_col or _find_col(raw.columns, p["peptide"], "肽段")
            prot_col = protein_col or _find_col(raw.columns, p["protein"], "蛋白")

            # 强度列：按预设的前/后缀规则；无规则时取其余列中"大部分可解析为数值"的列
            if p["intensity_prefix"]:
                sample_cols = [c for c in raw.columns if c.lower().startswith(p["intensity_prefix"])]
            elif p["intensity_suffix"]:
                sample_cols = [c for c in raw.columns if c.lower().endswith(p["intensity_suffix"])]
            else:
                sample_cols = []
                for c in raw.columns:
                    if c in (pep_col, prot_col):
                        continue
                    ratio = pd.to_numeric(raw[c], errors="coerce").notna().mean()
                    if ratio >= 0.5:
                        sample_cols.append(c)
            if not sample_cols:
                raise ValueError("未找到任何样本强度列")
            break
        except ValueError as e:
            last_err = e
    else:
        raise last_err

    out = raw[[pep_col, prot_col] + sample_cols].copy()
    out.columns = ["peptide", "proteins"] + sample_cols
    out["peptide"] = out["peptide"].str.strip()
    out["proteins"] = out["proteins"].fillna("").str.strip().str.rstrip(";")
    out = out[(out["peptide"] != "") & (out["proteins"] != "")]
    for c in sample_cols:
        out[c] = pd.to_numeric(out[c], errors="coerce").fillna(0.0).clip(lower=0.0)
    # 同一肽段多次出现时按蛋白集合合并取均值
    out = out.groupby(["peptide", "proteins"], as_index=False)[sample_cols].mean()
    return out.reset_index(drop=True)


def peptide_mean_intensity(df: pd.DataFrame) -> dict:
    """标准矩阵 → {peptide: 跨样本平均强度}（仅计正值）。"""
    sample_cols = [c for c in df.columns if c not in ("peptide", "proteins")]
    result = {}
    for _, row in df.iterrows():
        vals = [v for v in row[sample_cols] if v > 0]
        if vals:
            result[row["peptide"]] = sum(vals) / len(vals)
    return result


def attach_peptide_map(df: pd.DataFrame, peptide_map_path) -> pd.DataFrame:
    """将标准矩阵与肽段→isoform 映射取交集，输出每基因的 shared/unique 统计.

    peptide_map 格式: TSV，至少含 peptide / gene / proteoform_ids（; 分隔）三列，
    与 `matrices/peptide_map.tsv` 一致。

    返回 DataFrame: [gene, n_peptides, n_isoforms, n_shared, n_unique]，按基因汇总。
    """
    pm = pd.read_csv(peptide_map_path, sep="\t", dtype=str)
    pm.columns = [c.strip() for c in pm.columns]
    pep_col = _find_col(pm.columns, ["peptide", "sequence"], "肽段")
    gene_col = _find_col(pm.columns, ["gene"], "基因")
    acc_col = _find_col(pm.columns, ["proteoform_ids", "accessions", "isoforms"], "isoform")
    pm = pm[[pep_col, gene_col, acc_col]].dropna()
    pm.columns = ["peptide", "gene", "accessions"]

    obs = set(df["peptide"])
    pm = pm[pm["peptide"].isin(obs) & ~pm["gene"].str.contains(";", na=False)]
    rows = []
    for gene, grp in pm.groupby("gene"):
        iso_sets = [set(a.split(";")) for a in grp["accessions"]]
        isoforms = set().union(*iso_sets)
        n_shared = sum(1 for s in iso_sets if len(s) > 1)
        n_unique = sum(1 for s in iso_sets if len(s) == 1)
        rows.append({
            "gene": gene,
            "n_peptides": len(grp),
            "n_isoforms": len(isoforms),
            "n_shared": n_shared,
            "n_unique": n_unique,
        })
    if not rows:
        return pd.DataFrame(columns=["gene", "n_peptides", "n_isoforms", "n_shared", "n_unique"])
    return pd.DataFrame(rows).sort_values("n_peptides", ascending=False).reset_index(drop=True)
