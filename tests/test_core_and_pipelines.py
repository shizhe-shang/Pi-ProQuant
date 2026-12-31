"""Unit tests for core bug fixes and pipeline helper fixes."""

import csv
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm, t as t_dist

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from proteoform_quant import (
    EquivalenceConfig,
    ProteoformMultinomialTorch,
    ProteoformNBTorch,
    aggregate_class_intensities,
    attach_peptide_map,
    beta_dirichlet_ci,
    build_equivalence,
    covariance_ci,
    em_fit,
    identifiability_metrics,
    intensity_to_counts,
    is_identifiable,
    is_practically_identifiable,
    load_peptide_map,
    load_peptide_matrix,
    log_delta_ci,
    logit_delta_ci,
    overdispersion_factor,
    parametric_bootstrap_ci,
)
from proteoform_quant.uncertainty import _ci_quantile


def _load_module(rel_path: str, name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------
# 1. identifiability.py
# ---------------------------------------------------------------------------

def test_identifiability_t1_and_m0_and_underdetermined():
    # T=1, M=0
    info_t1_m0 = identifiability_metrics(
        np.array([1.0]), np.zeros((0, 1)), np.array([0.0]), N=100
    )
    assert info_t1_m0["n_tangent"] == 0
    assert info_t1_m0["sigma_min"] == 0.0
    assert len(info_t1_m0["singular_values"]) == 0
    assert not is_identifiable(info_t1_m0)

    # T=1, M=1 with positive weight
    info_t1_m1 = identifiability_metrics(
        np.array([1.0]), np.array([[1.0]]), np.array([4.0]), N=100
    )
    assert info_t1_m1["n_tangent"] == 0
    assert info_t1_m1["sigma_min"] == 1.0
    assert is_identifiable(info_t1_m1)
    assert is_practically_identifiable(info_t1_m1, N=100)
    assert not is_practically_identifiable(info_t1_m1, N=0)

    # T=3, M=0
    info_t3_m0 = identifiability_metrics(
        np.array([0.4, 0.4, 0.2]), np.zeros((0, 3)), np.array([0.0, 0.0, 0.0]), N=100
    )
    assert info_t3_m0["n_tangent"] == 2
    assert info_t3_m0["sigma_min"] == 0.0
    assert len(info_t3_m0["singular_values"]) == 2
    assert not is_identifiable(info_t3_m0)

    # T=3, M=1 (underdetermined: M < T - 1)
    A_under = np.array([[1.0, 0.5, 0.0]])
    w_under = np.array([2.0, 2.0, 1.0])
    info_under = identifiability_metrics(
        np.array([0.4, 0.4, 0.2]), A_under, w_under, N=100
    )
    assert info_under["n_tangent"] == 2
    assert len(info_under["singular_values"]) == 2
    assert info_under["sigma_min"] == 0.0
    assert int(np.sum(info_under["singular_values"] > 1e-10)) == 1
    assert not is_identifiable(info_under)


def test_identifiability_counts_singular_values_above_threshold():
    N_raw = np.array([
        [5, 0, 0],
        [0, 5, 0],
        [0, 0, 5],
        [2, 2, 0],
    ], dtype=float)
    w = N_raw.sum(axis=0)
    A = N_raw / w
    info = identifiability_metrics(np.array([0.5, 0.3, 0.2]), A, w, N=5000)
    assert info["n_tangent"] == 2
    assert int(np.sum(info["singular_values"] > 1e-10)) == 2
    assert is_identifiable(info)
    assert is_practically_identifiable(info, N=5000)


# ---------------------------------------------------------------------------
# 2. torch_model.py
# ---------------------------------------------------------------------------

def test_torch_nb_dirichlet_prior_pulls_toward_interior():
    # P1 has unique counts; P2 has zero unique counts and small shared counts.
    # A proper positive Dirichlet prior (alpha > 0, min_abund > 0) must pull
    # theta[1] UPWARD toward interior relative to alpha = 0 (not push it down).
    N_raw = np.array([
        [5.0, 0.0],
        [1.0, 1.0],
    ])
    w = N_raw.sum(axis=0)
    A = N_raw / w
    Y = np.array([100.0, 2.0])

    m_no_prior = ProteoformNBTorch(T=2, init_theta=np.array([0.8, 0.2]))
    res_no = m_no_prior.fit(Y, A, w, alpha=0.0, min_abund=0.2, lr=0.05, max_iter=1500)

    m_with_prior = ProteoformNBTorch(T=2, init_theta=np.array([0.8, 0.2]))
    res_yes = m_with_prior.fit(Y, A, w, alpha=20.0, min_abund=0.2, lr=0.05, max_iter=1500)

    assert res_yes["theta_hat"][1] > res_no["theta_hat"][1] + 0.01

    # max_iter=0 should not raise UnboundLocalError
    res_zero = ProteoformNBTorch(T=2).fit(Y, A, w, max_iter=0)
    assert np.isclose(res_zero["theta_hat"].sum(), 1.0)


def test_torch_multinomial_matches_em_fit():
    N_raw = np.array([
        [8, 0, 0], [0, 8, 0], [0, 0, 8],
        [3, 3, 0], [0, 3, 3],
    ], dtype=float)
    w = N_raw.sum(axis=0)
    A = N_raw / w
    Y = np.array([400, 280, 120, 130, 70], dtype=float)

    theta_em = em_fit(Y, N_raw, w, alpha=0.0)
    model = ProteoformMultinomialTorch(T=3, init_theta=theta_em.copy())
    res = model.fit(Y, A, w, lr=0.02, max_iter=1500, tol=1e-10)
    assert np.allclose(res["theta_hat"], theta_em, atol=1e-4)


# ---------------------------------------------------------------------------
# 3. io.py
# ---------------------------------------------------------------------------

def test_load_peptide_matrix_auto_generic_with_maxquant_headers(tmp_path):
    # Generic table using Sequence + Proteins headers but NO "Intensity " columns
    tsv = tmp_path / "generic_mq_like.tsv"
    pd.DataFrame({
        "Sequence": ["PEPA", "PEPB"],
        "Proteins": ["P1", "P1;P2"],
        "Sample_A": [1000.0, 2000.0],
        "Sample_B": [1500.0, 2500.0],
    }).to_csv(tsv, sep="\t", index=False)

    df = load_peptide_matrix(tsv, fmt="auto")
    assert list(df.columns) == ["peptide", "proteins", "Sample_A", "Sample_B"]
    assert len(df) == 2

    with pytest.raises(ValueError, match="未知格式"):
        load_peptide_matrix(tsv, fmt="not_a_format")


def test_attach_peptide_map_skips_semicolon_genes(tmp_path):
    pm = tmp_path / "peptide_map.tsv"
    with open(pm, "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh, delimiter="\t")
        w.writerow(["peptide", "gene", "proteoform_ids", "is_unique", "species"])
        w.writerow(["PEPA", "G1", "P1", "1", ""])
        w.writerow(["PEPB", "G1", "P1;P2", "0", ""])
        w.writerow(["PEPC", "G1;G2", "P1;Q1", "0", ""])

    df = pd.DataFrame({
        "peptide": ["PEPA", "PEPB", "PEPC"],
        "proteins": ["P1", "P1;P2", "P1;Q1"],
        "S1": [100.0, 200.0, 300.0],
    })
    stats = attach_peptide_map(df, pm)
    assert list(stats["gene"]) == ["G1"]
    assert int(stats.loc[0, "n_peptides"]) == 2


# ---------------------------------------------------------------------------
# 4. uncertainty.py & model.py & equivalence.py
# ---------------------------------------------------------------------------

def test_ci_quantile_clamps_dof_below_one():
    q_clamped = _ci_quantile(0.10, dof=0.2)
    assert np.isclose(q_clamped, float(t_dist.ppf(0.95, 1.0)))
    assert q_clamped > float(norm.ppf(0.95))


def test_uncertainty_handles_t1_zero_info_and_unscaled():
    # T = 1 edge case
    theta1 = np.array([1.0])
    A1 = np.array([[1.0]])
    w1 = np.array([2.0])
    Y1 = np.array([100.0])
    info1 = identifiability_metrics(theta1, A1, w1, Y1.sum())
    assert overdispersion_factor(Y1, theta1, A1, w1) == 1.0
    _, se1, lo1, hi1 = covariance_ci(theta1, info1, dof=0.0)
    assert np.allclose(se1, [0.0]) and np.allclose(lo1, [1.0]) and np.allclose(hi1, [1.0])
    _, lo_l1, hi_l1 = logit_delta_ci(theta1, info1, dof=0.0)
    assert np.allclose(lo_l1, [1.0]) and np.allclose(hi_l1, [1.0])
    _, lo_g1, hi_g1 = log_delta_ci(theta1, info1, dof=0.0)
    assert np.allclose(lo_g1, [1.0]) and np.allclose(hi_g1, [1.0])
    se_b1, lo_b1, hi_b1 = beta_dirichlet_ci(Y1, np.array([[2.0]]), w1, theta1, info=info1)
    assert np.all(np.isfinite(se_b1)) and np.allclose(lo_b1, [1.0]) and np.allclose(hi_b1, [1.0])

    # T = 2 with zero counts (N = 0 -> zero F_tan)
    theta2 = np.array([0.5, 0.5])
    N2 = np.array([[2.0, 0.0], [0.0, 2.0]])
    w2 = N2.sum(axis=0)
    A2 = N2 / w2
    Y_zero = np.array([0.0, 0.0])
    info2 = identifiability_metrics(theta2, A2, w2, 0.0)
    _, se2, lo2, hi2 = covariance_ci(theta2, info2)
    assert np.all(np.isnan(se2)) and np.allclose(lo2, [0.0, 0.0]) and np.allclose(hi2, [1.0, 1.0])
    _, lo_b0, hi_b0 = parametric_bootstrap_ci(Y_zero, N2, w2, A2, theta2, n_boot=10)
    assert np.allclose(lo_b0, [0.0, 0.0]) and np.allclose(hi_b0, [1.0, 1.0])

    # Unscaled fractional intensities (0 < Y.sum() < 1) in parametric_bootstrap_ci
    Y_frac = np.array([0.3, 0.1])
    rng = np.random.default_rng(7)
    se_f, lo_f, hi_f = parametric_bootstrap_ci(
        Y_frac, N2, w2, A2, np.array([0.75, 0.25]), n_boot=20, rng=rng
    )
    assert np.all(np.isfinite(se_f))
    assert np.all((lo_f >= 0.0) & (lo_f <= hi_f) & (hi_f <= 1.0))


def test_intensity_to_counts_and_aggregate_class_intensities():
    Y_large = np.array([1.2e9, 4.0e8, 0.0])
    counts, scale = intensity_to_counts(Y_large)
    assert counts.dtype.kind in ("i", "u")
    assert counts[2] == 0
    assert np.isclose(counts[0] / counts[1], 3.0, rtol=0.05)

    Y_small = np.array([3e-4, 1e-4, 0.0])
    counts_s, _ = intensity_to_counts(Y_small)
    assert counts_s[0] > counts_s[1] > 0

    pep_to_isos = {
        "p1": ["P1"],
        "p2": ["P1"],  # same equivalence class as p1
        "p3": ["P1", "P2"],
        "p4": ["P2", "P2"],  # duplicate isoform in input
    }
    _, N_raw, w, _, isoforms = build_equivalence(pep_to_isos, ["P1", "P2"], EquivalenceConfig())
    # P1-only class has weight 2, P2-only class has weight 1, shared class has weight 1
    assert np.allclose(w, [3.0, 2.0])
    Y_agg = aggregate_class_intensities(
        pep_to_isos,
        {"p1": 10.0, "p2": 15.0, "p3": 7.0, "p4": 5.0},
        isoforms,
        N_raw,
    )
    assert np.isclose(Y_agg.sum(), 37.0)
    # Locate the {P1} class row
    p1_idx = isoforms.index("P1")
    p2_idx = isoforms.index("P2")
    for m, row in enumerate(N_raw):
        if row[p1_idx] > 0 and row[p2_idx] == 0:
            assert np.isclose(Y_agg[m], 25.0)
        elif row[p1_idx] == 0 and row[p2_idx] > 0:
            assert np.isclose(Y_agg[m], 5.0)
        else:
            assert np.isclose(Y_agg[m], 7.0)


# ---------------------------------------------------------------------------
# 5. Pipeline scripts
# ---------------------------------------------------------------------------

def test_build_peptide_map_splits_cross_gene_rows(tmp_path):
    bmod = _load_module("scripts/build_peptide_map.py", "build_peptide_map")
    fasta = tmp_path / "test.fa"
    # Shared tryptic peptide "MPEPTIDEK" in both GENE1 and GENE2; unique "UONEPEPTK" in GENE1
    fasta.write_text(
        ">sp|P10001|G1_HUMAN GN=GENE1\nMPEPTIDEKUONEPEPTK\n"
        ">sp|P20001|G2_HUMAN GN=GENE2\nMPEPTIDEKUTWOPEPTR\n",
        encoding="utf-8",
    )
    out_tsv = tmp_path / "peptide_map.tsv"
    bmod.build_peptide_map([str(fasta)], str(out_tsv), min_len=7, max_len=35, max_missed=0)

    with open(out_tsv, "r", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh, delimiter="\t"))

    assert all(";" not in r["gene"] for r in rows)
    shared_rows = [r for r in rows if r["peptide"] == "MPEPTIDEK"]
    assert len(shared_rows) == 2
    assert {r["gene"] for r in shared_rows} == {"GENE1", "GENE2"}
    assert all(r["is_unique"] == "0" for r in shared_rows)
    by_g = {r["gene"]: r for r in shared_rows}
    assert by_g["GENE1"]["proteoform_ids"] == "P10001"
    assert by_g["GENE2"]["proteoform_ids"] == "P20001"

    u_rows = [r for r in rows if r["peptide"] == "UONEPEPTK"]
    assert len(u_rows) == 1 and u_rows[0]["is_unique"] == "1"


def test_simulate_load_peptide_map_skips_semicolon_genes(tmp_path):
    pm = tmp_path / "peptide_map.tsv"
    with open(pm, "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh, delimiter="\t")
        w.writerow(["peptide", "gene", "proteoform_ids", "is_unique", "species"])
        w.writerow(["PEPA", "G1", "P1", "1", ""])
        w.writerow(["PEPB", "G1;G2", "P1;Q1", "0", ""])
    gmap = load_peptide_map(pm)
    assert list(gmap.keys()) == ["G1"]
    assert gmap["G1"] == {"PEPA": ["P1"]}


def test_pxd012986_scripts_split_accessions_and_aggregate_classes(tmp_path):
    iso_mod = _load_module("scripts/run_pxd012986_isoform.py", "run_pxd012986_isoform")
    fc_mod = _load_module("scripts/run_pxd012986_statefc.py", "run_pxd012986_statefc")
    diag_mod = _load_module("scripts/diagnose_pxd012986_bias.py", "diagnose_pxd012986_bias")

    pm = tmp_path / "peptide_map.tsv"
    with open(pm, "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh, delimiter="\t")
        w.writerow(["peptide", "gene", "proteoform_ids", "is_unique", "species"])
        w.writerow(["P_SHARED", "G1", "A1;A2", "0", ""])
        w.writerow(["P_UNIQ1", "G1", "A1", "1", ""])
        w.writerow(["P_UNIQ2", "G1", "A1", "1", ""])
        w.writerow(["P_CROSS", "G1;G2", "A1;B1", "0", ""])

    fc_map = fc_mod.load_peptide_map(pm)
    diag_map = diag_mod.load_peptide_map(pm)
    assert fc_map["P_SHARED"] == {"A1", "A2"}
    assert diag_map["P_SHARED"] == {"A1", "A2"}

    gene_map = iso_mod.load_gene_map(pm, {"P_SHARED", "P_UNIQ1", "P_UNIQ2", "P_CROSS"})
    assert list(gene_map.keys()) == ["G1"]
    assert "P_CROSS" not in gene_map["G1"]

    pep_to_isos = gene_map["G1"]
    isoforms = ["A1", "A2"]
    _, N_raw, _, _, isoforms_out = build_equivalence(pep_to_isos, isoforms, EquivalenceConfig())
    Y = iso_mod.aggregate_class_intensities(
        pep_to_isos, {"P_SHARED": 10.0, "P_UNIQ1": 30.0, "P_UNIQ2": 40.0}, isoforms_out, N_raw
    )
    assert np.isclose(Y.sum(), 80.0)


def test_benchmark_scripts_import_cleanly():
    # Verify sys.path and proteoform_quant imports resolve for refactored scripts
    for rel in [
        "benchmarks/run_ccrcc_dia.py",
        "benchmarks/compare_loo_quant_figshare.py",
        "benchmarks/compare_hye_multirun_fair.py",
        "scripts/run_runtime_benchmark.py",
        "scripts/run_hye_semisynthetic.py",
        "scripts/run_hye_multirun.py",
    ]:
        mod = _load_module(rel, rel.replace("/", "_").replace(".py", ""))
        assert hasattr(mod, "main")
