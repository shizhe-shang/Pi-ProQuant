# Reproducing the manuscript results

Manuscript: *Pi-ProQuant: identifiable and calibrated isoform quantification
from shared peptides in bottom-up proteomics* (Bioinformatics, submitted).

All scripts run from the repository root. Dataset preparation is described in
[DATA.md](DATA.md); every pairwise method comparison uses matched (in most
cases byte-identical) inputs.

## Main-text tables

| Table | Content | Script(s) |
|---|---|---|
| Table 1 | Empirical coverage of six interval constructions (HYE + v2) | `scripts/run_hye_semisynthetic.py`, `scripts/run_isoform_quant_v2.py` |
| Table 2 | HYE single-sample benchmark (Pi-ProQuant / IsoBayes / SEPepQuant) | `benchmarks/prepare_isobayes_hye.py`, `compare_with_isobayes.py`, `compare_with_sepepquant.py` |
| Table 3 | HYE multi-run peptide benchmark with posterior error probabilities | `benchmarks/prepare_isobayes_hye_multirun.py`, `compare_hye_multirun_fair.py` |
| Table 4 | Leave-one-protease-out quasi-truth validation (10 combinations) | `benchmarks/compare_loo_figshare.py`, `compare_loo_quant_figshare.py` |
| Table 5 | Cross-method concordance on five real datasets + runtimes | `benchmarks/compare_jurkat.py`, `compare_hcc.py`, `compare_figshare.py`, `compare_figshare_sepepquant.py`, `compare_tmt.py` |

## Main-text figures

| Figure | Content | Script(s) |
|---|---|---|
| Fig. 1 | Workflow (schematic) | — (illustration) |
| Fig. 2 | Identifiability diagnostics (HYE + no-unique control) | `scripts/run_hye_semisynthetic.py`, `scripts/run_hye_no_unique.py` |
| Fig. 3 | Semi-synthetic accuracy + fairness-controlled comparison | `scripts/visualize_hye_results.py`, `benchmarks/compare_hye_multirun_fair.py` |
| Fig. 4 | LOO validation panels (AUC / agreement / MAE / coverage) | `benchmarks/make_loo_figure.py` |
| Fig. 5 | Cross-method concordance across datasets | `benchmarks/compare_*.py` outputs |
| Fig. 6 | Differential analysis + runtime scaling | `scripts/run_hye_differential.py`, `scripts/run_runtime_benchmark.py` |

## Supporting experiments

| Item | Script(s) |
|---|---|
| Robustness sweep (scale s, Dirichlet α, MNAR, T, depth; 20 seeds) | `scripts/run_v2_sweep.py` |
| Independent PyTorch cross-implementation check (< 1e-6) | `scripts/run_hye_pytorch.py` |
| Reference-implementation agreement test | `tests/test_against_reference.py` |
| PXD012986 protein-level input control | `scripts/run_pxd012986_statefc.py`, `scripts/diagnose_pxd012986_bias.py` |
| 95% CI concordance analysis | `benchmarks/pepquant_95ci.py` |

## Notes

- Simulation seeds are fixed inside the scripts (e.g., 42, 20260812) and are
  printed to stdout at run time.
- Runtimes reported in the paper were measured on a single CPU core; absolute
  values vary by machine, relative ordering does not.
- Two upstream IsoBayes issues (a parallel-MCMC runtime bug and an O(n²)
  performance bug in `aggregate_sim_pep`) were found and patched during this
  work; patches were submitted upstream.

## CPTAC ccRCC DIA comparison

Use the four-sample DIA-NN example distributed by SEPepQuant. The command emits
gene-level agreement with the published SEPepQuant output, per-sample
identifiability calls, and fractions for structurally identifiable genes.

```bash
git clone https://github.com/bzhanglab/SEPepQuant.git downloads/SEPepQuant_repo
PYTHONPATH=. python benchmarks/run_ccrcc_dia.py downloads/SEPepQuant_repo results/ccrcc_dia
```

## Additional bottom-up results

See the [experiment summary](../benchmarks/summaries/bottomup_20261221/README.md).
For the UPS1 dose benchmark, install openpyxl and obtain the published wrProteo input:

```bash
git clone https://github.com/cran/wrProteo.git downloads/bottomup_public/wrProteo
git -C downloads/bottomup_public/wrProteo checkout d4e896a3cf219773894d3e6fc602aa1a01b8e096
python benchmarks/run_ups1_control.py downloads/bottomup_public/wrProteo results/ups1_control.tsv
```

Run `scripts/run_hye_differential.py` in each prepared HYE reference workspace,
then pass the resulting tables to `benchmarks/summarize_hye_differential.py`.
The summarizer takes an output path followed by inputs in `label=path` format.
