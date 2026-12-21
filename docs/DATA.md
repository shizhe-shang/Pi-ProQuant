# Datasets

Pi-ProQuant itself ships no large raw data. All datasets used in the manuscript
are public; this document lists where to obtain each one and which scripts
consume it.

## Reference databases

| Resource | Source | Used by |
|---|---|---|
| UniProt human canonical + isoform FASTA | https://www.uniprot.org/proteomes/UP000005640 (download "canonical & isoform") | `scripts/build_peptide_map.py` → `matrices/peptide_map.tsv` |
| WTC-11 protein isoform search database | IsoBayes figshare archive (below) | multi-protease benchmarks |

## Benchmark datasets

| Dataset | Accession / location | Content | Used by |
|---|---|---|---|
| HYE hybrid-proteome benchmark | PRIDE **PXD002952** (DIAumpire `DIAumpire_5600_32_PeptideSummary.tsv`) | Six-replicate mean MS1 intensities; basis of the semi-synthetic ground-truth benchmark | `scripts/run_hye_semisynthetic.py`, `run_hye_multirun.py`, `run_hye_differential.py`, `run_hye_no_unique.py`, `run_hye_pytorch.py` |
| C2C12 spike-in DDA | PRIDE **PXD012986** | Five-state protein-level control | `scripts/run_pxd012986_isoform.py`, `run_pxd012986_statefc.py`, `scripts/diagnose_pxd012986_bias.py` |
| Jurkat chymotrypsin subset | IsoBayes R package `extdata` (Bioconductor ≥ 1.8.0) | Peptide identifications and intensities for a 91-gene benchmark subset | `benchmarks/compare_jurkat.py`, `prepare_isobayes_*.py` |
| Jurkat (6 proteases) / WTC-11 (4 proteases) | figshare **DOI 10.6084/m9.figshare.24433576** | Full multi-protease data, 2,573 / 5,014 genes | `benchmarks/prepare_figshare_full.py`, `compare_figshare*.py`, `compare_loo_*.py`, `run_pepquant_*` |
| HCC label-free / HCC TMT | SEPepQuant GitHub repository (`bzhanglab/SEPepQuant`, `testing data/`) | 677 / 1,529 included genes | `benchmarks/compare_hcc.py`, `compare_tmt.py`, `run_pepquant_hcc.py`, `run_pepquant_tmt.py` |

## Expected local layout

Scripts resolve inputs relative to the repository root (paths are kept
identical to the analysis environment):

```
pi-proquant/
├── data_full/PXD002952/DIAumpire_5600_32_PeptideSummary.tsv
├── matrices/peptide_map.tsv          # produced by build_peptide_map.py
└── downloads/                        # optional staging area for raw archives
```

These directories are git-ignored (see `.gitignore`).

## Competing methods (for benchmark scripts only)

- **IsoBayes** — Bioconductor R package (v1.8.0 / 1.10.1);
  https://bioconductor.org/packages/IsoBayes
- **SEPepQuant** — https://github.com/bzhanglab/SEPepQuant

The `benchmarks/` scripts assume tool-specific intermediate outputs; each
script documents its expected inputs in its module docstring.

## Additional bottom-up benchmarks

| Dataset | Use | Availability |
| --- | --- | --- |
| CPTAC clear-cell renal cell carcinoma DIA, PDC000200 | Four DIA-NN samples distributed by SEPepQuant. Compare sample-level gene summaries and measure isoform identifiability. | [Study](https://pdc.cancer.gov/pdc/study/PDC000200) · [DIA-NN example and published outputs](https://github.com/bzhanglab/SEPepQuant#example-3-4-dia-samples-from-the-cptac_ccrcc-dataset) |
| iPSC-to-cardiomyocyte TMT, PXD013426 | SEPepQuant paper time course and TPM1 isoform regulation. | [Original study](https://pmc.ncbi.nlm.nih.gov/articles/PMC6961840/) · [Archive](https://www.ebi.ac.uk/pride/archive/projects/PXD013426) |
| WTC-11 multi-protease DDA, PXD064794 | IsoBayes paper dataset for holding out a protease. | [Raw files](https://www.ebi.ac.uk/pride/archive/projects/PXD064794) · [Processed archive](https://doi.org/10.6084/m9.figshare.24433576) |
| HIquant standards, PXD008557 | Known-ratio protein mixtures for direct stoichiometry error once peptide mappings are aligned. | [Original study](https://pmc.ncbi.nlm.nih.gov/articles/PMC6317479/) |
| UPS1 in E. coli, PXD026600 | Eight concentrations for measuring protein-level fold-change error and missingness. | [Benchmark study](https://pmc.ncbi.nlm.nih.gov/articles/PMC8841991/) |
| UPS1 in yeast, PXD001819 | Independent label-free protein-level dilution control. | [Benchmark study](https://pmc.ncbi.nlm.nih.gov/articles/PMC4706616/) |

Use known mixtures for accuracy, multi-protease holdouts for independent peptide evidence,
and real tissue cohorts for coverage and cross-method agreement.
