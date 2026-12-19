# Pi-ProQuant

**Identifiable and calibrated isoform quantification from shared peptides in bottom-up proteomics.**

Pi-ProQuant allocates shared-peptide signal across protein isoforms by maximum
likelihood within peptide equivalence classes. Before estimation, it diagnoses
**structural identifiability** (rank condition on the restricted Jacobian of the
observation map) and **practical identifiability** (Fisher-information
spectrum), and rejects genes whose isoform proportions cannot be recovered from
the observed peptides in principle. For estimable genes it reports isoform
proportions with **calibrated confidence intervals** (Fisher information with
Pearson-overdispersion and small-sample t corrections).

- Pure Python (numpy/scipy); no compiled dependencies.
- Quantifies a whole label-free proteome (7,950 genes) in ~43 s with 0.37 GB
  peak memory on one CPU core.
- Accepts standard peptide matrices (generic TSV, MaxQuant, FragPipe,
  DIAumpire) via `proteoform_quant.io` and `scripts/convert_peptide_matrix.py`.

The Python package is named `proteoform_quant`; **Pi-ProQuant** is the name of
the tool and the method described in the accompanying manuscript.

## Installation

```bash
git clone https://github.com/ShizheShang/Pi-ProQuant.git
cd Pi-ProQuant
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
```

Requirements: Python ≥ 3.9, numpy, scipy, pandas.
`torch` is optional and only needed for the independent PyTorch
cross-implementation check (`scripts/run_hye_pytorch.py`).

## Quickstart

Run all commands from the repository root.

**1. Self-contained correctness test** (no external data; verifies the EM
implementation against an independent reference implementation, agreement
< 1e-6):

```bash
python tests/test_against_reference.py
```

**2. Build a peptide → isoform map** from a UniProt FASTA
(canonical + isoform; see [docs/DATA.md](docs/DATA.md)):

```bash
python scripts/build_peptide_map.py uniprot_human_canonical_isoform.fasta
# writes matrices/peptide_map.tsv
```

**3. Run the pure-simulation benchmark** (200 genes, four truth scenarios;
needs the peptide map from step 2):

```bash
python scripts/run_isoform_quant_v2.py
# writes results_v2/{proteoform_abundance,proteoform_uncertainty,
#                    proteoform_identifiability,method_comparison}.tsv
```

**4. Quantify your own data**: convert your peptide matrix with
`scripts/convert_peptide_matrix.py`, build the peptide map for your search
database (step 2), then use the `proteoform_quant` API:

```python
from proteoform_quant import (
    build_equivalence, EquivalenceConfig, em_fit,
    identifiability_metrics, covariance_ci,
)
```

Per gene, Pi-ProQuant reports: identifiability verdict (structural / practical),
isoform proportions θ̂ on the simplex, standard errors, and 95% confidence
intervals. Genes flagged *unidentifiable* are rejected at the isoform level
but still report protein-level totals.

## Repository layout

```
pi-proquant/
├── proteoform_quant/      # core Python package (the Pi-ProQuant engine)
│   ├── equivalence.py     #   peptide equivalence classes, aggregation matrix A
│   ├── model.py           #   observation map, EM allocation, NB log-likelihood
│   ├── identifiability.py #   restricted Jacobian / Fisher spectrum diagnostics
│   ├── uncertainty.py     #   calibrated intervals (6 constructions), delta method
│   ├── baselines.py       #   unique-only and proportional baselines
│   ├── simulate.py        #   ground-truth generation, intensity simulation
│   ├── evaluate.py        #   MAE/RMSE/coverage metrics
│   ├── io.py              #   peptide-matrix readers (generic/MaxQuant/...)
│   └── torch_model.py     #   independent PyTorch cross-check (optional)
├── scripts/               # experiment and utility pipelines
├── benchmarks/            # matched-input comparisons vs IsoBayes / SEPepQuant
├── tests/                 # self-contained correctness tests
└── docs/
    ├── DATA.md            # where to get every dataset used in the paper
    └── REPRODUCE.md       # paper table/figure → script mapping
```

## Reproducing the manuscript results

Every number in the paper is produced by a script in this repository with
matched inputs for every pairwise method comparison. See
[docs/REPRODUCE.md](docs/REPRODUCE.md) for the full mapping (Tables 1–5,
Figures 1–6) and [docs/DATA.md](docs/DATA.md) for dataset accession
instructions (PRIDE PXD002952 / PXD012986, IsoBayes figshare archive,
SEPepQuant HCC testing data, UniProt FASTA).

## License

MIT — see [LICENSE](LICENSE).

## Citation

If you use Pi-ProQuant in your work, please cite:

> Shang S. et al. Pi-ProQuant: identifiable and calibrated isoform
> quantification from shared peptides in bottom-up proteomics.
> *Bioinformatics* (submitted), 2026.
