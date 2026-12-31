"""proteoform_quant — 蛋白异构体定量统一建模包.

基于 Multinomial/Poisson/NB 似然、等价类聚合矩阵 A、Fisher 信息不确定度
与可识别性分析，实现共享肽段到蛋白异构体的定量分配。
"""

from .equivalence import build_equivalence, aggregate_class_intensities, EquivalenceConfig
from .model import (
    phi,
    jac_phi,
    class_probs,
    em_fit,
    intensity_to_counts,
    nb_loglikelihood,
)
from .identifiability import identifiability_metrics, is_identifiable, is_practically_identifiable
from .uncertainty import covariance_ci, logit_delta_ci, log_delta_ci, beta_dirichlet_ci, bootstrap_ci, parametric_bootstrap_ci, delta_method_variance, overdispersion_factor
from .baselines import unique_only, proportional
from .simulate import (
    load_peptide_map,
    has_shared_peptides,
    count_shared_peptides,
    select_genes_with_shared,
    generate_truth,
    simulate_peptide_intensities,
)
from .evaluate import rmse, mae, coverage, summarize
from .io import load_peptide_matrix, peptide_mean_intensity, attach_peptide_map

try:
    from .torch_model import ProteoformNBTorch, ProteoformMultinomialTorch
    _HAS_TORCH = True
except ImportError:  # pragma: no cover
    ProteoformNBTorch = None
    ProteoformMultinomialTorch = None
    _HAS_TORCH = False

__all__ = [
    "build_equivalence",
    "aggregate_class_intensities",
    "EquivalenceConfig",
    "phi",
    "jac_phi",
    "class_probs",
    "em_fit",
    "intensity_to_counts",
    "nb_loglikelihood",
    "identifiability_metrics",
    "is_identifiable",
    "is_practically_identifiable",
    "covariance_ci",
    "logit_delta_ci",
    "log_delta_ci",
    "beta_dirichlet_ci",
    "bootstrap_ci",
    "parametric_bootstrap_ci",
    "delta_method_variance",
    "overdispersion_factor",
    "unique_only",
    "proportional",
    "load_peptide_map",
    "has_shared_peptides",
    "count_shared_peptides",
    "select_genes_with_shared",
    "generate_truth",
    "simulate_peptide_intensities",
    "rmse",
    "mae",
    "coverage",
    "summarize",
    "load_peptide_matrix",
    "peptide_mean_intensity",
    "attach_peptide_map",
    "ProteoformNBTorch",
    "ProteoformMultinomialTorch",
]
