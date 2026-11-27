"""Regression tests against the accompanying paper's published three-dataset results.

Two independent checks:

1. ``audit_leakage``'s uncorrected significance and d_z output reproduces
   the published GB and RF p-values and effect sizes.
2. ``tabaudit.stats``'s functions match the paper's own statistics module
   on the same inputs.

Both are skipped when the paper's analysis archive (directory ``code/``
next to this repository) is not present, so the suite runs from a
standalone checkout.
"""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

from tabaudit.audit import audit_leakage

PAPER_CODE_DIR = Path(__file__).resolve().parents[2] / "code"

# Expected uncorrected p-values and effect sizes for the GB and RF cells of
# the paper's published three-dataset results (Melbourne, Ames, King County).
# They are recomputed with scipy.stats.ttest_rel from the unrounded per-fold
# scores (cv_{gb,rf}_folds and cv_{gb,rf}_lk_folds in checkpoint_results.csv);
# rounding the fold scores to 4 decimals first gives different p-values.
PUBLISHED_THREE_DATASET_RESULTS = {
    ("Melbourne", "GB"): {"p": 0.032, "dz": 0.8022},
    ("Melbourne", "RF"): {"p": 0.037, "dz": None},
    ("Ames", "GB"): {"p": 0.732, "dz": -0.1119},
    ("Ames", "RF"): {"p": 0.024, "dz": None},
    ("King County", "GB"): {"p": 0.111, "dz": 0.5591},
    ("King County", "RF"): {"p": 0.316, "dz": None},
}


def _load_original_statistics_module():
    """Import the paper's ``statistics.py`` under an alias (never as
    the bare name ``statistics``, which would shadow the stdlib module)."""
    path = PAPER_CODE_DIR / "statistics.py"
    if not path.exists():
        return None
    spec = importlib.util.spec_from_file_location("_paper_original_statistics", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("dataset,model", [
    ("Melbourne", "gb"), ("Melbourne", "rf"),
    ("Ames", "gb"), ("Ames", "rf"),
    ("King County", "gb"), ("King County", "rf"),
])
def test_audit_leakage_reproduces_published_significance(paper_checkpoint, dataset, model):
    """Reproduce the published p-value and Cohen's d_z for all six GB/RF cells."""
    folds = paper_checkpoint[dataset][model]
    result = audit_leakage(folds["clean"], folds["leaky"], n_train=1, n_test=1,
                           significance="uncorrected")
    # The published values come from the plain paired t-test, so they are
    # reproduced with significance="uncorrected".
    expected = PUBLISHED_THREE_DATASET_RESULTS[(dataset, model.upper())]
    assert round(result["significance"]["p"], 3) == expected["p"]
    if expected["dz"] is not None:
        assert abs(result["d_z"] - expected["dz"]) < 1e-3


def test_ported_stats_module_matches_original_on_paper_data(paper_checkpoint):
    """Run the paper's statistics module and tabaudit's versions on identical inputs."""
    original = _load_original_statistics_module()
    if original is None:
        pytest.skip("paper analysis archive (statistics.py) not found")

    from tabaudit.stats import equivalence_test_tost as ported_tost
    from tabaudit.stats import nadeau_bengio_ttest as ported_nb

    folds = paper_checkpoint["King County"]["gb"]
    clean, leaky = folds["clean"], folds["leaky"]

    orig_t, orig_p = original.nadeau_bengio_ttest(leaky, clean, n_train=19061, n_test=2118)
    port_t, port_p = ported_nb(leaky, clean, n_train=19061, n_test=2118)
    # Original rounds internally to 4dp; the port does not — compare at
    # the original's own precision.
    assert abs(orig_t - port_t) < 5e-5
    assert abs(orig_p - port_p) < 5e-5

    diffs = leaky - clean
    delta = float(np.mean(diffs))
    orig_result = original.equivalence_test_tost(diffs, delta, n_train=19061, n_test=2118)
    port_result = ported_tost(diffs, delta, n_train=19061, n_test=2118)
    for key in ("delta", "se", "p_lower", "p_upper", "p_tost"):
        assert abs(orig_result[key] - port_result[key]) < 5e-5, key
    assert orig_result["is_equivalent"] == port_result["is_equivalent"]


def test_audit_leakage_matches_original_leakage_audit_module():
    """``audit_leakage`` matches the paper's own implementation on the same inputs."""
    path = PAPER_CODE_DIR / "leakage_audit.py"
    if not path.exists():
        pytest.skip("paper analysis archive (leakage_audit.py) not found")
    spec = importlib.util.spec_from_file_location("_paper_original_leakage_audit", path)
    original = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = original
    # The original module imports `code.statistics` — evict any cached
    # stdlib `code` module so Python resolves against the paper's path.
    saved_stdlib_code = sys.modules.pop("code", None)
    try:
        spec.loader.exec_module(original)
    finally:
        if saved_stdlib_code is not None:
            sys.modules["code"] = saved_stdlib_code
        else:
            sys.modules.pop("code", None)

    rng = np.random.default_rng(0)
    clean = np.array([0.84, 0.85, 0.83, 0.86, 0.84, 0.85, 0.83, 0.84, 0.86, 0.85])
    leaky = clean + rng.normal(0, 0.003, size=10)

    orig = original.audit_leakage(clean, leaky, n_train=900, n_test=100)
    port = audit_leakage(clean, leaky, n_train=900, n_test=100,
                         significance="uncorrected")

    assert abs(orig["delta"] - port["delta"]) < 1e-9
    assert abs(orig["significance"]["p"] - port["significance"]["p"]) < 1e-9
    assert abs(orig["d_z"] - port["d_z"]) < 1e-9
    assert orig["is_equivalent"] == port["is_equivalent"]
