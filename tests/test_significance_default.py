"""The default significance test is the Nadeau-Bengio corrected paired t;
the plain paired t is available only by explicit choice."""

import numpy as np
import pytest
from scipy import stats as scipy_stats

from tabaudit import audit_leakage
from tabaudit.stats import nadeau_bengio_ttest


@pytest.fixture
def paired_scores():
    rng = np.random.default_rng(1)
    clean = rng.normal(0.85, 0.01, size=10)
    return clean, clean + 0.004 + rng.normal(0, 0.003, size=10)


def test_default_is_the_corrected_test(paired_scores):
    clean, leaky = paired_scores
    result = audit_leakage(clean, leaky, n_train=900, n_test=100)
    t_ref, p_ref = nadeau_bengio_ttest(leaky, clean, n_train=900, n_test=100)
    assert result["significance"]["test"] == "nadeau_bengio_paired_t"
    assert result["significance"]["t"] == pytest.approx(t_ref, abs=1e-12)
    assert result["significance"]["p"] == pytest.approx(p_ref, abs=1e-12)


def test_corrected_p_is_more_conservative_than_plain(paired_scores):
    clean, leaky = paired_scores
    corrected = audit_leakage(clean, leaky, n_train=900, n_test=100)
    plain = audit_leakage(clean, leaky, n_train=900, n_test=100,
                          significance="uncorrected")
    assert plain["significance"]["test"] == "paired_t_uncorrected"
    assert plain["significance"]["p"] == pytest.approx(
        scipy_stats.ttest_rel(leaky, clean).pvalue, abs=1e-12)
    assert corrected["significance"]["p"] > plain["significance"]["p"]
    # effect size and TOST do not depend on the significance choice
    assert corrected["d_z"] == pytest.approx(plain["d_z"], abs=1e-12)
    assert corrected["equivalence"] == plain["equivalence"]


def test_unknown_significance_choice_is_rejected(paired_scores):
    clean, leaky = paired_scores
    with pytest.raises(ValueError):
        audit_leakage(clean, leaky, n_train=900, n_test=100, significance="welch")
