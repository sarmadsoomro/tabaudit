"""End-to-end and standalone leakage-audit entry points.

``audit_leakage`` is the statistical layer alone, for a caller who already
has two paired per-fold score arrays. ``run_audit`` wires arm construction
(``tabaudit.arms``), paired CV evaluation (``tabaudit.evaluate``), and this
statistical layer together into one call. Reads and writes nothing.
"""

import numpy as np
from scipy import stats as scipy_stats

from . import evaluate as _evaluate
from .stats import (equivalence_test_tost, nadeau_bengio_ttest,
                    tost_sensitivity_sweep)


def audit_leakage(cv_scores_clean, cv_scores_leaky, n_train, n_test,
                   equiv_bound=0.01, bounds_sweep=(0.005, 0.01, 0.015),
                   significance="corrected"):
    """Measure and test the leakage effect between two paired per-fold score arrays.

    The arrays come from a leakage-free and a leaky variant of the same
    pipeline, evaluated on identical CV folds.

    Parameters
    ----------
    cv_scores_clean : array_like
        Per-fold scores (e.g. R^2) of the leakage-free arm.
    cv_scores_leaky : array_like
        Per-fold scores of the leaky arm, same folds and order.
    n_train, n_test : int
        Per-fold training and test set sizes for the Nadeau & Bengio (2003)
        correction.
    equiv_bound : float, optional
        Bound for the primary TOST equivalence test (default 0.01).
    bounds_sweep : tuple of float, optional
        Further bounds for a TOST sensitivity sweep.
    significance : {"corrected", "uncorrected"}, optional
        ``"corrected"`` (default) runs the corrected resampled paired t-test
        (Nadeau & Bengio 2003), which accounts for training rows shared
        between CV folds. ``"uncorrected"`` runs the plain paired t-test
        (``scipy.stats.ttest_rel``), which treats folds as independent and
        is anti-conservative; use it only for comparison.

    Returns
    -------
    dict
        ``delta``: mean paired difference (leaky - clean).
        ``significance``: ``t``, two-sided ``p`` and ``test`` (name of the
        test run): is there a difference?
        ``equivalence``: ``equivalence_test_tost`` result (TOST with the
        corrected SE; Schuirmann 1987, Lakens 2017): are the two arms close
        enough to be interchangeable? With the default corrected test both
        answers use the same SE.
        ``sweep``: TOST results at each bound in ``bounds_sweep``.
        ``d_z``: Cohen's d_z = t / sqrt(n), always from the plain paired t
        statistic.
        ``is_equivalent``: bool, the primary TOST verdict.
        All numbers are full precision.

    Raises
    ------
    ValueError
        If ``significance`` is not recognised or the arrays differ in shape.
    """
    if significance not in ("corrected", "uncorrected"):
        raise ValueError(
            "significance must be 'corrected' or 'uncorrected', got "
            f"{significance!r}")
    clean = np.asarray(cv_scores_clean, dtype=float)
    leaky = np.asarray(cv_scores_leaky, dtype=float)
    if clean.shape != leaky.shape:
        raise ValueError(
            "cv_scores_clean and cv_scores_leaky must be the same length "
            f"(same folds, paired) — got shapes {clean.shape} and {leaky.shape}")

    diffs = leaky - clean
    delta = float(np.mean(diffs))
    n = len(diffs)

    plain_t, plain_p = scipy_stats.ttest_rel(leaky, clean)
    d_z = float(plain_t) / np.sqrt(n)
    if significance == "corrected":
        t_stat, p_val = nadeau_bengio_ttest(leaky, clean, n_train, n_test)
        test_name = "nadeau_bengio_paired_t"
    else:
        t_stat, p_val = plain_t, plain_p
        test_name = "paired_t_uncorrected"

    equivalence = equivalence_test_tost(
        diffs, delta, equiv_bound=equiv_bound, n_train=n_train, n_test=n_test)
    sweep = tost_sensitivity_sweep(
        diffs, delta, bounds=bounds_sweep, n_train=n_train, n_test=n_test)

    return {
        "delta": delta,
        "significance": {"t": float(t_stat), "p": float(p_val),
                         "test": test_name},
        "d_z": float(d_z),
        "equivalence": equivalence,
        "sweep": sweep,
        "is_equivalent": bool(equivalence["is_equivalent"]),
    }


def run_audit(df, target, mechanism, n_splits=10, seed=42,
              equiv_bound=0.01, estimator_factory=None,
              significance="corrected", **arm_kwargs):
    """Run a complete leakage audit: build the matched arms, evaluate both under paired CV, test the result.

    Parameters
    ----------
    df : pandas.DataFrame
        Source data, including ``target``.
    target : str
        Name of the target column.
    mechanism : str or callable
        One of ``tabaudit.arms.MECHANISMS`` or a custom builder factory
        (see ``tabaudit.arms.build_arms``).
    n_splits : int, optional
        Number of CV folds (default 10).
    seed : int, optional
        KFold shuffle seed; fold assignment and each fold's fit are
        reproducible from it.
    equiv_bound : float, optional
        TOST equivalence bound (default 0.01).
    estimator_factory : callable, optional
        ``seed -> unfitted scikit-learn regressor`` (default: Gradient
        Boosting, see ``tabaudit.evaluate``).
    significance : {"corrected", "uncorrected"}, optional
        See ``audit_leakage``.
    **arm_kwargs
        Forwarded to ``tabaudit.arms.build_arms``: ``enc_cols``, or
        ``group_col`` and ``agg_col``, or ``k``, depending on the mechanism.

    Returns
    -------
    dict
        The ``audit_leakage`` result plus ``mechanism``, ``n_rows``,
        ``cv_clean`` and ``cv_leaky`` (the per-fold scores). The corrected
        tests use the sizes of the first fold.
    """
    cv_clean, cv_leaky = _evaluate.paired_cv_scores_matched(
        df, target, mechanism, n_splits=n_splits, seed=seed,
        estimator_factory=estimator_factory, **arm_kwargs)

    n_rows = len(df)
    kf_sizes = _fold_sizes(n_rows, n_splits, seed)
    result = audit_leakage(
        cv_clean, cv_leaky, n_train=kf_sizes[0], n_test=kf_sizes[1],
        equiv_bound=equiv_bound, significance=significance)
    result["mechanism"] = mechanism
    result["n_rows"] = n_rows
    result["cv_clean"] = cv_clean
    result["cv_leaky"] = cv_leaky
    return result


def _fold_sizes(n_rows, n_splits, seed):
    """(n_train, n_test) for one representative fold of a KFold(n_splits)
    split over ``n_rows`` rows — used for the Nadeau-Bengio correction.
    Fold sizes depend only on ``n_rows``/``n_splits`` (shuffling changes
    which rows land in a fold, not how many)."""
    from sklearn.model_selection import KFold
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    tri, vai = next(kf.split(np.arange(n_rows)))
    return len(tri), len(vai)


def _demo():
    """Self-check: the wrapper's significance tests reproduce their standalone
    counterparts exactly, the TOST behaves as expected, and ``run_audit``
    runs end to end on a synthetic frame."""
    import pandas as pd

    rng = np.random.default_rng(0)
    clean = np.array([0.84, 0.85, 0.83, 0.86, 0.84, 0.85, 0.83, 0.84, 0.86, 0.85])
    leaky_small = clean + rng.normal(0, 0.001, size=10)
    leaky_large = clean + rng.normal(0.05, 0.01, size=10)

    result_small = audit_leakage(clean, leaky_small, n_train=1000, n_test=100)
    result_large = audit_leakage(clean, leaky_large, n_train=1000, n_test=100)

    ref_t, ref_p = nadeau_bengio_ttest(leaky_small, clean, n_train=1000, n_test=100)
    assert abs(result_small["significance"]["t"] - ref_t) < 1e-9
    assert abs(result_small["significance"]["p"] - ref_p) < 1e-9
    plain = audit_leakage(clean, leaky_small, n_train=1000, n_test=100,
                          significance="uncorrected")
    ref_t, ref_p = scipy_stats.ttest_rel(leaky_small, clean)
    assert abs(plain["significance"]["t"] - float(ref_t)) < 1e-9
    assert abs(plain["significance"]["p"] - float(ref_p)) < 1e-9
    assert result_small["is_equivalent"], "small, near-zero-mean diffs should confirm TOST equivalence"
    assert not result_large["is_equivalent"], "large, clearly-nonzero diffs should NOT confirm TOST equivalence"

    n = 500
    group = rng.integers(0, 10, size=n)
    df = pd.DataFrame({
        "cat": [f"g{g}" for g in group],
        "num": rng.normal(size=n),
        "price": 50 + 10 * group + rng.normal(scale=1.0, size=n),
    })
    out = run_audit(df, "price", "target_encoding_knn", enc_cols=["cat"], n_splits=5)
    assert out["mechanism"] == "target_encoding_knn"
    assert out["n_rows"] == n
    assert "delta" in out and "equivalence" in out

    print("demo: audit_leakage matches nadeau_bengio_ttest (default) and scipy.stats.ttest_rel "
          "(uncorrected) exactly; TOST behaves as expected. OK.")
    print("demo: run_audit end-to-end on a synthetic frame produced a well-formed result. OK.")


if __name__ == "__main__":
    _demo()
