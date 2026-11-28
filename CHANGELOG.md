# Changelog

## 0.2.0 — 2026-11-29

### Changed

- **The default significance test is now the corrected resampled t-test.**
  `audit_leakage` and `run_audit` take a new `significance` argument whose
  default, `"corrected"`, runs the Nadeau & Bengio (2003) corrected paired
  t-test with k - 1 degrees of freedom (Bouckaert & Frank 2004). Folds of
  k-fold cross-validation share most of their training rows, so the plain
  paired t-test underestimates the variance of the mean difference and
  gives p-values that are too small. The plain paired t-test
  (`scipy.stats.ttest_rel`) is still available with
  `significance="uncorrected"`, for comparison with earlier results.
  **Results from 0.1.0 change:** with the default settings, p-values are
  now larger. Pass `significance="uncorrected"` to get the 0.1.0 numbers.
- The `significance` entry of the result gains a `test` field naming the
  test that was run.
- `d_z` (always from the plain paired t statistic) and the TOST
  equivalence output are unchanged.

### Fixed

- The package metadata now includes the repository URL (`[project.urls]`
  was commented out in 0.1.0).
- `load_bike_sharing` reads the OpenML data with scikit-learn's bundled
  `liac-arff` parser. The default parser fails on this dataset with pandas
  3.1.1 and scikit-learn 1.9.1. The package's dependency requirements are
  unchanged.
- The licence is declared with an SPDX expression (building the package now
  needs `setuptools>=77`).
- The `audit._demo()` self-check compares the default test with
  `nadeau_bengio_ttest` and the uncorrected option with
  `scipy.stats.ttest_rel`.

### Documentation

- NumPy-style docstrings throughout, with the published source of each
  statistical method.
- README: installation, quick start, the default significance test and
  why, and the scope of the package.

## 0.1.0 — 2026-08-29

Initial release.

- `tabaudit.arms`: matched clean/leaky arm construction for three
  mechanisms — `target_encoding_knn`, `group_aggregate`, `feature_selection`.
- `tabaudit.evaluate`: paired k-fold CV evaluation, GB/RF only.
- `tabaudit.stats`: Nadeau-Bengio corrected paired t-test and TOST
  equivalence test. No internal rounding; zero-variance-diff edge case
  guarded.
- `tabaudit.audit`: `audit_leakage` for pre-computed CV scores;
  `run_audit` for end-to-end audit from raw dataframe.
- `tabaudit.datasets`: `load_bike_sharing` (OpenML demonstration) and
  `make_synthetic_leakage_frame` (offline test fixture).
- Test suite: 37 tests covering arm construction, stats verification
  against `statsmodels`, and end-to-end smoke tests.
- `examples/bike_sharing.py`: non-housing worked demonstration.
- Packaging: MIT license, `pyproject.toml`, `CITATION.cff`.
