# tabaudit

A leakage-audit protocol for tabular regression: measures how much a
preprocessing step fit in the wrong order — on every row instead of on
training rows only — changes a model's reported performance.

Released alongside the paper *"A Reusable Leakage-Audit Protocol for
Tabular Regression: Measuring Preprocessing-Leakage Magnitude Across Three
Housing Markets"* (Hakim & Soomro, manuscript under review).

## What this is (and isn't)

Three things, combined into one call:

1. **Matched arm construction** — build a "clean" (fit on training rows
   only) and a "leaky" (fit on every row) version of the same
   preprocessing step from one specification, so the only difference
   between them is which rows the fitted step saw.
2. **Paired cross-validation** — evaluate both arms on identical folds.
3. **Testing** — a corrected paired significance test (is there a
   difference?) and a TOST equivalence test with the same corrected
   standard error (are the two arms close enough to be practically
   interchangeable?). See [Significance test](#significance-test).

**What is not claimed as novel:** the test layer alone. TOST equivalence
testing is already available in `statsmodels` and `pingouin`; the
Nadeau-Bengio correction for correlated CV folds is a well-known ten-line
formula. What this package adds is the *combination* — specifically the
arm-construction step, which those libraries do not provide.

## Install

Requires Python 3.9 or later; depends on NumPy, pandas, SciPy and
scikit-learn.

```bash
pip install git+https://github.com/sarmadsoomro/tabaudit.git   # latest
# or, from a clone of this repository:
pip install .
pip install ".[test]"     # adds pytest and statsmodels for the test suite
```

## Quickstart

```python
import pandas as pd
from tabaudit import run_audit

df = pd.read_csv("your_data.csv")

result = run_audit(
    df, target="price", mechanism="target_encoding_knn",
    enc_cols=["neighborhood"],
)

print(result["delta"])              # mean leaky-minus-clean R^2 difference
print(result["significance"]["p"])  # is there a difference at all?
print(result["is_equivalent"])      # are the two arms practically the same?
```

Three mechanisms are built in (`tabaudit.arms.MECHANISMS`):

| Mechanism | What it measures | Extra `run_audit` kwargs |
|---|---|---|
| `target_encoding_knn` | Target-encoding a categorical column + KNN imputation, fit on every row vs. training rows only | `enc_cols` |
| `group_aggregate` | A derived group-level aggregate feature (e.g. mean of some column per category), fit on every row vs. training rows only | `group_col`, `agg_col` |
| `feature_selection` | `SelectKBest(f_regression)` choosing columns using every row vs. training rows only | `k` |

For an already-computed pair of per-fold score arrays, skip arm
construction and call `audit_leakage(cv_clean, cv_leaky, n_train, n_test)`
directly.

## Significance test

By default (`significance="corrected"`) the difference between the two
arms is tested with the corrected resampled t-test of Nadeau & Bengio
(2003), with k - 1 degrees of freedom (Bouckaert & Frank 2004). The
k folds of cross-validation share most of their training rows, so their
scores are correlated; the plain paired t-test treats them as independent,
underestimates the variance of the mean difference and gives p-values
that are too small. The correction multiplies the variance by
(1/k + n_test/n_train) instead of 1/k.

The TOST equivalence test (Schuirmann 1987; Lakens 2017) uses the same
corrected standard error, so both answers rest on one variance estimate.
The plain paired t-test (`scipy.stats.ttest_rel`) remains available with
`significance="uncorrected"`, for comparison with earlier results only.
Cohen's d_z is always computed from the plain paired t statistic.

`run_audit` passes the training and test sizes of the first fold to the
correction; with `KFold` the fold sizes differ by at most one row.

## Non-housing demonstration

```bash
python3 examples/bike_sharing.py
```

Runs all three mechanisms against OpenML's `Bike_Sharing_Demand` (needs
network access on first run). Chosen because it has genuine
high-cardinality categoricals and a real grouping column, so it exercises
arm construction, not just the testing layer.

The loader reads the dataset with `fetch_openml(..., parser="liac-arff")`,
the ARFF parser bundled with scikit-learn, because the default pandas-based
parser fails on this dataset with pandas 3.1.1 and scikit-learn 1.9.1
(`TypeError: expected string or bytes-like object, got 'bool'`). With this
loader the example was run on Python 3.11.9 with scikit-learn 1.9.1, once
with pandas 3.1.1 and once with pandas 3.0.6 (NumPy 2.4.6, SciPy 1.17.1), and
printed the same results both times. Other versions were not tried.

## Design notes

- Clean and leaky arms are built by the *same* function with different
  fit indices, never by two separate implementations — an asymmetric
  implementation would invalidate the whole comparison.
- No field returned by `audit_leakage`/`equivalence_test_tost` is
  pre-rounded. Round at your own display layer.
- Only Gradient Boosting and Random Forest are supported out of the box
  (`estimator_factory` accepts any `scikit-learn`-compatible regressor
  factory). Neural-network models are excluded because they are not
  bit-reproducible run-to-run.

## Scope and limits

- **Regression only.** Scores are R^2; classification metrics are not
  supported.
- **Three built-in mechanisms** (above). Other leakage mechanisms can be
  supplied as a callable `mechanism` (see `tabaudit.arms.build_arms`).
- **Random k-fold CV only.** Grouped, stratified or time-ordered splits
  are not provided; for temporal data a random split itself leaks, and
  this package does not measure that.
- **The equivalence bound is the user's choice** (`equiv_bound`, default
  0.01 R^2). An equivalence verdict means "within this bound", not "no
  effect"; report the bound with the result and use `bounds_sweep` to
  show how the verdict depends on it.
- With 10 folds the tests have low power: a non-significant difference is
  not evidence of no leakage; use the TOST result for that question.

## References

- Bouckaert, R. R., & Frank, E. (2004). Evaluating the replicability of
  significance tests for comparing learning algorithms. *PAKDD 2004*,
  LNCS 3056, 3–12.
- Lakens, D. (2017). Equivalence tests: A practical primer for t tests,
  correlations, and meta-analyses. *Social Psychological and Personality
  Science*, 8(4), 355–362.
- Micci-Barreca, D. (2001). A preprocessing scheme for high-cardinality
  categorical attributes in classification and prediction problems.
  *ACM SIGKDD Explorations*, 3(1), 27–32.
- Nadeau, C., & Bengio, Y. (2003). Inference for the generalization
  error. *Machine Learning*, 52(3), 239–281.
- Schuirmann, D. J. (1987). A comparison of the two one-sided tests
  procedure and the power approach for assessing the equivalence of
  average bioavailability. *Journal of Pharmacokinetics and
  Biopharmaceutics*, 15(6), 657–680.

## Citation

If you use tabaudit, please cite the software (concept DOI
[10.5281/zenodo.22171712](https://doi.org/10.5281/zenodo.22171712), which
always resolves to the latest version) and the accompanying paper. See
`CITATION.cff`.

## Development

```bash
pip install -e ".[test]"
pytest tests/ -v
```

## License

MIT — see `LICENSE`.
