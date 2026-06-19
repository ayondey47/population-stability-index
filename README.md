# Population Stability Index

[![tests](https://github.com/ayondey47/population-stability-index/actions/workflows/tests.yml/badge.svg)](https://github.com/ayondey47/population-stability-index/actions/workflows/tests.yml)

**PSI** and **CSI** — the standard checks for whether a model's score
distribution (PSI) or an input feature (CSI) has **drifted** between a baseline
and a current population. The first thing a model-risk or fraud team runs in
monitoring. Pure stdlib — no pandas.

```
PSI = Σ_i (actual%_i − expected%_i) · ln(actual%_i / expected%_i)
```

**Interpretation** (industry rule of thumb): < 0.10 stable · 0.10–0.25 moderate
shift (investigate) · > 0.25 major shift (model likely needs recalibration).

## Use it

```bash
python cli.py --demo
python cli.py --expected base.csv --actual current.csv --column score --numeric --bins 10
python cli.py --expected base.csv --actual current.csv --column region
```

```python
from psi import psi_numeric, psi_categorical, psi_from_counts

res = psi_numeric(expected_scores, actual_scores, n_bins=10)
print(res.psi, res.strength)
for b in res.bins:
    print(b.label, b.expected_pct, b.actual_pct, b.contribution)

# Categorical feature (CSI), or pre-binned counts:
psi_categorical(expected_regions, actual_regions)
psi_from_counts([60, 40], [30, 70])
```

Bins are defined on the **expected** (baseline) population's quantiles, then both
populations are bucketed with the same edges. Zero proportions are floored to a
small epsilon so the log term stays finite.

## Tests

```bash
pytest -q
```

Cover the formula against a manual recomputation, identical distributions giving
PSI 0, the symmetry property, monotonicity (bigger shift → bigger PSI), zero-cell
handling, and numeric drift detection (a right-shifted population crosses into
"major shift"). Python 3.10 / 3.11 / 3.12. Stdlib only.

---

*Part of a model-risk / credit-monitoring portfolio by
[Ayon Dey](https://github.com/ayondey47). MIT licensed.*
