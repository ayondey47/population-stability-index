"""PSI / CSI computation.

    PSI = Σ_i (actual%_i − expected%_i) · ln(actual%_i / expected%_i)

`expected` is the baseline population (e.g. the development sample); `actual` is
the current population being monitored. Bins are defined on the *expected*
distribution, then both populations are bucketed with the same edges.

Interpretation (industry rule of thumb):
    < 0.10  -> stable (no significant shift)
    0.10-0.25 -> moderate shift, investigate
    > 0.25  -> major shift, model likely needs recalibration

Zero proportions are floored to a small epsilon so the log term stays finite.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

EPS = 1e-4


@dataclass
class PsiBin:
    label: str
    expected_pct: float
    actual_pct: float
    contribution: float


@dataclass
class PsiResult:
    bins: list[PsiBin]
    psi: float

    @property
    def strength(self) -> str:
        return psi_strength(self.psi)


def psi_strength(value: float) -> str:
    if value < 0.10:
        return "stable"
    if value < 0.25:
        return "moderate shift"
    return "major shift"


def psi_from_counts(expected_counts, actual_counts, labels=None) -> PsiResult:
    """Compute PSI from two aligned lists of per-bin counts."""
    if len(expected_counts) != len(actual_counts):
        raise ValueError("expected and actual must have the same number of bins")
    if not expected_counts:
        raise ValueError("counts must be non-empty")
    tot_e = sum(expected_counts)
    tot_a = sum(actual_counts)
    if tot_e == 0 or tot_a == 0:
        raise ValueError("both populations must be non-empty")
    labels = labels or [f"bin_{i + 1}" for i in range(len(expected_counts))]

    bins = []
    total = 0.0
    for lbl, e, a in zip(labels, expected_counts, actual_counts):
        e_pct = max(e / tot_e, EPS)
        a_pct = max(a / tot_a, EPS)
        contrib = (a_pct - e_pct) * math.log(a_pct / e_pct)
        total += contrib
        bins.append(PsiBin(label=lbl, expected_pct=e / tot_e,
                           actual_pct=a / tot_a, contribution=contrib))
    return PsiResult(bins=bins, psi=total)


def _quantile_edges(values, n_bins):
    s = sorted(values)
    edges = []
    for i in range(1, n_bins):
        pos = i / n_bins * (len(s) - 1)
        lo = int(math.floor(pos))
        hi = min(lo + 1, len(s) - 1)
        edges.append(s[lo] + (s[hi] - s[lo]) * (pos - lo))
    uniq = []
    for e in edges:
        if not uniq or e > uniq[-1]:
            uniq.append(e)
    return uniq


def _bucket(values, edges):
    counts = [0] * (len(edges) + 1)
    for x in values:
        placed = False
        for i, edge in enumerate(edges):
            if x <= edge:
                counts[i] += 1
                placed = True
                break
        if not placed:
            counts[-1] += 1
    return counts


def psi_numeric(expected, actual, n_bins: int = 10) -> PsiResult:
    """Bin a numeric variable on the expected population's quantiles, then PSI."""
    if n_bins < 2:
        raise ValueError("n_bins must be >= 2")
    if not expected or not actual:
        raise ValueError("populations must be non-empty")
    edges = _quantile_edges(list(expected), n_bins)
    e_counts = _bucket(expected, edges)
    a_counts = _bucket(actual, edges)

    labels = []
    lo = "-inf"
    for i in range(len(edges) + 1):
        hi = f"{edges[i]:.4g}" if i < len(edges) else "+inf"
        labels.append(f"({lo}, {hi}]")
        lo = hi
    return psi_from_counts(e_counts, a_counts, labels)


def psi_categorical(expected, actual) -> PsiResult:
    """PSI/CSI for a categorical variable, one bin per category (union of both)."""
    cats = sorted(set(map(str, expected)) | set(map(str, actual)))
    e_map = {c: 0 for c in cats}
    a_map = {c: 0 for c in cats}
    for x in expected:
        e_map[str(x)] += 1
    for x in actual:
        a_map[str(x)] += 1
    return psi_from_counts([e_map[c] for c in cats],
                           [a_map[c] for c in cats], cats)
