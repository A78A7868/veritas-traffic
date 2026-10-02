"""Auditor behaviour, on synthetic data so no model or harvest is needed.

The tests that matter here are the ones guarding against inflated results:
that a camera-level holdout cannot silently degrade into a random split, and
that the interval is not a symmetric Gaussian around the point estimate.
"""

from __future__ import annotations

import numpy as np
import pytest

from veritas.auditor import (
    FAMILIES,
    Auditor,
    leave_one_group_out,
    risk_coverage,
    select_features,
)
from veritas.telemetry import FEATURE_NAMES, IMAGE_FEATURES, TRACKING_FEATURES


def synthetic(n=400, groups=4, seed=0):
    """Error driven by one informative column, with a per-group offset.

    The offset is what makes the holdout meaningful: a model that memorises
    group identity scores well in-fold and badly out-of-fold.
    """
    rng = np.random.default_rng(seed)
    g = rng.integers(0, groups, n)
    signal = rng.normal(size=n)
    noise = rng.normal(size=(n, 5))
    X = np.column_stack([signal, noise])
    y = np.clip(3.0 * np.abs(signal) + g * 0.5 + rng.normal(0, 0.3, n), 0, None)
    return X, y, g


def test_families_cover_the_vector():
    assert set(FAMILIES) == {"tracking", "image", "both"}
    assert select_features("both") == FEATURE_NAMES
    assert set(select_features("tracking")) == set(TRACKING_FEATURES)
    assert set(select_features("image")) == set(IMAGE_FEATURES)
    with pytest.raises(ValueError):
        select_features("nonsense")


def test_predictions_are_non_negative():
    """Counting error cannot be negative; a model that says so is reporting noise."""
    X, y, _ = synthetic()
    auditor = Auditor().fit(X, y)
    assert (auditor.predict(X) >= 0).all()


def test_interval_brackets_the_point_estimate():
    X, y, _ = synthetic()
    for verdict in Auditor().fit(X, y).verdicts(X)[:50]:
        assert verdict.lower <= verdict.predicted_error <= verdict.upper
        assert verdict.interval_width >= 0


def test_interval_is_asymmetric():
    """Quantile regression, not a Gaussian around the mean.

    Counting error is bounded at zero and skewed, so a symmetric interval would
    be wrong exactly where it matters. If the two halves were always equal, the
    quantile heads would not be doing anything.
    """
    X, y, _ = synthetic()
    verdicts = Auditor().fit(X, y).verdicts(X)
    gaps = [
        abs((v.upper - v.predicted_error) - (v.predicted_error - v.lower)) for v in verdicts
    ]
    assert max(gaps) > 1e-6


def test_abstain_follows_threshold():
    X, y, _ = synthetic()
    strict = Auditor(abstain_threshold=0.5).fit(X, y).verdicts(X)
    lax = Auditor(abstain_threshold=100.0).fit(X, y).verdicts(X)
    assert sum(v.abstain for v in strict) > sum(v.abstain for v in lax)
    assert sum(v.abstain for v in lax) == 0


def test_holdout_refuses_a_single_group():
    """The guard that stops a two-camera dataset producing a headline number.

    Phase 3 ended with exactly one informative camera, and this is what makes
    that an error rather than a silently meaningless result.
    """
    X, y, _ = synthetic()
    with pytest.raises(ValueError, match="at least 2 groups"):
        leave_one_group_out(X, y, np.zeros(len(y), dtype=int))


def test_holdout_predicts_every_row_exactly_once():
    X, y, g = synthetic()
    out = leave_one_group_out(X, y, g)
    assert not np.isnan(out["predictions"]).any()


def test_holdout_is_harder_than_in_sample():
    """A camera-level split must not flatter the model the way a random one does."""
    X, y, g = synthetic()
    in_sample = np.mean(np.abs(Auditor().fit(X, y).predict(X) - y))
    held_out = np.mean(np.abs(leave_one_group_out(X, y, g)["predictions"] - y))
    assert held_out > in_sample


def test_risk_coverage_falls_when_prediction_is_informative():
    """Discarding the windows the Auditor distrusts must lower remaining error."""
    y = np.abs(np.random.default_rng(1).normal(size=300))
    coverage, risk = risk_coverage(y, y)  # perfect ordering
    assert coverage[0] < coverage[-1]
    assert risk[0] < risk[-1]
