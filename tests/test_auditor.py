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
    interval_coverage,
    leave_one_group_out,
    risk_coverage,
    select_features,
)
from veritas.telemetry import FEATURE_NAMES, IMAGE_FEATURES, LINE_FEATURES, TRACKING_FEATURES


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
    assert set(FAMILIES) == {"tracking", "image", "line", "both", "tracking_line", "all"}
    assert select_features("all") == FEATURE_NAMES
    # "both" keeps its Phase 4 meaning so the 24-feature result stays reproducible.
    assert select_features("both") == TRACKING_FEATURES + IMAGE_FEATURES
    assert set(select_features("line")) == set(LINE_FEATURES)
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


def signed_synthetic(n=400, groups=4, seed=0):
    """Drift whose sign depends on one column: the fog problem in miniature."""
    rng = np.random.default_rng(seed)
    g = rng.integers(0, groups, n)
    direction = rng.choice([-1.0, 1.0], n)
    magnitude = rng.uniform(0, 3, n)
    X = np.column_stack([direction, magnitude, rng.normal(size=(n, 4))])
    y = direction * magnitude * 3 + rng.normal(0, 0.2, n)
    return X, y, g


def test_signed_model_recovers_direction():
    X, y, _ = signed_synthetic()
    pred = Auditor(signed=True).fit(X, y).predict(X)
    big = np.abs(y) > 2
    assert (np.sign(pred[big]) == np.sign(y[big])).mean() > 0.9


def test_signed_abstain_keys_on_magnitude():
    X, y, _ = signed_synthetic()
    verdicts = Auditor(signed=True, abstain_threshold=4.0).fit(X, y).verdicts(X)
    assert any(v.abstain and v.predicted_error < 0 for v in verdicts)
    assert any(v.abstain and v.predicted_error > 0 for v in verdicts)
    assert all(v.abstain == (v.magnitude > 4.0) for v in verdicts)


def test_holdout_returns_an_interval_with_sane_coverage():
    X, y, g = synthetic()
    out = leave_one_group_out(X, y, g)
    assert (out["lower"] <= out["predictions"]).all()
    assert (out["predictions"] <= out["upper"]).all()
    held_out = interval_coverage(y, out["lower"], out["upper"])
    _, lo, hi = Auditor().fit(X, y).predict_interval(X)
    in_sample = interval_coverage(y, lo, hi)
    # In sample the 0.1-0.9 heads should cover roughly 80%. Out of group they
    # cover less, because each held-out group carries an unseen offset -- which
    # is exactly why coverage must be measured on held-out cameras.
    assert 0.7 < in_sample <= 1.0
    assert 0.0 <= held_out < in_sample


def test_interval_coverage_counts_inside():
    y = np.array([0.0, 1.0, 2.0, 3.0])
    assert interval_coverage(y, np.full(4, 0.5), np.full(4, 2.5)) == 0.5


def test_save_and_load_round_trip(tmp_path):
    X, y, _ = synthetic()
    auditor = Auditor(family="tracking").fit(X, y)
    path = auditor.save(tmp_path / "auditor.joblib")
    restored = Auditor.load(path)
    assert np.allclose(restored.predict(X), auditor.predict(X))
    assert restored.features == auditor.features
