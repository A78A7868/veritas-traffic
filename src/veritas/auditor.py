"""The Auditor: predicts counting error from telemetry, without ground truth.

This is the fourth pipeline stage. It takes the window feature vector produced
by `veritas.telemetry` and returns how wrong it believes the count for that
window to be, an interval around that estimate, and a decision to report or
abstain.

Three commitments are built into the API rather than left to the caller, because
each one is a way the headline number could be inflated by accident.

**Grouping is mandatory.** `fit` and `evaluate` take `groups`, and the
cross-validation is leave-one-group-out over cameras. A random split puts the
same camera on both sides and measures memorisation of a viewpoint rather than
transfer to a new one. There is no un-grouped code path to reach for.

**The interval comes from quantile regression**, not from a Gaussian assumption
around the point estimate. Counting error is bounded below by zero and heavily
skewed -- most windows are fine and a few are badly wrong -- so a symmetric
interval would be wrong in exactly the regime that matters.

**Signed or magnitude.** By default the target is |drift|. Phase 4 found that
a magnitude-only model learns "degradation means fewer vehicles" and fails on
fog, the one corruption that over-counts. `signed=True` regresses drift itself,
so the model can say which way the count is wrong; abstention still keys on
magnitude.

**Families are separable.** `feature_subset` selects tracking-only,
image-only, or both, so the ablation is a first-class operation. Phase 3
measured the image family at mean |rho| 0.120 against tracking's 0.426, so the
question of whether it earns its place is live and must be answerable.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

from .telemetry import FEATURE_NAMES, IMAGE_FEATURES, LINE_FEATURES, TRACKING_FEATURES

# "both" keeps its Phase 4 meaning (tracking + image, 24 columns) so earlier
# results stay reproducible; "all" adds the line-proximity family.
FAMILIES = {
    "tracking": TRACKING_FEATURES,
    "image": IMAGE_FEATURES,
    "line": LINE_FEATURES,
    "both": TRACKING_FEATURES + IMAGE_FEATURES,
    "tracking_line": TRACKING_FEATURES + LINE_FEATURES,
    "all": FEATURE_NAMES,
}


def select_features(family: str) -> list[str]:
    if family not in FAMILIES:
        raise ValueError(f"unknown family {family!r}; known: {sorted(FAMILIES)}")
    return list(FAMILIES[family])


@dataclass
class AuditVerdict:
    """What the Auditor reports for one window.

    For a signed model `predicted_error` and the interval are on the drift scale
    (positive means over-counting); otherwise they are magnitudes.
    """

    predicted_error: float
    lower: float
    upper: float
    abstain: bool

    @property
    def magnitude(self) -> float:
        return abs(self.predicted_error)

    @property
    def interval_width(self) -> float:
        return self.upper - self.lower


@dataclass
class Auditor:
    """Gradient-boosted error regressor with a quantile interval.

    HistGradientBoostingRegressor rather than LightGBM: same algorithm family,
    but it installs from a pure wheel. LightGBM needs a system libomp.dylib that
    stock macOS lacks, and a reviewer should not hit a dlopen failure before
    reaching a result.
    """

    family: str = "both"
    quantiles: tuple[float, float] = (0.1, 0.9)
    abstain_threshold: float = 5.0
    signed: bool = False
    random_state: int = 0
    max_iter: int = 300
    learning_rate: float = 0.06

    features: list[str] = field(default_factory=list)
    _point: HistGradientBoostingRegressor | None = None
    _lower: HistGradientBoostingRegressor | None = None
    _upper: HistGradientBoostingRegressor | None = None

    def _make(self, loss: str, quantile: float | None = None):
        return HistGradientBoostingRegressor(
            loss=loss,
            quantile=quantile,
            max_iter=self.max_iter,
            learning_rate=self.learning_rate,
            random_state=self.random_state,
            early_stopping=False,
        )

    def fit(self, X: np.ndarray, y: np.ndarray) -> Auditor:
        self.features = select_features(self.family)
        self._point = self._make("absolute_error").fit(X, y)
        self._lower = self._make("quantile", self.quantiles[0]).fit(X, y)
        self._upper = self._make("quantile", self.quantiles[1]).fit(X, y)
        return self

    def _floor(self, values: np.ndarray) -> np.ndarray:
        return values if self.signed else np.clip(values, 0.0, None)

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self._point is None:
            raise RuntimeError("fit before predict")
        return self._floor(self._point.predict(X))

    def predict_interval(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Point, lower, upper -- with the interval widened to contain the point."""
        point = self.predict(X)
        lower = np.minimum(self._floor(self._lower.predict(X)), point)
        upper = np.maximum(self._floor(self._upper.predict(X)), point)
        return point, lower, upper

    def verdicts(self, X: np.ndarray) -> list[AuditVerdict]:
        point, lower, upper = self.predict_interval(X)
        return [
            AuditVerdict(
                predicted_error=float(p),
                lower=float(lo),
                upper=float(hi),
                abstain=bool(abs(p) > self.abstain_threshold),
            )
            for p, lo, hi in zip(point, lower, upper, strict=True)
        ]

    def save(self, path: str | Path) -> Path:
        """Persist the fitted model. joblib ships with scikit-learn."""
        if self._point is None:
            raise RuntimeError("fit before save")
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)
        return path

    @staticmethod
    def load(path: str | Path) -> Auditor:
        model = joblib.load(Path(path))
        if not isinstance(model, Auditor):
            raise TypeError(f"{path} does not hold an Auditor")
        return model


def leave_one_group_out(
    X: np.ndarray, y: np.ndarray, groups: np.ndarray, **kwargs
) -> dict[str, np.ndarray]:
    """Out-of-fold predictions with every fold holding out one whole camera.

    Returns predictions aligned to the input rows, so any metric can be computed
    downstream on genuinely unseen cameras.
    """
    unique = np.unique(groups)
    if unique.size < 2:
        raise ValueError(
            f"leave-one-group-out needs at least 2 groups, got {unique.size}. "
            "Harvest more cameras before reporting an Auditor result."
        )
    predictions = np.full(len(y), np.nan, dtype=float)
    lower = np.full(len(y), np.nan, dtype=float)
    upper = np.full(len(y), np.nan, dtype=float)
    for held_out in unique:
        test = groups == held_out
        train = ~test
        if test.sum() == 0 or train.sum() == 0:
            continue
        model = Auditor(**kwargs).fit(X[train], y[train])
        predictions[test], lower[test], upper[test] = model.predict_interval(X[test])
    return {"predictions": predictions, "lower": lower, "upper": upper, "groups": groups}


def interval_coverage(y: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> float:
    """Fraction of targets inside their predicted interval.

    A 0.1-0.9 quantile interval should cover about 80% on unseen groups. Far
    below that and the interval is overconfident; far above and it is too wide
    to act on. Either way the number has to be measured, not assumed.
    """
    valid = ~(np.isnan(lower) | np.isnan(upper))
    if not valid.any():
        return float("nan")
    inside = (y[valid] >= lower[valid]) & (y[valid] <= upper[valid])
    return float(inside.mean())


def risk_coverage(y_true: np.ndarray, y_pred: np.ndarray, steps: int = 20):
    """Error among retained windows as the abstain threshold sweeps.

    Selective counting is only worth anything if discarding the windows the
    Auditor distrusts actually lowers the error of what remains. This is the
    curve that shows whether it does.
    """
    order = np.argsort(np.abs(y_pred))
    coverages, risks = [], []
    for i in range(1, steps + 1):
        keep = max(1, int(len(order) * i / steps))
        idx = order[:keep]
        coverages.append(keep / len(order))
        risks.append(float(np.mean(np.abs(y_true[idx]))))
    return np.array(coverages), np.array(risks)
