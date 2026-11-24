"""Stage 5 - Approach B: a trained pair classifier (XGBoost) + Hungarian.

Simple picture
--------------
For every (entry, candidate) pair the model answers: "is this candidate the
player who just entered?" with a probability p. It learns this from the
features in ``features.py`` on the TRAINING matches of each fold (label 1 =
the candidate is the true real ID). On the test match:

* ranking = candidates by p (highest first), used for top-3;
* answer = highest p, or the Hungarian algorithm on cost = -log(p) when
  team-mates enter together.

Two versions are trained:

* **AI only** (``feature_set="ai_only"``): only raw in-camera features, no
  Kalman-derived feature at all, and no Kalman tuning involved.
* **Hybrid** (``feature_set="hybrid"``): raw features plus the Kalman
  features, using the Kalman parameters tuned on the same training matches
  (``KalmanMethod``).

Nothing from the test match is used for any choice. The model settings are
fixed (no tuning on test data) and seeded.
If xgboost cannot be imported, sklearn's HistGradientBoostingClassifier is used.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from app.reid import SEED
from app.reid.assign import assign
from app.reid.entries import MatchEntries
from app.reid.features import FEATURE_SETS, build_features
from app.reid.kalman import KalmanMethod, KalmanParams

XGB_PARAMS = {
    "n_estimators": 400,
    "max_depth": 6,
    "learning_rate": 0.05,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "min_child_weight": 1.0,
    "objective": "binary:logistic",
    "eval_metric": "logloss",
    "tree_method": "hist",
    "random_state": SEED,
    "n_jobs": 4,
}


def make_classifier():
    """XGBoost if available, else sklearn's histogram gradient boosting (both seeded)."""
    try:
        from xgboost import XGBClassifier

        return XGBClassifier(**XGB_PARAMS), "xgboost"
    except Exception:  # pragma: no cover - environment dependent (e.g. missing libomp)
        from sklearn.ensemble import HistGradientBoostingClassifier

        return HistGradientBoostingClassifier(max_iter=400, learning_rate=0.05, random_state=SEED), "sklearn-hgb"


def importances(model, backend: str, features: list[str]) -> pd.Series:
    """Gain importance per feature, normalised to sum to 1 (XGBoost only)."""
    if backend != "xgboost":
        return pd.Series(dtype=float)
    gain = model.get_booster().get_score(importance_type="gain")
    series = pd.Series({name: gain.get(name, 0.0) for name in features}, dtype=float)
    return series / series.sum() if series.sum() > 0 else series


class ModelMethod:
    """Pair classifier trained per fold.

    ``feature_set``: "ai_only" (no Kalman features; ``kalman`` may be None) or
    "hybrid" (needs ``kalman`` for the per-fold tuned parameters).
    ``hungarian=False`` gives per-entry answers (for comparison).
    """

    def __init__(self, kalman: KalmanMethod | None = None, feature_set: str = "hybrid", hungarian: bool = True):
        if feature_set not in FEATURE_SETS:
            raise ValueError(f"feature_set must be one of {sorted(FEATURE_SETS)}")
        if feature_set == "hybrid" and kalman is None:
            raise ValueError("the hybrid model needs a KalmanMethod for its tuned parameters")
        self.kalman = kalman
        self.feature_set = feature_set
        self.columns = FEATURE_SETS[feature_set]
        self.hungarian = hungarian
        self.feature_cache: dict[tuple[int, KalmanParams], pd.DataFrame] = {}
        self.fitted: dict[int, tuple] = {}            # test match -> (model, backend)
        self.importance: dict[int, pd.Series] = {}

    def without_hungarian(self) -> "ModelMethod":
        twin = ModelMethod(self.kalman, self.feature_set, hungarian=False)
        twin.feature_cache, twin.fitted, twin.importance = self.feature_cache, self.fitted, self.importance
        return twin

    def features(self, built: MatchEntries, params: KalmanParams) -> pd.DataFrame:
        key = (built.match_id, params)
        if key not in self.feature_cache:
            self.feature_cache[key] = build_features(built, params)
        return self.feature_cache[key]

    def fold_params(self, test: MatchEntries, train: list[MatchEntries]) -> KalmanParams:
        """The Kalman parameters tuned on this fold's training matches (tunes them if needed).

        AI only: fixed defaults; they only feed Kalman columns, which it drops.
        """
        if self.feature_set == "ai_only":
            return KalmanParams()
        if test.match_id not in self.kalman.chosen:
            self.kalman(test, train)
        return KalmanParams(**self.kalman.chosen[test.match_id]["params"])

    def __call__(self, test: MatchEntries, train: list[MatchEntries]) -> pd.DataFrame:
        params = self.fold_params(test, train)
        if test.match_id not in self.fitted:
            train_table = pd.concat([self.features(b, params) for b in train], ignore_index=True)
            model, backend = make_classifier()
            model.fit(train_table[self.columns], train_table.label)
            self.fitted[test.match_id] = (model, backend)
            self.importance[test.match_id] = importances(model, backend, self.columns)
        model, _ = self.fitted[test.match_id]
        table = self.features(test, params)
        probability = model.predict_proba(table[self.columns])[:, 1]
        cost = -np.log(np.clip(probability, 1e-12, 1.0))
        return assign(table[["entry_index", "group_id", "candidate"]], cost, test.match_id, hungarian=self.hungarian)

    def scorer(self, test: MatchEntries, train: list[MatchEntries]):
        """Answer any (partial) MatchEntries with this fold's fitted model (fits it if needed).

        Used by the chained evaluation, where the history changes after every prediction.
        """
        if test.match_id not in self.fitted:
            self(test, train)
        params = self.fold_params(test, train)
        model, _ = self.fitted[test.match_id]

        def score(view: MatchEntries) -> pd.DataFrame:
            table = build_features(view, params)
            probability = model.predict_proba(table[self.columns])[:, 1]
            cost = -np.log(np.clip(probability, 1e-12, 1.0))
            return assign(table[["entry_index", "group_id", "candidate"]], cost, view.match_id, hungarian=self.hungarian)

        return score

    def mean_importance(self) -> pd.Series:
        if not self.importance:
            return pd.Series(dtype=float)
        return pd.concat(self.importance, axis=1).mean(axis=1).sort_values(ascending=False)
