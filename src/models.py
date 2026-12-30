"""A traditional points scorecard and a constrained boosting model."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

from config import BASE_ODDS, BASE_SCORE, POINTS_TO_DOUBLE

NUMERIC = ["fico", "cltv", "dti", "rate_spread", "log_amount", "mi_pct", "units", "borrowers", "long_term"]
CATEGORICAL = ["first_time_buyer", "occupancy", "channel", "property_type", "purpose"]
FEATURES = NUMERIC + CATEGORICAL
# Direction lenders and regulators expect: better credit lowers risk, more debt raises it.
DIRECTION = {"fico": -1, "cltv": 1, "dti": 1, "rate_spread": 1}


class Scorecard(ClassifierMixin, BaseEstimator):
    """Bin each feature, replace bins with weight of evidence, fit logistic regression."""

    def __init__(self, max_bins=6, min_share=0.03, prior=500):
        self.max_bins, self.min_share, self.prior = max_bins, min_share, prior

    def _bin(self, c, x):
        if c in CATEGORICAL:
            return x.astype(str)
        b = pd.Series(np.searchsorted(self.edges_[c], x, side="left"), index=x.index).astype(str)
        return b.where(x.notna(), "missing")

    def fit(self, X, y):
        self.classes_, self.edges_, self.woe_ = np.array([0, 1]), {}, {}
        bad_all, good_all = y.sum(), len(y) - y.sum()
        for c in FEATURES:
            if c in NUMERIC:
                k = X[c].notna()
                t = DecisionTreeClassifier(max_leaf_nodes=self.max_bins, min_samples_leaf=self.min_share,
                                           monotonic_cst=[DIRECTION.get(c, 0)], random_state=0).fit(X.loc[k, [c]], y[k])
                self.edges_[c] = np.sort(t.tree_.threshold[t.tree_.feature >= 0])
            g = y.groupby(self._bin(c, X[c])).agg(["sum", "size"])
            # Pull categories and missing values toward the average, so three unusual loans cannot
            # set a score. Numeric bins are already large, and shrinking them could break their order.
            rate = bad_all / len(y)
            n = np.where([c in CATEGORICAL or b == "missing" for b in g.index], self.prior, 1)
            bad, good = g["sum"] + n * rate, g["size"] - g["sum"] + n * (1 - rate)
            self.woe_[c] = np.log((bad / bad_all) / (good / good_all))
        self.model_ = LogisticRegression(max_iter=1000).fit(self._woe(X), y)
        return self

    def _woe(self, X):
        # A category never seen in training counts as average risk.
        return pd.DataFrame({c: self._bin(c, X[c]).map(self.woe_[c]).astype(float).fillna(0) for c in FEATURES})

    def predict_proba(self, X):
        return self.model_.predict_proba(self._woe(X))

    def points(self):
        """Points per bin. Higher is safer."""
        f, rows = POINTS_TO_DOUBLE / np.log(2), []
        base = (BASE_SCORE - f * np.log(BASE_ODDS) - f * self.model_.intercept_[0]) / len(FEATURES)
        for c, w in zip(FEATURES, self.model_.coef_[0]):
            for b, v in self.woe_[c].items():
                e = self.edges_.get(c)
                if e is None or b == "missing":
                    label = b
                else:
                    ends = [-np.inf, *e, np.inf]
                    label = f"({ends[int(b)]:.4g}, {ends[int(b) + 1]:.4g}]"
                rows.append((c, label, round(base - f * w * v)))
        return pd.DataFrame(rows, columns=["feature", "bin", "points"])


class Boosting(ClassifierMixin, BaseEstimator):
    """Gradient boosting that may not contradict the expected direction of the main risk drivers."""

    def fit(self, X, y):
        self.classes_ = np.array([0, 1])
        self.levels_ = {c: sorted(X[c].unique()) for c in CATEGORICAL}
        self.model_ = HistGradientBoostingClassifier(
            learning_rate=0.05, max_iter=200, max_leaf_nodes=8, min_samples_leaf=200, l2_regularization=10,
            monotonic_cst=[DIRECTION.get(c, 0) for c in FEATURES], early_stopping=False,
            categorical_features=[c in CATEGORICAL for c in FEATURES], random_state=0).fit(self._x(X), y)
        return self

    def _x(self, X):
        X = X[FEATURES].copy()
        for c, lv in self.levels_.items():
            X[c] = X[c].map({v: i for i, v in enumerate(lv)})
        return X.astype(float)

    def predict_proba(self, X):
        return self.model_.predict_proba(self._x(X))


MODELS = {"scorecard": Scorecard, "boosting": Boosting}
