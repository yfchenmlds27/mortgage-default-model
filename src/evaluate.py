"""Fit on calm vintages, choose on 2017, then test under new conditions."""
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, roc_auc_score, roc_curve

from config import DATA, TEST, TRAIN, VALID
from models import FEATURES, MODELS


def load(years):
    return pd.concat([pd.read_parquet(DATA / f"loans_{y}.parquet") for y in years], ignore_index=True)


def psi(expected, actual, bins=10):
    """Population stability index: how far the mix of scores has moved. Above 0.25 is a large shift."""
    e = np.unique(np.quantile(expected, np.linspace(0, 1, bins + 1)))[1:-1]
    share = lambda x: np.bincount(np.searchsorted(e, x), minlength=len(e) + 1) / len(x) + 1e-6
    a, b = share(np.asarray(expected)), share(np.asarray(actual))
    return float(((b - a) * np.log(b / a)).sum())


def metrics(y, p):
    fpr, tpr, _ = roc_curve(y, p)
    top = np.argsort(-p)[: len(p) // 10]
    return {"loans": len(y), "defaults": int(y.sum()), "actual_rate": y.mean(), "predicted_rate": p.mean(),
            "actual_vs_predicted": y.mean() / p.mean(), "auc": roc_auc_score(y, p), "ks": (tpr - fpr).max(),
            "caught_in_riskiest_10pct": np.asarray(y)[top].sum() / y.sum(), "brier": brier_score_loss(y, p)}


def run(final=False):
    train = load(TRAIN)
    groups = TEST if final else {"validation": VALID}
    rows = []
    for name, make in MODELS.items():
        m = make().fit(train[FEATURES], train["default"])
        p0 = m.predict_proba(train[FEATURES])[:, 1]
        for g, years in groups.items():
            d = load(years)
            p = m.predict_proba(d[FEATURES])[:, 1]
            rows.append({"model": name, "period": g, **metrics(d["default"], p), "psi": psi(p0, p),
                         "actual_rate_broad": d["default_broad"].mean(),
                         "auc_broad": roc_auc_score(d["default_broad"], p)})
        if name == "scorecard":
            m.points().to_csv(DATA / "scorecard_points.csv", index=False)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    table = run("--final" in sys.argv)
    print(table.round(4).T.to_string(header=False))
