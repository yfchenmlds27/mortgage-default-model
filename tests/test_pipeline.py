import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from evaluate import metrics, psi
from models import FEATURES, Boosting, Scorecard
from prepare import ORIG, build


def loans(n, **kw):
    base = dict(fico="750", first_pay="201601", first_time_buyer="N", mi_pct="0", units="1", occupancy="P",
                cltv="80", dti="30", loan_amount="200000", ltv="80", rate="4", channel="R", property_type="SF",
                purpose="P", term="360", borrowers="1", harp="N")
    d = pd.DataFrame([{**base, "loan_id": f"L{i}"} for i in range(n)])
    return d.assign(**kw)


def perf(*rows):
    return pd.DataFrame(rows, columns=["loan_id", "period", "status", "zero_code", "assistance"])


def test_default_window_and_types():
    p = perf(("L0", "201712", "03", None, None),   # payment 24: inside
             ("L1", "201801", "03", None, None),   # payment 25: outside
             ("L2", "201606", "02", None, None),   # only 60 days late
             ("L3", "201606", "00", "09", None),   # sold after foreclosure
             ("L4", "201606", "00", "01", None),   # paid off early
             ("L5", "201606", "04", None, "F"),    # late during an agreed pause only
             ("L6", "201606", "03", None, "F"), ("L6", "201612", "09", None, None),   # settling
             ("L7", "201606", "03", None, "F"), ("L7", "201701", "10", None, None),   # late 7 months on
             ("L8", "201605", "03", None, None), ("L8", "201606", "04", None, "F"))   # late before the pause
    out = build(loans(9), p, "202001").set_index("loan_id")
    assert out["default"].tolist() == [1, 0, 0, 1, 0, 0, 0, 1, 1]
    assert out["default_broad"].tolist() == [1, 0, 0, 1, 0, 1, 1, 1, 1]


def test_incomplete_window_and_harp_are_dropped():
    p = perf(("L0", "201601", "00", None, None))
    assert len(build(loans(1), p, "201711")) == 0
    assert len(build(loans(1), p, "201712")) == 1
    assert len(build(loans(1, harp="Y"), p, "202001")) == 0


def test_missing_codes_become_missing():
    out = build(loans(1, fico="9999", dti="999"), perf(("L0", "201601", "00", None, None)), "202001")
    assert out[["fico", "dti"]].isna().all().all()


def simulated(n=20000, seed=0):
    r = np.random.default_rng(seed)
    X = pd.DataFrame({c: r.normal(size=n) for c in FEATURES})
    X["fico"], X["dti"] = r.normal(740, 45, n), r.normal(35, 9, n)
    for c in ["first_time_buyer", "occupancy", "channel", "property_type", "purpose"]:
        X[c] = r.choice(["a", "b"], n)
    p = 1 / (1 + np.exp(3 + (X["fico"] - 740) / 40 - (X["dti"] - 35) / 20))
    return X, pd.Series(r.binomial(1, p))


def test_models_rank_and_calibrate():
    (X, y), (X2, y2) = simulated(), simulated(seed=1)
    for m in (Scorecard(), Boosting()):
        r = metrics(y2, m.fit(X, y).predict_proba(X2)[:, 1])
        assert r["auc"] > 0.7 and 0.85 < r["actual_vs_predicted"] < 1.15


def test_points_match_the_model():
    X, y = simulated()
    m = Scorecard().fit(X, y)
    x = X.iloc[[0]]
    pts, total = m.points(), 0
    for c in FEATURES:
        order = list(m.woe_[c].index)
        total += pts[pts["feature"].eq(c)]["points"].iloc[order.index(m._bin(c, x[c]).iloc[0])]
    p = m.predict_proba(x)[0, 1]
    assert abs(total - (600 + 20 / np.log(2) * np.log((1 - p) / p / 50))) < len(FEATURES)


def test_psi_is_zero_without_drift():
    x = np.random.default_rng(0).uniform(size=5000)
    assert psi(x, x) < 1e-9 and psi(x, x ** 3) > 0.25


def test_scorecard_never_rewards_worse_credit():
    X, y = simulated(3000)
    pts = Scorecard().fit(X, y).points()
    numeric = lambda c: pts[pts["feature"].eq(c) & pts["bin"].ne("missing")]["points"]
    assert numeric("fico").is_monotonic_increasing and numeric("dti").is_monotonic_decreasing
