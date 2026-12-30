"""One figure for the README: ranking holds, probability level does not."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_auc_score

from config import ROOT, TEST, TRAIN, VALID
from evaluate import load
from models import FEATURES, Scorecard

INK, SOFT, GRID, ACTUAL = "#1f1f1d", "#5f5e59", "#e4e3dd", "#2a78d6"


def interval(y, p, runs=200):
    r = np.random.default_rng(0)
    draws = (r.integers(0, len(y), len(y)) for _ in range(runs))
    return np.quantile([roc_auc_score(y[i], p[i]) for i in draws], [0.025, 0.975])


def main():
    train = load(TRAIN)
    model = Scorecard().fit(train[FEATURES], train["default"])
    years = sorted(TRAIN + VALID + [y for v in TEST.values() for y in v])
    actual, predicted, auc, ci = [], [], [], []
    for year in years:
        d = load([year])
        p, y = model.predict_proba(d[FEATURES])[:, 1], d["default"].to_numpy()
        actual.append(100 * y.mean())
        predicted.append(100 * p.mean())
        auc.append(roc_auc_score(y, p))
        ci.append(interval(y, p))
    x, ci = np.arange(len(years)), np.array(ci).T
    plt.rcParams.update({"font.family": "sans-serif", "font.size": 11, "text.color": INK,
                         "xtick.color": SOFT, "ytick.color": SOFT, "axes.edgecolor": GRID})
    fig, (a, b) = plt.subplots(2, 1, figsize=(9, 7), sharex=True, height_ratios=[3, 2], facecolor="white")

    a.bar(x, actual, width=0.55, color=ACTUAL, label="Actual default rate")
    a.hlines(predicted, x - 0.36, x + 0.36, color=INK, lw=2.5, label="Predicted by the model")
    for i in x:
        a.text(i, max(actual[i], predicted[i]) + 0.1, f"{actual[i]:.1f}%", ha="center", color=INK)
    a.set_ylim(0, 5.6)
    a.set_yticks([0, 2, 4], ["0%", "2%", "4%"])
    a.set_title("The model misjudged how many loans would default...", loc="left", weight="bold")
    a.legend(frameon=False, loc="upper right")

    b.vlines(x, *ci, color=ACTUAL, lw=2)
    b.plot(x, auc, "o", ms=8, color=ACTUAL)
    for i in x:
        b.text(i + 0.14, auc[i], f"{auc[i]:.2f}", va="center", color=INK)
    b.axhline(0.5, color=SOFT, lw=1, ls=(0, (4, 3)))
    b.text(-0.5, 0.515, "Coin flip", color=SOFT)
    b.set_ylim(0.45, 0.95)
    b.set_yticks([0.5, 0.7, 0.9])
    b.set_title("...but kept ranking who was riskier (AUC, 95% interval)", loc="left", weight="bold")

    b.set_xticks(x, [f"{y}\ntrain" if y in TRAIN else f"{y}\nchoose" if y in VALID else f"{y}\ntest" for y in years])
    b.set_xlabel("Year the loan was made", color=SOFT)
    for ax in (a, b):
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(length=0)
        ax.spines[["top", "right", "left"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(ROOT / "images" / "holdup.png", dpi=160)


if __name__ == "__main__":
    main()
