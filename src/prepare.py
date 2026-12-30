"""Turn raw Freddie Mac sample files into one row per loan, using only facts known at origination."""
import sys
import zipfile

import numpy as np
import pandas as pd

from config import DATA, DEFAULT_STATUS, LOSS_CODES, ROOT, SETTLEMENT_MONTHS, WINDOW_MONTHS

# Column positions in the July 2026 file layout (Release 47 onward).
ORIG = {0: "fico", 1: "first_pay", 2: "first_time_buyer", 5: "mi_pct", 6: "units", 7: "occupancy",
        8: "cltv", 9: "dti", 10: "loan_amount", 11: "ltv", 12: "rate", 13: "channel", 17: "property_type",
        19: "loan_id", 20: "purpose", 21: "term", 22: "borrowers", 27: "harp"}
PERF = {0: "loan_id", 1: "period", 3: "status", 8: "zero_code", 29: "assistance"}
MISSING = {"fico": 9999, "mi_pct": 999, "units": 99, "cltv": 999, "dti": 999, "ltv": 999, "borrowers": 99}


def open_raw(kind, year):
    """Read from an unzipped folder or straight from the zip."""
    name, folder = f"sample_{kind}_{year}.txt", ROOT / f"sample_{year}"
    if (folder / name).exists():
        return open(folder / name, "rb")
    return zipfile.ZipFile(ROOT / f"sample_{year}.zip").open(name)


def months(yyyymm):
    v = pd.to_numeric(yyyymm)
    return v // 100 * 12 + v % 100


def outcomes(perf, first_pay):
    """Default within the window, counted in scheduled payments.

    During an agreed payment pause no payment is due, so lateness then is not a default.
    The same goes for the settlement months right after it, while the missed payments are being
    deferred. Lateness before a pause, or after the settlement months, counts. Losses always count.
    """
    p = perf.merge(first_pay, on="loan_id", validate="m:1")
    p["n"] = months(p["period"]) - p["first"] + 1
    p = p[p["n"].between(0, WINDOW_MONTHS)].sort_values(["loan_id", "n"])
    late = pd.to_numeric(p["status"], errors="coerce") >= DEFAULT_STATUS
    loss = p["status"].eq("RA") | p["zero_code"].isin(LOSS_CODES)
    last_pause = p["n"].where(p["assistance"].eq("F")).groupby(p["loan_id"]).ffill()
    paused = (p["n"] - last_pause) <= SETTLEMENT_MONTHS
    out = first_pay.set_index("loan_id")
    out["default"] = out.index.isin(p.loc[loss | (late & ~paused), "loan_id"]).astype(int)
    # The common definition, which ignores pauses. Kept only to show how much the choice matters.
    out["default_broad"] = out.index.isin(p.loc[loss | late, "loan_id"]).astype(int)
    return out.drop(columns="first")


def features(o):
    o = o.copy()
    num = ["fico", "mi_pct", "units", "cltv", "dti", "loan_amount", "ltv", "rate", "term", "borrowers"]
    for c in num:
        o[c] = pd.to_numeric(o[c], errors="coerce")
    for c, code in MISSING.items():
        o.loc[o[c].eq(code), c] = np.nan
    o["log_amount"] = np.log(o["loan_amount"])
    o["long_term"] = (o["term"] > 240).astype(int)
    # Rates move with the market. What signals risk is paying more than similar loans that month.
    o["rate_spread"] = o["rate"] - o.groupby(["first_pay", "long_term"])["rate"].transform("median")
    for c in ["first_time_buyer", "occupancy", "channel", "property_type", "purpose"]:
        o[c] = o[c].where(~o[c].isin(["9", "99"])).fillna("missing")
    return o


def build(orig, perf, cutoff):
    """Drop HARP refinances (underwritten under special rules) and loans without a full window."""
    orig = orig[orig["harp"].ne("Y")]
    first = months(orig["first_pay"])
    orig = orig[first + WINDOW_MONTHS - 1 <= months(pd.Series([cutoff])).iloc[0]]
    first_pay = pd.DataFrame({"loan_id": orig["loan_id"], "first": months(orig["first_pay"])})
    perf = perf[perf["loan_id"].isin(first_pay["loan_id"])]
    return features(orig).merge(outcomes(perf, first_pay), left_on="loan_id", right_index=True, validate="1:1")


def load(year):
    kw = dict(sep="|", header=None, dtype=str)
    with open_raw("orig", year) as f:
        orig = pd.read_csv(f, usecols=list(ORIG), **kw).rename(columns=ORIG)
    parts, cutoff = [], "0"
    with open_raw("perf", year) as f:
        for c in pd.read_csv(f, usecols=list(PERF), chunksize=500_000, **kw):
            c = c.rename(columns=PERF)
            cutoff = max(cutoff, c["period"].max())
            parts.append(c[months(c["period"]) <= (year + 1) * 12 + 12 + WINDOW_MONTHS])
    return build(orig, pd.concat(parts), cutoff).assign(vintage=year)


def main():
    DATA.mkdir(exist_ok=True)
    found = sorted({int(p.name[7:11]) for p in ROOT.glob("sample_[12]*")})
    years = [int(y) for y in sys.argv[1:]] or found
    for y in years:
        df = load(y)
        df.to_parquet(DATA / f"loans_{y}.parquet")
        print(f"{y}: {len(df):,} loans prepared")


if __name__ == "__main__":
    main()
