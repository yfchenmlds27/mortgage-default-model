# Mortgage default model

A default model learns from calm years. How well does it hold up when conditions change: a pandemic, a jump in interest rates, or a housing crash?

**Short answer:** it kept ranking borrowers well, but badly misjudged how many would default.

- **Ranking held.** AUC was 0.80 on 2022 and 2023 loans and 0.79 on 2006 and 2007 loans, against 0.82 in validation. It was weakest for 2019 loans, which met COVID (0.72).
- **The probabilities did not.** Loans made in 2022 and 2023 defaulted at **3.1 times** the predicted rate, and those from 2006 and 2007 at **5.7 times**.
- **The usual drift alarm stayed quiet.** The population stability index was 0.07 for 2022 and 2023, below the common 0.10 warning level. The borrowers looked similar. What changed was how often similar borrowers defaulted.

![Actual and predicted default rates by origination year, and AUC by year](images/holdup.png)

## Data

Freddie Mac Single-Family Loan-Level Dataset, sample files (50,000 loans per origination year). Free, but requires registration. **The terms do not allow sharing the data, so this repository holds code and summary results only.**

## Design

- **One row** is one loan, described only by what was known when it was made.
- **Default** means 90 or more days past due, foreclosure or a loss sale within the first 24 payments. Lateness during an agreed payment pause does not count, nor do the 6 months after it, while missed payments are being deferred. Losses always count.
- **Train** on 2013 to 2016, **choose** on 2017, **test** on 2018, 2019 (COVID), 2021, 2022 to 2023 (high rates), and 2006 to 2007 (housing crash, scored backward in time).
- **Interest rate** enters as the gap from similar loans in the same month, because the market rate moves for everyone.
- **Two models:** a points scorecard and gradient boosting. Neither may reward a lower credit score or a higher debt load.
- **Judged on** ranking (AUC, KS), calibration (actual against predicted default rate) and population drift (PSI).
- **Left out on purpose:** state, ZIP code, metro area and lender. Location can act as a stand-in for race, which fair-lending rules guard against.

## Why payment pauses matter

Under the common definition, which ignores pauses, 288 loans from 2016 "defaulted". For 97 of them the first 90-day mark came during an agreed pause, mostly in Florida and Texas in November and December 2017, after Hurricanes Irma and Harvey. The cause was a storm, not weak credit.

For 2019 loans the choice decides the result: **4.6%** defaulted under the common definition and **0.4%** under the one used here.

## Validation (2017 loans)

| | Scorecard | Boosting |
|---|---|---|
| AUC | **0.823** | 0.821 |
| KS | 0.516 | 0.516 |
| Defaults among the riskiest 10% | **45%** | 43% |
| Actual / predicted default rate | 1.42 | **1.37** |

The two were equally accurate, so the scorecard was chosen because every point can be explained.

## Choices fixed before opening the test years (December 30, 2026)

Final model: the scorecard, trained on 2013 to 2016. Lateness during a payment pause and the 6 settlement months after it does not count as default. Nothing was changed after seeing the test results.

## Test results (scorecard)

| Loans made in | Loans | Actual | Predicted | Actual / predicted | AUC | PSI |
|---|---|---|---|---|---|---|
| 2018 (transition) | 49,489 | 0.52% | 0.40% | 1.3 | 0.79 | 0.05 |
| 2019 (COVID) | 49,970 | 0.40% | 0.36% | 1.1 | 0.72 | 0.02 |
| 2021 (low rates) | 50,000 | 0.39% | 0.30% | 1.3 | 0.78 | 0.00 |
| 2022 to 2023 (high rates) | 99,973 | 1.17% | 0.38% | **3.1** | 0.80 | 0.07 |
| 2006 to 2007 (crisis, scored backward) | 100,000 | 3.41% | 0.59% | **5.7** | 0.79 | 0.17 |

**What a lender should take from this:** a scorecard like this can still decide who is riskier, but its probabilities should not set prices or loss reserves without recalibration, and drift checks must watch outcomes as well as the applicant mix.

## Known limits

- The model knows nothing about the economy, so it cannot see a downturn coming.
- For 2019 loans, borrowers still in a pause at month 24 count as not defaulted. The true default rate may be higher.
- Freddie Mac buys only loans that meet its standards, so results do not carry over to riskier lending.
- The 2006 to 2007 test runs backward in time. It is a stress test, not a forecast.

## Run

Put the `sample_YYYY` files in this folder, zipped or unzipped.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python src/prepare.py            # one row per loan
python src/evaluate.py           # compare models on 2017
python src/evaluate.py --final   # test years: only after all choices are fixed
python src/plot.py               # figure above
pytest
```
