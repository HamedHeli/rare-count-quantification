# Counting rare appeals under concept shift: code

Code for the paper *Counting Rare Appeals Under Concept Shift: When Quantification
Corrections Fail and How to Give Honest Intervals*.

The appeal data are confidential administrative records and are not included.
This repository has everything needed to rerun the method on data anyone can use:

* a **synthetic dataset generator** with the structure and shift mechanism of the
  appeal data (about 2.2 million units a year, 0.3-0.7% positives, nine teams,
  covariate and concept shift between years), and
* the **public census replication** (American Community Survey via `folktables`),
  reported in Section 6 of the paper.

## Contents

| Path | What it does |
|---|---|
| `src/quantlib.py` | Quantifiers (CC, ACC, PCC, PACC, EM/SLD, and HDy, DMy, DyS, KDEy, MS2 through QuaPy), error metrics, Poisson-binomial and drift intervals, domain-classifier AUC, workload table |
| `src/pipeline.py` | Rolling-origin pipeline: XGBoost, isotonic calibration, F1 threshold, quantifiers by group, naive and three-year-mean baselines, leave-future-out intervals |
| `scripts/make_synthetic.py` | Generates the synthetic data (no real records are used) |
| `scripts/run_synthetic.py` | Runs the full pipeline on the synthetic data |
| `scripts/acs_replication.py` | Runs the full pipeline on the census data (income and public-coverage tasks) |
| `results/` | `summary.md` of each run, as produced by the scripts |

## Setup

Python 3.10 or later.

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install --no-deps quapy==0.2.3 tqdm joblib
```

## Runs (from the repository root)

```bash
# Synthetic data, end to end (about 10-15 minutes at full size)
python scripts/make_synthetic.py              # add --n 300000 for a quick check
python scripts/run_synthetic.py

# Census replication (downloads about 1-2 GB from www2.census.gov on the first run)
python scripts/acs_replication.py --task income --years 2014 2015 2016 2017 2018 2019 2021 2022 2023 2024
python scripts/acs_replication.py --task coverage
```

Each run writes `summary.md` and CSV files to `results/<name>/`.

## Notes

* PCC, PACC and EM use the calibrated probability; CC, ACC and MS2 use the raw score
  with the F1-optimal threshold of the calibration set.
* HDy, DMy, DyS and KDEy receive the rank of the score among the calibration units
  instead of the probability: with about 0.3% positives nearly every probability falls
  in the first histogram bin. A monotone transform does not change what they estimate.
* Each adjusted method is fitted on the calibration units of the same group (all units
  when a group has fewer than 20 positives).
* The drift interval in `quantlib.py` is a method-of-moments version of the Bayesian
  model of Section 4.4 of the paper (mean fixed at zero, t quantile with one degree of
  freedom per past origin). The appeal-data intervals in the paper use the Bayesian fit.
