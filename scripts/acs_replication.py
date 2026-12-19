"""Replicate the quantification study on public US census data (ACS PUMS).

The appeal data cannot be shared, so the paper repeats the whole pipeline on a
public dataset with the same structure: one record per unit, a binary outcome,
groups that play the role of review teams, and yearly snapshots with real
year-to-year shift.

Data: American Community Survey 1-year person files, through `folktables`
(Ding, Hardt, Miller & Schmidt 2021). Downloaded from www2.census.gov on the
first run and cached in --data-dir.

Groups: nine states, one per census division, in place of the nine teams.

Tasks:
  coverage  public health coverage of low-income adults under 65
            (folktables ACSPublicCoverage). 2014-2016 saw staggered Medicaid
            expansions in some of these states, so P(y | x) moves by state:
            a real concept shift, the case studied in the paper.
  income    personal income above $50,000 (folktables ACSIncome); the
            threshold is nominal, so the rate drifts upward with wages.

Features are harmonised across years: occupation (OCCP, recoded in 2018) and
relationship (RELP, renamed in 2019) are left out.

Usage:
  python scripts/acs_replication.py --task coverage
  python scripts/acs_replication.py --task income --years 2014 2015 2016 2017 2018 2019 2021 2022 2023 2024
  (2020 has no standard 1-year file, so 2019 -> 2021 is one origin)
Outputs go to results/acs_<task>/ (summary.md plus CSVs).
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from pipeline import run_rolling  # noqa: E402

# One state per census division (New England, Mid-Atlantic, E/W North Central,
# South Atlantic, E/W South Central, Mountain, Pacific)
STATES = ["MA", "NY", "IL", "MN", "FL", "TN", "TX", "CO", "CA"]

FEATURES = {
    "coverage": ["AGEP", "SCHL", "MAR", "SEX", "DIS", "ESP", "CIT", "MIG", "MIL", "ANC",
                 "NATIVITY", "DEAR", "DEYE", "DREM", "PINCP", "ESR", "ST", "FER", "RAC1P"],
    "income": ["AGEP", "COW", "SCHL", "MAR", "WKHP", "SEX", "RAC1P", "POBP", "ST"],
}


def load_year(task: str, year: int, states, data_dir: str) -> pd.DataFrame:
    """One year of the task's data for the given states.

    Files are downloaded by folktables, but read here with only the columns
    the task needs: the full person files have about 280 columns, and loading
    nine of them for six years at once runs out of memory.
    """
    import folktables as ft
    from folktables.load_acs import initialize_and_download

    base = {"coverage": ft.ACSPublicCoverage, "income": ft.ACSIncome}[task]
    needed = set(FEATURES[task]) | {base._target, "AGEP", "PINCP", "WKHP", "PWGTP", "ST"}
    datadir = os.path.join(data_dir, str(year), "1-Year")
    os.makedirs(datadir, exist_ok=True)
    parts = []
    for s in states:
        path = initialize_and_download(datadir, s, year, "1-Year", "person", download=True)
        cols = pd.read_csv(path, nrows=0).columns
        part = pd.read_csv(path, usecols=[c for c in cols if c in needed or c == "STATE"], dtype="float32",
                           na_values=[" ", ""], skipinitialspace=True)
        parts.append(part.rename(columns={"STATE": "ST"}))  # 2023+ files call the state code STATE
    raw = pd.concat(parts, ignore_index=True)

    feats = [f for f in FEATURES[task] if f in raw.columns]
    missing = set(FEATURES[task]) - set(feats)
    if missing:
        print(f"  {year}: features not in this year's file, dropped: {sorted(missing)}")
    df = base._preprocess(raw) if base._preprocess else raw
    y = base._target_transform(df[base._target]) if base._target_transform else df[base._target]
    out = df[feats].copy()
    out["y"] = np.asarray(y).astype(int)
    out["YEAR"] = year
    out["GROUP"] = df["ST"].astype(int).map({v: k for k, v in ST_CODES.items()}).to_numpy()
    return out.reset_index(drop=True)


# FIPS codes of the states used
ST_CODES = {"MA": 25, "NY": 36, "IL": 17, "MN": 27, "FL": 12, "TN": 47, "TX": 48, "CO": 8, "CA": 6}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["coverage", "income"], default="coverage")
    ap.add_argument("--years", type=int, nargs="+", default=[2014, 2015, 2016, 2017, 2018, 2019])
    ap.add_argument("--states", nargs="+", default=STATES)
    ap.add_argument("--data-dir", default=os.path.join(os.path.dirname(__file__), "..", "data", "acs"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--no-domain-auc", action="store_true")
    a = ap.parse_args()

    out = a.out or os.path.join(os.path.dirname(__file__), "..", "results", f"acs_{a.task}")
    data = pd.concat([load_year(a.task, y, a.states, a.data_dir) for y in a.years], ignore_index=True)
    feats = [c for c in FEATURES[a.task] if c in data.columns and data[c].notna().any()]
    print(data.groupby("YEAR").agg(n=("y", "size"), rate=("y", "mean")))
    run_rolling(data, a.years, feats, "GROUP", "y", "YEAR", out, with_domain_auc=not a.no_domain_auc)


if __name__ == "__main__":
    main()
