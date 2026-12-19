"""Synthetic folio-level data with the structure of the appeal data.

No real record is used. The generator only mimics the published,
aggregate features of the problem reported in the paper:

* the published owner-appeal rate of each year (0.66% in 2023, then
  0.35%, 0.31%, 0.31%) and about 2.2 million folios a year by default,
* 9 review teams made of 252 jurisdictions, five property types,
* the year's market movement shifts every assessed change in a jurisdiction
  (covariate shift); in a boom year, when most folios rise, a given rise
  triggers fewer appeals (concept shift, as found for 2023 -> 2024),
* owners appeal on their change relative to their jurisdiction, on value,
  and much more often if they appealed before,
* a common year effect and team-year effects that no folio feature explains.

So the synthetic data reproduces the mechanism the paper studies (shift that
is not label shift), not the real numbers. Use it to run and check the code.

Usage:
  python scripts/make_synthetic.py            # 2.2 million folios a year\n  python scripts/make_synthetic.py --n 300000 # quicker check
"""
from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd

YEARS = [2022, 2023, 2024, 2025, 2026]
# Owner-appeal rate per year: 2023-2026 as reported in the paper (Sections 3
# and 5); 2022 is not published and is set near 2023.
TARGET_RATE = {2022: 0.0060, 2023: 0.0066, 2024: 0.0035, 2025: 0.00306, 2026: 0.00309}
# Mean market change by year (province). 2023 is the boom year: about two
# thirds of folios rise by more than 8% (paper: 64% in 2023, 12% in 2024).
MARKET = {2022: 0.18, 2023: 0.105, 2024: 0.005, 2025: 0.03, 2026: -0.01}
# Sensitivity of the appeal log-odds to the absolute change: lower when most
# folios rise (paper: rate at >8% rise 0.84% in 2023 vs 1.40% in 2024).
B_ABS = {2022: 2.0, 2023: 1.2, 2024: 9.0, 2025: 7.0, 2026: 9.0}
TYPES = ["Residential SF", "Strata", "Commercial", "Farm", "Other"]
TYPE_EFFECT = np.array([0.0, -0.3, 0.9, 0.4, 0.2])


def _intercept(eta, rate):
    """Intercept that makes the mean appeal probability equal ``rate`` (bisection)."""
    lo, hi = -20.0, 5.0
    for _ in range(60):
        mid = (lo + hi) / 2
        if np.mean(1 / (1 + np.exp(-(eta + mid)))) < rate:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def make(n: int, seed: int = 2025) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n_jur, n_team = 252, 9
    jur_team = np.sort(rng.integers(0, n_team, n_jur))
    jur_re = rng.normal(0, 0.5, n_jur)
    team_re = rng.normal(0, 0.35, n_team)
    jur_market_sd = rng.uniform(0.02, 0.06, n_jur)

    # Fixed folios: type, value and jurisdiction persist across years
    jur = rng.integers(0, n_jur, n)
    ptype = rng.choice(len(TYPES), n, p=[0.55, 0.25, 0.08, 0.04, 0.08])
    log_value = rng.normal(13.3, 0.7, n) + np.where(ptype == 2, 1.0, 0.0)

    frames, prev_appeal = [], np.zeros(n, int)
    for yr in YEARS:
        team_year = rng.normal(0, 0.15, n_team)
        jur_chg = MARKET[yr] + rng.normal(0, 1, n_jur) * jur_market_sd
        own_chg = jur_chg[jur] + rng.normal(0, 0.06, n) + 0.02 * (ptype == 2)
        rel = own_chg - jur_chg[jur]
        market_july = MARKET[yr] * 0.25 + rng.normal(0, 0.01)
        eta = (9.0 * rel + B_ABS[yr] * np.maximum(own_chg, 0)
                 + TYPE_EFFECT[ptype] + 0.45 * (log_value - 13.3)
                 + team_re[jur_team[jur]] + team_year[jur_team[jur]] + jur_re[jur]
                 + 2.8 * prev_appeal - 3.0 * market_july)
        logit = eta + _intercept(eta, TARGET_RATE[yr])
        y = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
        frames.append(pd.DataFrame({
            "FOLIO": np.arange(n, dtype=np.int32), "TAXYR": np.int16(yr),
            "TEAM": pd.Categorical.from_codes(jur_team[jur], [f"Team {k + 1}" for k in range(n_team)]),
            "TEAM_CODE": jur_team[jur] + 1, "JURISDICTION": jur, "PROPERTY_TYPE": ptype,
            "LOG_VALUE": log_value, "ASSESSED_CHG_PCT": own_chg, "JUR_CHG_PCT": jur_chg[jur],
            "CHG_DIFF_JUR": rel, "MARKET_MOVEMENT_JULY": market_july, "APPEALED_PY": prev_appeal,
            "APPEAL": y}))
        prev_appeal = y
    df = pd.concat(frames, ignore_index=True)
    for c in ["LOG_VALUE", "ASSESSED_CHG_PCT", "JUR_CHG_PCT", "CHG_DIFF_JUR", "MARKET_MOVEMENT_JULY"]:
        df[c] = df[c].astype("float32")   # 2.2M folios x 5 years: keep memory down
    for c in ["TEAM_CODE", "JURISDICTION", "PROPERTY_TYPE", "APPEALED_PY", "APPEAL"]:
        df[c] = df[c].astype("int16")
    return df


FEATURES = ["TEAM_CODE", "JURISDICTION", "PROPERTY_TYPE", "LOG_VALUE", "ASSESSED_CHG_PCT",
            "JUR_CHG_PCT", "CHG_DIFF_JUR", "MARKET_MOVEMENT_JULY", "APPEALED_PY"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=2_200_000, help="folios per year (paper: about 2.2 million)")
    ap.add_argument("--seed", type=int, default=2025)
    ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "..", "synthetic", "folios.parquet"))
    a = ap.parse_args()
    df = make(a.n, a.seed)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    df.to_parquet(a.out, index=False)
    print(df.groupby("TAXYR").agg(folios=("APPEAL", "size"), appeals=("APPEAL", "sum"), rate=("APPEAL", "mean")))


if __name__ == "__main__":
    main()
