"""Rolling-origin pipeline: train on year t, forecast group counts in year t+1.

The steps used in the paper, so they can run on public or synthetic data:

1. Split the training year 80 / 20 into fit and calibration sets (stratified).
2. XGBoost on the fit set, early stopping on 10% of it.
3. Isotonic calibration and the F1 threshold on the calibration set.
4. Score the test year; estimate every group's count with each quantifier.
5. Naive baselines from the group-year table: last year's rate and the
   three-year mean rate (the agency's current practice) times this year's units.
6. Domain-classifier AUC between the two years (covariate-shift check).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.model_selection import train_test_split

from quantlib import (ALL_METHODS, crossfit_isotonic, domain_auc, f1_threshold,
                      fit_isotonic, quantify_groups)

XGB_PARAMS = dict(objective="binary:logistic", eval_metric="logloss", eta=0.05,
                  max_depth=6, subsample=0.8, colsample_bytree=0.8,
                  min_child_weight=5, tree_method="hist", nthread=-1)


def fit_xgb(X, y, seed=2025, max_rounds=2000):
    X_tr, X_es, y_tr, y_es = train_test_split(X, y, test_size=0.10, stratify=y, random_state=seed)
    d_tr = xgb.DMatrix(X_tr, label=y_tr)
    d_es = xgb.DMatrix(X_es, label=y_es)
    return xgb.train({**XGB_PARAMS, "seed": seed}, d_tr, max_rounds,
                     evals=[(d_es, "es")], early_stopping_rounds=50, verbose_eval=False)


def predict_xgb(bst, X):
    return bst.predict(xgb.DMatrix(X), iteration_range=(0, bst.best_iteration + 1))


def group_year_table(data: pd.DataFrame, year_col, group_col, target_col) -> pd.DataFrame:
    return (data.groupby([year_col, group_col])[target_col]
            .agg(N="size", Y="sum").reset_index()
            .rename(columns={year_col: "YEAR", group_col: "GROUP"}))


def naive_forecasts(gy: pd.DataFrame, test_year: int) -> pd.DataFrame:
    """Last-year rate and three-year mean rate, each times this year's units."""
    cur = gy[gy.YEAR == test_year].set_index("GROUP")
    rows = []
    for g, r in cur.iterrows():
        hist = gy[(gy.GROUP == g) & (gy.YEAR < test_year)].sort_values("YEAR")
        rate = (hist.Y / hist.N).to_numpy()
        if len(rate) >= 1:
            rows.append(dict(GROUP=g, METHOD="NAIVE", FORECAST=rate[-1] * r.N, ACTUAL=r.Y, N=r.N))
        if len(rate) >= 3:
            rows.append(dict(GROUP=g, METHOD="3YR_MEAN", FORECAST=rate[-3:].mean() * r.N, ACTUAL=r.Y, N=r.N))
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    tot = out.groupby("METHOD")[["FORECAST", "ACTUAL", "N"]].sum().reset_index().assign(GROUP="TOTAL")
    return pd.concat([out, tot], ignore_index=True)


def run_origin(train: pd.DataFrame, test: pd.DataFrame, features, group_col, target_col,
               methods=ALL_METHODS, seed=2025, with_domain_auc=True):
    """One origin. Returns (group table, unit-level frames, diagnostics)."""
    fit, cal = train_test_split(train, test_size=0.20, stratify=train[target_col], random_state=seed)
    bst = fit_xgb(fit[features], fit[target_col].to_numpy(int), seed=seed)

    s_cal = predict_xgb(bst, cal[features])
    s_te = predict_xgb(bst, test[features])
    y_cal = cal[target_col].to_numpy(int)
    calibrate = fit_isotonic(s_cal, y_cal)
    thr = f1_threshold(y_cal, s_cal)

    val = pd.DataFrame({"GROUP": cal[group_col].to_numpy(), "y": y_cal,
                        "p": crossfit_isotonic(s_cal, y_cal, seed=seed), "s": s_cal})
    te = pd.DataFrame({"GROUP": test[group_col].to_numpy(), "y": test[target_col].to_numpy(int),
                       "p": calibrate(s_te), "s": s_te})

    team = quantify_groups(val, te, thr, methods)

    from sklearn.metrics import average_precision_score, roc_auc_score
    diag = dict(n_train=len(train), n_test=len(test),
                rate_train=float(train[target_col].mean()), rate_test=float(test[target_col].mean()),
                roc_auc=float(roc_auc_score(te.y, te.s)), pr_auc=float(average_precision_score(te.y, te.s)),
                n_rounds=int(bst.best_iteration + 1), threshold=thr)
    if with_domain_auc:
        diag["domain_auc"] = domain_auc(train[features], test[features], seed=seed)
    return team, val, te, diag


def run_rolling(data: pd.DataFrame, years, features, group_col, target_col, year_col,
                out_dir, methods=ALL_METHODS, level=0.90, seed=2025, with_domain_auc=True):
    """All single-year origins (t -> t+1) over ``years``; writes CSVs and a markdown summary."""
    import os

    from quantlib import (coverage_table, leave_future_out_intervals,
                          poisson_binomial_interval, summarise_errors, workload_table)

    os.makedirs(out_dir, exist_ok=True)
    years = sorted(years)
    gy = group_year_table(data, year_col, group_col, target_col)
    teams, diags, pbs = [], [], []
    for t0, t1 in zip(years[:-1], years[1:]):
        origin = f"{t0}-{t1}"
        print(f"\n===== origin {origin} =====", flush=True)
        team, _, te, diag = run_origin(data[data[year_col] == t0], data[data[year_col] == t1],
                                       features, group_col, target_col, methods, seed, with_domain_auc)
        team = pd.concat([team, naive_forecasts(gy, t1)], ignore_index=True).assign(ORIGIN=origin)
        teams.append(team)
        diags.append({"ORIGIN": origin, **diag})
        pbs.append(poisson_binomial_interval(te, level).assign(ORIGIN=origin))
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in diag.items()}, flush=True)

    team = pd.concat(teams, ignore_index=True)
    diag = pd.DataFrame(diags)
    summary = summarise_errors(team)

    pcc = team[team.METHOD == "PCC"][["ORIGIN", "GROUP", "FORECAST", "ACTUAL"]]
    iv_drift = leave_future_out_intervals(pcc, level)
    pb = pd.concat(pbs, ignore_index=True).rename(columns={"F": "FORECAST"})
    cov = []
    if not iv_drift.empty:
        cov.append(coverage_table(iv_drift, level).assign(INTERVAL="drift (LFO)"))
        cov.append(coverage_table(pb[pb.ORIGIN.isin(iv_drift.ORIGIN)], level).assign(INTERVAL="Poisson-binomial"))
    cov = pd.concat(cov, ignore_index=True) if cov else pd.DataFrame()

    work = workload_table(team, iv_drift)
    work.to_csv(os.path.join(out_dir, "workload.csv"), index=False)
    team.to_csv(os.path.join(out_dir, "group_forecasts.csv"), index=False)
    summary.to_csv(os.path.join(out_dir, "error_summary.csv"), index=False)
    diag.to_csv(os.path.join(out_dir, "diagnostics.csv"), index=False)
    if not iv_drift.empty:
        iv_drift.to_csv(os.path.join(out_dir, "drift_intervals.csv"), index=False)
    pb.to_csv(os.path.join(out_dir, "poisson_binomial_intervals.csv"), index=False)
    cov.to_csv(os.path.join(out_dir, "interval_coverage.csv"), index=False)
    write_markdown(out_dir, summary, diag, cov, work)
    return team, summary, diag, cov


def write_markdown(out_dir, summary, diag, cov, work=None):
    import os

    piv = lambda col: summary.pivot(index="METHOD", columns="ORIGIN", values=col).round(1)
    with open(os.path.join(out_dir, "summary.md"), "w") as f:
        f.write("# Results\n\n## Diagnostics per origin\n\n")
        f.write(diag.round(4).to_markdown(index=False))
        f.write("\n\n## Total error (%)\n\n" + piv("total_err_pct").to_markdown())
        f.write("\n\n## Group MARE (%)\n\n" + piv("group_mare_pct").to_markdown())
        if len(cov):
            f.write("\n\n## Interval coverage (PCC point forecast)\n\n" + cov.round(1).to_markdown(index=False))
        if work is not None and len(work):
            f.write("\n\n## Workload: shortfall and surplus by planning rule\n\n" + work.round(1).to_markdown(index=False))
        f.write("\n")
    print(open(os.path.join(out_dir, "summary.md")).read())
