"""Quantification, metrics and prediction intervals for group-level counts.

Shared by the public-data replication (ACS) and the synthetic-data example,
so every experiment uses exactly the same estimators.

Conventions
-----------
* A "group" is a review team (appeal data) or a state (ACS).
* Each quantifier sees two kinds of score per unit:
    p     calibrated probability (isotonic, fitted on the calibration set)
    s     raw classifier score, used with threshold ``thr`` for crisp methods
  They are passed to QuaPy as a 2-column matrix X = [p, s] through the
  ``Passthrough`` classifier, so QuaPy never refits a classifier.
* Validation data = the calibration set of the training year (labelled).
  Test data = the next year's units (labels used only for evaluation).
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.isotonic import IsotonicRegression
from sklearn.model_selection import StratifiedKFold

warnings.filterwarnings("ignore", category=RuntimeWarning)

EPS = 1e-9


# =============================================================================
# Pass-through classifier: QuaPy works on precomputed scores
# =============================================================================
class Passthrough(BaseEstimator, ClassifierMixin):
    """X[:, 0] = calibrated probability, X[:, 1] = raw score (crisp decisions),
    X[:, 2] = rank score (validation quantile of the raw score).

    ``soft="prob"`` hands the calibrated probability to the method (PCC, PACC,
    SLD need probabilities). ``soft="rank"`` hands it the rank score instead:
    distribution-matching methods only need some score whose class-conditional
    distributions they can compare, and with 0.3% positives almost every
    probability falls in the first histogram bin, which makes HDy / DMy / KDEy
    degenerate on the probability scale.
    """

    def __init__(self, threshold: float = 0.5, soft: str = "prob"):
        self.threshold = threshold
        self.soft = soft
        self.classes_ = np.array([0, 1])

    def fit(self, X, y):  # never refitted (fit_classifier=False)
        return self

    def predict_proba(self, X):
        col = 0 if self.soft == "prob" else 2
        p = np.clip(np.asarray(X, float)[:, col], EPS, 1 - EPS)
        return np.c_[1 - p, p]

    def decision_function(self, X):
        return np.asarray(X, float)[:, 1]

    def predict(self, X):
        return (np.asarray(X, float)[:, 1] >= self.threshold).astype(int)


def _make_quantifier(name: str, thr: float):
    """Return an unfitted QuaPy quantifier wrapped around the pass-through scores."""
    from quapy.method import aggregative as A

    clf = Passthrough(thr, soft="rank" if name in RANK_METHODS else "prob")
    kw = dict(fit_classifier=False, val_split=None)
    makers = {
        "CC": lambda: A.CC(clf, fit_classifier=False),
        "ACC": lambda: A.ACC(clf, **kw),
        "PCC": lambda: A.PCC(clf, fit_classifier=False),
        "PACC": lambda: A.PACC(clf, **kw),
        "SLD": lambda: A.EMQ(clf, **kw),                      # EM prior adjustment (Saerens et al. 2002)
        "HDy": lambda: A.HDy(clf, **kw),                      # Hellinger distance matching (Gonzalez-Castro et al. 2013)
        "DMy": lambda: A.DMy(clf, **kw),                      # distribution matching on posteriors
        "DyS": lambda: A.DyS(clf, **kw),                      # Maletzke et al. 2019
        "KDEy": lambda: A.KDEyML(clf, bandwidth=0.05, **kw),  # Moreo et al. 2025
        "MS2": lambda: A.MS2(clf, **kw),                      # median sweep (Forman 2008)
    }
    if name not in makers:
        raise ValueError(f"unknown quantifier {name}")
    return makers[name]()


RANK_METHODS = {"HDy", "DMy", "DyS", "KDEy"}
BASE_METHODS = ["CC", "ACC", "PCC", "PACC", "SLD"]
EXTRA_METHODS = ["HDy", "DMy", "DyS", "KDEy", "MS2"]
ALL_METHODS = BASE_METHODS + EXTRA_METHODS


# =============================================================================
# Calibration helpers
# =============================================================================
def fit_isotonic(score, y):
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
    iso.fit(score, y)
    return iso.predict


def crossfit_isotonic(score, y, n_folds: int = 5, seed: int = 2025):
    """Out-of-fold isotonic probabilities for the calibration set itself.

    The quantifiers estimate P(score | y) on the calibration set. Using the
    in-sample isotonic fit there is slightly optimistic, so the validation
    posteriors are cross-fitted (the test posteriors use the full fit).
    """
    score = np.asarray(score, float)
    y = np.asarray(y, int)
    out = np.empty_like(score)
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    for tr, te in skf.split(score, y):
        out[te] = fit_isotonic(score[tr], y[tr])(score[te])
    return out


def f1_threshold(y, score):
    """Threshold on the raw score that maximises F1 (as in the paper)."""
    y = np.asarray(y, int)
    o = np.argsort(-np.asarray(score, float))
    s, yy = np.asarray(score)[o], y[o]
    tp = np.cumsum(yy)
    k = np.arange(1, len(yy) + 1)
    f1 = 2 * tp / (k + yy.sum())
    last = np.r_[s[1:] != s[:-1], True]           # only cut between distinct scores
    i = np.argmax(np.where(last, f1, -1))
    return float(s[i])


# =============================================================================
# Quantification by group
# =============================================================================
SLOW_METHODS = {"KDEy", "MS2"}  # MS2 fails or crawls on hundreds of thousands of units


def _subsample(Xv, yv, Xt, max_units, seed=2025):
    """Keep every validation positive, at most ``max_units`` validation negatives
    (reweighting is not needed: the methods use class-conditional densities)
    and a random ``max_units`` test units (a random subsample keeps the
    prevalence unbiased)."""
    rng = np.random.default_rng(seed)
    neg = np.flatnonzero(yv == 0)
    if len(neg) > max_units:
        keep = np.r_[np.flatnonzero(yv == 1), rng.choice(neg, max_units, replace=False)]
        Xv, yv = Xv[keep], yv[keep]
    if len(Xt) > max_units:
        Xt = Xt[rng.choice(len(Xt), max_units, replace=False)]
    return Xv, yv, Xt


def quantify_groups(val: pd.DataFrame, test: pd.DataFrame, thr: float,
                    methods=ALL_METHODS, min_pos: int = 20, max_units: int = 5_000) -> pd.DataFrame:
    """Estimate the positive count of every group in ``test`` with each method.

    val, test : columns GROUP, p, s (and y in val; y in test is only used
                for the ACTUAL column).
    The aggregation step of each method is fitted on the validation units of
    the same group, as in the paper (team-specific tpr / fpr); groups with
    fewer than ``min_pos`` validation positives use all validation units.
    A row GROUP == "TOTAL" quantifies all test units at once.
    """
    # Rank score: quantile of the raw score among all validation units
    ref = np.sort(val["s"].to_numpy(float))
    rank = lambda s: (np.searchsorted(ref, np.asarray(s, float), side="right") + 0.5) / (len(ref) + 1)
    val = val.assign(u=rank(val["s"]))
    test = test.assign(u=rank(test["s"]))
    rows = []
    groups = sorted(test["GROUP"].unique().tolist()) + ["TOTAL"]
    for g in groups:
        te = test if g == "TOTAL" else test[test["GROUP"] == g]
        va = val if g == "TOTAL" else val[val["GROUP"] == g]
        if va["y"].sum() < min_pos:
            va = val
        Xv, yv = va[["p", "s", "u"]].to_numpy(float), va["y"].to_numpy(int)
        Xt = te[["p", "s", "u"]].to_numpy(float)
        for m in methods:
            try:
                q = _make_quantifier(m, thr)
                Xv_m, yv_m, Xt_m = Xv, yv, Xt
                if m in SLOW_METHODS:  # kernel methods: cost ~ n_val x n_test
                    Xv_m, yv_m, Xt_m = _subsample(Xv, yv, Xt, max_units)
                q.fit(Xv_m, yv_m)
                prev = float(q.quantify(Xt_m)[1])
            except Exception as e:  # report, don't stop the run
                print(f"  {m} failed for {g}: {e!r:.120}")
                prev = np.nan
            rows.append(dict(GROUP=g, METHOD=m, FORECAST=prev * len(te),
                             ACTUAL=te["y"].sum() if "y" in te else np.nan, N=len(te)))
    return pd.DataFrame(rows)


# =============================================================================
# Error metrics
# =============================================================================
def summarise_errors(team: pd.DataFrame, by=("ORIGIN", "METHOD")) -> pd.DataFrame:
    """Total error (%) and group MARE (%) per origin x method.

    team : columns ORIGIN, METHOD, GROUP (incl. "TOTAL"), FORECAST, ACTUAL.
    """
    def one(d):
        tot = d[d.GROUP == "TOTAL"]
        g = d[(d.GROUP != "TOTAL") & (d.ACTUAL > 0)]
        return pd.Series({
            "total_err_pct": 100 * (tot.FORECAST.iloc[0] / tot.ACTUAL.iloc[0] - 1) if len(tot) else np.nan,
            "group_mare_pct": 100 * np.mean(np.abs(g.FORECAST / g.ACTUAL - 1)),
            "group_wape_pct": 100 * np.sum(np.abs(g.FORECAST - g.ACTUAL)) / np.sum(g.ACTUAL),
        })
    return team.groupby(list(by)).apply(one).reset_index()


# =============================================================================
# Prediction intervals
# =============================================================================
def interval_score(lo, hi, y, alpha):
    """Gneiting & Raftery (2007) interval score (lower is better)."""
    lo, hi, y = map(np.asarray, (lo, hi, y))
    return (hi - lo) + (2 / alpha) * (lo - y) * (y < lo) + (2 / alpha) * (y - hi) * (y > hi)


def poisson_binomial_interval(test: pd.DataFrame, level: float = 0.90) -> pd.DataFrame:
    """Interval that treats the calibrated probabilities as exact (normal approximation)."""
    z = stats.norm.ppf(0.5 + level / 2)
    d = pd.concat([test.assign(G=test["GROUP"]), test.assign(G="TOTAL")])
    out = d.groupby("G").agg(F=("p", "sum"), V=("p", lambda p: np.sum(p * (1 - p))),
                             ACTUAL=("y", "sum")).reset_index().rename(columns={"G": "GROUP"})
    out["lo"] = out.F - z * np.sqrt(out.V)
    out["hi"] = out.F + z * np.sqrt(out.V)
    return out.drop(columns="V")


@dataclass
class DriftFit:
    s_year: float   # spread of the common year effect (log scale)
    s_team: float   # spread of group deviations around it (log scale)
    k: int          # number of past origins used


def fit_drift(past: pd.DataFrame) -> DriftFit:
    """Method-of-moments version of the paper's drift model (Section 4.4).

    log(ACTUAL / FORECAST) for group g at origin o = u_o + v_go + e_go,
    u_o ~ N(0, s_year^2), v_go ~ N(0, s_team^2), e_go ~ N(0, 1/ACTUAL) (Poisson noise).
    The mean is fixed at 0: the paper found that a bias correction did not
    generalise across origins. Uses root mean squares, so a past bias counts
    as spread.
    """
    d = past[(past.GROUP != "TOTAL") & (past.ACTUAL > 0) & (past.FORECAST > 0)].copy()
    d["r"] = np.log(d.ACTUAL / d.FORECAST)
    d["s2"] = 1 / d.ACTUAL
    tot = past[past.GROUP == "TOTAL"]
    r_tot = np.log(tot.ACTUAL / tot.FORECAST)
    s_year = float(np.sqrt(np.mean(r_tot ** 2)))
    dev = d.groupby("ORIGIN")["r"].transform("mean")
    s_team2 = np.mean((d.r - dev) ** 2 - d.s2)
    return DriftFit(s_year=s_year, s_team=float(np.sqrt(max(s_team2, 0.0))), k=past.ORIGIN.nunique())


def drift_interval(fit: DriftFit, new: pd.DataFrame, level: float = 0.90) -> pd.DataFrame:
    """Interval for each group (and TOTAL) of a new origin from its point forecasts.

    Student-t quantile with k degrees of freedom (k past origins), because
    s_year is estimated from very few years.
    """
    q = stats.t.ppf(0.5 + level / 2, df=max(fit.k, 1))
    out = new.copy()
    is_tot = out.GROUP == "TOTAL"
    sd = np.where(is_tot, fit.s_year,
                  np.sqrt(fit.s_year ** 2 + fit.s_team ** 2 + 1 / np.maximum(out.FORECAST, 1)))
    out["lo"] = out.FORECAST * np.exp(-q * sd)
    out["hi"] = out.FORECAST * np.exp(q * sd)
    return out


def leave_future_out_intervals(team: pd.DataFrame, level: float = 0.90, min_past: int = 2) -> pd.DataFrame:
    """Drift intervals for every origin that has at least ``min_past`` earlier origins.

    team : ORIGIN (sortable), GROUP, FORECAST, ACTUAL for one method (PCC).
    """
    origins = sorted(team.ORIGIN.unique())
    rows = []
    for j, o in enumerate(origins):
        if j < min_past:
            continue
        fit = fit_drift(team[team.ORIGIN.isin(origins[:j])])
        out = drift_interval(fit, team[team.ORIGIN == o], level)
        out["s_year"], out["s_team"], out["k"] = fit.s_year, fit.s_team, fit.k
        rows.append(out)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def coverage_table(iv: pd.DataFrame, level: float = 0.90) -> pd.DataFrame:
    """Coverage of groups and of the total, and mean interval score, per origin."""
    alpha = 1 - level
    iv = iv.assign(covered=(iv.ACTUAL >= iv.lo) & (iv.ACTUAL <= iv.hi),
                   IS=interval_score(iv.lo, iv.hi, iv.ACTUAL, alpha))
    g = iv[iv.GROUP != "TOTAL"]
    t = iv[iv.GROUP == "TOTAL"].set_index("ORIGIN")
    out = g.groupby("ORIGIN").agg(groups_covered=("covered", "sum"), n_groups=("covered", "size"),
                                  mean_IS_groups=("IS", "mean"))
    out["total_covered"] = t["covered"]
    out["IS_total"] = t["IS"]
    return out.reset_index()


# =============================================================================
# Covariate-shift diagnosis
# =============================================================================
def domain_auc(X_a: pd.DataFrame, X_b: pd.DataFrame, n_max: int = 100_000, seed: int = 2025) -> float:
    """Cross-validated AUC of a classifier separating year a from year b.

    0.5 = no detectable covariate shift; close to 1 = the years are easy to
    tell apart, so importance weights p(b|x)/p(a|x) are unreliable.
    """
    import xgboost as xgb
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import cross_val_predict

    rng = np.random.default_rng(seed)
    a = X_a.iloc[rng.choice(len(X_a), min(n_max, len(X_a)), replace=False)]
    b = X_b.iloc[rng.choice(len(X_b), min(n_max, len(X_b)), replace=False)]
    X = pd.concat([a, b], ignore_index=True)
    y = np.r_[np.zeros(len(a)), np.ones(len(b))]
    clf = xgb.XGBClassifier(n_estimators=200, max_depth=6, learning_rate=0.1,
                            tree_method="hist", n_jobs=-1, random_state=seed)
    p = cross_val_predict(clf, X, y, cv=3, method="predict_proba")[:, 1]
    return float(roc_auc_score(y, p))


# =============================================================================
# Workload translation
# =============================================================================
def workload_table(team: pd.DataFrame, iv_drift: pd.DataFrame | None = None,
                   methods=("3YR_MEAN", "NAIVE", "PCC"), hours_per_unit: float | None = None,
                   hours_per_day: float = 7.5) -> pd.DataFrame:
    """Shortfall (positives with no planned capacity) and surplus (planned
    capacity not used), summed over groups, per origin and planning rule.
    Same definitions as the workload table of the paper."""
    plans = team[(team.GROUP != "TOTAL") & team.METHOD.isin(methods)][["ORIGIN", "GROUP", "METHOD", "FORECAST", "ACTUAL"]]
    plans = plans.rename(columns={"FORECAST": "PLAN", "METHOD": "RULE"})
    if iv_drift is not None and len(iv_drift):
        hi = iv_drift[iv_drift.GROUP != "TOTAL"][["ORIGIN", "GROUP", "hi", "ACTUAL"]].rename(columns={"hi": "PLAN"})
        plans = pd.concat([plans, hi.assign(RULE="PCC, upper end of drift interval")], ignore_index=True)
    plans = plans.assign(short=np.maximum(plans.ACTUAL - plans.PLAN, 0), surplus=np.maximum(plans.PLAN - plans.ACTUAL, 0))
    out = plans.groupby(["ORIGIN", "RULE"]).agg(actual=("ACTUAL", "sum"), planned=("PLAN", "sum"),
                                                shortfall=("short", "sum"), surplus=("surplus", "sum"),
                                                groups_short_20pct=("short", lambda s: 0)).reset_index()
    out["groups_short_20pct"] = plans.assign(f=plans.ACTUAL > 1.2 * plans.PLAN).groupby(["ORIGIN", "RULE"]).f.sum().to_numpy()
    out["shortfall_pct"] = 100 * out.shortfall / out.actual
    out["misallocated_pct"] = 100 * (out.shortfall + out.surplus) / out.actual
    if hours_per_unit:
        out["shortfall_days"] = out.shortfall * hours_per_unit / hours_per_day
    return out
