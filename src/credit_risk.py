"""
Credit risk (probability of default) project.

Data: "Give Me Some Credit" (Kaggle): 150,000 borrowers, target = serious
delinquency (90+ days past due) within two years.

Run:  python src/credit_risk.py
Outputs go to outputs/ (metrics.json, tables, charts).
"""
import json
import os
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.calibration import calibration_curve
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score, roc_curve
from sklearn.model_selection import train_test_split

warnings.filterwarnings("ignore")
SEED = 42
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = os.path.join(ROOT, "outputs")
os.makedirs(OUT, exist_ok=True)

TARGET = "SeriousDlqin2yrs"
LATE_COLS = ["NumberOfTime30-59DaysPastDueNotWorse", "NumberOfTimes90DaysLate", "NumberOfTime60-89DaysPastDueNotWorse"]


# ---------------------------------------------------------------- 1. load + clean
def load():
    d = pd.read_csv(os.path.join(ROOT, "data", "cs-training.csv"), index_col=0)
    n0 = len(d)
    d = d[d["age"] >= 18].copy()  # one record has age 0
    dropped_age = n0 - len(d)
    # 96 and 98 in the "times late" columns are not real counts: they are a data-entry code.
    d["late_code_flag"] = (d[LATE_COLS] >= 96).any(axis=1).astype(int)
    for c in LATE_COLS:
        d.loc[d[c] >= 96, c] = np.nan
    return d, dropped_age


def fit_prep(train):
    """Learn imputation values and caps from the TRAINING data only, so nothing leaks from test."""
    p = {}
    p["late_median"] = {c: float(train[c].median()) for c in LATE_COLS}
    p["income_median"] = float(train["MonthlyIncome"].median())
    p["dep_median"] = float(train["NumberOfDependents"].median())
    p["util_cap"] = float(train["RevolvingUtilizationOfUnsecuredLines"].quantile(0.99))
    p["debt_cap"] = float(train["DebtRatio"].quantile(0.95))
    p["income_cap"] = float(train["MonthlyIncome"].quantile(0.99))
    p["open_cap"] = float(train["NumberOfOpenCreditLinesAndLoans"].quantile(0.99))
    p["re_cap"] = float(train["NumberRealEstateLoansOrLines"].quantile(0.99))
    p["late_cap"] = 10.0
    return p


def apply_prep(d, p):
    x = pd.DataFrame(index=d.index)
    x["income_missing"] = d["MonthlyIncome"].isna().astype(int)
    x["late_code_flag"] = d["late_code_flag"]
    x["age"] = d["age"]
    x["utilisation"] = d["RevolvingUtilizationOfUnsecuredLines"].clip(upper=p["util_cap"])
    # when income is missing DebtRatio is really a debt amount, so cap it hard
    x["debt_ratio"] = d["DebtRatio"].clip(upper=p["debt_cap"])
    x["monthly_income"] = d["MonthlyIncome"].fillna(p["income_median"]).clip(upper=p["income_cap"])
    x["open_lines"] = d["NumberOfOpenCreditLinesAndLoans"].clip(upper=p["open_cap"])
    x["real_estate_loans"] = d["NumberRealEstateLoansOrLines"].clip(upper=p["re_cap"])
    x["dependents"] = d["NumberOfDependents"].fillna(p["dep_median"])
    x["late_30_59"] = d[LATE_COLS[0]].fillna(p["late_median"][LATE_COLS[0]]).clip(upper=p["late_cap"])
    x["late_60_89"] = d[LATE_COLS[2]].fillna(p["late_median"][LATE_COLS[2]]).clip(upper=p["late_cap"])
    x["late_90_plus"] = d[LATE_COLS[1]].fillna(p["late_median"][LATE_COLS[1]]).clip(upper=p["late_cap"])
    x["total_late"] = x["late_30_59"] + x["late_60_89"] + x["late_90_plus"]
    return x


# ---------------------------------------------------------------- 2. metrics
def ks_stat(y, score):
    df = pd.DataFrame({"y": y, "s": score}).sort_values("s", ascending=False)
    cb = (df["y"] == 1).cumsum() / (df["y"] == 1).sum()
    cg = (df["y"] == 0).cumsum() / (df["y"] == 0).sum()
    return float((cb - cg).abs().max())


def evaluate(y, pd_hat):
    auc = roc_auc_score(y, pd_hat)
    return {"roc_auc": round(float(auc), 4), "gini": round(float(2 * auc - 1), 4),
            "ks": round(ks_stat(y, pd_hat), 4), "pr_auc": round(float(average_precision_score(y, pd_hat)), 4),
            "brier": round(float(brier_score_loss(y, pd_hat)), 4)}


# ---------------------------------------------------------------- 3. WoE scorecard
def make_bins(s, n=8):
    """Quantile bin edges learned on train. Few-valued columns keep their own values as bins."""
    if s.nunique() <= 12:
        vals = sorted(s.unique())
        edges = [-np.inf] + [(a + b) / 2 for a, b in zip(vals[:-1], vals[1:])] + [np.inf]
    else:
        edges = list(np.unique(np.quantile(s, np.linspace(0, 1, n + 1)[1:-1])))
        edges = [-np.inf] + edges + [np.inf]
    return edges


def woe_table(s, y, edges):
    b = pd.cut(s, edges, include_lowest=True)
    t = pd.DataFrame({"bin": b, "bad": y}).groupby("bin", observed=False)["bad"].agg(["count", "sum"])
    t.columns = ["n", "bad"]
    t["good"] = t["n"] - t["bad"]
    tot_bad, tot_good = t["bad"].sum(), t["good"].sum()
    # +0.5 smoothing so an empty cell never gives infinity
    t["pct_bad"] = (t["bad"] + 0.5) / (tot_bad + 0.5 * len(t))
    t["pct_good"] = (t["good"] + 0.5) / (tot_good + 0.5 * len(t))
    t["woe"] = np.log(t["pct_good"] / t["pct_bad"])
    t["iv"] = (t["pct_good"] - t["pct_bad"]) * t["woe"]
    t["bad_rate"] = t["bad"] / t["n"]
    return t


def main():
    d, dropped_age = load()
    y = d[TARGET].astype(int)
    tr_idx, te_idx = train_test_split(d.index, test_size=0.2, stratify=y, random_state=SEED)
    prep = fit_prep(d.loc[tr_idx])
    Xtr, Xte = apply_prep(d.loc[tr_idx], prep), apply_prep(d.loc[te_idx], prep)
    ytr, yte = y.loc[tr_idx], y.loc[te_idx]
    res = {"rows": int(len(d)), "dropped_age_under_18": int(dropped_age), "train_rows": int(len(Xtr)),
           "test_rows": int(len(Xte)), "default_rate": round(float(y.mean()), 4),
           "late_code_rows": int(d["late_code_flag"].sum()),
           "income_missing_pct": round(float(d["MonthlyIncome"].isna().mean() * 100), 1)}

    # ---- A. information value
    cont = [c for c in Xtr.columns if c not in ("income_missing", "late_code_flag")]
    bins, tables, iv = {}, {}, {}
    for c in cont:
        bins[c] = make_bins(Xtr[c])
        tables[c] = woe_table(Xtr[c], ytr, bins[c])
        iv[c] = float(tables[c]["iv"].sum())
    iv_s = pd.Series(iv).sort_values(ascending=False)
    iv_s.round(4).to_csv(os.path.join(OUT, "information_value.csv"), header=["iv"])
    res["information_value"] = {k: round(v, 4) for k, v in iv_s.items()}

    # keep predictive features, and drop total_late (it is the sum of three others already included)
    keep = [c for c in iv_s.index if iv_s[c] >= 0.02 and c != "total_late"]
    res["scorecard_features"] = keep

    def to_woe(X):
        W = pd.DataFrame(index=X.index)
        for c in keep:
            b = pd.cut(X[c], bins[c], include_lowest=True)
            W[c] = b.map(tables[c]["woe"].to_dict()).astype(float)
        return W

    Wtr, Wte = to_woe(Xtr), to_woe(Xte)

    # ---- B. models. All predict probability of default (PD).
    # target good=1 for the scorecard (WoE = ln(good/bad))
    sc = LogisticRegression(C=1.0, max_iter=1000)
    sc.fit(Wtr, 1 - ytr)
    pd_sc = 1 - sc.predict_proba(Wte)[:, 1]
    res["scorecard_coefficients"] = {c: round(float(v), 3) for c, v in zip(keep, sc.coef_[0])}

    # plain logistic regression on lightly transformed raw features (baseline)
    def raw_feats(X):
        R = X.copy()
        for c in ["utilisation", "debt_ratio", "monthly_income", "open_lines", "real_estate_loans", "dependents",
                  "late_30_59", "late_60_89", "late_90_plus", "total_late"]:
            R[c] = np.log1p(R[c])
        return R
    Rtr, Rte = raw_feats(Xtr), raw_feats(Xte)
    mu, sd = Rtr.mean(), Rtr.std().replace(0, 1)
    lr = LogisticRegression(max_iter=2000, C=1.0)
    lr.fit((Rtr - mu) / sd, ytr)
    pd_lr = lr.predict_proba((Rte - mu) / sd)[:, 1]

    # XGBoost with early stopping on a validation slice of the training data only
    Xa, Xv, ya, yv = train_test_split(Xtr, ytr, test_size=0.2, stratify=ytr, random_state=SEED)
    gb = xgb.XGBClassifier(n_estimators=2000, learning_rate=0.03, max_depth=4, min_child_weight=20,
                           subsample=0.8, colsample_bytree=0.8, reg_lambda=5, eval_metric="auc",
                           early_stopping_rounds=50, random_state=SEED, n_jobs=2)
    gb.fit(Xa, ya, eval_set=[(Xv, yv)], verbose=False)
    pd_gb = gb.predict_proba(Xte)[:, 1]
    res["xgboost_best_trees"] = int(gb.best_iteration + 1)

    res["metrics_test"] = {"logistic_regression": evaluate(yte, pd_lr),
                           "woe_scorecard": evaluate(yte, pd_sc),
                           "xgboost": evaluate(yte, pd_gb)}

    # ---- C. scorecard points: base 600 points at 50:1 good:bad odds, +20 points double the odds
    PDO, base, odds0 = 20, 600, 50
    factor = PDO / np.log(2)
    offset = base - factor * np.log(odds0)
    log_odds_good = np.log((1 - pd_sc) / pd_sc)
    score = offset + factor * log_odds_good
    res["score_range_test"] = [int(np.floor(score.min())), int(np.ceil(score.max()))]

    # ---- D. decile table (highest risk first) and approval trade-off
    dec = pd.DataFrame({"y": yte.values, "pd": pd_sc, "score": score})
    dec["risk_decile"] = pd.qcut(dec["pd"].rank(method="first", ascending=False), 10, labels=range(1, 11))
    dt = dec.groupby("risk_decile", observed=True).agg(n=("y", "size"), actual_default_rate=("y", "mean"),
                                                         mean_predicted_pd=("pd", "mean"),
                                                         min_score=("score", "min"), max_score=("score", "max")).round(4)
    dt.to_csv(os.path.join(OUT, "decile_table.csv"))
    ordered = dec.sort_values("score", ascending=False).reset_index(drop=True)
    rows = []
    for ap in [0.5, 0.6, 0.7, 0.8, 0.9, 1.0]:
        k = int(len(ordered) * ap)
        sub = ordered.iloc[:k]
        rows.append({"approve_top_pct": int(ap * 100), "score_cutoff": int(sub["score"].min()),
                     "bad_rate_in_approved": round(float(sub["y"].mean()), 4),
                     "defaults_avoided_pct": round(float(1 - sub["y"].sum() / ordered["y"].sum()), 4)})
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "approval_tradeoff.csv"), index=False)
    res["approval_tradeoff"] = rows

    # ---- E. charts
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    for name, p_ in [("Logistic regression", pd_lr), ("WoE scorecard", pd_sc), ("XGBoost", pd_gb)]:
        f, t, _ = roc_curve(yte, p_)
        ax.plot(f, t, label=f"{name} (AUC {roc_auc_score(yte, p_):.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=0.8)
    ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate"); ax.set_title("ROC curves (held-out test set)")
    ax.legend(frameon=False, loc="lower right"); fig.tight_layout(); fig.savefig(os.path.join(OUT, "roc.png"), dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    for name, p_ in [("WoE scorecard", pd_sc), ("XGBoost", pd_gb)]:
        fr, mp = calibration_curve(yte, p_, n_bins=10, strategy="quantile")
        ax.plot(mp, fr, marker="o", label=name)
    ax.plot([0, 0.6], [0, 0.6], "k--", lw=0.8)
    ax.set_xlabel("Predicted default probability"); ax.set_ylabel("Actual default rate")
    ax.set_title("Calibration: do predicted risks match reality?"); ax.legend(frameon=False)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "calibration.png"), dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.8, 4.2))
    ax.hist(dec.loc[dec.y == 0, "score"], bins=40, alpha=0.65, density=True, label="Repaid")
    ax.hist(dec.loc[dec.y == 1, "score"], bins=40, alpha=0.65, density=True, label="Defaulted")
    ax.set_xlabel("Scorecard points (higher = safer)"); ax.set_ylabel("Share of borrowers")
    ax.set_title("Score separates repaid from defaulted borrowers"); ax.legend(frameon=False)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "score_distribution.png"), dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.8, 4.2))
    ax.bar(dt.index.astype(str), dt["actual_default_rate"] * 100, color="#1F3864")
    ax.set_xlabel("Risk decile (1 = riskiest 10%)"); ax.set_ylabel("Actual default rate (%)")
    ax.set_title("Default rate by risk decile (test set)")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "decile_default_rate.png"), dpi=150); plt.close(fig)

    imp = pd.Series(gb.get_booster().get_score(importance_type="gain")).sort_values()
    fig, ax = plt.subplots(figsize=(6, 4.2))
    ax.barh(imp.index, imp.values, color="#1F3864")
    ax.set_xlabel("Average gain"); ax.set_title("XGBoost feature importance")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "xgb_importance.png"), dpi=150); plt.close(fig)

    top = iv_s.index[0]
    tb = tables[top].reset_index()
    fig, ax = plt.subplots(figsize=(6.2, 4.0))
    ax.bar(range(len(tb)), tb["bad_rate"] * 100, color="#1F3864")
    ax.set_xticks(range(len(tb))); ax.set_xticklabels([str(b) for b in tb["bin"]], rotation=45, ha="right", fontsize=7)
    ax.set_ylabel("Default rate (%)"); ax.set_title(f"Default rate by bin: {top} (strongest feature by IV)")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "top_feature_bins.png"), dpi=150); plt.close(fig)
    tables[top].round(4).to_csv(os.path.join(OUT, f"woe_bins_{top}.csv"))

    # points per bin for the final scorecard
    n_feat = len(keep)
    pts = []
    for c, coef in zip(keep, sc.coef_[0]):
        t = tables[c].reset_index()
        for _, r in t.iterrows():
            pts.append({"feature": c, "bin": str(r["bin"]), "default_rate": round(float(r["bad_rate"]), 4),
                        "points": round(float((coef * r["woe"] + sc.intercept_[0] / n_feat) * factor + offset / n_feat), 1)})
    pd.DataFrame(pts).to_csv(os.path.join(OUT, "scorecard_points.csv"), index=False)

    with open(os.path.join(OUT, "metrics.json"), "w") as f:
        json.dump(res, f, indent=2)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
