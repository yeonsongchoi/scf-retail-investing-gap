"""Statistical modeling and validation for risk tolerance and equity allocation.

Implements:
1. Rubin's Rules pooling across all 5 SCF multiple-imputation implicates.
2. Unweighted and SCF survey-weighted (normalized WGT) estimation.
3. Logistic regression for substantial financial risk tolerance (YESFINRISK).
4. OLS with HC3 robust standard errors for equity share (EQUITY / FIN).
5. Two-Part (Hurdle) model separating equity participation (extensive margin)
   from allocation intensity conditional on participation (intensive margin).
6. Out-of-sample validation metrics including PR-AUC and threshold trade-offs.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Literal, Tuple

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from statsmodels.stats.outliers_influence import variance_inflation_factor

RANDOM_STATE = 42

FEATURE_LABELS = {
    "const": "Intercept",
    "female": "Female (vs. Male)",
    "AGE": "Age (per year)",
    "LF": "Working (vs. Not Working)",
    "log_income": "Log Income: log(1 + $)",
    "income_10k": "Income ($10k units)",
    "EDCL_2": "High School / GED (vs. No Diploma)",
    "EDCL_3": "Some College / Assoc. (vs. No Diploma)",
    "EDCL_4": "Bachelor's+ (vs. No Diploma)",
}


def build_design_matrix(
    df: pd.DataFrame,
    income_spec: Literal["log_income", "income_10k"] = "log_income",
    add_constant: bool = True,
) -> pd.DataFrame:
    """Build the standardized regression design matrix with consistent column ordering."""
    X = pd.DataFrame(index=df.index)
    X["female"] = df["female"].astype(float)
    X["AGE"] = df["AGE"].astype(float)
    X["LF"] = df["LF"].astype(float)
    X[income_spec] = df[income_spec].astype(float)
    X["EDCL_2"] = (df["EDCL"] == 2).astype(float)
    X["EDCL_3"] = (df["EDCL"] == 3).astype(float)
    X["EDCL_4"] = (df["EDCL"] == 4).astype(float)
    if add_constant:
        X = sm.add_constant(X, has_constant="add")
    return X


def _normalized_weights(df: pd.DataFrame) -> np.ndarray:
    """Normalize SCF weights to mean 1 so effective sample size equals observed n."""
    w = df["WGT"].to_numpy(dtype=float)
    return w / np.mean(w)


def _fit_single_logit(
    df: pd.DataFrame,
    outcome_col: str,
    income_spec: Literal["log_income", "income_10k"] = "log_income",
    weighted: bool = False,
):
    """Fit Binomial GLM (logit link) with Huber-White (HC0) robust standard errors.

    Uses HC0 rather than HC3 to remain numerically stable under extreme income values
    where fitted probabilities approach 1.0.
    """
    X = build_design_matrix(df, income_spec=income_spec, add_constant=True)
    y = df[outcome_col].astype(float)
    if weighted:
        weights = _normalized_weights(df)
        model = sm.GLM(y, X, family=sm.families.Binomial(), freq_weights=weights)
    else:
        model = sm.GLM(y, X, family=sm.families.Binomial())
    res = model.fit(cov_type="HC0")
    if np.isnan(res.bse).any():
        # Fallback to classical MLE covariance if extreme linear income causes p -> 1
        res = model.fit()
    return res


def _fit_single_ols(
    df: pd.DataFrame,
    outcome_col: str,
    income_spec: Literal["log_income", "income_10k"] = "log_income",
    weighted: bool = False,
):
    """Fit OLS or WLS with HC3 robust standard errors."""
    X = build_design_matrix(df, income_spec=income_spec, add_constant=True)
    y = df[outcome_col].astype(float)
    if weighted:
        weights = _normalized_weights(df)
        model = sm.WLS(y, X, weights=weights)
    else:
        model = sm.OLS(y, X)
    return model.fit(cov_type="HC3")


def pool_rubin_rules(
    fits: List,
    is_logit: bool = False,
) -> pd.DataFrame:
    """Combine parameter estimates and standard errors across m implicates via Rubin's Rules.

    Parameters
    ----------
    fits : list of statsmodels results
        One fitted model per implicate (m = 5 for SCF).
    is_logit : bool
        If True, also compute Odds Ratios and 95% CIs on the exponentiated scale.
    """
    m = len(fits)
    params_mat = pd.concat([f.params for f in fits], axis=1)
    se_mat = pd.concat([f.bse for f in fits], axis=1)

    q_bar = params_mat.mean(axis=1)
    u_bar = (se_mat ** 2).mean(axis=1)
    b_var = params_mat.var(axis=1, ddof=1) if m > 1 else pd.Series(0.0, index=q_bar.index)

    total_var = u_bar + (1.0 + 1.0 / m) * b_var
    pooled_se = np.sqrt(total_var)

    # Classic Rubin degrees of freedom (handles B = 0 cleanly)
    with np.errstate(divide="ignore", invalid="ignore"):
        r_ratio = ((1.0 + 1.0 / m) * b_var) / u_bar
        df_rubin = (m - 1) * (1.0 + 1.0 / r_ratio) ** 2
    df_rubin = df_rubin.replace([np.inf, -np.inf], np.nan).fillna(1e6)

    t_stat = q_bar / pooled_se
    p_val = 2.0 * stats.t.sf(np.abs(t_stat), df=df_rubin)
    t_crit = stats.t.ppf(0.975, df=df_rubin)

    ci_low = q_bar - t_crit * pooled_se
    ci_high = q_bar + t_crit * pooled_se

    out = pd.DataFrame(
        {
            "variable": q_bar.index,
            "label": [FEATURE_LABELS.get(v, v) for v in q_bar.index],
            "coef": q_bar.values,
            "se": pooled_se.values,
            "t_stat": t_stat.values,
            "p_value": p_val,
            "ci_low": ci_low.values,
            "ci_high": ci_high.values,
        }
    )

    if is_logit:
        out["odds_ratio"] = np.exp(out["coef"])
        out["or_ci_low"] = np.exp(out["ci_low"])
        out["or_ci_high"] = np.exp(out["ci_high"])

    return out


def fit_pooled_logit(
    df_all_implicates: pd.DataFrame,
    outcome_col: str,
    income_spec: Literal["log_income", "income_10k"] = "log_income",
    weighted: bool = False,
) -> pd.DataFrame:
    """Fit logistic regression across all 5 implicates and pool via Rubin's Rules."""
    fits = []
    for imp in sorted(df_all_implicates["implicate"].unique()):
        sub = df_all_implicates.loc[df_all_implicates["implicate"] == imp]
        fits.append(_fit_single_logit(sub, outcome_col, income_spec=income_spec, weighted=weighted))
    return pool_rubin_rules(fits, is_logit=True)


def fit_pooled_ols(
    df_all_implicates: pd.DataFrame,
    outcome_col: str = "equity_share",
    income_spec: Literal["log_income", "income_10k"] = "log_income",
    weighted: bool = False,
) -> Tuple[pd.DataFrame, Dict[str, float]]:
    """Fit OLS/WLS across all 5 implicates and pool via Rubin's Rules."""
    fits = []
    for imp in sorted(df_all_implicates["implicate"].unique()):
        sub = df_all_implicates.loc[df_all_implicates["implicate"] == imp]
        fits.append(_fit_single_ols(sub, outcome_col, income_spec=income_spec, weighted=weighted))
    pooled = pool_rubin_rules(fits, is_logit=False)
    meta = {
        "mean_r2": float(np.mean([f.rsquared for f in fits])),
        "mean_adj_r2": float(np.mean([f.rsquared_adj for f in fits])),
        "mean_n": float(np.mean([f.nobs for f in fits])),
    }
    return pooled, meta


def compute_vif(
    df_imp1: pd.DataFrame,
    income_spec: Literal["log_income", "income_10k"] = "log_income",
) -> pd.DataFrame:
    """Compute Variance Inflation Factors (VIF) on the predictor matrix."""
    X = build_design_matrix(df_imp1, income_spec=income_spec, add_constant=True)
    vifs = [variance_inflation_factor(X.values, i) for i in range(X.shape[1])]
    return pd.DataFrame({"variable": X.columns, "vif": vifs})


@dataclass
class RiskValidationResult:
    metrics: Dict[str, float]
    threshold_table: pd.DataFrame
    y_valid: np.ndarray
    y_prob: np.ndarray
    cm_default: np.ndarray
    cm_youden: np.ndarray
    youden_threshold: float


def evaluate_risk_model(
    df_imp1: pd.DataFrame,
    income_spec: Literal["log_income", "income_10k"] = "log_income",
    test_size: float = 0.40,
    random_state: int = RANDOM_STATE,
) -> RiskValidationResult:
    """Evaluate logistic regression for YESFINRISK on a stratified 60/40 holdout split."""
    X = build_design_matrix(df_imp1, income_spec=income_spec, add_constant=False)
    y = df_imp1["YESFINRISK"].astype(int).to_numpy()

    X_train, X_valid, y_train, y_valid = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    clf = LogisticRegression(solver="lbfgs", max_iter=1000)
    clf.fit(X_train, y_train)

    # 5-fold stratified CV on full Implicate 1 for low-variance rare-event AUC/PR-AUC
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)
    cv_prob = cross_val_predict(
        LogisticRegression(solver="lbfgs", max_iter=1000),
        X,
        y,
        cv=cv,
        method="predict_proba",
    )[:, 1]

    y_prob = clf.predict_proba(X_valid)[:, 1]
    y_pred_default = (y_prob >= 0.50).astype(int)

    # Optimal Youden's J threshold computed strictly on training set to avoid leakage
    train_prob = clf.predict_proba(X_train)[:, 1]
    fpr_tr, tpr_tr, thr_tr = roc_curve(y_train, train_prob)
    youden_idx = int(np.argmax(tpr_tr - fpr_tr))
    youden_thr = float(thr_tr[youden_idx])
    y_pred_youden = (y_prob >= youden_thr).astype(int)

    rows = []
    for label, thr in [
        ("Default (0.50)", 0.50),
        (f"Base Rate ({y_train.mean():.3f})", float(y_train.mean())),
        (f"Train Youden-J ({youden_thr:.3f})", youden_thr),
    ]:
        preds = (y_prob >= thr).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_valid, preds).ravel()
        rows.append(
            {
                "threshold_label": label,
                "threshold": thr,
                "accuracy": float((tp + tn) / len(y_valid)),
                "precision": float(precision_score(y_valid, preds, zero_division=0)),
                "recall": float(recall_score(y_valid, preds, zero_division=0)),
                "specificity": float(tn / (tn + fp)),
                "f1": float(f1_score(y_valid, preds, zero_division=0)),
                "predicted_positives": int(preds.sum()),
            }
        )

    metrics = {
        "n_train": int(len(y_train)),
        "n_valid": int(len(y_valid)),
        "positive_rate": float(y.mean()),
        "roc_auc": float(roc_auc_score(y_valid, y_prob)),
        "pr_auc": float(average_precision_score(y_valid, y_prob)),
        "cv_roc_auc": float(roc_auc_score(y, cv_prob)),
        "cv_pr_auc": float(average_precision_score(y, cv_prob)),
        "log_loss": float(log_loss(y_valid, y_prob)),
        "brier_score": float(brier_score_loss(y_valid, y_prob)),
        "default_accuracy": float((y_pred_default == y_valid).mean()),
        "default_recall": float(recall_score(y_valid, y_pred_default, zero_division=0)),
        "youden_recall": float(recall_score(y_valid, y_pred_youden, zero_division=0)),
        "youden_specificity": float(
            confusion_matrix(y_valid, y_pred_youden).ravel()[0]
            / (confusion_matrix(y_valid, y_pred_youden).ravel()[0]
               + confusion_matrix(y_valid, y_pred_youden).ravel()[1])
        ),
    }

    return RiskValidationResult(
        metrics=metrics,
        threshold_table=pd.DataFrame(rows),
        y_valid=y_valid,
        y_prob=y_prob,
        cm_default=confusion_matrix(y_valid, y_pred_default),
        cm_youden=confusion_matrix(y_valid, y_pred_youden),
        youden_threshold=youden_thr,
    )


@dataclass
class EquityValidationResult:
    ols_metrics: Dict[str, float]
    hurdle_metrics: Dict[str, float]
    part1_auc: float
    y_valid: np.ndarray
    ols_pred: np.ndarray
    hurdle_pred: np.ndarray


def evaluate_equity_models(
    equity_imp1: pd.DataFrame,
    income_spec: Literal["log_income", "income_10k"] = "log_income",
    test_size: float = 0.40,
    random_state: int = RANDOM_STATE,
) -> EquityValidationResult:
    """Compare single-stage OLS against the Two-Part Hurdle model on a 60/40 holdout split."""
    X = build_design_matrix(equity_imp1, income_spec=income_spec, add_constant=False)
    y = equity_imp1["equity_share"].to_numpy(dtype=float)
    y_part = (y > 0).astype(int)

    X_train, X_valid, y_train, y_valid, yp_train, yp_valid = train_test_split(
        X, y, y_part, test_size=test_size, random_state=random_state, stratify=y_part
    )

    # Single-stage OLS
    ols = LinearRegression()
    ols.fit(X_train, y_train)
    ols_train_pred = ols.predict(X_train)
    ols_valid_pred = ols.predict(X_valid)

    # Two-Part Hurdle Model:
    # Part 1: Logistic regression for equity participation (EQUITY > 0)
    part1 = LogisticRegression(solver="lbfgs", max_iter=1000)
    part1.fit(X_train, yp_train)
    p_invest_valid = part1.predict_proba(X_valid)[:, 1]
    p_invest_train = part1.predict_proba(X_train)[:, 1]

    # Part 2: OLS on positive-equity investors (EQUITY > 0)
    pos_mask_tr = yp_train == 1
    part2 = LinearRegression()
    part2.fit(X_train.loc[pos_mask_tr], y_train[pos_mask_tr])
    cond_share_valid = np.clip(part2.predict(X_valid), 0.0, 1.0)
    cond_share_train = np.clip(part2.predict(X_train), 0.0, 1.0)

    hurdle_valid_pred = p_invest_valid * cond_share_valid
    hurdle_train_pred = p_invest_train * cond_share_train

    def _reg_metrics(y_true, y_hat, y_tr, y_tr_hat) -> Dict[str, float]:
        return {
            "train_mae": float(mean_absolute_error(y_tr, y_tr_hat)),
            "train_rmse": float(np.sqrt(mean_squared_error(y_tr, y_tr_hat))),
            "train_r2": float(r2_score(y_tr, y_tr_hat)),
            "valid_mae": float(mean_absolute_error(y_true, y_hat)),
            "valid_rmse": float(np.sqrt(mean_squared_error(y_true, y_hat))),
            "valid_r2": float(r2_score(y_true, y_hat)),
            "pct_out_of_bounds": float(((y_hat < 0) | (y_hat > 1)).mean() * 100.0),
        }

    return EquityValidationResult(
        ols_metrics=_reg_metrics(y_valid, ols_valid_pred, y_train, ols_train_pred),
        hurdle_metrics=_reg_metrics(y_valid, hurdle_valid_pred, y_train, hurdle_train_pred),
        part1_auc=float(roc_auc_score(yp_valid, p_invest_valid)),
        y_valid=y_valid,
        ols_pred=ols_valid_pred,
        hurdle_pred=hurdle_valid_pred,
    )


def weighted_mean(values: pd.Series, weights: pd.Series) -> float:
    """Compute weighted mean safely ignoring NaN values."""
    mask = values.notna() & weights.notna()
    return float(np.average(values[mask], weights=weights[mask]))
