"""End-to-end analysis runner for the 2025 SCF retail investing gap study.

Prints summary statistics, 5-implicate Rubin-pooled regression tables (unweighted
and survey-weighted, log-income and linear-income), VIF diagnostics, holdout
validation metrics, and generates all static charts in assets/.
"""

from __future__ import annotations

import json
from pathlib import Path

from src.data_prep import DEFAULT_PROCESSED_PATH, get_equity_sample, load_processed_data
from src.modeling import (
    compute_vif,
    evaluate_equity_models,
    evaluate_risk_model,
    fit_pooled_logit,
    fit_pooled_ols,
    weighted_mean,
)
from src.visualization import generate_all_charts

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def run_summary(processed_path: Path = DEFAULT_PROCESSED_PATH) -> dict:
    df_all = load_processed_data(processed_path)
    df1 = df_all.loc[df_all["implicate"] == 1].copy()
    eq_all = get_equity_sample(df_all)
    eq1 = get_equity_sample(df1)
    inv_all = eq_all.loc[eq_all["has_equity"] == 1].copy()
    inv1 = eq1.loc[eq1["has_equity"] == 1].copy()

    print("=== SAMPLE DESCRIPTIVES (IMPLICATE 1) ===")
    print(
        f"Unpartnered households: n={len(df1):,} | "
        f"Female={df1['female'].mean()*100:.2f}% | "
        f"Mean Age={df1['AGE'].mean():.2f} | "
        f"Median Income=${df1['INCOME'].median():,.0f} | "
        f"Max Income=${df1['INCOME'].max():,.0f}"
    )
    print(
        f"Equity sample (FIN > 0): n={len(eq1):,} | "
        f"Zero-equity share={(eq1['has_equity'] == 0).mean()*100:.2f}% | "
        f"Equity investors: n={len(inv1):,}"
    )

    for w_flag, label in [(False, "UNWEIGHTED"), (True, "SCF SURVEY-WEIGHTED")]:
        print(f"\n--- Headline Outcomes ({label}) ---")
        for sex in ("Male", "Female"):
            s_all = df1.loc[df1["sex_label"] == sex]
            s_eq = eq1.loc[eq1["sex_label"] == sex]
            s_inv = inv1.loc[inv1["sex_label"] == sex]
            r = weighted_mean(s_all["YESFINRISK"], s_all["WGT"]) if w_flag else float(s_all["YESFINRISK"].mean())
            p = weighted_mean(s_eq["has_equity"], s_eq["WGT"]) if w_flag else float(s_eq["has_equity"].mean())
            sh = weighted_mean(s_eq["equity_share"], s_eq["WGT"]) if w_flag else float(s_eq["equity_share"].mean())
            ish = weighted_mean(s_inv["equity_share"], s_inv["WGT"]) if w_flag else float(s_inv["equity_share"].mean())
            print(
                f"  {sex:6s}: Risk={r*100:.2f}% | Participation={p*100:.2f}% | "
                f"EquityShare(All)={sh*100:.2f}% | EquityShare(Investors)={ish*100:.2f}%"
            )

    for inc_spec in ("log_income", "income_10k"):
        for w_flag in (False, True):
            tag = f"{inc_spec} | {'WEIGHTED' if w_flag else 'UNWEIGHTED'}"
            print(f"\n=== MODEL 1: RISK TOLERANCE ({tag}) ===")
            r_tbl = fit_pooled_logit(df_all, "YESFINRISK", income_spec=inc_spec, weighted=w_flag)
            print(r_tbl[["variable", "coef", "odds_ratio", "or_ci_low", "or_ci_high", "p_value"]].round(4).to_string(index=False))

            print(f"\n=== MODEL 2: OLS EQUITY SHARE ({tag}) ===")
            o_tbl, o_meta = fit_pooled_ols(eq_all, "equity_share", income_spec=inc_spec, weighted=w_flag)
            print(f"Mean R2={o_meta['mean_r2']:.4f}, Adj R2={o_meta['mean_adj_r2']:.4f}, Mean N={o_meta['mean_n']:.1f}")
            print(o_tbl[["variable", "coef", "ci_low", "ci_high", "p_value"]].round(4).to_string(index=False))

            print(f"\n=== MODEL 3A: HURDLE PART 1 PARTICIPATION ({tag}) ===")
            p1_tbl = fit_pooled_logit(eq_all, "has_equity", income_spec=inc_spec, weighted=w_flag)
            print(p1_tbl[["variable", "coef", "odds_ratio", "or_ci_low", "or_ci_high", "p_value"]].round(4).to_string(index=False))

            print(f"\n=== MODEL 3B: HURDLE PART 2 INTENSITY ({tag}) ===")
            p2_tbl, p2_meta = fit_pooled_ols(inv_all, "equity_share", income_spec=inc_spec, weighted=w_flag)
            print(f"Mean R2={p2_meta['mean_r2']:.4f}, Adj R2={p2_meta['mean_adj_r2']:.4f}, Mean N={p2_meta['mean_n']:.1f}")
            print(p2_tbl[["variable", "coef", "ci_low", "ci_high", "p_value"]].round(4).to_string(index=False))

    print("\n=== VIF (log_income, Implicate 1 Equity Sample) ===")
    print(compute_vif(eq1, "log_income").round(2).to_string(index=False))

    print("\n=== 60/40 HOLDOUT VALIDATION (log_income, Implicate 1) ===")
    re = evaluate_risk_model(df1, "log_income")
    print("Risk Tolerance Metrics:", json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in re.metrics.items()}))
    print(re.threshold_table.round(4).to_string(index=False))

    ee = evaluate_equity_models(eq1, "log_income")
    print("OLS Validation:", json.dumps({k: round(v, 4) for k, v in ee.ols_metrics.items()}))
    print("Hurdle Validation:", json.dumps({k: round(v, 4) for k, v in ee.hurdle_metrics.items()}))
    print(f"Hurdle Part 1 (Participation) Validation ROC-AUC: {ee.part1_auc:.4f}")

    generate_all_charts(processed_path)
    return {"risk_eval": re.metrics, "ols_eval": ee.ols_metrics, "hurdle_eval": ee.hurdle_metrics}


if __name__ == "__main__":
    run_summary()
