"""Interactive Streamlit dashboard for the 2025 SCF Retail Investing Gap study."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_prep import EDUCATION_LABELS, get_equity_sample, load_processed_data
from src.modeling import (
    evaluate_equity_models,
    evaluate_risk_model,
    fit_pooled_logit,
    fit_pooled_ols,
    weighted_mean,
)

COLOR_MALE = "#1f5a8a"
COLOR_FEMALE = "#d97736"

st.set_page_config(
    page_title="Retail Investing Gap | 2025 SCF Analytics",
    page_icon="📊",
    layout="wide",
)


@st.cache_data
def get_data():
    df_all = load_processed_data()
    df_imp1 = df_all.loc[df_all["implicate"] == 1].copy()
    eq_all = get_equity_sample(df_all)
    eq_imp1 = get_equity_sample(df_imp1)
    inv_all = eq_all.loc[eq_all["has_equity"] == 1].copy()
    return df_all, df_imp1, eq_all, eq_imp1, inv_all


@st.cache_data
def get_models(income_spec: str, weighted: bool):
    df_all, df_imp1, eq_all, eq_imp1, inv_all = get_data()
    risk_tbl = fit_pooled_logit(df_all, "YESFINRISK", income_spec=income_spec, weighted=weighted)
    ols_tbl, ols_meta = fit_pooled_ols(eq_all, "equity_share", income_spec=income_spec, weighted=weighted)
    p1_tbl = fit_pooled_logit(eq_all, "has_equity", income_spec=income_spec, weighted=weighted)
    p2_tbl, p2_meta = fit_pooled_ols(inv_all, "equity_share", income_spec=income_spec, weighted=weighted)
    risk_eval = evaluate_risk_model(df_imp1, income_spec=income_spec)
    eq_eval = evaluate_equity_models(eq_imp1, income_spec=income_spec)
    return risk_tbl, ols_tbl, ols_meta, p1_tbl, p2_tbl, p2_meta, risk_eval, eq_eval


def _stat_by_sex(df: pd.DataFrame, col: str, weighted: bool) -> dict[str, float]:
    out = {}
    for sex in ("Male", "Female"):
        sub = df.loc[df["sex_label"] == sex]
        if len(sub) == 0:
            out[sex] = np.nan
        elif weighted:
            out[sex] = weighted_mean(sub[col], sub["WGT"])
        else:
            out[sex] = float(sub[col].mean())
    return out


def _forest_plot(df: pd.DataFrame, is_logit: bool, title: str) -> go.Figure:
    sub = df.loc[df["variable"] != "const"].iloc[::-1].copy()
    fig = go.Figure()

    if is_logit:
        x_val = sub["odds_ratio"]
        err_minus = sub["odds_ratio"] - sub["or_ci_low"]
        err_plus = sub["or_ci_high"] - sub["odds_ratio"]
        ref_x = 1.0
        x_label = "Odds Ratio (95% CI, log scale)"
    else:
        x_val = sub["coef"] * 100
        err_minus = (sub["coef"] - sub["ci_low"]) * 100
        err_plus = (sub["ci_high"] - sub["coef"]) * 100
        ref_x = 0.0
        x_label = "Percentage-Point Effect (95% CI)"

    colors = [COLOR_MALE if p < 0.05 else "#9aa5b1" for p in sub["p_value"]]

    fig.add_trace(
        go.Scatter(
            x=x_val,
            y=sub["label"],
            mode="markers",
            marker=dict(size=10, color=colors),
            error_x=dict(
                type="data",
                symmetric=False,
                array=err_plus,
                arrayminus=err_minus,
                color="#486581",
                thickness=1.8,
            ),
            hovertemplate="%{y}<br>Estimate: %{x:.3f}<extra></extra>",
        )
    )
    fig.add_vline(x=ref_x, line_dash="dash", line_color="#c0392b")
    if is_logit:
        fig.update_xaxes(type="log")
    fig.update_layout(
        title=title,
        xaxis_title=x_label,
        yaxis_title="",
        height=390,
        margin=dict(l=10, r=20, t=45, b=40),
        template="plotly_white",
    )
    return fig


def main() -> None:
    df_all, df_imp1, eq_all, eq_imp1, inv_all = get_data()

    st.title("Closing the Retail Investing Gap")
    st.caption(
        "Demographic Drivers of Financial Risk Tolerance and Equity Allocation Among Unpartnered U.S. Households "
        "(Federal Reserve 2025 Survey of Consumer Finances)"
    )

    with st.sidebar:
        st.header("Analysis Controls")
        weight_mode = st.radio(
            "Estimation Basis",
            options=["Unweighted Sample", "SCF Survey-Weighted (WGT)"],
            index=0,
            help="Toggle between unweighted household observations and SCF population-weighted estimates.",
        )
        weighted = weight_mode.startswith("SCF")

        income_mode = st.radio(
            "Income Specification",
            options=["Log Income: log(1 + $)", "Linear Income ($10k)"],
            index=0,
            help="Log income addresses extreme right skew in SCF income (up to $106.7M).",
        )
        income_spec = "log_income" if income_mode.startswith("Log") else "income_10k"

        st.divider()
        st.subheader("Segment Explorer Filters")
        sel_ages = st.multiselect(
            "Age Group",
            options=list(df_imp1["age_group"].cat.categories),
            default=list(df_imp1["age_group"].cat.categories),
        )
        sel_edu = st.multiselect(
            "Education Level",
            options=list(df_imp1["education_label"].cat.categories),
            default=list(df_imp1["education_label"].cat.categories),
        )
        sel_emp = st.multiselect(
            "Employment Status",
            options=["Working", "Not Working"],
            default=["Working", "Not Working"],
        )

    risk_tbl, ols_tbl, ols_meta, p1_tbl, p2_tbl, p2_meta, risk_eval, eq_eval = get_models(
        income_spec, weighted
    )

    tab_overview, tab_segments, tab_models, tab_sim = st.tabs(
        ["Executive Overview", "Segment Explorer", "Model Insights", "Household Simulator"]
    )

    # --- TAB 1: EXECUTIVE OVERVIEW ---
    with tab_overview:
        risk_rates = _stat_by_sex(df_imp1, "YESFINRISK", weighted)
        part_rates = _stat_by_sex(eq_imp1, "has_equity", weighted)
        share_rates = _stat_by_sex(eq_imp1, "equity_share", weighted)
        inv_share_rates = _stat_by_sex(
            eq_imp1.loc[eq_imp1["has_equity"] == 1], "equity_share", weighted
        )

        female_share = (
            weighted_mean(df_imp1["female"], df_imp1["WGT"])
            if weighted
            else float(df_imp1["female"].mean())
        )
        c1, c2, c3, c4 = st.columns(4)
        c1.metric(
            "Unpartnered Sample",
            f"{len(df_imp1):,}",
            f"{female_share*100:.1f}% Female ({'weighted' if weighted else 'unweighted'})",
        )
        c2.metric(
            "Substantial Risk Tolerance",
            f"{risk_rates['Female']*100:.1f}% F vs {risk_rates['Male']*100:.1f}% M",
            f"{(risk_rates['Female'] - risk_rates['Male'])*100:+.1f} pp gap",
        )
        c3.metric(
            "Equity Participation (FIN > 0)",
            f"{part_rates['Female']*100:.1f}% F vs {part_rates['Male']*100:.1f}% M",
            f"{(part_rates['Female'] - part_rates['Male'])*100:+.1f} pp gap",
        )
        c4.metric(
            "Mean Equity Share (All FIN > 0)",
            f"{share_rates['Female']*100:.1f}% F vs {share_rates['Male']*100:.1f}% M",
            f"{(share_rates['Female'] - share_rates['Male'])*100:+.1f} pp gap",
        )

        comp_df = pd.DataFrame(
            [
                {"Metric": "Willing to Take Substantial Risk", "Gender": "Male", "Value": risk_rates["Male"] * 100},
                {"Metric": "Willing to Take Substantial Risk", "Gender": "Female", "Value": risk_rates["Female"] * 100},
                {"Metric": "Equity Market Participation", "Gender": "Male", "Value": part_rates["Male"] * 100},
                {"Metric": "Equity Market Participation", "Gender": "Female", "Value": part_rates["Female"] * 100},
                {"Metric": "Mean Equity Share (All FIN > 0)", "Gender": "Male", "Value": share_rates["Male"] * 100},
                {"Metric": "Mean Equity Share (All FIN > 0)", "Gender": "Female", "Value": share_rates["Female"] * 100},
                {"Metric": "Equity Share Among Investors", "Gender": "Male", "Value": inv_share_rates["Male"] * 100},
                {"Metric": "Equity Share Among Investors", "Gender": "Female", "Value": inv_share_rates["Female"] * 100},
            ]
        )
        fig_ov = px.bar(
            comp_df,
            x="Metric",
            y="Value",
            color="Gender",
            barmode="group",
            text=comp_df["Value"].map(lambda v: f"{v:.1f}%"),
            color_discrete_map={"Male": COLOR_MALE, "Female": COLOR_FEMALE},
            title=f"Headline Gender Comparison Across Investing Outcomes ({weight_mode})",
            template="plotly_white",
        )
        fig_ov.update_traces(textposition="outside")
        fig_ov.update_layout(yaxis_title="Percentage (%)", xaxis_title="", height=430)
        st.plotly_chart(fig_ov, width="stretch")

        st.markdown(
            """
            **Key Takeaways for Wealth & Retirement Teams**
            - **The equity gap is largely a market-entry gap:** Once unpartnered households enter the equity market (`EQUITY > 0`), average equity allocations converge substantially. Onboarding and first-investment friction matter more than post-entry allocation behavior.
            - **Education and income dominate allocation:** Holding a bachelor's degree or higher and earning higher log-income are the largest positive predictors of equity participation.
            - **Demographics alone cannot profile individuals:** Even with statistically significant group differences, out-of-sample predictive accuracy is modest—advisors should assess individual goals, liquidity, and risk capacity directly.
            """
        )

    # --- TAB 2: SEGMENT EXPLORER ---
    with tab_segments:
        filt = eq_imp1.loc[
            eq_imp1["age_group"].isin(sel_ages)
            & eq_imp1["education_label"].isin(sel_edu)
            & eq_imp1["employment_label"].isin(sel_emp)
        ].copy()

        st.write(f"Showing **{len(filt):,}** unpartnered households with positive financial assets.")
        if len(filt) < 10:
            st.warning("Select broader filters to view segment comparisons.")
        else:
            dim = st.selectbox(
                "Group By Dimension",
                options=["education_label", "age_group", "income_group", "employment_label"],
                format_func=lambda c: {
                    "education_label": "Education Level",
                    "age_group": "Age Group",
                    "income_group": "Income Bracket",
                    "employment_label": "Employment Status",
                }[c],
            )
            outcome_choice = st.radio(
                "Outcome Metric",
                options=["equity_share", "has_equity", "YESFINRISK"],
                format_func=lambda c: {
                    "equity_share": "Mean Equity Share (%)",
                    "has_equity": "Equity Participation Rate (%)",
                    "YESFINRISK": "Substantial Risk Tolerance (%)",
                }[c],
                horizontal=True,
            )

            rows = []
            for (grp, sex), sub in filt.groupby([dim, "sex_label"], observed=True):
                val = weighted_mean(sub[outcome_choice], sub["WGT"]) if weighted else float(sub[outcome_choice].mean())
                rows.append({"Segment": str(grp), "Gender": sex, "Rate": val * 100, "Count": len(sub)})
            seg_df = pd.DataFrame(rows)

            fig_seg = px.bar(
                seg_df,
                x="Segment",
                y="Rate",
                color="Gender",
                barmode="group",
                text=seg_df["Rate"].map(lambda v: f"{v:.1f}%"),
                hover_data=["Count"],
                color_discrete_map={"Male": COLOR_MALE, "Female": COLOR_FEMALE},
                template="plotly_white",
            )
            fig_seg.update_traces(textposition="outside")
            fig_seg.update_layout(yaxis_title="Percentage (%)", xaxis_title="", height=430)
            st.plotly_chart(fig_seg, width="stretch")

            st.dataframe(
                seg_df.pivot(index="Segment", columns="Gender", values=["Rate", "Count"]).round(1),
                width="stretch",
            )

    # --- TAB 3: MODEL INSIGHTS ---
    with tab_models:
        st.markdown(
            f"All explanatory models below are pooled across **all 5 SCF implicates via Rubin's Rules** "
            f"with robust standard errors (HC0 for logistic models, HC3 for OLS/WLS; **{weight_mode}**, **{income_mode}**)."
        )

        m_choice = st.selectbox(
            "Select Model to Inspect",
            options=[
                "Model 1: Substantial Risk Tolerance (Logistic Regression)",
                "Model 2: Overall Equity Share (OLS)",
                "Model 3A: Hurdle Part 1 — Equity Participation (Logistic Regression)",
                "Model 3B: Hurdle Part 2 — Conditional Equity Share Among Investors (OLS)",
            ],
        )

        if m_choice.startswith("Model 1"):
            st.plotly_chart(_forest_plot(risk_tbl, True, m_choice), width="stretch")
            st.dataframe(
                risk_tbl[["label", "coef", "se", "odds_ratio", "or_ci_low", "or_ci_high", "p_value"]].round(4),
                width="stretch",
                hide_index=True,
            )
            st.caption(
                f"Predictive Validation (Unweighted, Implicate 1): 5-Fold CV ROC-AUC = {risk_eval.metrics['cv_roc_auc']:.3f}, "
                f"5-Fold CV PR-AUC = {risk_eval.metrics['cv_pr_auc']:.3f} | "
                f"60/40 Holdout ROC-AUC = {risk_eval.metrics['roc_auc']:.3f}, Log Loss = {risk_eval.metrics['log_loss']:.4f}."
            )
        elif m_choice.startswith("Model 2"):
            st.plotly_chart(_forest_plot(ols_tbl, False, m_choice), width="stretch")
            st.dataframe(
                ols_tbl[["label", "coef", "se", "ci_low", "ci_high", "p_value"]].round(4),
                width="stretch",
                hide_index=True,
            )
            st.caption(
                f"Pooled Mean R² = {ols_meta['mean_r2']:.3f} | 60/40 Holdout Validation (Unweighted, Implicate 1): "
                f"OLS R² = {eq_eval.ols_metrics['valid_r2']:.3f} vs. Hurdle R² = {eq_eval.hurdle_metrics['valid_r2']:.3f} "
                f"(OLS out-of-bounds predictions: {eq_eval.ols_metrics['pct_out_of_bounds']:.1f}% vs. Hurdle: 0.0%)."
            )
        elif m_choice.startswith("Model 3A"):
            st.plotly_chart(_forest_plot(p1_tbl, True, m_choice), width="stretch")
            st.dataframe(
                p1_tbl[["label", "coef", "se", "odds_ratio", "or_ci_low", "or_ci_high", "p_value"]].round(4),
                width="stretch",
                hide_index=True,
            )
            st.caption(f"60/40 Holdout Validation (Unweighted, Implicate 1): Participation ROC-AUC = {eq_eval.part1_auc:.3f}.")
        else:
            st.plotly_chart(_forest_plot(p2_tbl, False, m_choice), width="stretch")
            st.dataframe(
                p2_tbl[["label", "coef", "se", "ci_low", "ci_high", "p_value"]].round(4),
                width="stretch",
                hide_index=True,
            )
            st.caption(f"Pooled Mean R² (conditional on EQUITY > 0) = {p2_meta['mean_r2']:.3f}.")

    # --- TAB 4: HOUSEHOLD PROFILE SIMULATOR ---
    with tab_sim:
        st.markdown(
            "Estimate group-level expected outcomes from the 5-implicate pooled models for a hypothetical unpartnered household."
        )
        col1, col2, col3 = st.columns(3)
        with col1:
            sim_sex = st.radio("Reference Person Gender", ["Male", "Female"], horizontal=True)
            sim_age = st.slider("Age", min_value=20, max_value=85, value=45)
        with col2:
            sim_edu = st.selectbox(
                "Education Level",
                options=list(EDUCATION_LABELS.keys()),
                index=3,
                format_func=lambda k: EDUCATION_LABELS[k],
            )
            sim_emp = st.radio("Employment Status", ["Working", "Not Working"], horizontal=True)
        with col3:
            sim_inc = st.number_input(
                "Annual Household Income ($)",
                min_value=0,
                max_value=1_000_000,
                value=65_000,
                step=5_000,
            )

        x_vec = {
            "const": 1.0,
            "female": 1.0 if sim_sex == "Female" else 0.0,
            "AGE": float(sim_age),
            "LF": 1.0 if sim_emp == "Working" else 0.0,
            "log_income": float(np.log1p(sim_inc)),
            "income_10k": float(sim_inc / 10_000.0),
            "EDCL_2": 1.0 if sim_edu == 2 else 0.0,
            "EDCL_3": 1.0 if sim_edu == 3 else 0.0,
            "EDCL_4": 1.0 if sim_edu == 4 else 0.0,
        }

        def _linear_pred(tbl: pd.DataFrame) -> float:
            return float(sum(row["coef"] * x_vec[row["variable"]] for _, row in tbl.iterrows()))

        p_risk = 1.0 / (1.0 + np.exp(-_linear_pred(risk_tbl)))
        p_part = 1.0 / (1.0 + np.exp(-_linear_pred(p1_tbl)))
        cond_share = float(np.clip(_linear_pred(p2_tbl), 0.0, 1.0))
        expected_share = p_part * cond_share

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("P(Substantial Risk Tolerance)", f"{p_risk*100:.1f}%")
        m2.metric("P(Holds Any Equities)", f"{p_part*100:.1f}%")
        m3.metric("Expected Share (If Invested)", f"{cond_share*100:.1f}%")
        m4.metric("Overall Expected Equity Share", f"{expected_share*100:.1f}%")

        st.info(
            "Note: These estimates reflect demographic averages from observational survey data. "
            "Because individual financial behavior varies widely within every demographic group, "
            "demographic predictions should never be used to stereotype or auto-assign individual portfolios."
        )


if __name__ == "__main__":
    main()
