"""Publication-quality static chart generator for the SCF 2025 retail investing study.

Generates high-resolution PNG figures in assets/ using consistent styling,
clean typography, and reproducible 5-implicate Rubin-pooled estimates.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FixedLocator, FuncFormatter, PercentFormatter
from sklearn.metrics import precision_recall_curve, roc_curve

from src.data_prep import DEFAULT_PROCESSED_PATH, get_equity_sample, load_processed_data
from src.modeling import (
    evaluate_equity_models,
    evaluate_risk_model,
    fit_pooled_logit,
    fit_pooled_ols,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ASSETS_DIR = PROJECT_ROOT / "assets"

COLOR_MALE = "#1f5a8a"
COLOR_FEMALE = "#d97736"
COLOR_SIG = "#1f5a8a"
COLOR_NONSIG = "#9aa5b1"
COLOR_ACCENT = "#c0392b"


def _set_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": "#cbd2d9",
            "axes.grid": True,
            "grid.color": "#e4e7eb",
            "grid.linestyle": "--",
            "grid.alpha": 0.7,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "font.size": 10,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
        }
    )


def plot_demographic_equity_gaps(equity_imp1: pd.DataFrame, out_path: Path) -> None:
    """2x2 panel comparing Male vs. Female average equity share across demographics."""
    _set_style()
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5), sharey=True)
    panels = [
        ("age_group", "By Age Group"),
        ("education_label", "By Education Level"),
        ("employment_label", "By Employment Status"),
        ("income_group", "By Annual Income Bracket"),
    ]

    for ax, (col, title) in zip(axes.flat, panels):
        tbl = (
            equity_imp1.groupby([col, "sex_label"], observed=True)["equity_share"]
            .mean()
            .unstack("sex_label")
            .reindex(columns=["Male", "Female"])
        )
        x = np.arange(len(tbl.index))
        width = 0.36
        bars_m = ax.bar(x - width / 2, tbl["Male"], width, label="Male", color=COLOR_MALE)
        bars_f = ax.bar(x + width / 2, tbl["Female"], width, label="Female", color=COLOR_FEMALE)

        for bars in (bars_m, bars_f):
            for bar in bars:
                h = bar.get_height()
                if pd.notna(h):
                    ax.text(
                        bar.get_x() + bar.get_width() / 2,
                        h + 0.012,
                        f"{h * 100:.1f}%",
                        ha="center",
                        va="bottom",
                        fontsize=8.5,
                        color="#334e68",
                    )

        ax.set_title(title)
        ax.set_xticks(x)
        ax.set_xticklabels(
            [str(lbl).replace("$", r"\$") for lbl in tbl.index],
            rotation=12 if col == "education_label" else 0,
            ha="right" if col == "education_label" else "center",
            fontsize=9,
        )
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=1.0, decimals=0))
        ax.set_ylim(0, 0.62)
        ax.set_axisbelow(True)

    axes[0, 0].set_ylabel("Mean Equity Share of Financial Assets")
    axes[1, 0].set_ylabel("Mean Equity Share of Financial Assets")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.945),
        ncol=2,
        frameon=False,
        fontsize=10.5,
    )
    fig.suptitle(
        "Unpartnered Household Equity Allocation by Gender and Demographic Segment (2025 SCF)",
        fontsize=13.5,
        fontweight="bold",
        y=0.985,
    )
    fig.text(
        0.5,
        0.01,
        f"Source: Federal Reserve 2025 SCF (Unpartnered households with positive financial assets, n = {len(equity_imp1):,}, Implicate 1 unweighted).",
        ha="center",
        fontsize=8.5,
        color="#627d98",
    )
    plt.tight_layout(rect=[0, 0.03, 1, 0.91])
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def plot_risk_odds_ratios(pooled_risk: pd.DataFrame, out_path: Path) -> None:
    """Horizontal forest plot of 5-implicate Rubin-pooled Odds Ratios for YESFINRISK."""
    _set_style()
    df = pooled_risk.loc[pooled_risk["variable"] != "const"].copy()
    df = df.iloc[::-1].reset_index(drop=True)

    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    y_pos = np.arange(len(df))

    for i, row in df.iterrows():
        sig = row["p_value"] < 0.05
        color = COLOR_SIG if sig else COLOR_NONSIG
        ax.plot([row["or_ci_low"], row["or_ci_high"]], [i, i], color=color, linewidth=2.2)
        ax.scatter(row["odds_ratio"], i, color=color, s=65, zorder=3)
        p_txt = "p < 0.001" if row["p_value"] < 0.001 else f"p = {row['p_value']:.3f}"
        ax.text(
            row["or_ci_high"] * 1.05,
            i,
            f"OR = {row['odds_ratio']:.2f} ({p_txt})",
            va="center",
            fontsize=8.8,
            color="#102a43" if sig else "#627d98",
            fontweight="bold" if sig else "normal",
            bbox=dict(facecolor="white", edgecolor="none", pad=1.2, alpha=0.88),
        )

    ax.axvline(1.0, color=COLOR_ACCENT, linestyle="--", linewidth=1.3, label="No Effect (OR = 1.0)")
    ax.set_xscale("log")
    ax.xaxis.set_major_locator(FixedLocator([0.25, 0.5, 1.0, 2.0, 4.0]))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}x"))
    ax.xaxis.set_minor_locator(FixedLocator([]))
    ax.set_yticks(y_pos)
    ax.set_yticklabels(df["label"], fontsize=9.5)
    ax.set_xlabel("Odds Ratio (Log Scale, 95% Confidence Interval)")
    ax.set_title("Substantial Financial Risk Tolerance (5-Implicate Pooled Logit)", fontsize=11.5)
    ax.set_xlim(0.20, max(df["or_ci_high"].max() * 2.4, 6.5))
    ax.legend(loc="upper right", frameon=True, facecolor="white")
    ax.set_axisbelow(True)

    fig.text(
        0.5,
        0.01,
        "Blue markers indicate p < 0.05. Pooled across all 5 SCF implicates via Rubin's Rules (n = 1,647 unpartnered households, log-income spec).",
        ha="center",
        fontsize=8.3,
        color="#627d98",
    )
    plt.tight_layout(rect=[0, 0.04, 1, 1])
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def plot_hurdle_effects(
    pooled_part1: pd.DataFrame,
    pooled_part2: pd.DataFrame,
    out_path: Path,
) -> None:
    """Two-panel comparison: Part 1 Equity Participation (OR) vs Part 2 Intensity (pp)."""
    _set_style()
    p1 = pooled_part1.loc[pooled_part1["variable"] != "const"].iloc[::-1].reset_index(drop=True)
    p2 = pooled_part2.loc[pooled_part2["variable"] != "const"].iloc[::-1].reset_index(drop=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.6), sharey=True)
    y_pos = np.arange(len(p1))

    # Left: Part 1 Odds Ratios
    for i, row in p1.iterrows():
        sig = row["p_value"] < 0.05
        color = COLOR_SIG if sig else COLOR_NONSIG
        ax1.plot([row["or_ci_low"], row["or_ci_high"]], [i, i], color=color, linewidth=2.2)
        ax1.scatter(row["odds_ratio"], i, color=color, s=60, zorder=3)
        ax1.text(
            row["or_ci_high"] * 1.06,
            i,
            f"{row['odds_ratio']:.2f}x",
            va="center",
            fontsize=8.5,
            color="#102a43" if sig else "#627d98",
            fontweight="bold" if sig else "normal",
        )
    ax1.axvline(1.0, color=COLOR_ACCENT, linestyle="--", linewidth=1.2)
    ax1.set_xscale("log")
    ax1.xaxis.set_major_locator(FixedLocator([0.5, 1.0, 2.0, 5.0, 10.0]))
    ax1.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}x"))
    ax1.xaxis.set_minor_locator(FixedLocator([]))
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(p1["label"], fontsize=9.5)
    ax1.set_xlabel("Odds Ratio (Log Scale, 95% CI)")
    ax1.set_title("Part 1: Equity Market Participation (EQUITY > 0)")
    ax1.set_xlim(0.35, p1["or_ci_high"].max() * 1.75)

    # Right: Part 2 Percentage-point effects
    for i, row in p2.iterrows():
        sig = row["p_value"] < 0.05
        color = COLOR_FEMALE if sig else COLOR_NONSIG
        c_pp = row["coef"] * 100
        lo_pp = row["ci_low"] * 100
        hi_pp = row["ci_high"] * 100
        ax2.plot([lo_pp, hi_pp], [i, i], color=color, linewidth=2.2)
        ax2.scatter(c_pp, i, color=color, s=60, zorder=3)
        ax2.text(
            hi_pp + 1.0,
            i,
            f"{c_pp:+.1f} pp",
            va="center",
            fontsize=8.5,
            color="#102a43" if sig else "#627d98",
            fontweight="bold" if sig else "normal",
        )
    ax2.axvline(0.0, color=COLOR_ACCENT, linestyle="--", linewidth=1.2)
    ax2.set_xlabel("Percentage-Point Change in Equity Share (95% CI)")
    ax2.set_title("Part 2: Equity Share Among Investors (EQUITY > 0)")
    ax2.set_xlim(p2["ci_low"].min() * 100 - 4, p2["ci_high"].max() * 100 + 9)

    fig.suptitle(
        "Two-Part Hurdle Model: Separating Market Entry from Portfolio Allocation (5-Implicate Pooled)",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )
    fig.text(
        0.5,
        0.01,
        "Colored markers indicate p < 0.05 (robust SEs pooled across 5 SCF implicates via Rubin's Rules; unweighted, log-income spec).",
        ha="center",
        fontsize=8.5,
        color="#627d98",
    )
    plt.tight_layout(rect=[0, 0.04, 1, 0.93])
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def plot_model_diagnostics(
    risk_eval,
    equity_eval,
    out_path: Path,
) -> None:
    """Two-panel validation figure: Risk ROC/PR performance and OLS vs Hurdle predictions."""
    _set_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.2))

    # Left: ROC & PR curves for Risk Tolerance
    fpr, tpr, _ = roc_curve(risk_eval.y_valid, risk_eval.y_prob)
    prec, rec, _ = precision_recall_curve(risk_eval.y_valid, risk_eval.y_prob)
    ax1.plot(
        fpr,
        tpr,
        color=COLOR_MALE,
        linewidth=2.2,
        label=f"ROC Curve (Holdout AUC = {risk_eval.metrics['roc_auc']:.3f}, 5-Fold CV = {risk_eval.metrics['cv_roc_auc']:.3f})",
    )
    ax1.plot(
        rec,
        prec,
        color=COLOR_FEMALE,
        linewidth=2.2,
        linestyle="-.",
        label=f"PR Curve (Holdout AP = {risk_eval.metrics['pr_auc']:.3f}, 5-Fold CV = {risk_eval.metrics['cv_pr_auc']:.3f})",
    )
    ax1.plot([0, 1], [0, 1], color="#9aa5b1", linestyle="--", linewidth=1.2, label="Random ROC (0.50)")
    ax1.axhline(
        risk_eval.metrics["positive_rate"],
        color=COLOR_ACCENT,
        linestyle=":",
        linewidth=1.2,
        label=f"Base Rate ({risk_eval.metrics['positive_rate']*100:.2f}%)",
    )
    ax1.set_title("Risk Tolerance Validation: ROC & Precision-Recall")
    ax1.set_xlabel("False Positive Rate (ROC) / Recall (PR)")
    ax1.set_ylabel("True Positive Rate (ROC) / Precision (PR)")
    ax1.legend(loc="upper left", fontsize=8.3, frameon=True, facecolor="white", framealpha=0.92)
    ax1.set_xlim(-0.02, 1.02)
    ax1.set_ylim(-0.02, 1.02)

    # Right: OLS vs Hurdle Predicted vs Actual distribution (highlighting negative OLS predictions)
    ax2.scatter(
        equity_eval.ols_pred,
        equity_eval.y_valid - equity_eval.ols_pred,
        alpha=0.35,
        s=22,
        color=COLOR_NONSIG,
        label=f"OLS (Valid R² = {equity_eval.ols_metrics['valid_r2']:.3f}, Out-of-bounds: {equity_eval.ols_metrics['pct_out_of_bounds']:.1f}%)",
    )
    ax2.scatter(
        equity_eval.hurdle_pred,
        equity_eval.y_valid - equity_eval.hurdle_pred,
        alpha=0.45,
        s=22,
        color=COLOR_MALE,
        label=f"Two-Part Hurdle (Valid R² = {equity_eval.hurdle_metrics['valid_r2']:.3f}, Out-of-bounds: 0.0%)",
    )
    ax2.axhline(0, color=COLOR_ACCENT, linestyle="--", linewidth=1.2)
    ax2.axvline(0, color="#627d98", linestyle=":", linewidth=1.1)
    ax2.set_title("Equity Share Validation: Residuals vs. Predicted Share")
    ax2.set_xlabel("Predicted Equity Share")
    ax2.set_ylabel("Residual (Actual - Predicted)")
    ax2.legend(loc="upper right", fontsize=8.5, frameon=True, facecolor="white")

    fig.suptitle(
        "Out-of-Sample Validation Diagnostics (60/40 Stratified Split, Implicate 1)",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def generate_all_charts(processed_path: Path = DEFAULT_PROCESSED_PATH) -> None:
    """Run all models and export high-resolution PNG charts to assets/."""
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    df_all = load_processed_data(processed_path)
    df_imp1 = df_all.loc[df_all["implicate"] == 1].copy()

    eq_all = get_equity_sample(df_all)
    eq_imp1 = get_equity_sample(df_imp1)
    inv_all = eq_all.loc[eq_all["has_equity"] == 1].copy()

    pooled_risk = fit_pooled_logit(df_all, "YESFINRISK", income_spec="log_income", weighted=False)
    pooled_part1 = fit_pooled_logit(eq_all, "has_equity", income_spec="log_income", weighted=False)
    pooled_part2, _ = fit_pooled_ols(inv_all, "equity_share", income_spec="log_income", weighted=False)

    risk_eval = evaluate_risk_model(df_imp1, income_spec="log_income")
    equity_eval = evaluate_equity_models(eq_imp1, income_spec="log_income")

    plot_demographic_equity_gaps(eq_imp1, ASSETS_DIR / "01_demographic_equity_gaps.png")
    plot_risk_odds_ratios(pooled_risk, ASSETS_DIR / "02_risk_tolerance_odds_ratios.png")
    plot_hurdle_effects(pooled_part1, pooled_part2, ASSETS_DIR / "03_equity_hurdle_effects.png")
    plot_model_diagnostics(risk_eval, equity_eval, ASSETS_DIR / "04_model_diagnostics.png")
    print(f"Generated 4 charts in {ASSETS_DIR}")


if __name__ == "__main__":
    generate_all_charts()
