# Closing the Retail Investing Gap: Risk Tolerance & Equity Allocation in the 2025 SCF

Retail wealth platforms, financial advisors, and retirement plan providers frequently observe lower equity participation among female-headed households, yet raw averages conflate differences in income, education, labor force status, and market entry. Using the **Federal Reserve 2025 Survey of Consumer Finances (SCF)**, this project analyzes **1,647 unpartnered U.S. households** (pooled across all five SCF multiple-imputation implicates) to separate demographic drivers of **financial risk tolerance** from **equity market participation** and **portfolio allocation intensity**.

## Live Demo & Visual Preview

- **Interactive Dashboard:** Launch locally with `streamlit run app/dashboard.py` *(or deploy to Streamlit Community Cloud and replace this line with your live URL)*.

![Demographic Equity Gaps](assets/01_demographic_equity_gaps.png)

## Key Business Insights & Recommendations

1. **The gender equity gap is primarily a market-entry gap, not a post-entry allocation gap.**
   Among unpartnered households with positive financial assets (`n = 1,608`), **55.5%** hold zero equities. In the two-part hurdle model, female-headed households have **23.5% lower odds** of holding any equities (unweighted `OR = 0.765, p = 0.043`; **28.9% lower odds** SCF survey-weighted, `OR = 0.711, p = 0.011`). However, **conditional on entering the equity market**, the gender difference in equity share disappears statistically (`-4.6 pp, p = 0.144` unweighted; `-2.1 pp, p = 0.578` survey-weighted).
   *Recommendation:* Retail investment platforms should prioritize reducing first-investment friction (auto-enrollment, low-minimum diversified index defaults, and beginner onboarding) rather than assuming female investors want conservative portfolios once invested.

2. **Log-income and college attainment dominate equity participation.**
   Raw SCF income spans `$0` to `$106.7M` (median `$50,324`), masking income effects under linear scaling (`R² = 0.172, p = 0.248`). Modeling `log(1 + INCOME)` raises pooled OLS `R²` to **23.7%** and reveals income (`OR = 3.49` unweighted / `4.39` weighted, `p < 0.001`) and holding a bachelor's degree or higher (`OR = 8.30` unweighted / `8.89` weighted, `p < 0.001`) as the strongest predictors of stock market participation (`Part 1 Validation ROC-AUC = 0.834`).
   *Recommendation:* Financial education and retirement-access initiatives will have the highest leverage among non-college-educated and lower-to-middle-income unpartnered workers.

3. **Willingness to take substantial financial risk is rare (3.95%) and differs by gender, but demographics alone cannot profile individual clients.**
   Female reference persons have **52.7% lower odds** of reporting willingness to take substantial financial risk (`OR = 0.473, 95% CI [0.281, 0.796], p = 0.0048` unweighted; `OR = 0.573, p = 0.074` survey-weighted). Yet out-of-sample discrimination using demographics alone is weak (`5-fold CV ROC-AUC = 0.594`, `PR-AUC = 0.055` vs. `0.040` base rate), and a default `0.50` threshold predicts zero positives despite `96.05%` accuracy.
   *Recommendation:* Advisors should never use demographic shortcuts to infer risk tolerance. Individual liquidity needs, time horizon, and structured risk questionnaires must drive portfolio recommendations.

4. **A two-part hurdle structure outperforms single-stage OLS on bounded zero-inflated portfolio shares.**
   Single-stage OLS predicts negative equity shares for `3.3%` of validation households due to the mass of zero-equity households. Combining a participation logit (`Part 1`) with a conditional investor OLS (`Part 2`) keeps all predictions strictly within `[0, 1]`, lowers validation MAE (`0.209` vs. `0.216`), and improves validation `R²` (`0.269` vs. `0.258`).

![Two-Part Hurdle Model Effects](assets/03_equity_hurdle_effects.png)

## Methodology & Model Summary

All explanatory regressions are estimated across **all five SCF multiple-imputation implicates** and combined using **Rubin's Rules**, with robust standard errors (`HC0` for logistic models, `HC3` for OLS/WLS) and side-by-side **unweighted vs. SCF survey-weighted (`WGT`)** sensitivity checks. See [docs/methodology.md](docs/methodology.md) and [docs/data_dictionary.md](docs/data_dictionary.md) for full statistical details.

| Model | Outcome | Sample (Mean N) | Key Gender Effect (Unweighted) | Key Gender Effect (SCF Weighted) | Validation Summary (Implicate 1) |
| :--- | :--- | :---: | :--- | :--- | :--- |
| **Model 1: Logit (HC0)** | Substantial Risk Tolerance (`YESFINRISK`) | 1,647 | `OR = 0.473` (`p = 0.005`) | `OR = 0.573` (`p = 0.074`) | 5-Fold CV ROC-AUC = `0.594`, PR-AUC = `0.055` |
| **Model 2: OLS (HC3)** | Overall Equity Share (`EQUITY / FIN`) | 1,608.6 | `-5.0 pp` (`p = 0.007`) | `-4.2 pp` (`p = 0.044`) | Pooled `R² = 0.237`, Valid `R² = 0.258`, MAE = `0.216` |
| **Model 3A: Hurdle Part 1 (HC0)** | Equity Participation (`EQUITY > 0`) | 1,608.6 | `OR = 0.765` (`p = 0.043`) | `OR = 0.711` (`p = 0.011`) | Holdout ROC-AUC = `0.834` |
| **Model 3B: Hurdle Part 2 (HC3)** | Conditional Equity Share (`EQUITY > 0`) | 712.0 | `-4.6 pp` (`p = 0.144`, n.s.) | `-2.1 pp` (`p = 0.578`, n.s.) | Combined Hurdle Valid `R² = 0.269`, MAE = `0.209` |

<details>
<summary>View Risk Tolerance Odds Ratios & Validation Diagnostics Charts</summary>

![Risk Tolerance Odds Ratios](assets/02_risk_tolerance_odds_ratios.png)

![Validation Diagnostics](assets/04_model_diagnostics.png)

</details>

## Tech Stack & Project Structure

- **Data & Modeling:** `python 3.12`, `pandas`, `numpy`, `scipy`, `statsmodels`, `scikit-learn`
- **Visualization & App:** `matplotlib`, `seaborn`, `plotly`, `streamlit`, `jupyter`

```text
├── app/
│   └── dashboard.py                 # Interactive Streamlit + Plotly app
├── assets/                          # High-resolution static charts
├── data/
│   └── processed/
│       └── scf_2025_unpartnered.csv # Lightweight 5-implicate analysis extract (1,647 households)
├── docs/
│   ├── data_dictionary.md           # SCF variable definitions and engineered features
│   └── methodology.md               # Rubin's Rules, survey weighting, hurdle model & limitations
├── notebooks/
│   └── 01_analysis_walkthrough.ipynb # Clean, executed end-to-end walkthrough
├── src/
│   ├── data_prep.py                 # Raw SCF filtering & feature engineering
│   ├── modeling.py                  # Pooled Logit/OLS, Hurdle model & validation metrics
│   ├── visualization.py             # Reproducible static figure generation
│   └── run_analysis.py              # CLI entrypoint for full tables & charts
├── requirements.txt
└── README.md
```

## How to Run Locally

```bash
# 1. Clone the repository and create a virtual environment
python -m venv .venv

# Windows (PowerShell)
.\.venv\Scripts\Activate.ps1
# macOS / Linux
source .venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Reproduce all pooled regression tables, validation metrics, and static charts
python -m src.run_analysis

# 4. Launch the interactive Streamlit dashboard
streamlit run app/dashboard.py
```

*Optional — Rebuild the processed dataset from the raw Federal Reserve extract:* Download the 2025 SCF Summary Extract CSV (`SCFP2025.csv`) from the [Federal Reserve SCF page](https://www.federalreserve.gov/econres/scfindex.htm), place it in `data/raw/SCFP2025.csv`, and run:

```bash
python -m src.data_prep
```
