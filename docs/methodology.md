# Methodology, Robustness Checks & Limitations

## 1. Sample Scope
We restrict the 2025 Survey of Consumer Finances (SCF) to **unpartnered households (`MARRIED == 2`)** so that the sex of the household reference person (`HHSEX`) unambiguously corresponds to the individual making financial decisions (`n = 1,647` unique households). In married or partnered households, SCF assigns `HHSEX` by convention rather than identifying the primary investor, which would confound gender-based inference.

For equity allocation models, we further restrict to households with **positive financial assets (`FIN > 0`)** and valid equity shares within `[0, 1]` (mean `n = 1,608.6` across implicates; `n = 1,608` in Implicate 1). All valid `[0, 1]` equity allocations are retained across both EDA and modeling; bounded portfolio shares of 80%–100% represent legitimate equity-focused investors and are not removed via IQR filtering.

## 2. Handling Multiple Imputation (Rubin's Rules)
The Federal Reserve imputes missing SCF survey responses five times, producing five complete datasets ("implicates") per household. Analyzing a single implicate ignores imputation uncertainty, while stacking all five implicates naively treats dependent copies as independent observations and artificially shrinks standard errors.

We fit every explanatory model separately on each implicate ($m = 5$) and combine the estimates using **Rubin's Rules**:

$$\bar{Q} = \frac{1}{m}\sum_{k=1}^{m}\hat{Q}_k, \qquad \bar{U} = \frac{1}{m}\sum_{k=1}^{m}\text{SE}_k^2, \qquad B = \frac{1}{m-1}\sum_{k=1}^{m}(\hat{Q}_k - \bar{Q})^2$$

$$T = \bar{U} + \left(1 + \frac{1}{m}\right)B, \qquad \text{SE}_{\text{pooled}} = \sqrt{T}$$

Two-sided $p$-values and 95% confidence intervals are computed from the $t$-distribution using Rubin's degrees of freedom.

## 3. Survey Weights Sensitivity (`WGT`)
Because the SCF uses a dual-frame design that oversamples wealthy households, unweighted estimates reflect the sample composition whereas weighted estimates represent the U.S. unpartnered household population. We report **both unweighted and SCF survey-weighted results** (normalizing `WGT` to mean `1.0` so effective sample size equals observed $n$).
- **Consistency:** Both unweighted and weighted models confirm the same core story: female-headed households have significantly lower equity participation (`OR = 0.765` unweighted, `0.711` weighted), while the gender gap conditional on investing is statistically indistinguishable from zero (`p = 0.144` unweighted, `p = 0.578` weighted).
- **Nuance:** In the rare-event risk tolerance model (`YESFINRISK`), the female odds ratio remains strongly negative under survey weighting (`OR = 0.573`) but widens slightly above the 5% threshold (`p = 0.074`) due to smaller effective counts in weighted tail strata.

## 4. Functional Form: Why `log(1 + INCOME)` Replaces Linear Income
Unpartnered SCF household income is severely right-skewed (median `$50,324`, 75th percentile `$88,324`, maximum `$106,728,649`). Under a linear income specification (`income_10k`), extreme upper-tail observations flatten the estimated slope (`p = 0.248` in OLS) and cap pooled `R²` at `0.172`. Replacing linear income with `log(1 + INCOME)` captures diminishing marginal effects of income on portfolio allocation, improves pooled `R²` from **17.2% to 23.7%**, and confirms income as a highly significant predictor of both equity entry and allocation intensity (`p < 0.001`).

## 5. Two-Part (Hurdle) Model vs. Single-Stage OLS
Because **55.5%** of unpartnered households with financial assets hold **0% equities**, single-stage OLS violates homoscedasticity and predicts impossible negative shares (`3.3%` of validation households). To model the zero-inflated `[0, 1]` outcome cleanly without opaque black-box algorithms, we estimate a **Two-Part Hurdle Model**:
- **Part 1 (Extensive Margin):** Logistic regression estimating $P(\text{EQUITY} > 0 \mid X)$.
- **Part 2 (Intensive Margin):** OLS with HC3 robust standard errors estimating $E[\text{EQUITY} / \text{FIN} \mid \text{EQUITY} > 0, X]$.
- **Combined Expected Share:** $\widehat{E}[Y \mid X] = \hat{P}(\text{EQUITY} > 0 \mid X) \times \widehat{E}[Y \mid \text{EQUITY} > 0, X]$.

On a 60/40 stratified holdout split (Implicate 1, `random_state = 42`), the hurdle model achieves `Part 1 ROC-AUC = 0.834`, reduces overall MAE (`0.209` vs. `0.216`), improves `R²` (`0.269` vs. `0.258`), and produces **0.0%** out-of-bounds predictions.

## 6. Predictive Evaluation & Class Imbalance
Only `3.95%` of unpartnered households report willingness to take substantial financial risk (`YESFINRISK == 1`). At the default `0.50` probability cutoff, accuracy is a misleading `96.05%` with `0.0%` recall. Because a single 40% holdout contains only 26 positive cases, single-split ROC-AUC (`0.509`) has high sampling variance; we therefore emphasize **5-fold stratified CV ROC-AUC (`0.594`)** and **PR-AUC (`0.055` vs. `0.040` base rate)** alongside holdout **Log Loss (`0.170`)** and **Brier Score (`0.038`)**. All classification thresholds (such as Youden's J) are selected strictly on the training set to prevent leakage. Predictive validation models use `scikit-learn`'s `LogisticRegression` with default L2 regularization (`lbfgs`) for numerical stability, whereas explanatory inference uses unpenalized `statsmodels` Binomial GLM with Huber-White (`HC0`) robust standard errors.

## 7. Multicollinearity Check
All Variance Inflation Factors (VIF) in the log-income specification lie between `1.02` (`female`) and `3.23` (`EDCL_4`), well below standard concern thresholds (`5`–`10`).

## 8. Limitations
1. **Observational Design:** All estimated relationships are associational, not causal. Unobserved factors such as financial literacy, prior market experience, inheritance, employer 401(k) access, and debt obligations may mediate the observed gaps.
2. **Survey Variance Estimation:** Our weighted models use normalized `WGT` with Huber-White / HC3 sandwich standard errors rather than the Federal Reserve's 999 bootstrap replicate weights; true complex-survey standard errors may be slightly wider.
3. **Cross-Sectional Snapshot:** Findings reflect a single 2025 wave and do not track how households' risk attitudes or allocations evolve over market cycles.
