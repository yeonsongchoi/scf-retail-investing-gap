# Data Dictionary — 2025 Survey of Consumer Finances (Unpartnered Extract)

**Source:** Board of Governors of the Federal Reserve System, *2025 Survey of Consumer Finances (SCF) Summary Extract Public Data*.
**Processed File:** `data/processed/scf_2025_unpartnered.csv`
**Grain:** One row per unpartnered household (`MARRIED == 2`) per multiple-imputation implicate (`1,647 households × 5 implicates = 8,235 rows`).

## Identifiers & Survey Design Variables

| Column | Type | Definition |
| :--- | :--- | :--- |
| `YY1` | int | Unique household identifier (1,647 unique unpartnered households). |
| `Y1` | int | Case identifier (`10 × YY1 + implicate`). |
| `implicate` | int | Imputation index (`1` through `5`), derived as `Y1 % 10`. |
| `WGT` | float | Federal Reserve SCF sample weight accounting for the dual-frame design (area-probability + high-wealth oversample) and nonresponse. |

## Core Demographic & Economic Predictors

| Column | Type | Coding / Definition |
| :--- | :--- | :--- |
| `HHSEX` | int | Sex of household reference person (`1 = Male`, `2 = Female`). In unpartnered households, the reference person is the sole household financial decision-maker. |
| `female` | int | Derived binary indicator (`1 = Female`, `0 = Male`). |
| `sex_label` | str | Readable label (`"Male"`, `"Female"`). |
| `AGE` | int | Age of reference person in years (range: `18` to `95`). |
| `age_group` | str | Age bucket (`"Under 35"`, `"35-49"`, `"50-64"`, `"65+"`). |
| `EDCL` | int | Education level (`1 = No High School Diploma`, `2 = High School / GED`, `3 = Some College / Associate`, `4 = Bachelor's or Higher`). |
| `education_label` | str | Readable education tier mapped from `EDCL`. |
| `MARRIED` | int | Marital/partner status filtered to `2` (Unpartnered: single, divorced, separated, or widowed). |
| `KIDS` | int | Number of children in the household. |
| `LF` | int | Labor force status (`1 = Working`, `0 = Not working / retired / student / homemaker`). |
| `employment_label` | str | Readable employment label (`"Working"`, `"Not Working"`). |
| `INCOME` | float | Total annual household income in 2025 dollars (median `$50,324`, max `$106,728,649`). |
| `income_10k` | float | Linear rescaled income (`INCOME / 10,000`), retained for specification comparison. |
| `log_income` | float | Natural log transformation `log(1 + max(INCOME, 0))`, used in primary regressions to reduce extreme right skew. |
| `income_group` | str | Annual income bracket (`"Under $30k"`, `"$30k-$60k"`, `"$60k-$100k"`, `"$100k+"`). |

## Outcome & Balance-Sheet Variables

| Column | Type | Coding / Definition |
| :--- | :--- | :--- |
| `YESFINRISK` | int | Binary indicator equal to `1` if the respondent is willing to take *substantial* financial risks expecting to earn substantial returns, and `0` otherwise (`3.95%` positive rate). |
| `NOFINRISK` | int | Binary indicator equal to `1` if the respondent is unwilling to take *any* financial risk. |
| `FIN` | float | Total household financial assets (liquid accounts, CDs, bonds, stocks, mutual funds, retirement accounts, etc.). |
| `has_fin_assets` | int | Binary indicator (`1` if `FIN > 0`, `0` otherwise). Equity models restrict to `FIN > 0` (`n = 1,608` in Implicate 1). |
| `EQUITY` | float | Broad equity holdings, including directly held stocks (`STOCKS`) and equity exposure inside mutual funds, IRAs, 401(k)s, and managed accounts. |
| `STOCKS` | float | Directly held publicly traded stock value. |
| `HEQUITY` | int | Official SCF indicator for holding any equity assets. |
| `has_equity` | int | Derived binary participation outcome (`1` if `EQUITY > 0`, `0` otherwise), used as Hurdle Model Part 1 target. |
| `equity_share` | float | Proportion of financial assets held in equities (`EQUITY / FIN`) for households with `FIN > 0` and valid ratio in `[0, 1]`. |
| `NETWORTH` | float | Total household net worth (`ASSET - DEBT`). |
| `ASSET` | float | Total household assets (financial + nonfinancial). |
| `DEBT` | float | Total household debt. |
