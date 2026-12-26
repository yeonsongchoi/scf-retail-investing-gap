"""Data preparation utilities for the 2025 Survey of Consumer Finances (SCF) analysis.

The Federal Reserve SCF public summary extract contains five multiple-imputation
records ("implicates") per household. This module filters to unpartnered
households (MARRIED == 2), selects the core demographic, income, risk-attitude,
and balance-sheet variables, and engineers analysis-ready features.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RAW_PATH = PROJECT_ROOT / "data" / "raw" / "SCFP2025.csv"
DEFAULT_PROCESSED_PATH = PROJECT_ROOT / "data" / "processed" / "scf_2025_unpartnered.csv"

SELECTED_COLUMNS = [
    "YY1",         # Household identifier
    "Y1",          # Case identifier (last digit 1-5 = implicate)
    "WGT",         # SCF sample weight
    "HHSEX",       # Sex of reference person (1 = Male, 2 = Female)
    "AGE",         # Age of reference person
    "EDCL",        # Education category (1-4)
    "MARRIED",     # Marital status (1 = Married/Partnered, 2 = Unpartnered)
    "KIDS",        # Number of children in household
    "LF",          # Labor force participation (1 = Working, 0 = Not working)
    "INCOME",      # Total household income (2025 dollars)
    "YESFINRISK",  # Willing to take substantial financial risk (1 = Yes, 0 = No)
    "NOFINRISK",   # Unwilling to take any financial risk (1 = Yes, 0 = No)
    "STOCKS",      # Directly held stocks
    "EQUITY",      # Total equity holdings (direct + indirect via funds/retirement)
    "HEQUITY",     # Has any equity holdings (1 = Yes, 0 = No)
    "FIN",         # Total financial assets
    "NETWORTH",    # Household net worth
    "ASSET",       # Total assets
    "DEBT",        # Total debt
]

EDUCATION_LABELS = {
    1: "No High School Diploma",
    2: "High School / GED",
    3: "Some College / Associate",
    4: "Bachelor's or Higher",
}

AGE_BINS = [0, 35, 50, 65, float("inf")]
AGE_LABELS = ["Under 35", "35-49", "50-64", "65+"]

INCOME_BINS = [-float("inf"), 30_000, 60_000, 100_000, float("inf")]
INCOME_LABELS = ["Under $30k", "$30k-$60k", "$60k-$100k", "$100k+"]


def prepare_unpartnered_dataset(
    raw_path: Path | str = DEFAULT_RAW_PATH,
    output_path: Optional[Path | str] = DEFAULT_PROCESSED_PATH,
) -> pd.DataFrame:
    """Load the raw SCF summary extract, filter to unpartnered households, and add features.

    Parameters
    ----------
    raw_path : Path or str
        Path to the Federal Reserve SCF summary extract CSV (e.g., SCFP2025.csv).
    output_path : Path or str, optional
        Destination path to write the lightweight processed CSV. Pass None to skip saving.

    Returns
    -------
    pd.DataFrame
        Analysis-ready dataset containing all five implicates for unpartnered households.
    """
    raw_path = Path(raw_path)
    if not raw_path.exists():
        raise FileNotFoundError(
            f"Raw SCF file not found at {raw_path}. "
            "Download the 2025 SCF Summary Extract CSV from "
            "https://www.federalreserve.gov/econres/scfindex.htm."
        )

    scf = pd.read_csv(raw_path, usecols=SELECTED_COLUMNS)
    df = scf.loc[scf["MARRIED"] == 2].copy()

    df["implicate"] = (df["Y1"] % 10).astype(int)
    df["female"] = (df["HHSEX"] == 2).astype(int)
    df["sex_label"] = df["HHSEX"].map({1: "Male", 2: "Female"})
    df["income_10k"] = df["INCOME"] / 10_000.0
    df["log_income"] = np.log1p(np.maximum(df["INCOME"], 0.0))

    df["has_fin_assets"] = (df["FIN"] > 0).astype(int)
    df["has_equity"] = (df["EQUITY"] > 0).astype(int)

    raw_share = np.where(df["FIN"] > 0, df["EQUITY"] / df["FIN"], np.nan)
    valid_share = np.where((raw_share >= 0.0) & (raw_share <= 1.0), raw_share, np.nan)
    df["equity_share"] = valid_share

    df["education_label"] = df["EDCL"].map(EDUCATION_LABELS)
    df["employment_label"] = df["LF"].map({1: "Working", 0: "Not Working"})
    df["age_group"] = pd.cut(
        df["AGE"], bins=AGE_BINS, labels=AGE_LABELS, right=False
    ).astype(str)
    df["income_group"] = pd.cut(
        df["INCOME"], bins=INCOME_BINS, labels=INCOME_LABELS, right=False
    ).astype(str)

    df = df.sort_values(["YY1", "implicate"]).reset_index(drop=True)

    if output_path is not None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(output_path, index=False)

    return df


def load_processed_data(
    processed_path: Path | str = DEFAULT_PROCESSED_PATH,
    implicate: Optional[int] = None,
) -> pd.DataFrame:
    """Load the processed unpartnered SCF dataset.

    Parameters
    ----------
    processed_path : Path or str
        Path to the processed CSV file.
    implicate : int, optional
        If provided (1-5), filter to that single implicate. Otherwise return all 5 implicates.
    """
    df = pd.read_csv(processed_path)
    df["education_label"] = pd.Categorical(
        df["education_label"],
        categories=list(EDUCATION_LABELS.values()),
        ordered=True,
    )
    df["age_group"] = pd.Categorical(
        df["age_group"], categories=AGE_LABELS, ordered=True
    )
    df["income_group"] = pd.Categorical(
        df["income_group"], categories=INCOME_LABELS, ordered=True
    )
    if implicate is not None:
        df = df.loc[df["implicate"] == implicate].copy()
    return df


def get_equity_sample(df: pd.DataFrame) -> pd.DataFrame:
    """Return unpartnered households with positive financial assets and valid [0, 1] equity share."""
    return df.loc[(df["FIN"] > 0) & df["equity_share"].notna()].copy()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build the processed unpartnered SCF dataset from the raw CSV."
    )
    parser.add_argument(
        "--raw-path",
        type=Path,
        default=DEFAULT_RAW_PATH,
        help="Path to raw SCFP2025.csv file.",
    )
    parser.add_argument(
        "--output-path",
        type=Path,
        default=DEFAULT_PROCESSED_PATH,
        help="Output path for processed CSV.",
    )
    args = parser.parse_args()

    df = prepare_unpartnered_dataset(args.raw_path, args.output_path)
    n_households = df["YY1"].nunique()
    n_imp1_eq = get_equity_sample(df.loc[df["implicate"] == 1]).shape[0]
    print(f"Saved {len(df):,} rows ({n_households:,} unique unpartnered households x 5 implicates)")
    print(f"Implicate 1 equity analysis sample (FIN > 0): {n_imp1_eq:,} households")
    print(f"Output written to: {args.output_path}")


if __name__ == "__main__":
    main()
