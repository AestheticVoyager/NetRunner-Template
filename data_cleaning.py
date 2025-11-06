"""
data_cleaning.py

A verbose, robust utility module for cleaning and preprocessing tabular datasets.

Core functionality:
    • inspect_dataframe(df): quick overview & logging
    • remove_duplicates(df): drop duplicate rows
    • convert_types(df): smart conversion of object → numeric / datetime
    • handle_missing_values(df, cfg): threshold‑based dropping + configurable imputation
    • detect_outliers(df, cfg): IQR or Z‑score based detection
    • clean_pipeline(df, cfg): one‑stop orchestrator returning cleaned df + log

Designed to be highly configurable via the CleanConfig dataclass, with logging that
explains every action so you always know what changed and why.
"""

from __future__ import annotations

import logging
import os
import io
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Logging setup
# ---------------------------------------------------------------------------
logger = logging.getLogger(__name__)
if not logger.handlers:
    _handler = logging.StreamHandler()
    _handler.setFormatter(logging.Formatter("[%(levelname)s] %(asctime)s - %(message)s"))
    logger.addHandler(_handler)
logger.setLevel(logging.INFO)

# ---------------------------------------------------------------------------
# Configuration dataclass
# ---------------------------------------------------------------------------
@dataclass
class CleanConfig:
    """Configuration options controlling each cleaning step."""

    # Missing‑value handling
    missing_threshold: float = 0.5  # proportion allowed before drop
    missing_strategy: str = "auto"  # auto | drop_row | drop_column | impute
    impute_num_strategy: str = "median"  # mean | median | mode | constant
    impute_cat_strategy: str = "mode"  # mode | constant
    constant_fill_value: Optional[object] = None  # used when strategy == constant

    # Type conversion
    parse_dates: bool = True  # attempt to parse object columns into datetimes

    # Outlier detection
    outlier_method: str = "iqr"  # iqr | zscore
    outlier_factor: float = 1.5  # IQR multiplier
    outlier_z_thresh: float = 3.0  # Z‑score threshold
    remove_outliers: bool = False  # actually drop or just flag

    # Other
    verbose: bool = True  # toggle print/logging


# ---------------------------------------------------------------------------
# Helper logging wrapper
# ---------------------------------------------------------------------------

def _log(msg: str, level: int = logging.INFO, verbose: bool = True) -> None:
    if verbose:
        logger.log(level, msg)


# ---------------------------------------------------------------------------
# Inspection utilities
# ---------------------------------------------------------------------------

def inspect_dataframe(df: pd.DataFrame, verbose: bool = True) -> None:
    """Print a concise overview of the DataFrame."""
    _log(f"DataFrame shape: {df.shape}", verbose=verbose)
    _log("Column info:", verbose=verbose)
    buf = io.StringIO()
    df.info(buf=buf)
    _log(buf.getvalue(), verbose=verbose)
    _log("Missing values per column:\n" + df.isna().sum().to_string(), verbose=verbose)
    _log(f"Duplicate rows: {df.duplicated().sum()}", verbose=verbose)


# ---------------------------------------------------------------------------
# Duplicate handling
# ---------------------------------------------------------------------------

def remove_duplicates(
    df: pd.DataFrame,
    subset: Optional[List[str]] = None,
    keep: str = "first",
    verbose: bool = True,
) -> pd.DataFrame:
    """Drop duplicate rows and log the amount removed."""
    initial = len(df)
    df = df.drop_duplicates(subset=subset, keep=keep)
    removed = initial - len(df)
    _log(f"Removed {removed} duplicate rows.", verbose=verbose)
    return df


# ---------------------------------------------------------------------------
# Type conversion
# ---------------------------------------------------------------------------

def convert_types(df: pd.DataFrame, parse_dates: bool = True, verbose: bool = True) -> pd.DataFrame:
    """Attempt numeric & datetime casting for object columns."""
    df = df.copy()

    for col in df.columns:
        if df[col].dtype == "object":
            # Numeric conversion
            df[col] = pd.to_numeric(df[col], errors="ignore")

        # Date parsing
        if parse_dates and df[col].dtype == "object":
            try:
                parsed = pd.to_datetime(df[col], errors="raise")
                df[col] = parsed
                _log(f"Parsed '{col}' to datetime.", verbose=verbose)
            except Exception:  # noqa: BLE001
                # not parsable
                pass

    return df


# ---------------------------------------------------------------------------
# Missing‑value handling
# ---------------------------------------------------------------------------

def _impute_series(series: pd.Series, strategy: str, constant_value=None) -> pd.Series:
    if strategy == "mean":
        return series.fillna(series.mean())
    if strategy == "median":
        return series.fillna(series.median())
    if strategy == "mode":
        return series.fillna(series.mode().iloc[0] if not series.mode().empty else np.nan)
    if strategy == "constant":
        return series.fillna(constant_value)
    raise ValueError(f"Unknown imputation strategy '{strategy}'.")


def handle_missing_values(df: pd.DataFrame, cfg: CleanConfig) -> pd.DataFrame:
    """Drop or impute missing values based on CleanConfig settings."""
    df = df.copy()

    col_limit = cfg.missing_threshold * len(df)
    cols_to_drop = [c for c in df.columns if df[c].isna().sum() > col_limit]
    if cols_to_drop:
        _log(
            f"Dropping columns exceeding {cfg.missing_threshold:.0%} missing: {cols_to_drop}",
            verbose=cfg.verbose,
        )
        df = df.drop(columns=cols_to_drop)

    row_limit = cfg.missing_threshold * len(df.columns)
    rows_to_drop = df.index[df.isna().sum(axis=1) > row_limit]
    if len(rows_to_drop):
        _log(
            f"Dropping {len(rows_to_drop)} rows with >{cfg.missing_threshold:.0%} missing values.",
            verbose=cfg.verbose,
        )
        df = df.drop(index=rows_to_drop)

    # Imputation / further handling
    if cfg.missing_strategy == "drop_row":
        df = df.dropna()
        _log("Dropped all rows containing any missing values.", verbose=cfg.verbose)
    elif cfg.missing_strategy == "drop_column":
        df = df.dropna(axis=1)
        _log("Dropped all columns containing any missing values.", verbose=cfg.verbose)
    elif cfg.missing_strategy in {"impute", "auto"}:
        for col in df.columns:
            if df[col].isna().any():
                if pd.api.types.is_numeric_dtype(df[col]):
                    strat = cfg.impute_num_strategy
                else:
                    strat = cfg.impute_cat_strategy
                df[col] = _impute_series(df[col], strat, cfg.constant_fill_value)
                _log(f"Imputed column '{col}' with strategy '{strat}'.", verbose=cfg.verbose)
    else:
        raise ValueError(f"Unknown missing_strategy '{cfg.missing_strategy}'.")

    return df


# ---------------------------------------------------------------------------
# Outlier detection
# ---------------------------------------------------------------------------

def detect_outliers(df: pd.DataFrame, cfg: CleanConfig) -> pd.Index:
    """Return index of rows flagged as outliers based on numeric columns."""
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    outliers: pd.Index = pd.Index([])

    if cfg.outlier_method == "iqr":
        for col in numeric_cols:
            q1 = df[col].quantile(0.25)
            q3 = df[col].quantile(0.75)
            iqr = q3 - q1
            lower = q1 - cfg.outlier_factor * iqr
            upper = q3 + cfg.outlier_factor * iqr
            idx = df[(df[col] < lower) | (df[col] > upper)].index
            outliers = outliers.union(idx)
    elif cfg.outlier_method == "zscore":
        try:
            from scipy.stats import zscore
        except ImportError as exc:
            raise ImportError("scipy is required for z‑score outlier detection. Install via pip.") from exc

        zscores = np.abs(df[numeric_cols].apply(zscore, nan_policy="omit"))
        idx = zscores[(zscores > cfg.outlier_z_thresh).any(axis=1)].index
        outliers = outliers.union(idx)
    else:
        raise ValueError(f"Unknown outlier_method '{cfg.outlier_method}'.")

    _log(f"Detected {len(outliers)} outlier rows.", verbose=cfg.verbose)
    return outliers


# ---------------------------------------------------------------------------
# Master cleaning pipeline
# ---------------------------------------------------------------------------

def clean_pipeline(
    df: pd.DataFrame,
    cfg: CleanConfig | None = None,
) -> Tuple[pd.DataFrame, Dict[str, object]]:
    """Run a full cleaning pipeline and return cleaned df plus an audit log."""
    if cfg is None:
        cfg = CleanConfig()

    audit: Dict[str, object] = {"initial_shape": df.shape}

    _log("Starting cleaning pipeline."\
, verbose=cfg.verbose)
    inspect_dataframe(df, verbose=cfg.verbose)

    df = remove_duplicates(df, verbose=cfg.verbose)
    df = convert_types(df, parse_dates=cfg.parse_dates, verbose=cfg.verbose)
    df = handle_missing_values(df, cfg)

    outlier_idx = detect_outliers(df, cfg)
    audit["outliers_detected"] = len(outlier_idx)

    if cfg.remove_outliers and len(outlier_idx):
        df = df.drop(index=outlier_idx)
        _log(f"Removed {len(outlier_idx)} outlier rows.", verbose=cfg.verbose)

    audit["final_shape"] = df.shape
    _log(f"Cleaning pipeline complete. Final shape: {df.shape}", verbose=cfg.verbose)

    return df, audit


# ---------------------------------------------------------------------------
# CLI entry‑point (optional)
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Quick test of data cleaning pipeline.")
    parser.add_argument("file", help="Path to a CSV file to clean.")
    args = parser.parse_args()

    if not os.path.exists(args.file):
        raise FileNotFoundError(args.file)

    df_in = pd.read_csv(args.file)
    cfg = CleanConfig(verbose=True, remove_outliers=False)
    df_out, log = clean_pipeline(df_in, cfg)

    print("\n=== Audit Log ===")
    for k, v in log.items():
        print(f"{k}: {v}")
    out_path = os.path.splitext(args.file)[0] + "_cleaned.csv"
    df_out.to_csv(out_path, index=False)
    print(f"Cleaned data saved to {out_path}")
