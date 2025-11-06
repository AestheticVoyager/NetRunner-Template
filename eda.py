"""
eda.py

A verbose, flexible module for performing Exploratory Data Analysis (EDA) on any
pandas DataFrame. Outputs include:

- Overview of column types, missing data, and summary statistics
- Univariate analysis: histograms, boxplots, count plots
- Bivariate analysis: correlations, scatter plots, pairplots, boxplots by category
- Time series detection and plots
- Auto-report generation with ydata-profiling (optional)
- Configurable plotting options (save/display/skip)

Designed to plug into any tabular ML pipeline.
"""

import os
from dataclasses import dataclass
from typing import Optional, List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

sns.set(style="whitegrid")

try:
    from ydata_profiling import ProfileReport
    _has_profiling = True
except ImportError:
    _has_profiling = False


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
@dataclass
class EDAConfig:
    output_dir: str = "eda_outputs"
    target_column: Optional[str] = None
    max_unique_categorical: int = 20  # max unique values to treat as categorical
    show_plots: bool = True
    save_plots: bool = False
    figsize: tuple = (10, 6)
    verbose: bool = True
    auto_report: bool = False  # generate profiling report


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
def _log(msg: str, verbose: bool = True) -> None:
    if verbose:
        print(f"[EDA] {msg}")


# ---------------------------------------------------------------------------
# Utility functions
# ---------------------------------------------------------------------------
def _save_or_show(fig, plot_name: str, cfg: EDAConfig):
    if cfg.save_plots:
        os.makedirs(cfg.output_dir, exist_ok=True)
        fig.savefig(os.path.join(cfg.output_dir, f"{plot_name}.png"), bbox_inches="tight")
        _log(f"Saved plot: {plot_name}.png", cfg.verbose)
    if cfg.show_plots:
        plt.show()
    plt.close(fig)


# ---------------------------------------------------------------------------
# EDA Functions
# ---------------------------------------------------------------------------
def overview(df: pd.DataFrame, cfg: EDAConfig):
    _log("--- Dataset Overview ---", cfg.verbose)
    _log(f"Shape: {df.shape}", cfg.verbose)
    _log("Column types:\n" + df.dtypes.to_string(), cfg.verbose)
    _log("Missing values:\n" + df.isna().sum().to_string(), cfg.verbose)
    _log("Summary statistics:\n" + df.describe(include='all').transpose().to_string(), cfg.verbose)


def plot_univariate(df: pd.DataFrame, cfg: EDAConfig):
    _log("--- Univariate Analysis ---", cfg.verbose)
    for col in df.columns:
        fig, ax = plt.subplots(figsize=cfg.figsize)
        if pd.api.types.is_numeric_dtype(df[col]):
            sns.histplot(df[col].dropna(), kde=True, ax=ax)
            ax.set_title(f"Distribution of {col}")
        elif df[col].nunique() <= cfg.max_unique_categorical:
            sns.countplot(y=col, data=df, order=df[col].value_counts().index, ax=ax)
            ax.set_title(f"Count plot of {col}")
        else:
            _log(f"Skipping {col} (too many unique categories)", cfg.verbose)
            continue
        _save_or_show(fig, f"univariate_{col}", cfg)


def plot_bivariate(df: pd.DataFrame, cfg: EDAConfig):
    _log("--- Bivariate Analysis ---", cfg.verbose)
    numeric = df.select_dtypes(include=[np.number])

    # Correlation heatmap
    if len(numeric.columns) >= 2:
        corr = numeric.corr()
        fig, ax = plt.subplots(figsize=(cfg.figsize[0], cfg.figsize[1]))
        sns.heatmap(corr, annot=True, cmap="coolwarm", fmt=".2f", ax=ax)
        ax.set_title("Correlation Matrix")
        _save_or_show(fig, "correlation_matrix", cfg)

    # Scatter plots vs target
    if cfg.target_column and cfg.target_column in df.columns:
        for col in numeric.columns:
            if col == cfg.target_column:
                continue
            fig, ax = plt.subplots(figsize=cfg.figsize)
            sns.scatterplot(x=col, y=cfg.target_column, data=df, ax=ax)
            ax.set_title(f"{cfg.target_column} vs {col}")
            _save_or_show(fig, f"scatter_{cfg.target_column}_vs_{col}", cfg)

    # Boxplots for categorical vs numeric
    categorical = df.select_dtypes(include=["object", "category"]).columns
    for cat_col in categorical:
        if df[cat_col].nunique() <= cfg.max_unique_categorical:
            for num_col in numeric.columns:
                fig, ax = plt.subplots(figsize=cfg.figsize)
                sns.boxplot(x=cat_col, y=num_col, data=df, ax=ax)
                ax.set_title(f"{num_col} by {cat_col}")
                plt.xticks(rotation=45)
                _save_or_show(fig, f"boxplot_{num_col}_by_{cat_col}", cfg)

    # Pairplot (if small enough)
    if len(numeric.columns) <= 6:
        _log("Generating pairplot...", cfg.verbose)
        fig = sns.pairplot(df[numeric.columns.union([cfg.target_column]) if cfg.target_column else numeric.columns])
        fig.fig.suptitle("Pairplot", y=1.02)
        if cfg.save_plots:
            fig.savefig(os.path.join(cfg.output_dir, "pairplot.png"))
        if cfg.show_plots:
            plt.show()
        plt.close()


def time_series_analysis(df: pd.DataFrame, cfg: EDAConfig):
    date_cols = [col for col in df.columns if pd.api.types.is_datetime64_any_dtype(df[col])]
    for date_col in date_cols:
        _log(f"Detected datetime column: {date_col}", cfg.verbose)
        df_sorted = df.sort_values(date_col)
        numeric = df.select_dtypes(include=[np.number]).columns
        for num_col in numeric:
            fig, ax = plt.subplots(figsize=cfg.figsize)
            ax.plot(df_sorted[date_col], df_sorted[num_col])
            ax.set_title(f"Time Series: {num_col} over {date_col}")
            _save_or_show(fig, f"timeseries_{num_col}_over_{date_col}", cfg)


def generate_report(df: pd.DataFrame, cfg: EDAConfig):
    if cfg.auto_report and _has_profiling:
        _log("Generating data profiling report...", cfg.verbose)
        report = ProfileReport(df, title="Profiling Report", explorative=True)
        os.makedirs(cfg.output_dir, exist_ok=True)
        report.to_file(os.path.join(cfg.output_dir, "profile_report.html"))
        _log("Saved profiling report to profile_report.html", cfg.verbose)
    elif cfg.auto_report:
        _log("ydata-profiling is not installed. Skipping report generation.", cfg.verbose)


# ---------------------------------------------------------------------------
# Combined EDA Pipeline
# ---------------------------------------------------------------------------
def run_eda(df: pd.DataFrame, cfg: Optional[EDAConfig] = None):
    """Run full EDA pipeline: overview, univariate, bivariate, time series, and optional report."""
    if cfg is None:
        cfg = EDAConfig()
    _log("Starting EDA pipeline.", cfg.verbose)

    overview(df, cfg)
    plot_univariate(df, cfg)
    plot_bivariate(df, cfg)
    time_series_analysis(df, cfg)
    generate_report(df, cfg)

    _log("EDA complete.", cfg.verbose)


# ---------------------------------------------------------------------------
# CLI (optional)
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Run EDA on a CSV file")
    parser.add_argument("file", help="Path to CSV file")
    parser.add_argument("--target", help="Target column name", default=None)
    parser.add_argument("--report", help="Generate HTML profiling report", action="store_true")
    args = parser.parse_args()

    df = pd.read_csv(args.file, parse_dates=True)
    cfg = EDAConfig(target_column=args.target, save_plots=True, show_plots=False, auto_report=args.report)
    run_eda(df, cfg)
