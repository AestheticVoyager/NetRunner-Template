"""
config.py

Configuration module for the data analysis pipeline.
Use this to define file paths, column names, and pipeline parameters.
"""

from dataclasses import dataclass
from typing import Optional


@dataclass
class DataConfig:
    # File paths
    raw_data_path: str = "data/raw/dataset.csv"
    cleaned_data_path: str = "data/processed/cleaned_dataset.csv"

    # Data structure
    target_column: Optional[str] = None  # e.g., "price" or "label"
    datetime_column: Optional[str] = None  # e.g., "date" or "timestamp"

    # Options
    index_column: Optional[str] = None  # e.g., "id"
    infer_datetime: bool = True  # Try to parse datetime columns automatically


@dataclass
class CleaningConfig:
    drop_duplicates: bool = True
    impute_missing: bool = True
    imputation_strategy: str = "mean"  # "mean", "median", "most_frequent"
    drop_columns_threshold: float = 0.95  # Drop columns with >95% missing


@dataclass
class EDASettings:
    show_plots: bool = True
    save_plots: bool = False
    output_dir: str = "eda_outputs"
    max_unique_categorical: int = 20
    figsize: tuple = (10, 6)
    auto_report: bool = False
    verbose: bool = True


# Instantiate configs with default values
data_cfg = DataConfig()
cleaning_cfg = CleaningConfig()
eda_cfg = EDASettings()
