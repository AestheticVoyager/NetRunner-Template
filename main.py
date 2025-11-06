"""
main.py

Main script to execute the end-to-end data analysis pipeline:
1. Load data from source
2. Clean data
3. Run Exploratory Data Analysis (EDA)
4. Save cleaned data (optional)
"""

import pandas as pd

from config import data_cfg, cleaning_cfg, eda_cfg
from data_loader import load_data
from data_cleaning import clean_data
from eda import run_eda
from utils import log, memory_usage, save_csv, check_available_memory


def main():
    log("=== Starting Data Analysis Pipeline ===")

    # Step 1: Check system resources
    if not check_available_memory(threshold_gb=1.0):
        log("Aborting due to insufficient memory.", prefix="ERROR")
        return

    # Step 2: Load data
    try:
        df = load_data(data_cfg.raw_data_path)
        log(f"Loaded data: {df.shape[0]} rows, {df.shape[1]} columns")
        log(f"Initial memory usage: {memory_usage(df)}")
    except Exception as e:
        log(f"Failed to load data: {e}", prefix="ERROR")
        return

    # Step 3: Clean data
    try:
        df_clean = clean_data(df, cleaning_cfg)
        log(f"Cleaned data: {df_clean.shape[0]} rows, {df_clean.shape[1]} columns")
        log(f"Post-cleaning memory usage: {memory_usage(df_clean)}")
    except Exception as e:
        log(f"Data cleaning failed: {e}", prefix="ERROR")
        return

    # Step 4: Run EDA
    try:
        run_eda(df_clean, eda_cfg)
    except Exception as e:
        log(f"EDA failed: {e}", prefix="ERROR")

    # Step 5: Save cleaned data
    try:
        save_csv(df_clean, data_cfg.cleaned_data_path, backup=True)
    except Exception as e:
        log(f"Failed to save cleaned data: {e}", prefix="ERROR")

    log("=== Pipeline Complete ===")


if __name__ == "__main__":
    main()
