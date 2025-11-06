"""
house_price_example.py

Run the data analysis pipeline on the house_prices.csv dataset using
custom configuration directly from this script.
"""

import os
from types import SimpleNamespace

from data_loader import auto_load
from data_cleaning import clean_pipeline, CleanConfig
from eda import run_eda
from utils import log, save_csv, memory_usage, check_available_memory

# ------------------------------------------------------------------------------
# Step 1: Setup configuration (redefine here instead of using config.py)
# ------------------------------------------------------------------------------

raw_path = "./data/raw/house_prices.csv"
cleaned_path = "./data/processed/house_prices_cleaned.csv"

os.makedirs("./data/raw", exist_ok=True)
os.makedirs("./data/processed", exist_ok=True)

data_cfg = SimpleNamespace(
    raw_data_path=raw_path,
    cleaned_data_path=cleaned_path,
    target_column="price",
    area_column="area"
)

cleaning_cfg = SimpleNamespace(
    drop_duplicates=True,
    impute_missing=True,
    imputation_strategy="median",
    drop_high_na=True,
    high_na_threshold=0.95,
    convert_dtypes=True,
    verbose=True
)

eda_cfg = SimpleNamespace(
    output_dir="eda_outputs",
    target_column=data_cfg.target_column,
    max_unique_categorical=20,
    show_plots=True,
    save_plots=True,
    figsize=(10, 6),
    verbose=True,
    auto_report=True
)

# ------------------------------------------------------------------------------
# Step 2: Run pipeline
# ------------------------------------------------------------------------------

def main():
    log("=== House Price Analysis ===")

    if not check_available_memory():
        log("Aborting due to low memory", prefix="ERROR")
        return

    try:
        df = auto_load(data_cfg.raw_data_path)
        log(f"Loaded {df.shape[0]} rows and {df.shape[1]} columns")
        log(f"Memory usage: {memory_usage(df)}")
    except Exception as e:
        log(f"Load failed: {e}", prefix="ERROR")
        return

    try:
        #df_clean = clean_pipeline(df, cleaning_cfg)
        cfg = CleanConfig()
        df_clean, audit = clean_pipeline(df, cfg)
        log(f"After cleaning: {df_clean.shape[0]} rows, {df_clean.shape[1]} columns")
        log(f"Memory usage: {memory_usage(df_clean)}")
    except Exception as e:
        log(f"Cleaning failed: {e}", prefix="ERROR")
        return

    try:
        run_eda(df_clean, eda_cfg)
    except Exception as e:
        log(f"EDA failed: {e}", prefix="ERROR")

    try:
        save_csv(df_clean, data_cfg.cleaned_data_path)
    except Exception as e:
        log(f"Failed to save cleaned CSV: {e}", prefix="ERROR")

    log("=== Done ===")


if __name__ == "__main__":
    main()
