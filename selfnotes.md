# Template

net_runner_template/
│
├── main.py                # Main script to run the pipeline
├── config.py              # Settings (e.g., dataset paths, target column)
├── data_loader.py         # Functions to load data from multiple sources
├── data_cleaning.py       # Cleaning utilities
├── eda.py                 # Exploratory data analysis (EDA) & plots
├── utils.py               # Helper functions

## Notes for data_loader.py

🌟 Features:
Verbose logging (prints informative messages)

Robust error handling (useful messages for debugging)

Supports CSV, Excel, JSON, Parquet, and built-in datasets

auto_load() for convenience


## Notes for data_cleaner.py

A CleanConfig dataclass so you can tweak thresholds or imputation strategies from one place.

Verbose logging wrappers (_log) so every cleaning step explains what changed.

Functions for duplicate removal, smart type conversion, flexible missing-value handling, and outlier detection (IQR or Z-score).

A one-call clean_pipeline() that orchestrates everything and returns both the cleaned DataFrame and an audit log.

A tiny CLI section so you can test it quickly on any CSV from the terminal.


## Notes for eda.py

EDAConfig: Tweak verbosity, plot saving/showing, target column, etc.

Overview: Prints shape, types, missing values, and descriptive stats.

Univariate Analysis: Histograms for numeric, count plots for categoricals (with max category limit).

Bivariate Analysis:

Correlation matrix

Scatter plots against a specified target_column

Plot Handling: Plots can be shown or saved to eda_outputs/.

📊 Pairplots: Auto-generates if ≤ 6 numeric features.

📦 Boxplots: For each numeric vs each low-cardinality categorical feature.

🕒 Time Series Plots: Detects datetime columns and plots numeric values over time.

📋 Auto-Report: Optional integration with ydata-profiling to generate an HTML report (profile_report.html).

example usage:
```python
from eda import run_eda, EDAConfig
cfg = EDAConfig(target_column="SalePrice", save_plots=True)
run_eda(df, cfg)
```

usage with full pipeline:
```python
cfg = EDAConfig(
    target_column="target",
    save_plots=True,
    show_plots=False,
    auto_report=True
)
run_eda(df, cfg)
```

## Notes on config.py

Benefits:
Centralizes pipeline configuration

Easy to edit or override from main.py

Clear division between data, cleaning, and EDA parameters

Ready for extension (e.g., add ML model configs later)


## Notes on utils.py

Features:
- Human-readable memory and resource diagnostics

- Safe file saving with backup

- Auto dtype optimization

- Centralized, timestamped logging


## Notes on main.py

✅ What This Does:
- Wires data_loader.py, data_cleaning.py, eda.py, utils.py, and config.py

- Uses centralized config and verbose logging

- Runs full EDA with optional plots, profiling, and memory/resource checks

- Saves cleaned data to disk with timestamped backups

