"""
utils.py

Generic utility functions used across the data analysis pipeline.
Includes logging, memory checks, file helpers, and type inference.
"""

import os
import pandas as pd
import numpy as np
import shutil
import psutil
import datetime


# ------------------------------------------------------------------------------
# Logging
# ------------------------------------------------------------------------------
def log(msg: str, prefix: str = "INFO", show_time: bool = True) -> None:
    """Standardized logging with optional timestamp."""
    time_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S") if show_time else ""
    print(f"[{prefix}]{f' {time_str}' if show_time else ''} {msg}")


# ------------------------------------------------------------------------------
# Memory Usage
# ------------------------------------------------------------------------------
def memory_usage(df: pd.DataFrame) -> str:
    """Return human-readable memory usage of a DataFrame."""
    mem_bytes = df.memory_usage(deep=True).sum()
    for unit in ["B", "KB", "MB", "GB", "TB"]:
        if mem_bytes < 1024:
            return f"{mem_bytes:.2f} {unit}"
        mem_bytes /= 1024
    return f"{mem_bytes:.2f} PB"


# ------------------------------------------------------------------------------
# File Handling
# ------------------------------------------------------------------------------
def ensure_dir(path: str) -> None:
    """Create a directory if it doesn't exist."""
    if not os.path.exists(path):
        os.makedirs(path)
        log(f"Created directory: {path}", prefix="DIR")


def backup_file(file_path: str) -> None:
    """Create a timestamped backup of an existing file."""
    if os.path.exists(file_path):
        base, ext = os.path.splitext(file_path)
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        backup_path = f"{base}_backup_{timestamp}{ext}"
        shutil.copy(file_path, backup_path)
        log(f"Backup created: {backup_path}", prefix="BACKUP")


# ------------------------------------------------------------------------------
# Type Inference
# ------------------------------------------------------------------------------
def auto_convert_dtypes(df: pd.DataFrame) -> pd.DataFrame:
    """
    Attempt to reduce memory usage by converting dtypes:
    - Object to category (if low cardinality)
    - Float64 to Float32
    - Int64 to Int32
    """
    df_optimized = df.copy()
    for col in df_optimized.columns:
        col_data = df_optimized[col]
        if col_data.dtype == object and col_data.nunique() / len(col_data) < 0.5:
            df_optimized[col] = col_data.astype("category")
        elif col_data.dtype == np.float64:
            df_optimized[col] = col_data.astype(np.float32)
        elif col_data.dtype == np.int64:
            df_optimized[col] = col_data.astype(np.int32)
    return df_optimized


# ------------------------------------------------------------------------------
# Resource Checks
# ------------------------------------------------------------------------------
def check_available_memory(threshold_gb: float = 1.0) -> bool:
    """Check if the system has enough free memory."""
    available_gb = psutil.virtual_memory().available / (1024 ** 3)
    if available_gb < threshold_gb:
        log(f"Low available memory: {available_gb:.2f} GB", prefix="WARN")
        return False
    return True


# ------------------------------------------------------------------------------
# Safe CSV Saving
# ------------------------------------------------------------------------------
def save_csv(df: pd.DataFrame, path: str, backup: bool = True, index: bool = False) -> None:
    """Save DataFrame to CSV with optional backup of existing file."""
    if backup:
        backup_file(path)
    ensure_dir(os.path.dirname(path))
    df.to_csv(path, index=index)
    log(f"Saved CSV: {path}", prefix="SAVE")

