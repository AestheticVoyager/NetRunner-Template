import os
import pandas as pd
import seaborn as sns
from sklearn import datasets
from typing import Optional, Union

def load_csv(filepath: str, encoding: Optional[str] = "utf-8") -> pd.DataFrame:
    try:
        if filepath.startswith("http"):
            print(f"[INFO] Loading CSV from URL: {filepath}")
        else:
            print(f"[INFO] Loading CSV from local file: {filepath}")

        df = pd.read_csv(filepath, encoding=encoding)
        print(f"[SUCCESS] Loaded CSV with shape {df.shape}")
        return df

    except FileNotFoundError:
        raise FileNotFoundError(f"[ERROR] File not found: {filepath}")
    except UnicodeDecodeError:
        raise UnicodeDecodeError(f"[ERROR] Encoding issue in file: {filepath}. Try encoding='latin1' or 'ISO-8859-1'.")
    except Exception as e:
        raise RuntimeError(f"[ERROR] Failed to load CSV file: {e}")


def load_excel(filepath: str, sheet_name: Union[str, int] = 0) -> pd.DataFrame:
    try:
        print(f"[INFO] Loading Excel file: {filepath}, Sheet: {sheet_name}")
        df = pd.read_excel(filepath, sheet_name=sheet_name)
        print(f"[SUCCESS] Loaded Excel with shape {df.shape}")
        return df

    except FileNotFoundError:
        raise FileNotFoundError(f"[ERROR] File not found: {filepath}")
    except ValueError as e:
        raise ValueError(f"[ERROR] Sheet not found or unreadable: {e}")
    except Exception as e:
        raise RuntimeError(f"[ERROR] Failed to load Excel file: {e}")


def load_json(filepath: str) -> pd.DataFrame:
    try:
        print(f"[INFO] Loading JSON file: {filepath}")
        df = pd.read_json(filepath)
        print(f"[SUCCESS] Loaded JSON with shape {df.shape}")
        return df

    except ValueError:
        raise ValueError("[ERROR] JSON file is improperly formatted.")
    except FileNotFoundError:
        raise FileNotFoundError(f"[ERROR] File not found: {filepath}")
    except Exception as e:
        raise RuntimeError(f"[ERROR] Failed to load JSON file: {e}")


def load_parquet(filepath: str) -> pd.DataFrame:
    try:
        print(f"[INFO] Loading Parquet file: {filepath}")
        df = pd.read_parquet(filepath)
        print(f"[SUCCESS] Loaded Parquet with shape {df.shape}")
        return df

    except ImportError:
        raise ImportError("[ERROR] pyarrow or fastparquet is required to read Parquet files. Install it via pip.")
    except FileNotFoundError:
        raise FileNotFoundError(f"[ERROR] File not found: {filepath}")
    except Exception as e:
        raise RuntimeError(f"[ERROR] Failed to load Parquet file: {e}")


def load_builtin(name: str) -> pd.DataFrame:
    """
    Loads built-in datasets from seaborn or sklearn.
    """
    try:
        print(f"[INFO] Loading built-in dataset: {name}")

        # From sklearn
        if name.lower() == "iris":
            data = datasets.load_iris(as_frame=True)
            df = data.frame
        elif name.lower() == "wine":
            data = datasets.load_wine(as_frame=True)
            df = data.frame
        elif name.lower() == "breast_cancer":
            data = datasets.load_breast_cancer(as_frame=True)
            df = data.frame
        else:
            # Try seaborn
            df = sns.load_dataset(name)
        
        print(f"[SUCCESS] Loaded dataset '{name}' with shape {df.shape}")
        return df

    except Exception as e:
        raise ValueError(f"[ERROR] Could not load built-in dataset '{name}': {e}")


def auto_load(filepath_or_name: str) -> pd.DataFrame:
    """
    Automatically detects file type or dataset name and loads accordingly.
    """
    ext = os.path.splitext(filepath_or_name)[-1].lower()

    try:
        if ext == ".csv":
            return load_csv(filepath_or_name)
        elif ext in [".xls", ".xlsx"]:
            return load_excel(filepath_or_name)
        elif ext == ".json":
            return load_json(filepath_or_name)
        elif ext == ".parquet":
            return load_parquet(filepath_or_name)
        elif not ext:  # possibly a built-in dataset
            return load_builtin(filepath_or_name)
        else:
            raise ValueError(f"[ERROR] Unsupported file type or extension: {ext}")
    except Exception as e:
        print(f"[FATAL] Failed to auto-load: {e}")
        raise
